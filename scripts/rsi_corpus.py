#!/usr/bin/env python3
"""Deterministic builder for the RSI task corpus (measurement/corpus).

Purpose
-------
Freeze the first user prompt of selected agent sessions into a replayable
task corpus that survives deletion of the sessions and their assets. The
prompt text is the primary frozen artifact: it is copied byte-for-byte from a
`rsi_corpus_source.v1` dump and is never trimmed, normalised or re-encoded.
Attachments are frozen too, but only when the builder finds them under the
assets directory (see --assets-dir); every other attachment is a name only.

Modes
-----
  --dump --out <FILE> [--days N | --since YYYY-MM-DD | --until YYYY-MM-DD]
          [--store <dir>] [--tier day|week] [--merge] [--exclude <id>]...
          [--exclude-self <id>]... [--signals-bin <path> | --no-profile]
      Scan the session store read-only and write a fresh `rsi_corpus_source.v1`
      dump: no model call, no `a` binary, no wall clock in the output. Every
      session is dumped by default; a window only narrows the scan. The
      window, the dedup, the merge and the determinism contract are in
      "Session store dump" below.
  --build <source.json> --out <dir> [--profile <round.json> | --profile-from-corpus <dir>] [--assets-dir <dir>]
      Write <dir>/tasks.jsonl and <dir>/manifest.json. Each task's
      `source_profile` is the one frozen in its dump entry when it carries one;
      `--profile` is the saved stdout of `rsi_signals round --manifest <tmp>
      --pretty` and overrides the dump; `--profile-from-corpus` reuses the
      profile a previous build embedded for the entries the dump leaves without
      one, so a legacy corpus reproduces itself after the round.json and the
      sessions are gone (see "Profile precedence"). Without any of these, a
      `source_profile` is null unless the dump froze it. `--assets-dir` is
      where `asset_deps` paths are looked up (default: the dump's own
      directory, where the archived attachments live); a dep found there is
      recorded on its task as `asset_files` and indexed in the manifest under
      `attachments`.
  --verify <source.json> --corpus <dir> [--profile ... | --profile-from-corpus ...] [--assets-dir <dir>]
      Check an already built corpus against the dump (parse, verbatim
      prompts, ids, ordering, counts, hashes, excluded list), check every
      `asset_files` record against the archived file (sha256 + bytes), and
      rebuild to prove byte identity.
  --selftest
      Offline checks on synthetic fixtures only (no real dump, no real store,
      no binary: a stand-in script plays rsi_signals).

Determinism
-----------
Same inputs, same bytes: tasks are ordered by (tier, source_session); every
JSON object is written with sorted keys, ensure_ascii=False and LF line
endings; no wall-clock timestamp is ever written (`created_at` is the dump's
`extracted_at`, which a `--dump` run derives from the data: the newest
`session_date` day among the dumped tasks). The only time value in the output
is the profile document's `generated_at`, which the binary stamped when a
snapshot was taken; a profile frozen by `--dump` has `generated_at` null.

Session store dump (--dump)
---------------------------
Store layout (the runtime's placement rule, `session_history_file` /
`session_assets_dir` in src/bin/ai/history/sessions.rs):
  <store>/<id>.sqlite   the session database (tables `messages`, `meta`); the
                        unit of the scan, exactly what the runtime's session
                        list enumerates
  <store>/<id>.assets   the signal files rsi_signals reads (stream_outcomes
                        .jsonl, mutation_log.jsonl, context-checkpoints/) and
                        the attachments
`<uuid>.sqlite` files are candidates (task ids derive from a UUID), and so are
the RSI loop's proposer sessions (`rsi-propose*.sqlite`), which are listed
under `excluded` and never become tasks; every other `*.sqlite` (`<id>.proc-N`,
`dc-discuss-*`) is ignored and counted. The
default store is ~/.history_file.sessions; a custom configW `history_file`
needs `--store <parent>/<stem>.sessions`. Databases are opened with sqlite
`mode=ro`: the database file is never written. SQLite may create the
`-shm`/`-wal` sidecars beside a WAL-mode database that lacks them, exactly as
the runtime's own read-only opens do.

Window (optional). A session is dated by its last message: `session_date` is
that message's time in local time as `YYYY-MM-DD HH:MM`, the value the
runtime's session list shows. Without a window flag every session in the
store is scanned, whatever its date; a window only narrows the scan:
  --days N      last message dated today or the previous N-1 calendar days
  --since DAY   last message dated on or after DAY (local midnight)
  --until DAY   last message dated on or before DAY
--days and --since are mutually exclusive. A relative window moves with the
calendar, so for a reproducible window use --since/--until; the resolved
window (or "no window") is recorded in `selection_policy`.

Per task (the first real user message only, verbatim):
  session, session_date, title (meta.session_title, "" when absent),
  session_messages (COUNT(*) of messages), tier (--tier, default day),
  prompt                 the stored text. A JSON string content is the text
                         itself; a JSON array (attachments) contributes its
                         text parts joined with one LF and never trimmed (the
                         runtime's display path trims them; the corpus does not)
  prompt_raw             the content column verbatim, only for array content
  asset_deps             the `asset` fields of the array's reference parts, in
                         order of appearance
  source_profile         {schema, generated_at: null, session_totals, warnings}
                         frozen by one `rsi_signals round` at dump time (the
                         assets dir in warnings replaced by <assets>), or null
  source_profile_reason  why it is null (no assets dir, --no-profile)
"Real" is the runtime's own rule (`read_session_origin_sqlite`): user rows
whose reasoning_content is "runtime-origin:synthetic-user:v1" (side-notes,
handoffs, image follow-ups), preserved-content stubs, blank text and
attachment-only messages are skipped. The prompt is read from the
messages.content column itself, so the session tool's per-message display cap
never applies and no truncated prompt can reach the dump. A session without a
usable first user message fails closed: it is skipped and listed under
`excluded` ({session, session_date, title, session_messages, reason}). Without
a window that includes a session with no messages (session_date "", reason
"no user message"); with a window such a session has no date and is outside
every window. A database that cannot be read is skipped with a warning on
stderr. --exclude <id> (repeatable) lists a session under `excluded` without
reading its prompt.

Self-referential sessions (never tasks). A session that refers to the RSI loop
itself grows while it is being measured or names the loop's own measurement
paths, so it can never be a stable replay task. Two rules, both applied before
the prompt is read and both recorded in `excluded` with a reason naming the
rule: a proposer session (id starts with PROPOSER_SESSION_PREFIX, the prefix
scripts/rsi_loop.py names its proposer sessions with) and every id given by
--exclude-self <id> (repeatable): the session running the loop itself, which
nothing in the store distinguishes. A finished RSI work session is not
self-referential and stays a task.

First-prompt dedup (global). Two sessions with a byte-identical first prompt
are one task: a fork copies the parent's messages and the store records no
fork parent, so prompt identity is the only self-contained signal (two
unrelated sessions that happen to share a first prompt are deduped the same
way). Walking the scanned sessions in (session_date, session) order, the first
one with a given prompt keeps the task and every later one is listed under
`excluded` with a reason naming the keeper. The rule is global across the
whole dump, not per tier, and applies to the fresh scan only, so a --merge
never drops an archived task. Tasks are ordered by (tier, session_date,
session), exclusions by (session_date, session).

`rsi_signals` derives its sessions root as `<parent>/<stem>.sessions` beside
the configW `history_file`, so the dump points it at --store through a
temporary CONFIGW_PATH and a symlink named that way, and checks every row it
returns sits under --store. Only sessions with an `.assets` dir go into the
round (the binary fails the whole round on one it cannot resolve); the others
get a null profile with the reason. --signals-bin names the binary (default:
target/debug/rsi_signals beside this script); a missing binary or a failed
round exits 2 and writes nothing, as an alternative to --no-profile, which
skips the round and nulls every profile.

--merge reads the dump already at --out (validated) and merges in place.
Matching is by session id: a fresh task replaces the previous entry of that
session but keeps its tier (the tier is the corpus's label and the task id
derives from it; --tier labels new sessions), a previous task whose session the
fresh scan does not mention survives verbatim (kept: its source was deleted or
is outside the window), previous exclusions survive the same way, and a fresh
exclusion never overrides an archived task. `extracted_at` is the newest task
date and never moves backwards; the merge is noted once in `selection_policy`.
Without --merge an existing --out is refused, so archived tasks cannot be
dropped by accident; a window with nothing to dump exits 2, or leaves --out
untouched under --merge. Two `--dump --merge` runs over an unchanged store are
byte-identical: the merge counts go to stdout, never into the dump.

Profile precedence (--build / --verify)
  1. --profile <round.json>: that row for every session it lists
  2. the dump entry's own frozen `source_profile`
  3. --profile-from-corpus: the row a previous build embedded (legacy dumps)
  4. null, with the reason recorded in manifest.source_profile.null_reasons
An all-zero `session_totals` is null with a reason, wherever it came from.

Task schema (rsi_task.v1), one JSON object per line
---------------------------------------------------
  task_id               rsi-<tier>-<first 8 hex of source_session>
  tier                  day | week
  source_session        session UUID from the dump
  session_date          dump value, verbatim
  title                 dump value, verbatim
  prompt                dump value, verbatim (never altered)
  prompt_chars          len(prompt) in code points
  prompt_sha256         sha256 of the UTF-8 prompt bytes
  session_messages      dump value
  replay_class          local_repo | external | mixed | knowledge (rule below)
  replay_class_reason   the tokens that decided replay_class
  has_urls              prompt contains http:// or https://
  asset_deps            dump value, or [] when absent
  asset_files           [{path, sha256, bytes}] for each asset_deps entry found
                        under the assets dir; absent when none was found
  prompt_raw            dump value, only when present (attachment envelope)
  source_profile        {schema, generated_at, session_totals, warnings} from
                        the rsi_signals round row, or null

Manifest (rsi_corpus.v1) attachment index
-----------------------------------------
  attachments.archived       [{task_id, path, sha256, bytes}] for every file
                              the corpus ships (same records as asset_files)
  attachments.not_archived   [{task_id, path}] for every dep left behind
  attachments.archived_bytes total size of the archived files

replay_class rule (a pure function of the prompt text)
------------------------------------------------------
URLs are matched first and masked out; two token sets are then searched.
  repo tokens     -> the task works on this repository:
      deictic_repo   这个项目 / 这个agent / 这个服务 / 这个工具 / 本项目 /
                     this project / this agent / this repo / ...
      repo_path      src/ crates/ scripts/ tests/ models/ measurement/
      repo_artifact  AGENTS.md Cargo.toml Cargo.lock Makefile *.rs
  external tokens -> the task needs something outside the checkout:
      url            http(s)://...
      uuid           8-4-4-4-12 hex (session / trace ids)
      long_hex_id    30-40 char [0-9A-F] run (logid / trace id)
      abs_path       /data*/ /home/ /Users/ /mnt/ ... (every absolute path
                     counts as external, even one inside the repo)
      home_ref       "home 目录" / "home directory" / ~/
      session_ref    会话|session followed by : or = and a >=5 digit id
      logid_kw       the word logid
      uncaptured_ref 这个文档 / 这个文件 / 这张图 / 这个MR / this document ...
                     (an artifact the prompt points at but does not carry)
  both sets      -> mixed
  repo only      -> local_repo
  external only  -> external
  neither        -> knowledge
This is a keyword heuristic, not a semantic judgement: read
replay_class_reason for the token that fired.

Exit codes: 0 ok, 1 a check failed, 2 usage or data error. Stdlib only.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

SOURCE_SCHEMA = "rsi_corpus_source.v1"
TASK_SCHEMA = "rsi_task.v1"
CORPUS_SCHEMA = "rsi_corpus.v1"
CORPUS_VERSION = 1
ROUND_SCHEMA = "rsi_signals.v1"
TIERS = ("day", "week")
REPLAY_CLASSES = ("external", "knowledge", "local_repo", "mixed")
TASKS_FILE = "tasks.jsonl"
MANIFEST_FILE = "manifest.json"

DEFAULT_STORE = "~/.history_file.sessions"
# The binary `scripts/rsi.sh` builds, resolved from this file so the default
# does not depend on the cwd.
DEFAULT_SIGNALS_BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "target", "debug", "rsi_signals")
# `RUNTIME_SYNTHETIC_USER_ORIGIN` in src/bin/ai/history/types.rs: a user-role
# row carrying it in reasoning_content was injected by the runtime (side-note,
# handoff, image follow-up) and is not a real user turn.
SYNTHETIC_USER_ORIGIN = "runtime-origin:synthetic-user:v1"
# `is_preserved_user_or_image_stub` in src/bin/ai/history/compress/tool_overflow.rs:
# archival protocol messages that occupy a user row without being user text.
PRESERVED_STUB_PREFIXES = (
    "[[PRESERVED_CONTENT_STUB_V1]]",
    "[preserved-message-pointer-v2]",
    "[preserved-messages-pointer-v2]",
    "较早的用户内容已归档（共 ",
    "较早的用户文本内容已归档",
    "较早的用户图片内容已归档",
)
DUMP_EXTRACTOR = (
    "rsi_corpus.py --dump: read-only scan of the session store's <uuid>.sqlite "
    "databases (first real user message, verbatim) plus one rsi_signals round "
    "for session_totals; no model call")
# Appended once to `selection_policy` by --merge (the key makes it idempotent).
MERGE_NOTE_KEY = "; merged in place with --merge"
# The window label of a --dump run without --days / --since / --until.
ALL_SESSIONS_LABEL = "all sessions (no window)"
# The keys an `excluded` entry carries (the shape of the archived dump).
EXCLUDED_KEYS = ("session", "session_date", "title", "session_messages", "reason")
# Runner-owned session id prefix of the RSI loop's proposer. scripts/rsi_loop.py
# names its proposer sessions with it and imports it from here, so the loop and
# this builder cannot drift: a proposer session holds the rendered proposal
# prompt and the edits made inside the isolate, so it refers to the loop itself
# and is never a stable replay task (see self_reference_reason).
PROPOSER_SESSION_PREFIX = "rsi-propose"
# Stand-in for `rsi_signals round` in the selftest: resolves the sessions root
# from the configW `history_file` like the real binary, fails the whole round
# on a session without an assets dir, counts the stream_outcomes lines and
# stamps a wall-clock generated_at (which the dump must not keep).
FAKE_SIGNALS = '''import datetime, json, os, sys
args = sys.argv[1:]
manifest = json.load(open(args[args.index("--manifest") + 1]))
history = None
for line in open(os.environ["CONFIGW_PATH"]):
    if line.strip().startswith("history_file"):
        history = line.split("=", 1)[1].strip().strip('"')
root = os.path.join(os.path.dirname(history),
                    os.path.splitext(os.path.basename(history))[0] + ".sessions")
unresolved = [sid for sid in manifest["sessions"]
              if not os.path.isdir(os.path.join(root, sid + ".assets"))]
if unresolved:
    sys.stderr.write("cannot resolve: " + ", ".join(unresolved))
    sys.exit(2)
rows = []
for sid in sorted(manifest["sessions"]):
    assets = os.path.join(root, sid + ".assets")
    outcomes = os.path.join(assets, "stream_outcomes.jsonl")
    count = sum(1 for _ in open(outcomes)) if os.path.exists(outcomes) else 0
    warnings = [] if os.path.exists(outcomes) else ["missing " + outcomes]
    rows.append({"session": sid, "assets_dir": assets,
                 "session_totals": {"requests": count, "tool_calls": 2 * count},
                 "warnings": warnings})
print(json.dumps({"schema": "rsi_signals.v1",
                  "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "session_count": len(rows), "sessions": rows}, indent=2))
'''

SESSION_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
URL_RE = re.compile(r"https?://[^\s]+")

# External tokens: the prompt names something that lives outside this checkout.
EXTERNAL_TOKENS = (
    ("uuid", re.compile(
        r"(?i)(?<![0-9a-f])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-"
        r"[0-9a-f]{12}(?![0-9a-f])")),
    ("long_hex_id", re.compile(r"(?<![0-9A-Za-z])[0-9A-F]{30,40}(?![0-9A-Za-z])")),
    ("abs_path", re.compile(
        r"(?<![A-Za-z0-9_/])/(?:data\d+|home|Users|mnt|opt|srv|etc|tmp|var)/"
        r"[^\s，。；、：“”‘’\"'（）(),;]+")),
    ("home_ref", re.compile(r"(?i)(?<![A-Za-z])home\s*(?:目录|directory)|~/")),
    ("session_ref", re.compile(r"(?i)(?:会话|session)\s*[:：=]\s*\d{5,}")),
    ("logid_kw", re.compile(r"(?i)(?<![A-Za-z])logid(?![A-Za-z])")),
    ("uncaptured_ref", re.compile(
        r"(?i)这个文档|这份文档|这篇文档|这个文件|这张图|这个图片|这个MR|这个PR|"
        r"this\s+(?:document|file|image)")),
)

# Repo tokens: the prompt works on this repository.
REPO_TOKENS = (
    ("deictic_repo", re.compile(
        r"(?i)这个\s*(?:项目|agent|服务|工具|仓库|代码库|工程)|本项目|该项目|"
        r"this\s+(?:project|agent|repo|repository|service|tool|codebase)|the\s+repo")),
    ("repo_path", re.compile(
        r"(?<![A-Za-z0-9_/])(?:src|crates|scripts|tests|models|measurement)/[A-Za-z0-9_./-]+")),
    ("repo_artifact", re.compile(
        r"AGENTS\.md|Cargo\.toml|Cargo\.lock|Makefile|"
        r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_-]*\.rs(?![A-Za-z0-9_])")),
)

REPLAY_CLASS_RULE = (
    "URLs are matched first and masked out, then two token sets are searched. "
    "repo tokens (deictic_repo, repo_path, repo_artifact) mean the task works on this "
    "repository; external tokens (url, uuid, long_hex_id, abs_path, home_ref, session_ref, "
    "logid_kw, uncaptured_ref) mean it needs something outside the checkout. "
    "both -> mixed; repo only -> local_repo; external only -> external; neither -> knowledge. "
    "Keyword heuristic over the prompt text only; replay_class_reason names the matched token."
)

PROFILE_COMMAND = "target/debug/rsi_signals round --manifest <tmp> --pretty"
PROFILE_MANIFEST_SCHEMA = (
    '{"round": "<non-empty string>", "sessions": ["<session id>", "..."], '
    '"commit"?: "<string|null>", "model"?: "<string|null>", "notes"?: "<string|null>"} '
    "(parse_manifest in src/bin/rsi_signals.rs)"
)

DELETION_RISK = (
    "The source sessions and their assets directories can be deleted at any time. "
    "The prompt text is frozen verbatim in tasks.jsonl and does not depend on them at "
    "read time. Attachments are copied only for tasks that carry an asset_files record "
    "(indexed under attachments.archived in this manifest); every other asset_deps / "
    "prompt_raw reference is a name only and is gone once the source session is deleted."
)

REPLAY_CAVEATS = [
    "external dependencies (URLs, other machines' paths, cited sessions/traces/logids, "
    "attached documents) are not reproducible offline; the prompt text is the only frozen artifact",
    "attachment assets named by asset_deps are in the corpus only for tasks with an "
    "asset_files record (see manifest.attachments); every entry under "
    "attachments.not_archived is missing and disappears with the source session",
    "session state is not captured: only the first user message is frozen, not the cwd, "
    "open files, model, config, later turns or tool outputs, so a replay is not the same trajectory",
    "prompts are frozen at extraction time (created_at); later edits to a session are not reflected",
    "replay_class is a regex heuristic over the prompt text, not a semantic judgement; "
    "every absolute path counts as external, even one inside the repo",
    "source_profile counters are a point-in-time read (generated_at) by rsi_signals and are "
    "historical outcomes, not replay inputs; a missing mutation_log.jsonl or "
    "context-checkpoints/task-evidence.sqlite shows up as zero checks/mutations/tasks plus a "
    "warnings entry, not as evidence that nothing happened",
]


class CorpusError(Exception):
    """Usage or data error; reported on stderr with exit code 2."""


def fail(message: str) -> None:
    raise CorpusError(message)


# ---------------------------------------------------------------------------
# Serialisation helpers (the single place that fixes the output format)
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_bytes(path: str) -> bytes:
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError as error:
        fail(f"cannot read {path}: {error}")


def read_json(path: str) -> Tuple[Any, bytes]:
    raw = read_bytes(path)
    try:
        return json.loads(raw.decode("utf-8")), raw
    except (UnicodeDecodeError, ValueError) as error:
        fail(f"{path}: invalid JSON: {error}")


def dump_jsonl_line(obj: Any) -> bytes:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text.encode("utf-8") + b"\n"


def dump_json(obj: Any) -> bytes:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)
    return text.encode("utf-8") + b"\n"


def write_bytes(path: str, data: bytes) -> None:
    with open(path, "wb") as handle:
        handle.write(data)


# ---------------------------------------------------------------------------
# Source dump
# ---------------------------------------------------------------------------

def load_source(path: str) -> Tuple[Dict[str, Any], bytes]:
    doc, raw = read_json(path)
    validate_source(doc, path)
    return doc, raw


def validate_source(doc: Any, where: str) -> None:
    if not isinstance(doc, dict):
        fail(f"{where}: top level must be a JSON object")
    if doc.get("schema") != SOURCE_SCHEMA:
        fail(f"{where}: schema must be {SOURCE_SCHEMA!r}, got {doc.get('schema')!r}")
    for key in ("extracted_at", "extractor", "selection_policy"):
        if not isinstance(doc.get(key), str):
            fail(f"{where}: `{key}` must be a string")
    tasks = doc.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        fail(f"{where}: `tasks` must be a non-empty array")
    if not isinstance(doc.get("excluded"), list):
        fail(f"{where}: `excluded` must be an array")
    seen = set()
    for index, task in enumerate(tasks):
        where_task = f"{where}: tasks[{index}]"
        if not isinstance(task, dict):
            fail(f"{where_task}: must be an object")
        for key in ("tier", "session", "session_date", "title", "prompt"):
            if not isinstance(task.get(key), str):
                fail(f"{where_task}: `{key}` must be a string")
        if task["tier"] not in TIERS:
            fail(f"{where_task}: tier must be one of {TIERS}, got {task['tier']!r}")
        if not SESSION_RE.match(task["session"]):
            fail(f"{where_task}: session {task['session']!r} is not a UUID")
        if not isinstance(task.get("session_messages"), int) or isinstance(
            task.get("session_messages"), bool
        ):
            fail(f"{where_task}: `session_messages` must be an integer")
        if "asset_deps" in task and not isinstance(task["asset_deps"], list):
            fail(f"{where_task}: `asset_deps` must be an array when present")
        if "prompt_raw" in task and not isinstance(task["prompt_raw"], str):
            fail(f"{where_task}: `prompt_raw` must be a string when present")
        profile = task.get("source_profile")
        if profile is not None and (
            not isinstance(profile, dict)
            or profile.get("schema") != ROUND_SCHEMA
            or not isinstance(profile.get("warnings"), list)
            or not (profile.get("session_totals") is None
                    or isinstance(profile["session_totals"], dict))
        ):
            fail(f"{where_task}: `source_profile` must be null or a "
                 f"{{schema, generated_at, session_totals, warnings}} object")
        if "source_profile_reason" in task and not isinstance(task["source_profile_reason"], str):
            fail(f"{where_task}: `source_profile_reason` must be a string when present")
        key = task["session"].lower()
        if key in seen:
            fail(f"{where_task}: session {task['session']} listed more than once")
        seen.add(key)


def derive_task_id(tier: str, session: str) -> str:
    return f"rsi-{tier}-{session[:8].lower()}"


# ---------------------------------------------------------------------------
# replay_class
# ---------------------------------------------------------------------------

def _format_hits(hits: List[Tuple[str, str]]) -> str:
    if not hits:
        return "none"
    parts = []
    for kind, text in hits[:3]:
        shown = text if len(text) <= 60 else text[:57] + "…"
        parts.append(f"{kind} '{shown}'")
    if len(hits) > 3:
        parts.append(f"+{len(hits) - 3} more")
    return "; ".join(parts)


def classify_prompt(prompt: str) -> Tuple[str, str, bool]:
    """Returns (replay_class, replay_class_reason, has_urls)."""
    url_match = URL_RE.search(prompt)
    has_urls = url_match is not None
    masked = URL_RE.sub(" ", prompt)
    repo_hits = []
    for kind, regex in REPO_TOKENS:
        match = regex.search(masked)
        if match:
            repo_hits.append((kind, match.group(0)))
    external_hits = []
    if url_match:
        external_hits.append(("url", url_match.group(0)))
    for kind, regex in EXTERNAL_TOKENS:
        match = regex.search(masked)
        if match:
            external_hits.append((kind, match.group(0)))
    if repo_hits and external_hits:
        replay_class = "mixed"
    elif repo_hits:
        replay_class = "local_repo"
    elif external_hits:
        replay_class = "external"
    else:
        replay_class = "knowledge"
    reason = f"repo: {_format_hits(repo_hits)} | external: {_format_hits(external_hits)}"
    return replay_class, reason, has_urls


# ---------------------------------------------------------------------------
# rsi_signals round profile
# ---------------------------------------------------------------------------

def load_profile(path: str) -> Dict[str, Any]:
    doc, _ = read_json(path)
    if not isinstance(doc, dict) or doc.get("schema") != ROUND_SCHEMA:
        fail(f"{path}: schema must be {ROUND_SCHEMA!r}, got "
             f"{doc.get('schema') if isinstance(doc, dict) else type(doc).__name__!r}")
    rows: Dict[str, Dict[str, Any]] = {}
    for row in doc.get("sessions") or []:
        if not isinstance(row, dict) or not isinstance(row.get("session"), str):
            fail(f"{path}: every `sessions` entry needs a string `session`")
        assets_dir = row.get("assets_dir") if isinstance(row.get("assets_dir"), str) else ""
        warnings = []
        for warning in row.get("warnings") or []:
            text = str(warning)
            # Environment paths must not leak into the corpus; the session may be
            # deleted anyway, so only the part below the assets dir is meaningful.
            if assets_dir and assets_dir in text:
                text = text.replace(assets_dir, "<assets>")
            warnings.append(text)
        rows[row["session"]] = {
            "session_totals": row.get("session_totals"),
            "warnings": warnings,
        }
    return {"kind": "round", "generated_at": doc.get("generated_at"), "rows": rows, "null_reasons": {}}


def load_profile_from_corpus(corpus_dir: str) -> Dict[str, Any]:
    """Rebuilds the profile from a previous build (tasks.jsonl + manifest.json)
    so the corpus reproduces byte-for-byte without the original round.json,
    which matters once the sessions are gone and cannot be re-snapshotted."""
    tasks_bytes = read_bytes(os.path.join(corpus_dir, TASKS_FILE))
    manifest = json.loads(read_bytes(os.path.join(corpus_dir, MANIFEST_FILE)).decode("utf-8"))
    rows: Dict[str, Dict[str, Any]] = {}
    for line in tasks_bytes.split(b"\n")[:-1]:
        task = json.loads(line.decode("utf-8"))
        profile = task.get("source_profile")
        if isinstance(profile, dict):
            rows[task["source_session"]] = {
                "session_totals": profile["session_totals"],
                "warnings": profile["warnings"],
            }
    recorded = manifest.get("source_profile") or {}
    return {
        "kind": "corpus",
        "generated_at": recorded.get("generated_at"),
        "rows": rows,
        "null_reasons": dict(recorded.get("null_reasons") or {}),
    }


def _any_counter_nonzero(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value != 0
    if isinstance(value, dict):
        return any(_any_counter_nonzero(item) for item in value.values())
    if isinstance(value, list):
        return any(_any_counter_nonzero(item) for item in value)
    return False


def _all_zero_reason(label: str, warnings: List[Any]) -> str:
    reason = label
    if warnings:
        reason += "; warnings: " + "; ".join(str(warning) for warning in warnings)
    return reason


def _profile_from_row(row: Dict[str, Any], generated_at: Any, recorded_reason: Optional[str],
                      all_zero_label: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    totals = row["session_totals"]
    if not isinstance(totals, dict):
        return None, recorded_reason or "round row has no session_totals object"
    if not _any_counter_nonzero(totals):
        return None, recorded_reason or _all_zero_reason(all_zero_label, row["warnings"])
    return {
        "schema": ROUND_SCHEMA,
        "generated_at": generated_at,
        "session_totals": totals,
        "warnings": row["warnings"],
    }, None


def profile_for(session: str, profile: Optional[Dict[str, Any]],
                entry: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Returns (source_profile, null_reason); exactly one of them is None.

    Precedence: a --profile round row; else the dump entry's own frozen
    profile; else, for a legacy dump that carries none, the row a previous
    build embedded (which also carries the null reasons that build recorded,
    so those tasks reproduce the same reason instead of a generic "absent"
    one); else null with the dump's recorded reason."""
    recorded = profile.get("null_reasons", {}) if profile else {}
    is_round = profile is not None and profile.get("kind") == "round"
    if is_round and session in profile["rows"]:
        return _profile_from_row(profile["rows"][session], profile["generated_at"], recorded.get(session),
                                 "all-zero session_totals in the rsi_signals round snapshot")
    embedded = entry.get("source_profile")
    if isinstance(embedded, dict):
        totals = embedded.get("session_totals")
        if not isinstance(totals, dict):
            return None, "dump entry carries no session_totals object"
        if not _any_counter_nonzero(totals):
            return None, _all_zero_reason("all-zero session_totals frozen in the dump",
                                          embedded.get("warnings") or [])
        return copy.deepcopy(embedded), None
    if profile is not None:
        row = profile["rows"].get(session)
        if row is not None:
            return _profile_from_row(row, profile["generated_at"], recorded.get(session),
                                     "all-zero session_totals in the rsi_signals round snapshot")
    if is_round:
        return None, recorded.get(session, "session absent from the rsi_signals round output")
    reason = (entry.get("source_profile_reason") or recorded.get(session)
              or "no --profile snapshot supplied to the builder and the dump carries no source_profile")
    return None, reason


# ---------------------------------------------------------------------------
# Archived attachments
# ---------------------------------------------------------------------------

def _check_dep_path(path: str) -> None:
    # A dep is resolved as <assets_dir>/<path>; never let it climb out.
    if not isinstance(path, str) or not path or os.path.isabs(path) or ".." in path.split("/"):
        fail(f"asset_deps entry {path!r} must be a relative path without '..'")


def archived_asset_files(assets_dir: str, asset_deps: List[Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Returns ([{path, sha256, bytes}] for deps present under assets_dir, [missing deps]).

    A missing dep is not an error: the corpus must still build after the
    session that held it is deleted. It is reported, not hidden."""
    files: List[Dict[str, Any]] = []
    missing: List[str] = []
    for path in asset_deps:
        _check_dep_path(path)
        full = os.path.join(assets_dir, path)
        if os.path.isfile(full):
            data = read_bytes(full)
            files.append({"path": path, "sha256": sha256_bytes(data), "bytes": len(data)})
        else:
            missing.append(path)
    return files, missing


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_corpus(
    source: Dict[str, Any],
    source_bytes: bytes,
    profile: Optional[Dict[str, Any]],
    assets_dir: str,
) -> Tuple[bytes, bytes, Dict[str, Any]]:
    """Returns (tasks.jsonl bytes, manifest.json bytes, summary)."""
    tasks = []
    null_reasons: Dict[str, str] = {}
    archived: List[Dict[str, Any]] = []
    not_archived: List[Dict[str, Any]] = []
    ordered = sorted(source["tasks"], key=lambda t: (t["tier"], t["session"].lower()))
    for entry in ordered:
        prompt = entry["prompt"]
        replay_class, reason, has_urls = classify_prompt(prompt)
        source_profile, null_reason = profile_for(entry["session"], profile, entry)
        if null_reason:
            null_reasons[entry["session"]] = null_reason
        deps = list(entry["asset_deps"]) if "asset_deps" in entry else []
        files, missing = archived_asset_files(assets_dir, deps)
        task = {
            "task_id": derive_task_id(entry["tier"], entry["session"]),
            "tier": entry["tier"],
            "source_session": entry["session"],
            "session_date": entry["session_date"],
            "title": entry["title"],
            "prompt": prompt,
            "prompt_chars": len(prompt),
            "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
            "session_messages": entry["session_messages"],
            "replay_class": replay_class,
            "replay_class_reason": reason,
            "has_urls": has_urls,
            "asset_deps": deps,
            "source_profile": source_profile,
        }
        if "prompt_raw" in entry:
            task["prompt_raw"] = entry["prompt_raw"]
        # Additive: a task without an archived dep keeps its exact byte shape.
        if files:
            task["asset_files"] = files
            archived.extend(dict(task_id=task["task_id"], **record) for record in files)
        not_archived.extend({"task_id": task["task_id"], "path": path} for path in missing)
        tasks.append(task)

    ids = [task["task_id"] for task in tasks]
    if len(ids) != len(set(ids)):
        fail("duplicate task ids after derivation: "
             + ", ".join(sorted({i for i in ids if ids.count(i) > 1})))

    tasks_bytes = b"".join(dump_jsonl_line(task) for task in tasks)
    tier_counts = {tier: sum(1 for t in tasks if t["tier"] == tier) for tier in TIERS}
    class_counts = {c: sum(1 for t in tasks if t["replay_class"] == c) for c in REPLAY_CLASSES}

    manifest = {
        "schema": CORPUS_SCHEMA,
        "corpus_version": CORPUS_VERSION,
        "created_at": source["extracted_at"],
        "extractor": source["extractor"],
        "selection_policy": source["selection_policy"],
        "tier_counts": tier_counts,
        "task_count": len(tasks),
        "excluded": copy.deepcopy(source["excluded"]),
        "source_dump_sha256": sha256_bytes(source_bytes),
        "tasks_sha256": sha256_bytes(tasks_bytes),
        "deletion_risk": DELETION_RISK,
        "replay_caveats": list(REPLAY_CAVEATS),
        "replay_class_rule": REPLAY_CLASS_RULE,
        "replay_class_counts": class_counts,
        "attachments": {
            "archived": archived,
            "not_archived": not_archived,
            "archived_bytes": sum(record["bytes"] for record in archived),
        },
        "source_profile": {
            "tool": "rsi_signals (src/bin/rsi_signals.rs, read-only aggregator)",
            "command": PROFILE_COMMAND,
            "manifest_schema": PROFILE_MANIFEST_SCHEMA,
            "output_schema": ROUND_SCHEMA,
            "embedded_keys": [
                "generated_at",
                "sessions[].session_totals",
                "sessions[].warnings",
            ],
            "warning_normalization": "the session's assets_dir prefix is replaced by <assets>",
            "generated_at": profile["generated_at"] if profile else None,
            "profiled_task_count": len(tasks) - len(null_reasons),
            "null_task_count": len(null_reasons),
            "null_reasons": null_reasons,
        },
    }
    manifest_bytes = dump_json(manifest)
    summary = {
        "task_count": len(tasks),
        "tier_counts": tier_counts,
        "replay_class_counts": class_counts,
        "profiled_task_count": len(tasks) - len(null_reasons),
        "null_task_count": len(null_reasons),
        "archived_files": len(archived),
        "not_archived_deps": len(not_archived),
        "tasks_sha256": sha256_bytes(tasks_bytes),
    }
    return tasks_bytes, manifest_bytes, summary


def write_corpus(out_dir: str, tasks_bytes: bytes, manifest_bytes: bytes) -> None:
    os.makedirs(out_dir, exist_ok=True)
    write_bytes(os.path.join(out_dir, TASKS_FILE), tasks_bytes)
    write_bytes(os.path.join(out_dir, MANIFEST_FILE), manifest_bytes)


# ---------------------------------------------------------------------------
# Session store (--dump)
# ---------------------------------------------------------------------------

def parse_day(text: str, flag: str) -> datetime.date:
    try:
        return datetime.datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        fail(f"{flag} {text!r} must be a date written as YYYY-MM-DD")


def resolve_window(args: argparse.Namespace) -> Tuple[
        Optional[datetime.date], Optional[datetime.date], str]:
    """Returns (since, until, label): the local calendar days a session's last
    message must fall into; a bound is None when the window is open there, and
    both are None when no window flag was given (every session, the default)."""
    if args.days is not None and args.since is not None:
        fail("--days and --since are mutually exclusive")
    if args.days is None and args.since is None and args.until is None:
        return None, None, ALL_SESSIONS_LABEL
    if args.days is not None:
        if args.days < 1:
            fail(f"--days must be at least 1, got {args.days}")
        until = datetime.date.today()
        since = until - datetime.timedelta(days=args.days - 1)
        label = f"--days {args.days} ({since.isoformat()}..{until.isoformat()})"
    else:
        since = parse_day(args.since, "--since") if args.since else None
        until = parse_day(args.until, "--until") if args.until else None
        label = " ".join(part for part in (
            f"--since {since.isoformat()}" if since else "",
            f"--until {until.isoformat()}" if until else "") if part)
    if since and until and since > until:
        fail(f"the window is empty: --since {since} is after --until {until}")
    return since, until, label


def open_read_only(path: str) -> sqlite3.Connection:
    # URI form so `mode=ro` applies: the database file is never written and a
    # missing file is an error instead of a new empty database.
    uri = "file:" + urllib.parse.quote(os.path.abspath(path)) + "?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=5.0)


def format_session_date(epoch: int) -> str:
    return datetime.datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M")


def is_preserved_stub(text: str) -> bool:
    stripped = text.lstrip()
    return any(stripped.startswith(prefix) for prefix in PRESERVED_STUB_PREFIXES)


def decode_user_content(raw: str) -> Tuple[Optional[str], List[str], bool]:
    """Returns (prompt, asset_deps, is_array) from one `messages.content` value.

    Mirrors `decode_message_content` + the text of `value_to_string`: a JSON
    string is the text itself, a JSON array contributes its text parts (joined
    with one LF and never trimmed, unlike the display path) and the `asset`
    fields of its reference parts, and anything that is not JSON is taken as
    the text. The prompt is None when there is no text part (attachment-only)
    or the value is neither a string nor an array."""
    try:
        value = json.loads(raw)
    except ValueError:
        return raw, [], False
    if isinstance(value, str):
        return value, [], False
    if not isinstance(value, list):
        return None, [], False
    texts: List[str] = []
    deps: List[str] = []
    for part in value:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        if isinstance(part.get("asset"), str) and part["asset"]:
            deps.append(part["asset"])
    if not texts:
        return None, deps, True
    return "\n".join(texts), deps, True


def read_first_prompt(con: sqlite3.Connection) -> Dict[str, Any]:
    """The first real user message, by `read_session_origin_sqlite`'s rule:
    user rows in id order, skipping runtime-synthetic rows, preserved-content
    stubs, blank text and attachment-only messages. Returns the task fields,
    or `reason` when no user row is usable."""
    skipped = {"synthetic": 0, "stub": 0, "blank": 0, "attachment-only": 0, "unsupported": 0}
    users = 0
    for raw, reasoning in con.execute(
            "SELECT content, reasoning_content FROM messages WHERE role = 'user' ORDER BY id"):
        users += 1
        if reasoning == SYNTHETIC_USER_ORIGIN:
            skipped["synthetic"] += 1
            continue
        if not isinstance(raw, str):
            skipped["unsupported"] += 1
            continue
        text, deps, is_array = decode_user_content(raw)
        if text is None:
            skipped["attachment-only" if deps else "unsupported"] += 1
            continue
        if is_preserved_stub(text):
            skipped["stub"] += 1
            continue
        if not text.strip():
            skipped["blank"] += 1
            continue
        entry: Dict[str, Any] = {"prompt": text}
        if is_array:
            entry["prompt_raw"] = raw
        if deps:
            entry["asset_deps"] = deps
        return entry
    if users == 0:
        return {"reason": "no user message"}
    detail = ", ".join(f"{count} {name}" for name, count in skipped.items() if count)
    return {"reason": f"no usable first user message ({users} user row(s): {detail})"}


def is_proposer_session(session: str) -> bool:
    """True for a session id the RSI loop gave its proposer (any case: the
    store treats two ids that differ only in case as one session)."""
    return session.lower().startswith(PROPOSER_SESSION_PREFIX)


def self_reference_reason(session: str, self_ids: set) -> Optional[str]:
    """The `excluded` reason of a structurally self-referential session, else
    None. Such a session refers to the RSI loop itself, so it grows while it is
    being measured or names the loop's own measurement paths, and it can never
    be a stable replay task: a proposer session (is_proposer_session) or a
    session named by --exclude-self. The structural rule is reported first."""
    key = session.lower()
    if key.startswith(PROPOSER_SESSION_PREFIX):
        return (f"self-referential session: a proposer session of the RSI loop (id starts with "
                f"'{PROPOSER_SESSION_PREFIX}'), holding the rendered proposal prompt and the edits "
                "made inside the isolate")
    if key in self_ids:
        return ("self-referential session: named by --exclude-self (the session running the RSI "
                "loop itself: it grows while it is measured and references the loop's own "
                "measurement paths)")
    return None


def read_session(store: str, session: str, since: Optional[datetime.date],
                 until: Optional[datetime.date], excluded_ids: set,
                 self_ids: set) -> Dict[str, Any]:
    """One session's record: the fields every listed session carries, then
    either the first prompt (a task), a `reason` (excluded) or an `error`
    (unreadable: skipped with a warning, never listed in the dump). A
    self-referential session (self_reference_reason) and a --exclude id are
    listed without reading the prompt."""
    record: Dict[str, Any] = {"session": session}
    try:
        con = open_read_only(os.path.join(store, session + ".sqlite"))
    except sqlite3.Error as error:
        record["error"] = f"cannot open the database: {error}"
        return record
    try:
        try:
            count, last = con.execute("SELECT COUNT(*), MAX(created_at) FROM messages").fetchone()
            if not isinstance(count, int) or (last is not None and not isinstance(last, int)):
                raise sqlite3.Error("messages.created_at is not an integer column")
        except sqlite3.Error as error:
            record["error"] = f"cannot read messages: {error}"
            return record
        record["session_messages"] = count
        record["session_date"] = format_session_date(last) if last is not None else ""
        day = record["session_date"][:10]
        # Without a window every session is scanned, including one with no
        # messages (no date), which then fails closed under `excluded`.
        record["in_window"] = (since is None and until is None) or (
            bool(day) and (since is None or day >= since.isoformat())
            and (until is None or day <= until.isoformat()))
        if not record["in_window"]:
            return record
        try:
            row = con.execute("SELECT value FROM meta WHERE key = 'session_title'").fetchone()
            record["title"] = row[0] if row is not None and isinstance(row[0], str) else ""
            self_reason = self_reference_reason(session, self_ids)
            if self_reason is not None:
                record["reason"] = self_reason
            elif session.lower() in excluded_ids:
                record["reason"] = "excluded by --exclude"
            else:
                record.update(read_first_prompt(con))
        except sqlite3.Error as error:
            record["reason"] = f"cannot read the session: {error}"
    finally:
        con.close()
    return record


def scan_store(store: str) -> Tuple[List[str], int]:
    """Returns (sorted session ids, number of other `*.sqlite` files ignored).

    Candidates are `<uuid>.sqlite` stems and the RSI loop's proposer sessions
    (is_proposer_session), which read_session lists under `excluded` and never
    turns into a task. Two files whose stems differ only by case are one
    session for the runtime, so they are refused."""
    ids: Dict[str, str] = {}
    ignored = 0
    for name in sorted(os.listdir(store)):
        if not name.endswith(".sqlite"):
            continue
        stem = name[:-len(".sqlite")]
        if not SESSION_RE.match(stem) and not is_proposer_session(stem):
            ignored += 1
            continue
        key = stem.lower()
        if key in ids:
            fail(f"{store}: session {key} has two databases ({ids[key]}.sqlite and {name})")
        ids[key] = stem
    return sorted(ids.values(), key=str.lower), ignored


def snapshot_session_totals(store: str, sessions: List[str], signals_bin: str) -> Tuple[
        Dict[str, Dict[str, Any]], str]:
    """Returns ({session: {session_totals, warnings}}, the temp dir used).

    One `rsi_signals round` over the sessions, which must all have an assets
    dir (the binary fails the whole round on one it cannot resolve). The binary
    derives its sessions root as `<parent>/<stem>.sessions` beside the configW
    `history_file`, so it is pointed at --store through a temporary CONFIGW_PATH
    and a symlink named that way; every row is checked to sit under --store.
    Warnings carry the assets dir path, which is replaced by `<assets>`."""
    rows: Dict[str, Dict[str, Any]] = {}
    if not sessions:
        return rows, ""
    if not os.path.isfile(signals_bin) or not os.access(signals_bin, os.X_OK):
        fail(f"--signals-bin {signals_bin} is not an executable file "
             f"(build it with `cargo build --bin rsi_signals`, or pass --no-profile)")
    workdir = tempfile.mkdtemp(prefix="rsi_corpus_signals.")
    try:
        os.symlink(os.path.abspath(store), os.path.join(workdir, "store.sessions"))
        manifest = os.path.join(workdir, "round_manifest.json")
        write_bytes(manifest, dump_json({"round": "rsi-corpus-dump", "sessions": sessions}))
        write_bytes(os.path.join(workdir, "configW"),
                    f'history_file = "{os.path.join(workdir, "store.sqlite")}"\n'.encode("utf-8"))
        proc = subprocess.run(
            [signals_bin, "round", "--manifest", manifest, "--pretty"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            env=dict(os.environ, CONFIGW_PATH=os.path.join(workdir, "configW")))
        if proc.returncode != 0:
            detail = " ".join((proc.stderr or proc.stdout).split())
            fail(f"rsi_signals round exited with {proc.returncode}: {detail[:800]}")
        try:
            doc = json.loads(proc.stdout)
        except ValueError as error:
            fail(f"rsi_signals round printed invalid JSON: {error}")
        if not isinstance(doc, dict) or doc.get("schema") != ROUND_SCHEMA:
            fail(f"rsi_signals round output is not a {ROUND_SCHEMA} document")
        for row in doc.get("sessions") or []:
            if not isinstance(row, dict) or not isinstance(row.get("session"), str):
                fail("rsi_signals round output has a row without a string `session`")
            session = row["session"]
            assets_dir = row.get("assets_dir")
            expected = os.path.join(os.path.abspath(store), session + ".assets")
            if not isinstance(assets_dir, str) or not os.path.isdir(assets_dir) \
                    or os.path.realpath(assets_dir) != os.path.realpath(expected):
                fail(f"rsi_signals resolved session {session} outside --store: {assets_dir!r}")
            warnings = [str(warning).replace(assets_dir, "<assets>")
                        for warning in row.get("warnings") or []]
            rows[session] = {"session_totals": row.get("session_totals"), "warnings": warnings}
        missing = [session for session in sessions if session not in rows]
        if missing:
            fail("rsi_signals round did not report: " + ", ".join(missing))
        return rows, workdir
    finally:
        # The symlink is removed first so nothing below can follow it.
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(workdir, "store.sessions"))
        shutil.rmtree(workdir, ignore_errors=True)


def dump_selection_policy(tier: str, label: str, no_profile: bool) -> str:
    if label == ALL_SESSIONS_LABEL:
        scope = "every session in the store, no window (all <uuid>.sqlite databases, whatever their date)"
        excluded = ("sessions without a usable first user message, including sessions with no "
                    "messages, are listed under excluded with the reason")
    else:
        scope = (f"every session in the store whose last message is dated in the window {label} "
                 "(local time)")
        excluded = "sessions in the window without a usable first user message are listed under excluded with the reason"
    policy = ("rsi_corpus.py --dump: " + scope
              + "; first real user message only, verbatim, read from the messages.content column "
                "(the session tool's display cap does not apply)"
              + f"; tier={tier} for every task"
              + "; tasks ordered by (tier, session_date, session)"
              + "; first-prompt dedup is global across the whole dump, not per tier: the first "
                "session in that order with a given prompt keeps the task and every later session "
                "with a byte-identical first prompt is listed under excluded naming the keeper"
              + "; self-referential sessions are listed under excluded with the reason and never "
                f"become tasks: proposer sessions (id starts with '{PROPOSER_SESSION_PREFIX}') and "
                "the sessions named by --exclude-self"
              + "; " + excluded)
    if no_profile:
        return policy + "; source_profile is null for every task (--no-profile)"
    return policy + "; source_profile frozen by one rsi_signals round at dump time"


def dedup_first_prompts(entries: List[Dict[str, Any]],
                        tier: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns (keepers, duplicate exclusions) over the scanned tasks.

    Global over the whole scan, in (session_date, session) order: the first
    session with a given prompt keeps the task and every later one with a
    byte-identical prompt becomes an exclusion naming the keeper. A fork
    copies the parent's messages and the store records no fork parent, so
    prompt identity is the only self-contained signal; two unrelated sessions
    that happen to share a first prompt are deduped the same way."""
    keepers: Dict[str, Dict[str, Any]] = {}
    kept: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []
    for entry in sorted(entries, key=lambda e: (e["session_date"], e["session"].lower())):
        digest = sha256_bytes(entry["prompt"].encode("utf-8"))
        keeper = keepers.get(digest)
        if keeper is None:
            keepers[digest] = entry
            kept.append(entry)
            continue
        duplicates.append({
            "session": entry["session"],
            "session_date": entry["session_date"],
            "title": entry["title"],
            "session_messages": entry["session_messages"],
            "reason": (f"first prompt duplicates {keeper['session']} "
                       f"({derive_task_id(tier, keeper['session'])}); one task per prompt"),
        })
    return kept, duplicates


def build_dump(entries: List[Dict[str, Any]], exclusions: List[Dict[str, Any]], tier: str,
               label: str, profiles: Optional[Dict[str, Dict[str, Any]]],
               no_profile: bool) -> Dict[str, Any]:
    """The fresh dump from the scanned records; `extracted_at` is stamped by
    the caller once the task list is final."""
    kept, duplicates = dedup_first_prompts(entries, tier)
    tasks = []
    for entry in kept:
        task: Dict[str, Any] = {
            "tier": tier,
            "session": entry["session"],
            "session_date": entry["session_date"],
            "title": entry["title"],
            "prompt": entry["prompt"],
            "session_messages": entry["session_messages"],
        }
        for key in ("prompt_raw", "asset_deps"):
            if key in entry:
                task[key] = entry[key]
        row = (profiles or {}).get(entry["session"])
        if no_profile:
            task["source_profile"] = None
            task["source_profile_reason"] = "no snapshot taken (--no-profile)"
        elif row is None:
            task["source_profile"] = None
            task["source_profile_reason"] = (
                "no assets directory under the store, so rsi_signals cannot resolve the session")
        else:
            task["source_profile"] = {
                "schema": ROUND_SCHEMA,
                "generated_at": None,
                "session_totals": row["session_totals"],
                "warnings": row["warnings"],
            }
        tasks.append(task)
    excluded = [{key: entry[key] for key in EXCLUDED_KEYS} for entry in exclusions]
    excluded.extend(duplicates)
    return {
        "schema": SOURCE_SCHEMA,
        "extracted_at": "",
        "extractor": DUMP_EXTRACTOR,
        "selection_policy": dump_selection_policy(tier, label, no_profile),
        "tasks": sorted(tasks, key=lambda t: (t["tier"], t["session_date"], t["session"].lower())),
        "excluded": sorted(excluded, key=lambda e: (e["session_date"], e["session"].lower())),
    }


def stamp_extracted_at(doc: Dict[str, Any], floor: str = "") -> None:
    """`extracted_at` is the newest task date, never the wall clock; a merge
    never moves it backwards."""
    doc["extracted_at"] = max([floor] + [task["session_date"][:10] for task in doc["tasks"]])


def merge_dump(fresh: Dict[str, Any], previous: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Returns (merged dump, counts). Matching is by session id.

    A fresh task replaces the previous entry of its session but keeps its tier
    (the tier is the corpus's label and the task id derives from it; --tier
    labels new sessions). A previous task or exclusion whose session the fresh
    scan does not mention survives verbatim (its source was deleted or is
    outside the window). A fresh exclusion never overrides an archived task."""
    old_tasks = {task["session"].lower(): task for task in previous["tasks"]}
    old_excluded = {entry["session"].lower(): entry for entry in previous["excluded"]}
    fresh_task_ids = {task["session"].lower() for task in fresh["tasks"]}
    fresh_excluded_ids = {entry["session"].lower() for entry in fresh["excluded"]}
    counts = {"added": 0, "replaced": 0, "unchanged": 0, "kept": 0,
              "excluded_kept": 0, "exclusion_overridden": 0}
    tasks = []
    for task in fresh["tasks"]:
        old = old_tasks.get(task["session"].lower())
        if old is None:
            counts["added"] += 1
        else:
            counts["replaced"] += 1
            task = dict(task, tier=old["tier"])
            counts["unchanged"] += task == old
        tasks.append(task)
    for key, old in old_tasks.items():
        if key not in fresh_task_ids:
            tasks.append(copy.deepcopy(old))
            counts["kept"] += 1
    excluded = []
    for entry in fresh["excluded"]:
        if entry["session"].lower() in old_tasks:
            counts["exclusion_overridden"] += 1
            continue
        excluded.append(entry)
    for key, old in old_excluded.items():
        if key not in fresh_task_ids and key not in fresh_excluded_ids:
            excluded.append(copy.deepcopy(old))
            counts["excluded_kept"] += 1
    policy = previous["selection_policy"]
    if MERGE_NOTE_KEY not in policy:
        policy += (f"{MERGE_NOTE_KEY} over a dump extracted by {previous['extractor']}: "
                   "archived-only tasks and exclusions of the previous dump are kept verbatim")
    doc = {
        "schema": SOURCE_SCHEMA,
        "extracted_at": "",
        "extractor": DUMP_EXTRACTOR,
        "selection_policy": policy,
        "tasks": sorted(tasks, key=lambda t: (t["tier"], t["session_date"], t["session"].lower())),
        "excluded": sorted(excluded, key=lambda e: (e["session_date"], e["session"].lower())),
    }
    stamp_extracted_at(doc, previous["extracted_at"])
    return doc, counts


def guard_no_leaked_paths(doc: Dict[str, Any], needles: List[str]) -> None:
    """The fields the dump generates must not carry a machine path: the same
    store moved elsewhere has to dump to the same bytes. Prompt and title text
    are session data and may name paths."""
    fields = [doc["extractor"], doc["selection_policy"]]
    for task in doc["tasks"]:
        fields.append(task.get("source_profile_reason") or "")
        fields.extend((task.get("source_profile") or {}).get("warnings") or [])
    fields.extend(entry.get("reason", "") for entry in doc["excluded"])
    for needle in needles:
        if needle and any(needle in field for field in fields):
            fail(f"a generated field would leak the path {needle!r}; refusing to write the dump")


def write_bytes_atomic(path: str, data: bytes) -> None:
    """Write-then-rename, so an interrupted dump never leaves a half file at --out."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".rsi_corpus.", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def cmd_dump(args: argparse.Namespace) -> int:
    since, until, label = resolve_window(args)
    store = os.path.expanduser(args.store)
    if not os.path.isdir(store):
        fail(f"--store {store} is not a directory")
    for session in args.exclude:
        if not SESSION_RE.match(session):
            fail(f"--exclude {session!r} is not a UUID")
    excluded_ids = {session.lower() for session in args.exclude}
    for session in args.exclude_self:
        if not SESSION_RE.match(session):
            fail(f"--exclude-self {session!r} is not a UUID")
    self_ids = {session.lower() for session in args.exclude_self}

    sessions, ignored = scan_store(store)
    scanned_ids = {session.lower() for session in sessions}
    # An id that names nothing cannot exclude anything; say so instead of
    # letting a typo look like a clean run.
    for session in args.exclude_self:
        if session.lower() not in scanned_ids:
            print(f"rsi_corpus: warning: --exclude-self {session} matches no session database "
                  f"under {store}", file=sys.stderr)
    entries: List[Dict[str, Any]] = []
    exclusions: List[Dict[str, Any]] = []
    unreadable = 0
    for session in sessions:
        record = read_session(store, session, since, until, excluded_ids, self_ids)
        if "error" in record:
            unreadable += 1
            print(f"rsi_corpus: warning: {session}: {record['error']}; skipped", file=sys.stderr)
        elif "prompt" in record:
            entries.append(record)
        elif "reason" in record:
            exclusions.append(record)

    profiles: Optional[Dict[str, Dict[str, Any]]] = None
    workdir = ""
    if not args.no_profile:
        with_assets = [entry["session"] for entry in entries
                       if os.path.isdir(os.path.join(store, entry["session"] + ".assets"))]
        profiles, workdir = snapshot_session_totals(store, with_assets, args.signals_bin)
    fresh = build_dump(entries, exclusions, args.tier, label, profiles, args.no_profile)
    stamp_extracted_at(fresh)
    duplicates = len(fresh["excluded"]) - len(exclusions)
    scope = label if label == ALL_SESSIONS_LABEL else f"window {label}"

    if not fresh["tasks"] and not fresh["excluded"]:
        if not args.merge:
            fail(f"no session in {scope} has a usable first user prompt; nothing to dump")
        print(f"{scope}: nothing to add; {args.out} left untouched")
        return 0
    if args.merge:
        if not os.path.isfile(args.out):
            fail(f"--merge needs an existing dump at --out {args.out}")
        previous, _ = load_source(args.out)
        doc, counts = merge_dump(fresh, previous)
    else:
        if os.path.exists(args.out):
            fail(f"--out {args.out} exists; pass --merge to add the new sessions to it "
                 "(without --merge an existing dump is never overwritten)")
        doc, counts = fresh, None
    validate_source(doc, args.out)
    guard_no_leaked_paths(doc, [os.path.abspath(store), os.path.realpath(store), workdir])
    data = dump_json(doc)
    write_bytes_atomic(args.out, data)

    profiled = sum(1 for task in fresh["tasks"] if task["source_profile"] is not None)
    print(f"scanned {len(sessions)} session databases under {store} "
          f"({ignored} other *.sqlite files ignored)")
    print(f"{scope}: {len(entries)} sessions with a usable prompt, "
          f"{len(exclusions)} excluded, {duplicates} duplicate prompts, {unreadable} unreadable")
    print(f"source_profile: {profiled} frozen, {len(fresh['tasks']) - profiled} null")
    if counts is not None:
        print(f"merge: {counts['added']} added, {counts['replaced']} replaced "
              f"({counts['unchanged']} unchanged), {counts['kept']} kept, "
              f"{counts['excluded_kept']} exclusions kept, "
              f"{counts['exclusion_overridden']} exclusions overridden")
    print(f"wrote {args.out} ({len(doc['tasks'])} tasks, {len(doc['excluded'])} excluded, "
          f"sha256 {sha256_bytes(data)})")
    return 0


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def resolve_profile(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    """The profile input: a saved round document, a previous build, or none."""
    if args.profile and args.profile_from_corpus:
        fail("--profile and --profile-from-corpus are mutually exclusive")
    if args.profile:
        return load_profile(args.profile)
    if args.profile_from_corpus:
        return load_profile_from_corpus(args.profile_from_corpus)
    return None


def resolve_assets_dir(args: argparse.Namespace) -> str:
    """Where `asset_deps` paths are looked up: --assets-dir, else the dump's own
    directory (the archived dump and the archived attachments live together)."""
    if args.assets_dir:
        if not os.path.isdir(args.assets_dir):
            fail(f"--assets-dir {args.assets_dir} is not a directory")
        return args.assets_dir
    return os.path.dirname(os.path.abspath(args.source))


def cmd_build(args: argparse.Namespace) -> int:
    source, source_bytes = load_source(args.source)
    profile = resolve_profile(args)
    assets_dir = resolve_assets_dir(args)
    tasks_bytes, manifest_bytes, summary = build_corpus(source, source_bytes, profile, assets_dir)
    write_corpus(args.out, tasks_bytes, manifest_bytes)
    print(f"wrote {os.path.join(args.out, TASKS_FILE)} ({summary['task_count']} tasks, "
          f"sha256 {summary['tasks_sha256']})")
    print(f"wrote {os.path.join(args.out, MANIFEST_FILE)}")
    print(f"tier_counts={json.dumps(summary['tier_counts'], sort_keys=True)} "
          f"replay_class_counts={json.dumps(summary['replay_class_counts'], sort_keys=True)}")
    print(f"source_profile: {summary['profiled_task_count']} profiled, "
          f"{summary['null_task_count']} null")
    print(f"attachments: {summary['archived_files']} archived (from {assets_dir}), "
          f"{summary['not_archived_deps']} not archived")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    source, source_bytes = load_source(args.source)
    profile = resolve_profile(args)
    assets_dir = resolve_assets_dir(args)
    tasks_path = os.path.join(args.corpus, TASKS_FILE)
    manifest_path = os.path.join(args.corpus, MANIFEST_FILE)
    tasks_bytes = read_bytes(tasks_path)
    manifest_bytes = read_bytes(manifest_path)

    results: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    # Independent field checks: compare each line straight against the dump.
    raw_lines = tasks_bytes.split(b"\n")
    check("tasks.jsonl ends with a single LF",
          len(raw_lines) >= 2 and raw_lines[-1] == b"" and raw_lines[-2] != b"")
    lines = raw_lines[:-1]
    parsed = []
    for index, line in enumerate(lines):
        try:
            parsed.append(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, ValueError) as error:
            check(f"tasks.jsonl line {index + 1} parses", False, str(error))
    check("every tasks.jsonl line parses", len(parsed) == len(lines),
          f"{len(parsed)}/{len(lines)}")
    check("tasks.jsonl has no CR byte", b"\r" not in tasks_bytes)
    check("manifest.json has no CR byte", b"\r" not in manifest_bytes)
    # Re-serialising with ensure_ascii=False and sorted keys must reproduce the
    # line exactly, which proves non-ASCII was kept raw and keys are sorted.
    check("lines are sorted-key, ensure_ascii=False JSON",
          len(parsed) == len(lines) and all(
              json.dumps(task, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
              == lines[index].decode("utf-8")
              for index, task in enumerate(parsed)))

    by_session = {t["session"]: t for t in source["tasks"]}
    check("line count equals dump task count", len(parsed) == len(by_session),
          f"{len(parsed)} vs {len(by_session)}")
    ids = [t.get("task_id") for t in parsed]
    check("task_ids unique", len(ids) == len(set(ids)))
    check("ordering is (tier, source_session)",
          [(t.get("tier"), t.get("source_session", "").lower()) for t in parsed]
          == sorted((t.get("tier"), t.get("source_session", "").lower()) for t in parsed))
    verbatim = chars = hashes = metadata = 0
    for index, task in enumerate(parsed):
        entry = by_session.get(task.get("source_session"))
        if entry is None:
            continue
        line_text = lines[index].decode("utf-8")
        prompt = entry["prompt"]
        if task.get("prompt") == prompt and json.dumps(prompt, ensure_ascii=False) in line_text:
            verbatim += 1
        if task.get("prompt_chars") == len(prompt):
            chars += 1
        if task.get("prompt_sha256") == hashlib.sha256(prompt.encode("utf-8")).hexdigest():
            hashes += 1
        if (task.get("task_id") == derive_task_id(entry["tier"], entry["session"])
                and task.get("tier") == entry["tier"]
                and task.get("session_date") == entry["session_date"]
                and task.get("title") == entry["title"]
                and task.get("session_messages") == entry["session_messages"]
                and task.get("asset_deps") == entry.get("asset_deps", [])
                and ("prompt_raw" in task) == ("prompt_raw" in entry)
                and task.get("prompt_raw") == entry.get("prompt_raw")):
            metadata += 1
        replay_class, _, has_urls = classify_prompt(prompt)
        check(f"{task.get('task_id')}: replay_class/has_urls recompute",
              task.get("replay_class") == replay_class and task.get("has_urls") == has_urls)
        check(f"{task.get('task_id')}: source_profile is object or null",
              task.get("source_profile") is None or isinstance(task.get("source_profile"), dict))
    check("prompt byte-for-byte equal to the dump (all tasks)", verbatim == len(by_session),
          f"{verbatim}/{len(by_session)}")
    check("prompt_chars equal len(prompt) (all tasks)", chars == len(by_session), f"{chars}/{len(by_session)}")
    check("prompt_sha256 recomputes (all tasks)", hashes == len(by_session), f"{hashes}/{len(by_session)}")
    check("id/tier/date/title/messages/asset_deps/prompt_raw match the dump (all tasks)",
          metadata == len(by_session), f"{metadata}/{len(by_session)}")

    manifest = json.loads(manifest_bytes.decode("utf-8"))
    tier_counts = {tier: sum(1 for t in source["tasks"] if t["tier"] == tier) for tier in TIERS}
    check("manifest.schema", manifest.get("schema") == CORPUS_SCHEMA)
    check("manifest.corpus_version", manifest.get("corpus_version") == CORPUS_VERSION)
    check("manifest.created_at is the dump's extracted_at",
          manifest.get("created_at") == source["extracted_at"])
    check("manifest.task_count", manifest.get("task_count") == len(by_session))
    check("manifest.tier_counts", manifest.get("tier_counts") == tier_counts,
          f"{manifest.get('tier_counts')} vs {tier_counts}")
    check("manifest.excluded preserved", manifest.get("excluded") == source["excluded"])
    check("manifest.source_dump_sha256", manifest.get("source_dump_sha256") == sha256_bytes(source_bytes))
    check("manifest.tasks_sha256", manifest.get("tasks_sha256") == sha256_bytes(tasks_bytes))

    # Archived attachments. Every asset_files record must point at a declared
    # dep whose file is in the corpus with the recorded sha256 and size; every
    # dep that is in the corpus must have a record; nothing else may sit under
    # attachments/.
    deps_by_task = {derive_task_id(e["tier"], e["session"]): e.get("asset_deps", [])
                    for e in source["tasks"]}
    recorded: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for task in parsed:
        for record in task.get("asset_files") or []:
            if isinstance(record, dict):
                recorded[(task.get("task_id"), record.get("path"))] = record
    intact = 0
    for (task_id, path), record in recorded.items():
        full = os.path.join(args.corpus, path) if isinstance(path, str) else ""
        if (isinstance(path, str) and path in deps_by_task.get(task_id, [])
                and os.path.isfile(full)
                and os.path.getsize(full) == record.get("bytes")
                and sha256_bytes(read_bytes(full)) == record.get("sha256")):
            intact += 1
    check("every asset_files record matches the archived file (sha256 + bytes) and a declared dep",
          intact == len(recorded), f"{intact}/{len(recorded)}")
    unrecorded = []
    for task in parsed:
        for dep in deps_by_task.get(task.get("task_id"), []):
            if os.path.isfile(os.path.join(args.corpus, dep)) and \
                    (task.get("task_id"), dep) not in recorded:
                unrecorded.append(f"{task.get('task_id')}:{dep}")
    check("every dep present in the corpus has an asset_files record", not unrecorded,
          ", ".join(unrecorded))
    orphans = []
    attachments_root = os.path.join(args.corpus, "attachments")
    for root, _, names in os.walk(attachments_root):
        for name in names:
            rel = os.path.relpath(os.path.join(root, name), args.corpus).replace(os.sep, "/")
            if not any(path == rel for (_, path) in recorded):
                orphans.append(rel)
    check("no unrecorded file under attachments/", not orphans, ", ".join(orphans))
    manifest_attachments = manifest.get("attachments") or {}
    check("manifest.attachments.archived mirrors asset_files",
          manifest_attachments.get("archived") == [
              dict(task_id=task_id, **record)
              for (task_id, _), record in sorted(recorded.items())])

    # Byte identity against a fresh rebuild from the same inputs.
    expected_tasks, expected_manifest, _ = build_corpus(source, source_bytes, profile, assets_dir)
    check("tasks.jsonl byte-identical to a fresh rebuild", tasks_bytes == expected_tasks)
    check("manifest.json byte-identical to a fresh rebuild", manifest_bytes == expected_manifest)

    return report(results, f"verify {args.corpus}")


def report(results: List[Tuple[str, bool, str]], title: str) -> int:
    failed = [r for r in results if not r[1]]
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not ok else ""))
    print(f"{title}: {len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


def cmd_selftest(args: argparse.Namespace) -> int:
    results: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    def expect_error(name: str, fn, fragment: str) -> None:
        try:
            fn()
        except CorpusError as error:
            check(name, fragment in str(error), str(error))
        else:
            check(name, False, "no CorpusError raised")

    tmp = tempfile.mkdtemp(prefix="rsi_corpus_selftest.")
    # An existing but empty assets dir: every dep is "not archived".
    empty_dir = os.path.join(tmp, "empty")
    os.makedirs(empty_dir)
    try:
        # --- synthetic dump: leading newline, trailing space+tab, CJK, emoji, quotes
        source = {
            "schema": SOURCE_SCHEMA,
            "extracted_at": "2026-01-01",
            "extractor": "selftest",
            "selection_policy": "selftest policy",
            "tasks": [
                {"tier": "week", "session": "bbbbbbbb-1111-4111-8111-111111111111",
                 "session_date": "2025-12-31 23:59", "title": "leading newline",
                 "session_messages": 2, "prompt": "\n帮我启动这个服务"},
                {"tier": "day", "session": "aaaaaaaa-0000-4000-8000-000000000000",
                 "session_date": "2026-01-01 00:00", "title": "trailing space and tab",
                 "session_messages": 1,
                 "prompt": "give me a report of this project. \t",
                 "prompt_raw": "[{\"type\":\"text\",\"text\":\"give me a report of this project. \\t\"}]",
                 "asset_deps": ["attachments/x/image.png"]},
                {"tier": "day", "session": "cccccccc-2222-4222-8222-222222222222",
                 "session_date": "2026-01-01 01:00", "title": "emoji and quotes",
                 "session_messages": 3,
                 "prompt": "看看这个 MR：https://example.com/a/b “引号” \U0001F600 end"},
            ],
            "excluded": [{"session": "dddddddd-3333-4333-8333-333333333333",
                          "reason": "too long"}],
        }
        src_path = os.path.join(tmp, "source.json")
        write_bytes(src_path, json.dumps(source, ensure_ascii=False, indent=1).encode("utf-8"))
        loaded, src_bytes = load_source(src_path)
        check("parse the dump", loaded == source and sha256_bytes(src_bytes) == hashlib.sha256(
            read_bytes(src_path)).hexdigest())

        # --- build without a profile, twice
        dir_a, dir_b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        tasks_a, manifest_a, summary = build_corpus(loaded, src_bytes, None, empty_dir)
        write_corpus(dir_a, tasks_a, manifest_a)
        tasks_b, manifest_b, _ = build_corpus(loaded, src_bytes, None, empty_dir)
        write_corpus(dir_b, tasks_b, manifest_b)
        check("rebuild is byte-identical (tasks.jsonl)",
              read_bytes(os.path.join(dir_a, TASKS_FILE)) == read_bytes(os.path.join(dir_b, TASKS_FILE)))
        check("rebuild is byte-identical (manifest.json)",
              read_bytes(os.path.join(dir_a, MANIFEST_FILE)) == read_bytes(os.path.join(dir_b, MANIFEST_FILE)))

        lines = tasks_a.decode("utf-8").split("\n")[:-1]
        tasks = [json.loads(line) for line in lines]
        check("one line per task", len(tasks) == 3, str(len(tasks)))
        check("ordering is tier then source_session",
              [t["source_session"][:8] for t in tasks] == ["aaaaaaaa", "cccccccc", "bbbbbbbb"])
        check("id derivation",
              [t["task_id"] for t in tasks] == ["rsi-day-aaaaaaaa", "rsi-day-cccccccc", "rsi-week-bbbbbbbb"])
        check("no duplicate task ids", len({t["task_id"] for t in tasks}) == 3)
        by_id = {t["task_id"]: t for t in tasks}
        check("leading newline survives verbatim", by_id["rsi-week-bbbbbbbb"]["prompt"] == "\n帮我启动这个服务")
        check("trailing space and tab survive verbatim",
              by_id["rsi-day-aaaaaaaa"]["prompt"] == "give me a report of this project. \t")
        check("emoji and curly quotes survive verbatim",
              by_id["rsi-day-cccccccc"]["prompt"] == source["tasks"][2]["prompt"])
        check("prompt_chars is len(prompt)",
              all(t["prompt_chars"] == len(t["prompt"]) for t in tasks))
        check("prompt_sha256 is sha256 of UTF-8 prompt",
              all(t["prompt_sha256"] == hashlib.sha256(t["prompt"].encode("utf-8")).hexdigest()
                  for t in tasks))
        check("prompt_raw only when present",
              "prompt_raw" in by_id["rsi-day-aaaaaaaa"] and "prompt_raw" not in by_id["rsi-week-bbbbbbbb"]
              and "prompt_raw" not in by_id["rsi-day-cccccccc"])
        check("asset_deps copied or empty",
              by_id["rsi-day-aaaaaaaa"]["asset_deps"] == ["attachments/x/image.png"]
              and by_id["rsi-week-bbbbbbbb"]["asset_deps"] == [])
        check("keys sorted per line",
              all(json.dumps(json.loads(line), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")) == line for line in lines))
        check("LF only, no CR", b"\r" not in tasks_a and b"\r" not in manifest_a)
        check("non-ASCII kept raw", "\\u" not in tasks_a.decode("utf-8"))
        manifest = json.loads(manifest_a.decode("utf-8"))
        check("tier_counts", manifest["tier_counts"] == {"day": 2, "week": 1})
        check("task_count", manifest["task_count"] == 3)
        check("excluded preserved", manifest["excluded"] == source["excluded"])
        check("created_at copied from extracted_at", manifest["created_at"] == "2026-01-01")
        check("source_dump_sha256", manifest["source_dump_sha256"] == sha256_bytes(src_bytes))
        check("tasks_sha256", manifest["tasks_sha256"] == sha256_bytes(tasks_a))
        check("no profile -> all source_profile null with reasons",
              all(t["source_profile"] is None for t in tasks)
              and manifest["source_profile"]["null_task_count"] == 3
              and len(manifest["source_profile"]["null_reasons"]) == 3
              and manifest["source_profile"]["profiled_task_count"] == 0)

        # --- build with a synthetic rsi_signals round document
        zero_totals = {"requests": 0, "responses": 0, "request_errors": 0, "request_failures": 0,
                       "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0,
                       "reasoning_tokens": 0, "tool_calls": 0,
                       "checks": {"success": 0, "failure": 0, "running": 0, "unknown": 0},
                       "mutations": {"write": 0, "delete": 0},
                       "tasks": {"total": 0, "integrated": 0}, "unscoped_turn0_records": 0}
        live_totals = dict(zero_totals, requests=7, tool_calls=3)
        assets_a = "/somewhere/aaaaaaaa-0000-4000-8000-000000000000.assets"
        assets_c = "/somewhere/cccccccc-2222-4222-8222-222222222222.assets"
        round_doc = {
            "schema": ROUND_SCHEMA,
            "generated_at": "2026-01-02T03:04:05+00:00",
            "session_count": 2,
            "sessions": [
                {"session": "aaaaaaaa-0000-4000-8000-000000000000", "assets_dir": assets_a,
                 "session_totals": live_totals,
                 "warnings": [f"missing {assets_a}/mutation_log.jsonl"]},
                {"session": "cccccccc-2222-4222-8222-222222222222", "assets_dir": assets_c,
                 "session_totals": zero_totals,
                 "warnings": [f"missing {assets_c}/stream_outcomes.jsonl"]},
            ],
        }
        profile_path = os.path.join(tmp, "round.json")
        write_bytes(profile_path, json.dumps(round_doc, ensure_ascii=False, indent=2).encode("utf-8"))
        profile = load_profile(profile_path)
        dir_c = os.path.join(tmp, "c")
        tasks_c, manifest_c, _ = build_corpus(loaded, src_bytes, profile, empty_dir)
        write_corpus(dir_c, tasks_c, manifest_c)
        tasks_c_parsed = [json.loads(line) for line in tasks_c.decode("utf-8").split("\n")[:-1]]
        by_id_c = {t["task_id"]: t for t in tasks_c_parsed}
        prof = by_id_c["rsi-day-aaaaaaaa"]["source_profile"]
        check("profile embedded with counters and generated_at",
              prof is not None and prof["session_totals"] == live_totals
              and prof["generated_at"] == "2026-01-02T03:04:05+00:00" and prof["schema"] == ROUND_SCHEMA)
        check("profile warnings normalised (<assets>)",
              prof is not None and prof["warnings"] == ["missing <assets>/mutation_log.jsonl"])
        check("all-zero row -> null with reason",
              by_id_c["rsi-day-cccccccc"]["source_profile"] is None
              and "all-zero" in json.loads(manifest_c.decode("utf-8"))["source_profile"]["null_reasons"][
                  "cccccccc-2222-4222-8222-222222222222"])
        check("session absent from round -> null with reason",
              by_id_c["rsi-week-bbbbbbbb"]["source_profile"] is None
              and "absent" in json.loads(manifest_c.decode("utf-8"))["source_profile"]["null_reasons"][
                  "bbbbbbbb-1111-4111-8111-111111111111"])
        manifest_c_parsed = json.loads(manifest_c.decode("utf-8"))
        check("manifest source_profile counts",
              manifest_c_parsed["source_profile"]["profiled_task_count"] == 1
              and manifest_c_parsed["source_profile"]["null_task_count"] == 2
              and manifest_c_parsed["source_profile"]["generated_at"] == "2026-01-02T03:04:05+00:00")
        check("profile rebuild is byte-identical",
              build_corpus(loaded, src_bytes, load_profile(profile_path), empty_dir)[0] == tasks_c
              and build_corpus(loaded, src_bytes, load_profile(profile_path), empty_dir)[1] == manifest_c)
        # The corpus must reproduce itself once the round.json and the sessions are gone.
        tasks_e, manifest_e, _ = build_corpus(loaded, src_bytes, load_profile_from_corpus(dir_c), empty_dir)
        check("profile rebuilt from the corpus is byte-identical",
              tasks_e == tasks_c and manifest_e == manifest_c)
        check("no archived dep -> no asset_files key and an empty attachment index",
              all("asset_files" not in t for t in tasks_c_parsed)
              and manifest_c_parsed["attachments"] == {
                  "archived": [], "not_archived": [{"task_id": "rsi-day-aaaaaaaa",
                                                    "path": "attachments/x/image.png"}],
                  "archived_bytes": 0})

        # --- replay_class rule
        cases = [
            ("这个项目有TCC的组件吗？参考 /data01/AeolusLLM 项目。", "mixed", "/data01/AeolusLLM"),
            ("看看这个MR：https://example.com/x/1 为什么失败", "external", "https://example.com/x/1"),
            ("I would like to add this plugin to this agent : https://github.com/a/b", "mixed", "this agent"),
            ("帮我看看这个 era 会话：330995380 为什么", "external", "会话：330995380"),
            ("give me a detailed and formal report of this project. ", "local_repo", "this project"),
            ("帮我看看这个项目是什么。有一些相关的项目，在 home 目录下。", "mixed", "home 目录"),
            ("重点帮我看看 这个agent的 search_overflow工具\n因为 这个agent的特点是支持长会话，上下文压缩是必不可少的。",
             "local_repo", "这个agent"),
            ("请求在 req.txt 中。 logid：2026112511351331444B5943B075B5D99A", "external", "logid"),
            ("\n帮我启动这个服务", "local_repo", "这个服务"),
            ("看看下面的这2个会话：9714217e-2bcc-489e-8eb1-d3e7bae7dbe5 我发现 这个agent整体效果非常差",
             "mixed", "9714217e"),
            ("仔细review一下这个文档。 重点看表格链接", "external", "这个文档"),
            ("仔细对比下面的两个链接：https://a.b/1?trace_id=202611242208589F867E0B4714BE07C5EA 为什么",
             "external", "https://a.b/1?trace_id=202611242208589F867E0B4714BE07C5EA"),
            ("什么是二分查找？", "knowledge", "none"),
            ("修复 src/bin/a.rs 里的 bug", "local_repo", "src/bin/a.rs"),
            ("把 /data00/home/me/rust_tools/Makefile 改一下", "mixed", "/data00/home/me/rust_tools/Makefile"),
        ]
        for prompt, expected_class, token in cases:
            replay_class, reason, has_urls = classify_prompt(prompt)
            check(f"replay_class {expected_class}: {prompt[:24]!r}",
                  replay_class == expected_class and token in reason
                  and has_urls == ("http" in prompt),
                  f"got {replay_class} / {reason}")
        check("replay_class is a pure function of the prompt",
              all(classify_prompt(p) == classify_prompt(p) for p, _, _ in cases))

        # --- data errors
        bad = copy.deepcopy(source)
        bad["tasks"].append(dict(bad["tasks"][0]))
        expect_error("duplicate session rejected", lambda: validate_source(bad, "bad"), "more than once")
        bad = copy.deepcopy(source)
        bad["tasks"][0]["tier"] = "month"
        expect_error("unknown tier rejected", lambda: validate_source(bad, "bad"), "tier must be")
        bad = copy.deepcopy(source)
        bad["schema"] = "rsi_corpus_source.v2"
        expect_error("wrong schema rejected", lambda: validate_source(bad, "bad"), "schema must be")
        bad = copy.deepcopy(source)
        bad["tasks"][0]["session"] = "not-a-uuid"
        expect_error("non-UUID session rejected", lambda: validate_source(bad, "bad"), "not a UUID")
        expect_error("missing file rejected", lambda: load_source(os.path.join(tmp, "nope.json")), "cannot read")
        bad_round = os.path.join(tmp, "bad_round.json")
        write_bytes(bad_round, b'{"schema": "rsi_signals.v0"}')
        expect_error("wrong round schema rejected", lambda: load_profile(bad_round), "schema must be")

        # --- verify mode: clean corpus passes, a corrupted prompt fails
        # (its own PASS/FAIL lines are swallowed so the selftest log stays readable)
        class _Args:
            source = src_path
            corpus = dir_c
            profile = profile_path
            profile_from_corpus = None
            assets_dir = None
        with contextlib.redirect_stdout(io.StringIO()):
            verify_clean = cmd_verify(_Args())
        check("verify passes on the clean corpus", verify_clean == 0)
        dir_d = os.path.join(tmp, "d")
        os.makedirs(dir_d)
        write_bytes(os.path.join(dir_d, TASKS_FILE),
                    tasks_c.replace("帮我启动这个服务".encode("utf-8"), "帮我启动这个服务 ".encode("utf-8")))
        write_bytes(os.path.join(dir_d, MANIFEST_FILE), manifest_c)
        _Args.corpus = dir_d
        with contextlib.redirect_stdout(io.StringIO()):
            verify_corrupt = cmd_verify(_Args())
        check("verify fails on a corrupted prompt", verify_corrupt == 1)

        # --- the real CLI path (argparse wiring), not the synthetic args above
        cli_dir = os.path.join(tmp, "cli")
        with contextlib.redirect_stdout(io.StringIO()):
            rc_build = main(["--build", src_path, "--out", cli_dir, "--profile", profile_path])
        check("--build through main() exits 0 and writes the same bytes",
              rc_build == 0 and read_bytes(os.path.join(cli_dir, TASKS_FILE)) == tasks_c
              and read_bytes(os.path.join(cli_dir, MANIFEST_FILE)) == manifest_c)
        with contextlib.redirect_stdout(io.StringIO()):
            rc_verify = main(["--verify", src_path, "--corpus", cli_dir,
                              "--profile-from-corpus", cli_dir])
        check("--verify through main() exits 0", rc_verify == 0)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc_no_out = main(["--build", src_path])
            rc_both = main(["--build", src_path, "--out", cli_dir, "--profile", profile_path,
                            "--profile-from-corpus", cli_dir])
        check("--build without --out exits 2", rc_no_out == 2)
        check("--profile and --profile-from-corpus together exit 2", rc_both == 2)

        # --- archived attachments: asset_files, the manifest index, --verify integrity
        assets_dir = os.path.join(tmp, "assets")
        dep = "attachments/x/image.png"
        os.makedirs(os.path.join(assets_dir, "attachments", "x"))
        png = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 40
        write_bytes(os.path.join(assets_dir, dep), png)
        expected_record = {"path": dep, "sha256": sha256_bytes(png), "bytes": len(png)}
        dir_f = os.path.join(tmp, "f")
        tasks_f, manifest_f, _ = build_corpus(loaded, src_bytes, profile, assets_dir)
        write_corpus(dir_f, tasks_f, manifest_f)
        by_id_f = {t["task_id"]: t for t in
                   (json.loads(line) for line in tasks_f.decode("utf-8").split("\n")[:-1])}
        check("asset_files recorded for the archived dep",
              by_id_f["rsi-day-aaaaaaaa"].get("asset_files") == [expected_record])
        check("asset_files absent on tasks without an archived dep",
              all("asset_files" not in by_id_f[i] for i in ("rsi-day-cccccccc", "rsi-week-bbbbbbbb")))
        check("only the dep-bearing task line differs from the no-asset build",
              [l for l in tasks_f.split(b"\n") if b"rsi-day-aaaaaaaa" not in l]
              == [l for l in tasks_c.split(b"\n") if b"rsi-day-aaaaaaaa" not in l])
        manifest_f_parsed = json.loads(manifest_f.decode("utf-8"))
        check("manifest.attachments indexes archived files",
              manifest_f_parsed["attachments"] == {
                  "archived": [dict(task_id="rsi-day-aaaaaaaa", **expected_record)],
                  "not_archived": [], "archived_bytes": len(png)})
        check("asset_files rebuild is byte-identical",
              build_corpus(loaded, src_bytes, load_profile_from_corpus(dir_f), assets_dir)[0] == tasks_f)

        class _V:
            source = src_path
            corpus = dir_f
            profile = profile_path
            profile_from_corpus = None
        # Assigned outside the class body: `assets_dir = assets_dir` there would
        # resolve the right-hand side in the class namespace and raise NameError.
        _V.assets_dir = assets_dir

        def verify_quietly() -> int:
            with contextlib.redirect_stdout(io.StringIO()):
                return cmd_verify(_V())

        archived = os.path.join(dir_f, dep)
        os.makedirs(os.path.dirname(archived))
        write_bytes(archived, png)
        check("verify passes with a matching archived attachment", verify_quietly() == 0)
        write_bytes(archived, png[:-1] + bytes([png[-1] ^ 1]))  # same size, other content
        check("verify fails on a corrupted attachment (sha256)", verify_quietly() == 1)
        write_bytes(archived, png[:-1])  # truncated
        check("verify fails on a truncated attachment (bytes)", verify_quietly() == 1)
        os.unlink(archived)
        check("verify fails on a missing attachment", verify_quietly() == 1)
        write_bytes(archived, png)
        write_bytes(os.path.join(dir_f, "attachments", "x", "orphan.bin"), b"stray")
        check("verify fails on an unrecorded file under attachments/", verify_quietly() == 1)
        os.unlink(os.path.join(dir_f, "attachments", "x", "orphan.bin"))
        # A dep that is in the corpus but was built without the assets dir is inconsistent.
        dir_h = os.path.join(tmp, "h")
        tasks_h, manifest_h, _ = build_corpus(loaded, src_bytes, profile, empty_dir)
        write_corpus(dir_h, tasks_h, manifest_h)
        os.makedirs(os.path.join(dir_h, "attachments", "x"))
        write_bytes(os.path.join(dir_h, dep), png)
        _V.corpus, _V.assets_dir = dir_h, empty_dir
        check("verify fails when an archived dep has no asset_files record", verify_quietly() == 1)

        # Path safety: a dep must never climb out of the assets dir.
        bad_dep = copy.deepcopy(loaded)
        bad_dep["tasks"][1]["asset_deps"] = ["../escape.png"]
        expect_error("asset_deps with '..' rejected",
                     lambda: build_corpus(bad_dep, src_bytes, None, assets_dir), "'..'")
        bad_dep = copy.deepcopy(loaded)
        bad_dep["tasks"][1]["asset_deps"] = ["/etc/passwd"]
        expect_error("absolute asset_deps rejected",
                     lambda: build_corpus(bad_dep, src_bytes, None, assets_dir), "relative")

        # CLI: --assets-dir, the default (the dump's own directory), and a bad dir.
        dir_i = os.path.join(tmp, "i")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = main(["--build", src_path, "--out", dir_i, "--profile", profile_path,
                       "--assets-dir", assets_dir])
        check("--assets-dir through main()", rc == 0
              and read_bytes(os.path.join(dir_i, TASKS_FILE)) == tasks_f)
        with_dump = os.path.join(tmp, "withdump")
        os.makedirs(os.path.join(with_dump, "attachments", "x"))
        write_bytes(os.path.join(with_dump, "source.json"), src_bytes)
        write_bytes(os.path.join(with_dump, dep), png)
        dir_j = os.path.join(tmp, "j")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = main(["--build", os.path.join(with_dump, "source.json"), "--out", dir_j,
                       "--profile", profile_path])
        check("assets default to the dump's directory", rc == 0
              and read_bytes(os.path.join(dir_j, TASKS_FILE)) == tasks_f)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = main(["--build", src_path, "--out", dir_i, "--assets-dir", os.path.join(tmp, "nope")])
        check("nonexistent --assets-dir exits 2", rc == 2)

        # --- --dump: a synthetic session store, a stand-in rsi_signals, --merge
        store = os.path.join(tmp, "store.sessions")
        os.makedirs(store)
        today = datetime.date.today()
        yesterday = today - datetime.timedelta(days=1)
        window = ["--since", yesterday.isoformat(), "--until", today.isoformat()]

        def at(day: datetime.date, hour: int) -> int:
            return int(datetime.datetime(day.year, day.month, day.day, hour).timestamp())

        def make_session(session: str, rows: List[Tuple[str, Any, Optional[str], int]],
                         title: Optional[str] = None, outcomes: Optional[int] = None) -> str:
            """A session database with the runtime's `messages` / `meta` tables
            (content stored JSON-encoded as the runtime does). outcomes=None
            means no assets dir; otherwise one with that many outcome lines."""
            path = os.path.join(store, session + ".sqlite")
            con = sqlite3.connect(path)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "role TEXT NOT NULL, content TEXT NOT NULL, tool_calls TEXT, "
                        "tool_call_id TEXT, reasoning_content TEXT, source_model TEXT, "
                        "created_at INTEGER NOT NULL)")
            con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, "
                        "created_at INTEGER NOT NULL)")
            con.executemany(
                "INSERT INTO messages(role, content, reasoning_content, created_at) VALUES (?, ?, ?, ?)",
                [(role, json.dumps(content, ensure_ascii=False), reasoning, created)
                 for role, content, reasoning, created in rows])
            if title is not None:
                con.execute("INSERT INTO meta(key, value, created_at) VALUES ('session_title', ?, 0)",
                            (title,))
            con.commit()
            con.close()
            if outcomes is not None:
                os.makedirs(os.path.join(store, session + ".assets"))
                write_bytes(os.path.join(store, session + ".assets", "stream_outcomes.jsonl"),
                            b"{}\n" * outcomes)
            return path

        def append_user(session: str, text: str, created: int) -> None:
            con = sqlite3.connect(os.path.join(store, session + ".sqlite"))
            con.execute("INSERT INTO messages(role, content, created_at) VALUES ('user', ?, ?)",
                        (json.dumps(text), created))
            con.commit()
            con.close()

        fake_bin = os.path.join(tmp, "fake_rsi_signals.py")
        write_bytes(fake_bin, (f"#!{sys.executable}\n" + FAKE_SIGNALS).encode("utf-8"))
        os.chmod(fake_bin, 0o755)

        def run_dump(*argv: str) -> Tuple[int, str, str]:
            """--dump over the synthetic store; returns (exit code, stdout, stderr)."""
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = main(["--dump", "--store", store, "--signals-bin", fake_bin, *argv])
            return rc, out.getvalue(), err.getvalue()

        def tasks_of(path: str) -> Dict[str, Dict[str, Any]]:
            doc = json.loads(read_bytes(path).decode("utf-8"))
            return {task["session"]: task for task in doc["tasks"]}

        sid_edges = "aaaaaaaa-0000-4000-8000-000000000000"
        sid_attach = "bbbbbbbb-1111-4111-8111-111111111111"
        sid_zero = "cccccccc-2222-4222-8222-222222222222"
        sid_stub = "dddddddd-3333-4333-8333-333333333333"
        sid_synthetic = "eeeeeeee-4444-4444-8444-444444444444"
        sid_blank = "ffffffff-5555-4555-8555-555555555555"
        sid_attach_only = "01234567-6666-4666-8666-666666666666"
        sid_old = "89abcdef-7777-4777-8777-777777777777"
        sid_empty = "fedcba98-8888-4888-8888-888888888888"
        sid_new = "12345678-9999-4999-8999-999999999999"
        sid_new2 = "23456789-9999-4999-8999-999999999999"
        edges_prompt = "  keep the edges \t"
        attach_raw = json.dumps([
            {"type": "reference", "kind": "image", "name": "x.png", "asset": "attachments/s/x.png"},
            {"type": "text", "text": "\nfirst"}, {"type": "text", "text": "second "}],
            ensure_ascii=False)
        make_session(sid_edges, [("user", "side note", SYNTHETIC_USER_ORIGIN, at(yesterday, 10)),
                                 ("user", edges_prompt, None, at(yesterday, 10)),
                                 ("assistant", "ok", None, at(yesterday, 10))], "edges", outcomes=2)
        make_session(sid_attach, [("user", json.loads(attach_raw), None, at(yesterday, 11))], "attachment")
        make_session(sid_zero, [("user", "zero counters", None, at(today, 9))], "zero", outcomes=0)
        make_session(sid_stub, [("user", '[[PRESERVED_CONTENT_STUB_V1]]{"kind":"user"}', None, at(today, 8)),
                                ("user", "after a stub", None, at(today, 8))], "stub", outcomes=1)
        make_session(sid_synthetic, [("user", "handoff", SYNTHETIC_USER_ORIGIN, at(today, 7))])
        make_session(sid_blank, [("user", "   ", None, at(today, 7))])
        make_session(sid_attach_only, [("user", [{"type": "reference", "kind": "image",
                                                  "asset": "attachments/s/y.png"}], None, at(today, 7))])
        make_session(sid_old, [("user", "old session", None,
                               at(today - datetime.timedelta(days=30), 12))])
        make_session(sid_empty, [])
        write_bytes(os.path.join(store, "dc-discuss-abc.sqlite"), b"not a session")
        write_bytes(os.path.join(store, sid_edges + ".proc-1.sqlite"), b"not a session")

        d_a, d_b, d_c = (os.path.join(tmp, name) for name in ("dump_a.json", "dump_b.json", "dump_c.json"))
        rc, out, err = run_dump(*window, "--out", d_a)
        data_a = read_bytes(d_a) if rc == 0 else b""
        doc_a = json.loads(data_a.decode("utf-8")) if data_a else {}
        check("--dump through main() scans only <uuid>.sqlite and exits 0",
              rc == 0 and "scanned 9 session databases" in out and "2 other *.sqlite files ignored" in out,
              f"rc={rc} {out} {err}")
        check("window keeps 4 sessions, excludes 3, leaves the rest out",
              [t["session"] for t in doc_a.get("tasks", [])] == [sid_edges, sid_attach, sid_stub, sid_zero]
              and {e["session"] for e in doc_a.get("excluded", [])}
              == {sid_synthetic, sid_blank, sid_attach_only})
        edges = tasks_of(d_a).get(sid_edges, {}) if rc == 0 else {}
        check("first real user prompt is verbatim (synthetic side-note skipped, edges kept)",
              edges.get("prompt") == edges_prompt and "prompt_raw" not in edges
              and edges.get("session_messages") == 3 and edges.get("title") == "edges"
              and edges.get("session_date") == f"{yesterday.isoformat()} 10:00"
              and edges.get("tier") == "day")
        check("source_profile frozen with generated_at null",
              edges.get("source_profile") == {"schema": ROUND_SCHEMA, "generated_at": None,
                                              "session_totals": {"requests": 2, "tool_calls": 4},
                                              "warnings": []})
        attach = tasks_of(d_a).get(sid_attach, {}) if rc == 0 else {}
        check("array content: text parts joined with LF untrimmed, prompt_raw and asset_deps kept",
              attach.get("prompt") == "\nfirst\nsecond " and attach.get("prompt_raw") == attach_raw
              and attach.get("asset_deps") == ["attachments/s/x.png"])
        check("session without an assets dir -> null profile with the reason",
              attach.get("source_profile") is None
              and "no assets directory" in attach.get("source_profile_reason", ""))
        zero = tasks_of(d_a).get(sid_zero, {}) if rc == 0 else {}
        check("all-zero totals are frozen as reported (the build turns them into null)",
              (zero.get("source_profile") or {}).get("session_totals") == {"requests": 0, "tool_calls": 0})
        check("preserved-content stub skipped, next user row taken",
              tasks_of(d_a).get(sid_stub, {}).get("prompt") == "after a stub")
        reasons = {e["session"]: e["reason"] for e in doc_a.get("excluded", [])}
        check("exclusions carry a reason",
              "1 synthetic" in reasons.get(sid_synthetic, "") and "1 blank" in reasons.get(sid_blank, "")
              and "1 attachment-only" in reasons.get(sid_attach_only, ""))
        check("exclusion entries carry exactly the documented keys",
              all(set(e) == set(EXCLUDED_KEYS) for e in doc_a.get("excluded", [])))
        check("extracted_at is the newest task date; extractor and window recorded",
              doc_a.get("extracted_at") == today.isoformat() and doc_a.get("extractor") == DUMP_EXTRACTOR
              and f"--since {yesterday.isoformat()} --until {today.isoformat()}"
              in doc_a.get("selection_policy", ""))
        text_a = data_a.decode("utf-8")
        check("no machine path in the dump", tmp not in text_a and store not in text_a)
        check("dump is sorted-key, ensure_ascii=False JSON with LF", dump_json(doc_a) == data_a)

        rc, out, _ = run_dump("--days", "1", "--out", d_b)
        doc_days = json.loads(read_bytes(d_b).decode("utf-8")) if rc == 0 else {}
        check("--days 1 keeps only sessions dated today",
              rc == 0 and [t["session"] for t in doc_days.get("tasks", [])] == [sid_stub, sid_zero]
              and f"--days 1 ({today.isoformat()}..{today.isoformat()})" in doc_days.get("selection_policy", ""))
        os.unlink(d_b)
        rc, _, _ = run_dump("--days", "2", "--out", d_b)
        doc_days2 = json.loads(read_bytes(d_b).decode("utf-8")) if rc == 0 else {}
        # The window label is recorded in selection_policy, so only the tasks
        # and exclusions are compared with the explicit two-day window.
        check("--days 2 selects the same sessions as the explicit two-day window",
              rc == 0 and doc_days2.get("tasks") == doc_a.get("tasks")
              and doc_days2.get("excluded") == doc_a.get("excluded"))
        os.unlink(d_b)
        rc, _, _ = run_dump(*window, "--out", d_b)
        check("second dump over an unchanged store is byte-identical", rc == 0 and read_bytes(d_b) == data_a)

        # --- no window flag (the default): every session in the store, whatever
        # its date; a fork copies the parent's first message and is deduped
        sid_dup = "3456789a-9999-4999-8999-999999999999"
        make_session(sid_dup, [("user", "old session", None,
                               at(today - datetime.timedelta(days=29), 12))], "fork")
        os.unlink(d_b)
        rc, out, err = run_dump("--out", d_b)
        doc_all = json.loads(read_bytes(d_b).decode("utf-8")) if rc == 0 else {}
        reasons_all = {e["session"]: e["reason"] for e in doc_all.get("excluded", [])}
        check("no window flag scans every session, whatever its date",
              rc == 0 and [t["session"] for t in doc_all.get("tasks", [])]
              == [sid_old, sid_edges, sid_attach, sid_stub, sid_zero]
              and set(reasons_all) == {sid_synthetic, sid_blank, sid_attach_only, sid_empty, sid_dup},
              f"rc={rc} {out} {err}")
        check("a session with no messages fails closed under excluded (no window)",
              reasons_all.get(sid_empty) == "no user message"
              and {e["session"]: e["session_date"] for e in doc_all.get("excluded", [])}.get(sid_empty) == "")
        check("a duplicate first prompt is excluded, naming its keeper (global, not per tier)",
              sid_dup not in {t["session"] for t in doc_all.get("tasks", [])}
              and reasons_all.get(sid_dup)
              == f"first prompt duplicates {sid_old} (rsi-day-{sid_old[:8]}); one task per prompt")
        check("exclusion entries still carry exactly the documented keys",
              all(set(e) == set(EXCLUDED_KEYS) for e in doc_all.get("excluded", [])))
        check("selection_policy describes the all-sessions default and the global dedup",
              "every session in the store, no window" in doc_all.get("selection_policy", "")
              and "dedup is global across the whole dump, not per tier" in doc_all.get("selection_policy", "")
              and "window --" not in doc_all.get("selection_policy", ""))
        check("extracted_at is still the newest task date with no window",
              doc_all.get("extracted_at") == today.isoformat())
        data_all = read_bytes(d_b)
        os.unlink(d_b)
        rc, _, _ = run_dump("--out", d_b)
        check("second no-window dump over an unchanged store is byte-identical",
              rc == 0 and read_bytes(d_b) == data_all)
        rc, out, _ = run_dump("--out", d_b, "--merge")
        check("--merge of an unchanged no-window scan keeps every task and exclusion",
              rc == 0 and "0 added, 5 replaced (5 unchanged), 0 kept" in out
              and json.loads(read_bytes(d_b).decode("utf-8")).get("tasks") == doc_all.get("tasks")
              and json.loads(read_bytes(d_b).decode("utf-8")).get("excluded") == doc_all.get("excluded"), out)

        # an unreadable database is skipped with a warning, never fatal
        sid_garbage = "abcd1234-0000-4000-8000-000000000000"
        write_bytes(os.path.join(store, sid_garbage + ".sqlite"), b"not a database")
        os.unlink(d_b)
        rc, out, err = run_dump(*window, "--out", d_b)
        check("an unreadable database is skipped with a warning",
              rc == 0 and "1 unreadable" in out and sid_garbage in err and read_bytes(d_b) == data_a,
              f"rc={rc} {out} {err}")
        os.unlink(os.path.join(store, sid_garbage + ".sqlite"))

        # --merge: unchanged store, idempotent, refuses to overwrite without it
        rc, out, _ = run_dump(*window, "--out", d_a, "--merge")
        merged_a = read_bytes(d_a)
        doc_m = json.loads(merged_a.decode("utf-8"))
        check("--merge over an unchanged store keeps every task and exclusion",
              rc == 0 and "0 added, 4 replaced (4 unchanged), 0 kept" in out
              and doc_m["tasks"] == doc_a["tasks"] and doc_m["excluded"] == doc_a["excluded"]
              and MERGE_NOTE_KEY in doc_m["selection_policy"], out)
        rc, out, _ = run_dump(*window, "--out", d_a, "--merge")
        check("second --merge is byte-identical (counts go to stdout, not the dump)",
              rc == 0 and read_bytes(d_a) == merged_a)
        rc, _, _ = run_dump(*window, "--out", d_a)
        check("--dump refuses an existing --out without --merge",
              rc == 2 and read_bytes(d_a) == merged_a)

        os.unlink(d_b)
        rc, out, _ = run_dump(*window, "--out", d_b, "--exclude", sid_zero)
        doc_x = json.loads(read_bytes(d_b).decode("utf-8")) if rc == 0 else {}
        check("--exclude lists the session with its reason",
              rc == 0 and sid_zero not in {t["session"] for t in doc_x.get("tasks", [])}
              and {e["session"]: e["reason"] for e in doc_x.get("excluded", [])}.get(sid_zero)
              == "excluded by --exclude")
        rc, out, _ = run_dump(*window, "--out", d_a, "--merge", "--exclude", sid_zero)
        check("a fresh exclusion never overrides an archived task",
              rc == 0 and "1 exclusions overridden" in out and read_bytes(d_a) == merged_a, out)
        os.unlink(d_b)
        rc, _, _ = run_dump(*window, "--out", d_b, "--no-profile")
        doc_n = json.loads(read_bytes(d_b).decode("utf-8")) if rc == 0 else {}
        check("--no-profile nulls every profile with the reason",
              rc == 0 and all(t["source_profile"] is None and "--no-profile" in t["source_profile_reason"]
                              for t in doc_n.get("tasks", [])))

        failing_bin = os.path.join(tmp, "failing_rsi_signals.py")
        write_bytes(failing_bin, f"#!{sys.executable}\nimport sys\nsys.stderr.write('boom')\nsys.exit(1)\n"
                   .encode("utf-8"))
        os.chmod(failing_bin, 0o755)
        rc, _, err = run_dump(*window, "--out", d_c, "--signals-bin", os.path.join(tmp, "missing_bin"))
        check("missing --signals-bin exits 2 and writes nothing", rc == 2 and not os.path.exists(d_c))
        rc, _, err = run_dump(*window, "--out", d_c, "--signals-bin", failing_bin)
        check("a failing rsi_signals round exits 2 and writes nothing",
              rc == 2 and "exited with 1" in err and not os.path.exists(d_c))
        future = (today + datetime.timedelta(days=30)).isoformat()
        rc, _, _ = run_dump("--since", future, "--out", d_c)
        check("an empty window dumps nothing (exit 2)", rc == 2 and not os.path.exists(d_c))
        rc, out, _ = run_dump("--since", future, "--out", d_a, "--merge")
        check("--merge over an empty window leaves the dump untouched",
              rc == 0 and "left untouched" in out and read_bytes(d_a) == merged_a, out)
        for name, argv in [
                ("--days 0", ["--days", "0", "--out", d_c]),
                ("--days with --since", ["--days", "1", "--since", today.isoformat(), "--out", d_c]),
                ("--since after --until", ["--since", today.isoformat(), "--until", yesterday.isoformat(),
                                           "--out", d_c]),
                ("malformed --since", ["--since", "2026-13-01", "--out", d_c]),
                ("--exclude without a UUID", [*window, "--exclude", "nope", "--out", d_c]),
                ("--merge without a dump at --out", [*window, "--out", d_c, "--merge"])]:
            rc, _, err = run_dump(*argv)
            check(f"{name} exits 2", rc == 2 and not os.path.exists(d_c), err)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc_no_out = main(["--dump", "--days", "1"])
            rc_no_store = main(["--dump", "--days", "1", "--out", d_c, "--store", os.path.join(tmp, "nope")])
        check("--dump without --out exits 2", rc_no_out == 2)
        check("--dump with a missing --store exits 2", rc_no_store == 2)

        # new session -> added; updated session -> replaced
        make_session(sid_new, [("user", "a brand new task", None, at(today, 12))], "new", outcomes=3)
        rc, out, _ = run_dump(*window, "--out", d_a, "--merge")
        check("a new session is added by --merge",
              rc == 0 and "1 added, 4 replaced (4 unchanged), 0 kept" in out
              and len(tasks_of(d_a)) == 5 and sid_new in tasks_of(d_a), out)
        append_user(sid_edges, "a second turn", at(today, 13))
        rc, out, _ = run_dump(*window, "--out", d_a, "--merge")
        edges_m = tasks_of(d_a).get(sid_edges, {})
        check("an updated session is replaced (new message count and date)",
              rc == 0 and "0 added, 5 replaced (4 unchanged), 0 kept" in out
              and edges_m.get("session_messages") == 4
              and edges_m.get("session_date") == f"{today.isoformat()} 13:00", out)

        # deleted source: moved aside, so the dump alone has to carry the task
        aside = os.path.join(tmp, "aside")
        os.makedirs(aside)
        for suffix in (".sqlite", ".assets"):
            shutil.move(os.path.join(store, sid_edges + suffix), os.path.join(aside, sid_edges + suffix))
        rc, out, _ = run_dump(*window, "--out", d_a, "--merge")
        check("a deleted source session is kept verbatim by --merge",
              rc == 0 and "0 added, 4 replaced (4 unchanged), 1 kept" in out
              and tasks_of(d_a).get(sid_edges) == edges_m, out)
        merged_del = read_bytes(d_a)
        dir_k, dir_k2 = os.path.join(tmp, "k"), os.path.join(tmp, "k2")
        with contextlib.redirect_stdout(io.StringIO()):
            rc_build = main(["--build", d_a, "--out", dir_k])
            rc_verify = main(["--verify", d_a, "--corpus", dir_k])
            rc_build2 = main(["--build", d_a, "--out", dir_k2, "--profile-from-corpus", dir_k])
        check("a dump whose source session is gone still builds and verifies",
              rc_build == 0 and rc_verify == 0 and rc_build2 == 0
              and read_bytes(os.path.join(dir_k2, TASKS_FILE)) == read_bytes(os.path.join(dir_k, TASKS_FILE)))
        built = {t["source_session"]: t for t in
                 (json.loads(line) for line in read_bytes(os.path.join(dir_k, TASKS_FILE))
                  .decode("utf-8").split("\n")[:-1])}
        manifest_k = json.loads(read_bytes(os.path.join(dir_k, MANIFEST_FILE)).decode("utf-8"))
        check("--build embeds the frozen profile and the dump's null reasons",
              built[sid_edges]["source_profile"]["session_totals"] == {"requests": 2, "tool_calls": 4}
              and built[sid_edges]["source_profile"]["generated_at"] is None
              and built[sid_zero]["source_profile"] is None
              and "all-zero session_totals frozen in the dump"
              in manifest_k["source_profile"]["null_reasons"][sid_zero]
              and "no assets directory" in manifest_k["source_profile"]["null_reasons"][sid_attach]
              and manifest_k["source_profile"]["generated_at"] is None)
        round_for_dump = {"schema": ROUND_SCHEMA, "generated_at": "2026-01-02T03:04:05+00:00",
                          "session_count": 1,
                          "sessions": [{"session": sid_new, "assets_dir": "/somewhere/x.assets",
                                        "session_totals": {"requests": 99}, "warnings": []}]}
        round_dump_path = os.path.join(tmp, "round_dump.json")
        write_bytes(round_dump_path, json.dumps(round_for_dump).encode("utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):
            rc_round = main(["--build", d_a, "--out", os.path.join(tmp, "k3"), "--profile", round_dump_path])
        built_r = {t["source_session"]: t for t in
                   (json.loads(line) for line in read_bytes(os.path.join(tmp, "k3", TASKS_FILE))
                    .decode("utf-8").split("\n")[:-1])}
        check("--profile overrides the frozen profile for the sessions it lists, frozen wins for the rest",
              rc_round == 0
              and built_r[sid_new]["source_profile"]["session_totals"] == {"requests": 99}
              and built_r[sid_new]["source_profile"]["generated_at"] == "2026-01-02T03:04:05+00:00"
              and built_r[sid_edges]["source_profile"]["session_totals"] == {"requests": 2, "tool_calls": 4}
              and built_r[sid_edges]["source_profile"]["generated_at"] is None)

        # duplicates: a previous dump listing a session twice, two databases for one session
        dup = copy.deepcopy(doc_m)
        dup["tasks"].append(dict(dup["tasks"][0]))
        write_bytes(d_c, dump_json(dup))
        rc, _, err = run_dump(*window, "--out", d_c, "--merge")
        check("--merge refuses a previous dump that lists a session twice",
              rc == 2 and "more than once" in err and read_bytes(d_c) == dump_json(dup), err)
        os.unlink(d_c)
        shutil.copy(os.path.join(store, sid_attach + ".sqlite"),
                    os.path.join(store, sid_attach.upper() + ".sqlite"))
        rc, _, err = run_dump(*window, "--out", d_c)
        check("two databases for one session (case variant) exit 2",
              rc == 2 and "two databases" in err and not os.path.exists(d_c), err)
        os.unlink(os.path.join(store, sid_attach.upper() + ".sqlite"))

        # a session that gained a usable prompt becomes a task; its exclusion goes
        append_user(sid_synthetic, "now a real prompt", at(today, 14))
        rc, out, _ = run_dump(*window, "--out", d_a, "--merge")
        doc_p = json.loads(read_bytes(d_a).decode("utf-8"))
        check("a session that gained a usable prompt becomes a task and loses its exclusion",
              rc == 0 and "1 added, 4 replaced (4 unchanged), 1 kept" in out
              and sid_synthetic in {t["session"] for t in doc_p["tasks"]}
              and sid_synthetic not in {e["session"] for e in doc_p["excluded"]}, out)
        os.unlink(d_b)
        rc, _, _ = run_dump(*window, "--out", d_b, "--tier", "week")
        check("--tier labels every task of a fresh dump",
              rc == 0 and {t["tier"] for t in tasks_of(d_b).values()} == {"week"})
        make_session(sid_new2, [("user", "a weekly task", None, at(today, 15))], "new2")
        rc, _, _ = run_dump(*window, "--out", d_a, "--merge", "--tier", "week")
        tiers = {session: task["tier"] for session, task in tasks_of(d_a).items()}
        check("--merge keeps the archived tier of a replaced session and applies --tier to new ones",
              rc == 0 and tiers[sid_new2] == "week" and tiers[sid_edges] == "day"
              and tiers[sid_new] == "day")

        # --- self-referential sessions: a proposer session and --exclude-self
        sid_proposer = PROPOSER_SESSION_PREFIX + "-20260101-000000"
        sid_self = "99999999-1111-4111-8111-111111111111"
        check("self_reference_reason: the proposer prefix (any case) and the --exclude-self ids, nothing else",
              self_reference_reason("RSI-PROPOSE-20261203-125503", set()) is not None
              and self_reference_reason(sid_self, {sid_self}) is not None
              and self_reference_reason(sid_self, set()) is None
              and self_reference_reason(sid_edges, set()) is None)
        rc, out_base, _ = run_dump(*window, "--out", d_c)
        base = json.loads(read_bytes(d_c).decode("utf-8")) if rc == 0 else {}
        scanned = re.search(r"scanned (\d+) session databases .*?\((\d+) other", out_base)
        make_session(sid_proposer, [("user", "propose a candidate", None, at(today, 16))],
                     "proposer", outcomes=1)
        make_session(sid_self, [("user", "the session that runs the loop", None, at(today, 17))],
                     "live", outcomes=1)
        os.unlink(d_c)
        rc, out, err = run_dump(*window, "--out", d_c)
        doc = json.loads(read_bytes(d_c).decode("utf-8")) if rc == 0 else {}
        reasons = {e["session"]: e["reason"] for e in doc.get("excluded", [])}
        rescanned = re.search(r"scanned (\d+) session databases .*?\((\d+) other", out)
        check("a proposer session is scanned and listed under excluded with the rule's reason, never a task",
              rc == 0 and sid_proposer not in {t["session"] for t in doc.get("tasks", [])}
              and "self-referential session" in reasons.get(sid_proposer, "")
              and PROPOSER_SESSION_PREFIX in reasons.get(sid_proposer, "")
              and {t["session"] for t in doc.get("tasks", [])}
              == {t["session"] for t in base.get("tasks", [])} | {sid_self}
              and set(reasons) == {e["session"] for e in base.get("excluded", [])} | {sid_proposer},
              f"rc={rc} {out} {err}")
        check("the proposer database counts as scanned, not as ignored",
              scanned is not None and rescanned is not None
              and int(rescanned.group(1)) == int(scanned.group(1)) + 2
              and int(rescanned.group(2)) == int(scanned.group(2)), f"{out_base} -> {out}")
        os.unlink(d_c)
        rc, out, _ = run_dump(*window, "--out", d_c, "--exclude-self", sid_self)
        doc = json.loads(read_bytes(d_c).decode("utf-8")) if rc == 0 else {}
        reasons = {e["session"]: e["reason"] for e in doc.get("excluded", [])}
        check("--exclude-self lists the session with the reason naming the rule; the tasks are the baseline's",
              rc == 0 and doc.get("tasks") == base.get("tasks")
              and "self-referential session" in reasons.get(sid_self, "")
              and "--exclude-self" in reasons.get(sid_self, "")
              and set(reasons) == {e["session"] for e in base.get("excluded", [])} | {sid_proposer, sid_self},
              f"rc={rc} {out}")
        check("self-reference exclusions carry exactly the documented keys",
              all(set(e) == set(EXCLUDED_KEYS) for e in doc.get("excluded", [])
                  if e["session"] in (sid_proposer, sid_self)))
        check("selection_policy names the self-reference rule",
              "self-referential sessions" in doc.get("selection_policy", "")
              and PROPOSER_SESSION_PREFIX in doc.get("selection_policy", ""))
        os.unlink(d_c)
        rc, _, err = run_dump(*window, "--out", d_c, "--exclude-self", "00000000-0000-4000-8000-000000000000")
        check("an --exclude-self id that names no session warns on stderr and still dumps",
              rc == 0 and "--exclude-self 00000000-0000-4000-8000-000000000000" in err
              and "matches no session database" in err, f"rc={rc} {err}")
        os.unlink(d_c)
        rc, _, err = run_dump(*window, "--out", d_c, "--exclude-self", "nope")
        check("--exclude-self without a UUID exits 2", rc == 2 and "--exclude-self" in err, err)
        # The merge invariant is unchanged: an archived task survives a fresh
        # self-reference exclusion, so a dump that already carries the live
        # session needs a fresh --out, not --merge.
        rc, _, _ = run_dump(*window, "--out", d_c)
        archived = json.loads(read_bytes(d_c).decode("utf-8")) if rc == 0 else {}
        rc, out, _ = run_dump(*window, "--out", d_c, "--merge", "--exclude-self", sid_self)
        merged = json.loads(read_bytes(d_c).decode("utf-8")) if rc == 0 else {}
        check("--merge keeps an archived task that --exclude-self names (a fresh exclusion never overrides a task)",
              rc == 0 and "1 exclusions overridden" in out
              and merged.get("tasks") == archived.get("tasks")
              and merged.get("excluded") == archived.get("excluded")
              and sid_self in {t["session"] for t in merged.get("tasks", [])}, out)
    finally:
        # Only files this test created, under the temp dir it created.
        for root, _, files in os.walk(tmp):
            for name in files:
                try:
                    os.unlink(os.path.join(root, name))
                except OSError:
                    pass
        for root, dirs, _ in os.walk(tmp, topdown=False):
            for name in dirs:
                try:
                    os.rmdir(os.path.join(root, name))
                except OSError:
                    pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass

    return report(results, "selftest")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rsi_corpus.py",
        description="Deterministic builder for the RSI task corpus (see the module header).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dump", action="store_true",
                      help="scan the session store read-only and write a fresh dump to --out")
    mode.add_argument("--build", metavar="SOURCE.json", help="regenerate tasks.jsonl + manifest.json")
    mode.add_argument("--verify", metavar="SOURCE.json", help="check a built corpus against the dump")
    mode.add_argument("--selftest", action="store_true", help="offline checks on synthetic fixtures")
    parser.add_argument("--out", metavar="PATH",
                        help="output directory for --build; dump file for --dump")
    parser.add_argument("--corpus", metavar="DIR", help="built corpus directory for --verify")
    parser.add_argument("--profile", metavar="ROUND.json",
                        help="saved stdout of `rsi_signals round --manifest <tmp> --pretty`")
    parser.add_argument("--profile-from-corpus", metavar="DIR",
                        help="reuse the profile embedded in a previously built corpus directory")
    parser.add_argument("--assets-dir", metavar="DIR",
                        help="where asset_deps paths are looked up (default: the dump's own directory)")
    parser.add_argument("--store", metavar="DIR", default=DEFAULT_STORE,
                        help="--dump: session store root (default: %(default)s)")
    parser.add_argument("--days", type=int, metavar="N",
                        help="--dump window: last message dated today or the previous N-1 days")
    parser.add_argument("--since", metavar="YYYY-MM-DD",
                        help="--dump window: last message dated on or after this day")
    parser.add_argument("--until", metavar="YYYY-MM-DD",
                        help="--dump window: last message dated on or before this day")
    parser.add_argument("--tier", choices=TIERS, default="day",
                        help="--dump: tier label for new tasks (default: %(default)s)")
    parser.add_argument("--merge", action="store_true",
                        help="--dump: merge into the existing dump at --out (archived tasks survive)")
    parser.add_argument("--exclude", metavar="UUID", action="append", default=[],
                        help="--dump: list this session under excluded (repeatable)")
    parser.add_argument("--exclude-self", metavar="UUID", action="append", default=[],
                        help="--dump: list this session under excluded as self-referential: the session "
                             "running the RSI loop itself (repeatable)")
    parser.add_argument("--signals-bin", metavar="PATH", default=DEFAULT_SIGNALS_BIN,
                        help="--dump: rsi_signals binary (default: %(default)s)")
    parser.add_argument("--no-profile", action="store_true",
                        help="--dump: skip the rsi_signals round (source_profile null)")
    args = parser.parse_args(argv)
    # `--build` / `--verify` carry the dump path; the handlers read one name.
    args.source = args.build or args.verify
    try:
        if args.dump:
            if not args.out:
                fail("--dump needs --out <file>")
            return cmd_dump(args)
        if args.build:
            if not args.out:
                fail("--build needs --out <dir>")
            return cmd_build(args)
        if args.verify:
            if not args.corpus:
                fail("--verify needs --corpus <dir>")
            return cmd_verify(args)
        return cmd_selftest(args)
    except CorpusError as error:
        print(f"rsi_corpus: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
