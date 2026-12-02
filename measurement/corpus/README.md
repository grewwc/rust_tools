# RSI task corpus (`measurement/corpus`)

Frozen, replayable task corpus for RSI evaluation in `rust_tools`.

| File | What it is |
|---|---|
| `tasks.jsonl` | one `rsi_task.v1` object per line: the first user prompt of a selected agent session, verbatim, plus derived metadata and a snapshot of that session's outcome counters |
| `manifest.json` | one `rsi_corpus.v1` document: provenance, counts, hashes, the exclusion list, the `replay_class` rule, how the counter snapshot was taken, and the `attachments` index |
| `source_dump.json` | the archived `rsi_corpus_source.v1` extraction dump every task was built from; `manifest.source_dump_sha256` pins its bytes. Tasks added by `rsi.sh corpus` carry their frozen `source_profile` inside it |
| `attachments/` | archived copies of the attachment files tasks depend on (one file today), at their corpus-relative `asset_deps` paths |
| `README.md` | this file |

Builder: `scripts/rsi_corpus.py` (stdlib only). The full task schema and the
`replay_class` rule are documented in that script's header.

## Why this directory is the source of truth

The source sessions live under `~/.history_file.sessions/<id>.assets` and can
be deleted at any time, together with every attachment and signal file they
hold. Nothing here depends on them at read time:

- the extraction dump itself is archived as `source_dump.json`, so a rebuild
  needs nothing from a session's temp directory;
- the prompt text is frozen byte-for-byte in `tasks.jsonl`; `prompt_sha256`
  and `manifest.source_dump_sha256` pin every line to the dump it came from;
- the historical outcome counters (`requests`, `tool_calls`, `checks`,
  `mutations`, ...) are embedded per task in `source_profile`, read once with
  the read-only `rsi_signals` binary before the sessions disappear;
- `manifest.tasks_sha256` pins the exact `tasks.jsonl` bytes;
- the one attachment a task depends on is archived under `attachments/`, with
  its sha256 and size recorded in that task's `asset_files` (see
  "Archived attachment").

Any other attachment named by `asset_deps` / `prompt_raw` is a name only and
is **not** copied.

## How it was built

1. The parent agent extracted the first user message of each selected session
   through the session tools into a `rsi_corpus_source.v1` dump (the
   `extractor` and `selection_policy` strings in `manifest.json` say how).
2. A temp round manifest listing every source session was handed to
   `target/debug/rsi_signals round --manifest <tmp> --pretty`; its stdout is
   the profile document (`rsi_signals.v1`).
3. `python3 scripts/rsi_corpus.py --build <dump> --out measurement/corpus --profile <round.json>`
   wrote both files. `<dump>` is that extraction dump, now archived here as
   `source_dump.json`; `<round.json>` was the ephemeral profile document from
   step 2, since folded into `tasks.jsonl`.
4. The dump was archived as `source_dump.json`. Its `selection_policy` text
   described the week tier as "the 8 newest sessions" while the dump carries
   9 week sessions; only that sentence was amended (now "the 9 sessions dated
   2026-11-24..2026-11-25"). Every task entry and the exclusion are
   byte-identical to the original dump, and `manifest.source_dump_sha256`
   pins the archived bytes.
5. The single attachment (`rsi-day-4c58cac7`) was copied under
   `attachments/`, and the corpus was rebuilt from the archived dump with
   `--profile-from-corpus`, so the counter snapshot is read back from
   `tasks.jsonl` rather than from the ephemeral `round.json`.

## Rebuild / extend

```bash
# rebuild byte-for-byte from the archived dump; the profile is read back from
# the corpus itself and attachments default to the dump's directory, so this
# works after the sessions are gone
python3 scripts/rsi_corpus.py --build measurement/corpus/source_dump.json \
    --out measurement/corpus --profile-from-corpus measurement/corpus

# take a fresh counter snapshot (only while the sessions still exist)
printf '{"round":"rsi-corpus","sessions":["<id>", "..."]}' > /tmp/round_manifest.json
target/debug/rsi_signals round --manifest /tmp/round_manifest.json --pretty > /tmp/round.json
python3 scripts/rsi_corpus.py --build measurement/corpus/source_dump.json \
    --out measurement/corpus --profile /tmp/round.json

# check a built corpus against its dump (including every archived file's
# sha256 and size) and prove a rebuild is byte-identical
python3 scripts/rsi_corpus.py --verify measurement/corpus/source_dump.json \
    --corpus measurement/corpus --profile-from-corpus measurement/corpus

# offline self-checks on synthetic fixtures (no dump, no binary)
python3 scripts/rsi_corpus.py --selftest
```

`created_at` is the dump's `extracted_at`, never the wall clock, so the same
inputs always give the same bytes. A re-snapshot changes `source_profile`
(sessions are live until deleted), so a rebuild with a fresh `round.json` is
expected to differ there. `--assets-dir` defaults to the directory holding the
dump; pass it explicitly only when the `attachments/` tree lives elsewhere.
New sessions are added with the command in the next section, not by hand.

## Add new sessions (one command)

```bash
# every session whose last message is dated today (--days N: today and the
# previous N-1 calendar days; --since DAY [--until DAY]: a fixed window)
./scripts/rsi.sh corpus --days 1
./scripts/rsi.sh corpus --since 2026-12-01 --until 2026-12-01 --exclude <session-id>
```

`rsi.sh corpus` builds `rsi_signals`, then runs three offline steps (no model
call; the session store is only read, never written):

1. **Dump + merge.** `rsi_corpus.py --dump --merge` scans
   `$RSI_HISTORY_ROOT` (default `~/.history_file.sessions`), takes the first
   real user prompt of every session in the window verbatim, freezes each
   session's counters with one `rsi_signals round`, and merges the result into
   `source_dump.json` (`RSI_CORPUS_DIR` points elsewhere). A session already in
   the dump is replaced by its fresh read (its tier is kept); a task whose
   source session was deleted, or that lies outside the window, survives
   verbatim; a session without a usable prompt, or named with `--exclude`, is
   listed under `excluded` and never overrides an archived task. The
   `merge:` line reports `added / replaced / kept`.
2. **Build.** `--build` regenerates `tasks.jsonl` + `manifest.json` from the
   merged dump. Dumped tasks carry their own frozen `source_profile`; the
   legacy tasks (extracted through the session tools) get theirs back with
   `--profile-from-corpus`, so keep that flag on manual rebuilds while they
   exist.
3. **Verify.** `--verify` checks the rebuilt corpus against the dump.

Without `--merge` an existing `source_dump.json` is never overwritten. Two
dumps over an unchanged store are byte-identical: nothing in a dumped entry
depends on the wall clock or on machine paths (`extracted_at` is the newest
task date, `source_profile.generated_at` is null for dumped tasks). A live
session changes between runs, so it shows up as `replaced` until it finishes.
A relative window moves with the calendar; cite `--since/--until` when the
window has to be reproducible. Attachments named by new tasks are **not**
copied automatically: copy them under `attachments/` and rebuild (see
"Archived attachment"). `python3 scripts/rsi_corpus.py --selftest` covers the
dump and merge rules on a synthetic store.

## Archived attachment

One task, `rsi-day-4c58cac7`, depends on an attached image
(`asset_deps: ["attachments/2ba1ff4b-8f7c-47e9-a0e3-14b1a20fd716/image.png"]`).
The file is archived at that corpus-relative path (PNG, 1 579 874 bytes,
sha256 `47ceb6c4b69aa338fc911420b323c6739eeb363f679fb70f99e0b97e90e3e627`).
It is kept because the source session can be deleted at any time and the
prompt cannot be replayed faithfully without it; at 1.5 MB for a single task
the cost is acceptable. The task carries per-file integrity metadata:

```json
"asset_files": [{"path": "attachments/2ba1ff4b-8f7c-47e9-a0e3-14b1a20fd716/image.png",
                 "sha256": "47ceb6c4b69aa338fc911420b323c6739eeb363f679fb70f99e0b97e90e3e627",
                 "bytes": 1579874}]
```

`manifest.attachments` indexes every archived file (`archived`, plus the total
`archived_bytes`) and every dependency that is not in the corpus
(`not_archived`, empty today). `--verify` recomputes each archived file's
sha256 and size and fails on a mismatch, a missing file, a dependency without
a record, or an unrecorded file under `attachments/`. `asset_files` is
additive: the other 15 tasks are byte-identical to the pre-attachment build.

## Consuming

Read one JSON object per line; every task is self-contained. `replay_class`
says what a replay needs:

- `local_repo` — the prompt only points at this repository;
- `external` — it needs a URL, another machine's path, a session/trace/log id,
  or a document the prompt refers to but does not carry;
- `mixed` — both;
- `knowledge` — neither (pure question).

`replay_class_reason` names the token that fired. `source_profile` is the
session's historical outcome, useful as a baseline to compare a replay against;
it is `null` when no snapshot was supplied or the session had no data, and
`manifest.json` → `source_profile.null_reasons` says which.

## Honest limits

- **External dependencies are not reproducible offline.** URLs rot, internal
  services need auth, other machines' paths do not exist here, and the
  sessions / traces / logids the prompts cite may be gone.
- **Attachments are archived only where `asset_files` says so.** One file is
  in the corpus (see "Archived attachment"); any other `asset_deps` /
  `prompt_raw` reference is a name only and vanishes with its session.
- **Session state is not captured.** Only the first user message is frozen:
  the cwd, open files, model, config, later turns and tool outputs are not.
  A replay starts from the prompt alone, so it is not the same trajectory.
- **Prompts are frozen at extraction time** (`created_at`). Later edits to a
  session are not reflected.
- **`replay_class` is a keyword heuristic**, not a semantic judgement; every
  absolute path counts as external, even one inside the repo.
- **`source_profile` counters are a point-in-time read** (`generated_at`) and
  inherit the binary's limits: a missing `mutation_log.jsonl` or
  `context-checkpoints/task-evidence.sqlite` shows up as zero
  checks/mutations/tasks plus a `warnings` entry, not as "nothing happened".
- **`--dump` reads the session databases directly** (sqlite `mode=ro`, outside
  the `session` tools) and dates sessions in the local time of the machine
  running it; a session still running is captured mid-flight.
