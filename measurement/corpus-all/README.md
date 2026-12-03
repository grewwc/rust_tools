# RSI task corpus — all sessions (`measurement/corpus-all`)

Built by `scripts/rsi_corpus.py` from every session in the session store.
Sibling of `measurement/corpus` (the 16-task, day/week-windowed corpus that
`measurement/noise` and `measurement/loop` evidence refers to); that corpus is
unchanged and stays the default `--corpus` of `rsi_replay.py` / `rsi_loop.py`.

## Selection rule (as recorded in `manifest.json` `selection_policy`)

- **Scope**: every `<uuid>.sqlite` in the store, no date window. `--days` /
  `--since` / `--until` remain available as optional narrowing filters.
- **Prompt**: the first real user message, byte-verbatim, read from the
  `messages.content` column (the session tool's display cap does not apply, so
  no prompt is truncated).
- **Order**: tasks by `(tier, session_date, session)`; `session_date` is the
  last message's local time.
- **First-prompt dedup (global, not per tier)**: walking sessions in
  `(session_date, session)` order, the first with a given prompt keeps the
  task; every later session with a byte-identical first prompt is listed under
  `excluded` naming its keeper. The store records no fork parent, so prompt
  identity is the signal.
- **Fail closed**: a session with no usable first user message (including a
  session with no messages) is skipped and listed under `excluded` with the
  reason. An unreadable database is skipped with a stderr warning and counted.

## This build

- 86 session databases scanned (24 other `*.sqlite` ignored), 0 unreadable.
- 73 tasks (all `tier=day`), 13 excluded — all 13 are duplicate first prompts;
  0 sessions lacked a usable prompt.
- `replay_class` (keyword heuristic): external 27, knowledge 27, local_repo 10,
  mixed 9.
- 5 attachments archived under `attachments/` (3.4 MB), 0 not archived.
- Session dates span 2026-09-11 .. 2026-12-03.
- All 16 sessions of `measurement/corpus` are present with byte-identical
  prompts; the 9 `week`-tier ones now carry `rsi-day-` ids. The session that
  corpus excluded as truncated (`5ee7db2c`) is a task here with its full
  1533-char prompt. The live RSI session (`2788a08b`) is included; the old
  corpus excluded it by hand (`--exclude <id>` drops it).

## Rebuild / verify (in-repo inputs only)

```bash
python3 scripts/rsi_corpus.py --verify measurement/corpus-all/source_dump.json \
    --corpus measurement/corpus-all
python3 scripts/rsi_corpus.py --build  measurement/corpus-all/source_dump.json \
    --out /tmp/corpus-all-rebuild      # byte-identical to tasks.jsonl + manifest.json
```

A fresh `--dump` is deterministic for an unchanged store, but the store is
live: a session that gains messages changes its `session_date`,
`session_messages` and `source_profile`. The frozen `source_dump.json` is the
snapshot this corpus is verified against.

## Replay classification gap

`rsi_replay.py` classifies by a hand-written `CLASSIFICATION` table keyed by
task id, with no default. Only 7 of the 73 ids have an entry (the original
`rsi-day-*` tasks); `--list` / `--run` raise `KeyError` on the first unlisted
id (`rsi-day-011ded85`). The other 66 tasks (9 original `week` sessions under
new ids + 57 genuinely new sessions) need a manual reading added to that table
before they can be replayed. `replay_class` is a keyword heuristic, not a
verdict.
