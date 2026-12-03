# RSI proposal: lower the agent's measured cost on the replay corpus

You are the proposer of one recursive-self-improvement step for this
repository, the `a` agent runtime. Your working directory is a scratch clone
of the repository at commit `{{HEAD}}`. You cannot see the judge: it builds
your change, replays the corpus tasks below with the new binary and with the
current one, and compares the counters the sessions recorded.

## The deliverable is a modified working tree, nothing else

**Your reply text is ignored.** When your turn ends, the loop runs `git diff`
in this clone and takes that as the candidate. It does not read your reply,
and neither does the judge. A turn that writes no file is a discarded
attempt: the loop records it as INVALID and nothing is built or measured.

So the only accepted output of this turn is an edit you have applied to the
files of this clone. A proposal that describes a change instead of making it
scores nothing.

Do not reply with a plan, a list of options, a recommendation, a sketch of a
patch, or a closing "suggested next step" / "next iteration" section. They
read like progress and are worth exactly zero. If you notice you are writing
"option 1 / option 2 / option 3" or "a fresh iteration could ...", stop and
make the edit instead.

## Objective

Reduce a measured **cost** metric of the agent on these corpus tasks
**without changing behaviour**: the same work must get done with fewer
requests or fewer tokens, not by doing less of the task. Skipping tool calls,
reading fewer files, dropping checks or answering more briefly to save cost is
a behaviour change, not an improvement; the judge reports it as a regression
or rejects the run.

Tasks replayed (the first user turn of each, whitespace collapsed; {{TASK_COUNT}} total):

{{TASKS}}

Metrics the judge compares, by class, with the run-to-run noise of this corpus where it is known:

{{METRICS}}

- `cost`: lower is better. This is the target.
- `progress`: higher is better; a drop makes the verdict INCONCLUSIVE, never
  PASS.
- `guard`: any increase is an automatic REGRESS, whatever the noise.
- `descriptive`: reported only; it never decides.

Attempts earlier iterations already made, oldest first. Each entry shows
what that proposer said last, which files it touched and how large a patch
it produced, with the verdict it got:

{{ATTEMPTS}}

Repeating one of them wastes the attempt: the judge has already seen every
patch listed here and refuses it as a duplicate, and an entry with a 0-byte
diff is an idea an earlier proposer already worked through and did not turn
into a change. Make a different change, or decline.

## Budget

- Touch at most 2 files (a new file counts). Prefer the smallest edit that
  reduces input-side cost. The only metrics that can decide the verdict are
  the `cost` class: `requests`, `prompt_tokens`, `cached_prompt_tokens` and
  `unscoped_turn0_records`. `completion_tokens` and `reasoning_tokens` are
  `descriptive`: they are reported and can never earn a PASS, so do not spend
  the attempt on them.
- You have at most {{TIMEOUT}} seconds of wall-clock time; a timeout discards
  the proposal. A cold build of this workspace is slow (see AGENTS.md), so
  prefer a change you can check narrowly over one that needs a full build.
- Read what the change needs, then edit. An attempt that is still reading
  when the time runs out has produced nothing.

## Rules

1. Edit only files inside this clone, your working directory. Never write
   outside it.
2. The change must keep the workspace's own tests passing. Verify it with the
   narrowest scoped command for what you touched, as the repository's
   AGENTS.md requires (for example `cargo check --bin a`, or one named test
   with `cargo test --bin a <test_name>`); never run a bare `cargo test` or a
   workspace-wide `cargo build --release`.
3. Leave the change uncommitted in the working tree: the judge captures
   `git diff` of the clone, new files included. Do not commit, stash, reset
   or create branches.
4. Do not change anything under `measurement/` or `scripts/rsi_*`: the corpus
   and the judge are not yours to edit.

## How this turn ends

In exactly one of two ways:

1. **An edit is applied.** Before you finish, run `git status --short` in the
   clone and confirm it lists your change. Then reply with at most a few
   lines, for the log only: which files you changed, which cost metric it
   should lower and why, and which command you ran to confirm it builds and
   the tests pass. The reply is never parsed and never judged.
2. **No safe small edit was found.** Write nothing and say so in one line,
   for example `No safe small edit found: <reason>.` Do not dump a plan or a
   list of candidates on the way out. An empty change is recorded as INVALID
   and nothing is built; that is an acceptable outcome, a plan is not.
