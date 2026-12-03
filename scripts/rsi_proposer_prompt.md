# RSI proposal: lower the agent's measured cost on the replay corpus

You are the proposer of one recursive-self-improvement step for this
repository, the `a` agent runtime. Your working directory is a scratch clone
of the repository at commit `{{HEAD}}`. You cannot see the judge: it builds
your change, replays the corpus tasks below with the new binary and with the
current one, and compares the counters the sessions recorded.

## Objective

Reduce a measured **cost** metric of the agent on these corpus tasks
**without changing behaviour**: the same work must get done with fewer
requests, tokens or reasoning, not by doing less of the task. Skipping tool
calls, reading fewer files, dropping checks or answering more briefly to save
cost is a behaviour change, not an improvement; the judge reports it as a
regression or rejects the run.

Tasks replayed (the first user turn of each, whitespace collapsed; {{TASK_COUNT}} total):

{{TASKS}}

Metrics the judge compares, by class, with the run-to-run noise of this corpus where it is known:

{{METRICS}}

- `cost`: lower is better. This is the target.
- `progress`: higher is better; a drop makes the verdict INCONCLUSIVE, never
  PASS.
- `guard`: any increase is an automatic REGRESS, whatever the noise.
- `descriptive`: reported only; it never decides.

Patches earlier iterations already had measured, and the verdict each one got:

{{ATTEMPTS}}

Do not propose a change that would reproduce one of those patches: the judge
refuses a patch it has already measured, so repeating one wastes the attempt.
Propose a different change, or decline.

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
5. You have at most {{TIMEOUT}} seconds of wall-clock time; a timeout discards
   the proposal. A cold build of this workspace is slow (see AGENTS.md), so
   prefer a change you can check narrowly over one that needs a full build.
6. The judge sees only the clone's `git diff`: a turn that ends in analysis
   and no applied patch scores as nothing. Read whatever the change needs,
   but end in one of exactly two ways: the smallest correct change applied
   and checked, or an explicit statement that no safe change was found, with
   the reason. A plan or a suggestion that was not applied is not a result.

## Reply

Make the change, then reply with a short summary: which files you changed,
which cost metric it should lower and why, and which command you ran to
confirm it builds and the tests pass. If you find no safe change, change
nothing and say so: an empty change is recorded as INVALID and nothing is
built.
