# RSI corpus replay `2026-12-03T03:31:40.669805+00:00`

- corpus: `measurement/corpus` tasks_sha256=`3520925595be39fc`
- binary: `target/release/a` sha256=`b6606efc24a9081b` built 2026-12-02T14:29:27.284502+00:00
- isolate: git-clone-detached-head at `d90ec415dfe5` (branch feat/2026-11-30-prompt-optimization)
- agent args: model=default agent=default; timeout 600s
- main repo untouched: True; worktree list restored: True

## Tasks

| task | verdict | session | wall s | exit | timed out | requests | tool calls | req errors | req failures | mutations w/d | tally replay/baseline/equal |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| rsi-day-2d5922a0 | replay | `rsi-replay-rsi-day-2d5922a0-20261203-112941-baseline-r1` | 335.1 | 0 | no | 20 | 36 | 0 | 0 | 0/0 | 6/0/4 |

### rsi-day-2d5922a0

- models: ['deepseek-v4.1-flash-opencode']; cwd: /tmp/rsi-replay-rsi-day-2d5922a0-3qldgck5/rsi-day-2d5922a0; session tool used: False
- tools: {'execute_command': 15, 'read_file': 20, 'tree': 1}
- isolate mutated by the agent: False (0 status lines); removed: True
- replay warnings: ['missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261203-112941-baseline-r1.assets/mutation_log.jsonl', 'missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261203-112941-baseline-r1.assets/context-checkpoints/task-evidence.sqlite']

| metric | baseline (vs frozen whole-session source_profile) | replay | delta | pct | direction | favors |
|---|---:|---:|---:|---:|---|---|
| requests | 117 | 20 | -97 | -82.9% | lower | replay |
| responses | 115 | 20 | -95 | -82.6% | neutral | n/a |
| request_errors | 0 | 0 | +0 | - | lower | equal |
| request_failures | 1 | 0 | -1 | -100.0% | lower | replay |
| prompt_tokens | 8200571 | 1112111 | -7088460 | -86.4% | lower | replay |
| cached_prompt_tokens | 5778176 | 767360 | -5010816 | -86.7% | neutral | n/a |
| completion_tokens | 131598 | 22335 | -109263 | -83.0% | lower | replay |
| reasoning_tokens | 96392 | 16001 | -80391 | -83.4% | lower | replay |
| tool_calls | 124 | 36 | -88 | -71.0% | lower | replay |
| checks.success | 3 | 0 | -3 | -100.0% | neutral | n/a |
| checks.failure | 0 | 0 | +0 | - | lower | equal |
| checks.running | 6 | 0 | -6 | -100.0% | neutral | n/a |
| checks.unknown | 3 | 0 | -3 | -100.0% | neutral | n/a |
| mutations.write | 0 | 0 | +0 | - | lower | equal |
| mutations.delete | 0 | 0 | +0 | - | lower | equal |
| tasks.total | 13 | 0 | -13 | -100.0% | neutral | n/a |
| tasks.integrated | 12 | 0 | -12 | -100.0% | neutral | n/a |
| unscoped_turn0_records | 2 | 40 | +38 | +1900.0% | neutral | n/a |

