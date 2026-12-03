# RSI corpus replay `2026-12-03T03:37:17.299846+00:00`

- corpus: `measurement/corpus` tasks_sha256=`3520925595be39fc`
- binary: `measurement/loop/20261203-112941/isolate/target/release/a` sha256=`fdd0a1f9ecb585ec` built 2026-12-03T03:31:40.322575+00:00
- isolate: git-clone-detached-head at `d90ec415dfe5` (branch feat/2026-11-30-prompt-optimization)
- agent args: model=default agent=default; timeout 600s
- main repo untouched: True; worktree list restored: True

## Tasks

| task | verdict | session | wall s | exit | timed out | requests | tool calls | req errors | req failures | mutations w/d | tally replay/baseline/equal |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| rsi-day-2d5922a0 | replay | `rsi-replay-rsi-day-2d5922a0-20261203-112941-candidate-r1` | 205.5 | 0 | no | 24 | 30 | 0 | 0 | 0/0 | 6/0/4 |

### rsi-day-2d5922a0

- models: ['deepseek-v4.1-flash-opencode']; cwd: /tmp/rsi-replay-rsi-day-2d5922a0-l7uik_a1/rsi-day-2d5922a0; session tool used: False
- tools: {'execute_command': 14, 'read_file': 16}
- isolate mutated by the agent: False (0 status lines); removed: True
- replay warnings: ['missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261203-112941-candidate-r1.assets/mutation_log.jsonl', 'missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261203-112941-candidate-r1.assets/context-checkpoints/task-evidence.sqlite']

| metric | baseline (vs frozen whole-session source_profile) | replay | delta | pct | direction | favors |
|---|---:|---:|---:|---:|---|---|
| requests | 117 | 24 | -93 | -79.5% | lower | replay |
| responses | 115 | 24 | -91 | -79.1% | neutral | n/a |
| request_errors | 0 | 0 | +0 | - | lower | equal |
| request_failures | 1 | 0 | -1 | -100.0% | lower | replay |
| prompt_tokens | 8200571 | 1080257 | -7120314 | -86.8% | lower | replay |
| cached_prompt_tokens | 5778176 | 860544 | -4917632 | -85.1% | neutral | n/a |
| completion_tokens | 131598 | 16169 | -115429 | -87.7% | lower | replay |
| reasoning_tokens | 96392 | 10867 | -85525 | -88.7% | lower | replay |
| tool_calls | 124 | 30 | -94 | -75.8% | lower | replay |
| checks.success | 3 | 0 | -3 | -100.0% | neutral | n/a |
| checks.failure | 0 | 0 | +0 | - | lower | equal |
| checks.running | 6 | 0 | -6 | -100.0% | neutral | n/a |
| checks.unknown | 3 | 0 | -3 | -100.0% | neutral | n/a |
| mutations.write | 0 | 0 | +0 | - | lower | equal |
| mutations.delete | 0 | 0 | +0 | - | lower | equal |
| tasks.total | 13 | 0 | -13 | -100.0% | neutral | n/a |
| tasks.integrated | 12 | 0 | -12 | -100.0% | neutral | n/a |
| unscoped_turn0_records | 2 | 48 | +46 | +2300.0% | neutral | n/a |

