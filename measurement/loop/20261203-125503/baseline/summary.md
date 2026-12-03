# RSI corpus replay `2026-12-03T05:18:42.338913+00:00`

- corpus: `measurement/corpus` tasks_sha256=`3520925595be39fc`
- binary: `target/release/a` sha256=`02581ee66d9e0576` built 2026-12-03T04:52:49.888375+00:00
- isolate: git-clone-detached-head at `a4c772345cd3` (branch feat/2026-11-30-prompt-optimization)
- agent args: model=default agent=default; timeout 600s
- main repo untouched: False; worktree list restored: True

## Tasks

| task | verdict | session | wall s | exit | timed out | requests | tool calls | req errors | req failures | mutations w/d | tally replay/baseline/equal |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| rsi-day-049f9fb9 | replay | `rsi-replay-rsi-day-049f9fb9-20261203-125503-baseline-r1` | 219.5 | 0 | no | 17 | 30 | 0 | 0 | 0/0 | 6/0/4 |
| rsi-day-2d5922a0 | replay | `rsi-replay-rsi-day-2d5922a0-20261203-125503-baseline-r1` | 256.9 | 0 | no | 17 | 27 | 0 | 0 | 0/0 | 6/0/4 |

### rsi-day-049f9fb9

- models: ['deepseek-v4.1-flash-opencode']; cwd: /tmp/rsi-replay-rsi-day-049f9fb9-xccajr_k/rsi-day-049f9fb9; session tool used: False
- tools: {'execute_command': 29, 'tree': 1}
- isolate mutated by the agent: False (0 status lines); removed: True
- replay warnings: ['missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-049f9fb9-20261203-125503-baseline-r1.assets/context-checkpoints/task-evidence.sqlite']

| metric | baseline (vs frozen whole-session source_profile) | replay | delta | pct | direction | favors |
|---|---:|---:|---:|---:|---|---|
| requests | 254 | 17 | -237 | -93.3% | lower | replay |
| responses | 254 | 17 | -237 | -93.3% | neutral | n/a |
| request_errors | 0 | 0 | +0 | - | lower | equal |
| request_failures | 0 | 0 | +0 | - | lower | equal |
| prompt_tokens | 21986893 | 775216 | -21211677 | -96.5% | lower | replay |
| cached_prompt_tokens | 19638272 | 705280 | -18932992 | -96.4% | neutral | n/a |
| completion_tokens | 246722 | 20152 | -226570 | -91.8% | lower | replay |
| reasoning_tokens | 140292 | 4223 | -136069 | -97.0% | lower | replay |
| tool_calls | 322 | 30 | -292 | -90.7% | lower | replay |
| checks.success | 0 | 0 | +0 | - | neutral | n/a |
| checks.failure | 0 | 0 | +0 | - | lower | equal |
| checks.running | 4 | 1 | -3 | -75.0% | neutral | n/a |
| checks.unknown | 4 | 1 | -3 | -75.0% | neutral | n/a |
| mutations.write | 5 | 0 | -5 | -100.0% | lower | replay |
| mutations.delete | 0 | 0 | +0 | - | lower | equal |
| tasks.total | 0 | 0 | +0 | - | neutral | n/a |
| tasks.integrated | 0 | 0 | +0 | - | neutral | n/a |
| unscoped_turn0_records | 56 | 36 | -20 | -35.7% | neutral | n/a |


### rsi-day-2d5922a0

- models: ['deepseek-v4.1-flash-opencode']; cwd: /tmp/rsi-replay-rsi-day-2d5922a0-r3jixkhn/rsi-day-2d5922a0; session tool used: False
- tools: {'execute_command': 10, 'read_file': 17}
- isolate mutated by the agent: False (0 status lines); removed: True
- replay warnings: ['missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261203-125503-baseline-r1.assets/mutation_log.jsonl', 'missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261203-125503-baseline-r1.assets/context-checkpoints/task-evidence.sqlite']

| metric | baseline (vs frozen whole-session source_profile) | replay | delta | pct | direction | favors |
|---|---:|---:|---:|---:|---|---|
| requests | 117 | 17 | -100 | -85.5% | lower | replay |
| responses | 115 | 17 | -98 | -85.2% | neutral | n/a |
| request_errors | 0 | 0 | +0 | - | lower | equal |
| request_failures | 1 | 0 | -1 | -100.0% | lower | replay |
| prompt_tokens | 8200571 | 943311 | -7257260 | -88.5% | lower | replay |
| cached_prompt_tokens | 5778176 | 757248 | -5020928 | -86.9% | neutral | n/a |
| completion_tokens | 131598 | 14864 | -116734 | -88.7% | lower | replay |
| reasoning_tokens | 96392 | 10729 | -85663 | -88.9% | lower | replay |
| tool_calls | 124 | 27 | -97 | -78.2% | lower | replay |
| checks.success | 3 | 0 | -3 | -100.0% | neutral | n/a |
| checks.failure | 0 | 0 | +0 | - | lower | equal |
| checks.running | 6 | 0 | -6 | -100.0% | neutral | n/a |
| checks.unknown | 3 | 0 | -3 | -100.0% | neutral | n/a |
| mutations.write | 0 | 0 | +0 | - | lower | equal |
| mutations.delete | 0 | 0 | +0 | - | lower | equal |
| tasks.total | 13 | 0 | -13 | -100.0% | neutral | n/a |
| tasks.integrated | 12 | 0 | -12 | -100.0% | neutral | n/a |
| unscoped_turn0_records | 2 | 34 | +32 | +1600.0% | neutral | n/a |

