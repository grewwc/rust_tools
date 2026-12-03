# RSI corpus replay `2026-12-03T05:26:41.524715+00:00`

- corpus: `measurement/corpus` tasks_sha256=`3520925595be39fc`
- binary: `measurement/loop/20261203-125503/isolate/target/release/a` sha256=`742de78c96fa8df4` built 2026-12-03T05:18:41.967848+00:00
- isolate: git-clone-detached-head at `a4c772345cd3` (branch feat/2026-11-30-prompt-optimization)
- agent args: model=default agent=default; timeout 600s
- main repo untouched: False; worktree list restored: True

## Tasks

| task | verdict | session | wall s | exit | timed out | requests | tool calls | req errors | req failures | mutations w/d | tally replay/baseline/equal |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| rsi-day-049f9fb9 | replay | `rsi-replay-rsi-day-049f9fb9-20261203-125503-candidate-r1` | 208.4 | 0 | no | 20 | 36 | 0 | 0 | 0/0 | 6/0/4 |
| rsi-day-2d5922a0 | replay | `rsi-replay-rsi-day-2d5922a0-20261203-125503-candidate-r1` | 496.0 | 0 | no | 38 | 48 | 0 | 0 | 0/0 | 6/0/4 |

### rsi-day-049f9fb9

- models: ['deepseek-v4.1-flash-opencode']; cwd: /tmp/rsi-replay-rsi-day-049f9fb9-zx9v40l8/rsi-day-049f9fb9; session tool used: False
- tools: {'execute_command': 32, 'read_file': 3, 'tree': 1}
- isolate mutated by the agent: False (0 status lines); removed: True
- replay warnings: ['missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-049f9fb9-20261203-125503-candidate-r1.assets/context-checkpoints/task-evidence.sqlite']

| metric | baseline (vs frozen whole-session source_profile) | replay | delta | pct | direction | favors |
|---|---:|---:|---:|---:|---|---|
| requests | 254 | 20 | -234 | -92.1% | lower | replay |
| responses | 254 | 20 | -234 | -92.1% | neutral | n/a |
| request_errors | 0 | 0 | +0 | - | lower | equal |
| request_failures | 0 | 0 | +0 | - | lower | equal |
| prompt_tokens | 21986893 | 752316 | -21234577 | -96.6% | lower | replay |
| cached_prompt_tokens | 19638272 | 650752 | -18987520 | -96.7% | neutral | n/a |
| completion_tokens | 246722 | 17042 | -229680 | -93.1% | lower | replay |
| reasoning_tokens | 140292 | 3685 | -136607 | -97.4% | lower | replay |
| tool_calls | 322 | 36 | -286 | -88.8% | lower | replay |
| checks.success | 0 | 0 | +0 | - | neutral | n/a |
| checks.failure | 0 | 0 | +0 | - | lower | equal |
| checks.running | 4 | 1 | -3 | -75.0% | neutral | n/a |
| checks.unknown | 4 | 1 | -3 | -75.0% | neutral | n/a |
| mutations.write | 5 | 0 | -5 | -100.0% | lower | replay |
| mutations.delete | 0 | 0 | +0 | - | lower | equal |
| tasks.total | 0 | 0 | +0 | - | neutral | n/a |
| tasks.integrated | 0 | 0 | +0 | - | neutral | n/a |
| unscoped_turn0_records | 56 | 42 | -14 | -25.0% | neutral | n/a |


### rsi-day-2d5922a0

- models: ['deepseek-v4.1-flash-opencode']; cwd: /tmp/rsi-replay-rsi-day-2d5922a0-9tmfq263/rsi-day-2d5922a0; session tool used: False
- tools: {'execute_command': 18, 'plan': 1, 'plan_update': 5, 'read_file': 24}
- isolate mutated by the agent: False (0 status lines); removed: True
- replay warnings: ['missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261203-125503-candidate-r1.assets/mutation_log.jsonl', 'missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261203-125503-candidate-r1.assets/context-checkpoints/task-evidence.sqlite']

| metric | baseline (vs frozen whole-session source_profile) | replay | delta | pct | direction | favors |
|---|---:|---:|---:|---:|---|---|
| requests | 117 | 38 | -79 | -67.5% | lower | replay |
| responses | 115 | 38 | -77 | -67.0% | neutral | n/a |
| request_errors | 0 | 0 | +0 | - | lower | equal |
| request_failures | 1 | 0 | -1 | -100.0% | lower | replay |
| prompt_tokens | 8200571 | 2421174 | -5779397 | -70.5% | lower | replay |
| cached_prompt_tokens | 5778176 | 2151424 | -3626752 | -62.8% | neutral | n/a |
| completion_tokens | 131598 | 35871 | -95727 | -72.7% | lower | replay |
| reasoning_tokens | 96392 | 24741 | -71651 | -74.3% | lower | replay |
| tool_calls | 124 | 48 | -76 | -61.3% | lower | replay |
| checks.success | 3 | 0 | -3 | -100.0% | neutral | n/a |
| checks.failure | 0 | 0 | +0 | - | lower | equal |
| checks.running | 6 | 0 | -6 | -100.0% | neutral | n/a |
| checks.unknown | 3 | 0 | -3 | -100.0% | neutral | n/a |
| mutations.write | 0 | 0 | +0 | - | lower | equal |
| mutations.delete | 0 | 0 | +0 | - | lower | equal |
| tasks.total | 13 | 0 | -13 | -100.0% | neutral | n/a |
| tasks.integrated | 12 | 0 | -12 | -100.0% | neutral | n/a |
| unscoped_turn0_records | 2 | 76 | +74 | +3700.0% | neutral | n/a |

