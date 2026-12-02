# RSI corpus replay `2026-12-02T09:12:50.453658+00:00`

- corpus: `measurement/corpus` tasks_sha256=`3520925595be39fc`
- binary: `target/release/a` sha256=`186cd1ccc4957d4a` built 2026-12-02T08:06:49.757191+00:00
- isolate: git-clone-detached-head at `1ad5d544c8d3` (branch feat/2026-11-30-prompt-optimization)
- agent args: model=default agent=default; timeout 600s
- main repo untouched: False; worktree list restored: True

## Tasks

| task | verdict | session | wall s | exit | timed out | requests | tool calls | req errors | req failures | mutations w/d | tally replay/baseline/equal |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| rsi-day-2d5922a0 | replay | `rsi-replay-rsi-day-2d5922a0-20261202-171250` | 155.4 | 0 | no | 15 | 22 | 0 | 0 | 0/0 | 6/0/4 |

### rsi-day-2d5922a0

- models: ['deepseek-v4.1-flash-opencode']; cwd: /tmp/rsi-replay-rsi-day-2d5922a0-xb9yaat4/rsi-day-2d5922a0; session tool used: False
- tools: {'execute_command': 8, 'read_file': 14}
- isolate mutated by the agent: False (0 status lines); removed: True
- replay warnings: ['missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261202-171250.assets/mutation_log.jsonl', 'missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261202-171250.assets/context-checkpoints/task-evidence.sqlite']

| metric | baseline (vs frozen whole-session source_profile) | replay | delta | pct | direction | favors |
|---|---:|---:|---:|---:|---|---|
| requests | 117 | 15 | -102 | -87.2% | lower | replay |
| responses | 115 | 15 | -100 | -87.0% | neutral | n/a |
| request_errors | 0 | 0 | +0 | - | lower | equal |
| request_failures | 1 | 0 | -1 | -100.0% | lower | replay |
| prompt_tokens | 8200571 | 579534 | -7621037 | -92.9% | lower | replay |
| cached_prompt_tokens | 5778176 | 427136 | -5351040 | -92.6% | neutral | n/a |
| completion_tokens | 131598 | 17957 | -113641 | -86.4% | lower | replay |
| reasoning_tokens | 96392 | 14417 | -81975 | -85.0% | lower | replay |
| tool_calls | 124 | 22 | -102 | -82.3% | lower | replay |
| checks.success | 3 | 0 | -3 | -100.0% | neutral | n/a |
| checks.failure | 0 | 0 | +0 | - | lower | equal |
| checks.running | 6 | 0 | -6 | -100.0% | neutral | n/a |
| checks.unknown | 3 | 0 | -3 | -100.0% | neutral | n/a |
| mutations.write | 0 | 0 | +0 | - | lower | equal |
| mutations.delete | 0 | 0 | +0 | - | lower | equal |
| tasks.total | 13 | 0 | -13 | -100.0% | neutral | n/a |
| tasks.integrated | 12 | 0 | -12 | -100.0% | neutral | n/a |
| unscoped_turn0_records | 2 | 30 | +28 | +1400.0% | neutral | n/a |

