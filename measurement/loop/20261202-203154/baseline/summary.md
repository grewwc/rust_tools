# RSI corpus replay `2026-12-02T12:33:51.772829+00:00`

- corpus: `measurement/corpus` tasks_sha256=`3520925595be39fc`
- binary: `target/release/a` sha256=`0c6a6034d034f0c4` built 2026-12-02T12:31:51.863689+00:00
- isolate: git-clone-detached-head at `9e24a35d5827` (branch feat/2026-11-30-prompt-optimization)
- agent args: model=default agent=default; timeout 600s
- main repo untouched: True; worktree list restored: True

## Tasks

| task | verdict | session | wall s | exit | timed out | requests | tool calls | req errors | req failures | mutations w/d | tally replay/baseline/equal |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| rsi-day-2d5922a0 | replay | `rsi-replay-rsi-day-2d5922a0-20261202-203154-baseline-r1` | 273.2 | 0 | no | 19 | 29 | 0 | 0 | 0/0 | 6/0/4 |

### rsi-day-2d5922a0

- models: ['deepseek-v4.1-flash-opencode']; cwd: /tmp/rsi-replay-rsi-day-2d5922a0-jr0ot2wg/rsi-day-2d5922a0; session tool used: False
- tools: {'execute_command': 16, 'read_file': 13}
- isolate mutated by the agent: False (0 status lines); removed: True
- replay warnings: ['missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261202-203154-baseline-r1.assets/mutation_log.jsonl', 'missing /home/wangwenchao.129/.history_file.sessions/rsi-replay-rsi-day-2d5922a0-20261202-203154-baseline-r1.assets/context-checkpoints/task-evidence.sqlite']

| metric | baseline (vs frozen whole-session source_profile) | replay | delta | pct | direction | favors |
|---|---:|---:|---:|---:|---|---|
| requests | 117 | 19 | -98 | -83.8% | lower | replay |
| responses | 115 | 19 | -96 | -83.5% | neutral | n/a |
| request_errors | 0 | 0 | +0 | - | lower | equal |
| request_failures | 1 | 0 | -1 | -100.0% | lower | replay |
| prompt_tokens | 8200571 | 1076536 | -7124035 | -86.9% | lower | replay |
| cached_prompt_tokens | 5778176 | 882560 | -4895616 | -84.7% | neutral | n/a |
| completion_tokens | 131598 | 19353 | -112245 | -85.3% | lower | replay |
| reasoning_tokens | 96392 | 12091 | -84301 | -87.5% | lower | replay |
| tool_calls | 124 | 29 | -95 | -76.6% | lower | replay |
| checks.success | 3 | 0 | -3 | -100.0% | neutral | n/a |
| checks.failure | 0 | 0 | +0 | - | lower | equal |
| checks.running | 6 | 0 | -6 | -100.0% | neutral | n/a |
| checks.unknown | 3 | 0 | -3 | -100.0% | neutral | n/a |
| mutations.write | 0 | 0 | +0 | - | lower | equal |
| mutations.delete | 0 | 0 | +0 | - | lower | equal |
| tasks.total | 13 | 0 | -13 | -100.0% | neutral | n/a |
| tasks.integrated | 12 | 0 | -12 | -100.0% | neutral | n/a |
| unscoped_turn0_records | 2 | 38 | +36 | +1800.0% | neutral | n/a |

