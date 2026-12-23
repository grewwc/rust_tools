# Implement a resumable deterministic DAG executor

Implement `execute` and the exception classes in `scheduler.py`. The executor is
sequential and deterministic: no threads, randomness, wall-clock reads, or real
sleeps are allowed.

## Public contract

```python
class TaskError(Exception):
    # code and task_id attributes; str(exc) == code when task_id is None,
    # otherwise f"{code}:{task_id}"

class Retryable(Exception):
    pass

class Fatal(Exception):
    pass

def execute(nodes, handler, *, state=None, sleep=lambda seconds: None):
    ...
```

`nodes` is a list of node descriptors. Every descriptor has exactly this shape:

```python
{"id": "fetch", "deps": ["auth"], "retries": 2}
```

- `id` matches `[a-z][a-z0-9_-]{0,63}` and descriptors have unique ids.
- `deps` must be a list, possibly empty, of dependency ids. Each element must
  be a string matching the node-id pattern above; duplicate dependencies are
  invalid.
- `retries` is an integer from 0 through 5 and is the number of retries AFTER
  the first attempt. Booleans are not integers.
- Missing fields, extra fields, or fields with the wrong type are invalid.

Validate the entire graph and state before invoking `handler` or `sleep`.
Validation is performed in descriptor order: first validate each descriptor's
`id`, then `deps`, then `retries`; duplicate ids are detected when encountered.
A non-list `deps`, a non-string or malformed entry, or a duplicate entry is
`invalid_dependency`, reported for the descriptor before missing dependencies
are checked. After all descriptors are valid, inspect `(node id, dependency id)`
pairs in lexicographic order and reject the first missing dependency, then
reject cycles. Only a syntactically valid dependency with no corresponding
descriptor is missing. For a cycle, report the lexicographically smallest id
that remains after repeatedly removing indegree-zero nodes. `TaskError.code`
values are `invalid_node`, `duplicate_node`, `invalid_dependency`,
`missing_dependency`, `cycle`, and `invalid_state`. For a missing dependency,
`task_id` is the depending node; for a cycle it is the selected remaining id.
For duplicate ids and invalid dependency/retries fields it is the descriptor's
valid id. A malformed or invalid node-id field yields `task_id=None`. For state
shape errors `task_id=None`; an unknown result key or an invalid initially
supplied result value yields that key as `task_id`.

`state`, when supplied, is either `None` or a dictionary containing exactly one
key, `"results"`. Its value is a dictionary mapping already completed node ids
to result values. Every initially supplied result value must admit strict JSON
serialization via `json.dumps(value, allow_nan=False)`; in particular, `NaN`,
`Infinity`, and `-Infinity` are invalid even though Python's default JSON
encoder emits them. It must not contain unknown ids or duplicate keys
(impossible after JSON parsing into a Python dict), and all graph/state
validation must finish before execution. The executor mutates and returns the
same state dictionary; when `state is None`, it creates `{"results": {}}`.

## Execution rules

A completed id in `state["results"]` is reused: `handler` is not called for it.
Reused results are included in the returned results, but produce no events.

Among unfinished nodes whose dependencies are all completed, choose the
lexicographically smallest id after each handler outcome. Thus a newly ready
lexicographically smaller node can run before a previously ready larger node.
There is no topological-order tie-break other than this ready-set rule.

Call `handler(node_id, attempt)` where `attempt` starts at 1 for each node in
this invocation. A normal return stores that exact value in
`state["results"][node_id]` immediately, then emits `succeed`.

If the handler raises `Retryable` and another attempt is allowed, emit `retry`
with the failed attempt and delay `2 ** (attempt - 1)`, call `sleep(delay)`, and
retry. A `Fatal` exception, any other exception, or a `Retryable` after all
attempts are exhausted is final failure. Failed nodes emit one `fail` event for
the last attempt and are never automatically retried within the same call.

After a node fails, before choosing another runnable node, repeatedly choose
the lexicographically smallest pending node that has a failed or skipped direct
dependency. Mark it `skipped`, with `because` set to the lexicographically
smallest such blocking direct dependency, and emit its event. Repeat until no
more nodes can be skipped. This also skips transitive descendants immediately,
even when another dependency is still pending. Then continue executing every
independent branch. A skipped node must never call the handler.

## Return value and events

Return a dictionary with exactly these keys:

```python
{
    "status": "ok" | "failed",
    "results": {...},          # includes reused and newly completed values
    "failed": [...],          # final failed ids, sorted
    "skipped": [...],         # transitive downstream ids skipped, sorted
    "reused": [...],          # initially completed ids, sorted
    "attempts": {...},        # calls made this invocation: id -> integer
    "events": [...],          # exact event dictionaries, below
    "state": state,
}
```

Event dictionaries have no extra keys:

```python
{"event": "start",   "task": id, "attempt": n}
{"event": "retry",   "task": id, "attempt": n, "delay": 2 ** (n - 1)}
{"event": "succeed", "task": id, "attempt": n}
{"event": "fail",    "task": id, "attempt": n, "error": str(exc)}
{"event": "skip",    "task": id, "because": dependency_id}
```

`start` precedes every handler call, including retries. `succeed` follows the
returned value. `status` is `"ok"` exactly when `failed` and `skipped` are both
empty. On failure, successful independent results and earlier successful
attempts remain in `state`, so a second call with the same state does not rerun
those nodes. The handler may inspect external call counts; acceptance tests use
this to prove resume idempotency.

Do not modify `nodes`. Do not serialize results: arbitrary Python values are
allowed in-memory.
