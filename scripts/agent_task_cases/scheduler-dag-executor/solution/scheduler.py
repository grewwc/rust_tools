"""Sequential deterministic DAG execution with bounded retries and resume."""

import json
import re


class TaskError(Exception):
    def __init__(self, code, task_id=None):
        self.code = code
        self.task_id = task_id
        super().__init__(code if task_id is None else f"{code}:{task_id}")


class Retryable(Exception):
    pass


class Fatal(Exception):
    pass


_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_FIELDS = {"id", "deps", "retries"}


def _valid_id(value):
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _validate(nodes, state):
    if not isinstance(nodes, list):
        raise TaskError("invalid_node")
    by_id = {}
    for descriptor in nodes:
        task_id = descriptor.get("id") if isinstance(descriptor, dict) else None
        if not isinstance(descriptor, dict) or set(descriptor) != _FIELDS or not _valid_id(task_id):
            raise TaskError("invalid_node", task_id if _valid_id(task_id) else None)
        if task_id in by_id:
            raise TaskError("duplicate_node", task_id)
        deps = descriptor["deps"]
        if (
            not isinstance(deps, list)
            or any(not _valid_id(dep) for dep in deps)
            or len(set(deps)) != len(deps)
        ):
            raise TaskError("invalid_dependency", task_id)
        retries = descriptor["retries"]
        if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 5:
            raise TaskError("invalid_node", task_id)
        by_id[task_id] = descriptor

    for task_id in sorted(by_id):
        for dependency in sorted(by_id[task_id]["deps"]):
            if dependency not in by_id:
                raise TaskError("missing_dependency", task_id)

    remaining = set(by_id)
    while remaining:
        removable = sorted(
            task_id for task_id in remaining
            if all(dep not in remaining for dep in by_id[task_id]["deps"])
        )
        if not removable:
            raise TaskError("cycle", min(remaining))
        remaining.difference_update(removable)

    if state is not None:
        if not isinstance(state, dict) or set(state) != {"results"}:
            raise TaskError("invalid_state")
        results = state["results"]
        if not isinstance(results, dict):
            raise TaskError("invalid_state")
        for task_id, value in results.items():
            if task_id not in by_id:
                raise TaskError("invalid_state", task_id if isinstance(task_id, str) else None)
            try:
                json.dumps(value, allow_nan=False)
            except (TypeError, ValueError, RecursionError) as err:
                raise TaskError("invalid_state", task_id) from err


def execute(nodes, handler, *, state=None, sleep=lambda seconds: None):
    _validate(nodes, state)
    by_id = {node["id"]: node for node in nodes}
    if state is None:
        state = {"results": {}}
    results = state["results"]
    reused = set(results)
    completed = set(results)
    pending = set(by_id) - completed
    failed = set()
    skipped = set()
    attempts = {}
    events = []

    def skip_until_stable():
        while True:
            candidates = []
            for task_id in pending:
                if task_id in skipped:
                    continue
                blockers = sorted(
                    dep for dep in by_id[task_id]["deps"]
                    if dep in failed or dep in skipped
                )
                if blockers:
                    candidates.append((task_id, blockers[0]))
            if not candidates:
                return
            task_id, because = min(candidates)
            skipped.add(task_id)
            pending.remove(task_id)
            events.append({"event": "skip", "task": task_id, "because": because})

    while pending:
        skip_until_stable()
        if not pending:
            break
        ready = sorted(
            task_id for task_id in pending
            if all(dep in completed for dep in by_id[task_id]["deps"])
        )
        if not ready:
            raise AssertionError("validated graph has no runnable or skippable node")
        task_id = ready[0]
        maximum_attempts = by_id[task_id]["retries"] + 1
        for attempt in range(1, maximum_attempts + 1):
            attempts[task_id] = attempt
            events.append({"event": "start", "task": task_id, "attempt": attempt})
            try:
                value = handler(task_id, attempt)
            except Retryable as err:
                if attempt < maximum_attempts:
                    delay = 2 ** (attempt - 1)
                    events.append({
                        "event": "retry", "task": task_id,
                        "attempt": attempt, "delay": delay,
                    })
                    sleep(delay)
                    continue
                failed.add(task_id)
                pending.remove(task_id)
                events.append({
                    "event": "fail", "task": task_id,
                    "attempt": attempt, "error": str(err),
                })
                break
            except Exception as err:
                failed.add(task_id)
                pending.remove(task_id)
                events.append({
                    "event": "fail", "task": task_id,
                    "attempt": attempt, "error": str(err),
                })
                break
            else:
                results[task_id] = value
                completed.add(task_id)
                pending.remove(task_id)
                events.append({
                    "event": "succeed", "task": task_id, "attempt": attempt,
                })
                break

    return {
        "status": "ok" if not failed and not skipped else "failed",
        "results": dict(results),
        "failed": sorted(failed),
        "skipped": sorted(skipped),
        "reused": sorted(reused),
        "attempts": attempts,
        "events": events,
        "state": state,
    }
