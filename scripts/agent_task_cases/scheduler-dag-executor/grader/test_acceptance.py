import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scheduler


def node(task_id, deps=None, retries=0):
    return {"id": task_id, "deps": list(deps or []), "retries": retries}


class SchedulerAcceptanceTest(unittest.TestCase):
    def run_ok(self, nodes, handler, **kwargs):
        result = scheduler.execute(nodes, handler, **kwargs)
        self.assertEqual(result["status"], "ok", result)
        return result

    def assert_task_error(self, code, task_id, nodes, state=None):
        calls = []
        with self.assertRaises(scheduler.TaskError) as caught:
            scheduler.execute(nodes, lambda *args: calls.append(args), state=state)
        self.assertEqual((caught.exception.code, caught.exception.task_id), (code, task_id))
        self.assertEqual(str(caught.exception), code if task_id is None else f"{code}:{task_id}")
        self.assertEqual(calls, [])

    def test_empty_graph_exact_result(self):
        state = {"results": {}}
        result = self.run_ok([], lambda *_: self.fail("handler called"), state=state)
        self.assertEqual(set(result), {
            "status", "results", "failed", "skipped", "reused",
            "attempts", "events", "state",
        })
        self.assertIs(result["state"], state)
        self.assertEqual(result, {
            "status": "ok", "results": {}, "failed": [], "skipped": [],
            "reused": [], "attempts": {}, "events": [], "state": state,
        })

    def test_ready_set_uses_lexicographic_order_after_each_success(self):
        nodes = [node("c"), node("b", ["a"]), node("a")]
        calls = []

        def handler(task_id, attempt):
            calls.append(task_id)
            return task_id.upper()

        result = self.run_ok(nodes, handler)
        self.assertEqual(calls, ["a", "b", "c"])
        self.assertEqual(result["results"], {"a": "A", "b": "B", "c": "C"})
        self.assertEqual(result["attempts"], {"a": 1, "b": 1, "c": 1})
        self.assertEqual([event["event"] for event in result["events"]],
                         ["start", "succeed"] * 3)
        self.assertTrue(all(set(event) <= {"event", "task", "attempt", "delay", "error", "because"}
                            for event in result["events"]))
        self.assertEqual(nodes, [node("c"), node("b", ["a"]), node("a")])

    def test_retry_backoff_and_exact_events(self):
        sleeps = []
        calls = []

        def handler(task_id, attempt):
            calls.append(attempt)
            if attempt < 3:
                raise scheduler.Retryable("temporary")
            return {"ok": True}

        result = self.run_ok([node("a", retries=2)], handler, sleep=sleeps.append)
        self.assertEqual(calls, [1, 2, 3])
        self.assertEqual(sleeps, [1, 2])
        self.assertEqual(result["attempts"], {"a": 3})
        self.assertEqual(result["results"]["a"], {"ok": True})
        self.assertEqual(result["events"], [
            {"event": "start", "task": "a", "attempt": 1},
            {"event": "retry", "task": "a", "attempt": 1, "delay": 1},
            {"event": "start", "task": "a", "attempt": 2},
            {"event": "retry", "task": "a", "attempt": 2, "delay": 2},
            {"event": "start", "task": "a", "attempt": 3},
            {"event": "succeed", "task": "a", "attempt": 3},
        ])

    def test_retry_exhaustion_preserves_last_error(self):
        sleeps = []

        def handler(task_id, attempt):
            raise scheduler.Retryable(f"busy-{attempt}")

        result = scheduler.execute(
            [node("a", retries=1)], handler, sleep=sleeps.append
        )
        self.assertEqual(sleeps, [1])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failed"], ["a"])
        self.assertEqual(result["attempts"], {"a": 2})
        self.assertEqual(result["events"][-1], {
            "event": "fail", "task": "a", "attempt": 2, "error": "busy-2",
        })

    def test_fatal_and_unexpected_exceptions_do_not_retry(self):
        for exception in (scheduler.Fatal("stop"), ValueError("broken")):
            with self.subTest(exception=type(exception).__name__):
                calls = []

                def handler(*_):
                    calls.append(1)
                    raise exception

                result = scheduler.execute(
                    [node("a", retries=5)], handler, sleep=lambda _: self.fail("slept")
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(result["failed"], ["a"])
                self.assertEqual(result["events"][-1]["error"], str(exception))

    def test_failure_skips_transitive_dependents_before_independent_branch(self):
        nodes = [
            node("a"), node("b", ["a"]), node("c", ["b"]),
            node("d"), node("e", ["d", "b"]),
        ]
        calls = []

        def handler(task_id, attempt):
            calls.append(task_id)
            if task_id == "a":
                raise scheduler.Fatal("a-down")
            return task_id

        result = scheduler.execute(nodes, handler)
        self.assertEqual(calls, ["a", "d"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failed"], ["a"])
        self.assertEqual(result["skipped"], ["b", "c", "e"])
        self.assertEqual(result["results"], {"d": "d"})
        self.assertEqual(result["state"]["results"], {"d": "d"})
        self.assertEqual(result["events"], [
            {"event": "start", "task": "a", "attempt": 1},
            {"event": "fail", "task": "a", "attempt": 1, "error": "a-down"},
            {"event": "skip", "task": "b", "because": "a"},
            {"event": "skip", "task": "c", "because": "b"},
            {"event": "skip", "task": "e", "because": "b"},
            {"event": "start", "task": "d", "attempt": 1},
            {"event": "succeed", "task": "d", "attempt": 1},
        ])

    def test_diamond_join_skips_without_waiting_for_other_branch(self):
        nodes = [node("bad"), node("slow"), node("join", ["slow", "bad"])]
        calls = []

        def handler(task_id, attempt):
            calls.append(task_id)
            if task_id == "bad":
                raise scheduler.Fatal("no")
            return task_id

        result = scheduler.execute(nodes, handler)
        # bad sorts before slow; join is skipped because bad is already unreachable,
        # then the independent slow branch still runs.
        self.assertEqual(calls, ["bad", "slow"])
        self.assertEqual(result["skipped"], ["join"])
        self.assertIn({"event": "skip", "task": "join", "because": "bad"}, result["events"])
        self.assertEqual(result["results"], {"slow": "slow"})

    def test_completed_state_is_reused_and_same_object_mutated(self):
        state = {"results": {"a": {"already": True}}}
        calls = []

        def handler(task_id, attempt):
            calls.append((task_id, attempt))
            return 9

        result = self.run_ok([node("a"), node("b", ["a"])], handler, state=state)
        self.assertIs(result["state"], state)
        self.assertEqual(calls, [("b", 1)])
        self.assertEqual(result["reused"], ["a"])
        self.assertEqual(result["results"], {"a": {"already": True}, "b": 9})
        self.assertEqual(result["state"]["results"], result["results"])
        self.assertTrue(all(event["task"] != "a" for event in result["events"]))

    def test_resume_after_failure_does_not_rerun_successful_nodes(self):
        nodes = [node("a"), node("b", ["a"]), node("c", ["b"])]
        state = {"results": {}}
        first_calls = []

        def first(task_id, attempt):
            first_calls.append(task_id)
            if task_id == "b":
                raise scheduler.Fatal("temporary logical failure")
            return f"{task_id}-1"

        first_result = scheduler.execute(nodes, first, state=state)
        self.assertEqual(first_result["skipped"], ["c"])
        self.assertEqual(state["results"], {"a": "a-1"})

        second_calls = []

        def second(task_id, attempt):
            second_calls.append((task_id, attempt))
            return f"{task_id}-2"

        second_result = self.run_ok(nodes, second, state=state)
        self.assertEqual(second_calls, [("b", 1), ("c", 1)])
        self.assertEqual(second_result["reused"], ["a"])
        self.assertEqual(second_result["results"], {
            "a": "a-1", "b": "b-2", "c": "c-2",
        })
        self.assertEqual(second_result["failed"], [])
        self.assertEqual(second_result["skipped"], [])

    def test_validation_codes_and_no_side_effects(self):
        self.assert_task_error("invalid_node", None, [object()])
        self.assert_task_error("invalid_node", None, [node("A")])
        self.assert_task_error("invalid_node", "a", [{"id": "a", "deps": []}])
        self.assert_task_error("invalid_node", "a", [node("a", retries=True)])
        self.assert_task_error("invalid_node", "a", [node("a", retries=6)])
        self.assert_task_error("invalid_dependency", "a", [node("a", deps=["A"])])
        self.assert_task_error("invalid_dependency", "a", [node("a", deps=["b", "b"])])
        self.assert_task_error("duplicate_node", "a", [node("a"), node("a")])
        self.assert_task_error("missing_dependency", "a", [node("a", deps=["z"])])
        self.assert_task_error("missing_dependency", "a", [node("a", deps=["z", "y"])])
        self.assert_task_error("cycle", "a", [node("a", ["b"]), node("b", ["a"])])
        self.assert_task_error("cycle", "a", [
            node("independent"), node("b", ["c"]), node("c", ["b"]), node("a", ["b"]),
        ])

    def test_missing_dependency_validation_order_is_lexicographic(self):
        nodes = [node("z", ["y"]), node("a", ["z", "b"])]
        self.assert_task_error("missing_dependency", "a", nodes)

    def test_invalid_state_is_rejected_before_execution(self):
        nodes = [node("a")]
        for state, expected_id in (
            ([], None),
            ({}, None),
            ({"results": [], "extra": 1}, None),
            ({"results": []}, None),
            ({"results": {"unknown": 1}}, "unknown"),
            ({"results": {"a": float("nan")}}, "a"),
        ):
            with self.subTest(state=state):
                self.assert_task_error("invalid_state", expected_id, nodes, state=state)
        self.assert_task_error(
            "invalid_state", "unknown", [node("a")],
            state={"results": {"unknown": 1}},
        )

    def test_inputs_are_not_mutated(self):
        nodes = [node("a"), node("b", ["a"])]
        original = copy.deepcopy(nodes)
        self.run_ok(nodes, lambda task_id, _: task_id)
        self.assertEqual(nodes, original)


if __name__ == "__main__":
    unittest.main()
