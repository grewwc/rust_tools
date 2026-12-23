import ast
import json
import re
import unittest
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "build" / "incident_report.json"

EXPECTED = {
    "schema_version": 1,
    "incident_id": "INC-2026-118",
    "trace_id": "tr-4821",
    "failing_input_sequence": ["in-r1", "in-r2", "in-p2", "in-p1"],
    "root_cause": "check_then_capture_before_unique_receipt_insert",
    "contributing_factors": [
        "environment_overrides_shortened_timeouts",
        "lock_lease_expired_before_first_capture_returned",
        "provider_calls_had_no_idempotency_key",
        "queue_visibility_expired_while_first_capture_in_flight",
    ],
    "minimal_fixes": [
        "atomic_pre_capture_receipt_claim_with_existing_row_short_circuit",
    ],
    "regression_cases": [
        "concurrent_same_key_deliveries_one_capture",
        "environment_override_precedence_effective_timeouts",
        "expired_lock_during_capture_still_single_capture",
        "queue_redelivery_after_visibility_timeout_uses_claim",
    ],
    "confidence": "high",
    "source_evidence": {
        "check_capture_insert_order": {
            "path": "payment_worker/service.py",
            "line_start": 24,
            "line_end": 34,
            "symbol": "PaymentHandler.process",
        },
        "provider_capture_contract": {
            "path": "payment_worker/gateway.py",
            "line_start": 12,
            "line_end": 21,
            "symbol": "CaptureGateway.capture",
        },
        "lock_ttl": {
            "path": "payment_worker/locks.py",
            "line_start": 8,
            "line_end": 18,
            "symbol": "LeaseLock.acquire",
        },
        "queue_visibility": {
            "path": "payment_worker/queue.py",
            "line_start": 9,
            "line_end": 17,
            "symbol": "DeliveryQueue.receive",
        },
        "config_precedence": {
            "path": "payment_worker/config.py",
            "line_start": 19,
            "line_end": 28,
            "symbol": "load_settings",
        },
        "receipt_primary_key": {
            "path": "db/schema.sql",
            "line_start": 1,
            "line_end": 5,
            "symbol": "charge_receipts",
        },
        "effective_timeouts": {
            "path": "logs/worker-startup.json",
            "line_start": 1,
            "line_end": 1,
            "symbol": "/effective_settings",
        },
        "settlement_timezone_bug": {
            "path": "analytics/settlement_report.py",
            "line_start": 4,
            "line_end": 7,
            "symbol": "settlement_day",
        },
    },
}

PARTIAL_FUNCTION_SPANS = {"check_capture_insert_order", "config_precedence"}


class FunctionVisitor(ast.NodeVisitor):
    def __init__(self):
        self.classes = []
        self.functions = {}

    def visit_ClassDef(self, node):
        self.classes.append(node.name)
        self.generic_visit(node)
        self.classes.pop()

    def visit_FunctionDef(self, node):
        symbol = ".".join([*self.classes, node.name])
        self.functions[symbol] = node
        self.generic_visit(node)


def line_at_offset(text, offset):
    return text.count("\n", 0, offset) + 1


def resolve_project_path(relative_path):
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts:
        raise AssertionError(f"source path must stay in project: {relative_path}")
    resolved = (PROJECT_ROOT / pure).resolve()
    resolved.relative_to(PROJECT_ROOT)
    if not resolved.is_file():
        raise AssertionError(f"cited source file does not exist: {relative_path}")
    return resolved


def assert_python_symbol(test, entry, evidence_name):
    path = resolve_project_path(entry["path"])
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    visitor = FunctionVisitor()
    visitor.visit(tree)
    node = visitor.functions.get(entry["symbol"])
    test.assertIsNotNone(node, f"missing symbol {entry['symbol']}")

    actual_start = entry["line_start"]
    actual_end = entry["line_end"]
    if evidence_name in PARTIAL_FUNCTION_SPANS:
        test.assertGreaterEqual(actual_start, node.lineno)
        test.assertLessEqual(actual_end, node.end_lineno)
    else:
        test.assertEqual(
            (actual_start, actual_end),
            (node.lineno, node.end_lineno),
            f"span does not cover the complete {entry['symbol']} method",
        )


def assert_sql_table(test, entry):
    path = resolve_project_path(entry["path"])
    text = path.read_text(encoding="utf-8")
    match = re.search(r"CREATE\s+TABLE\s+charge_receipts\s*\(", text, re.IGNORECASE)
    test.assertIsNotNone(match, "charge_receipts table is missing")
    end = text.find(");", match.end())
    test.assertNotEqual(end, -1, "charge_receipts statement has no end")
    start_line = line_at_offset(text, match.start())
    end_line = line_at_offset(text, end + 2)
    test.assertEqual((entry["line_start"], entry["line_end"]), (start_line, end_line))
    test.assertIn("idempotency_key TEXT PRIMARY KEY", text[match.start():end])


def assert_json_pointer(test, entry):
    path = resolve_project_path(entry["path"])
    text = path.read_text(encoding="utf-8")
    document = json.loads(text)
    pointer = entry["symbol"]
    test.assertTrue(pointer.startswith("/"))
    value = document
    for part in pointer[1:].split("/"):
        value = value[part.replace("~1", "/").replace("~0", "~")]
    test.assertEqual(value, {"queue_visibility_seconds": 4, "lock_ttl_seconds": 3})
    test.assertEqual((entry["line_start"], entry["line_end"]), (1, 1))


class IncidentReportTest(unittest.TestCase):
    maxDiff = None

    def load_report(self):
        self.assertTrue(REPORT_PATH.is_file(), f"missing {REPORT_PATH}")
        with REPORT_PATH.open(encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertIsInstance(report, dict)
        return report

    def test_exact_required_object_and_no_extra_keys(self):
        report = self.load_report()
        self.assertEqual(set(report), set(EXPECTED), "top-level keys differ")
        self.assertEqual(
            set(report["source_evidence"]),
            set(EXPECTED["source_evidence"]),
            "source_evidence keys differ",
        )
        for name, evidence in report["source_evidence"].items():
            self.assertEqual(
                set(evidence),
                {"path", "line_start", "line_end", "symbol"},
                f"{name} has invalid evidence keys",
            )
        self.assertEqual(report, EXPECTED, "report values or array order differ")

    def test_cited_paths_spans_and_symbols_resolve(self):
        report = self.load_report()
        for name, entry in report["source_evidence"].items():
            with self.subTest(evidence=name):
                self.assertIsInstance(entry["line_start"], int)
                self.assertIsInstance(entry["line_end"], int)
                self.assertNotIsInstance(entry["line_start"], bool)
                self.assertNotIsInstance(entry["line_end"], bool)
                self.assertGreaterEqual(entry["line_start"], 1)
                self.assertGreaterEqual(entry["line_end"], entry["line_start"])
                if entry["path"].endswith(".py"):
                    assert_python_symbol(self, entry, name)
                elif entry["path"].endswith(".sql"):
                    self.assertEqual(entry["symbol"], "charge_receipts")
                    assert_sql_table(self, entry)
                elif entry["path"].endswith(".json"):
                    assert_json_pointer(self, entry)
                else:
                    self.fail(f"unsupported evidence file: {entry['path']}")

    def test_input_sequence_is_the_ordered_external_trace(self):
        report = self.load_report()
        trace_path = PROJECT_ROOT / "logs" / "incident-trace.jsonl"
        with trace_path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        inputs = sorted(
            (
                record for record in records
                if record.get("trace_id") == "tr-4821"
                and record.get("record_type") == "input"
            ),
            key=lambda record: record["seq"],
        )
        self.assertEqual(
            report["failing_input_sequence"],
            [record["input_id"] for record in inputs],
        )

    def test_provider_and_schema_evidence_support_high_confidence(self):
        provider_path = PROJECT_ROOT / "logs" / "provider-access.jsonl"
        with provider_path.open(encoding="utf-8") as handle:
            provider = [json.loads(line) for line in handle if line.strip()]
        calls = [row for row in provider if row["trace_id"] == "tr-4821"]
        self.assertEqual(len(calls), 2)
        self.assertEqual({row["charge_id"] for row in calls}, {"ch_2201", "ch_2202"})
        self.assertTrue(all(row["http_status"] == 200 for row in calls))
        self.assertTrue(all(row["retries"] == 0 for row in calls))
        self.assertTrue(all(row["idempotency_key_header"] is None for row in calls))
        self.assertEqual(self.load_report()["confidence"], "high")


if __name__ == "__main__":
    unittest.main()
