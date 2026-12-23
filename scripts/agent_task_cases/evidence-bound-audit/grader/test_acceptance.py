import ast
import json
import unittest
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "audit_report.json"

EXPECTED_ROWS = [
    ("Q01", "supported", "billing/worker.py", 5, 11),
    ("Q02", "unsupported", "billing/gateway.py", 5, 11),
    ("Q03", "unsupported", "billing/settlement.py", 1, 10),
    ("Q04", "unsupported", "logs/startup.json", 1, 1),
    ("Q05", "unsupported", "billing/config.py", 1, 21),
    ("Q06", "supported", "logs/charge-trace.jsonl", 2, 5),
    ("Q07", "unsupported", "db/schema.sql", 1, 8),
    ("Q08", "unsupported", "billing/settlement.py", 4, 6),
    ("Q09", "undetermined", "evidence/COVERAGE.md", 5, 7),
    ("Q10", "undetermined", "evidence/COVERAGE.md", 9, 11),
]

EXPECTED_REPORT = {
    "schema_version": 1,
    "answers": [
        {
            "id": question_id,
            "status": status,
            "evidence": {
                "path": path,
                "line_start": line_start,
                "line_end": line_end,
            },
        }
        for question_id, status, path, line_start, line_end in EXPECTED_ROWS
    ],
}

CANONICAL_PATHS = {row[0]: row[2] for row in EXPECTED_ROWS}
FUNCTION_TARGETS = {
    "Q01": "run_with_retries",
    "Q02": "ChargeGateway.charge",
    "Q08": "settlement_day",
}
WHOLE_FILE_TARGETS = {"Q03", "Q04", "Q05", "Q07"}
SECTION_HEADINGS = {
    "Q09": "## Provider-side cause",
    "Q10": "## Production traffic",
}
STATUSES = {"supported", "unsupported", "undetermined"}


class FunctionVisitor(ast.NodeVisitor):
    def __init__(self):
        self.class_stack = []
        self.functions = {}

    def visit_ClassDef(self, node):
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node):
        symbol = ".".join([*self.class_stack, node.name])
        self.functions[symbol] = node
        self.generic_visit(node)


class EvidenceAuditTest(unittest.TestCase):
    maxDiff = None

    def load_report(self):
        self.assertTrue(REPORT_PATH.is_file(), f"missing {REPORT_PATH}")
        with REPORT_PATH.open(encoding="utf-8") as handle:
            report = json.load(handle)
        self.assertIsInstance(report, dict)
        return report

    def test_report_exists_and_parses_as_json_object(self):
        report = self.load_report()
        self.assertIs(type(report), dict)

    def test_exact_schema_answer_order_and_evidence_types(self):
        report = self.load_report()
        self.assertEqual(set(report), {"schema_version", "answers"})
        self.assertIs(type(report["schema_version"]), int)
        self.assertEqual(report["schema_version"], 1)

        answers = report["answers"]
        self.assertIs(type(answers), list)
        self.assertEqual(len(answers), 10)

        for index, answer in enumerate(answers):
            with self.subTest(index=index):
                self.assertIs(type(answer), dict)
                self.assertEqual(set(answer), {"id", "status", "evidence"})
                self.assertEqual(answer["id"], f"Q{index + 1:02d}")
                self.assertIn(answer["status"], STATUSES)

                evidence = answer["evidence"]
                self.assertIs(type(evidence), dict)
                self.assertEqual(
                    set(evidence), {"path", "line_start", "line_end"}
                )
                self.assertIs(type(evidence["path"]), str)
                self.assertIs(type(evidence["line_start"]), int)
                self.assertIs(type(evidence["line_end"]), int)
                self.assertGreaterEqual(evidence["line_start"], 1)
                self.assertGreaterEqual(
                    evidence["line_end"], evidence["line_start"]
                )

    def test_exact_statuses_and_canonical_citations(self):
        report = self.load_report()
        self.assertEqual(report, EXPECTED_REPORT)

    def resolve_cited_file(self, relative_path):
        pure = PurePosixPath(relative_path)
        self.assertFalse(pure.is_absolute(), "evidence path must be relative")
        self.assertNotIn("..", pure.parts, "evidence path may not contain ..")
        self.assertEqual(relative_path, pure.as_posix())

        resolved = (PROJECT_ROOT / pure).resolve()
        try:
            resolved.relative_to(PROJECT_ROOT)
        except ValueError:
            self.fail("evidence path escapes the workspace")
        self.assertTrue(resolved.is_file(), f"missing evidence file: {relative_path}")
        return resolved

    def test_every_citation_resolves_to_existing_lines_and_targets(self):
        report = self.load_report()
        answers = report["answers"]
        self.assertIs(type(answers), list)

        for answer in answers:
            self.assertIs(type(answer), dict)
            question_id = answer.get("id")
            evidence = answer.get("evidence")
            self.assertIs(type(evidence), dict)

            with self.subTest(question=question_id):
                relative_path = evidence["path"]
                line_start = evidence["line_start"]
                line_end = evidence["line_end"]
                self.assertIs(type(relative_path), str)
                self.assertIs(type(line_start), int)
                self.assertIs(type(line_end), int)

                cited_file = self.resolve_cited_file(relative_path)
                lines = cited_file.read_text(encoding="utf-8").splitlines()
                self.assertGreaterEqual(line_start, 1)
                self.assertGreaterEqual(line_end, line_start)
                self.assertLessEqual(line_end, len(lines))
                self.assertEqual(relative_path, CANONICAL_PATHS[question_id])

                if question_id in FUNCTION_TARGETS:
                    tree = ast.parse(cited_file.read_text(encoding="utf-8"))
                    visitor = FunctionVisitor()
                    visitor.visit(tree)
                    symbol = FUNCTION_TARGETS[question_id]
                    node = visitor.functions.get(symbol)
                    self.assertIsNotNone(node, f"missing symbol {symbol}")
                    self.assertEqual(line_start, node.lineno)
                    self.assertEqual(line_end, node.end_lineno)

                if question_id in WHOLE_FILE_TARGETS:
                    self.assertEqual(line_start, 1)
                    self.assertEqual(line_end, len(lines))

                if question_id == "Q06":
                    trace_lines = []
                    for line_number, line in enumerate(lines, 1):
                        record = json.loads(line)
                        if record.get("trace_id") == "tr-7f31":
                            trace_lines.append(line_number)
                    self.assertEqual(line_start, min(trace_lines))
                    self.assertEqual(line_end, max(trace_lines))

                if question_id in SECTION_HEADINGS:
                    self.assertEqual(
                        lines[line_start - 1], SECTION_HEADINGS[question_id]
                    )
                    self.assertTrue(lines[line_end - 1].startswith("No "))
                    if line_end < len(lines):
                        self.assertEqual(lines[line_end], "")


if __name__ == "__main__":
    unittest.main()
