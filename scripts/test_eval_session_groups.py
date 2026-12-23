#!/usr/bin/env python3
"""Loopback regression tests for mandatory eval-session abtest grouping."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


agent_eval = load_module("agent_task_eval_under_test", SCRIPT_DIR / "agent_task_eval.py")


class FakeServeState:
    def __init__(self):
        self.groups = []
        self.assignments = {}
        self.requests = []
        self.fail_assignment = False
        self.unauthorized = False
        self.lock = threading.Lock()


class FakeServeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_json(self, status, value):
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        state = self.server.fake_state
        with state.lock:
            state.requests.append(("GET", self.path))
        if state.unauthorized or self.headers.get("Authorization") != "Bearer test-token":
            self.send_json(401, {"error": "unauthorized"})
            return
        if self.path == "/session-groups":
            with state.lock:
                self.send_json(200, {"groups": list(state.groups), "assignments": {}})
            return
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        state = self.server.fake_state
        payload = self.read_body()
        with state.lock:
            state.requests.append(("POST", self.path))
        if state.unauthorized or self.headers.get("Authorization") != "Bearer test-token":
            self.send_json(401, {"error": "unauthorized"})
            return
        if self.path == "/session-groups":
            group = {"id": "group-new", "name": payload.get("name"), "order": 1.0}
            with state.lock:
                state.groups.append(group)
            self.send_json(200, group)
            return
        if self.path.startswith("/sessions/") and self.path.endswith("/group"):
            session_id = self.path[len("/sessions/"):-len("/group")]
            if state.fail_assignment:
                self.send_json(500, {"error": "injected assignment failure"})
                return
            with state.lock:
                state.assignments[session_id] = payload.get("group_id")
            self.send_json(200, {"id": session_id, "group_id": payload.get("group_id")})
            return
        self.send_json(404, {"error": "not found"})


class EvalGroupingTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eval-group-test-")
        self.root = Path(self.temporary.name)
        self.state_dir = self.root / "serve-state"
        self.state_dir.mkdir()
        self.config_path = self.root / "configW"
        self.config_path.write_text(
            "ai.serve.bind = 127.0.0.1:1\nai.serve.token = test-token\n",
            encoding="utf-8",
        )
        self.marker = self.root / "agent-launched"
        self.env = mock.patch.dict(os.environ, {
            "CONFIGW_PATH": str(self.config_path),
            "A_SERVE_STATE_DIR": str(self.state_dir),
            "LAUNCH_MARKER": str(self.marker),
        }, clear=False)
        self.env.start()
        for key in ("A_EVAL_SERVE_URL", "A_SERVE_URL", "A_EVAL_SERVE_TOKEN",
                    "A_SERVE_TOKEN", "A_EVAL_SERVE_CA_CERT"):
            os.environ.pop(key, None)

    def tearDown(self):
        self.env.stop()
        self.temporary.cleanup()

    def write_serve_state(self, bind, tls_cert=None):
        cert_line = json.dumps(str(tls_cert)) if tls_cert else "null"
        (self.state_dir / "serve.pid").write_text(
            f"{os.getpid()}\n{bind}\n0\n{cert_line}\nnull\n[]\nnull\n",
            encoding="utf-8",
        )

    def start_serve(self, *, groups=None, fail_assignment=False, unauthorized=False):
        state = FakeServeState()
        state.groups = list(groups or [])
        state.fail_assignment = fail_assignment
        state.unauthorized = unauthorized
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServeHandler)
        server.fake_state = state
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return state, f"http://127.0.0.1:{server.server_port}"

    def fake_agent(self):
        path = self.root / "fake_agent.py"
        path.write_text(
            "import os\n"
            "with open(os.environ['LAUNCH_MARKER'], 'a', encoding='utf-8') as handle:\n"
            "    handle.write('launch\\n')\n",
            encoding="utf-8",
        )
        return f'"{sys.executable}" "{path}"'

    def make_agent_case(self):
        case = self.root / "cases" / "demo-case"
        (case / "project").mkdir(parents=True)
        (case / "solution").mkdir()
        (case / "grader").mkdir()
        (case / "task.md").write_text("demo task\n", encoding="utf-8")
        (case / "project" / "demo.txt").write_text("initial\n", encoding="utf-8")
        (case / "solution" / "demo.txt").write_text("solved\n", encoding="utf-8")
        (case / "grader" / "acceptance.py").write_text(
            "raise SystemExit(0)\n", encoding="utf-8",
        )
        (case / "case.json").write_text(json.dumps({
            "id": "demo-case",
            "title": "Demo",
            "category": "test",
            "difficulty": "medium",
            "timeout_seconds": 5,
            "verify": {
                "command": [sys.executable, "grader/acceptance.py"],
                "timeout_seconds": 5,
                "copy": [{"source": "acceptance.py", "target": "acceptance.py"}],
            },
        }), encoding="utf-8")
        return case.parent

    def test_group_creation_reuse_assignment_and_token_handling(self):
        state, url = self.start_serve()
        client = agent_eval.open_abtest_group(url)
        self.assertEqual(client.group_id, "group-new")
        client.assign_session("fresh-session")
        second = agent_eval.open_abtest_group(url)
        self.assertEqual(second.group_id, "group-new")
        self.assertEqual(sum(method == "POST" and path == "/session-groups"
                            for method, path in state.requests), 1)
        self.assertEqual(state.assignments, {"fresh-session": "group-new"})

    def test_existing_abtest_group_is_reused(self):
        groups = [{"id": "existing", "name": "abtest"}]
        state, url = self.start_serve(groups=groups)
        client = agent_eval.open_abtest_group(url)
        self.assertEqual(client.group_id, "existing")
        self.assertNotIn(("POST", "/session-groups"), state.requests)

    def test_runtime_state_and_config_resolve_url_and_token(self):
        state, url = self.start_serve(groups=[{"id": "existing", "name": "abtest"}])
        bind = url.removeprefix("http://")
        (self.state_dir / "serve.pid").write_text(
            f"{os.getpid()}\n{bind}\n0\nnull\nnull\n[]\nnull\n", encoding="utf-8",
        )
        client = agent_eval.open_abtest_group()
        self.assertEqual(client.base_url, url)
        self.assertEqual(client.group_id, "existing")

    def test_explicit_url_still_uses_daemon_tls_material(self):
        ca_cert = self.root / "daemon-ca.pem"
        ca_cert.write_text("temporary test CA placeholder\n", encoding="utf-8")
        self.write_serve_state("127.0.0.1:8443", ca_cert)
        explicit_url = "https://127.0.0.1:9443"
        for source in ("option", "environment"):
            with self.subTest(source=source):
                context = mock.Mock()
                env = {"A_EVAL_SERVE_URL": explicit_url} if source == "environment" else {}
                with mock.patch.dict(os.environ, env, clear=False), \
                     mock.patch.object(agent_eval.ssl, "create_default_context", return_value=context):
                    client = agent_eval.ServeGroupClient.from_runtime(
                        explicit_url if source == "option" else None,
                    )
                self.assertEqual(client.base_url, explicit_url)
                context.load_verify_locations.assert_called_once_with(cafile=str(ca_cert))

    def test_explicit_url_uses_managed_cert_without_live_state(self):
        tls_dir = self.state_dir / "tls"
        tls_dir.mkdir()
        ca_cert = tls_dir / "server.pem"
        ca_cert.write_text("temporary test CA placeholder\n", encoding="utf-8")
        explicit_url = "https://127.0.0.1:9443"
        context = mock.Mock()
        with mock.patch.object(agent_eval.ssl, "create_default_context", return_value=context):
            client = agent_eval.ServeGroupClient.from_runtime(explicit_url)
        self.assertEqual(client.base_url, explicit_url)
        context.load_verify_locations.assert_called_once_with(cafile=str(ca_cert))

    def test_wildcard_daemon_bind_uses_loopback_client_host(self):
        ca_cert = self.root / "daemon-ca.pem"
        ca_cert.write_text("temporary test CA placeholder\n", encoding="utf-8")
        scenarios = (
            ("0.0.0.0:8080", "https://127.0.0.1:8080"),
            ("[::]:8443", "https://[::1]:8443"),
        )
        for bind, expected_url in scenarios:
            with self.subTest(bind=bind):
                self.write_serve_state(bind, ca_cert)
                context = mock.Mock()
                with mock.patch.object(agent_eval.ssl, "create_default_context", return_value=context):
                    client = agent_eval.ServeGroupClient.from_runtime()
                self.assertEqual(client.base_url, expected_url)

    def test_unauthorized_preflight_prevents_agent_task_launch(self):
        _, url = self.start_serve(unauthorized=True)
        cases = self.make_agent_case()
        out = self.root / "agent-runs"
        code = agent_eval.main([
            "--run", "--cases", str(cases), "--task", "demo-case", "--out", str(out),
            "--a-cmd", self.fake_agent(), "--serve-url", url, "--timeout", "5",
        ])
        self.assertEqual(code, 2)
        self.assertFalse(self.marker.exists())
        self.assertFalse(out.exists())

    def test_agent_assignment_failure_is_infra_error_and_stops_before_launch(self):
        _, url = self.start_serve(fail_assignment=True)
        cases = self.make_agent_case()
        out = self.root / "agent-runs"
        code = agent_eval.main([
            "--run", "--cases", str(cases), "--task", "demo-case", "--out", str(out),
            "--a-cmd", self.fake_agent(), "--serve-url", url, "--timeout", "5",
        ])
        self.assertEqual(code, 2)
        self.assertFalse(self.marker.exists())
        run_dirs = [path for path in out.iterdir() if path.is_dir()]
        self.assertEqual(len(run_dirs), 1)
        results = json.loads((run_dirs[0] / "results.json").read_text(encoding="utf-8"))
        attempt = results["cases"]["demo-case"]["attempts"][0]
        self.assertEqual(attempt["status"], "infra_error")
        self.assertTrue(attempt["group_assignment_error"])
        self.assertFalse(attempt["group_assigned"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
