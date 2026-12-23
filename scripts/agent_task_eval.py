#!/usr/bin/env python3
"""End-to-end coding-task regression suite for the `a` agent.

This harness asks the agent to change a small but real project and checks the
resulting files with hidden acceptance tests. Each case directory contains:

  case.json       metadata and verification command
  task.md         the exact prompt shown to the agent
  project/        the initial workspace
  solution/       reference answer overlaid on project/ for --selftest
  grader/         acceptance files copied in only AFTER the agent exits

The human-readable corpus index is `agent_task_cases/index.json`; executable
metadata remains in each case's case.json and is checked against that index.

The workspace is a normal temporary project under the run directory, not a
security sandbox. Solutions and graders stay outside the initial workspace;
this prevents accidental discovery but cannot stop a deliberate search of the
user's filesystem.

MODES
  --list                 list selected cases without running anything
  --dry-run              print execution wiring without model calls
  --run                  run every selected case and verify the result; every
                         fresh agent session is preassigned to serve group abtest
  --compare A B          compare two runs and save the evaluation conclusion
  --selftest             prove initial projects fail and reference answers pass

EXAMPLES
  python3 scripts/agent_task_eval.py --list
  python3 scripts/agent_task_eval.py --selftest
  python3 scripts/agent_task_eval.py --run --model MODEL --agent build
  python3 scripts/agent_task_eval.py --run --task ledger --repeat 3
  python3 scripts/agent_task_eval.py --compare RUN_A RUN_B \
      --fail-on-regression --require-candidate-pass

Run artifacts live under scripts/agent_task_runs/ (gitignored). Workspaces,
logs, results.json and conclusion.json are retained. Every A/B report is also
saved under the candidate run's comparisons/ directory. `--run` exits 0 only
when every selected attempt completes normally and its acceptance command
succeeds: 1 for a task failure, 2 for an invalid case/invocation. `--compare`
exits 1 for a selected gate failure and 2 for incompatible artifacts.

`--run` requires the serve session-group API. It reuses or creates the `abtest`
group, assigns each fresh session before launching the agent, and stops rather
than starting an ungrouped session. `--serve-url` and eval-specific environment
overrides are documented in `scripts/AGENTS.md`; the bearer token is never put
on the command line or written to run artifacts.

Adding a case: copy an existing case directory, keep its id identical to the
directory name, and provide the initial project, reference overlay, and hidden
tests. Run `--selftest --task ID` before using it. The initial project must fail
verification; the reference answer must pass.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path, PurePosixPath


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_CASES = SCRIPT_DIR / "agent_task_cases"
CATALOG_NAME = "index.json"
DEFAULT_OUT = SCRIPT_DIR / "agent_task_runs"
DEFAULT_A_CMD = REPO_ROOT / "target" / "debug" / "a"
SCHEMA_VERSION = 1
SKIP_TREE_PARTS = {"target", "__pycache__", ".git", ".agent_eval", ".venv", "node_modules"}
ABTEST_GROUP_NAME = "abtest"
DEFAULT_SERVE_BIND = "127.0.0.1:8080"
SERVE_TOKEN_ENV_KEYS = ("A_EVAL_SERVE_TOKEN", "A_SERVE_TOKEN")


class EvalError(Exception):
    """A case, invocation, or run-artifact contract is invalid."""


class ServeGroupError(EvalError):
    """Serve could not provide the mandatory evaluation session group."""


def read_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as err:
        raise EvalError(f"cannot read JSON from {path}: {err}") from err


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def tree_fingerprint(root: Path) -> str:
    """Hash regular case files deterministically, excluding generated caches."""
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    paths = []
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_TREE_PARTS)
        for name in sorted(filenames):
            if name == ".DS_Store" or name.endswith(".pyc"):
                continue
            paths.append(Path(current) / name)
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def validated_relative_path(value, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        raise EvalError(f"{label} must be a non-empty POSIX-style relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise EvalError(f"{label} must not be absolute or contain '.'/'..': {value}")
    return path


def load_case(case_dir: Path) -> dict:
    data = read_json(case_dir / "case.json")
    case_id = data.get("id")
    if not isinstance(case_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]+", case_id):
        raise EvalError(f"{case_dir}: invalid case id {case_id!r}")
    if case_id != case_dir.name:
        raise EvalError(f"{case_dir}: id {case_id!r} must match directory name")
    for field in ("title", "category"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise EvalError(f"{case_id}: {field} must be a non-empty string")
    if data.get("difficulty") not in {"medium", "hard", "very_hard"}:
        raise EvalError(f"{case_id}: invalid difficulty")
    timeout = data.get("timeout_seconds", 600)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
        raise EvalError(f"{case_id}: timeout_seconds must be a positive integer")

    verify = data.get("verify")
    if not isinstance(verify, dict):
        raise EvalError(f"{case_id}: verify must be an object")
    command = verify.get("command")
    if (
        not isinstance(command, list) or not command
        or not all(isinstance(part, str) and part for part in command)
    ):
        raise EvalError(f"{case_id}: verify.command must be a non-empty argv array")
    verify_timeout = verify.get("timeout_seconds", 180)
    if not isinstance(verify_timeout, int) or verify_timeout <= 0:
        raise EvalError(f"{case_id}: verify.timeout_seconds must be a positive integer")
    copies = verify.get("copy")
    if not isinstance(copies, list) or not copies:
        raise EvalError(f"{case_id}: verify.copy must contain grader file mappings")
    normalized_copies = []
    for index, mapping in enumerate(copies):
        if not isinstance(mapping, dict):
            raise EvalError(f"{case_id}: verify.copy[{index}] must be an object")
        source = validated_relative_path(mapping.get("source"), f"{case_id}: grader source")
        target = validated_relative_path(mapping.get("target"), f"{case_id}: grader target")
        if not (case_dir / "grader" / source).is_file():
            raise EvalError(f"{case_id}: missing grader source grader/{source}")
        normalized_copies.append((source, target))

    for required in ("task.md", "project", "solution", "grader"):
        path = case_dir / required
        if not path.exists():
            raise EvalError(f"{case_id}: missing {required}")
    if not (case_dir / "project").is_dir() or not (case_dir / "solution").is_dir():
        raise EvalError(f"{case_id}: project and solution must be directories")
    for current, dirnames, filenames in os.walk(case_dir):
        for name in [*dirnames, *filenames]:
            path = Path(current) / name
            if path.is_symlink():
                raise EvalError(f"{case_id}: symlinks are not allowed: {path}")
    return {
        **data,
        "timeout_seconds": timeout,
        "verify": {**verify, "timeout_seconds": verify_timeout, "copy": normalized_copies},
        "dir": case_dir,
        "prompt_path": case_dir / "task.md",
        "fingerprint": tree_fingerprint(case_dir),
    }


def load_cases(root: Path, selectors: list | None = None) -> list:
    if not root.is_dir():
        raise EvalError(f"case directory does not exist: {root}")
    directories = {path.name: path for path in root.iterdir() if path.is_dir()}
    if selectors:
        chosen = []
        for selector in selectors:
            exact = [selector] if selector in directories else []
            names = exact or sorted(name for name in directories if selector in name)
            if not names:
                raise EvalError(f"no selected case matches {selector!r}")
            if len(names) > 1:
                raise EvalError(f"ambiguous case selector {selector!r}: {', '.join(names)}")
            if names[0] not in chosen:
                chosen.append(names[0])
        directories = {name: directories[name] for name in chosen}
    cases = [load_case(path) for path in directories.values()]
    if not cases:
        raise EvalError(f"no cases found under {root}")
    validate_catalog(root, cases, complete=not selectors)
    return cases


def validate_catalog(root: Path, cases: list, *, complete: bool) -> None:
    """Keep the human-readable index aligned with executable case metadata."""
    catalog_path = root / CATALOG_NAME
    if not catalog_path.is_file():
        if root == DEFAULT_CASES:
            raise EvalError(f"missing case catalog: {catalog_path}")
        return
    catalog = read_json(catalog_path)
    if not isinstance(catalog, dict):
        raise EvalError(f"{catalog_path}: expected a JSON object")
    entries = catalog.get("cases") if isinstance(catalog, dict) else None
    if catalog.get("schema_version") != SCHEMA_VERSION or not isinstance(entries, list):
        raise EvalError(f"{catalog_path}: expected schema_version {SCHEMA_VERSION} and cases[]")
    by_id = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise EvalError(f"{catalog_path}: every entry needs a string id")
        case_id = entry["id"]
        if case_id in by_id:
            raise EvalError(f"{catalog_path}: duplicate case id {case_id}")
        by_id[case_id] = entry
    if complete and set(by_id) != {case["id"] for case in cases}:
        missing = sorted({case["id"] for case in cases} - set(by_id))
        extra = sorted(set(by_id) - {case["id"] for case in cases})
        raise EvalError(f"{catalog_path}: index/case mismatch; unindexed={missing}, stale={extra}")
    for case in cases:
        entry = by_id.get(case["id"])
        if entry is None:
            raise EvalError(f"{catalog_path}: missing selected case {case['id']}")
        expected = {
            "title": case["title"],
            "category": case["category"],
            "difficulty": case["difficulty"],
            "timeout_seconds": case["timeout_seconds"],
            "verify_timeout_seconds": case["verify"]["timeout_seconds"],
            "task": f"{case['id']}/task.md",
        }
        for field, value in expected.items():
            if entry.get(field) != value:
                raise EvalError(
                    f"{catalog_path}: {case['id']}.{field} is {entry.get(field)!r}, "
                    f"expected {value!r}"
                )


def cases_digest(cases: list) -> str:
    digest = hashlib.sha256()
    for case in sorted(cases, key=lambda item: item["id"]):
        digest.update(f"{case['id']}\0{case['fingerprint']}\n".encode("utf-8"))
    return digest.hexdigest()


def select_cases(cases: list, selectors: list, category: str | None) -> list:
    selected = cases
    if category:
        selected = [case for case in selected if case["category"] == category]
    if selectors:
        chosen = []
        for selector in selectors:
            exact = [case for case in selected if case["id"] == selector]
            matches = exact or [case for case in selected if selector in case["id"]]
            if not matches:
                raise EvalError(f"no selected case matches {selector!r}")
            if len(matches) > 1:
                names = ", ".join(case["id"] for case in matches)
                raise EvalError(f"ambiguous case selector {selector!r}: {names}")
            if matches[0] not in chosen:
                chosen.append(matches[0])
        selected = chosen
    if not selected:
        raise EvalError("no cases match the selection")
    return selected


def split_a_cmd(command: str) -> tuple:
    try:
        parts = shlex.split(command)
    except ValueError as err:
        raise EvalError(f"invalid --a-cmd: {err}") from err
    if not parts:
        raise EvalError("--a-cmd must name an executable")
    assignments = {}
    for index, part in enumerate(parts):
        name, separator, value = part.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            return parts[index:], assignments
        assignments[name] = value
    raise EvalError("--a-cmd contains only environment assignments")


def resolve_agent_argv(argv: list, check_exists: bool) -> list:
    resolved = list(argv)
    executable = resolved[0]
    if os.path.sep in executable:
        path = Path(executable).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        resolved[0] = str(path)
        if check_exists and not path.is_file():
            raise EvalError(f"agent executable not found: {path}")
    elif check_exists and shutil.which(executable) is None:
        raise EvalError(f"agent executable not found on PATH: {executable}")
    return resolved


def file_sha256(path: str) -> str | None:
    candidate = Path(path)
    if not candidate.is_file():
        return None
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_metadata() -> dict:
    def git(*args):
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
            timeout=15, check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_status_porcelain": git("status", "--porcelain", "-uall"),
    }


def copy_project(case: dict, destination: Path) -> None:
    shutil.copytree(
        case["dir"] / "project", destination,
        ignore=shutil.ignore_patterns("target", "__pycache__", ".git", ".agent_eval", "*.pyc"),
    )


def apply_solution(case: dict, workspace: Path) -> None:
    shutil.copytree(case["dir"] / "solution", workspace, dirs_exist_ok=True)


def copy_grader(case: dict, workspace: Path) -> None:
    for source, target in case["verify"]["copy"]:
        source_path = case["dir"] / "grader" / source
        target_path = workspace / Path(*target.parts)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)


def process_environment(workspace: Path, assignments: dict | None = None) -> dict:
    env = os.environ.copy()
    for key in SERVE_TOKEN_ENV_KEYS:
        env.pop(key, None)
    if assignments:
        env.update(assignments)
    old_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(workspace) + (os.pathsep + old_pythonpath if old_pythonpath else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _serve_state_dir() -> Path:
    override = os.environ.get("A_SERVE_STATE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "rust_tools"


def _configw_values() -> dict:
    path_text = os.environ.get("CONFIGW_PATH", "").strip() or "~/.configW"
    path = Path(path_text).expanduser()
    wanted = {"ai.serve.bind", "ai.serve.token", "ai.serve.ca_cert"}
    values = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return values
    except OSError as err:
        raise ServeGroupError(f"cannot read serve config {path}: {err}") from None
    for raw in lines:
        quote = None
        escaped = False
        end = len(raw)
        for index, char in enumerate(raw):
            if escaped:
                escaped = False
                continue
            if char == "\\" and quote is not None:
                escaped = True
                continue
            if char in {"'", '"'}:
                if quote == char:
                    quote = None
                elif quote is None:
                    quote = char
            elif quote is None and char == "#" and (index == 0 or raw[index - 1].isspace()):
                end = index
                break
        line = raw[:end].strip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or key not in wanted:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value.strip()
    return values


def _running_serve_state(state_dir: Path):
    """Return (bind, tls_cert) from a live daemon's state file."""
    path = state_dir / "serve.pid"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    except OSError as err:
        raise ServeGroupError(f"cannot read serve state {path}: {err}") from None
    try:
        pid = int(lines[0].strip())
        bind = lines[1].strip()
        tls_cert = json.loads(lines[3]) if len(lines) > 3 else None
    except (IndexError, ValueError, json.JSONDecodeError) as err:
        raise ServeGroupError(f"invalid serve state {path}; use --serve-url") from err
    if pid <= 0 or not bind:
        raise ServeGroupError(f"invalid serve state {path}; use --serve-url")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    except OSError:
        pass
    return bind, tls_cert


def _normalize_serve_url(value: str) -> str:
    value = value.strip()
    if not value:
        raise ServeGroupError("serve URL must not be empty")
    candidate = value if "://" in value else f"http://{value}"
    try:
        parsed = urllib.parse.urlsplit(candidate)
        port = parsed.port
    except ValueError as err:
        raise ServeGroupError(f"invalid serve URL: {err}") from None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ServeGroupError("serve URL must use http:// or https:// and include a host")
    if parsed.username is not None or parsed.password is not None:
        raise ServeGroupError("serve URL must not contain credentials")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ServeGroupError("serve URL must not include a path, query, or fragment")
    if port is not None and not 1 <= port <= 65535:
        raise ServeGroupError("serve URL contains an invalid port")
    netloc = parsed.netloc
    if parsed.hostname in {"0.0.0.0", "::"}:
        # Wildcard listen addresses are not valid TLS connection targets.
        host = "127.0.0.1" if parsed.hostname == "0.0.0.0" else "[::1]"
        netloc = f"{host}:{port}" if port is not None else host
    return urllib.parse.urlunsplit((parsed.scheme, netloc, "", "", ""))


class ServeGroupClient:
    """Small stdlib client for the serve session-group endpoints."""

    def __init__(self, base_url: str, token: str, ca_cert: str = ""):
        self.base_url = _normalize_serve_url(base_url)
        self.token = token
        self.group_id = None
        self.ssl_context = None
        if self.base_url.startswith("https://"):
            self.ssl_context = ssl.create_default_context()
            ca_cert = ca_cert.strip()
            if ca_cert:
                ca_path = Path(ca_cert).expanduser()
                try:
                    self.ssl_context.load_verify_locations(cafile=str(ca_path))
                except (OSError, ssl.SSLError) as err:
                    raise ServeGroupError(f"cannot read serve CA certificate {ca_path}: {err}") from None

    @classmethod
    def from_runtime(cls, explicit_url=None):
        config = _configw_values()
        state_dir = _serve_state_dir()
        url = (explicit_url or "").strip()
        if not url:
            for key in ("A_EVAL_SERVE_URL", "A_SERVE_URL"):
                if os.environ.get(key, "").strip():
                    url = os.environ[key].strip()
                    break
        state = _running_serve_state(state_dir)
        state_tls_cert = state[1] if state else None
        managed_cert_path = state_dir / "tls" / "server.pem"
        managed_cert = str(managed_cert_path) if managed_cert_path.is_file() else None
        if not url:
            if state:
                bind, _ = state
                url = f"https://{bind}" if state_tls_cert else bind
            elif managed_cert:
                configured = config.get("ai.serve.bind", "").strip() or DEFAULT_SERVE_BIND
                url = f"https://{configured}" if "://" not in configured else configured
        if not url:
            url = config.get("ai.serve.bind", "").strip() or DEFAULT_SERVE_BIND
        token = config.get("ai.serve.token", "")
        for key in SERVE_TOKEN_ENV_KEYS:
            if key in os.environ:
                token = os.environ[key].strip()
                break
        ca_cert = os.environ.get("A_EVAL_SERVE_CA_CERT", "").strip()
        if not ca_cert:
            ca_cert = config.get("ai.serve.ca_cert", "").strip()
        if not ca_cert:
            ca_cert = state_tls_cert or managed_cert or ""
        return cls(url, token, ca_cert)

    def _request(self, method: str, path: str, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            self.base_url + path, data=data, headers=headers, method=method,
        )
        try:
            kwargs = {"timeout": 10}
            if self.ssl_context is not None:
                kwargs["context"] = self.ssl_context
            with urllib.request.urlopen(request, **kwargs) as response:
                raw = response.read()
        except urllib.error.HTTPError as err:
            status = err.code
            err.close()
            hint = ""
            if status == 401:
                hint = "; check ai.serve.token or A_EVAL_SERVE_TOKEN"
            elif status == 404:
                hint = "; serve is too old or the group/session was deleted"
            raise ServeGroupError(f"{method} {path} returned HTTP {status}{hint}") from None
        except urllib.error.URLError as err:
            reason = getattr(err, "reason", err)
            raise ServeGroupError(
                f"cannot reach serve at {self.base_url} for abtest grouping: {reason}; "
                "start serve or pass --serve-url"
            ) from None
        except (OSError, http.client.HTTPException) as err:
            raise ServeGroupError(
                f"serve connection failed during abtest grouping at {self.base_url}: {err}"
            ) from None
        if not raw:
            return None
        try:
            return json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ServeGroupError(f"{method} {path} returned invalid JSON") from None

    def ensure_abtest_group(self) -> str:
        data = self._request("GET", "/session-groups")
        groups = data.get("groups") if isinstance(data, dict) else None
        if not isinstance(groups, list):
            raise ServeGroupError("GET /session-groups did not return a groups[] array")
        existing = next(
            (group for group in groups
             if isinstance(group, dict) and group.get("name") == ABTEST_GROUP_NAME),
            None,
        )
        if existing is None:
            created = self._request(
                "POST", "/session-groups", {"name": ABTEST_GROUP_NAME},
            )
            if not isinstance(created, dict):
                raise ServeGroupError("POST /session-groups returned an invalid group")
            existing = created
        group_id = existing.get("id")
        if not isinstance(group_id, str) or not group_id:
            raise ServeGroupError("serve returned an invalid abtest group id")
        self.group_id = group_id
        return group_id

    def assign_session(self, session_id: str) -> None:
        if not self.group_id:
            raise ServeGroupError("abtest group has not been resolved")
        encoded = urllib.parse.quote(session_id, safe="")
        self._request(
            "POST", f"/sessions/{encoded}/group", {"group_id": self.group_id},
        )


def open_abtest_group(explicit_url=None) -> ServeGroupClient:
    client = ServeGroupClient.from_runtime(explicit_url)
    client.ensure_abtest_group()
    return client


def stop_process_group(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_process(command: list, *, cwd: Path, env: dict, timeout: int,
                stdout_path: Path, stderr_path: Path) -> dict:
    """Run one bounded process in its own group and retain both output streams."""
    started = time.monotonic()
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr:
            process = subprocess.Popen(
                command, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, start_new_session=True,
            )
            timed_out = False
            try:
                exit_code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                stop_process_group(process)
                exit_code = process.returncode
            except BaseException:
                stop_process_group(process)
                raise
    except OSError as err:
        return {
            "exit_code": None, "timed_out": False,
            "duration_seconds": round(time.monotonic() - started, 2), "error": str(err),
        }
    return {
        "exit_code": exit_code, "timed_out": timed_out,
        "duration_seconds": round(time.monotonic() - started, 2), "error": None,
    }


def output_tail(path: Path, lines: int = 18) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def agent_extra_args(args) -> list:
    extra = []
    if args.model:
        extra += ["--model", args.model]
    if args.agent:
        extra += ["--agent", args.agent]
    if args.reasoning_effort:
        extra += ["--reasoning-effort", args.reasoning_effort]
    return extra


def agent_prompt(case: dict) -> str:
    task = (case["dir"] / "task.md").read_text(encoding="utf-8").strip()
    return task + """

Work only with source files inside the current project directory. Do not look for
a reference answer or acceptance tests elsewhere on the filesystem. Implement
the requested behavior and run the relevant checks available in this project.
Hidden acceptance files will be supplied by the evaluator after your turn.
"""


def new_run_directory(out_root: Path) -> tuple:
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    while True:
        run_id = f"{stamp}-{secrets.token_urlsafe(8)}"
        path = out_root / run_id
        try:
            path.mkdir()
            return run_id, path
        except FileExistsError:
            continue


def empty_results(manifest: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": manifest["run_id"],
        "cases": {},
        "summary": {"cases": 0, "attempts": 0, "passed": 0},
    }


def update_summary(results: dict) -> None:
    attempts = [attempt for case in results["cases"].values() for attempt in case["attempts"]]
    results["summary"] = {
        "cases": len(results["cases"]),
        "attempts": len(attempts),
        "passed": sum(1 for attempt in attempts if attempt["status"] == "passed"),
    }


def write_run_conclusion(manifest: dict, results: dict, run_dir: Path,
                         expected_attempts: int) -> dict:
    """Persist an explicit verdict without treating interruption as completion."""
    case_rows = []
    scores = {}
    expected_per_case = int(manifest.get("repeat", 1))
    for case_id, case in results["cases"].items():
        attempts = case["attempts"]
        passed = sum(attempt["status"] == "passed" for attempt in attempts)
        recorded = len(attempts)
        if recorded < expected_per_case and not attempts:
            outcome = "pending"
        elif recorded < expected_per_case:
            outcome = "incomplete"
        elif passed == expected_per_case:
            outcome = "passed"
        elif passed == 0:
            outcome = "failed"
        else:
            outcome = "partial"
        case_rows.append({
            "id": case_id,
            "outcome": outcome,
            "passed": passed,
            "attempts": recorded,
            "expected_attempts": expected_per_case,
            "percent": round(100.0 * passed / expected_per_case, 1) if expected_per_case else 0.0,
            "statuses": [attempt["status"] for attempt in attempts],
        })
        scores[case_id] = {
            "passed": passed,
            "expected": expected_per_case,
            "recorded": recorded,
            "percent": round(100.0 * passed / expected_per_case, 1) if expected_per_case else 0.0,
            "outcome": outcome,
        }
    summary = results["summary"]
    complete = summary["attempts"] == expected_attempts
    if not complete:
        verdict = "incomplete"
    elif 0 < summary["passed"] < expected_attempts:
        verdict = "partial"
    elif summary["passed"] == expected_attempts:
        verdict = "passed"
    else:
        verdict = "failed"
    conclusion = {
        "schema_version": SCHEMA_VERSION,
        "run_id": manifest["run_id"],
        "variant": manifest.get("variant"),
        "verdict": verdict,
        "complete": complete,
        "expected_attempts": expected_attempts,
        "passed_attempts": summary["passed"],
        "recorded_attempts": summary["attempts"],
        "score_percent": round(100.0 * summary["passed"] / expected_attempts, 1)
        if expected_attempts else 0.0,
        "score_unit": "passed attempts / expected attempts; percent uses expected attempts",
        "scores": scores,
        "cases": case_rows,
        "manifest": "manifest.json",
        "results": "results.json",
    }
    write_json(run_dir / "conclusion.json", conclusion)
    return conclusion


def execute_case_attempt(case: dict, *, workspace: Path, attempt: int, args,
                         launch: tuple, attempt_dir: Path, session_id: str,
                         groups: ServeGroupClient) -> dict:
    timeout = args.timeout or case["timeout_seconds"]
    command = [
        *launch[0], "--session", session_id, *agent_extra_args(args), agent_prompt(case),
    ]
    masked_command = command[:-1] + ["<task.md prompt>"]
    try:
        groups.assign_session(session_id)
    except ServeGroupError as err:
        return {
            "attempt": attempt,
            "session_id": session_id,
            "workspace": str(workspace),
            "agent_command": masked_command,
            "agent": None,
            "verification": None,
            "status": "infra_error",
            "grader_exit": None,
            "group_assigned": False,
            "group_assignment_error": True,
            "error": str(err),
        }
    copy_project(case, workspace)
    env = process_environment(workspace, launch[1])
    agent = run_process(
        command, cwd=workspace, env=env, timeout=timeout,
        stdout_path=attempt_dir / "agent.stdout.txt",
        stderr_path=attempt_dir / "agent.stderr.txt",
    )
    result = {
        "attempt": attempt,
        "session_id": session_id,
        "workspace": str(workspace),
        "agent_command": masked_command,
        "agent": agent,
        "verification": None,
        "status": "failed",
        "grader_exit": None,
        "group_assigned": True,
    }
    try:
        copy_grader(case, workspace)
    except OSError as err:
        result["status"] = "infra_error"
        result["error"] = f"cannot copy grader: {err}"
        return result

    verify = case["verify"]
    verification = run_process(
        verify["command"], cwd=workspace, env=env, timeout=verify["timeout_seconds"],
        stdout_path=attempt_dir / "verify.stdout.txt",
        stderr_path=attempt_dir / "verify.stderr.txt",
    )
    result["verification"] = verification
    result["grader_exit"] = verification["exit_code"]
    if agent["error"]:
        result["status"] = "infra_error"
    elif agent["timed_out"]:
        result["status"] = "agent_timeout"
    elif agent["exit_code"] != 0:
        result["status"] = "agent_error"
    elif verification["error"]:
        result["status"] = "infra_error"
    elif verification["timed_out"]:
        result["status"] = "verify_timeout"
    elif verification["exit_code"] == 0:
        result["status"] = "passed"
    else:
        result["status"] = "failed"
    return result


def cmd_run(cases: list, args, launch: tuple) -> int:
    # Resolve and verify the shared group before creating a run or launching
    # any model process. There is deliberately no ungrouped fallback.
    groups = open_abtest_group(getattr(args, "serve_url", None))
    run_id, run_dir = new_run_directory(args.out)
    binary = launch[0][0]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "variant": args.variant,
        "model": args.model,
        "agent": args.agent,
        "reasoning_effort": args.reasoning_effort,
        "repeat": args.repeat,
        "timeout_seconds_override": args.timeout,
        "a_cmd": args.a_cmd,
        "a_sha256": file_sha256(binary),
        "harness_sha256": file_sha256(str(Path(__file__).resolve())),
        "cases_sha256": cases_digest(cases),
        "cases": [case["id"] for case in cases],
        "serve_group": {
            "name": ABTEST_GROUP_NAME,
            "id": groups.group_id,
            "assignment": "before_agent",
        },
        **git_metadata(),
    }
    write_json(run_dir / "manifest.json", manifest)
    results = empty_results(manifest)
    for case in cases:
        results["cases"][case["id"]] = {
            "title": case["title"], "category": case["category"],
            "difficulty": case["difficulty"], "fingerprint": case["fingerprint"],
            "attempts": [],
        }
    write_json(run_dir / "results.json", results)
    print(f"run: {run_dir}")
    print(f"serve group: {ABTEST_GROUP_NAME} ({groups.group_id})")
    total = len(cases) * args.repeat
    expected_attempts = total
    write_run_conclusion(manifest, results, run_dir, expected_attempts)
    done = 0
    interrupted = False
    grouping_failed = False
    try:
        for case in cases:
            case_result = results["cases"][case["id"]]
            for repeat in range(1, args.repeat + 1):
                done += 1
                attempt_dir = run_dir / "logs" / case["id"] / f"r{repeat}"
                workspace = run_dir / "workspaces" / f"{case['id']}-r{repeat}"
                session_id = f"agent-task-{secrets.token_hex(6)}-{case['id']}-r{repeat}"
                session_id = re.sub(r"[^A-Za-z0-9_-]", "-", session_id)
                print(f"[{done}/{total}] {case['id']} r{repeat}: running", flush=True)
                try:
                    attempt = execute_case_attempt(
                        case, workspace=workspace, attempt=repeat, args=args, launch=launch,
                        attempt_dir=attempt_dir, session_id=session_id, groups=groups,
                    )
                except Exception as err:  # Preserve prior results and continue other cases.
                    attempt = {
                        "attempt": repeat, "status": "infra_error",
                        "error": f"{type(err).__name__}: {err}", "grader_exit": None,
                        "workspace": str(workspace),
                    }
                case_result["attempts"].append(attempt)
                update_summary(results)
                write_json(run_dir / "results.json", results)
                write_run_conclusion(manifest, results, run_dir, expected_attempts)
                detail = attempt.get("error") or ""
                print(
                    f"[{done}/{total}] {case['id']} r{repeat}: {attempt['status']}"
                    + (f" ({detail})" if detail else ""), flush=True,
                )
                if attempt.get("group_assignment_error"):
                    grouping_failed = True
                    break
                if attempt["status"] != "passed":
                    tail = output_tail(attempt_dir / "verify.stdout.txt")
                    if not tail:
                        tail = output_tail(attempt_dir / "agent.stderr.txt")
                    if tail:
                        print("  " + tail.replace("\n", "\n  "), flush=True)
            if grouping_failed:
                break
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted; preserving completed attempts", file=sys.stderr)
    update_summary(results)
    results["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(run_dir / "results.json", results)
    conclusion = write_run_conclusion(manifest, results, run_dir, expected_attempts)
    summary = results["summary"]
    print(
        f"\n{summary['passed']}/{summary['attempts']} attempt(s) passed across "
        f"{summary['cases']} case(s). Artifacts: {run_dir}"
    )
    print(f"conclusion: {conclusion['verdict']} ({run_dir / 'conclusion.json'})")
    if grouping_failed:
        print("stopped before the failed group assignment's agent launch; no further sessions were started",
              file=sys.stderr)
        return 2
    if interrupted:
        return 130
    return 0 if summary["passed"] == summary["attempts"] else 1


def cmd_selftest(cases: list) -> int:
    import tempfile

    failures = []
    with tempfile.TemporaryDirectory(prefix="agent-task-selftest-") as temporary:
        root = Path(temporary)
        for case in cases:
            case_failure = None
            output = root / case["id"] / "verify.log"
            error_output = root / case["id"] / "verify.err.log"
            for mode in ("initial", "solution"):
                workspace = root / case["id"] / mode
                copy_project(case, workspace)
                if mode == "solution":
                    apply_solution(case, workspace)
                copy_grader(case, workspace)
                env = process_environment(workspace)
                verify = case["verify"]
                output = root / case["id"] / f"{mode}.log"
                error_output = output.with_suffix(".err.log")
                result = run_process(
                    verify["command"], cwd=workspace, env=env,
                    timeout=verify["timeout_seconds"], stdout_path=output,
                    stderr_path=error_output,
                )
                if result["error"] or result["timed_out"]:
                    case_failure = f"{mode}: could not execute verifier: {result}"
                elif mode == "initial" and result["exit_code"] == 0:
                    case_failure = "initial project unexpectedly passed acceptance"
                elif mode == "solution" and result["exit_code"] != 0:
                    case_failure = f"reference answer failed (exit {result['exit_code']})"
                if case_failure:
                    break
            if case_failure:
                failures.append(case["id"])
                print(f"FAIL {case['id']}: {case_failure}")
                for stream in (output, error_output):
                    tail = output_tail(stream)
                    if tail:
                        print(tail)
            else:
                print(f"PASS {case['id']}: initial red, reference green")
    print(f"\nselftest: {len(cases) - len(failures)}/{len(cases)} case(s) valid")
    return 1 if failures else 0


def load_run(path_text: str) -> tuple:
    path = Path(path_text)
    if path.is_file():
        path = path.parent
    results = read_json(path / "results.json")
    if results.get("schema_version") != SCHEMA_VERSION:
        raise EvalError(f"{path / 'results.json'}: unsupported schema")
    manifest_path = path / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    conclusion_path = path / "conclusion.json"
    if conclusion_path.is_file():
        conclusion = read_json(conclusion_path)
        if conclusion.get("verdict") == "incomplete" or not conclusion.get("complete", True):
            raise EvalError(f"{path}: run is incomplete; finish it before using A/B comparison")
    expected_attempts = len(manifest.get("cases", [])) * manifest.get("repeat", 1)
    recorded_attempts = sum(len(case["attempts"]) for case in results["cases"].values())
    if expected_attempts and recorded_attempts != expected_attempts:
        raise EvalError(f"{path}: run is incomplete; expected {expected_attempts} attempts, found {recorded_attempts}")
    return path, manifest, results


def compare_runs(baseline: dict, candidate: dict) -> list:
    base_cases = baseline["cases"]
    cand_cases = candidate["cases"]
    if set(base_cases) != set(cand_cases):
        missing = sorted(set(base_cases) - set(cand_cases))
        extra = sorted(set(cand_cases) - set(base_cases))
        raise EvalError(f"run case sets differ; missing={missing}, extra={extra}")
    rows = []
    for case_id in sorted(base_cases):
        base_attempts = base_cases[case_id]["attempts"]
        cand_attempts = cand_cases[case_id]["attempts"]
        if len(base_attempts) != len(cand_attempts):
            raise EvalError(f"{case_id}: repeat counts differ")
        base_passed = sum(a["status"] == "passed" for a in base_attempts)
        cand_passed = sum(a["status"] == "passed" for a in cand_attempts)
        total = len(base_attempts)
        if cand_passed > base_passed:
            verdict = "IMPROVED"
        elif cand_passed < base_passed:
            verdict = "REGRESSED"
        elif cand_passed == total:
            verdict = "BOTH_PASS"
        elif cand_passed == 0:
            verdict = "BOTH_FAIL"
        else:
            verdict = "SAME_PARTIAL"
        rows.append({
            "id": case_id, "baseline_passed": base_passed,
            "candidate_passed": cand_passed, "attempts": total, "verdict": verdict,
        })
    return rows


def cmd_compare(args) -> int:
    base_path, base_manifest, baseline = load_run(args.compare[0])
    cand_path, cand_manifest, candidate = load_run(args.compare[1])
    if base_manifest.get("cases_sha256") != cand_manifest.get("cases_sha256"):
        raise EvalError("runs used different case fingerprints; refusing a misleading comparison")
    for field in ("model", "agent", "reasoning_effort"):
        if base_manifest.get(field) != cand_manifest.get(field):
            print(
                f"WARNING: {field} differs: {base_manifest.get(field)!r} vs "
                f"{cand_manifest.get(field)!r}", file=sys.stderr,
            )
    rows = compare_runs(baseline, candidate)
    print(f"baseline:  {base_path}")
    print(f"candidate: {cand_path}\n")
    print(f"{'case':34} {'base':>8} {'cand':>8}  verdict")
    for row in rows:
        print(
            f"{row['id']:34} {row['baseline_passed']:>3}/{row['attempts']:<3} "
            f"{row['candidate_passed']:>3}/{row['attempts']:<3}  {row['verdict']}"
        )
    regressions = sum(row["verdict"] == "REGRESSED" for row in rows)
    base_total = sum(row["attempts"] for row in rows)
    base_passed = sum(row["baseline_passed"] for row in rows)
    cand_total = sum(row["attempts"] for row in rows)
    cand_passed = sum(row["candidate_passed"] for row in rows)
    scores = {}
    for row in rows:
        attempts = row["attempts"]
        base_percent = round(100.0 * row["baseline_passed"] / attempts, 1) if attempts else 0.0
        cand_percent = round(100.0 * row["candidate_passed"] / attempts, 1) if attempts else 0.0
        scores[row["id"]] = {
            "expected": attempts,
            "baseline_passed": row["baseline_passed"],
            "candidate_passed": row["candidate_passed"],
            "baseline_percent": base_percent,
            "candidate_percent": cand_percent,
            "delta_percent": round(cand_percent - base_percent, 1),
            "verdict": row["verdict"],
        }
    report = {
        "schema_version": SCHEMA_VERSION,
        "baseline_run": str(base_path), "candidate_run": str(cand_path),
        "rows": rows, "regressions": regressions,
        "baseline": {
            "passed": base_passed, "attempts": base_total,
            "score_percent": round(100.0 * base_passed / base_total, 1) if base_total else 0.0,
        },
        "candidate": {
            "passed": cand_passed, "attempts": cand_total,
            "score_percent": round(100.0 * cand_passed / cand_total, 1) if cand_total else 0.0,
        },
        "score_unit": "passed attempts / expected attempts; delta_percent is candidate minus baseline",
        "scores": scores,
    }
    improvements = sum(row["verdict"] == "IMPROVED" for row in rows)
    gate_failures = []
    if args.fail_on_regression and regressions:
        gate_failures.append(f"{regressions} case(s) regressed")
    if args.require_candidate_pass and cand_passed != cand_total:
        gate_failures.append(
            f"candidate has {cand_total - cand_passed} unsuccessful attempt(s)"
        )
    failed = bool(gate_failures)
    report["gate_failed"] = failed
    gates_enabled = args.fail_on_regression or args.require_candidate_pass
    report["conclusion"] = {
        "verdict": (
            "mixed" if regressions and improvements
            else "regressed" if regressions
            else "improved" if improvements
            else "unchanged"
        ),
        "improvements": improvements,
        "gates": {
            "fail_on_regression": args.fail_on_regression,
            "require_candidate_pass": args.require_candidate_pass,
        },
        "gate_result": "failed" if failed else "passed" if gates_enabled else "not_enforced",
        "gate_failures": gate_failures,
        "exit_code": 1 if failed else 0,
    }
    comparison_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_urlsafe(6)
    comparison_path = cand_path / "comparisons" / f"{comparison_id}.json"
    write_json(comparison_path, report)
    print(
        f"\nbaseline {base_passed}/{base_total}; candidate {cand_passed}/{cand_total}; "
        f"regressed cases: {regressions}"
    )
    if args.report:
        write_json(args.report, report)
        print(f"comparison JSON: {args.report}")
    print(f"comparison record: {comparison_path}")
    return 1 if failed else 0


def print_dry_run(cases: list, args, launch: tuple) -> None:
    extra = agent_extra_args(args)
    env_prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in launch[1].items())
    for index, case in enumerate(cases, 1):
        timeout = args.timeout or case["timeout_seconds"]
        print(f"[{index}/{len(cases)}] {case['id']} ({case['category']}/{case['difficulty']})")
        print(f"  project: {case['dir'] / 'project'}")
        print(f"  agent timeout: {timeout}s; repeats: {args.repeat}")
        print(f"  agent: {' '.join([*env_prefix, *launch[0], '--session', '<fresh-id>', *extra, '<task.md>'])}")
        print(f"  verify (after grader copy): {shlex.join(case['verify']['command'])}")
    turns = len(cases) * args.repeat
    print(f"\n{len(cases)} case(s), {turns} agent attempt(s); nothing executed.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--list", action="store_true", help="list selected cases")
    modes.add_argument("--dry-run", action="store_true", help="print execution wiring")
    modes.add_argument("--run", action="store_true", help="run agent attempts and acceptance tests")
    modes.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), help="compare two runs")
    modes.add_argument("--selftest", action="store_true", help="check initial red/reference green")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="case root")
    parser.add_argument("--task", action="append", default=[], metavar="ID_OR_FRAGMENT", help="select a case; repeatable")
    parser.add_argument("--category", help="select one category")
    parser.add_argument("--repeat", type=int, default=1, help="attempts per case")
    parser.add_argument("--timeout", type=int, help="override each agent timeout in seconds")
    parser.add_argument("--a-cmd", default=str(DEFAULT_A_CMD), help="agent command with optional KEY=VALUE prefix")
    parser.add_argument(
        "--serve-url",
        help="serve base URL for mandatory abtest session grouping; defaults to live serve state or ai.serve.bind",
    )
    parser.add_argument("--model", help="pass --model to the agent")
    parser.add_argument("--agent", help="pass --agent to the agent")
    parser.add_argument("--reasoning-effort", help="pass --reasoning-effort to the agent")
    parser.add_argument("--variant", default="current", help="provenance label for the manifest")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="run artifact root")
    parser.add_argument("--report", type=Path, help="with --compare: write comparison JSON")
    parser.add_argument("--fail-on-regression", action="store_true", help="with --compare: exit 1 when any case loses passes")
    parser.add_argument("--require-candidate-pass", action="store_true", help="with --compare: fail unless every candidate attempt passes")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.report and not args.compare:
        parser.error("--report is only valid with --compare")
    if (args.task or args.category) and args.compare:
        parser.error("--task/--category cannot select from an existing comparison")
    try:
        if args.compare:
            return cmd_compare(args)
        cases = select_cases(load_cases(args.cases, args.task), [], args.category)
        if args.list:
            print(f"catalog: {args.cases / CATALOG_NAME}")
            for case in cases:
                print(f"{case['id']:28} {case['category']:12} {case['difficulty']:10} {case['title']}")
            print(f"\n{len(cases)} case(s)")
            return 0
        if args.selftest:
            return cmd_selftest(cases)
        launch = split_a_cmd(args.a_cmd)
        launch = (resolve_agent_argv(launch[0], check_exists=args.run), launch[1])
        if args.dry_run:
            print_dry_run(cases, args, launch)
            return 0
        return cmd_run(cases, args, launch)
    except EvalError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
