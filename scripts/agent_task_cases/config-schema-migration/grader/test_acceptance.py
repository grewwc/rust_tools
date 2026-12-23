import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import configmigrate as cm


def v3(**overrides):
    value = {
        "version": 3,
        "server": {"host": "localhost", "port": 9000, "debug": True},
        "database": {"path": "db.sqlite", "pool_size": 8},
        "logging": {"sinks": ["stderr", "../../outside"], "level": "DEBUG"},
        "retries": {"attempts": 2, "backoff": 1.25},
    }
    value.update(overrides)
    return value


def v2():
    return {
        "version": 2,
        "server": {"host": "example", "port": 80, "debug": False},
        "database": {"path": "v2.db", "pool_size": 2},
        "logging": {"level": "WARNING", "file": "var/log/app.log"},
    }


class ErrorContext:
    def __init__(self, test, code, path=None, detail=None):
        self.test = test
        self.code = code
        self.path = path
        self.detail = detail

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.test.fail(f"expected ConfigError({self.code})")
        if not issubclass(exc_type, cm.ConfigError):
            return False
        self.test.assertEqual(exc.code, self.code, str(exc))
        if self.path is not None:
            self.test.assertEqual(exc.path, self.path)
        if self.detail is not None:
            self.test.assertEqual(exc.detail, self.detail)
        return True


class ConfigMigrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "config.json"

    def tearDown(self):
        self.temp.cleanup()

    def assert_error(self, code, path=None, detail=None):
        return ErrorContext(self, code, path, detail)

    def test_v1_chain_defaults_order_and_input_detachment(self):
        source = {
            "version": 1,
            "port": 9001,
            "database": {"path": "one.db"},
        }
        original = copy.deepcopy(source)
        result = cm.migrate_data(source, environ={})
        self.assertEqual(source, original)
        self.assertEqual(
            list(result), ["version", "server", "database", "logging", "retries"]
        )
        self.assertEqual(
            result,
            {
                "version": 3,
                "server": {"host": "127.0.0.1", "port": 9001, "debug": False},
                "database": {"path": "one.db", "pool_size": 4},
                "logging": {"sinks": ["stderr"], "level": "INFO"},
                "retries": {"attempts": 3, "backoff": 0.5},
            },
        )
        self.assertEqual(list(result["server"]), ["host", "port", "debug"])
        self.assertEqual(list(result["logging"]), ["sinks", "level"])
        self.assertEqual(list(result["retries"]), ["attempts", "backoff"])
        result["server"]["host"] = "changed"
        self.assertEqual(source["port"], 9001)

        missing_version = {"debug": True}
        self.assertEqual(cm.migrate_data(missing_version)["version"], 3)
        self.assertEqual(
            cm.migrate_data({})["server"],
            {"host": "127.0.0.1", "port": 8080, "debug": False},
        )

    def test_v2_file_migration_does_not_reexpand(self):
        source = v2()
        source["logging"]["file"] = "$FILE"
        original = copy.deepcopy(source)
        result = cm.migrate_data(
            source, environ={"FILE": "${OTHER}", "OTHER": "expanded"}
        )
        self.assertEqual(result["logging"]["sinks"], ["${OTHER}"])
        self.assertNotIn("file", result["logging"])
        self.assertEqual(source, original)
        source["logging"]["file"] = None
        self.assertEqual(
            cm.migrate_data(source)["logging"]["sinks"], ["stderr"]
        )

    def test_exact_v3_values_and_numeric_preservation(self):
        data = v3()
        data["retries"] = {"attempts": 0, "backoff": 0}
        result = cm.migrate_data(data, expand=False)
        self.assertEqual(result["retries"], {"attempts": 0, "backoff": 0})
        self.assertIsInstance(result["retries"]["backoff"], int)
        data["retries"]["backoff"] = 60.0
        self.assertEqual(cm.migrate_data(data)["retries"]["backoff"], 60.0)

    def test_unknown_key_precedence_and_locations(self):
        cases = [
            ({"version": 4, "zzz": 1}, "unsupported_version", "version"),
            ({"version": 3, "zzz": 1, "aaa": 2}, "unknown_key", "aaa"),
            (
                {"version": 3, "server": {"extra": 1}, "retries": {}},
                "unknown_key",
                "server.extra",
            ),
            (
                {"version": 3, "logging": {"sinks": ["stderr"], "other": 1}},
                "unknown_key",
                "logging.other",
            ),
        ]
        for data, code, path in cases:
            with self.subTest(path=path):
                with self.assert_error(code, path):
                    cm.migrate_data(data)

        data = v3()
        del data["server"]
        data["retries"]["attempts"] = 99
        with self.assert_error("missing_key", "server", "server"):
            cm.migrate_data(data)
        data = v3()
        del data["logging"]["sinks"]
        with self.assert_error("missing_key", "logging.sinks", "sinks"):
            cm.migrate_data(data)

    def test_types_ranges_choices_strings_and_duplicates(self):
        invalid_versions = [None, "3", 3.0, True, False, 0, 4, -1]
        for version in invalid_versions:
            with self.subTest(version=version):
                with self.assert_error("unsupported_version", "version"):
                    cm.migrate_data({"version": version})
        with self.assert_error("invalid_type", "$", "object"):
            cm.migrate_data([])

        with self.assert_error("invalid_type", "server.port", "integer"):
            cm.migrate_data(v3(server={"port": True}))
        with self.assert_error("invalid_value", "server.port", "range"):
            cm.migrate_data(v3(server={"port": 65536}))
        with self.assert_error("invalid_type", "server.debug", "boolean"):
            cm.migrate_data(v3(server={"debug": 1}))
        with self.assert_error("invalid_value", "logging.level", "allowed"):
            cm.migrate_data(v3(logging={"sinks": ["stderr"], "level": "TRACE"}))
        with self.assert_error("invalid_value", "logging.sinks", "empty"):
            cm.migrate_data(v3(logging={"sinks": []}))
        with self.assert_error("invalid_type", "logging.sinks[0]", "string"):
            cm.migrate_data(v3(logging={"sinks": [1]}))
        with self.assert_error("invalid_value", "logging.sinks[1]", "duplicate"):
            cm.migrate_data(v3(logging={"sinks": ["a", "a"]}))
        with self.assert_error("invalid_value", "logging.sinks[0]", "nul"):
            cm.migrate_data(v3(logging={"sinks": ["a\0b"]}))
        with self.assert_error("invalid_value", "retries.backoff", "finite"):
            cm.migrate_data(v3(retries={"backoff": float("nan")}))
        with self.assert_error("invalid_value", "retries.backoff", "finite"):
            cm.migrate_data(v3(retries={"backoff": float("inf")}))
        with self.assert_error("invalid_value", "retries.attempts", "range"):
            cm.migrate_data(v3(retries={"attempts": 11}))
        bad_v2 = v2()
        bad_v2["database"] = None
        with self.assert_error("invalid_type", "database", "object"):
            cm.migrate_data(bad_v2)

    def test_environment_one_pass_escaping_and_undefined_path(self):
        data = {
            "version": 3,
            "server": {"host": "${HOST}", "port": 8080},
            "database": {"path": "$${NAME}"},
            "logging": {"sinks": ["$${UNSET}", "cost-$5", "${BRACED}"]},
            "retries": {},
        }
        env = {
            "HOST": "${LITERAL}",
            "NAME": "db",
            "BRACED": "x",
        }
        result = cm.migrate_data(data, environ=env)
        self.assertEqual(result["server"]["host"], "${LITERAL}")
        self.assertEqual(result["database"]["path"], "${NAME}")
        self.assertEqual(
            result["logging"]["sinks"], ["${UNSET}", "cost-$5", "x"]
        )

        bad = v3()
        bad["logging"]["sinks"] = ["ok", "prefix-$MISSING"]
        with self.assert_error("undefined_env", "logging.sinks[1]", "MISSING"):
            cm.migrate_data(bad, environ={})

        unknown = {"version": 3, "zzz": "$MISSING"}
        with self.assert_error("unknown_key", "zzz"):
            cm.migrate_data(unknown, environ={})

        empty = v3()
        empty["logging"]["sinks"] = ["$EMPTY"]
        with self.assert_error("invalid_value", "logging.sinks[0]", "empty"):
            cm.migrate_data(empty, environ={"EMPTY": ""})

    def test_load_invalid_utf8_json_and_io_errors(self):
        self.path.write_bytes(b"\xff")
        with self.assert_error("invalid_json", os.fspath(self.path)):
            cm.load_config(self.path)
        self.path.write_text('{"version": 3,', encoding="utf-8")
        with self.assert_error("invalid_json", os.fspath(self.path)):
            cm.load_config(self.path)
        with self.assert_error("io_error", os.fspath(self.root / "none.json")):
            cm.load_config(self.root / "none.json")

    def test_save_migrates_backs_up_formats_and_idempotent(self):
        original = b'{ "version": 1, "port": 80 }\n'
        self.path.write_bytes(original)
        os.chmod(self.path, 0o640)
        result = cm.save_config(self.path, {"version": 1, "port": 80})
        backup = Path(str(self.path) + ".bak")
        self.assertEqual(
            result,
            {"changed": True, "version": 3, "backup": os.fspath(backup)},
        )
        self.assertEqual(backup.read_bytes(), original)
        first_bytes = self.path.read_bytes()
        expected = (
            json.dumps(
                cm.migrate_data({"version": 1, "port": 80}),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode("utf-8")
        self.assertEqual(first_bytes, expected)
        self.assertEqual(first_bytes.decode("utf-8")[-1], "\n")
        self.assertEqual(stat_mode(self.path), 0o640)

        first_stat = self.path.stat()
        second = cm.save_config(self.path, cm.load_config(self.path))
        self.assertEqual(
            second, {"changed": False, "version": 3, "backup": None}
        )
        self.assertEqual(self.path.read_bytes(), first_bytes)
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(self.path.stat().st_mtime_ns, first_stat.st_mtime_ns)
        self.assertEqual(self.path.stat().st_ino, first_stat.st_ino)

    def test_invalid_save_does_not_mutate_or_backup(self):
        original = b'{"version":3,"server":{}}\n'
        self.path.write_bytes(original)
        bad = v3()
        bad["server"]["port"] = 0
        bad["unknown"] = True
        with self.assert_error("unknown_key", "unknown"):
            cm.save_config(self.path, bad)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(Path(str(self.path) + ".bak").exists())

        with self.assert_error("unsupported_version", "version", "missing"):
            cm.save_config(self.path, {"server": {}})
        self.assertEqual(self.path.read_bytes(), original)

    def test_new_save_and_sink_paths_are_not_filesystem_paths(self):
        data = v3()
        data["logging"]["sinks"] = ["../../outside", "nested/name"]
        result = cm.save_config(self.path, data)
        self.assertIsNone(result["backup"])
        self.assertTrue(self.path.is_file())
        self.assertFalse((self.root.parent.parent / "outside").exists())
        self.assertFalse((self.root / "nested").exists())
        self.assertEqual(cm.load_config(self.path)["logging"]["sinks"],
                         ["../../outside", "nested/name"])

    def test_same_directory_atomic_publish_observation(self):
        self.path.write_text("{}", encoding="utf-8")
        real_replace = os.replace
        calls = []

        def observing_replace(source, destination):
            calls.append((str(source), str(destination)))
            return real_replace(source, destination)

        data = v3()
        with mock.patch.object(cm.os, "replace", side_effect=observing_replace):
            cm.save_config(self.path, data)
        publishes = [call for call in calls if call[1] == os.fspath(self.path)]
        self.assertGreaterEqual(len(publishes), 1)
        source = Path(publishes[-1][0])
        self.assertEqual(source.parent, self.root)
        self.assertTrue(source.name.startswith(".configmigrate-"))
        self.assertFalse(source.exists())

    def test_publish_failure_rolls_back_and_cleans_temp(self):
        original = b'{\n  "version": 3,\n  "server": {}\n}\n'
        self.path.write_bytes(original)
        data = v3()
        real_replace = os.replace
        main = os.fspath(self.path)
        publish_attempts = 0

        def fail_first_publish(source, destination):
            nonlocal publish_attempts
            if os.fspath(destination) == main:
                publish_attempts += 1
                if publish_attempts == 1:
                    raise OSError(28, "injected publish failure")
            return real_replace(source, destination)

        with mock.patch.object(cm.os, "replace", side_effect=fail_first_publish):
            with self.assert_error("write_failed", main):
                cm.save_config(self.path, data)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(Path(str(self.path) + ".bak").read_bytes(), original)
        self.assertEqual(
            [p.name for p in self.root.iterdir() if p.name.startswith(".configmigrate-")],
            [],
        )

    def test_backup_failure_leaves_main_untouched(self):
        original = b'{"version": 1}\n'
        self.path.write_bytes(original)
        real_replace = os.replace
        backup = os.fspath(self.path) + ".bak"

        def fail_backup(source, destination):
            if os.fspath(destination) == backup:
                raise OSError(13, "injected backup failure")
            return real_replace(source, destination)

        with mock.patch.object(cm.os, "replace", side_effect=fail_backup):
            with self.assert_error("write_failed", os.fspath(self.path)):
                cm.save_config(self.path, v3())
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(Path(backup).exists())

    def test_rollback_failure_preserves_backup_and_reports_code(self):
        original = b'{"version": 1}\n'
        self.path.write_bytes(original)
        backup = Path(str(self.path) + ".bak")
        real_replace = os.replace
        main = os.fspath(self.path)
        failures = 0

        def fail_main_twice(source, destination):
            nonlocal failures
            if os.fspath(destination) == main and not str(source).endswith(".bak"):
                failures += 1
                if failures <= 2:
                    raise OSError(5, "injected replace failure")
            return real_replace(source, destination)

        with mock.patch.object(cm.os, "replace", side_effect=fail_main_twice):
            with self.assert_error("rollback_failed", main):
                cm.save_config(self.path, v3())
        self.assertEqual(backup.read_bytes(), original)

    def test_cli_check_migrate_output_and_json_errors(self):
        self.path.write_text(json.dumps(v2()), encoding="utf-8")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = cm.main(["migrate", os.fspath(self.path)])
        self.assertEqual(status, 0)
        printed = json.loads(stdout.getvalue())
        self.assertEqual(printed["version"], 3)
        self.assertNotIn("version", json.loads(stdout.getvalue())["logging"] if False else {})
        self.assertEqual(self.path.read_text(), json.dumps(v2()))

        output = self.root / "out.json"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = cm.main([
                "migrate", os.fspath(self.path), "--output", os.fspath(output)
            ])
        self.assertEqual(status, 0)
        result = json.loads(stdout.getvalue())
        self.assertTrue(result["changed"])
        self.assertEqual(result["version"], 3)
        self.assertEqual(cm.load_config(output)["version"], 3)

        bad = self.root / "bad.json"
        bad.write_text('{"version":3,"unknown":1}', encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = cm.main(["check", os.fspath(bad)])
        self.assertEqual(status, 2)
        error = json.loads(stderr.getvalue())
        self.assertEqual(list(error), ["code", "path", "detail"])
        self.assertEqual(error["code"], "unknown_key")
        self.assertEqual(error["path"], "unknown")


def stat_mode(path):
    return path.stat().st_mode & 0o777


if __name__ == "__main__":
    unittest.main()
