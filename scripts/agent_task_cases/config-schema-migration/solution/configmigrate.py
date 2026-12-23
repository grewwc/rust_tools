"""Deterministic, versioned JSON configuration migration."""

import argparse
import copy
import json
import math
import os
import stat
import sys
import tempfile
from dataclasses import dataclass
from string import ascii_letters, digits

CURRENT_VERSION = 3
_MISSING = object()


class ConfigError(ValueError):
    def __init__(self, code, path=None, detail=None):
        super().__init__(code)
        self.code = code
        self.path = path
        self.detail = detail


@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    required: bool = False
    default: object = _MISSING
    spec: object = None
    choices: tuple = None
    minimum: object = None
    maximum: object = None
    nonempty: bool = False
    no_nul: bool = False
    item_kind: str = None


@dataclass(frozen=True)
class ObjectSpec:
    fields: tuple


_HOST = Field("host", "string", default="127.0.0.1")
_PORT = Field("port", "integer", default=8080, minimum=1, maximum=65535)
_DEBUG = Field("debug", "boolean", default=False)
_DATABASE_PATH = Field(
    "path", "string", default="app.db", nonempty=True, no_nul=True
)
_POOL_SIZE = Field("pool_size", "integer", default=4, minimum=1, maximum=32)
_DATABASE = ObjectSpec((_DATABASE_PATH, _POOL_SIZE))
_DATABASE_V1 = Field("database", "object", spec=_DATABASE)
_DATABASE_V2 = Field("database", "object", required=True, spec=_DATABASE)
_SERVER = ObjectSpec((_HOST, _PORT, _DEBUG))
_SERVER_V2 = Field("server", "object", required=True, spec=_SERVER)
_LOG_LEVEL = Field(
    "level",
    "string",
    default="INFO",
    choices=("DEBUG", "INFO", "WARNING", "ERROR"),
)
_LOG_FILE = Field("file", "file", default=None, nonempty=True, no_nul=True)
_LOGGING_V2 = ObjectSpec((_LOG_LEVEL, _LOG_FILE))
_LOGGING_V2_FIELD = Field(
    "logging", "object", required=True, spec=_LOGGING_V2
)
_SINKS = Field(
    "sinks",
    "array",
    required=True,
    nonempty=True,
    item_kind="string",
)
_LOGGING_V3 = ObjectSpec((_SINKS, _LOG_LEVEL))
_LOGGING_V3_FIELD = Field(
    "logging", "object", required=True, spec=_LOGGING_V3
)
_ATTEMPTS = Field("attempts", "integer", default=3, minimum=0, maximum=10)
_BACKOFF = Field(
    "backoff", "number", default=0.5, minimum=0, maximum=60
)
_RETRIES = ObjectSpec((_ATTEMPTS, _BACKOFF))
_RETRIES_FIELD = Field("retries", "object", required=True, spec=_RETRIES)

_V1 = ObjectSpec((_HOST, _PORT, _DEBUG, _DATABASE_V1))
_V2 = ObjectSpec((_SERVER_V2, _DATABASE_V2, _LOGGING_V2_FIELD))
_V3 = ObjectSpec(
    (_SERVER_V2, _DATABASE_V2, _LOGGING_V3_FIELD, _RETRIES_FIELD)
)
_SCHEMAS = {1: _V1, 2: _V2, 3: _V3}


def _child(path, key):
    return key if not path or path == "$" else f"{path}.{key}"


def _element(path, index):
    return f"{path}[{index}]"


def _type_error(path, expected):
    raise ConfigError("invalid_type", path, expected)


def _version(data, allow_missing):
    if not isinstance(data, dict):
        _type_error("$", "object")
    if "version" not in data:
        if allow_missing:
            return 1
        raise ConfigError("unsupported_version", "version", "missing")
    version = data["version"]
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in _SCHEMAS
    ):
        raise ConfigError("unsupported_version", "version", repr(version))
    return version


def _allowed_keys(spec):
    return {"version", *(field.name for field in spec.fields)}


def _check_unknowns(spec, data, path=""):
    allowed = _allowed_keys(spec)
    for key in sorted(data):
        if key not in allowed:
            raise ConfigError("unknown_key", _child(path, key), key)
    for field in spec.fields:
        if field.kind != "object":
            continue
        value = data.get(field.name, _MISSING)
        if isinstance(value, dict):
            _check_unknowns(field.spec, value, _child(path, field.name))


def _check_structure(spec, data, path=""):
    for field in spec.fields:
        if field.required and field.name not in data:
            raise ConfigError(
                "missing_key", _child(path, field.name), field.name
            )
    for field in spec.fields:
        if field.name not in data:
            continue
        value = data[field.name]
        field_path = _child(path, field.name)
        if field.kind == "object":
            if not isinstance(value, dict):
                _type_error(field_path, "object")
            _check_structure(field.spec, value, field_path)
        elif field.kind == "array":
            if not isinstance(value, list):
                _type_error(field_path, "array")
            if field.item_kind == "string":
                for index, item in enumerate(value):
                    if isinstance(item, (dict, list)):
                        _type_error(
                            _element(field_path, index), field.item_kind
                        )
        elif isinstance(value, (dict, list)):
            expected = "string" if field.kind == "file" else field.kind
            _type_error(field_path, expected)


_ENV_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
def _expand_string(value, path, environ):
    output = []
    position = 0
    length = len(value)
    while position < length:
        dollar = value.find("$", position)
        if dollar < 0:
            output.append(value[position:])
            break
        output.append(value[position:dollar])
        if dollar + 1 >= length:
            output.append("$")
            position = dollar + 1
            continue
        following = value[dollar + 1]
        if following == "$":
            output.append("$")
            position = dollar + 2
            continue
        name = None
        end = None
        if following == "{":
            closing = value.find("}", dollar + 2)
            if closing >= 0:
                candidate = value[dollar + 2:closing]
                if _valid_env_name(candidate):
                    name = candidate
                    end = closing + 1
        else:
            candidate_end = dollar + 1
            while candidate_end < length and _is_env_name_char(
                value[candidate_end], candidate_end == dollar + 1
            ):
                candidate_end += 1
            if candidate_end > dollar + 1:
                name = value[dollar + 1:candidate_end]
                end = candidate_end
        if name is None:
            output.append("$")
            position = dollar + 1
            continue
        if name not in environ:
            raise ConfigError("undefined_env", path, name)
        output.append(environ[name])
        position = end
    return "".join(output)


def _valid_env_name(name):
    if not name or name[0] not in ascii_letters + "_":
        return False
    return all(char in ascii_letters + digits + "_" for char in name)


def _is_env_name_char(char, first):
    if first:
        return char in ascii_letters + "_"
    return char in ascii_letters + digits + "_"


def _expand_values(value, path, environ):
    if isinstance(value, dict):
        return {
            key: _expand_values(item, _child(path, key), environ)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _expand_values(item, _element(path, index), environ)
            for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        return _expand_string(value, path, environ)
    return value


def _validate_string(value, path, field):
    if not isinstance(value, str):
        _type_error(path, "string")
    if field.choices is not None and value not in field.choices:
        raise ConfigError("invalid_value", path, "allowed")
    if field.nonempty and not value:
        raise ConfigError("invalid_value", path, "empty")
    if field.no_nul and "\0" in value:
        raise ConfigError("invalid_value", path, "nul")
    return value


def _validate_value(field, value, path):
    kind = field.kind
    if kind == "object":
        if not isinstance(value, dict):
            _type_error(path, "object")
        return _validate_object(field.spec, value, path)
    if kind == "array":
        if not isinstance(value, list):
            _type_error(path, "array")
        if field.nonempty and not value:
            raise ConfigError("invalid_value", path, "empty")
        result = []
        seen = set()
        for index, item in enumerate(value):
            item_path = _element(path, index)
            item_field = Field(
                field.name,
                "string",
                nonempty=True,
                no_nul=True,
            )
            normalized = _validate_string(item, item_path, item_field)
            if normalized in seen:
                raise ConfigError("invalid_value", item_path, "duplicate")
            seen.add(normalized)
            result.append(normalized)
        return result
    if kind == "file":
        if value is None:
            return None
        return _validate_string(value, path, field)
    if kind == "string":
        return _validate_string(value, path, field)
    if kind == "boolean":
        if not isinstance(value, bool):
            _type_error(path, "boolean")
        return value
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            _type_error(path, "integer")
        if value < field.minimum or value > field.maximum:
            raise ConfigError("invalid_value", path, "range")
        return value
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _type_error(path, "number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigError("invalid_value", path, "finite")
        if value < field.minimum or value > field.maximum:
            raise ConfigError("invalid_value", path, "range")
        return value
    raise AssertionError(f"unhandled field kind: {kind}")


def _validate_object(spec, data, path="", root_version=None):
    for field in spec.fields:
        if field.required and field.name not in data:
            raise ConfigError(
                "missing_key", _child(path, field.name), field.name
            )
    result = {}
    if root_version is not None:
        result["version"] = root_version
    for field in spec.fields:
        if field.name in data:
            value = data[field.name]
        elif field.default is not _MISSING:
            value = field.default
        else:
            continue
        result[field.name] = _validate_value(
            field, value, _child(path, field.name)
        )
    return result


def _migrate(data, environ, expand, allow_missing_version):
    version = _version(data, allow_missing_version)
    spec = _SCHEMAS[version]
    _check_unknowns(spec, data)
    _check_structure(spec, data)
    if expand:
        if environ is None:
            environ = os.environ
        data = _expand_values(data, "", environ)
    else:
        data = copy.deepcopy(data)

    if version == 1:
        old = _validate_object(_V1, data, root_version=1)
        middle_data = {
            "version": 2,
            "server": {
                "host": old["host"],
                "port": old["port"],
                "debug": old["debug"],
            },
            "database": old.get("database", {}),
            "logging": {"level": "INFO", "file": None},
        }
        version = 2
        data = middle_data

    if version == 2:
        middle = _validate_object(_V2, data, root_version=2)
        current_data = {
            "version": 3,
            "server": middle["server"],
            "database": middle["database"],
            "logging": {
                "sinks": (
                    ["stderr"]
                    if middle["logging"]["file"] is None
                    else [middle["logging"]["file"]]
                ),
                "level": middle["logging"]["level"],
            },
            "retries": {"attempts": 3, "backoff": 0.5},
        }
        version = 3
        data = current_data

    return _validate_object(_V3, data, root_version=3)


def migrate_data(data, environ=None, expand=True):
    return _migrate(data, environ, expand, True)


def _filesystem_path(path):
    value = os.fspath(path)
    if isinstance(value, bytes):
        value = os.fsdecode(value)
    return value


def _os_detail(error):
    return getattr(error, "strerror", None) or str(error)


def _read_existing(path):
    try:
        with open(path, "rb") as handle:
            original = handle.read()
            mode = stat.S_IMODE(os.fstat(handle.fileno()).st_mode)
            return original, mode
    except FileNotFoundError:
        return None, None
    except OSError as error:
        raise ConfigError("io_error", path, _os_detail(error)) from error


def load_config(path, environ=None, expand=True):
    path_text = _filesystem_path(path)
    try:
        with open(path_text, "rb") as handle:
            raw = handle.read()
    except OSError as error:
        raise ConfigError("io_error", path_text, _os_detail(error)) from error
    try:
        text = raw.decode("utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, _InvalidJSON) as error:
        raise ConfigError("invalid_json", path_text, str(error)) from error
    return migrate_data(data, environ=environ, expand=expand)


class _InvalidJSON(ValueError):
    pass


def _reject_json_constant(constant):
    raise _InvalidJSON(f"invalid JSON constant: {constant}")


def _pretty_json(data):
    return (
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def _compact_json(data):
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def _temp_path(path, prefix):
    directory = os.path.dirname(path) or "."
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=prefix)
    return fd, temporary


def _write_and_close(fd, payload, path, mode):
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    if mode is not None:
        os.chmod(path, mode)


def _unlink_if_present(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _restore(path, payload, mode):
    fd, temporary = _temp_path(path, ".configmigrate-rollback-")
    try:
        _write_and_close(fd, payload, temporary, mode)
        os.replace(temporary, path)
    except Exception:
        _unlink_if_present(temporary)
        raise


def save_config(path, data, environ=None):
    path_text = _filesystem_path(path)
    _version(data, allow_missing=False)
    config = _migrate(
        data, environ=environ, expand=False, allow_missing_version=False
    )
    payload = _pretty_json(config)
    original, mode = _read_existing(path_text)
    if original == payload and original is not None:
        return {"changed": False, "version": 3, "backup": None}

    existed = original is not None
    backup_text = path_text + ".bak"
    if existed:
        temporary = None
        try:
            fd, temporary = _temp_path(path_text, ".configmigrate-backup-")
            _write_and_close(fd, original, temporary, mode)
            os.replace(temporary, backup_text)
            temporary = None
        except OSError as error:
            if temporary is not None:
                _unlink_if_present(temporary)
            raise ConfigError(
                "write_failed", path_text, _os_detail(error)
            ) from error

    temporary = None
    identity = None
    try:
        fd, temporary = _temp_path(path_text, ".configmigrate-")
        info = os.fstat(fd)
        identity = (info.st_dev, info.st_ino)
        _write_and_close(fd, payload, temporary, mode)
        os.replace(temporary, path_text)
        temporary = None
    except OSError as error:
        if temporary is not None:
            _unlink_if_present(temporary)
        if existed:
            try:
                _restore(path_text, original, mode)
            except OSError as rollback_error:
                raise ConfigError(
                    "rollback_failed",
                    path_text,
                    _os_detail(rollback_error),
                ) from rollback_error
        elif identity is not None:
            try:
                info = os.stat(path_text)
                if (info.st_dev, info.st_ino) == identity:
                    os.unlink(path_text)
            except FileNotFoundError:
                pass
            except OSError as rollback_error:
                raise ConfigError(
                    "rollback_failed",
                    path_text,
                    _os_detail(rollback_error),
                ) from rollback_error
        raise ConfigError(
            "write_failed", path_text, _os_detail(error)
        ) from error

    return {
        "changed": True,
        "version": 3,
        "backup": backup_text if existed else None,
    }


def _argument_parser():
    parser = argparse.ArgumentParser(prog="configmigrate.py")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("check", "migrate"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("path")
        subparser.add_argument("--no-expand", action="store_true")
        if command == "migrate":
            subparser.add_argument("--output")
    return parser


def main(argv=None):
    args = _argument_parser().parse_args(argv)
    try:
        config = load_config(args.path, expand=not args.no_expand)
        if args.command == "check":
            sys.stdout.write(_pretty_json(config).decode("utf-8"))
            return 0
        if args.output is None:
            sys.stdout.write(_pretty_json(config).decode("utf-8"))
        else:
            result = save_config(args.output, config)
            sys.stdout.write(_compact_json(result) + "\n")
        return 0
    except ConfigError as error:
        failure = {
            "code": error.code,
            "path": error.path,
            "detail": error.detail,
        }
        sys.stderr.write(_compact_json(failure) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
