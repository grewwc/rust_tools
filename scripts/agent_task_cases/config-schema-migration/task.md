# Implement versioned configuration migration

Build a deterministic JSON configuration migrator in `configmigrate.py`, using
only the Python standard library. The module must expose `CURRENT_VERSION`,
`ConfigError`, `migrate_data`, `load_config`, `save_config`, and `main` with the
signatures below. You may add private helpers. Do not change the public error
attributes or CLI result shapes.

The current schema is version 3. Every configuration is a JSON object with an
integer `version`; booleans are not integers. Migration starts at version 1 or
2 and applies the ordered chain `1 -> 2 -> 3`. A missing version is treated as
version 1 **only by `migrate_data` and `load_config`**, not by `save_config`.

## Error contract

```python
class ConfigError(ValueError):
    def __init__(self, code, path=None, detail=None): ...
```

`code`, `path`, and `detail` are public. `path` is a JSON-like location string
such as `server.port`, not a filesystem path. Unset values are `None`. The
string form is not graded. Raise `ConfigError`, not `KeyError`, `TypeError`,
`ValueError`, `OSError`, or `json.JSONDecodeError`, for every malformed input
or managed filesystem failure described here. Do not catch unrelated programmer
errors.

The stable codes and their `detail` values are:

| code | meaning | `detail` |
| --- | --- | --- |
| `unsupported_version` | missing, non-integer, boolean, or unsupported version | `"missing"` when a save omits it; otherwise `repr(version)` |
| `invalid_type` | the value has the wrong JSON/Python type | `object`, `string`, `integer`, `number`, or `array` |
| `unknown_key` | an object key is not allowed in that schema | the offending key |
| `missing_key` | a required key is absent | the required key name |
| `invalid_value` | range, enumeration, nonempty/NUL, uniqueness, or finite-number violation | `range`, `allowed`, `empty`, `nul`, `duplicate`, or `finite` |
| `undefined_env` | an expansion names an absent variable | the variable name |
| `invalid_json` | file bytes is not UTF-8 JSON | decoder/UTF-8 message |
| `io_error` | loading or reading a file failed | short OS error message |
| `write_failed` | backup, temporary-file creation, write, publish, or cleanup handling failed | short OS error message |
| `rollback_failed` | publishing failed and the original main file could not be restored | short OS error message |

For JSON values, the root location is `$`; an object key at the root uses that
key alone, a nested key uses `object.key`, and an array element uses
`array[0]`. Thus a missing required key is reported at its full expected
location, such as `server` or `logging.sinks`. File-level errors instead use
the filesystem path described below.

Unless an earlier structural failure prevents locating a value, validation
walks the input object in this order:

1. root object and readable JSON/UTF-8;
2. version;
3. unknown keys, sorted lexicographically at each object level;
4. required keys in the schema's declared order;
5. values in schema declaration order, including nested objects.

For an invalid value, use the first applicable code below. In particular, an
unknown key anywhere is reported before missing or invalid known keys, and a
missing required key is reported before invalid values in later keys. Error
precedence for migration is specified in the next section.

## Schemas

### Version 1

Allowed keys: `version`, `host`, `port`, `debug`, `database`.

- `host`: optional string, default `"127.0.0.1"`.
- `port`: optional integer from 1 through 65535, default `8080`.
- `debug`: optional boolean, default `false`.
- `database`: optional object with allowed keys `path`, `pool_size`.
  - `path`: optional nonempty string without NUL, default `"app.db"`.
  - `pool_size`: optional integer from 1 through 32, default `4`.
  - A present `null` database is invalid.

Version 1 has no required keys besides `version` when it is explicitly present.
Thus `{}` means version 1 only where a missing version is accepted.

Migration `1 -> 2` moves `host`, `port`, and `debug` into `server`; converts
`database` into a required object by applying its defaults; and adds `logging`
as `{"level": "INFO", "file": None}`. Optional defaults may be inserted by
validation before conversion; the observable result is the same as inserting
them in the final v3 object.

### Version 2

Allowed keys: `version`, `server`, `database`, `logging`.

- `server`: required object with exactly these known keys:
  - `host`: optional string, default `"127.0.0.1"`;
  - `port`: optional integer from 1 through 65535, default `8080`;
  - `debug`: optional boolean, default `false`.
- `database`: required object:
  - `path`: optional nonempty string without NUL, default `"app.db"`;
  - `pool_size`: optional integer from 1 through 32, default `4`.
- `logging`: required object:
  - `level`: optional string, one of `DEBUG`, `INFO`, `WARNING`, `ERROR`,
    default `INFO`;
  - `file`: optional `null` or nonempty string without NUL, default `null`.

Migration `2 -> 3` preserves the server and database objects, converts
`logging.file` into the `logging.sinks` array, and adds `retries`:

- `file: null` becomes `sinks: ["stderr"]`;
- a string `file` becomes `sinks: [file]`;
- `retries` becomes `{"attempts": 3, "backoff": 0.5}`.

The migration removes the old `file` key. It must not mutate its input.

### Version 3

Allowed keys: `version`, `server`, `database`, `logging`, `retries`.

- `server` and `database`: same rules and defaults as version 2.
- `logging`: required object with `sinks` and `level`.
  - `sinks`: required nonempty array of distinct nonempty strings without NUL.
    Duplicate values are invalid. Each string is a destination name, not a
    filesystem path; do not resolve, create, or open it.
  - `level`: optional string with the same allowed values/default as v2.
- `retries`: required object:
  - `attempts`: optional integer from 0 through 10, default `3`;
  - `backoff`: optional finite number from 0 through 60. Integer and float
    values are accepted, but booleans, NaN, and infinity are not; default `0.5`.

For each version, the top-level required keys are exactly: v1 none; v2
`server`, `database`, `logging`; v3 `server`, `database`, `logging`, `retries`.
Nested required keys are only `logging.sinks` at v3. Defaults are inserted only
for omitted optional keys; an explicit `null` is invalid unless expressly
allowed. Unknown nested keys use the full location, for example
`server.extra`; an unknown top-level key uses its own name as `path`.

Validation returns a **new, fully defaulted and normalized dictionary** with
`version` equal to the schema version and keys in the schema declaration order
shown above. Nested object key order follows each bullet's order, with
`logging` order `sinks`, `level` at v3 and `level`, `file` at v2. Arrays retain
their input order. Numeric values are not converted: an integer `backoff` stays
an integer, while `0.50` parses as float `0.5`.

## In-memory migration and environment expansion

```python
migrate_data(data, environ=None, expand=True) -> dict
```

- `data` is a parsed JSON value. `environ` defaults to `os.environ`; when
  supplied it must be a mapping of strings and is used instead of the process
  environment.
- `expand` defaults to true. Before schema validation, recursively expand
  strings in all objects and arrays, including unknown keys' values but not
  object keys. Expansion uses only the syntax `${NAME}` and `$NAME`:
  - `NAME` matches `[A-Za-z_][A-Za-z0-9_]*`;
  - `$$` is an escape producing one literal `$` and is not recursively expanded;
  - a `$` not starting one of those forms is literal;
  - an existing environment variable may contain any string, including `$`,
    `$$`, or `${OTHER}`, and its replacement is inserted literally in one pass;
  - an undefined variable raises
    `ConfigError("undefined_env", path=<location>, detail=NAME)`;
  - an empty variable is allowed in free-form strings and then normally fails
    the nonempty constraint where one exists.

Expansion and undefined-variable discovery follow JSON object declaration
order and array order. To make unknown-key precedence deterministic despite
this, first inspect the raw root/version and then find unknown keys without
expanding values. If any unknown key exists at any schema level reachable
without traversing a known value of the wrong type, report the first sorted
unknown key before expanding values. Otherwise expand the complete input in
declaration order, preserving `$$` escapes and environment literalness, then
run migration and validation. A malformed known object or array is reported
before nested expansion. If multiple independent structural problems exist,
normal schema validation order applies after expansion; tests do not combine
multiple undefined variables with unknown keys except to check the unknown-key
precedence above.

Supported input versions are 1, 2, and 3. A non-integer, boolean, unsupported
integer, or missing version passed to `save_config` raises
`ConfigError("unsupported_version", path="version", detail=<repr or str>)`.
Specifically, a present `null`, string, float, boolean, `0`, or `4` uses
`unsupported_version`; a non-object root uses `invalid_type` with path `$`.
Malformed JSON is handled by file loading, not by `migrate_data`.

When a JSON object contains duplicate names, Python's normal `json` decoder
keeps the last value; this case does not require duplicate-JSON-name detection.

For v1/v2, migration runs only after the **source version's full validation**.
This ensures invalid source data cannot be partially migrated. The migrated
result is then validated at each next version. If a valid v2 `logging.file`
becomes a v3 sink, it is not environment-expanded again. The returned object
is always v3 and is detached from the input.

## Files, atomic replacement, backup, and rollback

```python
load_config(path, environ=None, expand=True) -> dict
save_config(path, data, environ=None) -> dict
```

`path` may be `str` or `os.PathLike`; it names the configuration file itself,
not a directory. Files must be UTF-8 JSON objects. `load_config` reads bytes,
rejects invalid UTF-8 and JSON with `ConfigError("invalid_json", path=<filesystem path>)`,
and otherwise behaves like `migrate_data`. Read/open failures raise
`ConfigError("io_error", path=<filesystem path>, detail=<short OS message>)`.
The path in file-level errors is `os.fspath(path)` as a string, even for a
`Path` argument.

`save_config` requires an explicit supported `version` (no missing-version
default), applies `migrate_data(..., environ=environ, expand=False)`, and
serializes the returned v3 object as:

- `json.dumps(..., ensure_ascii=False, indent=2, allow_nan=False)`;
- one final `\n`;
- UTF-8 bytes.

If the normalized serialized bytes are identical to the existing file's bytes,
return `{"changed": False, "version": 3, "backup": None}` and do not rewrite the
file or create a backup. A missing file is not identical and may be created.

For a changed existing regular file, first create a backup at the exact path
`str(path) + ".bak"` by copying the original bytes. Replace any previous `.bak`
atomically when possible; a `.bak` directory or other backup I/O failure must
leave the main file unchanged. The backup must be a byte-for-byte copy of the
pre-save main file, including formatting. New file mode: use the existing main
file's permission bits when present; otherwise use `0o600` masked by the current
umask. Do not print secrets or environment values in errors.

Write the new bytes to a temporary file in the destination's parent directory,
flush and close it, then atomically `os.replace` it onto the main path. The
temporary name must begin with `.configmigrate-`; clean up only temporary files
created by that call on failure. Do not leave the main file partially written.
If the replace or a preceding write/fsync/close fails, remove the temporary
file and restore the original main bytes from the in-memory original bytes when
the main file existed. Restoration uses another temporary file in the same
directory plus `os.replace`; if restoration itself fails, raise
`ConfigError("rollback_failed", path=<main path>, detail=<OS message>)` and
preserve the backup. Otherwise raise
`ConfigError("write_failed", path=<main path>, detail=<OS message>)`.
For a new file, a failed publish must not leave the destination behind; remove
it only if this call created it, and clean the temporary file.

After a successful replacement, return
`{"changed": True, "version": 3, "backup": <backup path string>}` for an
existing file, or `"backup": None` for a newly created file. An unchanged save
of an existing file never refreshes its backup. No directory fsync, cross-process
locking, Windows sharing semantics, or crash consistency after sudden power
loss is required. Tests may monkeypatch module-level `os.replace` to fail once
on the main publish and to count calls; they must not require a particular
number of retries or exact syscall sequence beyond the observable contract.

Path traversal is not interpreted as a sandbox escape: destinations and backup
paths are exactly the caller-supplied path and `path + ".bak"`. In particular,
a logging sink such as `"../../outside"` is only a string and must never be
used as a filesystem path or opened. No environment variable is used to choose
a file location.

## Command-line interface

```text
python3 configmigrate.py check PATH [--no-expand]
python3 configmigrate.py migrate PATH [--no-expand] [--output PATH]
```

`check` loads and validates without writing. `migrate` loads and normalizes;
without `--output` it prints normalized JSON to stdout and does not save. With
`--output`, it saves the normalized v3 data using `save_config` and prints a
one-line JSON result instead. `--output` may equal the input path. The CLI uses
the process environment.

On success, stdout is exactly the serialized normalized object plus newline
for no-output operations, or compact JSON for a save result:

```json
{"changed":true,"version":3,"backup":"config.json.bak"}
```

Compact result JSON preserves the key order shown and uses
`ensure_ascii=False`. Exit code is 0. On `ConfigError`, print one compact JSON
object to stderr with key order `code`, `path`, `detail`, terminated by a
newline, and exit 2. `path` here is the error's configured path: JSON location
for validation and filesystem path for file errors. `detail` is `null` when
unset. Unexpected argument usage follows `argparse` and may exit 2 with its own
stderr text; it is not part of the JSON error contract.
