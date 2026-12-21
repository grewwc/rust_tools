//! osascript invocation wrapper + AppleScript templates (the core of this crate; all Excel interaction pitfalls are contained here).
//!
//! # Why osascript instead of a file-level library
//! The goal is to drive the real Excel application "like a browser", so we use AppleScript (osascript)
//! as the counterpart of CDP in browser-based solutions. Each call is a separate `osascript -e` child process,
//! while the Excel application itself keeps workbooks open, shared across calls.
//!
//! # Verified AppleScript rules (learned the hard way; must be followed)
//! 1. **A single `tell worksheet` block does only one kind of operation**: pure reads or pure writes. Within one tell block,
//!    writing with `set value` and then reading with `value of` triggers `-10003 access not allowed`
//!    (the write pollutes later read references in the block). Read and write templates are therefore strictly separated.
//! 2. **Always use `range "A1"` syntax for cells**, never `cell "A1"`: when referencing an already-open
//!    workbook across calls, `cell` keyword property access gives `-10003`; `range` (including single cells) is stable.
//! 3. **Numeric worksheet indexes `worksheet N of ...` are stable** (verified OK).
//! 4. **Read whole blocks with `value of used range`**, then assemble TSV in a Rust loop: osascript flattens
//!    two-dimensional lists by default and loses row structure; an inner AppleScript repeat preserves it.
//! 5. **`open` is asynchronous**: on a cold start (Excel just launched), after `open POSIX file` returns
//!    the workbook is not yet registered in the `workbooks` collection, and any immediate access gives `-50`. You must
//!    poll `exists workbook` until ready before accessing (see open_workbook). Also note: `open
//!    workbook workbook file name "..."` throws on cold start an error that cannot be
//!    caught by `on error` (-50), so always use the generic verb `open POSIX file`.
//! 6. **Prefer "batch properties" over "object-reference iteration" for collections**: getting sheet names with
//!    `name of every worksheet of workbook X` (one-shot property) is stable; while
//!    `repeat with ws in (every worksheet of X)` iterating worksheet **object references**
//!    gives `-50` after a cold start. This has the same root as rule 4's `value of used range` -- Excel's
//!    AppleScript bridge is far more robust for one-shot property access than per-object references.
//! 7. **Saving with `save workbook as` hits a systematic `-50` limit in the sandboxed Excel** (confirmed from multiple sources;
//!    the powerbox cannot authorize it in a non-interactive osascript environment), so persistence is done by writing files from Rust
//!    (see export in tools.rs), bypassing it entirely.

use tokio::process::Command;

/// Runs a piece of AppleScript (multi-line, passed as a single `-e`), returning stdout (trailing newline trimmed).
///
/// On failure returns `Err` with Excel's execution error (including codes like `-50`/`-10003`/`-1728`)
/// passed through verbatim for model/user diagnosis. Error messages deliberately avoid host transport trigger words.
pub async fn run(script: &str) -> Result<String, String> {
    let output = Command::new("/usr/bin/osascript")
        .arg("-e")
        .arg(script)
        .output()
        .await
        .map_err(|e| format!("failed to spawn osascript: {e}"))?;

    if output.status.success() {
        let s = String::from_utf8_lossy(&output.stdout);
        Ok(s.trim_end_matches('\n').to_string())
    } else {
        let err = String::from_utf8_lossy(&output.stderr);
        let err = err.trim();
        // osascript errors look like "execution error: ... (-50)"; pass them through verbatim.
        Err(if err.is_empty() {
            format!("osascript exited with status {}", output.status)
        } else {
            err.to_string()
        })
    }
}

/// AppleScript string literal escaping: `\` -> `\\`, `"` -> `\"`.
/// Used to safely inject user-provided paths/sheet names/cell values into scripts, avoiding syntax breakage or injection.
pub fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Extracts the file name from a POSIX path (Excel identifies an opened workbook by file name).
pub fn file_name_of(path: &str) -> String {
    path.rsplit('/').next().unwrap_or(path).to_string()
}

/// Checks whether Excel is available (installed and scriptable). Returns the version or an error.
pub async fn excel_version() -> Result<String, String> {
    run(r#"tell application "Microsoft Excel" to return version as text"#).await
}

/// Idempotently opens a workbook: reuses it if a workbook with the same name is open, otherwise `open`.
/// Returns all worksheet names of that workbook (newline-separated).
///
/// `path` is an absolute POSIX path.
pub async fn open_workbook(path: &str) -> Result<String, String> {
    let p = esc(path);
    let name = esc(&file_name_of(path));
    let script = format!(
        r#"tell application "Microsoft Excel"
  set wbName to "{name}"
  if not (exists workbook wbName) then
    open POSIX file "{p}"
    -- 冷启动时 open 是异步的：Excel 需要片刻把 workbook 注册进集合，
    -- 否则紧接着的访问会 -50。轮询等待其就绪（最多 ~10s）。
    set tries to 0
    repeat until (exists workbook wbName) or (tries > 100)
      delay 0.1
      set tries to tries + 1
    end repeat
  end if
  if not (exists workbook wbName) then
    error "could not open workbook {name}"
  end if
  -- 一次性取属性（`name of every worksheet`），不用 `repeat with ws in ...`
  -- 遍历 worksheet 对象——后者在冷启动后引用不稳会 -50。
  set nameList to name of every worksheet of workbook wbName
  set AppleScript's text item delimiters to linefeed
  return (nameList as text)
end tell"#
    );
    run(&script).await
}

/// Lists all worksheet names of a workbook (already open or about to be opened).
pub async fn list_sheets(path: &str) -> Result<String, String> {
    // Reuse the idempotent logic of open.
    open_workbook(path).await
}

/// Reference fragment for locating a worksheet inside a tell block: by name if given, otherwise the first sheet.
fn sheet_ref(sheet: Option<&str>) -> String {
    match sheet {
        Some(name) if !name.is_empty() => {
            format!(r#"first worksheet of wb whose name is "{}""#, esc(name))
        }
        _ => "worksheet 1 of wb".to_string(),
    }
}

/// Reads a single cell value (`range "A1"` syntax, pure-read tell block).
pub async fn read_cell(path: &str, sheet: Option<&str>, addr: &str) -> Result<String, String> {
    let name = esc(&file_name_of(path));
    let a = esc(addr);
    let sref = sheet_ref(sheet);
    let script = format!(
        r#"tell application "Microsoft Excel"
  set wb to workbook "{name}"
  tell ({sref})
    return (value of (range "{a}")) as text
  end tell
end tell"#
    );
    run(&script).await
}

/// Reads a range (or the whole used range) -> TSV text.
/// If `range_addr` is empty, reads the used range; otherwise reads the given `A1:C10` range.
pub async fn read_range(
    path: &str,
    sheet: Option<&str>,
    range_addr: Option<&str>,
) -> Result<String, String> {
    let name = esc(&file_name_of(path));
    let sref = sheet_ref(sheet);
    // Key: the inner double repeat in AppleScript preserves the 2D structure; join TSV with TAB/linefeed.
    // For a single-cell range, value is not a 2D list; fall back on (class of v).
    // Get TAB explicitly via `ASCII character 9` -- the `tab` keyword in this template context
    // parses to the literal string "tab" (verified), so it is not used.
    let target = match range_addr {
        Some(r) if !r.is_empty() => format!(r#"range "{}""#, esc(r)),
        _ => "used range".to_string(),
    };
    let script = format!(
        r#"tell application "Microsoft Excel"
  set wb to workbook "{name}"
  tell ({sref})
    set v to value of ({target})
  end tell
  set colSep to (ASCII character 9)
  set out to ""
  if (class of v) is list then
    repeat with r in v
      set rowText to ""
      if (class of r) is list then
        repeat with c in r
          set rowText to rowText & (c as text) & colSep
        end repeat
      else
        set rowText to (r as text) & colSep
      end if
      set out to out & rowText & linefeed
    end repeat
  else
    set out to (v as text)
  end if
  return out
end tell"#
    );
    run(&script).await
}

/// Writes a single cell (pure-write tell block). `value_is_number` decides whether to inject a number or a string literal.
pub async fn write_cell(
    path: &str,
    sheet: Option<&str>,
    addr: &str,
    value: &str,
    value_is_number: bool,
) -> Result<String, String> {
    let name = esc(&file_name_of(path));
    let a = esc(addr);
    let sref = sheet_ref(sheet);
    // Inject numbers directly (AppleScript recognizes them as number); quote and escape text.
    let val_literal = if value_is_number {
        value.to_string()
    } else {
        format!(r#""{}""#, esc(value))
    };
    let script = format!(
        r#"tell application "Microsoft Excel"
  set wb to workbook "{name}"
  tell ({sref})
    set value of (range "{a}") to {val_literal}
  end tell
  return "ok"
end tell"#
    );
    run(&script).await
}

/// Closes the workbook (without saving, to avoid dialogs).
pub async fn close_workbook(path: &str) -> Result<String, String> {
    let name = esc(&file_name_of(path));
    let script = format!(
        r#"tell application "Microsoft Excel"
  if (exists workbook "{name}") then
    close workbook "{name}" saving no
    return "closed"
  else
    return "not open"
  end if
end tell"#
    );
    run(&script).await
}

/// Tries to save with Excel's native `save workbook as` (experimental: the sandboxed version often returns -50).
/// Returns "ok" on success; on failure returns the original error (the caller then falls back to Rust-side export).
pub async fn save_as(path: &str, dest: &str) -> Result<String, String> {
    let name = esc(&file_name_of(path));
    let d = esc(dest);
    let script = format!(
        r#"tell application "Microsoft Excel"
  set wb to workbook "{name}"
  save workbook as wb filename "{d}" file format workbook normal file format with overwrite
  return "ok"
end tell"#
    );
    run(&script).await
}
