//! Tool schema declarations + `tools/call` dispatch and per-tool logic.
//!
//! All tools return text via `content[0].text` (the host reads only this).
//! Data operations are wrapped in `with_timeout`; on timeout it returns a clean error without transport trigger words.
//!
//! # Tool set (structured verbs; native AppleScript is not exposed to the model)
//! - open_workbook / list_sheets / read_cell / read_range / write_cell /
//!   write_range / close_workbook -- read and write the real Excel application, verified reliable.
//! - export_csv -- **the main persistence path**: AppleScript reads the data, Rust writes the file,
//!   bypassing the -50 limit of the sandboxed Excel `save`.
//! - save_workbook -- experimental; tries Excel's native save and gives an honest sandbox explanation on failure.

use std::path::PathBuf;

use serde_json::{Value, json};

use crate::osa;
use mcp_stdio::{JsonRpcErr, cap_text, text_content, with_timeout};

/// Per-operation timeout (ms). Default 90s, shorter than the host request_timeout_ms (recommended 120s).
fn op_timeout_ms() -> u64 {
    std::env::var("MCP_EXCEL_OP_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(90_000)
}

/// initialize result.
pub fn initialize_result() -> Value {
    json!({
        "protocolVersion": "2024-11-05",
        "capabilities": { "tools": {}, "resources": {}, "prompts": {} },
        "serverInfo": { "name": "mcp-excel", "version": "0.1.0" }
    })
}

/// tools/list result: structured-verb tools driving the real Excel application.
pub fn tools_list_result() -> Value {
    json!({
        "tools": [
            {
                "name": "open_workbook",
                "description": "Open an .xlsx/.xls/.csv workbook in the real Excel app (idempotent: reuses it if already open) and return the list of sheet names. Excel keeps it open across calls.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path to the workbook file" }
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "list_sheets",
                "description": "List all worksheet names of a workbook (opens it if needed).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path to the workbook file" }
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "read_cell",
                "description": "Read a single cell value from a workbook (opened if needed).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path (must be open, or will be opened)" },
                        "cell": { "type": "string", "description": "Cell address, e.g. A1" },
                        "sheet": { "type": "string", "description": "Optional worksheet name; defaults to the first sheet" }
                    },
                    "required": ["path", "cell"]
                }
            },
            {
                "name": "read_range",
                "description": "Read a rectangular range (or the whole used range if 'range' omitted) as TSV text (tab-separated, newline per row).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path (must be open, or will be opened)" },
                        "range": { "type": "string", "description": "Optional A1-style range, e.g. A1:C10; omit for the entire used range" },
                        "sheet": { "type": "string", "description": "Optional worksheet name; defaults to the first sheet" }
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "write_cell",
                "description": "Write a value into a single cell of a workbook, opened if needed (in memory; use export_csv to persist to disk).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path (must be open, or will be opened)" },
                        "cell": { "type": "string", "description": "Cell address, e.g. A1" },
                        "value": { "type": "string", "description": "Value to write" },
                        "as_number": { "type": "boolean", "description": "Treat value as a number instead of text (default false)", "default": false },
                        "sheet": { "type": "string", "description": "Optional worksheet name; defaults to the first sheet" }
                    },
                    "required": ["path", "cell", "value"]
                }
            },
            {
                "name": "write_range",
                "description": "Write a 2D array of values starting at a top-left cell. Rows are applied cell by cell (in memory; use export_csv to persist).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path (must be open, or will be opened)" },
                        "start_cell": { "type": "string", "description": "Top-left cell address, e.g. A1" },
                        "rows": {
                            "type": "array",
                            "description": "2D array of strings; each inner array is a row",
                            "items": { "type": "array", "items": { "type": "string" } }
                        },
                        "sheet": { "type": "string", "description": "Optional worksheet name; defaults to the first sheet" }
                    },
                    "required": ["path", "start_cell", "rows"]
                }
            },
            {
                "name": "export_csv",
                "description": "Persist a worksheet (its used range) to a .csv file on disk. Reads the data via Excel then writes the file directly, bypassing Excel's sandboxed save. This is the reliable way to save results.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path of the source workbook (must be open, or will be opened)" },
                        "dest": { "type": "string", "description": "Absolute POSIX path of the .csv file to write" },
                        "sheet": { "type": "string", "description": "Optional worksheet name; defaults to the first sheet" }
                    },
                    "required": ["path", "dest"]
                }
            },
            {
                "name": "save_workbook",
                "description": "EXPERIMENTAL: attempt Excel's native 'save as'. On sandboxed Excel this often fails with error -50; prefer export_csv to persist data reliably.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path of the open workbook" },
                        "dest": { "type": "string", "description": "Absolute POSIX destination path" }
                    },
                    "required": ["path", "dest"]
                }
            },
            {
                "name": "close_workbook",
                "description": "Close a workbook without saving (discards in-memory changes not yet exported).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Absolute POSIX path of the workbook to close" }
                    },
                    "required": ["path"]
                }
            }
        ]
    })
}

/// tools/call dispatch.
pub async fn handle_tools_call(params: Option<Value>) -> Result<Value, JsonRpcErr> {
    let params = params.unwrap_or_else(|| json!({}));
    let name = params
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    match name.as_str() {
        "open_workbook" => tool_open_workbook(&args).await,
        "list_sheets" => tool_list_sheets(&args).await,
        "read_cell" => tool_read_cell(&args).await,
        "read_range" => tool_read_range(&args).await,
        "write_cell" => tool_write_cell(&args).await,
        "write_range" => tool_write_range(&args).await,
        "export_csv" => tool_export_csv(&args).await,
        "save_workbook" => tool_save_workbook(&args).await,
        "close_workbook" => tool_close_workbook(&args).await,
        _ => Err(JsonRpcErr::new(
            -32601,
            "Unknown tool",
            Some(json!({ "tool": name })),
        )),
    }
}

// ---- argument helpers ----

fn require_str(args: &Value, key: &str) -> Result<String, JsonRpcErr> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .ok_or_else(|| JsonRpcErr::new(-32602, &format!("missing or empty '{key}'"), None))
}

fn opt_str(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
}

/// Ensures Excel is available; returns an honest JSON-RPC error when it is not.
async fn ensure_excel() -> Result<(), JsonRpcErr> {
    osa::excel_version()
        .await
        .map(|_| ())
        .map_err(|e| JsonRpcErr::new(-32000, &format!("Microsoft Excel unavailable: {e}"), None))
}

// ---- tool implementations ----

async fn tool_open_workbook(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    ensure_excel().await?;
    let sheets = with_timeout(op_timeout_ms(), osa::open_workbook(&path)).await?;
    Ok(text_content(format!(
        "Opened {path}\nSheets:\n{}",
        sheets.trim()
    )))
}

async fn tool_list_sheets(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    ensure_excel().await?;
    let sheets = with_timeout(op_timeout_ms(), osa::list_sheets(&path)).await?;
    Ok(text_content(sheets.trim().to_string()))
}

async fn tool_read_cell(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    let cell = require_str(args, "cell")?;
    let sheet = opt_str(args, "sheet");
    ensure_excel().await?;
    // Idempotently ensure it is open.
    let _ = osa::open_workbook(&path).await;
    let value = with_timeout(
        op_timeout_ms(),
        osa::read_cell(&path, sheet.as_deref(), &cell),
    )
    .await?;
    Ok(text_content(format!("{cell}={value}")))
}

async fn tool_read_range(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    let range = opt_str(args, "range");
    let sheet = opt_str(args, "sheet");
    ensure_excel().await?;
    let _ = osa::open_workbook(&path).await;
    let tsv = with_timeout(
        op_timeout_ms(),
        osa::read_range(&path, sheet.as_deref(), range.as_deref()),
    )
    .await?;
    Ok(text_content(cap_text(&tsv)))
}

async fn tool_write_cell(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    let cell = require_str(args, "cell")?;
    let value = require_str(args, "value")?;
    let as_number = args
        .get("as_number")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let sheet = opt_str(args, "sheet");
    ensure_excel().await?;
    let _ = osa::open_workbook(&path).await;
    with_timeout(
        op_timeout_ms(),
        osa::write_cell(&path, sheet.as_deref(), &cell, &value, as_number),
    )
    .await?;
    Ok(text_content(format!("Wrote {cell}={value}")))
}

async fn tool_write_range(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    let start = require_str(args, "start_cell")?;
    let sheet = opt_str(args, "sheet");
    let rows = args
        .get("rows")
        .and_then(|v| v.as_array())
        .ok_or_else(|| JsonRpcErr::new(-32602, "missing 'rows' (2D array)", None))?;

    // Parse the starting cell's column letters and row number, then write cell by cell.
    let (start_col, start_row) = parse_a1(&start)
        .ok_or_else(|| JsonRpcErr::new(-32602, &format!("invalid start_cell '{start}'"), None))?;

    ensure_excel().await?;
    let _ = osa::open_workbook(&path).await;

    let mut written = 0usize;
    let ms = op_timeout_ms();
    for (r, row) in rows.iter().enumerate() {
        let Some(cells) = row.as_array() else {
            continue;
        };
        for (c, cell) in cells.iter().enumerate() {
            let addr = format!("{}{}", col_to_letters(start_col + c), start_row + r);
            let (val, is_num) = cell_value_literal(cell);
            with_timeout(
                ms,
                osa::write_cell(&path, sheet.as_deref(), &addr, &val, is_num),
            )
            .await?;
            written += 1;
        }
    }
    Ok(text_content(format!(
        "Wrote {written} cells starting at {start}"
    )))
}

async fn tool_export_csv(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    let dest = require_str(args, "dest")?;
    let sheet = opt_str(args, "sheet");
    ensure_excel().await?;
    let _ = osa::open_workbook(&path).await;

    // Use the verified read_range(used range) -> TSV, then convert to CSV and persist from Rust (bypassing save -50).
    let tsv = with_timeout(
        op_timeout_ms(),
        osa::read_range(&path, sheet.as_deref(), None),
    )
    .await?;
    let csv = tsv_to_csv(&tsv);

    if let Some(parent) = PathBuf::from(&dest).parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| JsonRpcErr::new(-32000, &format!("cannot create dest dir: {e}"), None))?;
    }
    std::fs::write(&dest, csv.as_bytes())
        .map_err(|e| JsonRpcErr::new(-32000, &format!("cannot write csv: {e}"), None))?;
    let bytes = csv.len();
    Ok(text_content(format!(
        "Exported used range to {dest} ({bytes} bytes)"
    )))
}

async fn tool_save_workbook(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    let dest = require_str(args, "dest")?;
    ensure_excel().await?;
    match with_timeout(op_timeout_ms(), osa::save_as(&path, &dest)).await {
        Ok(_) => Ok(text_content(format!("Saved workbook as {dest}"))),
        Err(e) => {
            // Sandbox -50 is a known system limitation: give an honest, actionable explanation pointing to export_csv.
            Ok(text_content(format!(
                "Native save failed ({}). Microsoft Excel is sandboxed and its AppleScript 'save as' commonly returns error -50 in a non-interactive context. Use export_csv to persist data reliably instead.",
                e.message
            )))
        }
    }
}

async fn tool_close_workbook(args: &Value) -> Result<Value, JsonRpcErr> {
    let path = require_str(args, "path")?;
    ensure_excel().await?;
    let msg = with_timeout(op_timeout_ms(), osa::close_workbook(&path)).await?;
    Ok(text_content(format!("close: {msg}")))
}

// ---- A1 address and value conversion helpers ----

/// Parses an A1 address into (0-based column, 1-based row). Accepts only forms like `AB12`.
fn parse_a1(addr: &str) -> Option<(usize, usize)> {
    let addr = addr.trim();
    let split = addr.find(|c: char| c.is_ascii_digit())?;
    let (letters, digits) = addr.split_at(split);
    if letters.is_empty() || digits.is_empty() {
        return None;
    }
    let mut col = 0usize;
    for ch in letters.chars() {
        if !ch.is_ascii_alphabetic() {
            return None;
        }
        col = col * 26 + (ch.to_ascii_uppercase() as usize - 'A' as usize + 1);
    }
    let row: usize = digits.parse().ok()?;
    Some((col - 1, row))
}

/// 0-based column number -> column letters (0->A, 25->Z, 26->AA).
fn col_to_letters(mut col: usize) -> String {
    let mut s = String::new();
    loop {
        let rem = col % 26;
        s.insert(0, (b'A' + rem as u8) as char);
        if col < 26 {
            break;
        }
        col = col / 26 - 1;
    }
    s
}

/// Converts a JSON cell value into (literal text, is_number). Strings as text, numbers as numbers.
fn cell_value_literal(v: &Value) -> (String, bool) {
    match v {
        Value::Number(n) => (n.to_string(), true),
        Value::Bool(b) => (b.to_string(), false),
        Value::String(s) => (s.clone(), false),
        Value::Null => (String::new(), false),
        other => (other.to_string(), false),
    }
}

/// TSV -> CSV: split columns by tab, process row by row, quote fields when needed and escape inner quotes.
fn tsv_to_csv(tsv: &str) -> String {
    let mut out = String::new();
    for line in tsv.lines() {
        // read_range leaves an extra separator at the end of each row (concatenation style); strip it before splitting,
        // avoiding a trailing empty field (which shows up as an extra comma at the end of the row).
        let line = line.trim_end_matches('\t');
        let fields: Vec<&str> = line.split('\t').collect();
        let row: Vec<String> = fields.iter().map(|f| csv_escape(f)).collect();
        out.push_str(&row.join(","));
        out.push('\n');
    }
    out
}

/// CSV field escaping: wrap in double quotes when the field contains commas/quotes/newlines, and turn `"` into `""`.
fn csv_escape(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}
