//! HTML table parsing module.
//!
//! Parses `<table>` HTML fragments emitted by the LLM into a header + rows grid structure,
//! reusing the existing rendering functions in `table.rs` (`render_table_top/header/mid/row/bottom`)
//! to draw aligned tables in the terminal. Supports `rowspan` / `colspan` merged cells.

use super::table::{
    TableAlign, compute_table_widths, render_table_bottom, render_table_header, render_table_mid,
    render_table_row, render_table_top,
};

/// A parsed HTML table.
pub(super) struct HtmlTable {
    /// First row when it contains `<th>` and no nonempty data cells; otherwise empty.
    pub header: Vec<String>,
    /// Data rows (rowspan/colspan already expanded).
    pub rows: Vec<Vec<String>>,
}

/// Parse result for a single cell.
struct ParsedCell {
    text: String,
    rowspan: usize,
    colspan: usize,
    is_header: bool,
}

/// Case-insensitive scan for an HTML `<table` opening tag outside inline code.
///
/// A bare `contains("<table")` match also catches prose such as `` `contains("<table")` `` or
/// `` wrapped in `<table>` ``. When that happens, `MarkdownStreamRenderer::consume_line` buffers
/// every following line into `html_table_buf` and only stops at an `</table>` that never arrives,
/// so the whole tail — headings and markdown tables included — is dumped back to the terminal as
/// raw source once the stream or the block ends. A match therefore only counts when it can be a
/// tag (`<table` followed by `>`, `/`, whitespace or end of line) and no paired backtick code
/// span covers it.
pub(super) fn contains_open_table_tag(line: &str) -> bool {
    let bytes = line.as_bytes();
    let needle = b"<table";
    (0..bytes.len()).any(|at| {
        ascii_case_insensitive_at(bytes, at, needle)
            && tag_boundary_after(bytes, at + needle.len())
            && !inside_code_span(bytes, at)
    })
}

/// Case-insensitive scan for the `</table>` closing tag.
///
/// Closing tags are accepted even inside code spans to avoid buffering the rest
/// of the message when the closer appears there.
pub(super) fn contains_close_table_tag(line: &str) -> bool {
    // Scan bytes to avoid allocating a lowercase copy for each buffered line.
    line.as_bytes()
        .windows(b"</table>".len())
        .any(|w| w.eq_ignore_ascii_case(b"</table>"))
}

/// Case-insensitive ASCII comparison of `needle` against the bytes at `at`.
fn ascii_case_insensitive_at(haystack: &[u8], at: usize, needle: &[u8]) -> bool {
    haystack.len() >= at + needle.len()
        && haystack[at..at + needle.len()]
            .iter()
            .zip(needle)
            .all(|(h, n)| h.eq_ignore_ascii_case(n))
}

/// True when the byte at `at` may follow `<table` inside a real tag: `>` (tag closed), `/`,
/// whitespace (attributes follow — space, tab, and the `\r` that a CRLF source keeps at the end of
/// a line), or end of line (the tag continues on the next line). Anything else means the literal
/// came from prose, e.g. `contains("<table")`.
fn tag_boundary_after(bytes: &[u8], at: usize) -> bool {
    match bytes.get(at) {
        None => true,
        Some(byte) => matches!(*byte, b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\x0c'),
    }
}

/// Length of the backtick run starting at `start`.
fn backtick_run_len(bytes: &[u8], start: usize) -> usize {
    bytes[start..].iter().take_while(|byte| **byte == b'`').count()
}

/// Start of the next backtick run made of exactly `run` backticks at or after `from`, i.e. the
/// closing delimiter a code span needs. `None` while the opening run stays unpaired; the inline
/// renderer then keeps the backticks as literal characters (`inline.rs`, `render_inline_md`).
fn closing_backtick_run(bytes: &[u8], from: usize, run: usize) -> Option<usize> {
    let mut i = from;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let len = backtick_run_len(bytes, i);
            if len == run {
                return Some(i);
            }
            i += len;
            continue;
        }
        i += 1;
    }
    None
}

/// True when byte offset `at` sits inside a paired backtick code span of this line.
/// Delimiter runs must have equal lengths, so a double-backtick span may contain
/// a single backtick. Unpaired runs stay literal and do not hide later tags.
fn inside_code_span(bytes: &[u8], at: usize) -> bool {
    let mut i = 0;
    while i < at {
        if bytes[i] == b'`' {
            let run = backtick_run_len(bytes, i);
            match closing_backtick_run(bytes, i + run, run) {
                Some(close) if at < close => return true,
                Some(close) => i = close + run,
                None => i += run,
            }
            continue;
        }
        i += 1;
    }
    false
}

/// Parses HTML table text and returns `HtmlTable`. Returns `None` on parse failure.
pub(super) fn parse_html_table(html: &str) -> Option<HtmlTable> {
    let table_content = extract_table_content(html)?;
    let rows = extract_rows(&table_content);
    if rows.is_empty() {
        return None;
    }

    // Expand rowspan / colspan into a dense grid.
    let grid = expand_grid(&rows);
    if grid.is_empty() || grid[0].is_empty() {
        return None;
    }

    // Empty data cells may accompany headers, but nonempty data cells prevent promotion.
    let first_row_all_header = rows[0]
        .iter()
        .all(|c| c.is_header || c.text.trim().is_empty());
    let (header, data_rows) = if first_row_all_header && rows[0].iter().any(|c| c.is_header) {
        let header = grid[0]
            .iter()
            .map(|c| c.clone().unwrap_or_default())
            .collect();
        let rows: Vec<Vec<String>> = grid[1..]
            .iter()
            .map(|r| r.iter().map(|c| c.clone().unwrap_or_default()).collect())
            .collect();
        (header, rows)
    } else {
        let rows: Vec<Vec<String>> = grid
            .iter()
            .map(|r| r.iter().map(|c| c.clone().unwrap_or_default()).collect())
            .collect();
        (Vec::new(), rows)
    };

    if header.is_empty() && data_rows.is_empty() {
        return None;
    }

    Some(HtmlTable {
        header,
        rows: data_rows,
    })
}

/// Renders an HTML table as terminal text (reusing table.rs rendering functions).
pub(super) fn render_html_table(indent: &str, table: &HtmlTable) -> String {
    let cols = table
        .header
        .len()
        .max(table.rows.iter().map(|r| r.len()).max().unwrap_or(0));
    if cols == 0 {
        return String::new();
    }

    let align = vec![TableAlign::Left; cols];
    let widths = compute_table_widths(indent, &table.header, &table.rows);

    let mut out = String::new();
    out.push_str(&render_table_top(indent, &widths));
    if !table.header.is_empty() {
        out.push_str(&render_table_header(indent, &table.header, &align, &widths));
        out.push_str(&render_table_mid(indent, &widths));
    }
    for row in &table.rows {
        out.push_str(&render_table_row(indent, row, &align, &widths));
    }
    out.push_str(&render_table_bottom(indent, &widths));
    out
}

// ─── Internal parsing functions ───────────────────────────────

/// Extracts the content between `<table...>` and `</table>` (excluding the table tags themselves).
fn extract_table_content(html: &str) -> Option<String> {
    let lower = html.to_lowercase();
    let start = lower.find("<table")?;
    // Skip the opening tag (up to the first `>`)
    let tag_end = lower[start..].find('>')? + start + 1;
    let rest = &html[tag_end..];

    let end = rest.to_lowercase().find("</table>")?;
    Some(rest[..end].to_string())
}

/// Extracts all `<tr>` rows from the table content, parsing each row into a list of cells.
fn extract_rows(table_content: &str) -> Vec<Vec<ParsedCell>> {
    let lower = table_content.to_lowercase();
    let mut rows = Vec::new();
    let mut search_pos = 0;

    while let Some(tr_start) = lower[search_pos..].find("<tr") {
        let abs_start = search_pos + tr_start;
        // Skip the <tr ...> opening tag
        let tag_end = match lower[abs_start..].find('>') {
            Some(pos) => abs_start + pos + 1,
            None => break,
        };

        let close_pos = match lower[tag_end..].find("</tr>") {
            Some(pos) => tag_end + pos,
            None => break,
        };

        let row_html = &table_content[tag_end..close_pos];
        let cells = extract_cells(row_html);
        if !cells.is_empty() {
            rows.push(cells);
        }

        search_pos = close_pos + 5; // skip "</tr>"
    }

    rows
}

/// Extracts all `<td>` / `<th>` cells from one `<tr>` row.
fn extract_cells(row_html: &str) -> Vec<ParsedCell> {
    let lower = row_html.to_lowercase();
    let mut cells = Vec::new();
    let mut search_pos = 0;

    while search_pos < row_html.len() {
        // Find the next <td or <th
        let (tag_start, is_header) = {
            let td_pos = lower[search_pos..].find("<td");
            let th_pos = lower[search_pos..].find("<th");
            match (td_pos, th_pos) {
                (Some(td), Some(th)) => {
                    if td < th {
                        (search_pos + td, false)
                    } else {
                        (search_pos + th, true)
                    }
                }
                (Some(td), None) => (search_pos + td, false),
                (None, Some(th)) => (search_pos + th, true),
                (None, None) => break,
            }
        };

        // Skip the opening tag
        let tag_end = match lower[tag_start..].find('>') {
            Some(pos) => tag_start + pos + 1,
            None => break,
        };

        // Find the matching closing tag </td> or </th> (case-insensitive)
        let close_tag = if is_header { "</th>" } else { "</td>" };
        let close_pos = match lower[tag_end..].find(close_tag) {
            Some(pos) => tag_end + pos,
            None => break,
        };

        let cell_html = &row_html[tag_end..close_pos];
        let open_tag = &row_html[tag_start..tag_end];

        let rowspan = parse_attr_int(open_tag, "rowspan").unwrap_or(1).max(1);
        let colspan = parse_attr_int(open_tag, "colspan").unwrap_or(1).max(1);
        let text = strip_html_tags(cell_html);

        cells.push(ParsedCell {
            text,
            rowspan,
            colspan,
            is_header,
        });

        search_pos = close_pos + close_tag.len();
    }

    cells
}

/// Extracts an integer attribute value from an HTML tag (e.g. `rowspan="2"` -> 2).
fn parse_attr_int(tag: &str, attr: &str) -> Option<usize> {
    let lower = tag.to_lowercase();
    let attr_pattern = format!("{attr}=");
    let idx = lower.find(&attr_pattern)?;
    let after = &tag[idx + attr_pattern.len()..];

    let value = if after.starts_with('"') {
        let end = after[1..].find('"')?;
        &after[1..1 + end]
    } else if after.starts_with('\'') {
        let end = after[1..].find('\'')?;
        &after[1..1 + end]
    } else {
        // Unquoted attribute: take until the next whitespace or >
        let end = after
            .find(|c: char| c.is_whitespace() || c == '>')
            .unwrap_or(after.len());
        &after[..end]
    };

    value.trim().parse::<usize>().ok()
}

/// Strip tags and decode common HTML entities, collapsing whitespace to spaces.
/// `<br>` separates words rather than preserving line breaks.
fn strip_html_tags(html: &str) -> String {
    let mut result = String::with_capacity(html.len());
    let lower = html.to_lowercase();
    let mut i = 0;
    let bytes = html.as_bytes();

    while i < html.len() {
        if bytes[i] == b'<' {
            // Check whether it is a <br> tag
            let rest_lower = &lower[i..];
            if rest_lower.starts_with("<br") {
                // Find the closing >
                if let Some(gt) = rest_lower.find('>') {
                    result.push('\n');
                    i += gt + 1;
                    continue;
                }
            }
            // Skip other tags
            if let Some(gt) = rest_lower.find('>') {
                i += gt + 1;
                continue;
            } else {
                // Stop at an unterminated tag; the remaining input is discarded.
                break;
            }
        }

        // HTML entity decoding
        if bytes[i] == b'&' {
            if let Some(semi) = html[i..].find(';') {
                let entity = &html[i..i + semi + 1];
                if let Some(decoded) = decode_entity(entity) {
                    result.push_str(&decoded);
                    i += semi + 1;
                    continue;
                }
            }
        }

        // Ordinary character
        let ch_len = utf8_char_len(bytes[i]);
        result.push_str(&html[i..i + ch_len]);
        i += ch_len;
    }

    // Collapse consecutive whitespace and trim
    result.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Decodes common HTML entities.
fn decode_entity(entity: &str) -> Option<String> {
    let lower = entity.to_lowercase();
    match lower.as_str() {
        "&amp;" => Some("&".to_string()),
        "&lt;" => Some("<".to_string()),
        "&gt;" => Some(">".to_string()),
        "&quot;" => Some("\"".to_string()),
        "&apos;" => Some("'".to_string()),
        "&#39;" => Some("'".to_string()),
        "&nbsp;" => Some(" ".to_string()),
        "&copy;" => Some("©".to_string()),
        "&reg;" => Some("®".to_string()),
        "&mdash;" => Some("—".to_string()),
        "&ndash;" => Some("–".to_string()),
        _ => {
            // &#number; format
            if lower.starts_with("&#") && lower.ends_with(';') {
                let num_str = &lower[2..lower.len() - 1];
                if let Ok(hex) = u32::from_str_radix(num_str, 16) {
                    return char::from_u32(hex).map(|c| c.to_string());
                }
                if let Ok(dec) = num_str.parse::<u32>() {
                    return char::from_u32(dec).map(|c| c.to_string());
                }
            }
            None
        }
    }
}

/// Returns the character length for a UTF-8 leading byte.
fn utf8_char_len(first_byte: u8) -> usize {
    if first_byte < 0x80 {
        1
    } else if first_byte < 0xC0 {
        1 // invalid byte, treat as width 1
    } else if first_byte < 0xE0 {
        2
    } else if first_byte < 0xF0 {
        3
    } else {
        4
    }
}

/// Expands sparse rows with rowspan/colspan into a dense grid.
///
/// Algorithm: maintain `grid[row][col]`; for each cell, first skip columns already pre-filled by rowspan from above,
/// then place the content and pre-fill the rows below covered by rowspan.
fn expand_grid(rows: &[Vec<ParsedCell>]) -> Vec<Vec<Option<String>>> {
    let mut grid: Vec<Vec<Option<String>>> = Vec::new();

    for (row_idx, row_cells) in rows.iter().enumerate() {
        // Ensure the grid has this row
        while grid.len() <= row_idx {
            grid.push(Vec::new());
        }

        let mut col = 0usize;
        for cell in row_cells {
            // Skip columns already pre-filled by rowspan
            while grid[row_idx].get(col).map_or(false, |c| c.is_some()) {
                col += 1;
            }

            // Place the cell (including colspan)
            for c in 0..cell.colspan {
                let actual_col = col + c;
                while grid[row_idx].len() <= actual_col {
                    grid[row_idx].push(None);
                }
                grid[row_idx][actual_col] = Some(cell.text.clone());

                // Pre-fill the rows below covered by rowspan
                if cell.rowspan > 1 {
                    for r in 1..cell.rowspan {
                        while grid.len() <= row_idx + r {
                            grid.push(Vec::new());
                        }
                        while grid[row_idx + r].len() <= actual_col {
                            grid[row_idx + r].push(None);
                        }
                        grid[row_idx + r][actual_col] = Some(cell.text.clone());
                    }
                }
            }
            col += cell.colspan;
        }
    }

    // Fill any leftover None cells with empty-string placeholders (pad_cell fills them when rendering)
    for row in &mut grid {
        let max_len = row.len();
        for cell in row.iter_mut() {
            if cell.is_none() {
                *cell = Some(String::new());
            }
        }
        let _ = max_len;
    }

    grid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_html_table() {
        let html = r#"<table>
<tr><th>A</th><th>B</th></tr>
<tr><td>1</td><td>2</td></tr>
</table>"#;
        let table = parse_html_table(html).unwrap();
        assert_eq!(table.header, vec!["A", "B"]);
        assert_eq!(table.rows, vec![vec!["1", "2"]]);
    }

    #[test]
    fn parse_rowspan_table() {
        let html = r#"<table>
<tr><th>部门</th><th>姓名</th><th>职位</th></tr>
<tr><td rowspan="2">研发部</td><td>张三</td><td>前端工程师</td></tr>
<tr><td>王五</td><td>后端工程师</td></tr>
</table>"#;
        let table = parse_html_table(html).unwrap();
        assert_eq!(table.header, vec!["部门", "姓名", "职位"]);
        assert_eq!(
            table.rows,
            vec![
                vec!["研发部", "张三", "前端工程师"],
                vec!["研发部", "王五", "后端工程师"],
            ]
        );
    }

    #[test]
    fn parse_colspan_table() {
        let html = r#"<table>
<tr><th>Name</th><th colspan="2">Info</th></tr>
<tr><td>Alice</td><td>30</td><td>Engineer</td></tr>
</table>"#;
        let table = parse_html_table(html).unwrap();
        assert_eq!(table.header, vec!["Name", "Info", "Info"]);
        assert_eq!(table.rows, vec![vec!["Alice", "30", "Engineer"]]);
    }

    #[test]
    fn parse_table_no_header() {
        let html = r#"<table>
<tr><td>1</td><td>2</td></tr>
<tr><td>3</td><td>4</td></tr>
</table>"#;
        let table = parse_html_table(html).unwrap();
        assert!(table.header.is_empty());
        assert_eq!(table.rows, vec![vec!["1", "2"], vec!["3", "4"]]);
    }

    #[test]
    fn parse_table_with_html_entities() {
        let html = r#"<table>
<tr><th>Expr</th><th>Result</th></tr>
<tr><td>a &amp; b</td><td>x &lt; y</td></tr>
</table>"#;
        let table = parse_html_table(html).unwrap();
        assert_eq!(table.header, vec!["Expr", "Result"]);
        assert_eq!(table.rows, vec![vec!["a & b", "x < y"]]);
    }

    #[test]
    fn parse_table_with_br_in_cell() {
        let html = r#"<table>
<tr><th>Multi</th></tr>
<tr><td>line1<br>line2</td></tr>
</table>"#;
        let table = parse_html_table(html).unwrap();
        // <br> becomes space after split_whitespace join
        assert_eq!(table.rows[0][0], "line1 line2");
    }

    #[test]
    fn parse_table_with_inner_tags() {
        let html = r#"<table>
<tr><th>Item</th></tr>
<tr><td><strong>Bold</strong> text</td></tr>
</table>"#;
        let table = parse_html_table(html).unwrap();
        assert_eq!(table.rows[0][0], "Bold text");
    }

    #[test]
    fn parse_table_case_insensitive() {
        let html = r#"<TABLE>
<TR><TH>A</TH><TH>B</TH></TR>
<TR><TD>1</TD><TD>2</TD></TR>
</TABLE>"#;
        let table = parse_html_table(html).unwrap();
        assert_eq!(table.header, vec!["A", "B"]);
        assert_eq!(table.rows, vec![vec!["1", "2"]]);
    }

    #[test]
    fn parse_table_single_line() {
        let html = r#"<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"#;
        let table = parse_html_table(html).unwrap();
        assert_eq!(table.header, vec!["A", "B"]);
        assert_eq!(table.rows, vec![vec!["1", "2"]]);
    }

    #[test]
    fn render_html_table_produces_output() {
        let html = r#"<table>
<tr><th>部门</th><th>姓名</th><th>职位</th></tr>
<tr><td rowspan="2">研发部</td><td>张三</td><td>前端工程师</td></tr>
<tr><td>王五</td><td>后端工程师</td></tr>
</table>"#;
        let table = parse_html_table(html).unwrap();
        let rendered = render_html_table("", &table);
        assert!(rendered.contains("部门"));
        assert!(rendered.contains("研发部"));
        assert!(rendered.contains("张三"));
        assert!(rendered.contains("前端工程师"));
        assert!(rendered.contains("王五"));
        assert!(rendered.contains("后端工程师"));
        // 1 header row, 2 data rows after rowspan expansion, plus top/mid/bottom = 6 rows total.
        let line_count = rendered.lines().count();
        assert_eq!(line_count, 6);
    }

    #[test]
    fn invalid_html_returns_none() {
        assert!(parse_html_table("not a table").is_none());
        assert!(parse_html_table("<div>hello</div>").is_none());
    }

    #[test]
    fn parse_table_with_thead_tbody() {
        let html = r#"<table>
<thead>
<tr><th>A</th><th>B</th></tr>
</thead>
<tbody>
<tr><td>1</td><td>2</td></tr>
</tbody>
</table>"#;
        let table = parse_html_table(html).unwrap();
        assert_eq!(table.header, vec!["A", "B"]);
        assert_eq!(table.rows, vec![vec!["1", "2"]]);
    }

    #[test]
    fn open_tag_detection_requires_a_real_tag_outside_code_spans() {
        assert!(contains_open_table_tag("<table>"));
        assert!(contains_open_table_tag("  <TABLE border=\"1\">"));
        assert!(contains_open_table_tag("<table"));
        assert!(contains_open_table_tag("正文 <table style=\"border:1px solid\">"));
        // A CRLF source keeps its `\r` at the end of the buffered line; the tag still ends there.
        assert!(contains_open_table_tag("  <table\r"));

        // Literal mentions in prose, inline code or quoted source are not tags.
        assert!(!contains_open_table_tag("`contains(\"<table\")` 是裸子串匹配"));
        assert!(!contains_open_table_tag("用 `<table>` 标签包裹"));
        assert!(!contains_open_table_tag("table_start = \"<table\""));
        assert!(!contains_open_table_tag("`<table` 位于代码块中"));

        // An unpaired backtick stays a literal character for the inline renderer, so a real tag
        // appearing after it must still be found.
        assert!(contains_open_table_tag("单个 ` 反引号 <table>"));
    }
}
