use super::scripts::apply_super_subscripts;
/// LaTeX environment rendering: `\begin{aligned}...\end{aligned}`, `\boxed{}`, `\text{}`.
///
/// Multi-line environments are used in block-level math and dispatched by `render_math_block()`.
/// Single-line inline cases (`\boxed{...}\text{...}`) are handled by `replace_inline_environment_commands()`.
use super::structural::read_group_braced;
use super::symbols::replace_symbolic_tex_once;

/// Processes environment-level commands within a single line (`\boxed`, `\text`) and returns the processed string.
///
/// Adjacent `\boxed{3.37}\text{年}` commands render as `⌈3.37⌉年`.
/// These commands may only appear in the final stage of TeX-to-Unicode conversion -- after structural transforms and symbol replacement,
/// and before brace removal -- otherwise the brace argument is stripped early and the command loses its argument.
pub(super) fn replace_inline_environment_commands(s: &str) -> String {
    let mut result = s.to_string();

    // Multiple passes: \boxed and \text may nest or alternate
    let mut changed = true;
    while changed {
        changed = false;
        // \text{...}: extract the brace content as plain text
        if let Some(replacement) = replace_text_command(&result) {
            result = replacement;
            changed = true;
        }
        // \boxed{...}: wrap in Unicode square brackets
        if let Some(replacement) = replace_boxed_inline(&result) {
            result = replacement;
            changed = true;
        }
    }

    result
}

/// Replaces `\text{...}` with its plain-text brace content.
fn replace_text_command(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let needle = b"\\text";
    let mut i = 0usize;

    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] != needle {
            i += 1;
            continue;
        }

        // Confirm \text is immediately followed by { (and not \textbf etc.)
        let after = i + needle.len();
        if after < bytes.len() && bytes[after] == b'{' {
            if let Some((_content, end)) = read_group_braced(s, after) {
                let mut out = String::with_capacity(s.len());
                out.push_str(&s[..i]);
                // Do a basic TeX->Unicode conversion of the text content (symbol replacement + scripts)
                out.push_str(&render_text_content(&s[i + needle.len() + 1..end - 1]));
                out.push_str(&s[end..]);
                return Some(out);
            }
        }

        i += 1;
    }

    None
}

/// Does a lightweight TeX->Unicode conversion inside `\text{...}`.
///
/// `\text` content should not undergo structural transforms like \frac/\sqrt, but subscripts/Greek letters etc. must be handled.
fn render_text_content(s: &str) -> String {
    let mut t = replace_symbolic_tex_once(s);
    t = apply_super_subscripts(&t);
    t
}

/// `\boxed{...}` in inline mode -> wrapped in Unicode square brackets.
///
/// For example `\boxed{3.37}` -> `⌈3.37⌉`, used for inline formulas.
fn replace_boxed_inline(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let needle = b"\\boxed";
    let mut i = 0usize;

    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] != needle {
            i += 1;
            continue;
        }

        let after = i + needle.len();
        if after < bytes.len() && bytes[after] == b'{' {
            if let Some((_content, end)) = read_group_braced(s, after) {
                let inner = &s[i + needle.len() + 1..end - 1];
                let rendered = render_math_single_line(inner);
                let mut out = String::with_capacity(s.len());
                out.push_str(&s[..i]);
                out.push_str(&format!("⌈{rendered}⌉"));
                out.push_str(&s[end..]);
                return Some(out);
            }
        }

        i += 1;
    }

    None
}

/// Apply sizing, structural, symbol, and script transforms to one TeX line.
fn render_math_single_line(s: &str) -> String {
    let mut t = super::structural::strip_sizing_commands(s);
    t = super::structural::replace_structural_tex(t);
    t = replace_symbolic_tex_once(&t);
    t = apply_super_subscripts(&t);
    t
}

/// Detects a leading `\begin{<env>}` and returns the environment name (e.g. "aligned").
pub(super) fn detect_begin_env(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("\\begin{")?;
    let end = rest.find('}')?;
    Some(rest[..end].to_string())
}

/// Detects a leading `\end{<env>}` and returns the environment name.
pub(super) fn detect_end_env(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("\\end{")?;
    let end = rest.find('}')?;
    Some(rest[..end].to_string())
}

/// Render `aligned` content split by source lines or `\\` row separators.
/// `&` separates columns; all but the last column are right-aligned.
pub(super) fn render_aligned_block(lines: &[String]) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();

    for line in lines {
        // `\\` is a logical line break: supported both at the end of each physical line and for multiple formula rows on one line.
        for text in line.split("\\\\") {
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            rows.push(
                text.split('&')
                    .map(|c| render_math_single_line(c.trim()))
                    .collect(),
            );
        }
    }

    if rows.is_empty() {
        return String::new();
    }

    // Find the maximum column count
    let max_cols = rows.iter().map(|r| r.len()).max().unwrap_or(1);

    // With only one column, no alignment is needed
    if max_cols == 1 {
        return rows
            .iter()
            .map(|r| r[0].clone())
            .collect::<Vec<_>>()
            .join("\n");
    }

    // Aligned rendering: align by column width
    // For 2 columns: right-align the left column (to the separator), left-align the right column
    render_aligned_columns(&rows, max_cols)
}

/// Renders aligned Unicode text by column.
fn render_aligned_columns(rows: &[Vec<String>], max_cols: usize) -> String {
    // Compute the maximum width of each column
    let mut col_widths = vec![0usize; max_cols];
    for row in rows {
        for (j, cell) in row.iter().enumerate() {
            if j < max_cols {
                col_widths[j] = col_widths[j].max(display_width(cell));
            }
        }
    }

    // Render each row
    let mut out = Vec::new();
    for row in rows {
        let mut line = String::new();
        for (j, cell) in row.iter().enumerate() {
            if j > 0 {
                line.push_str("  "); // inter-column spacing
            }
            let w = display_width(cell);
            if j < max_cols - 1 {
                // Right-align the left column
                let pad = col_widths[j].saturating_sub(w);
                line.push_str(&" ".repeat(pad));
                line.push_str(cell);
            } else {
                // Left-align the last column
                line.push_str(cell);
                let _ = w; // suppress unused
            }
        }
        out.push(line);
    }

    out.join("\n")
}

/// Computes the terminal display width of a string (reusing the CJK-aware implementation in inline.rs).
fn display_width(s: &str) -> usize {
    super::super::inline::terminal_display_width(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_replace_text_command() {
        let input = "\\text{年}";
        let result = replace_text_command(input).unwrap();
        assert!(result.contains("年"), "got: {result}");
        assert!(!result.contains("\\text"), "got: {result}");
    }

    #[test]
    fn test_replace_boxed_inline() {
        let input = "\\boxed{3.37}";
        let result = replace_boxed_inline(input).unwrap();
        assert!(result.contains("⌈"), "got: {result}");
        assert!(result.contains("3.37"), "got: {result}");
        assert!(result.contains("⌉"), "got: {result}");
    }

    #[test]
    fn test_detect_begin_end_env() {
        assert_eq!(
            detect_begin_env("  \\begin{aligned}"),
            Some("aligned".into())
        );
        assert_eq!(detect_end_env("\\end{aligned}"), Some("aligned".into()));
        assert_eq!(detect_begin_env("plain text"), None);
        assert_eq!(detect_end_env("plain text"), None);
    }

    #[test]
    fn test_render_aligned_block() {
        let lines = vec![
            "NCF_0 = -8600".to_string(),
            "NCF_1 = -360".to_string(),
            "NCF_2 = 2345".to_string(),
        ];
        let result = render_aligned_block(&lines);
        assert!(result.contains("NCF"), "got: {result}");
        assert!(result.contains("-8600"), "got: {result}");
    }

    #[test]
    fn test_render_aligned_block_splits_logical_rows() {
        let lines = vec![r"x &= 1 \\ y &= 2".to_string()];
        let result = render_aligned_block(&lines);
        let rows = result.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), 2, "got: {result}");
        assert!(rows[0].contains("x"), "got: {result}");
        assert!(rows[1].contains("y"), "got: {result}");
    }
}
