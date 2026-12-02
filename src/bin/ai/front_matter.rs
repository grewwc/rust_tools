// =============================================================================
// Shared manifest front matter
// =============================================================================
// Skills and agents use a small, YAML-shaped front matter block. The full YAML
// specification is unnecessary here, but real-world skill packages commonly use
// literal (`|`) and folded (`>`) block scalars for long descriptions. Parsing
// those correctly is required for compatibility with the wider skill ecosystem.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Value {
    Scalar(String),
    List(Vec<String>),
}

impl Value {
    fn scalar(&self) -> Option<&str> {
        match self {
            Self::Scalar(value) => Some(value.as_str()),
            Self::List(_) => None,
        }
    }

    fn list(&self) -> Vec<String> {
        match self {
            Self::List(items) => items.clone(),
            Self::Scalar(value) => parse_inline_list(value),
        }
    }
}

pub(super) struct FrontMatter {
    fields: BTreeMap<String, Value>,
    pub(super) body: String,
}

impl FrontMatter {
    pub(super) fn scalar(&self, key: &str) -> Option<&str> {
        self.fields.get(key).and_then(Value::scalar)
    }

    pub(super) fn list(&self, key: &str) -> Vec<String> {
        self.fields.get(key).map(Value::list).unwrap_or_default()
    }
}

/// Splits a manifest into parsed front matter and its body. The caller owns the
/// error text so skill and agent diagnostics stay specific to their file type.
pub(super) fn parse(content: &str) -> Result<FrontMatter, String> {
    let normalized = content.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.lines().collect();
    let Some(first) = lines.first() else {
        return Err("empty file".to_string());
    };
    if first.trim() != "---" {
        return Err("missing front matter start".to_string());
    }
    let Some(end) = closing_delimiter(&lines) else {
        return Err("missing front matter end".to_string());
    };

    let fields = parse_fields(&lines[1..end]);
    let body = lines[end + 1..].join("\n");
    Ok(FrontMatter { fields, body })
}

/// Index of the line that closes the front matter. A block scalar may contain
/// an indented `---` line, so only a delimiter at column 0 is authoritative.
/// The first trimmed match is kept as a fallback because files closed by an
/// indented `---` were accepted before and must keep parsing the same way.
fn closing_delimiter(lines: &[&str]) -> Option<usize> {
    let mut indented = None;
    for (index, line) in lines.iter().enumerate().skip(1) {
        if line.trim_end() == "---" {
            return Some(index);
        }
        if indented.is_none() && line.trim() == "---" {
            indented = Some(index);
        }
    }
    indented
}

fn parse_fields(lines: &[&str]) -> BTreeMap<String, Value> {
    let mut fields = BTreeMap::new();
    let mut index = 0;

    while index < lines.len() {
        let raw = lines[index];
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            index += 1;
            continue;
        }

        let indent = leading_spaces(raw);
        let Some((key, rest)) = split_key(trimmed) else {
            index += 1;
            continue;
        };
        let key = key.trim();
        if key.is_empty() {
            index += 1;
            continue;
        }
        let rest = rest.trim();

        if rest.starts_with('|') || rest.starts_with('>') {
            let (value, next) = parse_block_scalar(lines, index + 1, indent, rest);
            fields.insert(key.to_string(), Value::Scalar(value));
            index = next;
            continue;
        }

        if rest.is_empty() {
            let (items, next) = parse_indented_list(lines, index + 1, indent);
            if items.is_empty() {
                index += 1;
            } else {
                fields.insert(key.to_string(), Value::List(items));
                index = next;
            }
            continue;
        }

        if rest.starts_with('[') {
            fields.insert(key.to_string(), Value::List(parse_inline_list(rest)));
        } else {
            fields.insert(key.to_string(), Value::Scalar(unquote(rest)));
        }
        index += 1;
    }

    fields
}

fn split_key(line: &str) -> Option<(&str, &str)> {
    let mut quote: Option<char> = None;
    for (index, ch) in line.char_indices() {
        match ch {
            '"' | '\'' if quote == Some(ch) => quote = None,
            '"' | '\'' if quote.is_none() => quote = Some(ch),
            ':' if quote.is_none() => return Some((&line[..index], &line[index + 1..])),
            _ => {}
        }
    }
    None
}

fn parse_indented_list(lines: &[&str], start: usize, parent_indent: usize) -> (Vec<String>, usize) {
    let mut items = Vec::new();
    let mut index = start;
    while index < lines.len() {
        let raw = lines[index];
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            index += 1;
            continue;
        }
        if leading_spaces(raw) <= parent_indent {
            break;
        }
        let Some(item) = trimmed.strip_prefix('-') else {
            break;
        };
        let item = unquote(item.trim());
        if !item.is_empty() {
            items.push(item);
        }
        index += 1;
    }
    (items, index)
}

fn parse_block_scalar(
    lines: &[&str],
    start: usize,
    parent_indent: usize,
    header: &str,
) -> (String, usize) {
    let style = header.chars().next().unwrap_or('|');
    let chomp = header.chars().nth(1).unwrap_or(' ');

    let mut block_indent = None;
    let mut probe = start;
    while probe < lines.len() {
        let line = lines[probe];
        if line.trim().is_empty() {
            probe += 1;
            continue;
        }
        let indent = leading_spaces(line);
        if indent <= parent_indent {
            return (String::new(), start);
        }
        block_indent = Some(indent);
        break;
    }
    let Some(block_indent) = block_indent else {
        return (String::new(), probe);
    };

    let mut collected = Vec::new();
    let mut index = start;
    while index < lines.len() {
        let line = lines[index];
        if line.trim().is_empty() {
            collected.push(String::new());
            index += 1;
            continue;
        }
        if leading_spaces(line) <= parent_indent {
            break;
        }
        let cut = leading_spaces(line).min(block_indent);
        collected.push(line.chars().skip(cut).collect());
        index += 1;
    }

    while collected.last().is_some_and(|line| line.trim().is_empty()) {
        collected.pop();
    }

    let mut text = if style == '>' {
        fold_lines(&collected)
    } else {
        collected.join("\n")
    };
    match chomp {
        '-' => text = text.trim_end().to_string(),
        '+' => {}
        _ => {
            text = text.trim_end().to_string();
            text.push('\n');
        }
    }
    (text, index)
}

fn fold_lines(lines: &[String]) -> String {
    let mut out = String::new();
    let mut previous_blank = false;
    for line in lines {
        if line.trim().is_empty() {
            out.push('\n');
            previous_blank = true;
            continue;
        }
        if !out.is_empty() && !previous_blank && !out.ends_with('\n') {
            out.push(' ');
        }
        out.push_str(line.trim_end());
        previous_blank = false;
    }
    out
}

fn parse_inline_list(value: &str) -> Vec<String> {
    let value = value.trim().trim_start_matches('[').trim_end_matches(']');
    let mut items = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;

    for ch in value.chars() {
        match ch {
            '"' | '\'' if quote == Some(ch) => {
                quote = None;
                current.push(ch);
            }
            '"' | '\'' if quote.is_none() => {
                quote = Some(ch);
                current.push(ch);
            }
            ',' if quote.is_none() => {
                let item = unquote(current.trim());
                if !item.is_empty() {
                    items.push(item);
                }
                current.clear();
            }
            _ => current.push(ch),
        }
    }

    let item = unquote(current.trim());
    if !item.is_empty() {
        items.push(item);
    }
    items
}

fn unquote(value: &str) -> String {
    let value = value.trim();
    if value.len() >= 2 {
        let first = value.chars().next().unwrap_or_default();
        let last = value.chars().last().unwrap_or_default();
        if (first == '"' && last == '"') || (first == '\'' && last == '\'') {
            return value[1..value.len() - 1].to_string();
        }
    }
    value.to_string()
}

fn leading_spaces(line: &str) -> usize {
    line.chars().take_while(|ch| *ch == ' ').count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_folded_description_and_lists() {
        let parsed = parse(
            r#"---
name: demo
description: >-
  First line
  second line.
tools:
  - read_file
  - write_file
tool_groups: [core, knowledge]
---
Body
"#,
        )
        .unwrap();

        assert_eq!(parsed.scalar("name"), Some("demo"));
        assert_eq!(
            parsed.scalar("description"),
            Some("First line second line.")
        );
        assert_eq!(parsed.list("tools"), vec!["read_file", "write_file"]);
        assert_eq!(parsed.list("tool_groups"), vec!["core", "knowledge"]);
        assert_eq!(parsed.body.trim(), "Body");
    }

    #[test]
    fn parses_literal_block_and_preserves_newlines() {
        let parsed = parse(
            r#"---
name: demo
system_prompt: |
  line one
  line two
---
"#,
        )
        .unwrap();

        assert_eq!(parsed.scalar("system_prompt"), Some("line one\nline two\n"));
    }

    #[test]
    fn inline_list_respects_quoted_commas() {
        assert_eq!(
            parse_inline_list("[\"a,b\", c]"),
            vec!["a,b".to_string(), "c".to_string()]
        );
    }

    #[test]
    fn indented_delimiter_inside_block_scalar_does_not_close_front_matter() {
        let literal =
            parse("---\nname: demo\ndescription: |\n  line one\n  ---\n  line three\n---\nBody\n")
                .unwrap();
        assert_eq!(literal.scalar("name"), Some("demo"));
        assert_eq!(
            literal.scalar("description"),
            Some("line one\n---\nline three\n")
        );
        assert_eq!(literal.body.trim(), "Body");

        let folded =
            parse("---\nname: demo\ndescription: >-\n  line one\n  ---\n  line three\n---\nBody\n")
                .unwrap();
        assert_eq!(
            folded.scalar("description"),
            Some("line one --- line three")
        );
        assert_eq!(folded.body.trim(), "Body");

        // The indented line may also be the first content line, which is what
        // fixes the block indent.
        let leading = parse("---\nname: demo\ndescription: |\n  ---\n  line two\n---\n").unwrap();
        assert_eq!(leading.scalar("description"), Some("---\nline two\n"));
    }

    #[test]
    fn indented_closing_delimiter_still_ends_legacy_front_matter() {
        let parsed = parse("---\nname: demo\n  ---\nBody\n").unwrap();
        assert_eq!(parsed.scalar("name"), Some("demo"));
        assert_eq!(parsed.body.trim(), "Body");
    }

    #[test]
    fn plain_front_matter_is_unchanged() {
        // Trailing whitespace on the delimiter, CRLF input, and an indented
        // opening line were all accepted before the column-0 preference.
        let parsed = parse("---\r\nname: demo\r\n---\r\nBody\r\n").unwrap();
        assert_eq!(parsed.scalar("name"), Some("demo"));
        assert_eq!(parsed.body.trim(), "Body");

        let parsed = parse("  ---\nname: demo\n---   \nBody\n").unwrap();
        assert_eq!(parsed.scalar("name"), Some("demo"));
        assert_eq!(parsed.body.trim(), "Body");

        assert_eq!(
            parse("---\nname: demo\nBody").err(),
            Some("missing front matter end".to_string())
        );
    }
}
