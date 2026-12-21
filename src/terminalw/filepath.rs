use regex::Regex;
use std::path::Path;

fn build_case_insensitive_glob(pattern: &str) -> String {
    let mut out = String::new();
    for ch in pattern.chars() {
        if ch.is_ascii_alphabetic() {
            let lo = ch.to_ascii_lowercase();
            let up = ch.to_ascii_uppercase();
            out.push('[');
            out.push(lo);
            out.push(up);
            out.push(']');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Translate a glob pattern into an unanchored regex source string.
/// Supports `*` (any run of non-`/` chars), `?`, `[...]` character classes,
/// and `**` / `**/` (any run of chars, with the optional-directory form).
fn glob_regex_src(pattern: &str) -> String {
    let mut re = String::new();
    let mut it = pattern.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '*' => {
                if it.peek() == Some(&'*') {
                    it.next(); // consume the second *
                    if it.peek() == Some(&'/') {
                        it.next();
                        re.push_str("(.+/)?");
                    } else {
                        re.push_str(".*");
                    }
                } else {
                    re.push_str("[^/]*");
                }
            }
            '?' => re.push_str("[^/]"),
            '[' => {
                re.push('[');
                while let Some(cc) = it.next() {
                    re.push(cc);
                    if cc == ']' {
                        break;
                    }
                }
            }
            '.' | '+' | '^' | '$' | '{' | '}' | '(' | ')' | '|' | '\\' => {
                re.push('\\');
                re.push(c);
            }
            _ => re.push(c),
        }
    }
    re
}

fn glob_pattern(pattern: &str, case_insensitive: bool) -> String {
    if case_insensitive {
        build_case_insensitive_glob(pattern)
    } else {
        pattern.to_string()
    }
}

/// Compile a glob pattern into an anchored regex (`^...$`), optionally
/// folding ASCII letters of the pattern into case-insensitive classes.
pub fn glob_regex(pattern: &str, case_insensitive: bool) -> Result<Regex, String> {
    let src = glob_regex_src(&glob_pattern(pattern, case_insensitive));
    Regex::new(&format!("^{src}$")).map_err(|e| format!("invalid glob pattern: {e}"))
}

/// Compile a glob pattern so it matches a path at any depth: the pattern is
/// tested against every `/`-delimited suffix of the path (`^(?s:.+/)?...$`).
/// This is the union of anchoring the pattern at each ancestor directory.
///
/// Two consequences are intentional and relied upon by callers:
/// - The anchor may sit on any component boundary of the path, including
///   components above the directory a walk started from. A pattern whose
///   leading segments name those ancestors (`*/src` under root `x/src`)
///   therefore still matches; anchoring is not limited to visited directories.
/// - The test is a pure string match, so every entry is a candidate:
///   a wildcard-free pattern matches a directory entry as well as a file.
///
/// Only the ancestor prefix may cross newlines (`?s`); the pattern itself
/// keeps the default `.` semantics, as a literal path anchor always did.
pub fn glob_suffix_regex(pattern: &str, case_insensitive: bool) -> Result<Regex, String> {
    let src = glob_regex_src(&glob_pattern(pattern, case_insensitive));
    Regex::new(&format!("^(?s:.+/)?{src}$")).map_err(|e| format!("invalid glob pattern: {e}"))
}

/// Recursively walks `dir`, matching each entry's full path against `re`.
fn walk_and_match(dir: &Path, re: &Regex, out: &mut Vec<String>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{dir:?}: {e}"))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let s = path.to_string_lossy().to_string();
        // Match both files and directories (glob `*` often matches directory names)
        if re.is_match(&s) {
            out.push(s);
        }
        if path.is_dir() {
            walk_and_match(&path, re, out)?;
        }
    }
    Ok(())
}

pub fn glob_paths(pattern: &str, root_path: &str) -> Result<Vec<String>, String> {
    let p = Path::new(root_path).join(pattern);
    let pat = p.to_string_lossy().to_string();
    let re = glob_regex(&pat, false)?;
    // Use the directory prefix before the wildcard as the traversal root
    let root = match pat
        .char_indices()
        .find(|(_, c)| matches!(c, '*' | '?' | '['))
    {
        Some((i, _)) => match pat[..i].rfind('/') {
            Some(pos) => Path::new(&pat[..=pos]),
            None => Path::new("."),
        },
        None => Path::new(&pat),
    };
    let mut out = Vec::new();
    if root.is_file() {
        let s = root.to_string_lossy().to_string();
        if re.is_match(&s) {
            out.push(s);
        }
    } else {
        walk_and_match(root, &re, &mut out)?;
    }
    Ok(out)
}

pub fn glob_case_insensitive(pattern: &str, root_path: &str) -> Result<Vec<String>, String> {
    let ci = build_case_insensitive_glob(pattern);
    glob_paths(&ci, root_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_glob_regex_is_anchored() {
        let re = glob_regex("crates/*/src", false).unwrap();
        assert!(re.is_match("crates/a/src"));
        assert!(!re.is_match("x/crates/a/src"));
        assert!(!re.is_match("crates/a/src/bin"));
        assert!(!re.is_match("crates/a/SRC"));
    }

    #[test]
    fn test_glob_regex_case_insensitive() {
        let re = glob_regex("readme.md", true).unwrap();
        assert!(re.is_match("README.MD"));
        assert!(re.is_match("readme.md"));
        assert!(!re.is_match("readme.md.bak"));
    }

    #[test]
    fn test_glob_suffix_regex_matches_at_any_depth() {
        let re = glob_suffix_regex("*.rs", false).unwrap();
        assert!(re.is_match("lib.rs"));
        assert!(re.is_match("./lib.rs"));
        assert!(re.is_match("./src/bin/a.rs"));
        assert!(!re.is_match("./a.txt"));

        // A pattern with a separator only matches that exact tail.
        let re = glob_suffix_regex("src/*.rs", false).unwrap();
        assert!(re.is_match("src/lib.rs"));
        assert!(re.is_match("./x/src/lib.rs"));
        assert!(!re.is_match("src/bin/a.rs"));
    }

    #[test]
    fn test_glob_suffix_regex_case_insensitive() {
        let re = glob_suffix_regex("*.rs", true).unwrap();
        assert!(re.is_match("src/A.RS"));
        assert!(!re.is_match("src/a.rs.bak"));
    }

    #[test]
    fn test_glob_suffix_regex_double_star() {
        let re = glob_suffix_regex("**/HEAD", false).unwrap();
        assert!(re.is_match("HEAD"));
        assert!(re.is_match(".git/HEAD"));
        assert!(re.is_match("a/b/HEAD"));
    }

    #[test]
    fn test_glob_suffix_regex_ancestor_may_contain_newline() {
        // A literal directory anchor always matched newlines in the path;
        // the generated ancestor prefix must do the same.
        let re = glob_suffix_regex("*.rs", false).unwrap();
        assert!(re.is_match("a\nb/src/lib.rs"));
        assert!(re.is_match("./dir\nname/lib.rs"));
        assert!(re.is_match("a\nb.rs"));

        // The pattern part keeps default `.` semantics: `**` without a
        // trailing slash still stops at a newline, as it always did.
        let re = glob_suffix_regex("src/**.rs", false).unwrap();
        assert!(!re.is_match("src/a\nb.rs"));
        assert!(re.is_match("x\ny/src/ab.rs"));
    }

    #[test]
    fn test_glob_suffix_regex_anchors_above_walk_root() {
        // `x` is an ancestor of the walk root `x/src`; the pattern still
        // matches because anchoring is not limited to visited directories.
        let re = glob_suffix_regex("*/src", false).unwrap();
        assert!(re.is_match("./crates/x/src"));
        assert!(!re.is_match("./crates/x/lib.rs"));
        let re = glob_suffix_regex("x/src/main.rs", false).unwrap();
        assert!(re.is_match("./crates/x/src/main.rs"));
    }

    #[test]
    fn test_glob_suffix_regex_wildcard_free_matches_any_entry() {
        // Nothing here distinguishes files from directories: a wildcard-free
        // pattern is an exact-suffix test, so directory entries match too.
        let re = glob_suffix_regex("src", false).unwrap();
        assert!(re.is_match("./src"));
        assert!(re.is_match("./crates/x/src"));
        assert!(!re.is_match("./src/bin"));
        let re = glob_suffix_regex("src/bin", false).unwrap();
        assert!(re.is_match("./src/bin"));
        assert!(!re.is_match("./bin"));
    }
}
