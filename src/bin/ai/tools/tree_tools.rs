use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::ai::tools::common::{ToolRegistration, ToolSpec};
use crate::ai::tools::storage::text_utils::{
    glob_match_simple, truncate_tool_output as truncate_output,
};

const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    "venv",
    ".tox",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "vendor",
    ".mypy_cache",
    ".pytest_cache",
    ".cargo",
];

const MAX_ENTRIES: usize = 2000;
const MAX_OUTPUT_CHARS: usize = 32_000;

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "tree",
        description: "",

        execute: execute_tree,
    }
});

pub(crate) fn execute_tree(args: &Value) -> Result<String, String> {
    execute_tree_with_reader(args, |dir| fs::read_dir(dir))
}

fn execute_tree_with_reader<I>(
    args: &Value,
    read_dir: impl Fn(&Path) -> io::Result<I>,
) -> Result<String, String>
where
    I: Iterator<Item = io::Result<fs::DirEntry>>,
{
    let path = args["path"].as_str().unwrap_or(".");
    let options = TreeOptions {
        max_depth: args["max_depth"].as_u64().unwrap_or(3).min(6) as usize,
        show_hidden: args["show_hidden"].as_bool().unwrap_or(false),
        dirs_only: args["dirs_only"].as_bool().unwrap_or(false),
        glob_matcher: args["file_pattern"].as_str().map(GlobFilter::new),
    };

    let cwd = crate::ai::driver::runtime_ctx::effective_cwd()
        .map_err(|e| format!("Failed to get cwd: {}", e))?;
    let root = {
        let p = PathBuf::from(path);
        if p.is_absolute() { p } else { cwd.join(p) }
    };

    if !root.exists() {
        return Err(format!("Path not found: {}", root.display()));
    }
    if !root.is_dir() {
        return Err(format!("Not a directory: {}", root.display()));
    }

    let mut output = String::new();
    let display_root = root
        .strip_prefix(&cwd)
        .unwrap_or(&root)
        .to_string_lossy()
        .to_string();
    let display_root = if display_root.is_empty() {
        ".".to_string()
    } else {
        display_root
    };
    output.push_str(&display_root);
    output.push('\n');

    let mut stats = TreeStats::default();
    build_tree(&root, "", 0, &options, &read_dir, &mut output, &mut stats)?;

    output.push('\n');
    if options.dirs_only {
        output.push_str(&format!("{} directories", stats.dir_count));
    } else {
        output.push_str(&format!(
            "{} directories, {} files",
            stats.dir_count, stats.file_count
        ));
    }
    if stats.truncated {
        output.push_str(" (truncated, too many entries)");
    }
    if stats.incomplete {
        // Keep the warning in the retained prefix when the tree is truncated.
        output.insert_str(
            0,
            "[incomplete: some directories or entries could not be listed; counts are partial]\n",
        );
    }

    Ok(truncate_output(&output, MAX_OUTPUT_CHARS))
}

struct TreeOptions {
    max_depth: usize,
    show_hidden: bool,
    dirs_only: bool,
    glob_matcher: Option<GlobFilter>,
}

#[derive(Default)]
struct TreeStats {
    dir_count: usize,
    file_count: usize,
    total_entries: usize,
    truncated: bool,
    incomplete: bool,
}

fn build_tree<I>(
    dir: &Path,
    prefix: &str,
    depth: usize,
    options: &TreeOptions,
    read_dir: &impl Fn(&Path) -> io::Result<I>,
    output: &mut String,
    stats: &mut TreeStats,
) -> Result<(), String>
where
    I: Iterator<Item = io::Result<fs::DirEntry>>,
{
    if depth >= options.max_depth || stats.total_entries >= MAX_ENTRIES {
        if stats.total_entries >= MAX_ENTRIES {
            stats.truncated = true;
        }
        return Ok(());
    }

    let mut listing_error = |error| {
        if depth == 0 {
            return Err(format!(
                "Failed to list directory {}: {error}",
                dir.display()
            ));
        }
        stats.incomplete = true;
        Ok(())
    };
    let listing = match read_dir(dir) {
        Ok(listing) => listing,
        Err(error) => return listing_error(error),
    };
    let mut entries = Vec::new();
    for entry in listing {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                listing_error(error)?;
                continue;
            }
        };
        let name = entry.file_name().to_string_lossy().to_string();
        let path = entry.path();
        let is_dir = path.is_dir();

        if !options.show_hidden && name.starts_with('.') {
            continue;
        }
        if is_dir && SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }
        if options.dirs_only && !is_dir {
            continue;
        }
        if !is_dir
            && let Some(matcher) = &options.glob_matcher
            && !matcher.matches(&name)
        {
            continue;
        }

        entries.push(DirEntry { name, is_dir, path });
    }

    entries.sort_by(|a, b| match (a.is_dir, b.is_dir) {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        _ => a.name.to_lowercase().cmp(&b.name.to_lowercase()),
    });

    let count = entries.len();

    for (i, entry) in entries.iter().enumerate() {
        if stats.total_entries >= MAX_ENTRIES {
            stats.truncated = true;
            break;
        }
        stats.total_entries += 1;

        let is_last = i == count - 1;
        let connector = if is_last { "└── " } else { "├── " };
        let child_prefix = if is_last { "    " } else { "│   " };

        if entry.is_dir {
            stats.dir_count += 1;
            output.push_str(&format!("{}{}{}/\n", prefix, connector, entry.name));
            build_tree(
                &entry.path,
                &format!("{}{}", prefix, child_prefix),
                depth + 1,
                options,
                read_dir,
                output,
                stats,
            )?;
        } else {
            stats.file_count += 1;
            output.push_str(&format!("{}{}{}\n", prefix, connector, entry.name));
        }
    }
    Ok(())
}

struct DirEntry {
    name: String,
    is_dir: bool,
    path: PathBuf,
}

struct GlobFilter {
    patterns: Vec<String>,
}

impl GlobFilter {
    fn new(pattern: &str) -> Self {
        Self {
            patterns: pattern
                .split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect(),
        }
    }

    fn matches(&self, file_name: &str) -> bool {
        if self.patterns.is_empty() {
            return true;
        }
        for pat in &self.patterns {
            if glob_match_simple(pat, file_name) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_dir(name: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("ai_tree_test_{}_{}", name, uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).expect("failed to create temp dir");
        path
    }

    #[test]
    fn test_tree_basic_structure() {
        let dir = make_temp_dir("basic");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("tests")).unwrap();
        fs::write(dir.join("Cargo.toml"), "").unwrap();
        fs::write(dir.join("src/main.rs"), "").unwrap();
        fs::write(dir.join("src/lib.rs"), "").unwrap();
        fs::write(dir.join("tests/test1.rs"), "").unwrap();

        let args = serde_json::json!({
            "path": dir.to_string_lossy().to_string()
        });
        let result = execute_tree(&args);
        assert!(result.is_ok(), "tree failed: {:?}", result);
        let output = result.unwrap();
        assert!(output.contains("src/"), "should show src dir");
        assert!(output.contains("main.rs"), "should show main.rs");
        assert!(output.contains("Cargo.toml"), "should show Cargo.toml");
        assert!(output.contains("2 directories"), "should count 2 dirs");
        assert!(output.contains("4 files"), "should count 4 files");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tree_reports_root_listing_errors() {
        let dir = make_temp_dir("root_error");
        let args = serde_json::json!({"path": dir});
        let results = [true, false].map(|fail_to_open| {
            execute_tree_with_reader(&args, |path| {
                assert_eq!(path, dir);
                let error = io::Error::new(io::ErrorKind::PermissionDenied, "listing denied");
                if fail_to_open {
                    Err(error)
                } else {
                    Ok(std::iter::once(Err(error)))
                }
            })
        });
        let no_listing = execute_tree_with_reader(
            &serde_json::json!({"path": dir, "max_depth": 0}),
            |_| -> io::Result<fs::ReadDir> { panic!("max_depth=0 must not attempt a listing") },
        );
        fs::remove_dir_all(&dir).unwrap();

        for result in results {
            let error = result.unwrap_err();
            assert!(error.contains(&dir.display().to_string()), "{error}");
            assert!(error.contains("listing denied"), "{error}");
        }
        assert!(no_listing.unwrap().ends_with("0 directories, 0 files"));
    }

    #[test]
    fn test_tree_reports_subtree_listing_errors_even_when_output_is_truncated() {
        let dir = make_temp_dir("subtree_error");
        let partial = dir.join("partial");
        let readable = dir.join("readable");
        fs::create_dir(&partial).unwrap();
        fs::create_dir(&readable).unwrap();
        fs::write(partial.join("partial-child.txt"), "").unwrap();
        fs::write(readable.join("readable-child.txt"), "").unwrap();
        let padding = "x".repeat(200);
        for i in 0..=MAX_OUTPUT_CHARS / padding.len() {
            fs::write(dir.join(format!("{padding}{i}")), "").unwrap();
        }

        let args = serde_json::json!({"path": dir});
        let outputs = [true, false].map(|fail_to_open| {
            execute_tree_with_reader(&args, |path| {
                if path == partial && fail_to_open {
                    return Err(io::ErrorKind::PermissionDenied.into());
                }
                let mut entries: Vec<_> = fs::read_dir(path)?.collect();
                if path == partial {
                    entries.insert(0, Err(io::ErrorKind::PermissionDenied.into()));
                }
                Ok(entries.into_iter())
            })
        });
        fs::remove_dir_all(&dir).unwrap();

        for (fail_to_open, output) in [true, false].into_iter().zip(outputs) {
            let output = output.unwrap();
            assert!(output.starts_with("[incomplete:"));
            assert!(output.ends_with("\n... (output truncated)"));
            assert!(output.contains("partial/"));
            assert!(output.contains("readable-child.txt"));
            assert_eq!(output.contains("partial-child.txt"), !fail_to_open);
        }
    }

    #[test]
    fn test_tree_dirs_only() {
        let dir = make_temp_dir("dirsonly");
        fs::create_dir_all(dir.join("src/models")).unwrap();
        fs::create_dir_all(dir.join("tests")).unwrap();
        fs::write(dir.join("README.md"), "").unwrap();
        fs::write(dir.join("src/main.rs"), "").unwrap();

        let args = serde_json::json!({
            "path": dir.to_string_lossy().to_string(),
            "dirs_only": true
        });
        let result = execute_tree(&args);
        assert!(result.is_ok());
        let output = result.unwrap();
        assert!(output.contains("src/"), "should show src");
        assert!(output.contains("models/"), "should show models");
        assert!(!output.contains("README.md"), "should not show files");
        assert!(!output.contains("main.rs"), "should not show files");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tree_skips_hidden_and_gitignore_dirs() {
        let dir = make_temp_dir("skip");
        fs::create_dir_all(dir.join(".git/objects")).unwrap();
        fs::create_dir_all(dir.join("node_modules/pkg")).unwrap();
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/app.ts"), "").unwrap();
        fs::write(dir.join(".hidden"), "").unwrap();

        let args = serde_json::json!({
            "path": dir.to_string_lossy().to_string()
        });
        let result = execute_tree(&args);
        assert!(result.is_ok());
        let output = result.unwrap();
        assert!(output.contains("src/"), "should show src");
        assert!(!output.contains(".git"), "should skip .git");
        assert!(!output.contains("node_modules"), "should skip node_modules");
        assert!(!output.contains(".hidden"), "should skip hidden files");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tree_max_depth() {
        let dir = make_temp_dir("depth");
        fs::create_dir_all(dir.join("a/b/c/d/e")).unwrap();
        fs::write(dir.join("a/b/c/d/e/deep.txt"), "").unwrap();

        let args = serde_json::json!({
            "path": dir.to_string_lossy().to_string(),
            "max_depth": 2
        });
        let result = execute_tree(&args);
        assert!(result.is_ok());
        let output = result.unwrap();
        assert!(output.contains("a/"), "depth 0 dir");
        assert!(output.contains("b/"), "depth 1 dir");
        assert!(!output.contains("c/"), "depth 2 should not recurse further");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tree_file_pattern_filter() {
        let dir = make_temp_dir("filefilter");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/main.rs"), "").unwrap();
        fs::write(dir.join("src/style.css"), "").unwrap();
        fs::write(dir.join("src/readme.md"), "").unwrap();

        let args = serde_json::json!({
            "path": dir.to_string_lossy().to_string(),
            "file_pattern": "*.rs"
        });
        let result = execute_tree(&args);
        assert!(result.is_ok());
        let output = result.unwrap();
        assert!(output.contains("main.rs"), "should show .rs files");
        assert!(!output.contains("style.css"), "should skip .css");
        assert!(!output.contains("readme.md"), "should skip .md");
        assert!(output.contains("src/"), "dirs always shown");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tree_literal_file_pattern_matches_exactly() {
        let dir = make_temp_dir("literal_filefilter");
        fs::write(dir.join("main.rs"), "").unwrap();
        fs::write(dir.join("domain.rs"), "").unwrap();

        let args = serde_json::json!({
            "path": dir.to_string_lossy().to_string(),
            "file_pattern": "main.rs"
        });
        let output = execute_tree(&args).unwrap();
        assert!(output.contains("main.rs"));
        assert!(!output.contains("domain.rs"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tree_question_mark_matches_one_character() {
        assert!(glob_match_simple("file?.rs", "file1.rs"));
        assert!(!glob_match_simple("file?.rs", "file.rs"));
        assert!(!glob_match_simple("file?.rs", "file10.rs"));
    }

    #[test]
    fn test_tree_truncate_output_counts_characters() {
        let content = "你".repeat(MAX_OUTPUT_CHARS);
        assert_eq!(truncate_output(&content, MAX_OUTPUT_CHARS), content);

        let over_budget = format!("{content}界");
        let truncated = truncate_output(&over_budget, MAX_OUTPUT_CHARS);
        assert_eq!(
            truncated.strip_suffix("\n... (output truncated)"),
            Some(content.as_str())
        );
    }
}
