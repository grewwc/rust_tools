use super::{exclude, output};
use colored::Colorize;
use regex::Regex;
use rust_tools::commonw::is_skip_dir;
use rust_tools::cw::concurrent_hash_map::ConcurrentHashMap;
use rust_tools::terminalw;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering},
    },
};
use tokio::sync::{Mutex, mpsc};

fn file_ends_with(abs: &str, filename: &str) -> bool {
    let abs = abs.replace('\\', "/");
    if let Some(idx) = abs.rfind(filename) {
        if idx == 0 || idx + filename.len() != abs.len() {
            return false;
        }
        return abs.as_bytes().get(idx.saturating_sub(1)).copied() == Some(b'/');
    }
    false
}

/// Whether a literal target names this entry: by full path, by file name, or
/// as a `/`-terminated path suffix. With `case_insensitive` the entry is
/// folded here and `targets` must already be lower-cased (see
/// `literal_targets_for`), so the walk never re-folds a target per entry.
fn name_matches(abs_str: &str, name: &str, targets: &[String], case_insensitive: bool) -> bool {
    if case_insensitive {
        let abs = abs_str.to_lowercase();
        let name = name.to_lowercase();
        return targets
            .iter()
            .any(|t| abs == *t || name == *t || file_ends_with(&abs, t));
    }
    targets
        .iter()
        .any(|t| abs_str == *t || name == *t || file_ends_with(abs_str, t))
}

/// Literal targets in the form `name_matches` compares against: folded once
/// up front when `-i` is set. Glob targets are compiled separately and are
/// left untouched.
fn literal_targets_for(opts: &super::cli::Options) -> Vec<String> {
    if opts.glob_mode || !opts.case_insensitive {
        return opts.targets.clone();
    }
    opts.targets.iter().map(|t| t.to_lowercase()).collect()
}

/// Compile the glob targets once for the whole walk. Each regex matches a
/// path at any depth, which is exactly what anchoring the target at every
/// ancestor directory would produce, without re-walking each subtree.
/// Every entry is tested, so a wildcard-free target also matches a directory.
fn compile_glob_targets(targets: &[String], case_insensitive: bool, verbose: bool) -> Vec<Regex> {
    let mut out = Vec::with_capacity(targets.len());
    for t in targets {
        match terminalw::glob_suffix_regex(t, case_insensitive) {
            Ok(re) => out.push(re),
            Err(e) => {
                if verbose {
                    eprintln!("{}", e.red());
                }
            }
        }
    }
    out
}

/// Glob regexes for the walk. Literal targets never go through a regex, so a
/// stray `[` in a non-glob target is not reported as a glob error.
fn glob_targets_for(opts: &super::cli::Options) -> Vec<Regex> {
    if !opts.glob_mode {
        return Vec::new();
    }
    compile_glob_targets(&opts.targets, opts.case_insensitive, opts.verbose)
}

/// Directory type from the listing itself; only a symlink needs a follow-up
/// `stat` so that descending into symlinked directories keeps working.
fn entry_is_dir(entry: &fs::DirEntry) -> bool {
    match entry.file_type() {
        Ok(ft) if !ft.is_symlink() => ft.is_dir(),
        _ => entry.path().is_dir(),
    }
}

/// Read one directory and return its matching entries plus the subdirectories
/// to descend into. Skip-listed directories (`.git`, `target`, ...) still
/// match as entries but are never descended into, and that decision is made
/// from the name alone so no `stat` is spent on them.
fn scan_dir_blocking(
    dir: &Path,
    targets: &[String],
    glob_mode: bool,
    glob_res: &[Regex],
    case_insensitive: bool,
) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return (Vec::new(), Vec::new());
    };
    let mut matches = Vec::new();
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let abs = entry.path();
        let abs_str = abs.to_string_lossy();
        let hit = if glob_mode {
            glob_res.iter().any(|re| re.is_match(&abs_str))
        } else {
            name_matches(&abs_str, &name, targets, case_insensitive)
        };
        if hit {
            matches.push(abs.clone());
        }
        if !is_skip_dir(&name) && entry_is_dir(&entry) {
            subdirs.push(abs);
        }
    }
    (matches, subdirs)
}

/// Expand the `-d` root pattern into the directories the walk starts from.
/// A literal path is used as-is; only a pattern with wildcards needs a walk,
/// and that walk prunes skip-listed directories so `.git` / `target` are
/// never entered just to expand the root.
fn root_dirs_from_pattern(root_pat: &str) -> std::collections::VecDeque<PathBuf> {
    let mut root_dirs: std::collections::VecDeque<PathBuf> = std::collections::VecDeque::new();
    if root_pat.contains(['*', '?', '[']) {
        for p in expand_root_pattern(root_pat) {
            root_dirs.push_back(p);
        }
    }
    if root_dirs.is_empty() {
        root_dirs.push_back(PathBuf::from(root_pat));
    }
    root_dirs
}

/// Walk from the literal directory prefix of a wildcard root pattern and
/// return every path matching it, without entering skip-listed directories.
/// Path strings are built the same way as `terminalw::glob_paths` so the
/// pattern sees the same `./`-prefixed form it always did. Skip-listed names
/// are dropped from the result too: a root is always descended into, which is
/// exactly what the list prevents. Pass such a directory literally to search it.
fn expand_root_pattern(root_pat: &str) -> Vec<PathBuf> {
    let pat = Path::new(".").join(root_pat).to_string_lossy().to_string();
    let Ok(re) = terminalw::glob_regex(&pat, false) else {
        return Vec::new();
    };
    let Some(i) = pat.find(['*', '?', '[']) else {
        return Vec::new();
    };
    let root = match pat[..i].rfind('/') {
        Some(pos) => Path::new(&pat[..=pos]),
        None => Path::new("."),
    };

    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if is_skip_dir(&name) {
                continue;
            }
            let p = entry.path();
            if re.is_match(&p.to_string_lossy()) {
                out.push(p.clone());
            }
            if entry_is_dir(&entry) {
                stack.push(p);
            }
        }
    }
    out
}

enum Msg {
    Dir(PathBuf),
    Stop,
}

fn enqueue_dir(tx: &mpsc::UnboundedSender<Msg>, inflight: &AtomicUsize, dir: PathBuf) {
    inflight.fetch_add(1, Ordering::SeqCst);
    let _ = tx.send(Msg::Dir(dir));
}

fn maybe_send_stop(tx: &mpsc::UnboundedSender<Msg>, stop_sent: &AtomicBool, worker_count: usize) {
    if stop_sent
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
    {
        for _ in 0..worker_count {
            let _ = tx.send(Msg::Stop);
        }
    }
}

pub async fn run_async(opts: &super::cli::Options) -> i64 {
    if opts.targets.iter().any(|t| Path::new(t).is_absolute()) {
        return run_absolute_targets(opts);
    }
    run_walk_async(opts).await
}

fn run_absolute_targets(opts: &super::cli::Options) -> i64 {
    let mut printed = 0_i64;
    for t in opts.targets.iter().filter(|t| Path::new(t).is_absolute()) {
        let abs = PathBuf::from(t);
        if opts.only_dir && !abs.is_dir() {
            continue;
        }
        if exclude::should_exclude(&abs.to_string_lossy(), &opts.excludes) {
            continue;
        }
        printed += 1;
        let match_base = abs
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let _ = output::print_match(
            &abs,
            &opts.wd,
            &match_base,
            opts.relative,
            opts.verbose,
            opts.print_md5,
        );
        return printed;
    }
    printed
}

fn process_match_blocking(
    m: PathBuf,
    opts: &super::cli::Options,
    count: &Arc<AtomicI64>,
    stop: &Arc<AtomicBool>,
    printed: &Arc<ConcurrentHashMap<PathBuf, ()>>,
) {
    if stop.load(Ordering::Relaxed) || output::PRINT_DISABLED.load(Ordering::Relaxed) {
        stop.store(true, Ordering::Relaxed);
        return;
    }

    let abs = fs::canonicalize(&m).unwrap_or(m);
    if opts.only_dir && !abs.is_dir() {
        return;
    }
    if exclude::should_exclude(&abs.to_string_lossy(), &opts.excludes) {
        return;
    }

    if printed.put_if_absent(abs.clone(), ()).is_some() {
        return;
    }

    let match_base = abs
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let cur = count.fetch_add(1, Ordering::SeqCst) + 1;
    if cur > opts.num_print {
        count.fetch_sub(1, Ordering::SeqCst);
        stop.store(true, Ordering::Relaxed);
        return;
    }

    if let Err(e) = output::print_match(
        &abs,
        &opts.wd,
        &match_base,
        opts.relative,
        opts.verbose,
        opts.print_md5,
    ) && opts.verbose
    {
        eprintln!("{}", e.red());
    }
}

async fn run_walk_async(opts: &super::cli::Options) -> i64 {
    let (tx, rx) = mpsc::unbounded_channel::<Msg>();
    let rx = Arc::new(Mutex::new(rx));

    let count = Arc::new(AtomicI64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let inflight = Arc::new(AtomicUsize::new(0));
    let stop_sent = Arc::new(AtomicBool::new(false));
    let printed = Arc::new(ConcurrentHashMap::<PathBuf, ()>::default());

    let worker_count = opts.thread_count.max(1);
    // Glob targets compile once here; every directory then matches only its
    // own entries instead of re-walking its whole subtree per target.
    let glob_res = Arc::new(glob_targets_for(opts));
    let literal_targets = Arc::new(literal_targets_for(opts));

    for root in root_dirs_from_pattern(&opts.root_pat) {
        enqueue_dir(&tx, &inflight, root);
    }

    let mut handles = Vec::new();
    for _ in 0..worker_count {
        let rx = Arc::clone(&rx);
        let tx = tx.clone();
        let opts = opts.clone();
        let count = Arc::clone(&count);
        let stop = Arc::clone(&stop);
        let inflight = Arc::clone(&inflight);
        let stop_sent = Arc::clone(&stop_sent);
        let printed = Arc::clone(&printed);
        let glob_res = Arc::clone(&glob_res);
        let literal_targets = Arc::clone(&literal_targets);

        handles.push(tokio::spawn(async move {
            loop {
                if output::PRINT_DISABLED.load(Ordering::Relaxed) {
                    stop.store(true, Ordering::Relaxed);
                }
                if stop.load(Ordering::Relaxed) {
                    maybe_send_stop(&tx, &stop_sent, worker_count);
                }

                let msg = {
                    let mut guard = rx.lock().await;
                    guard.recv().await
                };

                let Some(msg) = msg else {
                    return;
                };

                match msg {
                    Msg::Stop => return,
                    Msg::Dir(dir) => {
                        if count.load(Ordering::Relaxed) >= opts.num_print {
                            stop.store(true, Ordering::Relaxed);
                        }

                        if !stop.load(Ordering::Relaxed) {
                            let dir2 = dir.clone();
                            let opts2 = opts.clone();
                            let count2 = Arc::clone(&count);
                            let stop2 = Arc::clone(&stop);
                            let printed2 = Arc::clone(&printed);
                            let glob_res2 = Arc::clone(&glob_res);
                            let literal_targets2 = Arc::clone(&literal_targets);
                            let res = tokio::task::spawn_blocking(move || {
                                if stop2.load(Ordering::Relaxed) {
                                    return Vec::new();
                                }
                                let (matches, subdirs) = scan_dir_blocking(
                                    &dir2,
                                    &literal_targets2,
                                    opts2.glob_mode,
                                    &glob_res2,
                                    opts2.case_insensitive,
                                );
                                for m in matches {
                                    process_match_blocking(m, &opts2, &count2, &stop2, &printed2);
                                    if stop2.load(Ordering::Relaxed) {
                                        return Vec::new();
                                    }
                                }
                                if stop2.load(Ordering::Relaxed) {
                                    Vec::new()
                                } else {
                                    subdirs
                                }
                            })
                            .await;

                            if let Ok(subdirs) = res
                                && !stop.load(Ordering::Relaxed)
                            {
                                for d in subdirs {
                                    if stop.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    enqueue_dir(&tx, &inflight, d);
                                }
                            }
                        }

                        let remaining = inflight.fetch_sub(1, Ordering::SeqCst).saturating_sub(1);
                        if remaining == 0 {
                            maybe_send_stop(&tx, &stop_sent, worker_count);
                            return;
                        }
                    }
                }
            }
        }));
    }

    drop(tx);

    for h in handles {
        let _ = h.await;
    }

    count.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_file_ends_with() {
        assert!(file_ends_with("/a/b/c.txt", "c.txt"));
        assert!(!file_ends_with("/a/b/c.txt", "b"));
        assert!(!file_ends_with("/a/b/c.txt", "txt"));
    }

    /// Fresh temp directory with a unique name; tests create their own layout.
    fn temp_root(tag: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("rust_tools_ff_{tag}_{stamp}"));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn names(paths: &[PathBuf]) -> Vec<String> {
        let mut v = paths
            .iter()
            .map(|p| {
                p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string()
            })
            .collect::<Vec<_>>();
        v.sort();
        v
    }

    #[test]
    fn test_scan_dir_blocking_returns_existing_paths() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("rust_tools_ff_test_{}", stamp));
        let dir = root.join("src").join("bin");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ff.rs");
        std::fs::write(&file, "x").unwrap();

        let (matches, _) = scan_dir_blocking(&dir, &[String::from("ff.rs")], false, &[], false);
        assert!(!matches.is_empty());
        for p in matches {
            assert!(std::fs::metadata(&p).is_ok(), "path should exist: {:?}", p);
        }
    }

    #[test]
    fn test_scan_dir_blocking_prunes_skip_dirs_but_still_matches_them() {
        let root = temp_root("prune");
        for d in [".git/objects", ".svn", ".hg", "CVS", "target/debug", "src"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
            std::fs::write(root.join(d).join("f"), "x").unwrap();
        }

        // `.git` is still a matchable entry of its parent ...
        let (matches, subdirs) =
            scan_dir_blocking(&root, &[String::from(".git")], false, &[], false);
        assert_eq!(names(&matches), vec![".git"]);
        // ... but neither it nor any other skip-listed dir is descended into.
        assert_eq!(names(&subdirs), vec!["src"]);
    }

    #[test]
    fn test_scan_dir_blocking_glob_matches_only_own_entries() {
        let root = temp_root("glob");
        std::fs::create_dir_all(root.join("src/bin")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "x").unwrap();
        std::fs::write(root.join("src/bin/a.rs"), "x").unwrap();
        std::fs::write(root.join("src/notes.txt"), "x").unwrap();

        let res = compile_glob_targets(&[String::from("*.rs")], false, false);
        // A directory yields only its own entries; the subtree is not re-walked.
        let (matches, subdirs) = scan_dir_blocking(&root.join("src"), &[], true, &res, false);
        assert_eq!(names(&matches), vec!["lib.rs"]);
        assert_eq!(names(&subdirs), vec!["bin"]);
        let (matches, _) = scan_dir_blocking(&root.join("src/bin"), &[], true, &res, false);
        assert_eq!(names(&matches), vec!["a.rs"]);

        // A pattern with a separator only matches that exact tail.
        let res = compile_glob_targets(&[String::from("src/*.rs")], false, false);
        let (matches, _) = scan_dir_blocking(&root.join("src"), &[], true, &res, false);
        assert_eq!(names(&matches), vec!["lib.rs"]);

        // Case-insensitive folding is applied at compile time.
        let res = compile_glob_targets(&[String::from("*.RS")], true, false);
        let (matches, _) = scan_dir_blocking(&root.join("src"), &[], true, &res, false);
        assert_eq!(names(&matches), vec!["lib.rs"]);
    }

    /// Minimal options for the walk-level helpers; only the glob fields matter.
    fn test_opts(glob_mode: bool, targets: &[&str]) -> super::super::cli::Options {
        super::super::cli::Options {
            verbose: false,
            only_dir: false,
            print_md5: false,
            glob_mode,
            case_insensitive: false,
            relative: true,
            num_print: i64::MAX,
            thread_count: 1,
            wd: PathBuf::from("."),
            root_pat: ".".to_string(),
            targets: targets.iter().map(|s| s.to_string()).collect(),
            excludes: Vec::new(),
        }
    }

    #[test]
    fn test_glob_targets_for_skips_literal_mode() {
        // A literal target with an unclosed `[` is never compiled as a glob.
        let opts = test_opts(false, &["a[b"]);
        assert!(glob_targets_for(&opts).is_empty());
        // In glob mode the same target is compiled and dropped as invalid,
        // while a valid sibling survives.
        let opts = test_opts(true, &["a[b"]);
        assert!(glob_targets_for(&opts).is_empty());
        let opts = test_opts(true, &["*.rs", "a[b"]);
        assert_eq!(glob_targets_for(&opts).len(), 1);
    }

    #[test]
    fn test_scan_dir_blocking_glob_wildcard_free_matches_directory_entry() {
        let root = temp_root("globdir");
        std::fs::create_dir_all(root.join("src/bin")).unwrap();
        std::fs::write(root.join("src/bin/a.rs"), "x").unwrap();

        // A wildcard-free target matches the directory entry itself ...
        let res = compile_glob_targets(&[String::from("src")], false, false);
        let (matches, subdirs) = scan_dir_blocking(&root, &[], true, &res, false);
        assert_eq!(names(&matches), vec!["src"]);
        // ... and the walk still descends into it.
        assert_eq!(names(&subdirs), vec!["src"]);
        let res = compile_glob_targets(&[String::from("src/bin")], false, false);
        let (matches, _) = scan_dir_blocking(&root.join("src"), &[], true, &res, false);
        assert_eq!(names(&matches), vec!["bin"]);
    }

    #[test]
    fn test_scan_dir_blocking_glob_ancestor_with_newline() {
        let root = temp_root("newline");
        let odd = root.join("dir\nname");
        std::fs::create_dir_all(&odd).unwrap();
        std::fs::write(odd.join("lib.rs"), "x").unwrap();

        let res = compile_glob_targets(&[String::from("*.rs")], false, false);
        let (matches, _) = scan_dir_blocking(&odd, &[], true, &res, false);
        assert_eq!(names(&matches), vec!["lib.rs"]);
    }

    #[test]
    fn test_scan_dir_blocking_literal_case_insensitive() {
        let root = temp_root("cilit");
        std::fs::create_dir_all(root.join("SRC/bin")).unwrap();
        std::fs::write(root.join("SRC/bin/A.RS"), "x").unwrap();

        // Default literal matching is case-sensitive ...
        let targets = literal_targets_for(&test_opts(false, &["a.rs"]));
        let (matches, _) = scan_dir_blocking(&root.join("SRC/bin"), &targets, false, &[], false);
        assert!(matches.is_empty());
        // ... and `-i` folds both sides once, for names and path suffixes alike.
        let mut opts = test_opts(false, &["a.rs"]);
        opts.case_insensitive = true;
        let targets = literal_targets_for(&opts);
        let (matches, _) = scan_dir_blocking(&root.join("SRC/bin"), &targets, false, &[], true);
        assert_eq!(names(&matches), vec!["A.RS"]);
        let mut opts = test_opts(false, &["src/bin"]);
        opts.case_insensitive = true;
        let targets = literal_targets_for(&opts);
        let (matches, _) = scan_dir_blocking(&root.join("SRC"), &targets, false, &[], true);
        assert_eq!(names(&matches), vec!["bin"]);

        // Glob mode compiles its own regexes; literal targets stay untouched.
        let targets = literal_targets_for(&test_opts(true, &["A.RS"]));
        assert_eq!(targets, vec!["A.RS"]);
    }

    #[test]
    fn test_root_dirs_from_pattern_literal_is_used_as_is() {
        let root = temp_root("literal");
        std::fs::create_dir_all(root.join("keep")).unwrap();
        let keep = root.join("keep");
        let keep = keep.to_string_lossy().to_string();
        let got: Vec<PathBuf> = root_dirs_from_pattern(&keep).into();
        assert_eq!(got, vec![PathBuf::from(&keep)]);
        // A missing literal root is still handed to the walk as-is.
        let missing = root.join("missing");
        let missing = missing.to_string_lossy().to_string();
        let got: Vec<PathBuf> = root_dirs_from_pattern(&missing).into();
        assert_eq!(got, vec![PathBuf::from(&missing)]);
    }

    #[test]
    fn test_root_dirs_from_pattern_wildcard_prunes_skip_dirs() {
        let root = temp_root("wild");
        for d in ["keep", ".git", "target", "drop"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
            std::fs::write(root.join(d).join("x"), "x").unwrap();
        }
        std::fs::create_dir_all(root.join("keep/inner")).unwrap();
        std::fs::write(root.join(".git/inner"), "x").unwrap();

        let base = root.to_string_lossy().to_string();
        let got: Vec<PathBuf> = root_dirs_from_pattern(&format!("{base}/*")).into();
        assert_eq!(names(&got), vec!["drop", "keep"]);

        // A wildcard before the separator still walks from the literal prefix.
        let got: Vec<PathBuf> = root_dirs_from_pattern(&format!("{base}/*/x")).into();
        let mut got = got
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect::<Vec<_>>();
        got.sort();
        assert_eq!(
            got,
            vec![
                root.join("drop/x").to_string_lossy().to_string(),
                root.join("keep/x").to_string_lossy().to_string()
            ]
        );
    }

    #[test]
    fn test_dedup_by_canonical_path() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("rust_tools_ff_test_dedup_{}", stamp));
        let real_dir = root.join("real");
        let link_dir = root.join("link");
        std::fs::create_dir_all(&real_dir).unwrap();
        let file = real_dir.join("a.pdf");
        std::fs::write(&file, "x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();

        let opts = super::super::cli::Options {
            verbose: false,
            only_dir: false,
            print_md5: false,
            glob_mode: false,
            case_insensitive: false,
            relative: true,
            num_print: i64::MAX,
            thread_count: 1,
            wd: root.clone(),
            root_pat: root.to_string_lossy().to_string(),
            targets: vec!["a.pdf".to_string()],
            excludes: Vec::new(),
        };

        let count = Arc::new(AtomicI64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let printed = Arc::new(ConcurrentHashMap::<PathBuf, ()>::default());

        let m1 = real_dir.join("a.pdf");
        let m2 = link_dir.join("a.pdf");
        process_match_blocking(m1, &opts, &count, &stop, &printed);
        process_match_blocking(m2, &opts, &count, &stop, &printed);

        assert_eq!(count.load(Ordering::Relaxed), 1);
    }
}
