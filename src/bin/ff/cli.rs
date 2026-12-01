use super::exclude;
use rust_tools::{
    commonw::{configw, utils::expanduser},
    terminalw,
};
use std::{fs, path::PathBuf};

const ABS_CONFIG_KEY: &str = "ff.abs";

#[derive(Clone)]
pub struct Options {
    pub verbose: bool,
    pub only_dir: bool,
    pub print_md5: bool,
    pub glob_mode: bool,
    pub case_insensitive: bool,
    pub relative: bool,
    pub num_print: i64,
    pub thread_count: usize,
    pub wd: PathBuf,
    pub root_pat: String,
    pub targets: Vec<String>,
    pub excludes: Vec<regex::Regex>,
}

/// Every flag ff accepts. A flag with several spellings is registered once
/// and given aliases, so `-h` lists it on a single line and
/// `contains_flag_strict` resolves every spelling (`-g`, `-glob`, `--glob`).
pub fn build_parser() -> terminalw::Parser {
    let mut p = terminalw::new_parser(&[]);
    p.add_bool("h", false, "print this help");
    p.alias("help", "h");
    p.add_i64(
        "n",
        10,
        "max results to print; a bare -<N> such as -10 is shorthand",
    );
    p.add_bool("a", false, "print all matches (overrides -n)");
    p.add_string("d", ".", "root directory to search; may contain wildcards");
    p.add_bool(
        "g",
        false,
        "match targets as glob patterns at any depth instead of literal names",
    );
    p.alias("glob", "g");
    p.add_bool("i", false, "ignore case when matching targets");
    p.add_string(
        "ex",
        "",
        "exclude entries whose full path contains any of these glob patterns (comma or space separated)",
    );
    p.add_bool("dir", false, "only match directories");
    p.add_bool(
        "abs",
        false,
        "print absolute paths; relative is the default unless ff.abs=true is set in the config",
    );
    p.add_bool(
        "rel",
        false,
        "print paths relative to the working directory (wins over -abs)",
    );
    p.add_bool(
        "hash",
        false,
        "print a short content hash (first 16 bytes of SHA-256) for each file",
    );
    p.alias("md5", "hash");
    p.add_bool(
        "v",
        false,
        "verbose: show size and mtime, print errors, and a match summary",
    );
    p.add_int("p", 4, "number of worker threads");
    p
}

/// Integer flag value. The parser's own accessor panics on non-numeric input,
/// so a typo is reported as a usage error instead.
fn flag_i64(parser: &terminalw::Parser, flag: &str) -> Result<i64, String> {
    let raw = parser.flag_value_or_default(flag);
    raw.trim()
        .parse::<i64>()
        .map_err(|_| format!("-{flag} expects an integer, got {raw:?}"))
}

/// A positional that looks like an unregistered flag rather than a name.
fn unknown_flag_like(target: &str) -> bool {
    target.len() > 1 && target.starts_with('-') && !target[1..].bytes().all(|b| b.is_ascii_digit())
}

/// Parse `argv` without the program name. `Ok(None)` means help was printed
/// and nothing should run; `Err` is a usage error for the caller to report.
pub fn parse_args(argv: &[String]) -> Result<Option<Options>, String> {
    let mut parser = build_parser();
    parser.parse_argv(argv, &[]);

    if parser.is_empty() || parser.contains_flag_strict("h") {
        parser.print_defaults();
        return Ok(None);
    }

    let verbose = parser.contains_flag_strict("v");
    let only_dir = parser.contains_flag_strict("dir");
    let print_md5 = parser.contains_flag_strict("hash");
    let glob_mode = parser.contains_flag_strict("g");
    let case_insensitive = parser.contains_flag_strict("i");
    let thread_count = flag_i64(&parser, "p")?.max(1) as usize;

    // `-a` wins over any `-n`; otherwise a bare `-<N>` beats `-n N`.
    let num_print = if parser.contains_flag_strict("a") {
        i64::MAX
    } else {
        let n = if parser.num_args() == -1 {
            flag_i64(&parser, "n")?
        } else {
            parser.num_args() as i64
        };
        if n <= 0 {
            return Err(format!("-n expects a positive integer, got {n}"));
        }
        n
    };

    let cfg = configw::get_all_config();
    let default_abs = cfg.get(ABS_CONFIG_KEY, "") == "true";
    // `-rel` is the only way back to relative paths once `-abs` or the
    // `ff.abs` config asks for absolute ones, so it wins when both are given.
    let relative =
        parser.contains_flag_strict("rel") || !(parser.contains_flag_strict("abs") || default_abs);

    let wd = std::env::current_dir()
        .ok()
        .and_then(|p| fs::canonicalize(&p).ok())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    let root_pat = expanduser(parser.flag_value_or_default("d").trim()).to_string();
    let root_pat = if root_pat.trim().is_empty() {
        ".".to_string()
    } else {
        root_pat
    };

    let excludes = exclude::globs_to_regexes(parser.flag_value_or_default("ex").trim(), verbose);

    let targets = parser.positional_args(true);
    if targets.is_empty() {
        parser.print_defaults();
        return Ok(None);
    }
    // The terminal parser demotes an unregistered `-flag` to a positional
    // argument, so a typo would silently become a search target; say so.
    for t in &targets {
        if unknown_flag_like(t) {
            eprintln!("ff: unknown flag {t} is treated as a search target (see -h)");
        }
    }

    Ok(Some(Options {
        verbose,
        only_dir,
        print_md5,
        glob_mode,
        case_insensitive,
        relative,
        num_print,
        thread_count,
        wd,
        root_pat,
        targets,
        excludes,
    }))
}

pub fn parse_from_env() -> Result<Option<Options>, String> {
    let argv = std::env::args().skip(1).collect::<Vec<_>>();
    parse_args(&argv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Result<Option<Options>, String> {
        let argv = argv.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        parse_args(&argv)
    }

    #[test]
    fn test_parser_parses_flags_after_positional() {
        let argv = vec![
            "main.go".to_string(),
            "-d".to_string(),
            "SOME_ROOT_DIR".to_string(),
        ];
        let mut p = build_parser();
        p.parse_argv(&argv, &[]);
        assert_eq!(p.positional_args(true), vec!["main.go".to_string()]);
        assert_eq!(p.flag_value_or_default("d"), "SOME_ROOT_DIR");
    }

    #[test]
    fn test_every_help_spelling_prints_help() {
        let cases: &[&[&str]] = &[&["-h"], &["-help"], &["--help"], &["-h", "x"]];
        for argv in cases {
            assert!(parse(argv).unwrap().is_none(), "{argv:?}");
        }
        // No target at all is a help request too.
        assert!(parse(&["-d", "."]).unwrap().is_none());
    }

    #[test]
    fn test_aliases_resolve_to_one_flag() {
        let cases: &[&[&str]] = &[&["-g", "x"], &["-glob", "x"], &["--glob", "x"]];
        for argv in cases {
            assert!(parse(argv).unwrap().unwrap().glob_mode, "{argv:?}");
        }
        let cases: &[&[&str]] = &[&["-md5", "x"], &["-hash", "x"], &["--hash", "x"]];
        for argv in cases {
            assert!(parse(argv).unwrap().unwrap().print_md5, "{argv:?}");
        }
    }

    #[test]
    fn test_count_sources() {
        assert_eq!(parse(&["x"]).unwrap().unwrap().num_print, 10);
        assert_eq!(parse(&["-n", "3", "x"]).unwrap().unwrap().num_print, 3);
        assert_eq!(parse(&["-3", "x"]).unwrap().unwrap().num_print, 3);
        assert_eq!(
            parse(&["-a", "-n", "3", "x"]).unwrap().unwrap().num_print,
            i64::MAX
        );
    }

    #[test]
    fn test_invalid_numeric_flags_are_usage_errors() {
        assert!(parse(&["-n", "abc", "x"]).is_err());
        assert!(parse(&["-p", "x", "x"]).is_err());
        assert!(parse(&["-n", "0", "x"]).is_err());
        // `-a` overrides `-n`, so an unusable `-n` alongside it is not an error.
        assert!(parse(&["-a", "-n", "0", "x"]).unwrap().is_some());
        // `-p 0` still means a single worker.
        assert_eq!(parse(&["-p", "0", "x"]).unwrap().unwrap().thread_count, 1);
    }

    #[test]
    fn test_unknown_flag_stays_a_search_target() {
        // The terminal parser demotes an unregistered flag to a positional;
        // ff only warns about it, the target list is unchanged.
        let opts = parse(&["-foo", "x"]).unwrap().unwrap();
        assert_eq!(opts.targets, vec!["-foo", "x"]);
    }
}
