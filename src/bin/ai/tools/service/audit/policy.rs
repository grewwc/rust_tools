//! Data-driven authorization policy for command path arguments.
//!
//! One classification decides which path scope every validator applies:
//! read-only programs use the read tools' access policy, while mutating and
//! unknown programs keep the writable-root confinement. Program knowledge lives
//! in the tables below instead of per-command branches in the validators.

use std::path::Path;

use super::lexer::{
    effective_command_tokens, is_env_assignment_word, split_unquoted_command_segments,
    tokenize_shell_words,
};
use crate::ai::tools::storage::file_store;

/// Effect of one shell segment when it is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CommandCapability {
    ReadOnly,
    Mutating,
    /// The program is not covered by the tables; treat it like a writer.
    Unknown,
}

/// Path scope used by glob / search-root validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PathScope {
    Read,
    Write,
}

pub(crate) fn path_scope(capability: CommandCapability) -> PathScope {
    match capability {
        CommandCapability::ReadOnly => PathScope::Read,
        CommandCapability::Mutating | CommandCapability::Unknown => PathScope::Write,
    }
}

/// Whether a resolved command path argument is allowed in `scope`.
pub(crate) fn path_allowed_in_scope(path: &Path, scope: PathScope) -> bool {
    match scope {
        PathScope::Read => file_store::path_read_allowed(path),
        PathScope::Write => file_store::path_within_allowed_roots(path),
    }
}

/// Programs that only inspect state. Options that turn one of them into a
/// writer are handled by `program_options_are_mutating`.
const READ_ONLY_PROGRAMS: &[&str] = &[
    "ack",
    "ag",
    "awk",
    "basename",
    "cal",
    "cat",
    "cmp",
    "column",
    "comm",
    "cut",
    "date",
    "df",
    "diff",
    "dirname",
    "du",
    "echo",
    "egrep",
    "expr",
    "fgrep",
    "file",
    "find",
    "free",
    "git",
    "grep",
    "head",
    "hexdump",
    "hostname",
    "id",
    "jq",
    "ls",
    "md5sum",
    "netstat",
    "od",
    "pgrep",
    "printf",
    "ps",
    "pwd",
    "readlink",
    "realpath",
    "rg",
    "sed",
    "seq",
    "sha1sum",
    "sha256sum",
    "shasum",
    "sort",
    "ss",
    "stat",
    "strings",
    "tail",
    "test",
    "tr",
    "uname",
    "uniq",
    "uptime",
    "wc",
    "whoami",
    "xxd",
    "yq",
    "zcat",
    "zgrep",
];

/// Programs whose normal operation writes files or changes shell state.
const MUTATING_PROGRAMS: &[&str] = &[
    "alias", "cd", "chgrp", "chmod", "chown", "cp", "dd", "export", "install", "kill", "killall",
    "ln", "mkdir", "mkfifo", "mknod", "mv", "patch", "pkill", "popd", "pushd", "rm", "rmdir",
    "rsync", "scp", "set", "shopt", "shred", "source", "sponge", "tee", "touch", "truncate",
    "umask", "unalias", "unlink", "unset",
];

/// `git` subcommands whose only effect is reading repository state.
const READ_ONLY_GIT_SUBCOMMANDS: &[&str] = &[
    "blame",
    "cat-file",
    "describe",
    "diff",
    "for-each-ref",
    "grep",
    "help",
    "log",
    "ls-files",
    "ls-tree",
    "merge-base",
    "name-rev",
    "rev-list",
    "rev-parse",
    "shortlog",
    "show",
    "show-ref",
    "status",
    "version",
    "whatchanged",
];

/// Capability of one already-split shell segment.
pub(crate) fn segment_capability(segment: &str) -> CommandCapability {
    if segment_has_write_redirection(segment) {
        return CommandCapability::Mutating;
    }
    let tokens = tokenize_shell_words(segment);
    if tokens.is_empty() {
        return CommandCapability::ReadOnly;
    }
    // A segment made only of environment assignments runs no program and writes
    // no path. `command_word_index` strips assignment prefixes only when it is
    // told the command runs through a shell; a segment split out of a chain has
    // no shell marker of its own, so classify the all-assignment shape here
    // before the program lookup would read `NAME=value` as a program name.
    if tokens.iter().all(|token| is_env_assignment_word(token)) {
        return CommandCapability::ReadOnly;
    }
    let effective = effective_command_tokens(segment);
    let Some(program) = effective.first() else {
        // Environment assignments and redirection-only segments have no program.
        return CommandCapability::ReadOnly;
    };
    let program = program_basename(program);
    if program.is_empty() {
        return CommandCapability::ReadOnly;
    }
    if MUTATING_PROGRAMS.contains(&program.as_str()) {
        return CommandCapability::Mutating;
    }
    if program_options_are_mutating(&program, &effective) {
        return CommandCapability::Mutating;
    }
    if program == "git" {
        return match git_subcommand(&effective) {
            Some(subcommand) if READ_ONLY_GIT_SUBCOMMANDS.contains(&subcommand) => {
                CommandCapability::ReadOnly
            }
            _ => CommandCapability::Unknown,
        };
    }
    if READ_ONLY_PROGRAMS.contains(&program.as_str()) {
        CommandCapability::ReadOnly
    } else {
        CommandCapability::Unknown
    }
}

/// Capability of a complete (possibly chained) command.
pub(crate) fn command_capability(command: &str) -> CommandCapability {
    let mut capability = CommandCapability::ReadOnly;
    for segment in split_unquoted_command_segments(command) {
        match segment_capability(&segment.command) {
            CommandCapability::Mutating => return CommandCapability::Mutating,
            CommandCapability::Unknown => capability = CommandCapability::Unknown,
            CommandCapability::ReadOnly => {}
        }
    }
    capability
}

/// Whether every segment that ends before `offset` is read-only. The partial
/// segment containing the offset is included, so a mutating program named
/// before the substitution (for example `tee file "$(date)"`) is detected.
pub(crate) fn command_prefix_is_read_only(command: &str, offset: usize) -> bool {
    let end = offset.min(command.len());
    split_unquoted_command_segments(&command[..end])
        .iter()
        .all(|segment| segment_capability(&segment.command) == CommandCapability::ReadOnly)
}

/// Strip wrapper punctuation left by group splitting and compare by basename,
/// so `/usr/bin/ls`, `(ls`, and `{ls` all resolve to the same policy entry.
fn program_basename(program: &str) -> String {
    program
        .trim_matches(|ch| matches!(ch, '(' | '{' | ')' | '}'))
        .rsplit('/')
        .next()
        .unwrap_or(program)
        .to_ascii_lowercase()
}

/// Option forms that turn an otherwise read-only program into a writer.
fn program_options_are_mutating(program: &str, tokens: &[String]) -> bool {
    let args = tokens.get(1..).unwrap_or(&[]);
    match program {
        "date" => option_present(args, &["-s", "--set"]),
        "sed" => option_present(args, &["-i", "--in-place"]),
        "sort" => option_present(args, &["-o", "--output"]),
        // `find` otherwise only inspects the tree; these primaries delete,
        // delegate execution, or write report files through their arguments.
        // The predicate is deliberately coarse: callers only need "not a
        // reader", and the find validator separately ignores pattern values.
        "find" => has_mutating_find_primary(args),
        // Git's read-only subcommands still write through `--output` (and its
        // short `-O` form), regardless of where the option appears.
        "git" => option_present(args, &["-O", "--output"]),
        // `yq` edits the input file in place when `-i` / `--inplace` is given.
        "yq" => option_present(args, &["-i", "--inplace", "--in-place"]),
        // `gawk -i inplace` is the in-place extension; the separate token pair
        // is how the option is invoked.
        "awk" | "gawk" => has_awk_inplace(args),
        "uniq" => args.iter().filter(|arg| !arg.starts_with('-')).count() >= 2,
        "hostname" => args.iter().any(|arg| !arg.starts_with('-')),
        _ => false,
    }
}

fn has_mutating_find_primary(args: &[String]) -> bool {
    args.iter().any(|arg| {
        matches!(
            arg.as_str(),
            "-delete"
                | "-exec"
                | "-execdir"
                | "-ok"
                | "-okdir"
                | "-fprint"
                | "-fprint0"
                | "-fprintf"
                | "-fls"
        ) || arg.starts_with("-exec")
            || arg.starts_with("-ok")
    })
}

fn has_awk_inplace(args: &[String]) -> bool {
    args.windows(2)
        .any(|pair| pair[0] == "-i" && pair[1] == "inplace")
}

/// True when one of `names` appears, including attached short values
/// (`-ovalue`) and long `--name=value` forms.
fn option_present(args: &[String], names: &[&str]) -> bool {
    args.iter().any(|arg| {
        let arg = arg.as_str();
        names.iter().any(|name| {
            arg == *name
                || (!name.starts_with("--")
                    && name.len() == 2
                    && arg.len() > 2
                    && arg.starts_with(*name))
                || (name.starts_with("--")
                    && arg.starts_with(*name)
                    && arg.as_bytes().get(name.len()) == Some(&b'='))
        })
    })
}

/// Argument positions that carry a path a mutating program writes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum WriteTarget {
    /// One option value: `-o v`, `--output v`, `--output=v`, or an attached
    /// short value such as `-Ovalue`.
    OptionValue(&'static [&'static str]),
    /// Positional arguments left after skipping `value_options`. Unless one of
    /// `program_text_options` supplied the program text, the first positional
    /// is that text (sed/awk/yq expression), not a file.
    PositionalFiles {
        value_options: &'static [&'static str],
        program_text_options: &'static [&'static str],
    },
    /// The last positional once at least `min` positionals are present.
    LastPositional {
        min: usize,
        value_options: &'static [&'static str],
    },
    /// The leading positional search roots (find; `.` when omitted).
    SearchRoots,
}

/// Write destination selector for `program` with the given effective arguments.
/// The table is the single place that knows which argument carries a write
/// target; validators stay generic.
fn write_target_spec(program: &str, args: &[String]) -> Option<WriteTarget> {
    match program {
        "sed" if option_present(args, &["-i", "--in-place"]) => {
            Some(WriteTarget::PositionalFiles {
                value_options: &["-e", "--expression", "-f", "--file", "-l", "--line-length"],
                program_text_options: &["-e", "--expression", "-f", "--file"],
            })
        }
        "awk" | "gawk" if has_awk_inplace(args) => Some(WriteTarget::PositionalFiles {
            value_options: &[
                "-e",
                "--source",
                "-f",
                "--file",
                "-v",
                "--assign",
                "-F",
                "--field-separator",
                "-i",
            ],
            program_text_options: &["-e", "--source", "-f", "--file"],
        }),
        "yq" if option_present(args, &["-i", "--inplace", "--in-place"]) => {
            Some(WriteTarget::PositionalFiles {
                value_options: &["--from-file"],
                program_text_options: &["--from-file"],
            })
        }
        "sort" => Some(WriteTarget::OptionValue(&["-o", "--output"])),
        "git" => Some(WriteTarget::OptionValue(&["-O", "--output"])),
        "uniq" => Some(WriteTarget::LastPositional {
            min: 2,
            value_options: &[
                "-f",
                "--skip-fields",
                "-s",
                "--skip-chars",
                "-w",
                "--check-chars",
            ],
        }),
        "find" if has_mutating_find_primary(args) => Some(WriteTarget::SearchRoots),
        _ => None,
    }
}

/// Program token of `effective` after wrapper peeling, falling back to the
/// caller's program when the segment has no tokens.
pub(crate) fn effective_program_name(program: &str, effective: &[String]) -> String {
    effective.first().map_or_else(
        || program_basename(program),
        |token| program_basename(token),
    )
}

/// True when `program` designates write targets in this argument list.
pub(crate) fn has_write_targets(program: &str, effective: &[String]) -> bool {
    let program = effective_program_name(program, effective);
    write_target_spec(&program, effective.get(1..).unwrap_or(&[])).is_some()
}

/// Raw write-target arguments for `program`. Option tokens and option values
/// that are not file targets are skipped; no path resolution happens here.
pub(crate) fn write_targets(program: &str, effective: &[String]) -> Vec<String> {
    let program = effective_program_name(program, effective);
    let args = effective.get(1..).unwrap_or(&[]);
    match write_target_spec(&program, args) {
        Some(WriteTarget::OptionValue(names)) => option_value_targets(args, names),
        Some(WriteTarget::PositionalFiles {
            value_options,
            program_text_options,
        }) => {
            let mut positionals = positional_args(args, value_options);
            if !option_present(args, program_text_options) && !positionals.is_empty() {
                positionals.remove(0);
            }
            positionals
        }
        Some(WriteTarget::LastPositional { min, value_options }) => {
            let mut positionals = positional_args(args, value_options);
            if positionals.len() >= min {
                positionals.pop().into_iter().collect()
            } else {
                Vec::new()
            }
        }
        Some(WriteTarget::SearchRoots) => search_roots(args),
        None => Vec::new(),
    }
}

/// Non-option arguments, with the separate values of `value_options` skipped.
fn positional_args(args: &[String], value_options: &[&str]) -> Vec<String> {
    let mut positionals = Vec::new();
    let mut end_of_options = false;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if !end_of_options && value_options.contains(&arg) {
            i += 2;
            continue;
        }
        if !end_of_options && arg == "--" {
            end_of_options = true;
            i += 1;
            continue;
        }
        if !end_of_options && arg.starts_with('-') && arg != "-" {
            i += 1;
            continue;
        }
        positionals.push(args[i].clone());
        i += 1;
    }
    positionals
}

/// Values of `names`, in `-o v`, `--output v`, `--output=v`, and attached
/// short (`-Ovalue`) forms.
fn option_value_targets(args: &[String], names: &[&str]) -> Vec<String> {
    let mut targets = Vec::new();
    let mut end_of_options = false;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if end_of_options {
            i += 1;
            continue;
        }
        if arg == "--" {
            end_of_options = true;
            i += 1;
            continue;
        }
        if !arg.starts_with('-') || arg == "-" {
            i += 1;
            continue;
        }
        if names.contains(&arg) {
            if let Some(value) = args.get(i + 1) {
                targets.push(value.clone());
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some((name, value)) = arg.split_once('=') {
            if names.contains(&name) && !value.is_empty() {
                targets.push(value.to_string());
            }
            i += 1;
            continue;
        }
        if let Some(name) = names.iter().find(|name| {
            name.len() == 2 && !name.starts_with("--") && arg.len() > 2 && arg.starts_with(*name)
        }) {
            targets.push(arg[name.len()..].to_string());
        }
        i += 1;
    }
    targets
}

/// `find` search roots: leading positionals before the expression; no root
/// means the current directory.
fn search_roots(args: &[String]) -> Vec<String> {
    let mut roots = Vec::new();
    for arg in args {
        if arg.starts_with('-') || matches!(arg.as_str(), "(" | ")" | "!") {
            break;
        }
        roots.push(arg.clone());
    }
    if roots.is_empty() {
        roots.push(".".to_string());
    }
    roots
}

fn git_subcommand(tokens: &[String]) -> Option<&str> {
    let mut i = 1usize;
    while i < tokens.len() {
        let token = tokens[i].as_str();
        if matches!(
            token,
            "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace"
        ) {
            i += 2;
            continue;
        }
        if token.starts_with('-') {
            i += 1;
            continue;
        }
        return Some(token);
    }
    None
}

/// True when the segment redirects into a file (including `&>` and `>|`).
/// `2>&1`-style descriptor duplication and `<` input redirection do not write.
fn segment_has_write_redirection(segment: &str) -> bool {
    let bytes = segment.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    while i < bytes.len() {
        let byte = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if in_single {
            if byte == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if byte == b'\\' {
            escaped = true;
            i += 1;
            continue;
        }
        if in_double {
            if byte == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match byte {
            b'\'' => {
                in_single = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                i += 1;
            }
            b'<' if bytes.get(i + 1) == Some(&b'>') => return true,
            b'&' if bytes.get(i + 1) == Some(&b'>') => return true,
            b'>' if bytes.get(i + 1) == Some(&b'&') => {
                let descriptor_duplication = bytes
                    .get(i + 2)
                    .is_some_and(|next| next.is_ascii_digit() || *next == b'-');
                if !descriptor_duplication {
                    return true;
                }
                i += 3;
            }
            b'>' => return true,
            _ => i += 1,
        }
    }
    false
}
