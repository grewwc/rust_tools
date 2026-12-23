// ---------------------------------------------------------------------------
// Shell segmentation (split chained commands on `&&` / `||` / `;` / `|` / `&` / `\n`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShellJoin {
    Start,
    And,
    Or,
    Sequence,
    Pipe,
    Background,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShellSegment {
    pub(crate) command: String,
    pub(crate) join: ShellJoin,
    pub(crate) has_redirection: bool,
}

fn ampersand_is_redirection_operator(bytes: &[u8], index: usize) -> bool {
    (index > 0 && matches!(bytes[index - 1], b'>' | b'<'))
        || (index + 1 < bytes.len() && bytes[index + 1] == b'>')
}

/// Split the command at unquoted `&&` / `||` / `;` / `|` / `&` / `\n` separators.
/// Quoted and escaped separators do not trigger a split. Heredoc bodies are
/// skipped regardless of delimiter quoting, so their contents do not become
/// command segments.
pub(crate) fn split_unquoted_command_segments(command: &str) -> Vec<ShellSegment> {
    let bytes = command.as_bytes();
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut current_join = ShellJoin::Start;
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut in_comment = false;
    let mut pending_heredocs: Vec<HereDocSpec> = Vec::new();
    let mut has_redirection = false;

    let push_current =
        |segments: &mut Vec<ShellSegment>, current: &mut String, join, has_redirection| {
            let command = std::mem::take(current).trim().to_string();
            if command.is_empty() {
                return false;
            }
            segments.push(ShellSegment {
                command,
                join,
                has_redirection,
            });
            true
        };

    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            current.push(b as char);
            escaped = false;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            current.push(b as char);
            i += 1;
            continue;
        }
        if in_double {
            current.push(b as char);
            // Escape chars inside double quotes are only valid for a few
            // characters; coarsely skipping the next byte here is enough
            if b == b'\\' && i + 1 < bytes.len() {
                current.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_comment {
            // Comments are not executed, so their bytes are dropped instead
            // of being carried into the segment: a quote inside a comment
            // must not leak into the segment's quote state. A
            // backslash-newline continues the comment onto the next line.
            if b == b'\\' && bytes.get(i + 1) == Some(&b'\n') {
                i += 2;
                continue;
            }
            if b != b'\n' {
                i += 1;
                continue;
            }
            // Fall through: the newline ends both the comment and the line.
            in_comment = false;
        }
        has_redirection |= matches!(b, b'<' | b'>');
        match b {
            b'\'' => {
                in_single = true;
                current.push('\'');
                i += 1;
            }
            b'"' => {
                in_double = true;
                current.push('"');
                i += 1;
            }
            b'\\' if i + 1 < bytes.len() => {
                current.push(b as char);
                current.push(bytes[i + 1] as char);
                i += 2;
            }
            b'<' if i + 1 < bytes.len() && bytes[i + 1] == b'<' => {
                if let Some((end, spec)) = parse_heredoc_at(command, i) {
                    current.push_str(&command[i..end]);
                    pending_heredocs.push(spec);
                    i = end;
                } else {
                    current.push('<');
                    i += 1;
                }
            }
            b'&' if ampersand_is_redirection_operator(bytes, i) => {
                has_redirection = true;
                current.push('&');
                i += 1;
            }
            b';' | b'|' | b'&' | b'\n' => {
                let (join, len) = match (b, bytes.get(i + 1)) {
                    (b'&', Some(b'&')) => (ShellJoin::And, 2),
                    (b'|', Some(b'|')) => (ShellJoin::Or, 2),
                    (b'|', _) => (ShellJoin::Pipe, 1),
                    (b'&', _) => (ShellJoin::Background, 1),
                    _ => (ShellJoin::Sequence, 1),
                };
                // Blank lines and comments between stages must not hide a pipe or background job.
                if push_current(&mut segments, &mut current, current_join, has_redirection)
                    || current_join == ShellJoin::Start
                    || join == ShellJoin::Background
                {
                    current_join = join;
                }
                has_redirection = false;
                i += len;
                if b == b'\n' && !pending_heredocs.is_empty() {
                    i = skip_heredoc_bodies(command, i, &pending_heredocs);
                    pending_heredocs.clear();
                }
            }
            // `#` starts a comment only at a word boundary; `foo#bar` is a
            // literal word and `\#` is already handled by the escape arm.
            b'#' if i == 0
                || matches!(
                    bytes[i - 1],
                    b' ' | b'\t' | b'\n' | b';' | b'|' | b'&' | b'('
                ) =>
            {
                in_comment = true;
                i += 1;
            }
            _ => {
                current.push(b as char);
                i += 1;
            }
        }
    }
    if !push_current(&mut segments, &mut current, current_join, has_redirection)
        && !segments.is_empty()
        && !matches!(current_join, ShellJoin::Start | ShellJoin::And)
    {
        segments.push(ShellSegment {
            command: String::new(),
            join: current_join,
            has_redirection: false,
        });
    }
    segments
}

pub(crate) fn split_unquoted_segments(command: &str) -> Vec<String> {
    split_unquoted_command_segments(command)
        .into_iter()
        .map(|segment| segment.command)
        .filter(|command| !command.is_empty())
        .collect()
}

// ---------------------------------------------------------------------------
// Heredoc parsing helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct HereDocSpec {
    delimiter: String,
    strip_tabs: bool,
    literal_body: bool,
}

pub(crate) fn parse_heredoc_at(command: &str, start: usize) -> Option<(usize, HereDocSpec)> {
    let bytes = command.as_bytes();
    if bytes.get(start) != Some(&b'<') || bytes.get(start + 1) != Some(&b'<') {
        return None;
    }

    let mut i = start + 2;
    let mut strip_tabs = false;
    if bytes.get(i) == Some(&b'-') {
        strip_tabs = true;
        i += 1;
    }
    while matches!(bytes.get(i), Some(b' ' | b'\t')) {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] == b'\n' {
        return None;
    }

    let mut delimiter = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut saw_any = false;
    let mut literal_body = false;

    while i < bytes.len() {
        let Some(ch) = command[i..].chars().next() else {
            break;
        };
        let next_i = i + ch.len_utf8();

        if escaped {
            delimiter.push(ch);
            saw_any = true;
            literal_body = true;
            escaped = false;
            i = next_i;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                delimiter.push(ch);
            }
            saw_any = true;
            literal_body = true;
            i = next_i;
            continue;
        }
        if in_double {
            match ch {
                '"' => {
                    in_double = false;
                }
                '\\' => {
                    escaped = true;
                }
                _ => delimiter.push(ch),
            }
            saw_any = true;
            literal_body = true;
            i = next_i;
            continue;
        }

        if ch.is_whitespace() || matches!(ch, ';' | '|' | '&' | '<' | '>' | '\n') {
            break;
        }
        match ch {
            '\'' => {
                in_single = true;
                saw_any = true;
                literal_body = true;
            }
            '"' => {
                in_double = true;
                saw_any = true;
                literal_body = true;
            }
            '\\' => {
                escaped = true;
                saw_any = true;
                literal_body = true;
            }
            _ => {
                delimiter.push(ch);
                saw_any = true;
            }
        }
        i = next_i;
    }

    if !saw_any || delimiter.is_empty() {
        return None;
    }
    Some((
        i,
        HereDocSpec {
            delimiter,
            strip_tabs,
            literal_body,
        },
    ))
}

pub(crate) fn matches_heredoc_terminator(line: &str, spec: &HereDocSpec) -> bool {
    let candidate = if spec.strip_tabs {
        line.trim_start_matches('\t')
    } else {
        line
    };
    candidate == spec.delimiter
}

fn skip_heredoc_bodies(command: &str, mut start: usize, pending: &[HereDocSpec]) -> usize {
    for spec in pending {
        while start < command.len() {
            let line_end = command[start..]
                .find('\n')
                .map(|offset| start + offset)
                .unwrap_or(command.len());
            let line = &command[start..line_end];
            let next_start = if line_end < command.len() {
                line_end + 1
            } else {
                line_end
            };
            start = next_start;
            if matches_heredoc_terminator(line, spec) {
                break;
            }
        }
    }
    start
}

fn validate_unquoted_heredoc_line(line: &str) -> Result<(), String> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' {
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'`' {
            return Err(
                "backtick command substitution is not allowed; pass a literal command instead"
                    .to_string(),
            );
        }
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            if i + 2 < bytes.len() && bytes[i + 2] == b'(' {
                i += 3;
                continue;
            }
            return Err(
                "command substitution `$(...)` is not allowed; pass a literal command instead"
                    .to_string(),
            );
        }
        i += 1;
    }
    Ok(())
}

pub(crate) fn validate_and_skip_heredoc_bodies(
    command: &str,
    mut start: usize,
    pending: &[HereDocSpec],
) -> Result<usize, String> {
    for spec in pending {
        while start < command.len() {
            let line_end = command[start..]
                .find('\n')
                .map(|offset| start + offset)
                .unwrap_or(command.len());
            let line = &command[start..line_end];
            let next_start = if line_end < command.len() {
                line_end + 1
            } else {
                line_end
            };
            start = next_start;
            if matches_heredoc_terminator(line, spec) {
                break;
            }
            if !spec.literal_body {
                validate_unquoted_heredoc_line(line)?;
            }
        }
    }
    Ok(start)
}

// ---------------------------------------------------------------------------
// Shell lexical analysis (used for per-segment validation)
// ---------------------------------------------------------------------------

/// One shell word after quote removal, carrying whether pathname/brace
/// expansion would act on it. `unquoted_glob` is true only for a metacharacter
/// that survived quoting and escaping, so a fully quoted literal glob stays
/// plain data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShellWord {
    pub(crate) text: String,
    pub(crate) unquoted_glob: bool,
}

pub(crate) fn tokenize_shell_words(command: &str) -> Vec<String> {
    tokenize_shell_words_with_provenance(command)
        .into_iter()
        .map(|word| word.text)
        .collect()
}

pub(crate) fn tokenize_shell_words_with_provenance(command: &str) -> Vec<ShellWord> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut token_started = false;
    let mut unquoted_glob = false;

    for ch in command.chars() {
        if escaped {
            current.push(ch);
            token_started = true;
            escaped = false;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            token_started = true;
            continue;
        }
        if in_double {
            match ch {
                '"' => in_double = false,
                '\\' => escaped = true,
                _ => current.push(ch),
            }
            token_started = true;
            continue;
        }

        if ch.is_whitespace() {
            if token_started {
                tokens.push(ShellWord {
                    text: std::mem::take(&mut current),
                    unquoted_glob,
                });
                token_started = false;
                unquoted_glob = false;
            }
            continue;
        }

        match ch {
            '\'' => {
                in_single = true;
                token_started = true;
            }
            '"' => {
                in_double = true;
                token_started = true;
            }
            '\\' => {
                escaped = true;
                token_started = true;
            }
            _ => {
                if matches!(ch, '*' | '?' | '[' | '{' | '}') {
                    unquoted_glob = true;
                }
                current.push(ch);
                token_started = true;
            }
        }
    }

    if escaped {
        current.push('\\');
    }
    if token_started {
        tokens.push(ShellWord {
            text: current,
            unquoted_glob,
        });
    }
    tokens
}

// ---------------------------------------------------------------------------
// Command index resolution (skip options and locate the program that will
// actually run)
// ---------------------------------------------------------------------------

pub(crate) fn is_env_assignment_word(token: &str) -> bool {
    let Some((name, _)) = token.split_once('=') else {
        return false;
    };
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first == '_' || first.is_ascii_alphabetic()) {
        return false;
    }
    chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

/// Leading shell reserved words that introduce or group a command without
/// being one: `if rm ...`, `then rm ...`, `while ! grep ...`, `{ rm ...; }`.
/// `for` is deliberately absent: its loop-variable list has dedicated
/// substitution-position rules that key on `for` being the program.
const COMMAND_PREFIX_KEYWORDS: &[&str] = &[
    "if", "then", "elif", "else", "while", "until", "do", "!", "{", "}",
];

fn is_command_prefix_keyword(token: &str) -> bool {
    COMMAND_PREFIX_KEYWORDS.contains(&token)
}

pub(crate) fn command_word_index(tokens: &[String], shell_context: bool) -> Option<usize> {
    let mut i = 0usize;
    let mut shell_like = shell_context;
    while i < tokens.len() {
        if is_command_prefix_keyword(&tokens[i]) {
            // A reserved word is shell syntax even when the segment itself has
            // no metacharacters, so words after it follow shell assignment
            // rules and the real program is the next non-keyword word.
            shell_like = true;
            i += 1;
            continue;
        }
        if shell_like && is_env_assignment_word(&tokens[i]) {
            i += 1;
            continue;
        }
        break;
    }
    (i < tokens.len()).then_some(i)
}

fn xargs_command_index(tokens: &[String]) -> Option<usize> {
    let mut i = 1usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" {
            return (i + 1 < tokens.len()).then_some(i + 1);
        }
        if !tok.starts_with('-') || tok == "-" {
            return Some(i);
        }
        let attached_value = tok.starts_with("--arg-file=")
            || tok.starts_with("--delimiter=")
            || tok.starts_with("--eof=")
            || tok.starts_with("--replace=")
            || tok.starts_with("--max-lines=")
            || tok.starts_with("--max-args=")
            || tok.starts_with("--max-procs=")
            || tok.starts_with("--max-chars=")
            || matches!(
                tok.chars().nth(1),
                Some('a' | 'd' | 'E' | 'e' | 'I' | 'i' | 'L' | 'l' | 'n' | 'P' | 's')
            ) && tok.len() > 2
                && !tok.starts_with("--");
        if attached_value {
            i += 1;
            continue;
        }
        let takes_value = matches!(
            tok,
            "-a" | "--arg-file"
                | "-d"
                | "--delimiter"
                | "-E"
                | "-e"
                | "--eof"
                | "-I"
                | "-i"
                | "--replace"
                | "-L"
                | "-l"
                | "--max-lines"
                | "-n"
                | "--max-args"
                | "-P"
                | "--max-procs"
                | "-s"
                | "--max-chars"
        );
        i += if takes_value { 2 } else { 1 };
    }
    None
}

#[derive(Default)]
pub(super) struct EnvOptions<'a> {
    pub(super) command_index: Option<usize>,
    pub(super) clears_environment: bool,
    pub(super) unset_variables: Vec<&'a str>,
    pub(super) split_string_index: Option<usize>,
}

fn is_native_env_assignment_word(token: &str) -> bool {
    // After option parsing ends, native env treats any word containing '=' as an assignment.
    token.contains('=')
}

fn env_long_option_name(name: &str) -> Option<&'static str> {
    const OPTIONS: &[&str] = &[
        "argv0",
        "ignore-environment",
        "null",
        "unset",
        "chdir",
        "split-string",
        "block-signal",
        "default-signal",
        "ignore-signal",
        "list-signal-handling",
        "debug",
        "help",
        "version",
    ];
    if let Some(option) = OPTIONS.iter().copied().find(|option| *option == name) {
        return Some(option);
    }
    let mut matches = OPTIONS
        .iter()
        .copied()
        .filter(|option| option.starts_with(name));
    let option = matches.next()?;
    matches.next().is_none().then_some(option)
}

/// Parse env options in their original case so wrapper resolution and policy
/// checks consume the same values and stop at the same command boundary.
pub(super) fn parse_env_options(raw_tokens: &[String]) -> EnvOptions<'_> {
    let mut options = EnvOptions::default();
    let mut i = 1usize;
    while let Some(token) = raw_tokens.get(i).map(String::as_str) {
        if token == "--" {
            i += 1;
            break;
        }
        if !token.starts_with('-') || token == "-" {
            break;
        }
        if let Some(long) = token.strip_prefix("--") {
            let (name, attached) = long
                .split_once('=')
                .map_or((long, None), |(name, value)| (name, Some(value)));
            match env_long_option_name(name) {
                Some("ignore-environment") => options.clears_environment = true,
                Some(name @ ("unset" | "chdir" | "argv0" | "split-string")) => {
                    if name == "split-string" {
                        options.split_string_index = Some(i);
                    }
                    let value = attached.or_else(|| raw_tokens.get(i + 1).map(String::as_str));
                    if name == "unset"
                        && let Some(value) = value
                    {
                        options.unset_variables.push(value);
                    }
                    if attached.is_none() {
                        i += 1;
                    }
                }
                // Signal lists are optional attached values; other flags and
                // unknown or ambiguous options never consume the next word.
                _ => {}
            }
        } else {
            let cluster = &token[1..];
            for (offset, option) in cluster.char_indices() {
                match option {
                    'i' => options.clears_environment = true,
                    'u' | 'P' | 'C' | 'c' | 'S' | 's' | 'a' => {
                        if matches!(option, 'S' | 's') {
                            options.split_string_index = Some(i);
                        }
                        // A value-taking option consumes the rest of its cluster
                        // or the next word; those bytes are never more options.
                        let attached = &cluster[offset + option.len_utf8()..];
                        let value = if attached.is_empty() {
                            i += 1;
                            raw_tokens.get(i).map(String::as_str)
                        } else {
                            Some(attached)
                        };
                        if option == 'u'
                            && let Some(value) = value
                        {
                            options.unset_variables.push(value);
                        }
                        break;
                    }
                    _ => {}
                }
            }
        }
        i += 1;
    }
    // Conservatively treat the legacy standalone dash before assignments as
    // clearing the environment, including after an explicit option terminator.
    if raw_tokens.get(i).is_some_and(|token| token == "-") {
        options.clears_environment = true;
        i += 1;
    }
    while raw_tokens
        .get(i)
        .is_some_and(|token| is_native_env_assignment_word(token))
    {
        i += 1;
    }
    options.command_index = (i < raw_tokens.len()).then_some(i);
    options
}

fn command_builtin_index(tokens: &[String]) -> Option<usize> {
    let mut i = 1usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" {
            return (i + 1 < tokens.len()).then_some(i + 1);
        }
        if !tok.starts_with('-') || tok == "-" {
            return Some(i);
        }
        if matches!(tok, "-p") {
            i += 1;
            continue;
        }
        if matches!(tok, "-v" | "-V") {
            return None;
        }
        i += 1;
    }
    None
}

fn exec_builtin_index(tokens: &[String]) -> Option<usize> {
    let mut i = 1usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" {
            return (i + 1 < tokens.len()).then_some(i + 1);
        }
        if !tok.starts_with('-') || tok == "-" {
            return Some(i);
        }
        if matches!(tok, "-a" | "-c" | "-l") {
            i += if tok == "-a" { 2 } else { 1 };
            continue;
        }
        i += 1;
    }
    None
}

fn first_non_option_index(
    tokens: &[String],
    start: usize,
    options_with_value: &[&str],
) -> Option<usize> {
    let mut i = start;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" {
            return (i + 1 < tokens.len()).then_some(i + 1);
        }
        if !tok.starts_with('-') || tok == "-" {
            return Some(i);
        }
        let takes_value = options_with_value.contains(&tok);
        i += if takes_value { 2 } else { 1 };
    }
    None
}

fn nice_command_index(tokens: &[String]) -> Option<usize> {
    let mut i = 1usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" {
            return (i + 1 < tokens.len()).then_some(i + 1);
        }
        if !tok.starts_with('-') || tok == "-" {
            return Some(i);
        }
        if tok == "-n" || tok == "--adjustment" {
            i += 2;
            continue;
        }
        if tok.starts_with("--adjustment=")
            || tok[1..]
                .chars()
                .all(|ch| ch == '+' || ch == '-' || ch.is_ascii_digit())
        {
            i += 1;
            continue;
        }
        i += 1;
    }
    None
}

fn time_command_index(tokens: &[String]) -> Option<usize> {
    let mut i = 1usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" {
            return (i + 1 < tokens.len()).then_some(i + 1);
        }
        if !tok.starts_with('-') || tok == "-" {
            return Some(i);
        }
        if matches!(tok, "-f" | "--format" | "-o" | "--output") {
            i += 2;
            continue;
        }
        if tok.starts_with("--format=") || tok.starts_with("--output=") {
            i += 1;
            continue;
        }
        i += 1;
    }
    None
}

fn timeout_command_index(tokens: &[String]) -> Option<usize> {
    let mut i = 1usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" {
            i += 1;
            break;
        }
        if !tok.starts_with('-') || tok == "-" {
            break;
        }
        if matches!(tok, "-k" | "--kill-after" | "-s" | "--signal") {
            i += 2;
            continue;
        }
        if tok.starts_with("--kill-after=") || tok.starts_with("--signal=") {
            i += 1;
            continue;
        }
        i += 1;
    }
    if i >= tokens.len() {
        return None;
    }
    let command_idx = i + 1;
    (command_idx < tokens.len()).then_some(command_idx)
}

pub(crate) fn indirect_command_index(
    program: &str,
    tokens: &[String],
    raw_tokens: &[String],
) -> Option<usize> {
    match program {
        "xargs" => xargs_command_index(tokens),
        "env" => parse_env_options(raw_tokens).command_index,
        "nohup" | "setsid" => first_non_option_index(tokens, 1, &[]),
        "nice" => nice_command_index(tokens),
        "time" => time_command_index(tokens),
        "timeout" => timeout_command_index(tokens),
        "stdbuf" => first_non_option_index(tokens, 1, &["-i", "-o", "-e"]),
        "command" => command_builtin_index(tokens),
        "exec" => exec_builtin_index(tokens),
        _ => None,
    }
}

pub(crate) fn effective_command_tokens(segment: &str) -> Vec<String> {
    let tokens = tokenize_shell_words(segment);
    // Leading env-assignment prefixes (`FOO=1 rm ...`) are shell syntax, so
    // `command_requires_shell` routes them through the shell path and this
    // resolver must skip the assignments exactly as the shell does.
    let shell_context = crate::cmd::run::command_requires_shell(segment);
    let Some(start) = command_word_index(&tokens, shell_context) else {
        return Vec::new();
    };
    let mut current = tokens[start..].to_vec();
    for _ in 0..4 {
        let Some(program) = current.first().and_then(|token| {
            std::path::Path::new(token)
                .file_name()
                .and_then(|name| name.to_str())
        }) else {
            break;
        };
        let lower = current
            .iter()
            .map(|token| token.to_ascii_lowercase())
            .collect::<Vec<_>>();
        let Some(index) = indirect_command_index(&program.to_ascii_lowercase(), &lower, &current)
        else {
            break;
        };
        current = current[index..].to_vec();
    }
    current
}

/// True when the wrapper chain of `segment` (peeled like
/// `effective_command_tokens`) contains `xargs`, directly or behind further
/// wrappers (`timeout 5 xargs kill 123`). `xargs` appends stdin items as
/// extra arguments at runtime, so the final command's argument set is never
/// fully visible on the command line; callers use this to fail closed for
/// commands whose runtime arguments cannot be audited.
pub(crate) fn effective_chain_uses_xargs(segment: &str) -> bool {
    let tokens = tokenize_shell_words(segment);
    let shell_context = crate::cmd::run::command_requires_shell(segment);
    let Some(start) = command_word_index(&tokens, shell_context) else {
        return false;
    };
    let mut current = tokens[start..].to_vec();
    for _ in 0..4 {
        let Some(program) = current.first().and_then(|token| {
            std::path::Path::new(token)
                .file_name()
                .and_then(|name| name.to_str())
        }) else {
            break;
        };
        if program.eq_ignore_ascii_case("xargs") {
            return true;
        }
        let lower = current
            .iter()
            .map(|token| token.to_ascii_lowercase())
            .collect::<Vec<_>>();
        let Some(index) = indirect_command_index(&program.to_ascii_lowercase(), &lower, &current)
        else {
            break;
        };
        current = current[index..].to_vec();
    }
    false
}
