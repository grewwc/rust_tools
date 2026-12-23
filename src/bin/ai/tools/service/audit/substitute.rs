use super::lexer::{
    HereDocSpec, effective_command_tokens, matches_heredoc_terminator, parse_heredoc_at,
    validate_and_skip_heredoc_bodies,
};
use super::policy::{CommandCapability, command_capability};
use super::validate_execute_command;
pub(crate) use crate::ai::path_utils::normalize_lexical as normalize_path;

// ---------------------------------------------------------------------------
// Shell injection-surface checks
// ---------------------------------------------------------------------------

/// Whether `(` immediately follows an escaped `$` (`\$(`). Once `\$` escapes the
/// `$` as a literal, `$(...)` no longer forms command substitution; the leftover
/// `(` only triggers a syntax error in bash (no subshell executes), so it is not
/// treated as an injection surface. Detection: the char before `(` is `$`, and
/// the run of backslashes directly before that `$` is odd (odd ⇒ `$` is escaped).
fn paren_follows_escaped_dollar(bytes: &[u8], i: usize) -> bool {
    // bytes[i] == b'('; the previous char must be `$`.
    if i < 2 || bytes[i - 1] != b'$' {
        return false;
    }
    let mut k = i - 2;
    let mut backslashes = 0u32;
    loop {
        match bytes.get(k) {
            Some(&b'\\') => {
                backslashes += 1;
                if k == 0 {
                    break;
                }
                k -= 1;
            }
            _ => break,
        }
    }
    backslashes % 2 == 1
}

/// Find the closing bracket pairing the left bracket at `open_idx` in the shell
/// structure. Brackets inside quotes or after backslash escapes are treated as
/// literals.
fn find_matching_shell_paren(command: &str, open_idx: usize) -> Option<usize> {
    let bytes = command.as_bytes();
    if bytes.get(open_idx) != Some(&b'(') {
        return None;
    }

    let mut depth = 1_u32;
    let mut i = open_idx + 1;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' && !in_single {
            escaped = true;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_backtick {
            if b == b'`' {
                in_backtick = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'`' => in_backtick = true,
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Whether the `{` at `open_idx` is a standalone shell word that opens a
/// command group. `${VAR}`, brace expansions such as `{1..3}`, and the `{}`
/// placeholder are not command groups.
fn brace_starts_command_group(command: &str, open_idx: usize) -> bool {
    let bytes = command.as_bytes();
    if bytes.get(open_idx) != Some(&b'{') {
        return false;
    }
    let opens_word = open_idx == 0
        || bytes[open_idx - 1].is_ascii_whitespace()
        || matches!(bytes[open_idx - 1], b';' | b'|' | b'&' | b'(');
    opens_word
        && bytes
            .get(open_idx + 1)
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b';')
}

/// Whether the `}` at `close_idx` is a standalone shell word that can close a
/// command group rather than part of an expansion or a placeholder.
fn brace_is_standalone_close(command: &str, close_idx: usize) -> bool {
    let bytes = command.as_bytes();
    if bytes.get(close_idx) != Some(&b'}') {
        return false;
    }
    let starts_word = close_idx == 0
        || bytes[close_idx - 1].is_ascii_whitespace()
        || matches!(bytes[close_idx - 1], b';' | b'|' | b'&' | b'(');
    let ends_word = match bytes.get(close_idx + 1) {
        None => true,
        Some(b) => b.is_ascii_whitespace() || matches!(b, b';' | b')' | b'|' | b'&' | b'>' | b'<'),
    };
    starts_word && ends_word
}

/// Skip a `${...}` parameter expansion starting at `open_brace`, returning the
/// index just past its closing brace. Nested `${...}` forms and quoted spans
/// are skipped so their braces cannot close the expansion early.
fn skip_shell_parameter_expansion(bytes: &[u8], open_brace: usize) -> Option<usize> {
    if bytes.get(open_brace) != Some(&b'{') {
        return None;
    }
    let mut depth = 1_u32;
    let mut i = open_brace + 1;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' && !in_single {
            escaped = true;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'"' {
                in_double = false;
            } else if b == b'$' && bytes.get(i + 1) == Some(&b'{') {
                depth += 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'$' if bytes.get(i + 1) == Some(&b'{') => {
                depth += 1;
                i += 2;
                continue;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Find the standalone `}` that closes the command group opened at `open_idx`.
/// Quoted spans, backslash escapes, backtick spans, `${...}` expansions, and
/// non-standalone braces such as `{}` / `{1..3}` are skipped; nested command
/// groups increase the depth.
fn find_matching_shell_brace(command: &str, open_idx: usize) -> Option<usize> {
    let bytes = command.as_bytes();
    if bytes.get(open_idx) != Some(&b'{') {
        return None;
    }

    let mut depth = 1_u32;
    let mut i = open_idx + 1;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' && !in_single {
            escaped = true;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if b == b'$' && bytes.get(i + 1) == Some(&b'{') {
            i = skip_shell_parameter_expansion(bytes, i + 1)?;
            continue;
        }
        if in_double {
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_backtick {
            if b == b'`' {
                in_backtick = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'`' => in_backtick = true,
            b'{' if brace_starts_command_group(command, i) => depth += 1,
            b'}' if brace_is_standalone_close(command, i) => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Find the closing backtick matching the opening backtick at `open_idx`.
/// Inside a backtick span a backslash escapes the next character (`` \` `` is
/// a literal backtick), so escaped backticks do not close the span.
fn find_matching_backtick(command: &str, open_idx: usize) -> Option<usize> {
    let bytes = command.as_bytes();
    if bytes.get(open_idx) != Some(&b'`') {
        return None;
    }
    let mut i = open_idx + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'`' {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct ShellWordSpan {
    start: usize,
    end: usize,
}

/// Kind of an active substitution marker found in the outer command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubMarkerKind {
    /// `$(...)` command substitution.
    Dollar,
    /// `` `...` `` backtick command substitution.
    Backtick,
}

/// An active substitution marker at a byte position.
#[derive(Debug, Clone, Copy)]
struct SubMarker {
    at: usize,
    kind: SubMarkerKind,
}

/// Shell reserved words whose presence makes the command compound (loops,
/// conditionals, `case`) or alters command evaluation (`!`, `time`). Substitution output in
/// their condition/list positions would be executed as a command or fed into
/// a loop variable, which the per-segment audit cannot see, so such commands
/// are never materialized.
const SHELL_COMPOUND_KEYWORDS: &[&str] = &[
    "for", "while", "until", "if", "elif", "then", "else", "do", "done", "case", "esac", "select",
    "function", "time", "!", "in",
];

/// Skip an arithmetic expansion beginning at the `$` of `$((`, returning the
/// index just past its closing `))`. Arithmetic output is numeric, so the
/// materializer treats the whole expansion as inert text; a nested `$(...)`
/// inside it stays subject to the injection guard, which scans arithmetic
/// separately.
fn skip_arithmetic_expansion(command: &str, dollar_at: usize) -> Option<usize> {
    let bytes = command.as_bytes();
    let mut depth = 2usize;
    let mut i = dollar_at + 3;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Skip a plain variable reference (`$NAME`, `${NAME}`, `$?`, `$1`, ...)
/// beginning at `dollar_at`, returning the index just past it. These are not
/// command substitutions: the materializer expands the ones whose assignment
/// it produced and leaves every other reference to the shell, which is what
/// the audit already tolerates. `$'...'` / `$"..."` quoting and braced
/// expansions that embed a substitution are rejected so no active form hides
/// inside a skipped span.
fn skip_variable_reference(command: &str, dollar_at: usize) -> Option<usize> {
    let bytes = command.as_bytes();
    let next = *bytes.get(dollar_at + 1)?;
    if next == b'{' {
        let close = command[dollar_at + 2..].find('}')? + dollar_at + 2;
        let body = &command[dollar_at + 2..close];
        if body.contains("$(") || body.contains('`') {
            return None;
        }
        return Some(close + 1);
    }
    if !(next.is_ascii_alphanumeric()
        || matches!(next, b'_' | b'?' | b'!' | b'#' | b'@' | b'*' | b'$' | b'-'))
    {
        return None;
    }
    let mut i = dollar_at + 1;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    Some(i.max(dollar_at + 2))
}

/// Parse the outer shell words used only for restricted substitution
/// materialization. Deliberately does not reuse `tokenize_shell_words`: that
/// would erase quote provenance, making it impossible to prove a substitution
/// really sits inside one complete word. Control operators (`; | & < >`) are
/// accepted as separators; the first separator position is returned so the
/// caller can reject eager materialization of substitutions that follow a
/// segment boundary (their input may depend on an earlier segment). Escapes,
/// globs, subshell grouping, heredocs/newlines, compound keywords, and
/// substitutions nested in `${...}` are still rejected.
fn restricted_outer_shell_words(
    command: &str,
) -> Option<(Vec<ShellWordSpan>, Vec<SubMarker>, Option<usize>)> {
    if command.bytes().any(|b| matches!(b, b'\n' | b'\r')) {
        return None;
    }

    let bytes = command.as_bytes();
    let mut words = Vec::new();
    let mut markers = Vec::new();
    let mut first_separator: Option<usize> = None;
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len()
            && (bytes[i].is_ascii_whitespace() || is_substitution_word_boundary(bytes[i]))
        {
            // Only unquoted outer operators are visited here; operators in
            // substitution bodies and quoted data do not chain outer commands.
            // An ampersand in `<&`, `>&`, or `&>` is a redirection, not a chain.
            // Likewise, the pipe in `>|` forces overwrite rather than piping.
            if bytes[i] == b';'
                || (bytes[i] == b'|' && !(i > 0 && bytes[i - 1] == b'>'))
                || (bytes[i] == b'&'
                    && !(i > 0 && matches!(bytes[i - 1], b'<' | b'>'))
                    && bytes.get(i + 1) != Some(&b'>'))
            {
                first_separator.get_or_insert(i);
            }
            i += 1;
        }
        if i == bytes.len() {
            break;
        }
        if bytes[i] == b'#' {
            // A `#` at a word start begins a comment; nothing after it runs,
            // so a substitution there must not be materialized eagerly.
            break;
        }

        let start = i;
        let mut in_single = false;
        let mut in_double = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_single {
                if b == b'\'' {
                    in_single = false;
                }
                i += 1;
                continue;
            }
            if in_double {
                match b {
                    b'"' => in_double = false,
                    // A backslash escapes the next byte; both stay inside the
                    // quoted span, so the word boundary is unaffected.
                    b'\\' => {
                        if i + 1 >= bytes.len() {
                            return None;
                        }
                        i += 2;
                        continue;
                    }
                    b'`' => {
                        let close = find_matching_backtick(command, i)?;
                        markers.push(SubMarker {
                            at: i,
                            kind: SubMarkerKind::Backtick,
                        });
                        i = close + 1;
                        continue;
                    }
                    b'$' => {
                        if bytes.get(i + 1) == Some(&b'(') {
                            if bytes.get(i + 2) == Some(&b'(') {
                                i = skip_arithmetic_expansion(command, i)?;
                                continue;
                            }
                            markers.push(SubMarker {
                                at: i,
                                kind: SubMarkerKind::Dollar,
                            });
                        } else {
                            i = skip_variable_reference(command, i)?;
                            continue;
                        }
                    }
                    _ => {}
                }
                i += 1;
                continue;
            }
            if b.is_ascii_whitespace() || is_substitution_word_boundary(b) {
                break;
            }
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'`' => {
                    let close = find_matching_backtick(command, i)?;
                    markers.push(SubMarker {
                        at: i,
                        kind: SubMarkerKind::Backtick,
                    });
                    i = close + 1;
                    continue;
                }
                b'$' => {
                    if bytes.get(i + 1) != Some(&b'(') {
                        i = skip_variable_reference(command, i)?;
                        continue;
                    }
                    if bytes.get(i + 2) == Some(&b'(') {
                        i = skip_arithmetic_expansion(command, i)?;
                        continue;
                    }
                    let close = find_matching_shell_paren(command, i + 1)?;
                    markers.push(SubMarker {
                        at: i,
                        kind: SubMarkerKind::Dollar,
                    });
                    i = close + 1;
                    continue;
                }
                // A backslash keeps the escaped byte inside the same word.
                b'\\' => {
                    if i + 1 >= bytes.len() {
                        return None;
                    }
                    i += 2;
                    continue;
                }
                // Glob characters do not change word boundaries, so they are
                // ordinary word bytes here.
                b'*' | b'?' | b'[' | b']' => {}
                // Parentheses and braces change command structure.
                b'(' | b')' | b'{' | b'}' => return None,
                _ => {}
            }
            i += 1;
        }
        if in_single || in_double {
            return None;
        }
        words.push(ShellWordSpan { start, end: i });
    }
    if words.iter().any(|w| {
        SHELL_COMPOUND_KEYWORDS
            .iter()
            .any(|k| *k == &command[w.start..w.end])
    }) {
        return None;
    }
    Some((words, markers, first_separator))
}

/// Allow only ASCII absolute paths and forbid empty, `.`, and `..` components;
/// this keeps `cat`'s argument free of any shell expansion, options, or extra
/// command fragments.
fn is_literal_absolute_path(path: &str) -> bool {
    if !path.starts_with('/')
        || !path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-'))
    {
        return false;
    }

    let mut components = path.split('/');
    components.next() == Some("")
        && components
            .all(|component| !component.is_empty() && component != "." && component != "..")
}

/// Kinds of harmless shell substitutions: prefer literal file reads (no shell
/// runs), otherwise run a harmless command and capture its output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SafeShellSubstitutionKind {
    FileRead { path: String },
    Command { inner: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SafeShellSubstitution {
    pub(crate) start: usize,
    pub(crate) end: usize,
    /// Whether the substitution word was unquoted (`$(...)` / `` `...` ``).
    /// Unquoted output is word-split by the shell, so the materializer renders
    /// it as split quoted words instead of one quoted word.
    pub(crate) bare: bool,
    /// Set when this substitution is the whole value of a simple `NAME=...`
    /// assignment. The materializer replaces the value with a quoted literal
    /// and expands later `$NAME` references to it, so the variable never
    /// carries unverified runtime data into a checked position.
    pub(crate) assignment: Option<String>,
    /// The substitution follows a command separator (`;`, `|`, `&&`, `||`), so
    /// eager evaluation would run it before the shell decides whether the
    /// earlier segment even runs. Such forms require deferred evaluation and
    /// must be rejected by the current materializer.
    pub(crate) after_command_separator: bool,
    pub(crate) kind: SafeShellSubstitutionKind,
}

/// A shell variable name: `[A-Za-z_][A-Za-z0-9_]*`.
fn is_shell_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Match the four whole-word substitution shapes against `word`, returning
/// whether the word was unquoted together with the inner command text.
fn exact_substitution_shape<'a>(
    command: &'a str,
    word: ShellWordSpan,
    marker: SubMarker,
) -> Option<(bool, &'a str)> {
    let raw_word = &command[word.start..word.end];
    match marker.kind {
        SubMarkerKind::Dollar
            if marker.at == word.start + 1
                && raw_word.starts_with("\"$(")
                && raw_word.ends_with(")\"") =>
        {
            Some((false, &command[word.start + 3..word.end - 2]))
        }
        SubMarkerKind::Dollar
            if marker.at == word.start && raw_word.starts_with("$(") && raw_word.ends_with(')') =>
        {
            Some((true, &command[word.start + 2..word.end - 1]))
        }
        SubMarkerKind::Backtick
            if marker.at == word.start + 1
                && raw_word.starts_with("\"`")
                && raw_word.ends_with("`\"") =>
        {
            Some((false, &command[word.start + 2..word.end - 2]))
        }
        SubMarkerKind::Backtick
            if marker.at == word.start && raw_word.starts_with('`') && raw_word.ends_with('`') =>
        {
            Some((true, &command[word.start + 1..word.end - 1]))
        }
        _ => None,
    }
}

/// Classify substitutions eligible for restricted outer-command materialization.
/// Classification does not prove eager evaluation is safe: callers must also
/// reject substitutions flagged `after_command_separator` before reading files
/// or running inner commands.
///
/// - The outer command must use the restricted grammar (see
///   `restricted_outer_shell_words`). Every active substitution must form a
///   complete word: a double-quoted `"$(inner)"` / `` "`inner`" ``, a bare
///   `$(inner)` / `` `inner` ``, or the whole value of a simple `NAME=...`
///   assignment. Anything else — partial-word fusions, `for ... in` list
///   elements — is left raw so the position guard can reject it.
/// - An assignment value is safe to materialize because the replacement is a
///   quoted literal and every later `$NAME` reference is expanded to that same
///   literal before validation, so an assigned `rm` still reaches the program
///   blacklist as `rm`.
/// - If `inner` is `cat /absolute/path/literal`, take the file-read path (no
///   shell execution).
/// - Other inner commands must pass `validate_execute_command`; execution and
///   confirmation gates remain the caller's responsibility.
/// - If any substitution fails classification, return empty so the position
///   guard can reject the raw command.
pub(crate) fn safe_shell_substitutions(command: &str) -> Vec<SafeShellSubstitution> {
    let Some((words, markers, first_separator)) = restricted_outer_shell_words(command) else {
        return Vec::new();
    };
    if markers.is_empty() {
        return Vec::new();
    }
    let mut substitutions = Vec::with_capacity(markers.len());
    for marker in markers {
        let Some(word) = words
            .iter()
            .find(|word| word.start <= marker.at && marker.at < word.end)
            .copied()
        else {
            return Vec::new();
        };
        let raw_word = &command[word.start..word.end];
        let (bare, inner, assignment) = match exact_substitution_shape(command, word, marker) {
            Some((bare, inner)) => (bare, inner, None),
            // `NAME=$(inner)` / `NAME="$(inner)"`: an assignment value does not
            // reach a checked position as text, so accept it only as a
            // whole-word value that materialization turns into a literal and
            // expands at every later `$NAME` reference.
            None => {
                let Some((name, _rhs)) = raw_word.split_once('=') else {
                    return Vec::new();
                };
                if !is_shell_name(name) {
                    return Vec::new();
                }
                let rhs_span = ShellWordSpan {
                    start: word.start + name.len() + 1,
                    end: word.end,
                };
                let Some((bare, inner)) = exact_substitution_shape(command, rhs_span, marker)
                else {
                    return Vec::new();
                };
                (bare, inner, Some(name.to_string()))
            }
        };
        let after_command_separator = first_separator.is_some_and(|sep| word.start > sep);
        // `for ... in` list elements feed the loop variable, which the audit
        // cannot track; only the raw position guard's literal-`seq` rule may
        // accept them. Compound keywords are rejected by the grammar already;
        // this is defense in depth for `for` at the start of the command.
        if let Some(prefix_end) = for_in_list_prefix_end(command)
            && word.start >= prefix_end
        {
            return Vec::new();
        }
        let inner_trim = inner.trim();
        if inner_trim.is_empty() || inner_trim.contains('\0') {
            return Vec::new();
        }
        if let Some(path) = inner_trim.strip_prefix("cat ") {
            if is_literal_absolute_path(path) && inner_trim == format!("cat {path}") {
                substitutions.push(SafeShellSubstitution {
                    start: word.start,
                    end: word.end,
                    bare,
                    assignment,
                    after_command_separator,
                    kind: SafeShellSubstitutionKind::FileRead {
                        path: path.to_string(),
                    },
                });
                continue;
            }
        }
        if validate_execute_command(inner_trim).is_ok() {
            substitutions.push(SafeShellSubstitution {
                start: word.start,
                end: word.end,
                bare,
                assignment,
                after_command_separator,
                kind: SafeShellSubstitutionKind::Command {
                    inner: inner_trim.to_string(),
                },
            });
        } else {
            return Vec::new();
        }
    }
    substitutions
}

/// Check whether the command string contains an unsafe shell injection surface.
///
/// This function is a **shell-specific** safety check and should only be called
/// for commands executed through a shell (i.e. the `execute_command` tool). For
/// non-shell tools (pure string operations like `write_file`, `apply_patch`),
/// do not apply this check — they write the filesystem or do text replacement
/// directly and never feed arguments to a shell, so `<<` / `$()` are just plain
/// text.
///
/// Command substitution `$(...)` is allowed after recursively validating the
/// inner command (same trust model as process substitution), so quoted data
/// usages like `echo "$(date)"` and `for i in $(seq 1 40)` loops work while
/// `$(rm ...)` stays blocked. The inner check alone cannot see where the
/// output lands, so `validate_substitution_positions` additionally restricts
/// every substitution to a materializable whole-word `"$(...)"` or a
/// literal-`seq` loop list. Generating the *program name* from a
/// substitution remains banned — its output is word-split into command
/// words, so `$(echo r)m -rf /` could run `rm` at runtime; that guard lives
/// in `validate_single_segment`. Backticks are validated recursively like
/// `$()` (legacy form with the same trust model).
/// Process substitution `<(...)` / `>(...)` is allowed after recursively
/// validating the inner command, avoiding false blocks on common usages
/// like diff/sort.
pub(crate) fn validate_no_injection_surface(command: &str) -> Result<(), String> {
    let bytes = command.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut pending_heredocs: Vec<HereDocSpec> = Vec::new();
    let mut arith_depth: u32 = 0;
    let mut literal_paren_depth: u32 = 0;
    let mut case_clauses: Vec<CaseClausePosition> = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        // Everything inside single quotes is a literal; the shell does not parse
        // $() or backticks.
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        // Inside double quotes `<(` / `>(` are plain text, but `$()` / `` `...` ``
        // can still take effect, so blocking continues below.
        if in_double {
            match b {
                b'\\' => {
                    escaped = true;
                    i += 1;
                    continue;
                }
                b'`' => {
                    let close = find_matching_backtick(command, i)
                        .ok_or_else(|| "unterminated backtick command substitution".to_string())?;
                    let inner = command[i + 1..close].trim();
                    validate_execute_command(inner).map_err(|reason| {
                        format!("unsafe backtick command substitution: {reason}")
                    })?;
                    i = close + 1;
                    continue;
                }
                b'"' => {
                    in_double = false;
                    i += 1;
                    continue;
                }
                _ => {}
            }
        }
        if !in_double && b == b'\\' {
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_single = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = true;
            i += 1;
            continue;
        }
        if b == b'`' {
            let close = find_matching_backtick(command, i)
                .ok_or_else(|| "unterminated backtick command substitution".to_string())?;
            let inner = command[i + 1..close].trim();
            validate_execute_command(inner)
                .map_err(|reason| format!("unsafe backtick command substitution: {reason}"))?;
            i = close + 1;
            continue;
        }
        if !in_double && b == b'<' && i + 1 < bytes.len() && bytes[i + 1] == b'<' {
            if let Some((end, spec)) = parse_heredoc_at(command, i) {
                pending_heredocs.push(spec);
                i = end;
                continue;
            }
        }
        // Command substitution `$(`
        if b == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            // Arithmetic grouping is distinct from command substitution, as in
            // `echo $((RANDOM % 20))`. Keep scanning inside the expansion so
            // nested `$(...)` is rejected rather than hidden by arithmetic syntax.
            // Grouping parentheses and the closing `))` are handled by
            // `arith_depth` below.
            if i + 2 < bytes.len() && bytes[i + 2] == b'(' {
                arith_depth += 1;
                i += 3;
                continue;
            }
            // Nested `$(` inside arithmetic expansion stays blocked.
            if arith_depth > 0 {
                return Err(
                    "command substitution `$(...)` inside arithmetic expansion is not allowed"
                        .to_string(),
                );
            }
            // Same trust model as process substitution below: the inner command
            // itself must pass the whole safety check, so `echo "$(date)"` and
            // `for i in $(seq 1 40)` work while `$(rm ...)` stays blocked. Where
            // the output lands is checked separately by
            // `validate_substitution_positions`. Generating the *program name*
            // from a substitution is still banned (its output is word-split
            // into command words) — that guard lives in `validate_single_segment`.
            let close = find_matching_shell_paren(command, i + 1)
                .ok_or_else(|| "unterminated command substitution `$(...)`".to_string())?;
            let inner = command[i + 2..close].trim();
            validate_execute_command(inner)
                .map_err(|reason| format!("unsafe command substitution `$(...)`: {reason}"))?;
            i = close + 1;
            continue;
        }
        // Process substitution `<(...)` / `>(...)` has shell semantics only
        // outside quotes. Recursively validate the full inner command instead of
        // banning indiscriminately; safe commands stay usable while `<(rm ...)`
        // etc. are still caught by the existing rules.
        if !in_double && (b == b'<' || b == b'>') && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            let close = find_matching_shell_paren(command, i + 1).ok_or_else(|| {
                "unterminated process substitution `<(...)` / `>(...)`".to_string()
            })?;
            let inner = command[i + 2..close].trim();
            validate_execute_command(inner)
                .map_err(|reason| format!("unsafe process substitution: {reason}"))?;
            i = close + 1;
            continue;
        }
        // `case` clauses terminate patterns with `)`, which is not a subshell
        // close. Track nested clauses so plain `case` statements pass; clause
        // bodies keep flowing through the normal segment validation.
        if !in_double {
            if shell_keyword_at(bytes, i, "case") && at_command_word_start(command, i) {
                case_clauses.push(CaseClausePosition::AwaitIn);
                i += "case".len();
                continue;
            }
            if let Some(&position) = case_clauses.last() {
                if shell_keyword_at(bytes, i, "esac") {
                    case_clauses.pop();
                    i += "esac".len();
                    continue;
                }
                let transition = match position {
                    CaseClausePosition::AwaitIn if shell_keyword_at(bytes, i, "in") => {
                        Some((CaseClausePosition::Pattern, "in".len()))
                    }
                    // A pattern may start with an optional `(`.
                    CaseClausePosition::Pattern if b == b'(' => {
                        Some((CaseClausePosition::Pattern, 1))
                    }
                    CaseClausePosition::Pattern if b == b')' => {
                        Some((CaseClausePosition::Body, 1))
                    }
                    CaseClausePosition::Body
                        if b == b';'
                            && matches!(bytes.get(i + 1), Some(&b';') | Some(&b'&')) =>
                    {
                        // `;;` ends a clause, `;;&` falls through to the next
                        // pattern test, `;&` runs the next body unconditionally;
                        // all three return to pattern position.
                        let consumed = if bytes.get(i + 2) == Some(&b'&') { 3 } else { 2 };
                        Some((CaseClausePosition::Pattern, consumed))
                    }
                    _ => None,
                };
                if let Some((next_position, consumed)) = transition {
                    if let Some(last) = case_clauses.last_mut() {
                        *last = next_position;
                    }
                    i += consumed;
                    continue;
                }
            }
        }
        // Unquoted `(` / `{` open a subshell or command group. Validate the full
        // inner command recursively, the same trust model as process
        // substitution, so safe grouping works while `(rm ...)` / `{ rm ...; }`
        // keep hitting the segment rules.
        // `$(` / `$((` / `<(` / `>(` are handled separately above.
        // The `(` / `)` inside arithmetic expansion `$(( ... ))` are just
        // grouping parens and `))` closes the expansion — neither forms a
        // subshell; in `\$(` the `$` is escaped as a literal and the leftover `(`
        // is only a bash syntax error, which likewise executes no subshell — allow
        // both cases.
        if !in_double && matches!(b, b'(' | b')' | b'{' | b'}') {
            if arith_depth > 0 && matches!(b, b'(' | b')') {
                if b == b')' && i + 1 < bytes.len() && bytes[i + 1] == b')' {
                    arith_depth -= 1;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }
            if b == b'(' && paren_follows_escaped_dollar(bytes, i) {
                literal_paren_depth = 1;
                i += 1;
                continue;
            }
            if literal_paren_depth > 0 && matches!(b, b'(' | b')') {
                if b == b'(' {
                    literal_paren_depth += 1;
                } else {
                    literal_paren_depth -= 1;
                }
                i += 1;
                continue;
            }
            match b {
                b'(' => {
                    let close = find_matching_shell_paren(command, i)
                        .ok_or_else(|| "unterminated subshell `(...)`".to_string())?;
                    let inner = command[i + 1..close].trim();
                    if inner.is_empty() {
                        if paren_names_function_definition(command, i, close) {
                            return Err(
                                "shell function definitions are not supported by the command \
                                 audit; write the function to a script file and run it (e.g. \
                                 `bash script.sh`)"
                                    .to_string(),
                            );
                        }
                        return Err("empty subshell `()` has no command to validate".to_string());
                    }
                    validate_execute_command(inner)
                        .map_err(|reason| format!("unsafe subshell command group: {reason}"))?;
                    i = close + 1;
                    continue;
                }
                b')' => {
                    return Err(
                        "unmatched `)` closes no subshell; run the command directly instead"
                            .to_string(),
                    );
                }
                b'{' if brace_starts_command_group(command, i) => {
                    let close = find_matching_shell_brace(command, i)
                        .ok_or_else(|| "unterminated command group `{ ...; }`".to_string())?;
                    let inner = command[i + 1..close].trim();
                    if inner.is_empty() {
                        return Err(
                            "empty command group `{ }` has no command to validate".to_string()
                        );
                    }
                    validate_execute_command(inner)
                        .map_err(|reason| format!("unsafe brace command group: {reason}"))?;
                    i = close + 1;
                    continue;
                }
                b'{' => {
                    return Err(
                        "unquoted brace expansion is not allowed; quote the braces or run the \
                         expanded command directly"
                            .to_string(),
                    );
                }
                b'}' => {
                    return Err(
                        "unmatched `}` closes no command group; run the command directly instead"
                            .to_string(),
                    );
                }
                _ => unreachable!(),
            }
        }
        if !in_double && b == b'\n' && !pending_heredocs.is_empty() {
            i += 1;
            i = validate_and_skip_heredoc_bodies(command, i, &pending_heredocs)?;
            pending_heredocs.clear();
            continue;
        }
        i += 1;
    }
    Ok(())
}

/// Clause position of one nested `case` construct. `case` patterns terminate
/// with `)`, which the injection scan would otherwise report as an unmatched
/// subshell close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaseClausePosition {
    /// After `case word`, before the `in` keyword.
    AwaitIn,
    /// Between `in` / `;;` and the pattern-terminating `)`.
    Pattern,
    /// Inside a clause body, until `;;`, `;&`, `;;&`, or `esac`.
    Body,
}

fn is_shell_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// True when `keyword` occurs at `i` as a whole shell word: word-bounded on
/// both sides and followed by whitespace or an operator.
fn shell_keyword_at(bytes: &[u8], i: usize, keyword: &str) -> bool {
    let keyword = keyword.as_bytes();
    if bytes.len() < i + keyword.len() || &bytes[i..i + keyword.len()] != keyword {
        return false;
    }
    if i > 0 && (is_shell_word_byte(bytes[i - 1]) || bytes[i - 1] == b'$') {
        return false;
    }
    match bytes.get(i + keyword.len()) {
        None => true,
        Some(b) => {
            b.is_ascii_whitespace()
                || matches!(
                    *b,
                    b';' | b'|' | b'&' | b'(' | b')' | b'{' | b'}' | b'<' | b'>'
                )
        }
    }
}

/// True when `i` starts a command word: after a separator, opening group, or
/// newline, or after a keyword that introduces a command (`then`, `do`, ...).
/// Keeps the literal word `case` in an argument position from opening a clause.
fn at_command_word_start(command: &str, i: usize) -> bool {
    let bytes = command.as_bytes();
    let mut j = i;
    let mut saw_newline = false;
    while j > 0 && bytes[j - 1].is_ascii_whitespace() {
        saw_newline |= bytes[j - 1] == b'\n';
        j -= 1;
    }
    if j == 0 || saw_newline {
        return true;
    }
    match bytes[j - 1] {
        b';' | b'|' | b'&' | b'(' | b')' | b'{' => true,
        b if is_shell_word_byte(b) => {
            let end = j;
            let mut start = j;
            while start > 0 && is_shell_word_byte(bytes[start - 1]) {
                start -= 1;
            }
            matches!(
                &command[start..end],
                "then" | "do" | "else" | "elif" | "if" | "while" | "until" | "time"
            )
        }
        _ => false,
    }
}

/// True when the empty `()` at `open..=close` is a function definition's
/// parameter list (`name() { ... }`), so the error can name the real cause
/// instead of reporting an empty subshell.
fn paren_names_function_definition(command: &str, open: usize, close: usize) -> bool {
    let bytes = command.as_bytes();
    let mut start = open;
    while start > 0 && bytes[start - 1] == b' ' {
        start -= 1;
    }
    let name_end = start;
    while start > 0 && is_shell_word_byte(bytes[start - 1]) {
        start -= 1;
    }
    if start == name_end {
        return false;
    }
    let mut next = close + 1;
    while next < bytes.len() && bytes[next].is_ascii_whitespace() {
        next += 1;
    }
    matches!(bytes.get(next), Some(&b'{') | Some(&b'('))
}

// ---------------------------------------------------------------------------
// Segment-level validation entry
// ---------------------------------------------------------------------------

/// Expand a leading `~` / `$HOME` in the argument. The home directory itself and
/// its subpaths are normal development access; only escaping outward from home
/// via `..` is rejected. `~other` is outside the shell's current-user home
/// semantics and is left to the shell itself.
pub(crate) fn expand_tilde_and_home(arg: &str) -> Result<String, String> {
    let home = if arg == "~" || arg.starts_with("~/") {
        std::env::var("HOME")
            .map_err(|_| "cannot expand ~: HOME environment variable not set".to_string())?
    } else if arg == "$HOME" || arg.starts_with("$HOME/") {
        std::env::var("HOME")
            .map_err(|_| "cannot expand $HOME: HOME environment variable not set".to_string())?
    } else {
        return Ok(arg.to_string());
    };
    let rest = arg
        .strip_prefix("~/")
        .or_else(|| arg.strip_prefix("$HOME/"));
    let expanded = rest.map_or_else(|| home.clone(), |rest| format!("{home}/{rest}"));
    let home = normalize_path(std::path::Path::new(&home));
    let resolved = normalize_path(std::path::Path::new(&expanded));
    if resolved.starts_with(&home) {
        Ok(expanded)
    } else {
        Err(format!(
            "command references path {arg} (resolves to {}) which escapes the home directory",
            resolved.display()
        ))
    }
}

/// True when `b` terminates a shell word for the purpose of locating which word
/// contains a command substitution (control operators and unquoted whitespace;
/// quote, `$`, `=`, and pathname-expansion characters stay part of the word).
fn is_substitution_word_boundary(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b';' | b'|' | b'&' | b'<' | b'>')
}

/// For `for VAR in ...` prefixes, return the byte index just past the `in`
/// keyword, so list elements (where `$(...)` is allowed) can be distinguished
/// from every other argument position.
fn for_in_list_prefix_end(command: &str) -> Option<usize> {
    let bytes = command.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if !command[i..].starts_with("for") {
        return None;
    }
    i += 3;
    if !bytes.get(i).is_some_and(|b| b.is_ascii_whitespace()) {
        return None;
    }
    // Variable name (one word).
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    // The `in` keyword.
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if !command[i..].starts_with("in") {
        return None;
    }
    i += 2;
    if !bytes.get(i).is_some_and(|b| b.is_ascii_whitespace()) {
        return None;
    }
    Some(i)
}

/// Whether the inner command of a `$(...)` is exactly `seq` with one to three
/// literal integer bounds (`seq 40`, `seq 1 40`, `seq 1 2 40`). Such output is
/// provably numeric, so storing it in a loop variable cannot smuggle a program
/// name or an audited argument value past the checks below.
fn is_literal_seq_substitution(inner: &str) -> bool {
    let inner = inner.trim();
    let mut words = inner.split_whitespace();
    if words.next() != Some("seq") {
        return false;
    }
    let mut count = 0u32;
    for word in words {
        let digits = word
            .strip_prefix('+')
            .or_else(|| word.strip_prefix('-'))
            .unwrap_or(word);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        count += 1;
    }
    (1..=3).contains(&count)
}

/// Programs whose arguments the audit treats as pure data: they never
/// interpret an argument as a program to run, a path to write, or code to
/// re-interpret. Embedded quoted substitutions are relaxed only for these.
/// `[` / `test` only evaluate a predicate, so substitution output in their
/// argument list cannot execute or write anything.
const PURE_DATA_PROGRAMS: &[&str] = &["echo", "printf", "seq", "date", "[", "test"];

/// Programs whose argument list stays inert even when a bare substitution's
/// output word-splits into several words: none of their options execute,
/// write, or assign state. `printf` and `date` are excluded because their
/// options (`-v`, `-s`) assign a variable and set the clock.
const BARE_INERT_PROGRAMS: &[&str] = &["echo", "[", "test", "true", "false", ":"];

/// Start of the double-quoted region containing the marker at `marker_at`
/// (the index just past its opening quote), or `None` when the marker is not
/// inside double quotes. The scan skips escapes, variable references, and
/// nested substitutions, so a quote inside a substitution body cannot leak
/// into the enclosing quote state; an undecidable prefix is reported as not
/// quoted (fail closed).
fn double_quoted_region_start(command: &str, marker_at: usize) -> Option<usize> {
    let bytes = command.as_bytes();
    let mut i = 0;
    let mut region_start = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_comment = false;
    let mut escaped = false;
    while i < marker_at {
        let b = bytes[i];
        if in_comment {
            // A comment runs to the end of the line; `\` + newline continues
            // it, since the shell splices continuations before comments.
            if b == b'\\' && bytes.get(i + 1) == Some(&b'\n') {
                i += 2;
                continue;
            }
            if b == b'\n' {
                in_comment = false;
            }
            i += 1;
            continue;
        }
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            match b {
                b'\\' => escaped = true,
                b'"' => in_double = false,
                b'`' => {
                    let Some(close) = find_matching_backtick(command, i) else {
                        return None;
                    };
                    i = close + 1;
                    continue;
                }
                b'$' if bytes.get(i + 1) == Some(&b'(') => {
                    if bytes.get(i + 2) == Some(&b'(') {
                        let Some(end) = skip_arithmetic_expansion(command, i) else {
                            return None;
                        };
                        i = end;
                    } else {
                        let Some(close) = find_matching_shell_paren(command, i + 1) else {
                            return None;
                        };
                        i = close + 1;
                    }
                    continue;
                }
                b'$' if bytes.get(i + 1) == Some(&b'{') => {
                    let Some(end) = skip_variable_reference(command, i) else {
                        return None;
                    };
                    i = end;
                    continue;
                }
                _ => {}
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' => escaped = true,
            b'\'' => in_single = true,
            b'"' => {
                in_double = true;
                region_start = i + 1;
            }
            b'`' => {
                let Some(close) = find_matching_backtick(command, i) else {
                    return None;
                };
                i = close + 1;
                continue;
            }
            b'$' if bytes.get(i + 1) == Some(&b'(') => {
                if bytes.get(i + 2) == Some(&b'(') {
                    let Some(end) = skip_arithmetic_expansion(command, i) else {
                        return None;
                    };
                    i = end;
                } else {
                    let Some(close) = find_matching_shell_paren(command, i + 1) else {
                        return None;
                    };
                    i = close + 1;
                }
                continue;
            }
            b'$' if bytes.get(i + 1) == Some(&b'{') => {
                let Some(end) = skip_variable_reference(command, i) else {
                    return None;
                };
                i = end;
                continue;
            }
            // ANSI-C quoting (`$'...'`) lets backslashes escape quotes, which
            // the plain single-quote state would misread; fail closed.
            b'$' if bytes.get(i + 1) == Some(&b'\'') => return None,
            // `#` starts a comment only at a word boundary; quote state must
            // not leak across it (e.g. `echo # "` leaves no open quote).
            b'#' if i == 0
                || matches!(
                    bytes[i - 1],
                    b' ' | b'\t' | b'\n' | b';' | b'|' | b'&' | b'(' | b')'
                ) =>
            {
                in_comment = true;
            }
            _ => {}
        }
        i += 1;
    }
    in_double.then_some(region_start)
}

/// Whether the word starting at `word_start` is the target of a redirection
/// (`>`, `>>`, `2>`, `>&`, `>|`, `<`, `<<<`). A substitution there would hide
/// a write path or file descriptor from the path-scope checks, so the
/// embedded relaxation must not apply.
fn word_follows_redirection(bytes: &[u8], word_start: usize) -> bool {
    let mut i = word_start;
    loop {
        while i > 0 && bytes[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        // `\` + newline is spliced before parsing, so the operator can sit
        // one continuation earlier than a raw backward scan sees it.
        if i > 0 && bytes[i - 1] == b'\\' {
            i -= 1;
            continue;
        }
        break;
    }
    i > 0 && matches!(bytes[i - 1], b'<' | b'>' | b'&' | b'|')
}

/// Literal prefix between a double-quote region start and the marker, with
/// line continuations (`\` + newline) spliced out: the shell removes them
/// before parsing, so `"\` newline `-s$(...)"` is really the option `-s...`.
fn effective_word_prefix(command: &str, region_start: usize, marker_at: usize) -> String {
    let prefix = &command[region_start..marker_at];
    let mut effective = String::with_capacity(prefix.len());
    let mut chars = prefix.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'\n') {
            chars.next();
            continue;
        }
        effective.push(c);
    }
    effective
}

/// Reject a single active substitution (`$(...)` or backtick) whose runtime
/// output could reach a position the audit semantically checks (the program
/// name, a `git` subcommand, an interpreter `-c` flag, a path or glob subject
/// to scope confinement). The output is unverifiable runtime data, so
/// `git "pu$(printf sh)"` would execute `git push` at runtime and bypass the
/// literal-token checks below. Worse, any substitution stored in a shell
/// variable escapes per-segment analysis entirely:
/// `for cmd in $(printf rm); do $cmd -rf target; done` and
/// `cmd=$(printf rm); $cmd -rf target` split into individually innocent
/// segments while the shell executes the banned program. This guard does not
/// track shell variables, so only these positions pass: a complete loop-list
/// word running `seq` with one to three literal integer bounds; a complete
/// double-quoted word `"$(...)"` / `` "`...`" `` in an argument of a pure-data
/// program (`echo`/`printf`/`seq`/`date`); or an embedded substitution inside a
/// double-quoted argument word of such a program when its inner command is
/// read-only and the word cannot be an option or a redirection target. Other
/// shapes may be materialized earlier by
/// `materialize_safe_shell_substitutions` in `service/command.rs`; remaining
/// raw forms are rejected here.
pub(crate) fn check_substitution_at(
    command: &str,
    marker_at: usize,
    marker: SubMarkerKind,
    program: &str,
    eff_program: &str,
) -> Result<(), String> {
    let label = match marker {
        SubMarkerKind::Dollar => "command substitution `$(...)`",
        SubMarkerKind::Backtick => "backtick command substitution",
    };
    let bytes = command.as_bytes();
    let mut word_start = marker_at;
    while word_start > 0 && !is_substitution_word_boundary(bytes[word_start - 1]) {
        word_start -= 1;
    }
    // Assignment values (including `VAR=...` env prefixes) flow into shell
    // variables the audit cannot track: `cmd=$(printf rm); $cmd ...` would
    // execute `rm` without any segment seeing it. The materializer handles the
    // simple `NAME=<whole-word substitution>` form by substituting a literal
    // and expanding later references, so anything that reaches this guard was
    // not materializable (compound syntax, heredocs, multi-line input) and
    // stays banned.
    if let Some((name, _)) = command[word_start..marker_at].split_once('=') {
        let mut chars = name.chars();
        let is_name = chars
            .next()
            .is_some_and(|c| c == '_' || c.is_ascii_alphabetic())
            && chars.all(|c| c == '_' || c.is_ascii_alphanumeric());
        if is_name {
            return Err(format!(
                "{label} may not appear in an assignment value here; the value would flow \
                 into a shell variable the audit cannot track. Assignments are materialized \
                 only when the value is one whole-word substitution in a simple single-line \
                 command; inline the command where its output is used instead of storing it"
            ));
        }
    }
    // The substitution sits inside the very first word, so it can generate the
    // program name at runtime (`$(echo rm) -rf /`).
    let first_word_start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(0);
    if word_start == first_word_start {
        return Err(format!(
            "{label} cannot generate the program name; pass a literal program instead"
        ));
    }
    let Some(close) = (match marker {
        SubMarkerKind::Dollar => find_matching_shell_paren(command, marker_at + 1),
        SubMarkerKind::Backtick => find_matching_backtick(command, marker_at),
    }) else {
        return Err(format!("unbalanced {label}"));
    };
    let mut word_end = close + 1;
    while word_end < bytes.len() && !is_substitution_word_boundary(bytes[word_end]) {
        word_end += 1;
    }
    // Restricted commands may materialize bare, quoted, and assignment forms
    // before validation. These checks constrain substitutions that remain raw.
    let bare_exact = word_start == marker_at && word_end == close + 1;
    let quoted_exact = marker_at == word_start + 1
        && word_end == close + 2
        && bytes.get(word_start) == Some(&b'"')
        && bytes.get(close + 1) == Some(&b'"');
    let inner = match marker {
        SubMarkerKind::Dollar => &command[marker_at + 2..close],
        SubMarkerKind::Backtick => &command[marker_at + 1..close],
    };
    // `for ... in` list elements feed the loop variable, which the audit
    // cannot track — only provably numeric `seq` output is safe there, as an
    // exact list word (so digit output cannot fuse with literal affixes).
    if eff_program == "for" {
        if let Some(prefix_end) = for_in_list_prefix_end(command) {
            if word_start >= prefix_end {
                if (bare_exact || quoted_exact) && is_literal_seq_substitution(inner) {
                    return Ok(());
                }
                return Err(format!(
                    "{label} in a `for ... in` list must be exactly `$(seq FIRST LAST)` \
                     with literal integer bounds; its output flows into the loop variable, \
                     which the audit cannot track"
                ));
            }
        }
    }
    // Pure-data programs whose arguments the audit never inspects. An
    // unquoted substitution would let the output split into extra words and
    // would run its inner command raw (e.g. `echo $(git commit ...)` runs the
    // commit without the confirmation gate), so only these shapes pass:
    // - a materializable whole quoted word;
    // - an embedded substitution inside a double-quoted word, where quotes
    //   suppress splitting and the guards keep the word from becoming an
    //   option (`-` prefix), an assignment-like token (`=`), or a redirection
    //   target (hidden write path). The inner command must be read-only:
    //   read-only commands never require a confirmation gate, so running one
    //   raw cannot mutate state or skip a prompt a top-level invocation would
    //   have shown.
    if quoted_exact && PURE_DATA_PROGRAMS.contains(&eff_program) {
        return Ok(());
    }
    // Bare whole-word substitution in an inert argument list: the inner
    // command is read-only, so running it raw cannot mutate state or skip a
    // confirmation gate, and the split words are data for these programs.
    if bare_exact
        && BARE_INERT_PROGRAMS.contains(&eff_program)
        && command_capability(inner) == CommandCapability::ReadOnly
    {
        return Ok(());
    }
    if PURE_DATA_PROGRAMS.contains(&eff_program)
        && !word_follows_redirection(bytes, word_start)
        && command_capability(inner) == CommandCapability::ReadOnly
    {
        if let Some(region_start) = double_quoted_region_start(command, marker_at) {
            let prefix = effective_word_prefix(command, region_start, marker_at);
            // A non-empty literal prefix that is not an option keeps the word
            // from being parsed as an option. `=` needs no special case here:
            // these programs never treat an argument as an assignment.
            if !prefix.is_empty() && !prefix.starts_with('-') {
                return Ok(());
            }
        }
    }
    Err(format!(
        "{label} may not generate an argument for `{program}`: its runtime output cannot \
         be verified, so it could bypass the sandbox checks (git subcommand blocks, \
         interpreter `-c`, path/glob scope). Use a literal argument, a complete \
         double-quoted word (`\"$(...)\"`) with `echo`/`printf`, or a \
         `for i in $(seq FIRST LAST)` loop instead"
    ))
}

/// Fail-closed position guard for command substitutions in a segment: every
/// active `$(...)` must occupy an allowed position (see `check_substitution_at`).
/// `validate_no_injection_surface` only proves the inner command is safe; this
/// closes the remaining gap where the substitution's *output* lands in a
/// checked slot. Heredoc bodies are skipped so literal `$(` inside quoted
/// bodies is not mistaken for an active substitution, and herestrings (`<<<`)
/// are scanned (their content is subject to expansion too).
pub(crate) fn validate_substitution_positions(command: &str, program: &str) -> Result<(), String> {
    let eff_program = effective_command_tokens(command)
        .first()
        .and_then(|token| std::path::Path::new(token).file_name())
        .and_then(|name| name.to_str())
        .unwrap_or(program)
        .to_ascii_lowercase();

    let bytes = command.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut pending_heredocs: Vec<HereDocSpec> = Vec::new();
    let mut active_body: Option<HereDocSpec> = None;

    while i < bytes.len() {
        if let Some(spec) = &active_body {
            let line_end = command[i..]
                .find('\n')
                .map(|offset| i + offset)
                .unwrap_or(bytes.len());
            let line = &command[i..line_end];
            if matches_heredoc_terminator(line, spec) {
                active_body = None;
                i = line_end;
            } else {
                i = if line_end < bytes.len() {
                    line_end + 1
                } else {
                    line_end
                };
            }
            continue;
        }

        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            match b {
                b'\\' => {
                    escaped = true;
                }
                b'"' => {
                    in_double = false;
                }
                // `$(( ... ))` is arithmetic expansion, not a substitution.
                b'$' if bytes.get(i + 1) == Some(&b'(') && bytes.get(i + 2) != Some(&b'(') => {
                    check_substitution_at(
                        command,
                        i,
                        SubMarkerKind::Dollar,
                        program,
                        &eff_program,
                    )?;
                }
                b'`' => {
                    let Some(close) = find_matching_backtick(command, i) else {
                        return Err("unbalanced backtick command substitution".to_string());
                    };
                    check_substitution_at(
                        command,
                        i,
                        SubMarkerKind::Backtick,
                        program,
                        &eff_program,
                    )?;
                    i = close + 1;
                    continue;
                }
                _ => {}
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' => {
                escaped = true;
            }
            b'\'' => {
                in_single = true;
            }
            b'"' => {
                in_double = true;
            }
            b'$' if bytes.get(i + 1) == Some(&b'(') && bytes.get(i + 2) != Some(&b'(') => {
                check_substitution_at(command, i, SubMarkerKind::Dollar, program, &eff_program)?;
            }
            b'`' => {
                let Some(close) = find_matching_backtick(command, i) else {
                    return Err("unbalanced backtick command substitution".to_string());
                };
                check_substitution_at(command, i, SubMarkerKind::Backtick, program, &eff_program)?;
                i = close + 1;
                continue;
            }
            // `<<<` herestrings are not heredocs; their content still undergoes
            // expansion, so it must be scanned rather than skipped.
            b'<' if bytes.get(i + 1) == Some(&b'<') && bytes.get(i + 2) != Some(&b'<') => {
                if let Some((end, spec)) = parse_heredoc_at(command, i) {
                    pending_heredocs.push(spec);
                    i = end;
                    continue;
                }
            }
            b'\n' => {
                if let Some(spec) = pending_heredocs.pop() {
                    active_body = Some(spec);
                }
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}
