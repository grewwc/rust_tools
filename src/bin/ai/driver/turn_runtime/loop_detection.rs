// Tool-round signatures and loop detectors used by the turn supervisor.

use super::*;

/// Tools eligible for progress-as-mutation accounting; `round_has_mutation`
/// applies command, delivery, and success checks before counting them.
pub(super) const MUTATION_TOOL_NAMES: &[&str] = &[
    "apply_patch",
    "write_file",
    "plan",
    "plan_update",
    "task_spawn",
    "task_wait",
    "task_cancel",
    "task_status",
    "execute_command",
];

/// Collect normalized `(tool_name, args_json)` signatures from the last assistant
/// message. Sorting makes the whole call list independent of call order.
pub(super) fn extract_round_tool_signatures(
    messages: &[crate::ai::history::Message],
) -> Option<Vec<String>> {
    extract_round_tool_signatures_inner(messages, false)
}

/// Extract a coarse signature after stripping volatile paging arguments such as
/// offset, limit, and page. This catches repeated probing of the same resource
/// despite small shell-window or Git inspection-view changes, while preserving
/// target identity such as file paths and Git pathspecs.
pub(super) fn extract_round_tool_signatures_coarse(
    messages: &[crate::ai::history::Message],
) -> Option<Vec<String>> {
    extract_round_tool_signatures_inner(messages, true)
}

pub(super) fn extract_round_tool_signatures_inner(
    messages: &[crate::ai::history::Message],
    coarse: bool,
) -> Option<Vec<String>> {
    use serde_json::Value;
    let last_assistant = messages.iter().rev().find(|m| m.role == "assistant")?;
    let tool_calls = last_assistant.tool_calls.as_ref()?;
    if tool_calls.is_empty() {
        return None;
    }
    let mut sigs: Vec<String> = Vec::with_capacity(tool_calls.len());
    for tc in tool_calls.iter() {
        let name = tc.function.name.as_str();
        let args_raw = tc.function.arguments.as_str();
        // Normalize args: parse as Value then to_string, removing whitespace noise.
        // In coarse mode, strip volatile paging arguments first so different pages of the same target resource fold into one signature.
        let args_norm = serde_json::from_str::<Value>(args_raw)
            .map(|mut v| {
                if name == "execute_command" {
                    if let Some(command) =
                        crate::ai::tools::service::execute_command_arg(&v).map(str::to_owned)
                        && let Some(object) = v.as_object_mut()
                    {
                        object.remove("cmd");
                        object.insert("command".to_string(), Value::String(command));
                    }
                }
                if coarse {
                    strip_volatile_args(&mut v);
                    normalize_coarse_tool_args(name, &mut v);
                }
                v.to_string()
            })
            .unwrap_or_else(|_| args_raw.to_string());
        sigs.push(format!("{name}::{args_norm}"));
    }
    sigs.sort();
    Some(sigs)
}

/// Removes paging/window volatile keys from an args Value (if it is an object).
pub(super) fn strip_volatile_args(value: &mut serde_json::Value) {
    if let Some(map) = value.as_object_mut() {
        for key in VOLATILE_ARG_KEYS {
            map.remove(*key);
        }
    }
}

pub(super) fn normalize_coarse_tool_args(tool_name: &str, value: &mut serde_json::Value) {
    match tool_name {
        "execute_command" => normalize_coarse_execute_command_args(value),
        "task_wait" => normalize_coarse_task_wait_args(value),
        "task_status" => normalize_coarse_task_status_args(value),
        _ => {}
    }
}

pub(super) fn normalize_coarse_execute_command_args(value: &mut serde_json::Value) {
    let Some(command) =
        crate::ai::tools::service::execute_command_arg(value).map(coarse_execute_command_signature)
    else {
        return;
    };
    let Some(map) = value.as_object_mut() else {
        return;
    };
    let cwd = map
        .get("cwd")
        .and_then(|v| v.as_str())
        .map(normalize_path_like_token);
    map.clear();
    map.insert("command".to_string(), serde_json::Value::String(command));
    if let Some(cwd) = cwd {
        map.insert("cwd".to_string(), serde_json::Value::String(cwd));
    }
}

pub(super) fn normalize_coarse_task_wait_args(value: &mut serde_json::Value) {
    let Some(map) = value.as_object_mut() else {
        return;
    };
    let task_ids = map
        .get("task_ids")
        .and_then(|v| v.as_array())
        .map(|values| {
            let mut ids = values
                .iter()
                .filter_map(|v| v.as_str().map(str::trim))
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>();
            ids.sort();
            ids.dedup();
            ids
        });
    map.clear();
    if let Some(ids) = task_ids {
        map.insert(
            "task_ids".to_string(),
            serde_json::Value::Array(
                ids.into_iter()
                    .map(serde_json::Value::String)
                    .collect::<Vec<_>>(),
            ),
        );
    }
}

pub(super) fn normalize_coarse_task_status_args(value: &mut serde_json::Value) {
    if let Some(map) = value.as_object_mut() {
        // task_status ignores its arguments; different shell arguments must not escape coarse loop detection.
        map.clear();
    }
}

pub(super) fn coarse_execute_command_signature(command: &str) -> String {
    coarse_execute_command_signature_with(command, true)
}

/// Resource-level command signatures for read-only breadth accounting: search patterns are
/// dropped and compound commands yield one signature per distinct resource segment, so
/// re-querying one file with many grep/rg patterns or command combinations stays a bounded
/// resource set.
pub(super) fn coarse_execute_command_resource_signatures(command: &str) -> Vec<String> {
    let mut parts = Vec::new();
    for segment in split_shell_segments_for_coarse(command) {
        if let Some(sig) = coarse_shell_segment_signature_with(&segment, false) {
            if !parts.contains(&sig) {
                parts.push(sig);
            }
        }
    }
    if parts.is_empty() {
        parts.push(truncate_chars(command.trim(), 160));
    }
    parts
}

fn coarse_execute_command_signature_with(
    command: &str,
    include_search_patterns: bool,
) -> String {
    let mut parts = Vec::new();
    for segment in split_shell_segments_for_coarse(command) {
        if let Some(sig) = coarse_shell_segment_signature_with(&segment, include_search_patterns) {
            if parts.last() != Some(&sig) {
                parts.push(sig);
            }
        }
    }
    if parts.is_empty() {
        return truncate_chars(command.trim(), 160);
    }
    parts.join(" | ")
}

pub(super) fn split_shell_segments_for_coarse(command: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut chars = command.chars().peekable();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    while let Some(ch) = chars.next() {
        if escaped {
            current.push(ch);
            escaped = false;
            continue;
        }
        match ch {
            '\\' if !in_single => {
                current.push(ch);
                escaped = true;
            }
            '\'' if !in_double => {
                in_single = !in_single;
                current.push(ch);
            }
            '"' if !in_single => {
                in_double = !in_double;
                current.push(ch);
            }
            ';' | '|' | '&' if !in_single && !in_double => {
                let trimmed = current.trim();
                if !trimmed.is_empty() {
                    segments.push(trimmed.to_string());
                }
                current.clear();
                if matches!(ch, '|' | '&') && chars.peek() == Some(&ch) {
                    chars.next();
                }
            }
            _ => current.push(ch),
        }
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        segments.push(trimmed.to_string());
    }
    segments
}

pub(super) fn tokenize_shell_words_for_coarse(command: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut token_started = false;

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
                tokens.push(std::mem::take(&mut current));
                token_started = false;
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
                current.push(ch);
                token_started = true;
            }
        }
    }

    if escaped {
        current.push('\\');
    }
    if token_started {
        tokens.push(current);
    }
    tokens
}

pub(super) fn coarse_shell_segment_signature(segment: &str) -> Option<String> {
    coarse_shell_segment_signature_with(segment, true)
}

fn coarse_shell_segment_signature_with(
    segment: &str,
    include_search_patterns: bool,
) -> Option<String> {
    let tokens = tokenize_shell_words_for_coarse(segment);
    let program = tokens.first()?.to_ascii_lowercase();
    if is_window_only_shell_segment(&program, &tokens) {
        return None;
    }
    match program.as_str() {
        "git" => Some(normalize_git_segment(&tokens)),
        "ls" => Some(normalize_ls_segment(&tokens)),
        "grep" | "rg" => Some(normalize_search_segment_with(
            &program,
            &tokens,
            include_search_patterns,
        )),
        _ => Some(normalize_generic_shell_segment(&program, &tokens)),
    }
}

pub(super) fn is_window_only_shell_segment(program: &str, tokens: &[String]) -> bool {
    match program {
        "head" | "tail" => tokens[1..]
            .iter()
            .all(|token| token.starts_with('-') || token.chars().all(|ch| ch.is_ascii_digit())),
        "wc" => tokens[1..].iter().all(|token| token.starts_with('-')),
        _ => false,
    }
}

pub(super) fn normalize_ls_segment(tokens: &[String]) -> String {
    let mut paths = collect_shell_target_tokens(tokens, 1, false);
    if paths.is_empty() {
        paths.push(".".to_string());
    }
    format!("ls:{}", paths.join(","))
}

pub(super) fn normalize_search_segment(program: &str, tokens: &[String]) -> String {
    normalize_search_segment_with(program, tokens, true)
}

#[derive(Clone, Copy)]
enum SearchOptionValue {
    Pattern,
    PatternFile,
    Ignore,
}

fn search_option_value(program: &str, token: &str) -> Option<SearchOptionValue> {
    let is_rg = program == "rg";
    match token {
        "-e" | "--regexp" => Some(SearchOptionValue::Pattern),
        "-f" | "--file" => Some(SearchOptionValue::PatternFile),
        "-A" | "--after-context" | "-B" | "--before-context" | "-C" | "--context"
        | "-m" | "--max-count" => Some(SearchOptionValue::Ignore),
        // Program-specific value options. `rg -r` takes a replacement value while
        // `grep -r` is a boolean recursion flag, so a shared table would consume a
        // slash-containing pattern on one side or an option value on the other.
        "-r" | "--replace" | "-t" | "--type" | "-T" | "--type-not" | "--type-add"
        | "--type-clear" | "-g" | "--glob" | "--iglob" | "-j" | "--threads" | "-M"
        | "--max-columns" | "--max-depth" | "--max-filesize" | "--regex-size-limit"
        | "--dfa-size-limit" | "--color" | "--colors" | "--context-separator"
        | "--field-context-separator" | "--field-match-separator" | "--path-separator"
        | "--engine" | "--encoding" | "-E" | "--pre" | "--pre-glob" | "--ignore-file"
        | "--sort" | "--sortr" | "--hostname-bin" | "--hyperlink-format"
            if is_rg =>
        {
            Some(SearchOptionValue::Ignore)
        }
        "-d" | "--directories" | "-D" | "--devices" | "--include" | "--exclude"
        | "--exclude-dir" | "--include-dir" | "--exclude-from" | "--label"
        | "--group-separator" | "--binary-files"
            if !is_rg =>
        {
            Some(SearchOptionValue::Ignore)
        }
        _ => None,
    }
}

fn normalize_search_segment_with(
    program: &str,
    tokens: &[String],
    include_pattern: bool,
) -> String {
    let mut pattern = None;
    let mut pattern_supplied = false;
    let mut paths = Vec::new();
    let mut pending_option_value = None;
    let mut after_double_dash = false;
    for token in tokens.iter().skip(1) {
        if let Some(kind) = pending_option_value.take() {
            match kind {
                SearchOptionValue::Pattern => {
                    if !token.chars().all(|ch| ch.is_ascii_digit()) && pattern.is_none() {
                        pattern = Some(token.to_string());
                    }
                    pattern_supplied = true;
                }
                SearchOptionValue::PatternFile => {
                    paths.push(normalize_path_like_token(token));
                    pattern_supplied = true;
                }
                SearchOptionValue::Ignore => {}
            }
            continue;
        }
        if should_skip_shell_token(token) {
            continue;
        }
        if !after_double_dash && token == "--" {
            after_double_dash = true;
            continue;
        }
        if !after_double_dash && token.starts_with('-') {
            if program == "rg" && token == "--files" {
                // Pattern-less mode: every positional argument is a search path.
                pattern_supplied = true;
                continue;
            }
            if let Some(kind) = search_option_value(program, token) {
                pending_option_value = Some(kind);
                continue;
            }
            if token.len() > 2 && !token.starts_with("--") {
                if let Some(attached) = token.strip_prefix("-e") {
                    pattern_supplied = true;
                    if include_pattern && pattern.is_none() {
                        pattern = Some(attached.to_string());
                    }
                    continue;
                }
                if let Some(attached) = token.strip_prefix("-f") {
                    pattern_supplied = true;
                    paths.push(normalize_path_like_token(attached));
                    continue;
                }
            }
            continue;
        }
        if !pattern_supplied {
            // The first positional argument is PATTERN even when it contains '/'
            // (for example `rg 'foo/bar' src/file.rs`); treating it as a path
            // would make each slash-containing pattern look like a new resource.
            pattern = Some(token.to_string());
            pattern_supplied = true;
            continue;
        }
        paths.push(normalize_path_like_token(token));
    }
    if paths.is_empty() {
        paths.push("<stdin>".to_string());
    }
    match pattern {
        Some(pattern) if include_pattern => format!("{program}:{}#{pattern}", paths.join(",")),
        _ => format!("{program}:{}", paths.join(",")),
    }
}

pub(super) fn normalize_git_segment(tokens: &[String]) -> String {
    let Some(subcommand_idx) = find_git_subcommand_index(tokens) else {
        return "git".to_string();
    };

    let subcommand = tokens[subcommand_idx].to_ascii_lowercase();
    // Keep Git evidence views in one coarse family so switching among log/show/diff
    // cannot evade loop detection. Pathspecs remain part of the target: inspecting
    // different files is real breadth, not repeated probing of one resource.
    let is_inspection = matches!(
        subcommand.as_str(),
        "log" | "show" | "diff" | "diff-tree" | "reflog" | "status"
    );

    let mut paths = Vec::new();
    let mut revs = Vec::new();
    let mut after_double_dash = false;
    let mut skip_next = false;
    for token in tokens.iter().skip(subcommand_idx + 1) {
        if skip_next {
            skip_next = false;
            continue;
        }
        if should_skip_shell_token(token) {
            continue;
        }
        if token == "--" {
            after_double_dash = true;
            continue;
        }
        if !after_double_dash && token.starts_with('-') {
            if git_option_takes_value(token) {
                skip_next = true;
            }
            continue;
        }
        if after_double_dash || looks_like_path_token(token) {
            paths.push(normalize_path_like_token(token));
            continue;
        }
        if looks_like_git_revision_token(token) {
            revs.push(normalize_git_revision_token(token));
        }
    }
    paths.sort();
    paths.dedup();
    revs.sort();
    revs.dedup();
    if is_inspection {
        return if paths.is_empty() {
            "git:inspect".to_string()
        } else {
            format!("git:inspect:{}", paths.join(","))
        };
    }
    if !paths.is_empty() && !revs.is_empty() {
        format!("git:{subcommand}:{}#{}", revs.join(","), paths.join(","))
    } else if !paths.is_empty() {
        format!("git:{subcommand}:{}", paths.join(","))
    } else if !revs.is_empty() {
        format!("git:{subcommand}:{}", revs.join(","))
    } else {
        format!("git:{subcommand}")
    }
}

pub(super) fn find_git_subcommand_index(tokens: &[String]) -> Option<usize> {
    let mut idx = 1;
    while idx < tokens.len() {
        let token = &tokens[idx];
        if !token.starts_with('-') {
            return Some(idx);
        }
        if git_option_takes_value(token) {
            idx += 2;
        } else {
            idx += 1;
        }
    }
    None
}

pub(super) fn git_option_takes_value(token: &str) -> bool {
    matches!(
        token,
        "-C" | "-c"
            | "--git-dir"
            | "--work-tree"
            | "--format"
            | "--pretty"
            | "--grep"
            | "--author"
            | "--committer"
            | "--since"
            | "--until"
    )
}

pub(super) fn looks_like_git_revision_token(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    if token.contains("..") || token.contains("...") || token.contains("@{") {
        return true;
    }
    if matches!(
        token,
        "HEAD" | "FETCH_HEAD" | "ORIG_HEAD" | "MERGE_HEAD" | "CHERRY_PICK_HEAD"
    ) {
        return true;
    }
    let trimmed = token.trim_end_matches(['^', '~']);
    let hexish = trimmed.len() >= 7
        && trimmed
            .chars()
            .all(|ch| ch.is_ascii_hexdigit() || matches!(ch, '^' | '~' | ':'));
    if hexish {
        return true;
    }
    trimmed.starts_with("refs/")
}

pub(super) fn normalize_git_revision_token(token: &str) -> String {
    let normalized = token.trim().trim_matches(',');
    if normalized.contains("..") || normalized.contains("...") {
        let sep = if normalized.contains("...") {
            "..."
        } else {
            ".."
        };
        let mut parts: Vec<String> = normalized
            .split(sep)
            .filter(|part| !part.is_empty())
            .map(normalize_git_revision_token)
            .collect();
        parts.sort();
        parts.dedup();
        return parts.join(sep);
    }
    if normalized.eq_ignore_ascii_case("head") {
        return "HEAD".to_string();
    }
    if normalized.starts_with("HEAD@{") {
        return "HEAD@{}".to_string();
    }
    let hex_prefix: String = normalized
        .chars()
        .take_while(|ch| ch.is_ascii_hexdigit())
        .take(12)
        .collect();
    if hex_prefix.len() >= 7 {
        return hex_prefix;
    }
    normalized.to_string()
}

pub(super) fn normalize_generic_shell_segment(program: &str, tokens: &[String]) -> String {
    let mut paths = collect_shell_target_tokens(tokens, 1, true);
    if paths.is_empty() {
        program.to_string()
    } else {
        paths.sort();
        paths.dedup();
        format!("{program}:{}", paths.join(","))
    }
}

/// Checks whether a shell argument token is a "paging/window" numeric literal: pure numbers, +N/-N byte
/// offsets, sed/awk line ranges (1,40p / 40,80 / 5p / 1,$p). Such literals only describe which
/// window is read, not the target resource itself. Keeping them in the coarse signature makes every
/// round of "same file, different window" have a distinct signature, so neither coarse nor target-repeat detects the paging loop -- the same
/// rationale as read_file's offset/limit being stripped by strip_volatile_args. After stripping,
/// `tail -c +2401 f | head -c 2400` and `tail -c +2402 f | head -c 1400`
/// fold into the same signature `tail:f`, so the paging loop is caught by coarse detection. Other non-numeric literals
/// (version2, s/foo/bar/g, etc.) are unaffected.
pub(super) fn is_numeric_window_literal(token: &str) -> bool {
    if token.is_empty() {
        return true;
    }
    let body = token.trim_start_matches(['+', '-']);
    if !body.is_empty() && body.chars().all(|ch| ch.is_ascii_digit()) {
        return true;
    }
    // sed/awk line range or command suffix letter: a token counts as a window literal only if it consists of "digits + optional comma/$ + a few command
    // suffix letters"; everything else (e.g. version2) is kept.
    let mut saw_digit = false;
    for (idx, ch) in token.chars().enumerate() {
        match ch {
            '0'..='9' => saw_digit = true,
            ',' | '$' => {}
            'p' | 'd' | 'q' | 's' | 'g' | 'w' | 'a' | 'i' | 'c' if idx > 0 && saw_digit => {}
            _ => return false,
        }
    }
    saw_digit
}

pub(super) fn collect_shell_target_tokens(
    tokens: &[String],
    start: usize,
    keep_literals: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip_next = false;
    for token in tokens.iter().skip(start) {
        if skip_next {
            skip_next = false;
            continue;
        }
        if should_skip_shell_token(token) {
            continue;
        }
        if token == ">" || token == ">>" || token == "<" || token == "<<" {
            skip_next = true;
            continue;
        }
        if token.starts_with('-') {
            continue;
        }
        if looks_like_path_token(token) {
            out.push(normalize_path_like_token(token));
            continue;
        }
        if keep_literals && !is_numeric_window_literal(token) {
            out.push(token.to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

pub(super) fn should_skip_shell_token(token: &str) -> bool {
    matches!(token, "|" | ";" | "&&" | "||" | "&")
        || token.starts_with("2>")
        || token.starts_with("1>")
        || token.starts_with(">")
        || token.starts_with("<")
}

pub(super) fn looks_like_path_token(token: &str) -> bool {
    token == "."
        || token == ".."
        || token.starts_with('/')
        || token.starts_with("./")
        || token.starts_with("../")
        || token.starts_with("~/")
        || token.contains('/')
}

pub(super) fn normalize_path_like_token(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    let mut prev_slash = false;
    for ch in token.trim().chars() {
        if ch == '/' {
            if !prev_slash {
                out.push(ch);
            }
            prev_slash = true;
        } else {
            out.push(ch);
            prev_slash = false;
        }
    }
    while out.len() > 1 && out.ends_with('/') {
        out.pop();
    }
    out
}

pub(super) fn detect_tool_loop(history: &[Vec<String>], window: usize) -> bool {
    if window == 0 || history.len() < window {
        return false;
    }
    let tail = &history[history.len() - window..];
    let first = &tail[0];
    if first.is_empty() {
        return false;
    }
    if tail.iter().all(|sigs| sigs == first) {
        return true;
    }

    // Recognize short repeating cycles as well as identical rounds. Restrict
    // periods to two or three rounds to avoid treating long tasks as cycles.
    for period in 2..=3 {
        let cycle = &tail[..period];
        if cycle.iter().any(Vec::is_empty) {
            continue;
        }
        if window % period == 0 {
            // The window is exactly divisible by the period: require it to be a repetition of complete periods.
            if tail.chunks_exact(period).all(|chunk| chunk == cycle) {
                return true;
            }
        } else {
            // A partial final cycle still establishes repetition, allowing a soft
            // window shorter than two full cycles to notice a three-round pattern.
            if tail.iter().zip(cycle.iter().cycle()).all(|(a, b)| a == b) {
                return true;
            }
        }
    }
    false
}

pub(super) fn signature_set_is_execute_command_only(sigs: &[String]) -> bool {
    !sigs.is_empty() && sigs.iter().all(|sig| sig.starts_with("execute_command::"))
}

pub(super) fn detect_execute_command_coarse_loop(history: &[Vec<String>], window: usize) -> bool {
    if !detect_tool_loop(history, window) {
        return false;
    }
    let tail = &history[history.len() - window..];
    signature_set_is_execute_command_only(&tail[0])
}

/// Detect a target shared by every round in the trailing window.
///
/// Comparing target intersections catches repetition hidden by changing side calls.
/// Any empty round suppresses detection for the entire window.
pub(super) fn detect_target_repeat_loop(history: &[Vec<String>], window: usize) -> bool {
    if window < 2 || history.len() < window {
        return false;
    }
    let tail = &history[history.len() - window..];
    if tail.iter().any(Vec::is_empty) {
        return false;
    }
    let mut intersection: FxHashSet<&str> = tail[0].iter().map(String::as_str).collect();
    for round in &tail[1..] {
        let round_set: FxHashSet<&str> = round.iter().map(String::as_str).collect();
        intersection.retain(|target| round_set.contains(target));
        if intersection.is_empty() {
            return false;
        }
    }
    !intersection.is_empty()
}

pub(super) fn is_direct_file_mutation_tool(name: &str) -> bool {
    matches!(name, "apply_patch" | "write_file")
}

/// Whether the round contains a tool action counted as mutation progress.
///
/// Command intent counts when the read-only heuristic rejects it. Direct writes
/// require a mutation candidate and either a success result or a missing result.
/// Wait/status tools count only when their result contains a task-output marker.
pub(super) fn round_has_mutation(messages: &[crate::ai::history::Message]) -> bool {
    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return false;
    };
    let Some(tool_calls) = last_assistant.tool_calls.as_ref() else {
        return false;
    };
    let tool_results_by_call_id: FxHashMap<&str, &str> = messages
        .iter()
        .filter(|message| message.role == "tool")
        .filter_map(|message| {
            let call_id = message.tool_call_id.as_deref()?;
            let text = message.content.as_str().unwrap_or_default();
            Some((call_id, text))
        })
        .collect();
    tool_calls.iter().any(|tc| {
        let name = tc.function.name.as_str();
        if !MUTATION_TOOL_NAMES.contains(&name) {
            return false;
        }
        match name {
            "execute_command" => {
                // Command-session control uses a separate tool; this branch classifies
                // the submitted command's mutation intent.
                let Ok(args) =
                    serde_json::from_str::<serde_json::Value>(tc.function.arguments.as_str())
                else {
                    // Treat malformed arguments as a mutation candidate so uncertain
                    // work cannot be mistaken for read-only exploration.
                    return true;
                };
                crate::ai::tools::service::execute_command_arg(&args)
                    .map(|cmd| !execute_command_is_read_only(cmd))
                    .unwrap_or(true)
            }
            "task_wait" | "task_status" => tool_results_by_call_id
                .get(tc.id.as_str())
                .is_some_and(|text| task_tool_result_delivered_task_output(text)),
            "write_file" | "apply_patch" => {
                // Require a mutation candidate and a successful result so repeated
                // rejected writes do not reset the progress budget. Missing results
                // conservatively count as progress to avoid stopping after an unobserved edit.
                if !tool_call_is_successful_mutation_candidate(tc) {
                    return false;
                }
                match tool_results_by_call_id.get(tc.id.as_str()) {
                    Some(text) => matches!(
                        classify_tool_result_progress(text),
                        ToolResultProgressStatus::Success
                    ),
                    None => true,
                }
            }
            _ => true,
        }
    })
}

/// Delivered subagent output from task_wait/task_status is substantive task progress
/// even though it does not mutate project files.
pub(super) fn round_has_delivered_task_output(
    messages: &[crate::ai::history::Message],
) -> bool {
    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return false;
    };
    let Some(tool_calls) = last_assistant.tool_calls.as_ref() else {
        return false;
    };
    let tool_results_by_call_id: FxHashMap<&str, &str> = messages
        .iter()
        .filter(|message| message.role == "tool")
        .filter_map(|message| {
            Some((
                message.tool_call_id.as_deref()?,
                message.content.as_str().unwrap_or_default(),
            ))
        })
        .collect();
    tool_calls.iter().any(|tool_call| {
        matches!(
            tool_call.function.name.as_str(),
            "task_wait" | "task_status"
        ) && tool_results_by_call_id
            .get(tool_call.id.as_str())
            .is_some_and(|text| task_tool_result_delivered_task_output(text))
    })
}

/// Project-mutation intent for the breadth guard, excluding plan/task lifecycle
/// progress. Command effects are inferred from arguments; direct writes count
/// on success or a missing result.
pub(super) fn round_has_project_mutation(messages: &[crate::ai::history::Message]) -> bool {
    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return false;
    };
    let Some(tool_calls) = last_assistant.tool_calls.as_ref() else {
        return false;
    };
    let tool_results_by_call_id: FxHashMap<&str, &str> = messages
        .iter()
        .filter(|message| message.role == "tool")
        .filter_map(|message| {
            Some((
                message.tool_call_id.as_deref()?,
                message.content.as_str().unwrap_or_default(),
            ))
        })
        .collect();
    tool_calls.iter().any(|tool_call| {
        let (project_mutation, _) = checkpoint_tool_call_effects(tool_call);
        if !project_mutation {
            return false;
        }
        match tool_call.function.name.as_str() {
            "write_file" | "apply_patch" => tool_results_by_call_id
                .get(tool_call.id.as_str())
                .is_none_or(|text| {
                    matches!(
                        classify_tool_result_progress(text),
                        ToolResultProgressStatus::Success
                    )
                }),
            "execute_command" => true,
            _ => false,
        }
    })
}

pub(super) fn task_tool_result_delivered_task_output(text: &str) -> bool {
    text.lines()
        .any(|line| line.trim_start().starts_with("[Task: "))
}

pub(super) fn current_tool_round_messages(
    messages: &[crate::ai::history::Message],
) -> Vec<crate::ai::history::Message> {
    let Some(assistant_idx) = messages.iter().rposition(|message| {
        message.role == "assistant"
            && message
                .tool_calls
                .as_ref()
                .is_some_and(|tool_calls| !tool_calls.is_empty())
    }) else {
        return Vec::new();
    };
    let Some(tool_calls) = messages[assistant_idx].tool_calls.as_ref() else {
        return Vec::new();
    };
    let tool_call_ids: FxHashSet<&str> = tool_calls.iter().map(|tc| tc.id.as_str()).collect();
    let mut out = vec![messages[assistant_idx].clone()];
    let mut idx = assistant_idx + 1;
    while idx < messages.len() && messages[idx].role == "tool" {
        match messages[idx].tool_call_id.as_deref() {
            Some(id) if tool_call_ids.contains(id) => out.push(messages[idx].clone()),
            _ => break,
        }
        idx += 1;
    }
    out
}
