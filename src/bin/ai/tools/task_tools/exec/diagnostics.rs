use std::sync::LazyLock;

use serde_json::Value;

pub(in crate::ai::tools::task_tools) const LEGACY_AUTH_MARKERS: &[&str] = &[
    "unauthorized",
    "authentication failed",
    "authentication error",
    "not logged in",
    "login required",
    "please log in",
    "please login",
    "invalid api key",
    "missing api key",
];

pub(in crate::ai::tools::task_tools) const ERROR_CODE_FIELDS: &[&str] =
    &["code", "status", "status_code", "statusCode"];

pub(in crate::ai::tools::task_tools) fn is_auth_error_value(value: &Value) -> bool {
    value
        .as_str()
        .or_else(|| value.get("message").and_then(Value::as_str))
        .is_some_and(is_auth_message)
        || ERROR_CODE_FIELDS
            .iter()
            .filter_map(|field| value.get(field))
            .chain(value.get("type"))
            .any(|code| {
                matches!(code.as_u64(), Some(401 | 403))
                    || code.as_str().is_some_and(|code| {
                        let code = code.trim().to_ascii_lowercase().replace(['_', '-'], " ");
                        matches!(code.as_str(), "forbidden" | "unauthenticated")
                            || is_auth_message(&code)
                    })
            })
}

pub(in crate::ai::tools::task_tools) fn is_auth_message(message: &str) -> bool {
    static HTTP_AUTH_STATUS: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            r"(?x)
            ^\s*(?:401|403)(?:\s*$|\s*:|\s+(?:client\s+error|unauthorized|forbidden)\b)
            | \b(?:http(?:/\d+(?:\.\d+)?)?(?:\s+(?:status|error))?|status|response|error|returned|failed\s+with)
              (?:\s+code)?\s*[:=]?\s*(?:401|403)\b",
        )
        .expect("valid HTTP authentication status regex")
    });
    let message = message.to_ascii_lowercase();
    LEGACY_AUTH_MARKERS
        .iter()
        .chain(&[
            "access denied",
            "cannot obtain login state",
            "failed to get login state",
            "无法获取登陆态",
            "无法获取登录态",
            "无法获取登陆状态",
            "无法获取登录状态",
        ])
        .any(|marker| message.contains(marker))
        || HTTP_AUTH_STATUS.is_match(&message)
}

pub(in crate::ai::tools::task_tools) fn auth_text<'a>(
    stdout: &'a str,
    stderr: &'a str,
) -> Option<&'a str> {
    stderr
        .lines()
        .chain(stdout.lines())
        .map(str::trim)
        .filter(|line| !line.starts_with('{'))
        .find(|line| is_auth_message(line))
}
