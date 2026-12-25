use serde_json::Value;

use super::super::super::{
    backend_session::looks_like_session_id,
    exec::{
        AttemptFailure, ExecExit, ExecOutcome, ExecStop,
        diagnostics::{auth_text, is_auth_error_value},
        events::{
            completed_agent_message, message_text, stdout_hint, thread_started_id, truncate_head,
        },
    },
};

pub(super) fn thread_id(event: &Value) -> Option<&str> {
    thread_started_id(event).filter(|id| looks_like_session_id(id))
}

#[derive(Default)]
struct ParsedOutput {
    outcome: ExecOutcome,
    completed: bool,
    terminal_error: Option<String>,
    diagnostic: Option<String>,
    auth_error: Option<String>,
}

fn parse_output(stdout: &str) -> ParsedOutput {
    let mut parsed = ParsedOutput::default();
    for line in stdout.lines() {
        let Ok(event) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        match event["type"].as_str() {
            Some("thread.started") if parsed.outcome.session_id.is_none() => {
                parsed.outcome.session_id = thread_id(&event).map(str::to_ascii_lowercase);
            }
            Some("item.completed") => {
                if let Some(text) = completed_agent_message(&event) {
                    let text = message_text(text, |_, _| {});
                    if !text.trim().is_empty() {
                        parsed.outcome.messages.push(text);
                    }
                }
            }
            Some("turn.started") => parsed.completed = false,
            Some("turn.completed") => {
                parsed.completed = true;
                *parsed.outcome.num_turns.get_or_insert(0) += 1;
            }
            Some(kind @ ("turn.failed" | "error")) => {
                let nested = &event["error"];
                let message = nested["message"]
                    .as_str()
                    .or_else(|| event["message"].as_str())
                    .or_else(|| nested.as_str())
                    .unwrap_or(line);
                if parsed.auth_error.is_none()
                    && (is_auth_error_value(&event) || is_auth_error_value(nested))
                {
                    parsed.auth_error = Some(message.to_owned());
                }
                if kind == "turn.failed" {
                    parsed.terminal_error = Some(message.to_owned());
                } else {
                    // Codex also emits error events while retrying within the turn.
                    parsed.diagnostic = Some(message.to_owned());
                }
            }
            _ => {}
        }
    }
    if let Some(last) = parsed.outcome.messages.last() {
        parsed.outcome.result.clone_from(last);
    }
    parsed
}

pub(super) fn verdict(mut exit: ExecExit<'_>) -> Result<ExecOutcome, AttemptFailure> {
    let mut parsed = parse_output(exit.stdout);
    let terminal = parsed.terminal_error.as_deref();
    let failure_detail = terminal.or(parsed.diagnostic.as_deref());
    let mut exit_error = exit.error("codex", |status| {
        if let Some(error) = terminal {
            return Some(format!("codex turn failed: {error}"));
        }
        if !status.success() {
            let detail = truncate_head(exit.stderr.trim(), 2_000);
            let detail = if detail.is_empty() && failure_detail.is_none() {
                stdout_hint(exit.stdout).unwrap_or_default()
            } else {
                detail
            };
            return Some(if detail.is_empty() {
                format!("codex exited with status {status}")
            } else {
                format!("codex exited with status {status}: {detail}")
            });
        }
        if !parsed.completed {
            return Some("codex produced no completed turn".to_owned());
        }
        parsed
            .outcome
            .result
            .is_empty()
            .then(|| "codex produced an empty result".to_owned())
    });
    if let (Some(message), Some(detail)) = (&mut exit_error, failure_detail)
        && !message.contains(detail)
    {
        message.push_str(": ");
        message.push_str(detail);
    }
    parsed.outcome.is_error = exit_error.is_some();
    // A terminal event, timeout, or launch record failure can follow complete
    // assistant messages. Retain them while the launch record is settling.
    exit.remember_evidence(Some(&parsed.outcome));
    if let Some(failure) = exit.record_failure("codex", exit_error.as_deref(), terminal) {
        return Err(failure);
    }
    if matches!(exit.stop, ExecStop::Cancelled) {
        return Err(AttemptFailure::permanent("codex subagent cancelled"));
    }
    let Some(message) = exit_error else {
        return Ok(parsed.outcome);
    };
    let auth_error = parsed
        .auth_error
        .as_deref()
        .or_else(|| auth_text(exit.stdout, exit.stderr));
    if let Some(detail) = auth_error {
        return Err(AttemptFailure::permanent(format!(
            "codex authentication blocked: {detail}\n\nCheck Codex sign-in and account access before rerunning."
        )));
    }
    // Any completed turn may already have performed work from this prompt.
    let retryable = parsed.outcome.num_turns.is_none()
        && match exit.stop {
            ExecStop::StartupTimeout => true,
            ExecStop::Exited => failure_detail.map_or_else(
                || {
                    exit.status.is_some_and(|status| !status.success())
                        && is_transient(exit.stderr.trim())
                },
                is_transient,
            ),
            _ => false,
        };
    Err(AttemptFailure { message, retryable })
}

fn is_transient(diagnostic: &str) -> bool {
    let diagnostic = diagnostic.to_ascii_lowercase();
    let argument_or_config_error = [
        "unexpected argument",
        "invalid argument",
        "invalid value",
        "error loading config",
        "configuration error",
        "session not found",
        "thread not found",
    ]
    .iter()
    .any(|marker| diagnostic.contains(marker));
    !argument_or_config_error
        && [
            "rate limit",
            "too many requests",
            "429 client error",
            "internal server error",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "connection reset",
            "connection refused",
            "connection closed",
            "broken pipe",
            "stream disconnected",
            "connection timed out",
            "request timed out",
        ]
        .iter()
        .any(|marker| diagnostic.contains(marker))
}
