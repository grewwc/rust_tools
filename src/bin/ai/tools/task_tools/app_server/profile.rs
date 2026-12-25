use std::{path::Path, process::Command};

use serde_json::{Value, json};
use uuid::Uuid;

use super::super::exec::diagnostics::{is_auth_error_value, is_auth_message};
use super::{AppServerError, AppServerTurnId, RpcFailure, SteerId, SteerOutcome, SteerRejection};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AppServerProtocol {
    Codex,
    TraeCli,
}

#[derive(Clone, Copy)]
pub(crate) struct AppServerProfile {
    pub(super) protocol: AppServerProtocol,
    binary: fn() -> String,
}

impl AppServerProfile {
    pub(in crate::ai::tools::task_tools) const fn codex(binary: fn() -> String) -> Self {
        Self {
            protocol: AppServerProtocol::Codex,
            binary,
        }
    }

    pub(in crate::ai::tools::task_tools) const fn traecli(binary: fn() -> String) -> Self {
        Self {
            protocol: AppServerProtocol::TraeCli,
            binary,
        }
    }

    pub(super) fn command(self, cwd: &Path) -> Command {
        let mut command = Command::new((self.binary)());
        self.configure(&mut command, cwd);
        command
    }

    pub(super) fn configure(self, command: &mut Command, cwd: &Path) {
        command
            .args(["app-server", "--listen", "stdio://"])
            .current_dir(cwd)
            .env(crate::ai::write_roots::AGENT_COMMAND_ENV, "1");
        match self.protocol {
            AppServerProtocol::Codex => {
                command.args(["--disable", "multi_agent", "--disable", "multi_agent_v2"]);
            }
            AppServerProtocol::TraeCli => {
                command.args(["--session-source", "exec"]);
            }
        }
    }

    pub(super) fn steer_id(self, delivery_id: &str) -> SteerId {
        match self.protocol {
            AppServerProtocol::Codex => SteerId::ClientUserMessageId(delivery_id.to_owned()),
            AppServerProtocol::TraeCli => SteerId::SubmissionId(Uuid::new_v4()),
        }
    }

    pub(super) fn steer_params(
        self,
        turn: &AppServerTurnId,
        input: Vec<Value>,
        id: &SteerId,
    ) -> Result<Value, AppServerError> {
        let mut params =
            json!({"threadId": turn.thread_id, "expectedTurnId": turn.turn_id, "input": input});
        self.add_input_id(&mut params, id)?;
        Ok(params)
    }

    pub(super) fn add_input_id(
        self,
        params: &mut Value,
        id: &SteerId,
    ) -> Result<(), AppServerError> {
        match (self.protocol, id) {
            (AppServerProtocol::Codex, SteerId::ClientUserMessageId(id))
                if !id.trim().is_empty() =>
            {
                params["clientUserMessageId"] = json!(id);
            }
            (AppServerProtocol::TraeCli, SteerId::SubmissionId(id)) => {
                params["submissionId"] = json!(id.to_string());
            }
            _ => {
                return Err(AppServerError::InvalidInput(
                    "invalid submission ID for this backend".into(),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn steer_outcome(
        self,
        result: Value,
        turn: &AppServerTurnId,
        id: &SteerId,
    ) -> Result<SteerOutcome, AppServerError> {
        if let SteerId::SubmissionId(id) = id {
            let submission = matching_submission(&result, *id)?;
            let outcome = submission["outcome"].as_str();
            let kind = submission["rejectionKind"].as_str();
            if outcome == Some("rejected")
                && let Some(rejection) = rejection_from_kind(kind, submission["turnKind"].as_str())
            {
                return Ok(SteerOutcome::Rejected(rejection));
            }
            if outcome == Some("rejected") {
                return Err(AppServerError::InputRejected(
                    kind.unwrap_or("unknown").to_owned(),
                ));
            }
            if outcome != Some("steered") {
                return Err(AppServerError::Protocol(format!(
                    "turn/steer submission outcome {} ({})",
                    outcome.unwrap_or("missing"),
                    kind.unwrap_or("no rejection kind"),
                )));
            }
            if submission["turnId"] != turn.turn_id {
                return Err(AppServerError::Protocol(
                    "turn/steer submission returned a different turn".into(),
                ));
            }
        }
        if result["turnId"] != turn.turn_id {
            return Err(AppServerError::Protocol(
                "turn/steer returned a different turn".into(),
            ));
        }
        Ok(SteerOutcome::Acknowledged)
    }
}

pub(super) fn validate_start_submission(
    result: &Value,
    turn: &AppServerTurnId,
    id: &SteerId,
) -> Result<(), AppServerError> {
    if let SteerId::SubmissionId(id) = id {
        let submission = matching_submission(result, *id)?;
        if submission["outcome"] == "rejected" {
            return Err(AppServerError::InputRejected(
                submission["rejectionKind"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_owned(),
            ));
        }
        if submission["outcome"] != "started" || submission["turnId"] != turn.turn_id {
            return Err(AppServerError::Protocol(
                "turn/start returned an invalid admission result".into(),
            ));
        }
    }
    Ok(())
}

fn matching_submission(result: &Value, id: Uuid) -> Result<&Value, AppServerError> {
    let submission = &result["submissionResult"];
    if submission["submissionId"]
        .as_str()
        .and_then(|value| Uuid::try_parse(value).ok())
        != Some(id)
    {
        return Err(AppServerError::Protocol(
            "app-server returned a different submission ID".into(),
        ));
    }
    Ok(submission)
}

pub(super) fn is_auth_failure(error: &RpcFailure) -> bool {
    matches!(error.code, 401 | 403)
        || is_auth_message(&error.message)
        || is_auth_error_value(&error.data)
}

pub(super) fn resume_missing(error: &RpcFailure) -> bool {
    if is_auth_failure(error) {
        return false;
    }
    let text = error.message.to_ascii_lowercase();
    [
        "no rollout found for thread id",
        "no rollout found for conversation id",
        "no session found to resume",
        "no saved session found with id",
    ]
    .iter()
    .any(|marker| text.contains(marker))
        || ["thread not found", "no thread with id"]
            .iter()
            .any(|marker| {
                text == *marker
                    || text
                        .strip_prefix(marker)
                        .is_some_and(|rest| rest.starts_with(':'))
            })
        || error.data["reason"] == "threadNotFound"
}

pub(super) fn steer_rejection(error: &RpcFailure) -> Option<SteerRejection> {
    use SteerRejection::*;
    if is_auth_failure(error) {
        return None;
    }
    let text = error.message.to_ascii_lowercase();
    if text.contains("no active turn to steer") {
        return Some(NoActiveTurn);
    }
    if text.contains("expected active turn id") || text.contains("expected turn id mismatch") {
        return Some(ExpectedTurnMismatch);
    }
    if text.contains("cannot steer a review turn") {
        return Some(ReviewTurn);
    }
    if text.contains("cannot steer a compact turn") {
        return Some(CompactTurn);
    }
    rejection_from_kind(
        error.data["rejectionKind"]
            .as_str()
            .or_else(|| error.data["reason"].as_str()),
        error.data["turnKind"].as_str(),
    )
}

fn rejection_from_kind(kind: Option<&str>, turn_kind: Option<&str>) -> Option<SteerRejection> {
    use SteerRejection::*;
    match kind? {
        "noActiveTurn" => Some(NoActiveTurn),
        "expectedTurnMismatch" | "staleTurn" | "superseded" => Some(ExpectedTurnMismatch),
        "reviewTurn" => Some(ReviewTurn),
        "compactTurn" | "compacting" => Some(CompactTurn),
        "activeTurnNotSteerable" => Some(match turn_kind {
            Some("review") => ReviewTurn,
            Some("compact") => CompactTurn,
            _ => ActiveTurnNotSteerable,
        }),
        _ => None,
    }
}

pub(super) fn startup_failure(error: AppServerError, stderr: &str) -> AppServerError {
    if let AppServerError::Remote(failure) = &error {
        return if failure.code == -32601 && !is_auth_failure(failure) {
            AppServerError::Unsupported(failure.message.clone())
        } else {
            error
        };
    }
    if let Some(line) = stderr.lines().find(|line| is_auth_message(line)) {
        return AppServerError::Transport(format!("{error}: {}", line.trim()));
    }
    if let Some(line) = stderr.lines().find(|line| {
        let text = line.to_ascii_lowercase();
        ["app-server", "--listen", "--session-source"]
            .iter()
            .any(|option| text.contains(option))
            && [
                "unrecognized subcommand",
                "unknown command",
                "unexpected argument",
            ]
            .iter()
            .any(|marker| text.contains(marker))
    }) {
        return AppServerError::Unsupported(line.trim().to_owned());
    }
    error
}

pub(super) fn decline_server_request(method: &str) -> Option<Value> {
    Some(match method {
        "item/commandExecution/requestApproval" | "item/fileChange/requestApproval" => {
            json!({"decision": "decline"})
        }
        "execCommandApproval" | "applyPatchApproval" => {
            json!({"decision": {"denied": {"rejection": "No approval was granted"}}})
        }
        "item/permissions/requestApproval" => json!({"permissions": {}, "scope": "turn"}),
        "mcpServer/elicitation/request" => json!({"action": "decline"}),
        "item/tool/requestUserInput" => json!({"answers": {}}),
        _ => return None,
    })
}
