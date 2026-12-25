//! App-server protocol shared by the two external proxy backends.

pub(crate) mod events;
mod profile;
mod rpc;

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use aios_kernel::primitives::LlmReportedTokens;
use rust_tools::commonw::FastSet;
use serde_json::{Value, json};
use uuid::Uuid;

use super::backend::{BackendId, HOST_SANDBOX, ProxyLaunch};
use profile::{
    AppServerProtocol, decline_server_request, is_auth_failure, resume_missing, startup_failure,
    steer_rejection, validate_start_submission,
};
use rpc::RpcClient;

use events::{AppServerEvents, AppServerSteerResponse};
pub(crate) use profile::AppServerProfile;
pub(crate) use rpc::{AppServerError, RpcFailure};

pub(crate) struct AppServer {
    rpc: RpcClient,
    backend: BackendId,
    profile: AppServerProfile,
    cwd: PathBuf,
}

#[derive(Debug)]
pub(crate) struct AppServerThread {
    pub(crate) id: String,
    pub(crate) model: String,
    /// A resumed thread may have no reported cumulative usage at attach time.
    pub(crate) usage_baseline: Option<LlmReportedTokens>,
    paginated_history: bool,
}

#[derive(Debug)]
pub(crate) enum AppServerThreadOpen {
    Ready(AppServerThread),
    Missing(RpcFailure),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AppServerTurnId {
    pub(crate) thread_id: String,
    pub(crate) turn_id: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AppServerTurnStatus {
    InProgress,
    Completed,
    Interrupted,
    Failed,
}

#[derive(Debug)]
pub(crate) struct AppServerTurn {
    pub(crate) id: AppServerTurnId,
    pub(crate) status: AppServerTurnStatus,
    pub(crate) error: Option<String>,
}

impl AppServerTurn {
    fn decode(thread_id: &str, turn: &Value) -> Result<Self, AppServerError> {
        let status = match turn["status"].as_str() {
            Some("inProgress") => AppServerTurnStatus::InProgress,
            Some("completed") => AppServerTurnStatus::Completed,
            Some("interrupted") => AppServerTurnStatus::Interrupted,
            Some("failed") => AppServerTurnStatus::Failed,
            _ => return Err(AppServerError::Protocol("invalid turn status".into())),
        };
        Ok(Self {
            id: AppServerTurnId {
                thread_id: thread_id.to_owned(),
                turn_id: required_string(turn, "id")?.to_owned(),
            },
            status,
            error: turn["error"]["message"].as_str().map(str::to_owned),
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SteerId {
    ClientUserMessageId(String),
    SubmissionId(Uuid),
}

pub(crate) struct SteerRequest {
    id: u64,
    turn: AppServerTurnId,
    submission: SteerId,
}

impl SteerRequest {
    pub(crate) fn matches(&self, response: &AppServerSteerResponse) -> bool {
        self.id == response.id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SteerRejection {
    NoActiveTurn,
    ExpectedTurnMismatch,
    ReviewTurn,
    CompactTurn,
    ActiveTurnNotSteerable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SteerOutcome {
    /// The backend acknowledged the request. Codex user items carry the delivery ID.
    Acknowledged,
    Rejected(SteerRejection),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SteerHistory {
    Written {
        item_id: String,
        following_items: FastSet<String>,
    },
    NotWritten,
    Unknown,
}

impl AppServerError {
    pub(crate) fn rejects_input(&self) -> bool {
        matches!(self, Self::InvalidInput(_) | Self::InputRejected(_))
            || matches!(self, Self::Remote(error) if is_auth_failure(error))
    }
}

impl AppServer {
    pub(crate) async fn connect(
        backend: BackendId,
        cwd: &Path,
    ) -> Result<(Self, AppServerEvents), AppServerError> {
        let profile = backend.resolve().app_server_profile().ok_or_else(|| {
            AppServerError::InvalidInput(format!("{} has no app-server profile", backend.as_str()))
        })?;
        let cwd = cwd.canonicalize()?;
        let command = profile.command(&cwd);
        Self::initialize(backend, profile, cwd, command).await
    }

    async fn initialize(
        backend: BackendId,
        profile: AppServerProfile,
        cwd: PathBuf,
        command: Command,
    ) -> Result<(Self, AppServerEvents), AppServerError> {
        let (mut rpc, notifications) = RpcClient::spawn(command, decline_server_request)?;
        let response = match rpc
            .request(
                "initialize",
                json!({
                    "clientInfo": {"name": "a", "version": env!("CARGO_PKG_VERSION")},
                }),
            )
            .await
        {
            Ok(response) => response,
            Err(error) => {
                let stderr = rpc.startup_stderr().await;
                return Err(startup_failure(error, &stderr));
            }
        };
        required_string(&response, "userAgent")?;
        rpc.notify("initialized").await?;
        Ok((
            Self {
                rpc,
                backend,
                profile,
                cwd,
            },
            AppServerEvents::new(notifications, profile.protocol),
        ))
    }

    pub(crate) fn stderr_tail(&self) -> String {
        self.rpc.stderr_tail()
    }

    /// Only a classified lookup failure returns Missing. The caller chooses whether to start anew.
    pub(crate) async fn open_thread(
        &self,
        launch: &ProxyLaunch<'_>,
        approval_policy: Option<&Value>,
    ) -> Result<AppServerThreadOpen, AppServerError> {
        if launch.identity.backend != self.backend || launch.cwd.canonicalize()? != self.cwd {
            return Err(AppServerError::InvalidInput(
                "launch does not match the app-server backend and cwd".into(),
            ));
        }
        let backend = self.backend.resolve();
        let resume_id = launch
            .session_id
            .map(|id| {
                backend.normalize_proxy_thread_id(id).ok_or_else(|| {
                    AppServerError::InvalidInput("invalid thread ID to resume".into())
                })
            })
            .transpose()?;
        let mut params = json!({"cwd": path_text(&self.cwd)?, "sandbox": HOST_SANDBOX});
        if let Some(model) = &launch.identity.worker_model_override {
            params["model"] = json!(model);
        }
        if let Some(policy) = approval_policy {
            params["approvalPolicy"] = policy.clone();
        }
        let writable_roots = launch
            .writable_roots
            .iter()
            .filter(|root| root.is_absolute() && !root.starts_with(&self.cwd))
            .map(|root| path_text(root))
            .collect::<Result<Vec<_>, _>>()?;
        if !writable_roots.is_empty() {
            params["config"] =
                json!({"sandbox_workspace_write": {"writable_roots": writable_roots}});
        }
        let result = if let Some(id) = &resume_id {
            params["threadId"] = json!(id);
            match self.profile.protocol {
                AppServerProtocol::Codex => params["excludeTurns"] = json!(true),
                AppServerProtocol::TraeCli => params["ephemeral"] = json!(false),
            }
            match self.rpc.request("thread/resume", params).await {
                Err(AppServerError::Remote(error)) if resume_missing(&error) => {
                    return Ok(AppServerThreadOpen::Missing(error));
                }
                result => result?,
            }
        } else {
            params["ephemeral"] = json!(false);
            self.rpc.request("thread/start", params).await?
        };
        let thread = &result["thread"];
        let id = backend
            .normalize_proxy_thread_id(required_string(thread, "id")?)
            .ok_or_else(|| {
                AppServerError::Protocol("server returned an invalid thread ID".into())
            })?;
        if resume_id.as_ref().is_some_and(|expected| expected != &id) {
            return Err(AppServerError::Protocol(
                "thread/resume returned a different thread".into(),
            ));
        }
        for value in [&result, thread] {
            let cwd = Path::new(required_string(value, "cwd")?);
            if cwd != self.cwd
                && !(cwd.is_absolute() && cwd.canonicalize().is_ok_and(|path| path == self.cwd))
            {
                return Err(AppServerError::Protocol(
                    "server returned a different thread cwd".into(),
                ));
            }
        }
        if result["sandbox"]["type"] != "dangerFullAccess" || thread["ephemeral"] != false {
            return Err(AppServerError::Protocol(
                "server did not confirm a durable host-access thread".into(),
            ));
        }
        let usage_baseline = if resume_id.is_none() {
            Some(events::zero_usage())
        } else {
            result
                .pointer("/tokenUsage/total")
                .filter(|total| total.is_object())
                .map(events::usage_tokens)
        };
        Ok(AppServerThreadOpen::Ready(AppServerThread {
            id,
            model: required_string(&result, "model")?.to_owned(),
            usage_baseline,
            paginated_history: thread["historyMode"] == "paginated",
        }))
    }

    /// A matching TurnStarted event can be read before or after this response.
    pub(crate) async fn start_turn(
        &self,
        thread_id: &str,
        text: &str,
        images: &[PathBuf],
        effort: Option<&str>,
        delivery: Option<&SteerId>,
    ) -> Result<AppServerTurn, AppServerError> {
        let mut params = json!({"threadId": thread_id, "input": user_input(text, images)?});
        if let Some(effort) = effort {
            params["effort"] = json!(effort);
        }
        if let Some(id) = delivery {
            self.profile.add_input_id(&mut params, id)?;
        }
        let result = self.rpc.request("turn/start", params).await?;
        let turn = AppServerTurn::decode(thread_id, &result["turn"])?;
        if let Some(id) = delivery {
            validate_start_submission(&result, &turn.id, id)?;
        }
        Ok(turn)
    }

    /// Create an ID before sending so the caller can record the attempt durably.
    /// Each TraeCLI attempt gets a fresh ID and has its own admission result.
    pub(crate) fn new_steer_id(&self, delivery_id: &str) -> SteerId {
        self.profile.steer_id(delivery_id)
    }

    #[cfg(test)]
    pub(crate) async fn steer_turn(
        &self,
        turn: &AppServerTurnId,
        text: &str,
        images: &[PathBuf],
        id: &SteerId,
    ) -> Result<SteerOutcome, AppServerError> {
        let params = self
            .profile
            .steer_params(turn, user_input(text, images)?, id)?;
        self.decode_steer(self.rpc.request("turn/steer", params).await, turn, id)
    }

    pub(crate) fn request_steer(
        &self,
        turn: &AppServerTurnId,
        text: &str,
        images: &[PathBuf],
        submission: SteerId,
    ) -> Result<SteerRequest, AppServerError> {
        let params = self
            .profile
            .steer_params(turn, user_input(text, images)?, &submission)?;
        let id = self.rpc.request_steer(params)?;
        Ok(SteerRequest {
            id,
            turn: turn.clone(),
            submission,
        })
    }

    pub(crate) fn settle_steer(
        &self,
        request: &SteerRequest,
        response: AppServerSteerResponse,
    ) -> Result<SteerOutcome, AppServerError> {
        if !request.matches(&response) {
            return Err(AppServerError::Protocol(
                "turn/steer reply has the wrong request ID".into(),
            ));
        }
        self.decode_steer(response.result, &request.turn, &request.submission)
    }

    pub(crate) fn forget_steer(&self, request: &SteerRequest) {
        self.rpc.forget_steer(request.id);
    }

    fn decode_steer(
        &self,
        response: Result<Value, AppServerError>,
        turn: &AppServerTurnId,
        id: &SteerId,
    ) -> Result<SteerOutcome, AppServerError> {
        match response {
            Ok(result) => self.profile.steer_outcome(result, turn, id),
            // A correlated method-not-found response rejected dispatch of this request.
            Err(AppServerError::Remote(error)) if error.code == -32601 => Err(
                AppServerError::InputRejected(format!("{}: {}", error.code, error.message)),
            ),
            Err(AppServerError::Remote(error)) => match steer_rejection(&error) {
                Some(rejection) => Ok(SteerOutcome::Rejected(rejection)),
                None => Err(AppServerError::Remote(error)),
            },
            Err(error) => Err(error),
        }
    }

    pub(crate) async fn interrupt_turn(
        &self,
        turn: &AppServerTurnId,
    ) -> Result<(), AppServerError> {
        self.rpc
            .request(
                "turn/interrupt",
                json!({"threadId": turn.thread_id, "turnId": turn.turn_id}),
            )
            .await?;
        Ok(())
    }

    /// Check an ended steer turn or exhaust the thread history for an unassigned queued turn.
    pub(crate) async fn steer_history(
        &self,
        thread: &AppServerThread,
        turn_id: Option<&str>,
        delivery_id: &str,
    ) -> Result<SteerHistory, AppServerError> {
        if self.profile.protocol != AppServerProtocol::Codex {
            return Err(AppServerError::InvalidInput(
                "this backend has no client IDs in thread history".into(),
            ));
        }
        if thread.paginated_history {
            let can_retry_absent = match turn_id {
                Some(id) => self.paged_turn_finished(&thread.id, id).await?,
                None => true,
            };
            return self
                .paged_steer_history(&thread.id, turn_id, delivery_id, can_retry_absent)
                .await;
        }
        let result = self
            .rpc
            .request(
                "thread/read",
                json!({"threadId": thread.id, "includeTurns": true}),
            )
            .await?;
        let history = &result["thread"];
        if history["id"] != thread.id {
            return Err(AppServerError::Protocol(
                "thread/read returned a different thread".into(),
            ));
        }
        let mut complete = true;
        for entry in required_array(history, "turns")? {
            if turn_id.is_some_and(|id| entry["id"] != id) {
                continue;
            }
            if !entry["itemsView"].is_null() && entry["itemsView"] != "full" {
                if turn_id.is_some() {
                    return Ok(SteerHistory::Unknown);
                }
                complete = false;
                continue;
            }
            let items = required_array(entry, "items")?;
            for (index, item) in items.iter().enumerate() {
                if let Some(item_id) = matching_user_item(item, delivery_id)? {
                    let following_items = items[index + 1..]
                        .iter()
                        .filter_map(|item| item["id"].as_str().map(str::to_owned))
                        .collect();
                    return Ok(SteerHistory::Written {
                        item_id,
                        following_items,
                    });
                }
            }
            if turn_id.is_some() {
                return Ok(absent_steer_history(turn_finished(entry)));
            }
        }
        Ok(absent_steer_history(turn_id.is_none() && complete))
    }

    async fn paged_turn_finished(
        &self,
        thread_id: &str,
        turn_id: &str,
    ) -> Result<bool, AppServerError> {
        let mut params = json!({"threadId": thread_id, "sortDirection": "desc", "limit": 64});
        let mut seen_cursors = FastSet::default();
        loop {
            let page = self
                .rpc
                .request("thread/turns/list", params.clone())
                .await?;
            if let Some(turn) = required_array(&page, "data")?
                .iter()
                .find(|turn| turn["id"] == turn_id)
            {
                return Ok(turn_finished(turn));
            }
            if !advance_history_cursor(&page, &mut params, &mut seen_cursors)? {
                return Ok(false);
            }
        }
    }

    async fn paged_steer_history(
        &self,
        thread_id: &str,
        turn_id: Option<&str>,
        delivery_id: &str,
        can_retry_absent: bool,
    ) -> Result<SteerHistory, AppServerError> {
        let mut params = json!({"threadId": thread_id, "sortDirection": "desc", "limit": 64});
        if let Some(id) = turn_id {
            params["turnId"] = json!(id);
        }
        let mut seen_cursors = FastSet::default();
        let mut following_items = FastSet::default();
        loop {
            let page = self
                .rpc
                .request("thread/items/list", params.clone())
                .await?;
            for entry in required_array(&page, "data")? {
                let entry_turn = required_string(entry, "turnId")?;
                if turn_id.is_some_and(|id| entry_turn != id) {
                    continue;
                }
                let item = &entry["item"];
                if let Some(item_id) = matching_user_item(item, delivery_id)? {
                    return Ok(SteerHistory::Written {
                        item_id,
                        following_items,
                    });
                }
                // Descending order visits later items in the target turn first.
                if turn_id.is_some()
                    && let Some(id) = item["id"].as_str()
                {
                    following_items.insert(id.to_owned());
                }
            }
            if !advance_history_cursor(&page, &mut params, &mut seen_cursors)? {
                return Ok(absent_steer_history(can_retry_absent));
            }
        }
    }
}

fn absent_steer_history(can_retry_absent: bool) -> SteerHistory {
    if can_retry_absent {
        SteerHistory::NotWritten
    } else {
        SteerHistory::Unknown
    }
}

fn turn_finished(turn: &Value) -> bool {
    matches!(
        turn["status"].as_str(),
        Some("completed" | "interrupted" | "failed")
    )
}

fn advance_history_cursor(
    page: &Value,
    params: &mut Value,
    seen: &mut FastSet<String>,
) -> Result<bool, AppServerError> {
    if page.get("nextCursor") == Some(&Value::Null) {
        return Ok(false);
    }
    let cursor = required_string(page, "nextCursor")?;
    if !seen.insert(cursor.to_owned()) {
        return Err(AppServerError::Protocol(
            "history item cursor repeated".into(),
        ));
    }
    params["cursor"] = json!(cursor);
    Ok(true)
}

fn matching_user_item(item: &Value, delivery_id: &str) -> Result<Option<String>, AppServerError> {
    if required_string(item, "type")? == "userMessage" && item["clientId"] == delivery_id {
        return Ok(Some(required_string(item, "id")?.to_owned()));
    }
    Ok(None)
}

fn required_string<'a>(value: &'a Value, field: &str) -> Result<&'a str, AppServerError> {
    value[field]
        .as_str()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| AppServerError::Protocol(format!("missing or invalid {field}")))
}

fn required_array<'a>(value: &'a Value, field: &str) -> Result<&'a [Value], AppServerError> {
    value[field]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| AppServerError::Protocol(format!("missing or invalid {field}")))
}

fn path_text(path: &Path) -> Result<&str, AppServerError> {
    path.to_str()
        .ok_or_else(|| AppServerError::InvalidInput(format!("path is not UTF-8: {path:?}")))
}

fn user_input(text: &str, images: &[PathBuf]) -> Result<Vec<Value>, AppServerError> {
    let mut input = vec![json!({"type": "text", "text": text, "text_elements": []})];
    for path in images {
        if !path.is_absolute() {
            return Err(AppServerError::InvalidInput(format!(
                "image path must be absolute: {path:?}"
            )));
        }
        input.push(json!({"type": "localImage", "path": path_text(path)?}));
    }
    Ok(input)
}

#[cfg(all(test, unix))]
mod tests;
