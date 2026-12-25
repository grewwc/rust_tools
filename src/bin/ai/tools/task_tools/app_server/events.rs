use aios_kernel::primitives::LlmReportedTokens;
use serde_json::Value;

use super::super::exec::events::{item_activity_for_type, truncate_head};
use super::{
    AppServerError, AppServerTurn, AppServerTurnId, AppServerTurnStatus,
    profile::AppServerProtocol,
    required_string,
    rpc::{Notification, Response, RpcNotifications},
};

#[derive(Debug)]
pub(crate) struct AppServerEvent {
    pub(crate) turn: AppServerTurnId,
    pub(crate) kind: AppServerEventKind,
}

#[derive(Debug)]
pub(crate) enum AppServerEventKind {
    TurnStarted,
    TurnCompleted {
        status: AppServerTurnStatus,
        error: Option<String>,
    },
    MessageDelta {
        item_id: String,
        delta: String,
    },
    MessageCompleted {
        item_id: String,
        text: String,
    },
    UserMessageStarted {
        item_id: String,
        client_id: Option<String>,
    },
    Activity {
        item_id: String,
        text: String,
        failed: bool,
    },
    Compaction(AppServerCompaction),
    Usage(AppServerUsage),
    Error {
        message: String,
        will_retry: bool,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AppServerCompaction {
    Waiting,
    Ready,
    Started,
    Completed,
}

#[derive(Debug)]
pub(crate) struct AppServerUsage {
    pub(crate) total: LlmReportedTokens,
    pub(crate) last: LlmReportedTokens,
    pub(crate) model: Option<String>,
}

impl AppServerUsage {
    /// A reset or missing counter leaves its delta unknown.
    pub(crate) fn delta_since(&self, previous: LlmReportedTokens) -> LlmReportedTokens {
        fn delta(current: Option<u64>, previous: Option<u64>) -> Option<u64> {
            current?.checked_sub(previous?)
        }
        LlmReportedTokens {
            prompt_tokens: delta(self.total.prompt_tokens, previous.prompt_tokens),
            completion_tokens: delta(self.total.completion_tokens, previous.completion_tokens),
            cached_prompt_tokens: delta(
                self.total.cached_prompt_tokens,
                previous.cached_prompt_tokens,
            ),
            reasoning_tokens: delta(self.total.reasoning_tokens, previous.reasoning_tokens),
        }
    }
}

pub(crate) struct AppServerEvents {
    notifications: RpcNotifications,
    protocol: AppServerProtocol,
}

pub(crate) struct AppServerSteerResponse {
    pub(super) id: u64,
    pub(super) result: Response,
}

pub(crate) enum AppServerMessage {
    Event(AppServerEvent),
    SteerResponse(AppServerSteerResponse),
}

impl AppServerEvents {
    pub(super) fn new(notifications: RpcNotifications, protocol: AppServerProtocol) -> Self {
        Self {
            notifications,
            protocol,
        }
    }

    /// Events are independent of RPC responses. Compare the whole turn ID when routing them.
    #[cfg(test)]
    pub(crate) async fn next(&mut self) -> Result<AppServerEvent, AppServerError> {
        loop {
            if let AppServerMessage::Event(event) = self.next_message().await? {
                return Ok(event);
            }
        }
    }

    pub(crate) async fn next_message(&mut self) -> Result<AppServerMessage, AppServerError> {
        loop {
            match self.notifications.next().await? {
                Notification::Event { method, params } => {
                    if let Some(event) = self.decode(&method, params)? {
                        return Ok(AppServerMessage::Event(event));
                    }
                }
                Notification::SteerResponse { id, response } => {
                    return Ok(AppServerMessage::SteerResponse(AppServerSteerResponse {
                        id,
                        result: response,
                    }));
                }
            }
        }
    }

    fn decode(
        &self,
        method: &str,
        params: Value,
    ) -> Result<Option<AppServerEvent>, AppServerError> {
        use AppServerEventKind::*;
        if matches!(method, "turn/started" | "turn/completed") {
            let turn =
                AppServerTurn::decode(required_string(&params, "threadId")?, &params["turn"])?;
            let in_progress = turn.status == AppServerTurnStatus::InProgress;
            let kind = match (method, in_progress) {
                ("turn/started", true) => TurnStarted,
                ("turn/completed", false) => TurnCompleted {
                    status: turn.status,
                    error: turn.error,
                },
                _ => {
                    return Err(AppServerError::Protocol(format!(
                        "{method} has an invalid turn status"
                    )));
                }
            };
            return Ok(Some(AppServerEvent {
                turn: turn.id,
                kind,
            }));
        }
        let kind = match method {
            "item/agentMessage/delta" => MessageDelta {
                item_id: required_string(&params, "itemId")?.to_owned(),
                delta: params["delta"]
                    .as_str()
                    .ok_or_else(|| AppServerError::Protocol("missing agent message delta".into()))?
                    .to_owned(),
            },
            "item/started" | "item/completed" => {
                let Some(item) =
                    item_event(&params["item"], method == "item/started", self.protocol)?
                else {
                    return Ok(None);
                };
                item
            }
            "thread/compacted" => Compaction(AppServerCompaction::Completed),
            "queue/status"
                if self.protocol == AppServerProtocol::TraeCli
                    && params["operation"] == "contextCompaction" =>
            {
                Compaction(match params["state"].as_str() {
                    Some("queued" | "waiting") => AppServerCompaction::Waiting,
                    Some("ready") => AppServerCompaction::Ready,
                    _ => return Ok(None),
                })
            }
            "thread/tokenUsage/updated" => Usage(AppServerUsage {
                total: usage_tokens(&params["tokenUsage"]["total"]),
                last: usage_tokens(&params["tokenUsage"]["last"]),
                model: params["context"]["model"].as_str().map(str::to_owned),
            }),
            "error" => Error {
                message: required_string(&params["error"], "message")?.to_owned(),
                will_retry: params["willRetry"].as_bool().unwrap_or(false),
            },
            _ => return Ok(None),
        };
        Ok(Some(AppServerEvent {
            turn: AppServerTurnId {
                thread_id: required_string(&params, "threadId")?.to_owned(),
                turn_id: required_string(&params, "turnId")?.to_owned(),
            },
            kind,
        }))
    }
}

fn item_event(
    item: &Value,
    started: bool,
    protocol: AppServerProtocol,
) -> Result<Option<AppServerEventKind>, AppServerError> {
    use AppServerEventKind::*;
    let id = || required_string(item, "id").map(str::to_owned);
    let kind = match item["type"].as_str() {
        Some("agentMessage") if !started => MessageCompleted {
            item_id: id()?,
            text: item["text"]
                .as_str()
                .ok_or_else(|| AppServerError::Protocol("missing completed agent text".into()))?
                .to_owned(),
        },
        Some("userMessage")
            if started
                || (protocol == AppServerProtocol::Codex && item["clientId"].is_string()) =>
        {
            UserMessageStarted {
                item_id: id()?,
                client_id: (protocol == AppServerProtocol::Codex)
                    .then(|| item["clientId"].as_str().map(str::to_owned))
                    .flatten(),
            }
        }
        Some("contextCompaction") => Compaction(if started {
            AppServerCompaction::Started
        } else {
            AppServerCompaction::Completed
        }),
        Some(kind @ ("commandExecution" | "fileChange" | "mcpToolCall")) => {
            let failed = !started
                && (matches!(item["status"].as_str(), Some("failed" | "declined"))
                    || item["exitCode"].as_i64().is_some_and(|code| code != 0));
            if !started && !failed {
                return Ok(None);
            }
            let text = match kind {
                "commandExecution" => item_activity_for_type(item, "command_execution"),
                "mcpToolCall" => item_activity_for_type(item, "mcp_tool_call"),
                _ => item["changes"][0]["path"]
                    .as_str()
                    .map(|path| format!("file change: {}", truncate_head(path, 80)))
                    .unwrap_or_else(|| "file change".to_owned()),
            };
            Activity {
                item_id: id()?,
                text,
                failed,
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(kind))
}

pub(super) fn usage_tokens(value: &Value) -> LlmReportedTokens {
    LlmReportedTokens {
        prompt_tokens: value["inputTokens"].as_u64(),
        completion_tokens: value["outputTokens"].as_u64(),
        cached_prompt_tokens: value["cachedInputTokens"].as_u64(),
        reasoning_tokens: value["reasoningOutputTokens"].as_u64(),
    }
}

pub(super) fn zero_usage() -> LlmReportedTokens {
    LlmReportedTokens {
        prompt_tokens: Some(0),
        completion_tokens: Some(0),
        cached_prompt_tokens: Some(0),
        reasoning_tokens: Some(0),
    }
}
