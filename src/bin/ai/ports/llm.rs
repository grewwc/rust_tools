// =============================================================================
// LlmClient - LLM request port
// =============================================================================
// Clients can be decorated for retry, logging, or tests without changing callers.
use std::future::Future;
use std::pin::Pin;

use crate::ai::history::Message;

/// Unified LLM request description (decoupled from `request/builder.rs` internals).
#[derive(Debug, Clone)]
pub(crate) struct LlmRequest<'a> {
    pub model: String,
    /// Borrowed message slice: the caller owns the projection, so per-request retries,
    /// middleware forwarding (`req.clone()`), and logging re-use the same buffer with
    /// zero copies instead of deep-cloning the whole `Vec<Message>` on every send.
    pub messages: &'a [Message],
    pub stream: bool,
    pub tools_enabled: bool,
    /// Receipt-free projection a budget preview prepared for exactly these
    /// inputs. The send reuses it instead of preparing the same projection
    /// again; `None` always prepares afresh.
    pub prepared: Option<&'a crate::ai::request::PreparedProjection>,
}

/// Unified LLM response handle: passes through the `reqwest::Response`.
pub(crate) struct LlmResponse {
    pub response: reqwest::Response,
}

pub(crate) trait LlmClient: Send + Sync {
    fn send<'a>(
        &'a self,
        app: &'a mut crate::ai::types::App,
        req: LlmRequest<'a>,
    ) -> Pin<
        Box<
            dyn Future<Output = Result<LlmResponse, Box<dyn std::error::Error + Send + Sync>>>
                + Send
                + 'a,
        >,
    >;
}

/// Default implementation: delegates to `request::do_request_messages` /
/// `do_request_messages_without_tools`
pub(crate) struct DefaultLlmClient;

impl LlmClient for DefaultLlmClient {
    fn send<'a>(
        &'a self,
        app: &'a mut crate::ai::types::App,
        req: LlmRequest<'a>,
    ) -> Pin<
        Box<
            dyn Future<Output = Result<LlmResponse, Box<dyn std::error::Error + Send + Sync>>>
                + Send
                + 'a,
        >,
    > {
        Box::pin(async move {
            let model = req.model.clone();
            let raw = if req.tools_enabled {
                crate::ai::request::do_request_messages(
                    app,
                    &model,
                    req.messages,
                    req.stream,
                    req.prepared,
                )
                .await
            } else {
                crate::ai::request::do_request_messages_without_tools(
                    app,
                    &model,
                    req.messages,
                    req.stream,
                    req.prepared,
                )
                .await
            }
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;
            Ok(LlmResponse { response: raw })
        })
    }
}
