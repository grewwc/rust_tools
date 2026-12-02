// =============================================================================
// Middleware - middleware abstractions (the global decoupling core)
// =============================================================================
// Unified middleware model: any cross-cutting concern (logging, audit, rate
// limiting, retry, sensitive-word filtering, compression policy, ...) is
// composed onto the ports through decorators, without touching the hardcoded
// driver / request / history paths.
//
// Two-layer model (deliberately separate, not merged):
// - RequestMiddleware (request.rs)       : decorates `ports::LlmClient::send`, for retry / circuit-breaking / mock LLM calls
// - ToolMiddleware    (tool.rs)          : decorates `ports::ToolExecutor::execute`, for auth / audit of tool calls
// Composition goes through port decorators, keeping concerns separated: the LLM and tool layers can be tested and replaced independently.
//
// Inspired by tower::Layer + axum::middleware, but with zero external dependencies and sync/async compatibility.

pub(crate) mod request;
pub(crate) mod tool;

#[cfg(test)]
pub(crate) mod test_util;

#[allow(unused_imports)]
pub(crate) use request::RequestMiddleware;
#[allow(unused_imports)]
pub(crate) use tool::ToolMiddleware;
