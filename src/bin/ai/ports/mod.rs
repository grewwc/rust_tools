// =============================================================================
// Ports - core domain ports (Ports & Adapters / Hexagonal)
// =============================================================================
// Defines every outbound-dependency abstraction for the AI runtime (History,
// LLM, Stream, Tool) so the driver / pipeline depend only on traits, never on
// concrete implementations. Any implementation can be swapped, decorated, or
// mocked through the middleware chain, which keeps things extensible and
// testable.
//
// Design principles:
// - traits live in core, impls live in each subsystem (history, request, stream, tools...)
// - stay minimal, object-safe, and avoid leaking storage/protocol details
// - provide a single mounting point for middleware

pub(crate) mod history;
pub(crate) mod llm;
pub(crate) mod stream;
pub(crate) mod tool;

#[allow(unused_imports)]
pub(crate) use history::{DefaultHistoryStore, HistoryStore};
#[allow(unused_imports)]
pub(crate) use llm::{DefaultLlmClient, LlmClient, LlmRequest, LlmResponse};
#[allow(unused_imports)]
pub(crate) use tool::{ToolExecOutput, ToolExecutor};
