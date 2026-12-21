//! OpenAI protocol adapter.
//!
//! The default implementation is the generic behavior of the "OpenAI-compatible family" (top-level `reasoning_effort`, no extended
//! fields). Wire encoding of the thinking switch is handled uniformly by the `thinking` dialect module per endpoint/model;
//! this adapter does not take part in thinking fields.

use crate::ai::config_schema::AiConfig;

use super::{OPENAI_DEFAULT_ENDPOINT, ProviderAdapter};

pub(super) struct OpenAiAdapter;

impl ProviderAdapter for OpenAiAdapter {
    fn label(&self) -> &'static str {
        "openai"
    }

    fn default_endpoint(&self) -> &'static str {
        OPENAI_DEFAULT_ENDPOINT
    }

    fn api_key_candidates(&self) -> &'static [&'static str] {
        &[
            AiConfig::MODEL_OPENAI_API_KEY,
            AiConfig::MODEL_OPENROUTER_API_KEY,
            AiConfig::MODEL_API_KEY,
        ]
    }
}
