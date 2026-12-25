use super::super::*;
use crate::ai::{cli::ParsedCli, types::AppConfig};
use std::path::PathBuf;
use std::sync::{Arc, atomic::AtomicBool};

pub(crate) fn test_app() -> App {
    App {
        cli: ParsedCli::default(),
        scoped_preflight_required: Vec::new(),
        hooks: Default::default(),
        config: AppConfig {
            api_key: String::new(),
            base_history_file: PathBuf::new(),
            history_file: PathBuf::new(),
            endpoint: String::new(),
            vl_default_model: String::new(),
            history_max_chars: 0,
            history_keep_last: 0,
            history_summary_max_chars: 0,
            intent_model: None,
        },
        session_id: String::new(),
        session_history_file: PathBuf::new(),
        active_persona: crate::ai::persona::default_persona(),
        client: reqwest::Client::builder().build().unwrap(),
        current_model: String::new(),
        current_agent: String::new(),
        session_default_subagent_backend: Default::default(),
        session_default_subagent_worker_models: Default::default(),
        session_default_kernel_subagent_model: None,
        session_default_skills: Vec::new(),
        current_agent_manifest: None,
        pending_files: None,
        forced_skills: Vec::new(),
        forced_skill_source: None,
        pending_skill_continuation: None,
        forced_question: None,
        attached_image_files: Vec::new(),
        shutdown: Arc::new(AtomicBool::new(false)),
        streaming: Arc::new(AtomicBool::new(false)),
        cancel_stream: Arc::new(AtomicBool::new(false)),
        ignore_next_prompt_interrupt: false,
        prompt_editor: None,
        agent_context: None,
        last_skill_bias: None,
        os: crate::ai::driver::new_local_kernel(),
        agent_reload_counter: None,
        observers: vec![Box::new(
            crate::ai::driver::thinking::ThinkingOrchestrator::new(),
        )],
        last_known_prompt_tokens: None,
        last_known_cached_prompt_tokens: None,
        goal_mode: None,
        proxy_mode: None,
        last_turn_had_tool_calls: false,
        last_turn_interrupted: false,
        prune_marks: Default::default(),
        turn_reasoning_items: Default::default(),
        turn_tool_errors: Default::default(),
        stale_patch_targets: Default::default(),
        tool_middlewares: Vec::new(),
        llm_middlewares: Vec::new(),
    }
}
pub(super) fn first_openai_vl_model_name() -> Option<String> {
    crate::ai::model_names::all()
        .iter()
        .find(|m| m.adapter == crate::ai::provider::ApiProvider::OpenAi && m.is_vl)
        .map(|m| m.name.clone())
}

pub(super) fn first_alibaba_vl_model_name() -> Option<String> {
    crate::ai::model_names::all()
        .iter()
        .find(|m| m.adapter == crate::ai::provider::ApiProvider::Alibaba && m.is_vl)
        .map(|m| m.name.clone())
}

/// Attribute-based discovery: finds the first registry **key** whose model
/// definition satisfies `predicate`. Returns `None` when no entry matches;
/// callers decide how to handle a missing fixture.
pub(super) fn first_model_key_where(
    predicate: impl Fn(&crate::ai::model_names::ModelDef) -> bool,
) -> Option<String> {
    crate::ai::model_names::all()
        .iter()
        .find(|m| predicate(m))
        .map(|m| m.key.clone())
}
pub(super) fn test_attachment_assets_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ai-reference-assets-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub(super) fn write_image_snapshot(
    assets_dir: &std::path::Path,
    name: &str,
    bytes: &[u8],
) -> String {
    let dir = assets_dir
        .join("attachments")
        .join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
}
