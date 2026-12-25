// Names that only the sibling test module (`tests.rs`, `use super::*`) needs.
// Gated on `cfg(test)` so the production build sees no unused-import warnings.
#[cfg(test)]
use {
    super::compress::value_to_string,
    super::types::{Message, ROLE_INTERNAL_NOTE, SkillActivationEvent, ToolExecutionOutcome},
    crate::ai::types::ToolCall,
    connection::{open_history_db, sqlite_error},
    rustc_hash::{FxHashMap, FxHashSet},
    std::path::{Path, PathBuf},
    std::time::{Duration, Instant},
};

mod connection;
mod context;
mod metadata;
mod migrations;
mod outcomes;
mod revision;
mod rewind;
mod rollback;
mod store;
mod trim;

const STALE_PATCH_TARGETS_META_KEY: &str = "stale_patch_targets_v1";
const PROMPT_RESIDENCY_META_KEY: &str = "prompt_residency_v1";
const LLM_PRUNE_MARKS_META_KEY: &str = "llm_prune_marks_v1";
const ENCRYPTED_REASONING_REPLAY_REJECTIONS_META_KEY: &str =
    "encrypted_reasoning_replay_rejections_v1";
const LAST_ACTIVITY_META_KEY: &str = "last_activity_unix_ms";
const SESSION_MARKED_META_KEY: &str = "session_marked";
const SESSION_ARCHIVED_META_KEY: &str = "session_archived";
const SESSION_MARK_MESSAGE_META_KEY: &str = "session_mark_message";
const SESSION_SERVE_MODEL_META_KEY: &str = "serve_model";
const SESSION_SERVE_AGENT_META_KEY: &str = "serve_agent";
const SESSION_SERVE_EFFORT_META_KEY: &str = "serve_reasoning_effort";
const SESSION_SUBAGENT_BACKEND_META_KEY: &str = "session_subagent_backend";
const SESSION_SUBAGENT_MODEL_META_KEY: &str = "session_subagent_model";
const SESSION_SUBAGENT_WORKER_MODELS_META_KEY: &str = "session_subagent_worker_models";
const SESSION_SUBAGENT_KERNEL_MODEL_META_KEY: &str = "session_subagent_kernel_model";
const SESSION_DEFAULT_SKILLS_META_KEY: &str = "session_default_skills";
const SESSION_WRITE_ROOTS_META_KEY: &str = "session_write_roots";
const SESSION_CWD_META_KEY: &str = "session_cwd";

pub(super) use aios_kernel::flock::{
    delete_session_state_lock, remove_session_state_lock_entry, with_session_state_lock,
};

// Shared SQLite call surface: these
// `pub(in crate::ai)` items are what history/mod.rs, sessions.rs, blob.rs and
// checkpoint.rs reach through `super::sqlite::…`.
pub(in crate::ai) use connection::{close_cached_write_conn, sqlite_error_kind};
#[cfg(test)]
pub(in crate::ai) use context::write_context_snapshot_sqlite;
#[allow(unused_imports)]
pub(in crate::ai) use context::write_context_snapshot_sqlite_if_stamp;
#[cfg(test)]
pub(in crate::ai) use context::write_context_snapshot_sqlite_with_busy_timeout;
pub(in crate::ai) use context::{
    build_message_arr_sqlite, context_projection_within_compaction_limits_sqlite,
    read_context_history_sqlite, read_recent_messages_sqlite, read_recent_turn_window_sqlite,
    write_context_snapshot_sqlite_if_revision,
};
pub(in crate::ai) use metadata::{
    MarkMessageUpdate, add_session_write_root_sqlite, clear_session_write_roots_sqlite,
    read_first_user_prompt_sqlite, read_session_archived_sqlite, read_session_cwd_sqlite,
    read_session_list_metadata_sqlite, read_session_mark_message_sqlite,
    read_session_marked_sqlite, read_session_origin_sqlite, read_session_serve_config_sqlite,
    read_session_serve_proxy_sqlite,
    read_session_title_origin_sqlite, read_session_title_sqlite, remove_session_write_root_sqlite,
    write_session_archived_sqlite, write_session_cwd_sqlite, write_session_mark_sqlite,
    write_session_serve_config_sqlite, write_session_serve_proxy_sqlite, write_session_title_sqlite,
};
pub(in crate::ai) use metadata::{
    CodexTaskLaunch, read_codex_task_launch, read_traecli_task_sandbox, write_codex_task_launch,
    write_traecli_task_sandbox,
};
pub(in crate::ai) use outcomes::{
    ENCRYPTED_REASONING_REPLAY_REJECTIONS_MAX_ENTRIES, append_interrupted_stream_diagnostic_sqlite,
    append_skill_activation_event_sqlite, append_tool_execution_outcomes_sqlite,
    read_encrypted_reasoning_replay_rejections_sqlite, read_image_digest_sqlite,
    read_llm_prune_marks_sqlite, read_prompt_residency_sqlite, read_skill_activation_events_sqlite,
    read_stale_patch_targets_sqlite, read_tool_execution_outcomes_cached,
    read_tool_execution_outcomes_sqlite, read_existing_tool_message_ids_sqlite,
    upsert_image_digest_sqlite, write_encrypted_reasoning_replay_rejections_sqlite,
    write_llm_prune_marks_sqlite, write_prompt_residency_sqlite, write_stale_patch_targets_sqlite,
};
#[cfg(test)]
pub(in crate::ai) use revision::history_revision_cache_contains;
pub(in crate::ai) use revision::{read_history_revision, remove_history_revision_cache_entry};
pub(in crate::ai) use rewind::{
    read_rewind_ledger_messages_sqlite, with_rewind_user_messages_sqlite,
};
#[cfg(test)]
pub(in crate::ai) use rollback::restore_sqlite_after_rollback_with_transaction;
pub(in crate::ai) use rollback::{
    backup_sqlite, fork_history_for_subagent, live_rollback_transaction_is_published,
    reset_history_for_subagent, restore_sqlite_after_rollback,
    restore_staged_sqlite_after_rollback,
};
pub(in crate::ai) use store::{
    ContextHistory, SessionListMetadata, SnapshotReadMeta, SnapshotStamp, append_history_sqlite,
    append_history_sqlite_for_model, append_proxy_input_sqlite, append_proxy_reply_sqlite,
    begin_proxy_delivery_attempt, clear_proxy_delivery_attempt, coalesce_repeated_wait_wake_notes_sqlite,
    commit_proxy_steer, count_user_turns_sqlite,
    message_count_sqlite_read_only, proxy_side_note_message_id, read_all_messages_sqlite,
    read_all_messages_sqlite_read_only, read_all_messages_with_models_sqlite,
    read_assistant_reply_sqlite, read_history_with_ids_sqlite, read_last_source_model_sqlite,
    read_message_watermark_sqlite, read_previous_turn_messages_sqlite, read_proxy_delivery_attempt,
    read_proxy_delivery_reply, save_proxy_delivery_reply, settle_proxy_delivery_reply,
    read_recent_reply_candidates_sqlite, read_stored_messages_by_ids_sqlite,
    read_stored_messages_sqlite, read_stored_messages_tail_sqlite, replace_all_messages_sqlite,
    reserve_turn_index_sqlite,
};
#[cfg(feature = "serve")]
pub(in crate::ai) use store::read_proxy_delivery_prefix_id;
pub(in crate::ai) use trim::{
    clear_session_history_sqlite, remap_session_asset_paths_sqlite, truncate_messages_sqlite,
    truncate_messages_to_user_turns_sqlite,
};

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
