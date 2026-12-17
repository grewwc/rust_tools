//! Task-boundary forgetting policy for request projections.
//!
//! Forgetting only removes projected bytes: canonical history and the
//! overflow/summary archives remain the recovery source. Helpers here only
//! touch request-projection messages after archival has completed.

use super::*;
use super::super::types::has_runtime_message_metadata;

/// Default number of recent real-user tasks retained verbatim by projection.
/// Older completed spans are summarized and archived at a turn boundary even
/// while the request is still below `history.max_chars`, so a long session does
/// not keep every completed task resident by default. `ai.history.keep_last`
/// overrides this value.
pub(in crate::ai) const DEFAULT_HISTORY_KEEP_LAST: usize = 4;

/// Runtime-generated notes that can be dropped from a forgotten completed
/// span. User side-notes and real user messages are never matched here; they
/// retain their normal projection protection and archive provenance.
///
/// First-use tool guidance is scoped to the current user turn: its builder
/// inspects only turn-local messages, and `ToolGuidanceFilter` already drops
/// prior-turn copies. Dropping an old copy from a forgotten span adds no
/// durable state; a later turn's first use re-emits it.
pub(in crate::ai) fn is_disposable_runtime_projection_note(message: &Message) -> bool {
    is_internal_note_role(&message.role)
        && message
            .content
            .as_str()
            .is_some_and(|text| text.starts_with("[tool_first_use_guidance name="))
}

/// Completed user tasks do not replay model reasoning into later requests.
/// Keep provider-owned exact/encrypted replay state while its message remains
/// in the projection: it is protocol state, not free-form narration, and the
/// provider contract forbids trimming it independently of the message. The
/// request layer applies the task/round replay scope to those markers, so
/// completed-task state is omitted from the destination request without
/// mutating its protocol-bearing history message.
pub(in crate::ai) fn forget_completed_task_reasoning(messages: &mut [Message]) {
    let Some(current_user) = last_real_user_index(messages) else {
        return;
    };
    for message in &mut messages[..current_user] {
        if message.role != "assistant" || has_runtime_message_metadata(message) {
            continue;
        }
        if message
            .reasoning_content
            .as_deref()
            .is_some_and(|reasoning| !is_persisted_reasoning_replay(reasoning))
        {
            message.reasoning_content = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::history::{
        is_side_note_message, is_user_input_message, runtime_synthetic_user_message,
    };

    fn message(role: &str, text: impl Into<String>) -> Message {
        Message {
            role: role.to_string(),
            content: Value::String(text.into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    fn side_note(text: &str) -> Message {
        crate::ai::driver::side_note::side_notes_to_messages(vec![
            crate::ai::driver::side_note::SideNote {
                from: "user".to_string(),
                content: text.to_string(),
                ts: 42,
                target: None,
            },
        ])
        .remove(0)
    }

    fn snapshot_files(dir: &Path) -> String {
        let mut out = String::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(path) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&path) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if let Ok(text) = std::fs::read_to_string(&path) {
                    out.push_str(&text);
                    out.push('\n');
                }
            }
        }
        out
    }

    #[test]
    fn task_boundary_forgetting_compresses_below_budget_and_keeps_side_notes() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "ai-forgetting-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let mut messages = Vec::new();
        for turn in 0..6usize {
            messages.push(message("user", format!("task input {turn}")));
            if turn == 0 {
                messages.push(side_note("Keep the original side constraint."));
                messages.push(message(
                    ROLE_INTERNAL_NOTE,
                    "[tool_first_use_guidance name=read_file]\nOld one-shot guidance.",
                ));
            }
            let mut answer = message("assistant", format!("task answer {turn}"));
            if turn == 0 || turn == 5 {
                answer.reasoning_content = Some(format!("reasoning for task {turn}"));
            }
            messages.push(answer);
        }
        // A runtime-synthetic user message is not a side-note and is dropped
        // with the completed span it belonged to.
        messages.insert(
            3,
            runtime_synthetic_user_message(Value::String(
                "[runtime queue] old synthetic handoff".to_string(),
            )),
        );
        let total_before = messages_total_chars(&messages);
        assert!(total_before < 100_000, "fixture must be below the budget");

        let outcome = compress_messages_for_context_with_outcome(
            messages,
            100_000,
            DEFAULT_HISTORY_KEEP_LAST,
            4_000,
            Some(dir.clone()),
            None,
        );
        assert!(
            !matches!(
                outcome.status,
                ContextCompressionStatus::ArchiveCommitFailed
                    | ContextCompressionStatus::MissingArchiveSink
                    | ContextCompressionStatus::SummaryUnavailable
            ),
            "forgetting must not report an archive failure: {:?}",
            outcome.status
        );

        let projected = outcome.messages;
        assert!(
            projected.iter().any(|message| {
                message
                    .content
                    .as_str()
                    .is_some_and(|text| text.starts_with("[incremental-memory-v1]"))
            }),
            "forgotten tasks must leave a source-bound summary increment"
        );
        let retained_users: Vec<String> = projected
            .iter()
            .filter(|message| is_user_input_message(message))
            .map(|message| value_to_string(&message.content))
            .collect();
        assert_eq!(retained_users.len(), DEFAULT_HISTORY_KEEP_LAST);
        assert_eq!(
            retained_users,
            vec![
                "task input 2",
                "task input 3",
                "task input 4",
                "task input 5"
            ]
        );
        assert!(
            projected
                .iter()
                .any(|message| is_side_note_message(message)
                    && value_to_string(&message.content)
                        .contains("Keep the original side constraint.")),
            "user side-notes remain protected"
        );
        assert!(
            !projected.iter().any(|message| {
                message
                    .content
                    .as_str()
                    .is_some_and(|text| text.starts_with("[tool_first_use_guidance name="))
            }),
            "old runtime guidance is disposable in a forgotten span"
        );
        assert!(
            !projected.iter().any(|message| {
                is_runtime_synthetic_user_message(message)
                    && value_to_string(&message.content).contains("old synthetic handoff")
            }),
            "runtime-synthetic user messages are not protected like side-notes"
        );
        assert!(
            projected.iter().all(|message| {
                !value_to_string(&message.content).contains("task answer 0")
                    || message.reasoning_content.is_none()
            }),
            "forgotten/earlier completed-task reasoning must not replay"
        );
        let current_answer = projected
            .iter()
            .find(|message| value_to_string(&message.content).contains("task answer 5"))
            .expect("current-task answer remains");
        assert_eq!(
            current_answer.reasoning_content.as_deref(),
            Some("reasoning for task 5")
        );

        let archived = snapshot_files(&dir);
        assert!(
            archived.contains("task input 0") && archived.contains("task answer 0"),
            "forgotten raw messages must remain recoverable from the archive"
        );
        assert!(
            archived.contains("reasoning for task 0"),
            "projection reasoning trimming must happen after archival keeps raw evidence"
        );
        assert!(
            archived.contains("Keep the original side constraint."),
            "the side-note also remains in durable evidence"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn summary_unavailable_falls_back_to_archive_pointer_and_projection_shrink() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "ai-forgetting-fallback-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut messages = Vec::new();
        for turn in 0..6usize {
            messages.push(message(
                "user",
                format!("task input {turn} {}", "x".repeat(120)),
            ));
            messages.push(message(
                "assistant",
                format!("task answer {turn} {}", "y".repeat(120)),
            ));
        }
        let before = messages_total_chars(&messages);
        let outcome = compress_messages_for_context_with_outcome(
            messages,
            100_000,
            DEFAULT_HISTORY_KEEP_LAST,
            1,
            Some(dir.clone()),
            None,
        );
        assert_eq!(outcome.status, ContextCompressionStatus::Complete);
        assert_eq!(
            outcome
                .messages
                .iter()
                .filter(|message| is_user_input_message(message))
                .count(),
            DEFAULT_HISTORY_KEEP_LAST,
            "a failed summary plan must still forget completed turns"
        );
        assert!(outcome.after_chars < before);
        assert!(
            snapshot_files(&dir).contains("task input 0"),
            "archive-pointer fallback must archive the raw older span"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disabled_compression_preserves_projection_reasoning() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mut old_answer = message("assistant", "old answer");
        old_answer.reasoning_content = Some("old completed reasoning".to_string());
        let messages = vec![
            message("user", "old task"),
            old_answer,
            message("user", "current task"),
            message("assistant", "current answer"),
        ];
        let outcome = compress_messages_for_context_with_outcome(
            messages.clone(),
            0,
            DEFAULT_HISTORY_KEEP_LAST,
            4_000,
            None,
            None,
        );
        assert_eq!(outcome.status, ContextCompressionStatus::Disabled);
        assert_eq!(outcome.messages, messages);
        assert_eq!(
            outcome.messages[1].reasoning_content.as_deref(),
            Some("old completed reasoning")
        );
    }
}