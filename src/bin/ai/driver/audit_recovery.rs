//! Recovery of `AUDIT_CHECKPOINT` records from a cut-short audit sub-agent.
//!
//! An audit child publishes report-shaped `AUDIT_CHECKPOINT:` records as it
//! progresses. When the run is cut short (hard timeout, request budget), those
//! records are the only partial conclusions available, so both recovery paths
//! share this extraction: the foreground `/audit` timeout payload and the
//! per-request wall-clock budget inside a kernel-dispatched sub-agent.
//!
//! Records stay assistant-authored and unverified: recovery republishes them
//! verbatim with an explicit label, never as verified findings.

use crate::ai::history::Message;

/// Maximum number of published audit checkpoints retained in a recovery payload.
pub(in crate::ai) const TIMEOUT_RECOVERY_MAX_CHECKPOINTS: usize = 6;
/// Per-record character cap so one runaway checkpoint cannot flood the payload.
const TIMEOUT_RECOVERY_MAX_CHECKPOINT_CHARS: usize = 600;

/// Collects the `AUDIT_CHECKPOINT:` records already published by a sub-agent that was cut short.
///
/// Recover report-shaped records for findings and completed branches alongside
/// the raw tail excerpt. Only published assistant content is scanned; reasoning
/// drafts are excluded. These records remain assistant-authored evidence.
/// Duplicates move to the newest position, and only the newest few survive so a
/// runaway auditor cannot flood the recovery payload.
pub(in crate::ai) fn extract_audit_checkpoint_records(messages: &[Message]) -> Vec<String> {
    let mut records: Vec<String> = Vec::new();
    for message in messages {
        // Assistant messages only: the audit prompt (a user message) and tool output can both
        // contain the protocol's literal placeholder record, and republishing that as a partial
        // finding would invent evidence.
        if message.role != "assistant" {
            continue;
        }
        let text = crate::ai::history::value_to_string(&message.content);
        for line in text.lines() {
            let trimmed = line.trim();
            let trimmed = ["- ", "* ", "> ", "# "]
                .iter()
                .find_map(|marker| trimmed.strip_prefix(marker))
                .map(str::trim_start)
                .unwrap_or(trimmed);
            let Some(record) = trimmed.strip_prefix("AUDIT_CHECKPOINT:") else {
                continue;
            };
            let record = record.trim();
            if record.is_empty() {
                continue;
            }
            let mut record = format!("AUDIT_CHECKPOINT: {record}");
            if record.chars().count() > TIMEOUT_RECOVERY_MAX_CHECKPOINT_CHARS {
                record = record
                    .chars()
                    .take(TIMEOUT_RECOVERY_MAX_CHECKPOINT_CHARS - 1)
                    .collect();
                record.push('…');
            }
            // Re-publishing a record moves it to the newest position, so the window below keeps
            // the checkpoints emitted closest to the cut and never evicts the freshest emission.
            if let Some(position) = records.iter().position(|existing| existing == &record) {
                records.remove(position);
            }
            records.push(record);
        }
    }
    if records.len() > TIMEOUT_RECOVERY_MAX_CHECKPOINTS {
        records.drain(..records.len() - TIMEOUT_RECOVERY_MAX_CHECKPOINTS);
    }
    records
}

/// Renders the checkpoint section of a recovery payload, or an empty string
/// when the auditor published nothing.
pub(in crate::ai) fn audit_checkpoint_section(records: &[String]) -> String {
    if records.is_empty() {
        return String::new();
    }
    format!(
        "\n## AUDIT_CHECKPOINT records (partial findings published before the cut)\n\n{}",
        records.join("\n")
    )
}

/// Final-response text for an audit sub-agent whose model request hit the
/// per-request wall-clock budget and whose forced wrap-up produced no text.
///
/// Returns `None` for non-audit agents (they keep the generic budget notice) and
/// when the auditor never published a checkpoint. The recovered text is
/// deliberately explicit that these are unverified partial records, not a
/// completed audit.
pub(in crate::ai) fn request_budget_recovery_text(
    agent_name: &str,
    messages: &[Message],
) -> Option<String> {
    if !crate::ai::driver::turn_runtime::is_evidence_gated_audit_agent(agent_name) {
        return None;
    }
    let records = extract_audit_checkpoint_records(messages);
    if records.is_empty() {
        return None;
    }
    Some(format!(
        "[subagent-request-budget] The model request exceeded its wall-clock budget before \
         producing a final answer, and the forced wrap-up produced no text. The audit did not \
         complete and no report was validated; the records below are unverified partial \
         checkpoints the auditor published before the cut. Treat them as leads to verify, not \
         as findings, and expect coverage gaps.{}\n\n\
         Inspect the persisted sub-agent history for the full partial evidence.",
        audit_checkpoint_section(&records),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn assistant_text(text: &str) -> Message {
        Message {
            role: "assistant".to_string(),
            content: Value::String(text.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn timeout_recovery_extracts_latest_published_audit_checkpoints() {
        let messages = vec![
            assistant_text("no checkpoint in this message"),
            assistant_text("AUDIT_CHECKPOINT: {\"findings\": []}"),
            assistant_text(
                "- AUDIT_CHECKPOINT: {\"findings\": [{\"severity\": \"P3\", \"title\": \"t\"}]}\n\
                 a later line without a record",
            ),
            assistant_text("AUDIT_CHECKPOINT: {\"findings\": []}"),
        ];

        let records = extract_audit_checkpoint_records(&messages);

        assert_eq!(records.len(), 2, "{records:?}");
        // The record re-published last is the freshest emission, so it must end up last instead
        // of holding the position of its first occurrence, where a window drop could evict it.
        assert_eq!(
            records[0],
            "AUDIT_CHECKPOINT: {\"findings\": [{\"severity\": \"P3\", \"title\": \"t\"}]}"
        );
        assert_eq!(records[1], "AUDIT_CHECKPOINT: {\"findings\": []}");
    }

    #[test]
    fn timeout_recovery_ignores_checkpoints_outside_assistant_messages() {
        let mut injected = assistant_text("AUDIT_CHECKPOINT: {\"findings\": []}");
        injected.role = "user".to_string();
        let messages = vec![
            injected,
            assistant_text("AUDIT_CHECKPOINT: {\"coverage_gaps\": [\"src/a.rs:1-9\"]}"),
        ];

        let records = extract_audit_checkpoint_records(&messages);

        // The audit prompt itself carries the protocol's placeholder line, so text that is not
        // the auditor's own output must never fabricate a record.
        assert_eq!(
            records,
            vec![String::from(
                "AUDIT_CHECKPOINT: {\"coverage_gaps\": [\"src/a.rs:1-9\"]}"
            )]
        );
    }

    #[test]
    fn timeout_recovery_checkpoint_window_keeps_the_freshest_emission() {
        let mut messages: Vec<Message> = (0..TIMEOUT_RECOVERY_MAX_CHECKPOINTS + 2)
            .map(|index| assistant_text(&format!("AUDIT_CHECKPOINT: {{\"i\": {index}}}")))
            .collect();
        // Re-publishing the earliest record makes it the freshest emission, so the window drop
        // has to remove an older record instead of the one published closest to the cut.
        messages.push(assistant_text("AUDIT_CHECKPOINT: {\"i\": 0}"));

        let records = extract_audit_checkpoint_records(&messages);

        assert_eq!(
            records.len(),
            TIMEOUT_RECOVERY_MAX_CHECKPOINTS,
            "{records:?}"
        );
        assert_eq!(
            records.last().map(String::as_str),
            Some("AUDIT_CHECKPOINT: {\"i\": 0}")
        );
        assert!(
            !records.iter().any(|record| record.contains("\"i\": 1")),
            "{records:?}"
        );
    }

    #[test]
    fn timeout_recovery_truncated_checkpoint_keeps_the_cap_and_marks_the_cut() {
        let long = format!("AUDIT_CHECKPOINT: {{\"title\": \"{}\"}}", "x".repeat(700));

        let records = extract_audit_checkpoint_records(&[assistant_text(&long)]);

        assert_eq!(records.len(), 1);
        assert_eq!(
            records[0].chars().count(),
            TIMEOUT_RECOVERY_MAX_CHECKPOINT_CHARS
        );
        assert!(records[0].ends_with('…'), "{}", records[0]);
    }

    #[test]
    fn request_budget_recovery_text_is_audit_only_and_requires_records() {
        let messages = vec![assistant_text("AUDIT_CHECKPOINT: {\"findings\": []}")];

        // Non-audit agents keep the generic budget notice.
        assert!(request_budget_recovery_text("build", &messages).is_none());
        // An audit that published no checkpoint has nothing to recover.
        assert!(
            request_budget_recovery_text("audit", &[assistant_text("progress prose")]).is_none()
        );

        let recovered = request_budget_recovery_text("audit", &messages).expect("recovered");
        assert!(recovered.starts_with("[subagent-request-budget]"));
        assert!(recovered.contains("unverified partial"));
        assert!(recovered.contains("AUDIT_CHECKPOINT: {\"findings\": []}"));
        // Recovery must never present itself as a completed, validated audit.
        assert!(!recovered.contains("verified findings"));
    }
}
