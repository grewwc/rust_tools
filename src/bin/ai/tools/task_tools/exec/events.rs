use rust_tools::commonw::{FastMap, FastSet};
use serde_json::Value;

use super::ExternalSubagentSpec;

pub(in crate::ai::tools::task_tools) fn thread_started_id(event: &Value) -> Option<&str> {
    if event.get("type").and_then(Value::as_str) != Some("thread.started") {
        return None;
    }
    event.get("thread_id").and_then(Value::as_str)
}

pub(in crate::ai::tools::task_tools) fn completed_agent_message(event: &Value) -> Option<&str> {
    let item = event.get("item")?;
    if event.get("type").and_then(Value::as_str) != Some("item.completed")
        || item.get("type").and_then(Value::as_str) != Some("agent_message")
    {
        return None;
    }
    item.get("text")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
}

pub(in crate::ai::tools::task_tools) fn publish_activity(
    spec: &ExternalSubagentSpec,
    phase: &str,
    activity: &str,
) {
    if let Some(slot) = spec.phase_slot.as_ref() {
        crate::ai::driver::runtime_ctx::publish_subagent_activity_to_slot(slot, phase, activity);
    }
}

#[derive(Default)]
pub(in crate::ai::tools::task_tools) struct ActiveItems {
    identified: FastMap<String, &'static str>,
    unidentified: FastMap<&'static str, usize>,
    completed_ids: FastSet<String>,
}

impl ActiveItems {
    fn start(&mut self, value: &Value) {
        let phase = item_phase(value);
        if let Some(id) = item_id(value) {
            self.identified.insert(id.to_string(), phase);
        } else {
            // Some events omit ids, so count starts per phase to preserve
            // overlapping work without guessing which item completed.
            *self.unidentified.entry(phase).or_default() += 1;
        }
    }

    fn complete(&mut self, value: &Value) {
        if let Some(id) = item_id(value) {
            if !self.completed_ids.insert(id.to_string()) || self.identified.remove(id).is_some() {
                return;
            }
        }
        let phase = item_phase(value);
        if let Some(count) = self.unidentified.get_mut(phase)
            && *count > 0
        {
            *count -= 1;
        } else if let Some(id) = self
            .identified
            .iter()
            .find_map(|(id, active)| (*active == phase).then(|| id.clone()))
        {
            // Either event can omit the id. Consume one start in the same phase
            // while keeping unrelated and overlapping work active.
            self.identified.remove(&id);
        }
    }

    pub(in crate::ai::tools::task_tools) fn phase(&self) -> Option<&'static str> {
        // Executing work takes priority over drafting or reasoning so an
        // unrelated item cannot hide a command or tool that is still active.
        [
            "running command",
            "running tool",
            "writing response",
            "thinking",
            "working",
        ]
        .into_iter()
        .find(|phase| {
            self.identified.values().any(|active| active == phase)
                || self.unidentified.get(phase).is_some_and(|count| *count > 0)
        })
    }

    fn clear(&mut self) {
        self.identified.clear();
        self.unidentified.clear();
        self.completed_ids.clear();
    }
}

fn item_id(value: &Value) -> Option<&str> {
    value
        .get("item")
        .and_then(|item| item.get("id"))
        .or_else(|| value.get("item_id"))
        .and_then(Value::as_str)
}

/// Append one streamed event and refresh both the live phase and the
/// human-readable activity line from it.
pub(in crate::ai::tools::task_tools) fn record_event(
    spec: &ExternalSubagentSpec,
    line: &str,
    stdout: &mut String,
    active_items: &mut ActiveItems,
) {
    if let Ok(value) = serde_json::from_str::<Value>(line) {
        if let Some(kind) = value.get("type").and_then(Value::as_str) {
            let (phase, activity) = event_progress(kind, &value, active_items);
            let mut checkpoints = Vec::new();
            if let Some(text) = completed_agent_message(&value)
                && let Some(slot) = spec.phase_slot.as_ref()
            {
                let remaining = message_text(text, |summary, body| {
                    checkpoints.push((summary.to_string(), body.to_string()));
                });
                crate::ai::driver::runtime_ctx::append_subagent_completed_message_to_slot(
                    slot, &remaining,
                );
                for (summary, body) in checkpoints {
                    crate::ai::driver::runtime_ctx::publish_subagent_checkpoint_to_slot(
                        slot, &summary, &body,
                    );
                }
            }
            publish_activity(spec, phase, &activity);
        }
    }
    if !stdout.is_empty() {
        stdout.push('\n');
    }
    stdout.push_str(line);
}

/// Only complete explicit checkpoint blocks become parent progress; ordinary messages,
/// reasoning, and tool output stay out of the checkpoint carrier.
pub(in crate::ai::tools::task_tools) fn message_text(
    text: &str,
    mut checkpoint: impl FnMut(&str, &str),
) -> String {
    const OPEN: &str = "<context_checkpoint>";
    const CLOSE: &str = "</context_checkpoint>";
    let mut remaining = String::new();
    let mut cursor = text;
    while let Some(start) = cursor.find(OPEN) {
        remaining.push_str(&cursor[..start]);
        let after_open = &cursor[start + OPEN.len()..];
        let Some(end) = after_open.find(CLOSE) else {
            remaining.push_str(&cursor[start..]);
            return remaining;
        };
        let raw = after_open[..end].trim();
        let (summary, body) = raw.split_once('\n').unwrap_or((raw, ""));
        let summary = summary
            .trim()
            .strip_prefix("summary:")
            .unwrap_or(summary)
            .trim();
        let body = body.trim();
        if !summary.is_empty() && !body.is_empty() {
            checkpoint(summary, body);
        } else {
            remaining.push_str(&cursor[start..start + OPEN.len() + end + CLOSE.len()]);
        }
        cursor = &after_open[end + CLOSE.len()..];
    }
    remaining.push_str(cursor);
    remaining
}

/// Map a stream event to a coarse phase and a live activity line.
/// Activity text must differ from the phase: `SubagentProgressSnapshot::display`
/// suppresses a phase-equal activity and falls back to the legacy one-line form.
fn event_progress(
    kind: &str,
    value: &Value,
    active_items: &mut ActiveItems,
) -> (&'static str, String) {
    let item = value.get("item");
    match kind {
        "thread.started" => {
            active_items.clear();
            ("backend session started", "session started".to_string())
        }
        "turn.started" => {
            active_items.clear();
            ("thinking", "turn started".to_string())
        }
        "item.started" => {
            active_items.start(value);
            (
                active_items.phase().unwrap_or("working"),
                item.map(item_activity)
                    .unwrap_or_else(|| "item started".to_string()),
            )
        }
        "item.updated" if item.is_some_and(|item| item["type"] == "mcp_tool_call") => (
            active_items.phase().unwrap_or("running tool"),
            item.map(item_activity).unwrap_or_default(),
        ),
        "item.completed" | "item.failed" => {
            active_items.complete(value);
            (
                active_items.phase().unwrap_or("awaiting backend event"),
                if kind == "item.failed" {
                    item.map(|item| format!("failed: {}", item_activity(item)))
                        .unwrap_or_else(|| "item failed".to_string())
                } else {
                    item.map(item_completion)
                        .unwrap_or_else(|| "awaiting backend event".to_string())
                },
            )
        }
        "turn.completed" => {
            active_items.clear();
            ("finishing", "turn complete".to_string())
        }
        "error" => (
            "backend error",
            value
                .get("message")
                .and_then(Value::as_str)
                .map(|message| format!("error: {}", truncate_head(message, 80)))
                .unwrap_or_else(|| "error event".to_string()),
        ),
        _ => (
            active_items.phase().unwrap_or("working"),
            format!("event: {kind}"),
        ),
    }
}

fn item_phase(value: &Value) -> &'static str {
    match value
        .get("item")
        .and_then(|item| item.get("type"))
        .and_then(Value::as_str)
    {
        Some("reasoning") => "thinking",
        Some("agent_message") => "writing response",
        Some("command_execution") => "running command",
        Some("tool_call" | "tool_use" | "mcp_tool_call") => "running tool",
        _ => "working",
    }
}

/// Summarize a streamed item for the status line without echoing full tool
/// output. Commands keep the command; tool calls keep the tool name and a
/// compact argument preview.
pub(in crate::ai::tools::task_tools) fn item_activity(item: &Value) -> String {
    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    item_activity_for_type(item, item_type)
}

pub(in crate::ai::tools::task_tools) fn item_activity_for_type(
    item: &Value,
    item_type: &str,
) -> String {
    match item_type {
        "command_execution" => item
            .get("command")
            .and_then(Value::as_str)
            .map(|command| format!("command: {}", truncate_head(command, 80)))
            .unwrap_or_else(|| "command started".to_string()),
        "mcp_tool_call" => format!("tool {}", mcp_tool_name(item)),
        "tool_call" | "tool_use" => {
            let name = truncate_head(
                item.get("name")
                    .or_else(|| item.get("tool_name"))
                    .and_then(Value::as_str)
                    .unwrap_or("tool"),
                80,
            );
            match item_input(item) {
                Some(input) if !input.is_empty() => {
                    format!("tool {name}: {}", truncate_head(&input, 70))
                }
                _ => format!("tool {name}"),
            }
        }
        "reasoning" => "reasoning".to_string(),
        "agent_message" => "drafting response".to_string(),
        _ if item_type.is_empty() => "item started".to_string(),
        _ => format!("item: {item_type}"),
    }
}

fn item_completion(item: &Value) -> String {
    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    match item_type {
        "command_execution" => {
            let command = item
                .get("command")
                .and_then(Value::as_str)
                .map(|command| truncate_head(command, 70))
                .unwrap_or_else(|| "command".to_string());
            match item.get("exit_code").and_then(Value::as_i64) {
                Some(code) => format!("completed: {command} · exit {code}"),
                None => format!("completed: {command}"),
            }
        }
        "mcp_tool_call" => format!("completed tool {}", mcp_tool_name(item)),
        "tool_call" | "tool_use" => {
            let name = item
                .get("name")
                .or_else(|| item.get("tool_name"))
                .and_then(Value::as_str)
                .unwrap_or("tool");
            format!("completed tool {name}")
        }
        "agent_message" => "response ready".to_string(),
        "reasoning" => "reasoning complete".to_string(),
        _ => "awaiting backend event".to_string(),
    }
}

fn mcp_tool_name(item: &Value) -> String {
    let server = item["server"].as_str().unwrap_or("mcp");
    let tool = item["tool"].as_str().unwrap_or("tool");
    truncate_head(&format!("{server}.{tool}"), 80)
}

fn item_input(item: &Value) -> Option<String> {
    let value = item
        .get("input")
        .or_else(|| item.get("arguments"))
        .or_else(|| item.get("parameters"))?;
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Null => None,
        other => serde_json::to_string(other).ok(),
    }
}

/// First nonempty stdout line that does not start with `{`, if any.
pub(in crate::ai::tools::task_tools) fn stdout_hint(output: &str) -> Option<String> {
    output
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('{'))
        .map(|line| truncate_head(line, 500))
}

/// Char-boundary-safe head truncation with an ellipsis marker.
pub(in crate::ai::tools::task_tools) fn truncate_head(text: &str, max_chars: usize) -> String {
    if text.chars().count() > max_chars {
        let mut out: String = text.chars().take(max_chars).collect();
        out.push_str("...");
        out
    } else {
        text.to_string()
    }
}
