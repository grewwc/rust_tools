//! Read-only session tool output as quoted records and compact source locators.

use serde_json::{Value, json};

use crate::ai::types::ToolCall;
use crate::commonw::FastMap;

use super::{Message, SessionStore};

pub(in crate::ai) const BEGIN: &str = "=== BEGIN SESSION TOOL SNAPSHOT ===";
pub(in crate::ai) const END: &str = "=== END SESSION TOOL SNAPSHOT ===";
pub(in crate::ai) const RECORD_PREFIX: &str = "record: ";
pub(in crate::ai) const FORMAT: &str = "format: quoted_json_records_v2";
const LEGACY_JSON_FORMAT: &str = "format: quoted_json_records_v1";
pub(in crate::ai) const SOURCE_PREFIX: &str = "- session_snapshot_source: ";

// The one projection-only prefix emitted by execution/evidence_status.rs for
// session paths. Session tool arguments cannot receive the other annotations.
const SESSION_HISTORY_PREFIX: &str = "[reference: session-history - content read from this agent's own stored session data (a session DB, archive, or checkpoint file); it reflects a past state, not the live conversation or current filesystem]\n";

pub(in crate::ai) struct SessionSnapshotCall {
    tool: String,
    session_id: String,
}

impl SessionSnapshotCall {
    fn from_call(call: &ToolCall) -> Option<Self> {
        let tool = &call.function.name;
        if !matches!(tool.as_str(), "session_read" | "session_search") {
            return None;
        }
        let args: Value = serde_json::from_str(&call.function.arguments).ok()?;
        let session_id = args["session_id"].as_str()?;
        SessionStore::validate_session_id(session_id).ok()?;
        Some(Self {
            tool: tool.clone(),
            session_id: session_id.to_owned(),
        })
    }

    pub(in crate::ai) fn snapshot<'text>(
        &self,
        text: &'text str,
    ) -> Option<SessionSnapshot<'text>> {
        let snapshot =
            SessionSnapshot::parse(text.strip_prefix(SESSION_HISTORY_PREFIX).unwrap_or(text))?;
        (snapshot.tool == self.tool && snapshot.session_id == self.session_id).then_some(snapshot)
    }

    pub(super) fn matches_origin(&self, origin: &Value) -> bool {
        origin["source_tool"] == self.tool && origin["source_session_id"] == self.session_id
    }
}

/// Bind a result to its assistant tool batch. Reused call IDs and duplicate
/// result rows cannot authorize a source locator.
pub(in crate::ai) struct SessionSnapshotCalls(FastMap<String, SessionSnapshotCall>);

impl SessionSnapshotCalls {
    pub(in crate::ai) fn new(messages: &[Message]) -> Self {
        let mut calls = FastMap::default();
        let mut results = FastMap::default();
        let mut batch = None;
        for (index, message) in messages.iter().enumerate() {
            match message.role.as_str() {
                "assistant" => {
                    batch = Some(index);
                    for call in message.tool_calls.iter().flatten() {
                        calls
                            .entry(call.id.as_str())
                            .and_modify(|entry| *entry = None)
                            .or_insert(Some((index, call)));
                    }
                }
                "tool" => {
                    if let Some(id) = message.tool_call_id.as_deref() {
                        results
                            .entry(id)
                            .and_modify(|entry| *entry = None)
                            .or_insert(batch);
                    }
                }
                _ => batch = None,
            }
        }
        Self(
            calls
                .into_iter()
                .filter_map(|(id, call)| {
                    let (call_index, call) = call?;
                    let batch_index = results.get(id).copied().flatten()?;
                    (call_index == batch_index).then_some(())?;
                    Some((id.to_owned(), SessionSnapshotCall::from_call(call)?))
                })
                .collect(),
        )
    }

    pub(in crate::ai) fn get(&self, message: &Message) -> Option<&SessionSnapshotCall> {
        if message.role != "tool" {
            return None;
        }
        self.0.get(message.tool_call_id.as_deref()?)
    }
}

/// Keep the physical line boundary and protocol openers outside quoted data.
/// Serializing first distinguishes literal backslash sequences from escapes.
pub(in crate::ai) fn quote_json(value: &Value) -> String {
    value
        .to_string()
        .replace('<', "\\u003C")
        .replace('\u{85}', "\\u0085")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

pub(in crate::ai) struct SessionSnapshot<'a> {
    text: &'a str,
    tool: &'a str,
    session_id: &'a str,
    body: &'a str,
}

impl<'a> SessionSnapshot<'a> {
    /// Parse the wire shape. Attribution requires a matching session call.
    pub(in crate::ai) fn parse(text: &'a str) -> Option<Self> {
        let body = text.strip_prefix(BEGIN)?.strip_prefix('\n')?;
        let (tool, body) = body.strip_prefix("source_tool: ")?.split_once('\n')?;
        if !matches!(tool, "session_read" | "session_search") {
            return None;
        }
        let (session_id, body) = body.strip_prefix("source_session_id: ")?.split_once('\n')?;
        SessionStore::validate_session_id(session_id).ok()?;
        let body = body.trim_end().strip_suffix(END)?.strip_suffix('\n')?;
        if !matches!(body.lines().next()?, FORMAT | LEGACY_JSON_FORMAT)
            && !body.starts_with("provenance: Quoted read-only data; ")
        {
            return None;
        }
        Some(Self {
            text,
            tool,
            session_id,
            body,
        })
    }

    pub(in crate::ai) fn matches_projected_copy(&self, text: &str) -> bool {
        // The runtime may prefix the projection with its fixed history annotation.
        text.strip_prefix(SESSION_HISTORY_PREFIX).unwrap_or(text) == self.text
    }

    /// Preserve an orphan's bytes for archival without assigning it a source.
    pub(in crate::ai) fn looks_like_result(text: &str) -> bool {
        SessionSnapshot::parse(text.strip_prefix(SESSION_HISTORY_PREFIX).unwrap_or(text)).is_some()
    }

    pub(in crate::ai) fn records(&self) -> impl Iterator<Item = Value> + '_ {
        self.body
            .lines()
            .filter_map(|line| serde_json::from_str(line.strip_prefix(RECORD_PREFIX)?).ok())
    }

    // V1 recorded nested locators without a call binding. Its own record
    // indexes remain usable, but that older claim about another source does not.
    pub(in crate::ai) fn has_bound_nested_sources(&self) -> bool {
        self.body.lines().next() == Some(FORMAT)
    }

    pub(in crate::ai) fn origin(&self) -> Value {
        json!({"source_session_id": self.session_id, "source_tool": self.tool})
    }

    pub(in crate::ai) fn tool(&self) -> &str {
        self.tool
    }

    /// Inline locators are bounded; the saved output retains all emitted records.
    pub(in crate::ai) fn source_line(&self) -> String {
        const INLINE_LOCATORS: usize = 3;
        const INLINE_LOCATOR_BYTES: usize = 768;
        let mut locators = self.records().map(|record| {
            let mut locator = if record["canonical_index"].is_u64() {
                json!({"canonical_index": record["canonical_index"], "role": record["role"]})
            } else {
                json!({"asset_path": record["asset_path"], "source_scope": record["source_scope"]})
            };
            if self.has_bound_nested_sources() {
                for key in ["quoted_source", "archive_scope"] {
                    if let Some(value) = record.get(key) {
                        locator[key] = value.clone();
                    }
                }
            }
            locator
        });
        let mut records = Vec::new();
        let mut remaining = INLINE_LOCATOR_BYTES;
        let mut partial = false;
        for locator in &mut locators {
            let bytes = quote_json(&locator).len();
            if records.len() == INLINE_LOCATORS || bytes > remaining {
                partial = true;
                break;
            }
            remaining -= bytes;
            records.push(locator);
        }
        let mut source = self.origin();
        source["records"] = records.into();
        source["coverage"] =
            if !matches!(self.body.lines().next(), Some(FORMAT | LEGACY_JSON_FORMAT)) {
                "legacy_snapshot_without_structured_records"
            } else if partial {
                "partial_snapshot_locators"
            } else {
                "snapshot_locators"
            }
            .into();
        format!("{SOURCE_PREFIX}{}", quote_json(&source))
    }
}
