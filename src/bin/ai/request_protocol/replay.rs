//! Preserve Responses item boundaries without persisting a second copy of model output.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const LAYOUT: &str = "_aios_responses_layout_v1";

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Slot {
    Reasoning(String),
    Message { bytes: usize, digest: [u8; 32] },
    Call(String),
}

#[derive(Default)]
pub(in crate::ai) struct OutputLayout(BTreeMap<u64, Slot>);

impl OutputLayout {
    pub(in crate::ai) fn record(&mut self, index: u64, item: &Value) {
        let slot = match item["type"].as_str() {
            Some("reasoning") => {
                Slot::Reasoning(item["id"].as_str().unwrap_or_default().to_owned())
            }
            Some("function_call" | "function") => {
                let Some(id) = item["call_id"].as_str() else {
                    return;
                };
                Slot::Call(id.to_owned())
            }
            Some("message") => {
                let mut text = String::new();
                super::append_responses_output_item_text(&mut text, item);
                if text.is_empty() {
                    return;
                }
                Slot::Message {
                    bytes: text.len(),
                    digest: Sha256::digest(text.as_bytes()).into(),
                }
            }
            _ => return,
        };
        self.0.insert(index, slot);
    }

    pub(in crate::ai) fn attach(&self, items: &mut Vec<Value>) {
        // The legacy representation already describes reasoning -> narration -> calls.
        let mut phase = 0;
        let mut message_seen = false;
        let mut reasoning = items.iter();
        let needs_layout = self.0.values().any(|slot| {
            let rank = match slot {
                Slot::Reasoning(id) => {
                    if reasoning
                        .next()
                        .is_none_or(|r| r["id"].as_str().unwrap_or_default() != id)
                    {
                        return true;
                    }
                    0
                }
                Slot::Message { .. } if message_seen => return true,
                Slot::Message { .. } => {
                    message_seen = true;
                    1
                }
                Slot::Call(_) => 2,
            };
            let backward = rank < phase;
            phase = rank;
            backward
        });
        if needs_layout {
            items.push(json!({ LAYOUT: self.0.values().collect::<Vec<_>>() }));
        }
    }
}

pub(in crate::ai) fn split_layout(items: &[Value]) -> (&[Value], Option<&Value>) {
    if let Some((last, rest)) = items.split_last()
        && last.get("type").is_none()
        && let Some(layout) = last.get(LAYOUT)
    {
        (rest, Some(layout))
    } else {
        (items, None)
    }
}

pub(in crate::ai) fn restore_layout(items: &mut Vec<Value>, layout: &Value) {
    items.push(json!({ LAYOUT: layout }));
}

/// Only reorder items still owned by the current projection. If narration was
/// folded or a call was removed, never resurrect content from the old response.
pub(in crate::ai) fn ordered_input(layout: &Value, projected: &[Value]) -> Option<Vec<Value>> {
    let slots: Vec<Slot> = serde_json::from_value(layout.clone()).ok()?;
    let mut used = vec![false; projected.len()];
    let mut text = "";
    for (i, item) in projected.iter().enumerate() {
        if item["role"] == "assistant" {
            let parts = item["content"].as_array()?;
            if parts.len() != 1 || parts[0]["type"] != "output_text" {
                return None;
            }
            text = parts[0]["text"].as_str()?;
            used[i] = true;
        }
    }
    let mut out = Vec::new();
    for slot in slots {
        match slot {
            Slot::Message { bytes, digest } => {
                let (part, rest) = text.split_at_checked(bytes)?;
                if Sha256::digest(part.as_bytes()).as_slice() != digest {
                    return None;
                }
                out.push(
                    json!({"role":"assistant", "content":[{"type":"output_text","text":part}]}),
                );
                text = rest;
            }
            Slot::Reasoning(id) => {
                if let Some((i, item)) = projected.iter().enumerate().find(|(i, item)| {
                    !used[*i]
                        && item["type"] == "reasoning"
                        && item["id"].as_str().unwrap_or_default() == id
                }) {
                    out.push(item.clone());
                    used[i] = true;
                }
            }
            Slot::Call(id) => {
                let (i, item) = projected.iter().enumerate().find(|(i, item)| {
                    !used[*i] && item["type"] == "function_call" && item["call_id"] == id
                })?;
                out.push(item.clone());
                used[i] = true;
            }
        }
    }
    (text.is_empty() && used.into_iter().all(|v| v)).then_some(out)
}
