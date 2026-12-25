use std::io;

use rust_tools::commonw::{FastMap, FastSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ai::{
    background,
    history::ProxyReplyMetadata,
    tools::task_tools::{ProxyOutputMode, ProxyTranscript},
};

use super::{print_line, sanitize_for_terminal};

#[derive(Clone, Deserialize, Serialize)]
enum Piece {
    Text {
        item: usize,
        end: usize,
    },
    Activity {
        index: usize,
        item_id: Option<String>,
    },
}

#[derive(Clone, Default, Deserialize, Serialize)]
struct MessageDraft {
    streamed: String,
    completed: Option<String>,
}

pub(super) struct ReplyCheckpoint {
    pieces: usize,
    activities: usize,
    completed: Vec<bool>,
}

#[derive(Deserialize, Serialize)]
struct PendingReply {
    input_id: i64,
    retain_drafts: bool,
    items: FastMap<String, usize>,
    messages: Vec<MessageDraft>,
    order: Vec<Piece>,
    activity: Vec<String>,
}

/// A Serve transcript segment ends at the next confirmed user input.
pub(super) struct Reply {
    pub(super) input_id: Option<i64>,
    pub(super) output: ProxyTranscript,
    items: FastMap<String, usize>,
    messages: Vec<MessageDraft>,
    order: Vec<Piece>,
    last_item: Option<usize>,
    streamed_activity: bool,
}

impl Reply {
    pub(super) fn new(input_id: Option<i64>) -> Self {
        let mode = match input_id {
            Some(id) if background::serve_live_streaming() => ProxyOutputMode::Streaming(id),
            _ => ProxyOutputMode::Quiet,
        };
        Self {
            input_id,
            output: ProxyTranscript::new(mode),
            items: FastMap::default(),
            messages: Vec::new(),
            order: Vec::new(),
            last_item: None,
            streamed_activity: false,
        }
    }

    fn item(&mut self, id: String) -> usize {
        *self.items.entry(id).or_insert_with(|| {
            let index = self.messages.len();
            self.messages.push(MessageDraft::default());
            index
        })
    }

    pub(super) fn delta(&mut self, id: String, text: &str) {
        let item = self.item(id);
        self.push(item, sanitize_for_terminal(text));
    }

    fn push(&mut self, item: usize, text: String) {
        if text.is_empty() {
            return;
        }
        let draft = &mut self.messages[item].streamed;
        draft.push_str(&text);
        self.order.push(Piece::Text {
            item,
            end: draft.len(),
        });
        let separator = if self.last_item.is_none_or(|last| last == item) {
            ""
        } else {
            "\n\n"
        };
        self.last_item = Some(item);
        self.output.push_answer(separator, text);
    }

    pub(super) fn complete_message(&mut self, id: String, text: &str) {
        let text = sanitize_for_terminal(text);
        let item = self.item(id);
        if let Some(suffix) = text.strip_prefix(&self.messages[item].streamed) {
            self.push(item, suffix.to_owned());
        }
        self.messages[item].completed = Some(text);
    }

    pub(super) fn activity(
        &mut self,
        backend: &str,
        item_id: Option<String>,
        text: String,
        failed: bool,
    ) {
        let index = self.output.activity.len();
        self.output.record_activity(backend, text, failed);
        if index < self.output.activity.len() {
            self.streamed_activity = true;
            self.order.push(Piece::Activity { index, item_id });
        }
    }

    /// Separate the observed output that durable history places after a steer.
    /// Both segments are sealed after the turn, so their offsets can be rebuilt.
    pub(super) fn take_following(&mut self, item_ids: &FastSet<String>) -> Self {
        let mut after = Self::new(None);
        if item_ids.is_empty() {
            return after;
        }
        let mut moved = vec![None; self.messages.len()];
        self.items.retain(|id, index| {
            if !item_ids.contains(id) {
                return true;
            }
            let destination = after.messages.len();
            moved[*index] = Some(destination);
            after.items.insert(id.clone(), destination);
            after
                .messages
                .push(std::mem::take(&mut self.messages[*index]));
            false
        });
        let mut activities = std::mem::take(&mut self.output.activity).into_iter();
        self.output.activity_offsets.clear();
        for piece in std::mem::take(&mut self.order) {
            match piece {
                Piece::Text { item, end } => {
                    if let Some(item) = moved[item] {
                        after.order.push(Piece::Text { item, end });
                    } else {
                        self.order.push(piece);
                    }
                }
                Piece::Activity { item_id, .. } => {
                    let owner = if item_id.as_ref().is_some_and(|id| item_ids.contains(id)) {
                        &mut after
                    } else {
                        &mut *self
                    };
                    let index = owner.output.activity.len();
                    owner
                        .output
                        .activity
                        .push(activities.next().expect("recorded activity text"));
                    owner.output.activity_offsets.push(0);
                    owner.order.push(Piece::Activity { index, item_id });
                }
            }
        }
        after
    }

    pub(super) fn checkpoint(&self) -> ReplyCheckpoint {
        ReplyCheckpoint {
            pieces: self.order.len(),
            activities: self.output.activity.len(),
            completed: self
                .messages
                .iter()
                .map(|draft| draft.completed.is_some())
                .collect(),
        }
    }

    pub(super) fn pending_draft(&self, retain_drafts: bool) -> io::Result<Value> {
        serde_json::to_value(PendingReply {
            input_id: self.input_id.expect("steer has a preceding input"),
            retain_drafts,
            items: self.items.clone(),
            messages: self.messages.clone(),
            order: self.order.clone(),
            activity: self.output.activity.clone(),
        })
        .map_err(io::Error::other)
    }

    pub(super) fn from_pending_draft(draft: Value) -> io::Result<(Self, bool)> {
        let PendingReply {
            input_id,
            retain_drafts,
            items,
            messages,
            order,
            activity,
        } = serde_json::from_value(draft).map_err(io::Error::other)?;
        let mut output = ProxyTranscript::new(ProxyOutputMode::Quiet);
        output.activity_offsets.resize(activity.len(), 0);
        output.activity = activity;
        Ok((
            Self {
                input_id: Some(input_id),
                output,
                items,
                messages,
                order,
                last_item: None,
                streamed_activity: false,
            },
            retain_drafts,
        ))
    }

    /// Without delivery confirmation, only output settled before dispatch has
    /// a known owner. Retain an empty replacement if activity was streamed.
    pub(super) fn seal_before_steer(&mut self, before: &ReplyCheckpoint) -> bool {
        self.order.truncate(before.pieces);
        self.output.activity.truncate(before.activities);
        self.output.activity_offsets.truncate(before.activities);
        for (draft, &was_completed) in self.messages.iter_mut().zip(&before.completed) {
            if !was_completed {
                draft.completed = None;
            }
        }
        self.seal(false)
    }

    /// Prefer completed bodies and rebuild activity offsets. An unfinished
    /// draft may span a live steer and is kept at a history-confirmed boundary
    /// only after its items have been separated by ownership.
    pub(super) fn seal(&mut self, retain_drafts: bool) -> bool {
        let had_output = self.streamed_activity
            || !self.output.answer.is_empty()
            || !self.output.activity.is_empty();
        let mut positions = vec![0; self.messages.len()];
        let mut utf16 = 0;
        let mut last_item = None;
        self.output.answer.clear();
        for piece in &self.order {
            match *piece {
                Piece::Activity { index, .. } => self.output.activity_offsets[index] = utf16,
                Piece::Text { item, end } => {
                    let draft = &self.messages[item];
                    let start = positions[item];
                    positions[item] = end;
                    let text = match draft.completed.as_deref() {
                        Some(text) if text != draft.streamed => {
                            if start == 0 {
                                text
                            } else {
                                ""
                            }
                        }
                        Some(_) => &draft.streamed[start..end],
                        None if retain_drafts => &draft.streamed[start..end],
                        None => "",
                    };
                    if text.is_empty() {
                        continue;
                    }
                    if last_item.is_some_and(|last| last != item) {
                        self.output.answer.push_str("\n\n");
                        utf16 += 2;
                    }
                    last_item = Some(item);
                    self.output.answer.push_str(text);
                    utf16 += text.encode_utf16().count();
                }
            }
        }
        had_output || !self.output.answer.is_empty()
    }

    pub(super) fn metadata(&self) -> ProxyReplyMetadata<'_> {
        ProxyReplyMetadata {
            activity: &self.output.activity,
            activity_offsets: Some(&self.output.activity_offsets),
            input_message_id: self.input_id,
        }
    }

    pub(super) fn bind_input(&mut self, id: i64) {
        self.input_id = Some(id);
        self.output.bind_live_input(id);
    }

    pub(super) fn print_if_plain(&self) {
        if background::serve_live_streaming() || background::is_serve_sse_child() {
            return;
        }
        for activity in &self.output.activity {
            print_line(activity);
        }
        if !self.output.answer.trim().is_empty() {
            print_line(&self.output.answer);
        }
    }
}
