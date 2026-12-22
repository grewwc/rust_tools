//! Vision-model (VL) image digest protocol.
//!
//! Repeated image input during tool-call loops can exhaust the provider's TPM
//! window even when local nominal image estimates leave room for more requests.
//!
//! Send the original image with a digest instruction, then replace its image
//! parts in the request projection once a digest is available. The digest keeps
//! the original path so exact visual followups can reopen the image. Canonical
//! `turn_messages` retain the original; only the request projection is rewritten.
//!
//! Digests are obtained through:
//! 1. Piggyback: parse the digest out of the first response's
//!    `assistant_text` / `reasoning_content` (the model emits it as instructed).
//! 2. Fallback: if the first round did not yield one, send one dedicated
//!    tool-disabled request before entering the next round to force obtaining
//!    the digest (see [`describe_image_for_digest`]).
//! 3. Backfill: retry old messages without persisted digests when their original
//!    image assets are still readable.

use std::{
    hash::{Hash, Hasher},
    io,
    path::Path,
    time::Duration,
};

use rustc_hash::FxHasher;
use serde_json::{Value, json};

use super::builder::{build_content, build_request_body, resolve_attachment_asset};
use super::{
    api_key_for_request_model, apply_request_auth, endpoint_for_request_model,
    extract_router_content,
};
use crate::ai::{history::Message, models, types::App};

/// Begin sentinel of the digest body. The model must emit this line verbatim;
/// the agent locates the digest by it.
pub(crate) const DIGEST_BEGIN: &str = "<<<IMAGE_DIGEST>>>";
/// End sentinel of the digest body.
pub(crate) const DIGEST_END: &str = "<<<END_IMAGE_DIGEST>>>";
/// Fixed prefix marker of the "image handling protocol" instruction injected
/// after the request's image-bearing user message.
/// `swap_images_with_digest` uses it to drop any instruction text part still
/// sitting in a user message's content (its job is done).
const INSTRUCTION_TAG: &str = "[image handling protocol]";
/// Response-header timeout (seconds) for the fallback request. A lenient bound,
/// consistent with the history-summary aux requests.
const DIGEST_REQUEST_HEADER_TIMEOUT_SECS: u64 = 60;
/// Response-body read timeout (seconds) for the fallback request.
const DIGEST_REQUEST_BODY_TIMEOUT_SECS: u64 = 30;

/// The image handling protocol instruction injected after the image-bearing user
/// message in the first round. Fixed runtime-owned text containing no user
/// content. It tells the
/// model: the original image is sent only this round and only this digest remains
/// afterwards, so all visual information needed for the task must go into the digest.
pub(crate) fn digest_instruction() -> String {
    format!(
        include_str!("prompts/image_digest.md"),
        INSTRUCTION_TAG = INSTRUCTION_TAG,
        DIGEST_BEGIN = DIGEST_BEGIN,
        DIGEST_END = DIGEST_END
    )
}

/// Parses the digest body out of model-returned text (between the two sentinels;
/// counts as a hit only if non-empty after trimming).
pub(crate) fn parse_digest(text: &str) -> Option<String> {
    let begin = text.find(DIGEST_BEGIN)? + DIGEST_BEGIN.len();
    let rest = &text[begin..];
    let end = rest.find(DIGEST_END)?;
    let body = rest[..end].trim();
    (!body.is_empty()).then(|| body.to_string())
}

/// Strips all complete digest spans (including both sentinels) from the full text,
/// **for terminal display only**; model-visible text / history must keep the
/// original. Matches non-greedily like `parse_digest`; with BEGIN but no END,
/// only BEGIN is stripped and the body is kept as is, so model narration is not
/// silently swallowed.
pub(crate) fn strip_digest_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let Some(begin) = rest.find(DIGEST_BEGIN) else {
            out.push_str(rest);
            break;
        };
        let after_begin = &rest[begin + DIGEST_BEGIN.len()..];
        let Some(end) = after_begin.find(DIGEST_END) else {
            out.push_str(&rest[..begin]);
            out.push_str(after_begin);
            break;
        };
        out.push_str(&rest[..begin]);
        rest = &after_begin[end + DIGEST_END.len()..];
    }
    out
}

/// Whether a raw model response is "digest-only": it contains a parseable digest
/// and nothing visible outside the digest blocks. The terminal strips the digest,
/// so ending the turn on such a response looks like the model was interrupted and
/// answered nothing. The orchestrator treats it as intermediate and continues the
/// loop, so the digest replaces the image and the model gets to answer the user's
/// actual question. Callers must pass the full raw response (assistant text plus
/// reasoning text): both are parsed for the digest, and the reasoning text alone
/// may carry the sentinels when the visible text is empty.
pub(crate) fn is_digest_only_response(text: &str) -> bool {
    let trimmed = text.trim();
    !trimmed.is_empty()
        && parse_digest(text).is_some()
        && strip_digest_blocks(text).trim().is_empty()
}

/// Whether a content part is an image: an inline `image_url` part (request
/// form) or a persisted `reference` part with `kind == "image"` (the long-term
/// history form from `build_reference_content`). Treating both as images keeps
/// digest swapping and image detection consistent across the two
/// representations.
fn is_image_part(part: &Value) -> bool {
    part.get("type").and_then(Value::as_str) == Some("image_url")
        || part.get("image_url").is_some()
        || (part.get("type").and_then(Value::as_str) == Some("reference")
            && part.get("kind").and_then(Value::as_str) == Some("image"))
}

/// Whether a message's content (multimodal array) still contains an image part.
pub(crate) fn content_has_image(content: &Value) -> bool {
    content
        .as_array()
        .map(|parts| parts.iter().any(is_image_part))
        .unwrap_or(false)
}

/// Whether a text part is our injected "image handling protocol" instruction.
fn is_instruction_part(part: &Value) -> bool {
    part.get("text")
        .and_then(Value::as_str)
        .map(|t| t.contains(INSTRUCTION_TAG))
        .unwrap_or(false)
}

/// Builds the digest text body that replaces an image: an explicit note that the
/// image has been converted to text + the original image path + the digest itself.
fn build_digest_text(digest: &str, image_paths: &[String]) -> String {
    let paths = if image_paths.is_empty() {
        "(not recorded)".to_string()
    } else {
        image_paths.join(", ")
    };
    format!(
        "[The image was converted to a text digest to control token usage; the original image \
is not sent again automatically in later turns, but remains available at the path below. \
If the user asks you to inspect, re-check, zoom, read, compare, or otherwise use exact visual \
details, you MUST call `read_file` on the original image path before answering. The tool will \
reattach the image as visual input. Do not claim that the original image is unavailable or ask \
the user to resend it unless that `read_file` call fails.]\nOriginal image path: {paths}\nImage digest:\n{digest}"
    )
}

/// Replaces the image parts in a user message's content within the request
/// projection with a text digest.
///
/// - Drops inline and referenced image parts and the injected instruction part;
/// - Keeps the remaining parts (context reminder, the user's actual question, etc.);
/// - Appends one digest text part (including the original image path).
///
/// Only acts when content is an array and really contains images; returns whether
/// a replacement happened. Callers must use this only on request-projection
/// `messages`, never on the canonical `turn_messages`.
pub(crate) fn swap_images_with_digest(
    content: &mut Value,
    digest: &str,
    image_paths: &[String],
) -> bool {
    let Value::Array(parts) = content else {
        return false;
    };
    if !parts.iter().any(is_image_part) {
        return false;
    }
    let mut kept: Vec<Value> = Vec::with_capacity(parts.len());
    for part in parts.drain(..) {
        if is_image_part(&part) || is_instruction_part(&part) {
            continue;
        }
        kept.push(part);
    }
    kept.push(json!({
        "type": "text",
        "text": build_digest_text(digest, image_paths),
    }));
    *content = Value::Array(kept);
    true
}

/// Appends the request-only image handling protocol instruction when the
/// current turn's real user message carries an image. The instruction is
/// runtime protocol text, not user input, so it travels as its own
/// runtime-synthetic user message: request normalization keeps it outside the
/// current-user-input envelope, and [`remove_digest_instruction_message`] drops
/// it once the image has been swapped for its digest.
///
/// `current_turn_messages` is the canonical list of only this turn's messages:
/// turns with no new real user message (scheduler resume, generated followup)
/// have no digest target even when loaded history ends with an older image, so
/// they receive no instruction. The instruction stays at the tail rather than
/// being inserted next to the target message: the loaded history slice recorded
/// by `PersistableContextProjection` must remain contiguous so mid-turn
/// compaction can still locate and replace it.
pub(crate) fn push_digest_instruction_message(
    messages: &mut Vec<Message>,
    current_turn_messages: &[Message],
) -> bool {
    if current_user_image_message_index(messages, current_turn_messages).is_none() {
        return false;
    }
    messages.push(crate::ai::history::runtime_synthetic_user_message(
        Value::String(digest_instruction()),
    ));
    true
}

/// Removes the injected image handling protocol instruction from the request
/// projection. Called once the image has been swapped for its digest: the
/// instruction's job is done, and leaving it would ask the model for a digest
/// of an image that is no longer in the request. The instruction is recognized
/// by its runtime origin sidecar together with the runtime-owned text, never by
/// content alone: a user can type the instruction text but cannot forge the
/// synthetic origin.
pub(crate) fn remove_digest_instruction_message(messages: &mut Vec<Message>) -> bool {
    let instruction = digest_instruction();
    let Some(position) = messages
        .iter()
        .position(|message| {
            crate::ai::history::is_runtime_synthetic_user_message(message)
                && message.content.as_str() == Some(instruction.as_str())
        })
    else {
        return false;
    };
    messages.remove(position);
    true
}

/// Cross-turn image digest: computes a stable fingerprint (content hash) of an
/// image-bearing user message's content, used as the message key for digest
/// records in history metadata. The same message has identical content when
/// persisted and loaded, so the fingerprint is stable across processes and
/// reliably maps a digest back to its original message.
pub(crate) fn image_message_fingerprint(content: &Value) -> String {
    let mut hasher = FxHasher::default();
    content.to_string().hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn last_real_user_image_message_index(messages: &[Message]) -> Option<usize> {
    crate::ai::history::last_real_user_index(messages)
        .filter(|&index| content_has_image(&messages[index].content))
}

/// Index of the current turn's real user message in `messages` when it carries
/// images — the only message the digest protocol describes (its instruction and
/// fallback cover just the user's own attachments). `current_turn_messages`
/// must contain only this turn's canonical messages: when the turn has no new
/// real user message (scheduler resume, generated audit followup), the last real
/// user message in `messages` belongs to loaded history and must not become the
/// target. Runtime-synthetic user messages are skipped: a `read_file` image
/// followup carries a different image, so treating it as the target would pin
/// the attachment's digest onto that image. `None` when the current turn has no
/// image-bearing real user message.
pub(crate) fn current_user_image_message_index(
    messages: &[Message],
    current_turn_messages: &[Message],
) -> Option<usize> {
    last_real_user_image_message_index(current_turn_messages)?;
    last_real_user_image_message_index(messages)
}

/// Cross-turn image digest: the fingerprint of the current turn's image-bearing user
/// message (from current-turn messages only), the key its digest is persisted under.
pub(crate) fn last_image_user_message_fingerprint(messages: &[Message]) -> Option<String> {
    last_real_user_image_message_index(messages)
        .map(|index| image_message_fingerprint(&messages[index].content))
}

/// A history image message whose digest was never persisted: the carrying turn was
/// interrupted, both digest paths failed, or the metadata write failed.
///
/// The fingerprint is computed on the canonical persisted content, so the same key
/// identifies the message on every later load; `image_paths` are readable absolute paths
/// to the original image assets, used both for the fallback VL request and for the digest
/// text (the model can still open the source image).
#[derive(Debug)]
pub(crate) struct PendingImageDigest {
    pub(crate) fingerprint: String,
    pub(crate) image_paths: Vec<String>,
}

/// Result of the cross-turn digest pass over freshly loaded history.
#[derive(Debug, Default)]
pub(crate) struct ImageDigestLoadOutcome {
    /// How many messages had their images replaced with a persisted digest.
    pub(crate) replaced: usize,
    /// Image messages that still lack a digest and therefore keep first-send semantics;
    /// candidates for the bounded backfill retry.
    pub(crate) pending: Vec<PendingImageDigest>,
}

/// Absolute paths of the original image assets referenced by a persisted message's
/// content. Only `reference` parts carry a recoverable asset key; legacy inline image
/// parts (data URLs) have no source file, and a reference whose asset is missing on disk
/// has nothing left to describe, so both are skipped.
fn reference_image_paths(content: &Value, assets_dir: Option<&Path>) -> Vec<String> {
    let Value::Array(parts) = content else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    for part in parts {
        if part.get("type").and_then(Value::as_str) != Some("reference")
            || part.get("kind").and_then(Value::as_str) != Some("image")
        {
            continue;
        }
        let asset = part.get("asset").and_then(Value::as_str);
        if let Ok(path) = resolve_attachment_asset(assets_dir, asset)
            && path.is_file()
        {
            paths.push(path.to_string_lossy().into_owned());
        }
    }
    paths
}

/// Selects the pending digests to retry on one turn: at most `limit` of them, and none at
/// all when the current model cannot see images (the raw image never reaches such a model,
/// so describing it would be wasted work).
pub(crate) fn backfill_batch<'a>(
    pending: &'a [PendingImageDigest],
    model: &str,
    limit: usize,
) -> &'a [PendingImageDigest] {
    if !models::supports_image_input(model) {
        return &[];
    }
    &pending[..pending.len().min(limit)]
}

/// Cross-turn image digest: after loading history, replaces old image messages
/// that have a persisted digest with the digest text.
/// Only the request projection (history just loaded in the prepare phase)
/// changes; the canonical database is untouched. Messages without a persisted
/// digest retain their images. Those with readable referenced assets are reported
/// in `ImageDigestLoadOutcome::pending` for a later backfill retry.
pub(crate) fn replace_old_images_with_persisted_digests(
    history_file: &Path,
    messages: &mut [Message],
    assets_dir: Option<&Path>,
) -> io::Result<ImageDigestLoadOutcome> {
    if !messages
        .iter()
        .any(|m| m.role == "user" && content_has_image(&m.content))
    {
        return Ok(ImageDigestLoadOutcome::default());
    }
    let mut replaced = 0;
    let mut pending = Vec::new();
    for m in messages
        .iter_mut()
        .filter(|m| m.role == "user" && content_has_image(&m.content))
    {
        let fp = image_message_fingerprint(&m.content);
        match crate::ai::history::read_image_digest_sqlite(history_file, &fp)? {
            Some((digest, paths)) => {
                if swap_images_with_digest(&mut m.content, &digest, &paths) {
                    replaced += 1;
                }
            }
            None => {
                let image_paths = reference_image_paths(&m.content, assets_dir);
                if !image_paths.is_empty() {
                    pending.push(PendingImageDigest {
                        fingerprint: fp,
                        image_paths,
                    });
                }
            }
        }
    }
    Ok(ImageDigestLoadOutcome { replaced, pending })
}

/// Fallback: sends one dedicated, tool-disabled, one-shot VL request to force
/// obtaining the image digest.
///
/// Used when the first-round piggyback path yields no digest and for historical
/// backfill. The caller must pass an image-capable model; the auxiliary control
/// model may be text-only and unable to describe the source image.
///
/// Returns the digest text: prefer the body between the sentinels; if the model
/// did not wrap it in the expected format, the whole response is the digest (this
/// is a dedicated "digest only" call). Any failure returns `None`, and the caller
/// decides whether to keep the original image.
pub(crate) async fn describe_image_for_digest(
    app: &App,
    model: &str,
    image_files: &[String],
) -> Option<String> {
    if image_files.is_empty() {
        return None;
    }
    // build_content returns a multimodal array only when the model supports image
    // input; otherwise it degrades to a plain string, meaning this model cannot
    // see images and a fallback digest is moot.
    let user_content = build_content(
        model,
        "Generate the image digest following the protocol above.",
        image_files,
    )
    .ok()?;
    if !user_content.is_array() {
        return None;
    }
    let messages = vec![
        Message {
            role: "system".to_string(),
            content: Value::String(digest_instruction()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "user".to_string(),
            content: user_content,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];

    let mut request_body = build_request_body(
        model, &messages, false, false, None, None, None, None, None, None, None,
    );
    let endpoint = endpoint_for_request_model(app, model);
    let api_key = api_key_for_request_model(app, model);
    let http_body =
        super::protocol::build_http_body_for_request(model, &endpoint, &mut request_body);

    let send_future =
        apply_request_auth(app.client.post(&endpoint), &endpoint, &api_key, &app.session_id)
            .header("Content-Type", "application/json")
            .body(http_body)
            .send();
    let response = match tokio::time::timeout(
        Duration::from_secs(DIGEST_REQUEST_HEADER_TIMEOUT_SECS),
        send_future,
    )
    .await
    {
        Ok(r) => r.ok()?,
        Err(_) => {
            super::emit_request_diagnostic(format_args!(
                "[image-digest] timeout waiting for response headers, keeping original image"
            ));
            return None;
        }
    };
    if !response.status().is_success() {
        return None;
    }
    let text = match tokio::time::timeout(
        Duration::from_secs(DIGEST_REQUEST_BODY_TIMEOUT_SECS),
        response.text(),
    )
    .await
    {
        Ok(r) => r.ok()?,
        Err(_) => {
            super::emit_request_diagnostic(format_args!(
                "[image-digest] timeout reading response body, keeping original image"
            ));
            return None;
        }
    };
    let v: Value = serde_json::from_str(&text).ok()?;
    let content = extract_router_content(&v)?;
    // Dedicated call: prefer the body between the sentinels; if the model did not
    // wrap them, the whole response is the digest.
    parse_digest(&content).or_else(|| {
        let trimmed = content.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_digest_extracts_body_between_sentinels() {
        let text = format!(
            "some narration\n{DIGEST_BEGIN}\n  界面顶部有一个搜索框  \n{DIGEST_END}\ntrailing"
        );
        assert_eq!(parse_digest(&text).as_deref(), Some("界面顶部有一个搜索框"));
    }

    #[test]
    fn parse_digest_reads_from_reasoning_like_text() {
        // A digest can arrive in reasoning while the assistant's visible text is empty.
        let reasoning = format!("我先看图。{DIGEST_BEGIN}\ncode: fn main() {{}}\n{DIGEST_END}");
        assert_eq!(
            parse_digest(&reasoning).as_deref(),
            Some("code: fn main() {}")
        );
    }

    #[test]
    fn parse_digest_none_when_missing_or_empty() {
        assert_eq!(parse_digest("no sentinels here"), None);
        // Begin sentinel only, no end sentinel -> None.
        assert_eq!(parse_digest(&format!("{DIGEST_BEGIN} dangling")), None);
        // Empty between the sentinels -> None.
        assert_eq!(
            parse_digest(&format!("{DIGEST_BEGIN}   {DIGEST_END}")),
            None
        );
    }

    #[test]
    fn strip_digest_blocks_removes_complete_regions_only() {
        // The complete span is stripped (including sentinels); surrounding
        // narration is kept.
        assert_eq!(
            strip_digest_blocks(&format!("前言{DIGEST_BEGIN} 摘要内容 {DIGEST_END}后语")),
            "前言后语"
        );
        // No span -> returned unchanged.
        let plain = "普通文本";
        assert_eq!(strip_digest_blocks(plain), plain);
        // BEGIN without END -> only the control sentinel is hidden; the body is
        // still kept.
        let dangling = format!("{DIGEST_BEGIN} 未闭合");
        assert_eq!(strip_digest_blocks(&dangling), " 未闭合");
        // All spans are stripped.
        assert_eq!(
            strip_digest_blocks(&format!(
                "a{DIGEST_BEGIN}1{DIGEST_END}b{DIGEST_BEGIN}2{DIGEST_END}c"
            )),
            "abc"
        );
        // Consistent with parse_digest semantics: non-greedy.
        assert_eq!(
            strip_digest_blocks(&format!(
                "{DIGEST_BEGIN}1{DIGEST_END}mid{DIGEST_BEGIN}2{DIGEST_END}"
            )),
            "mid"
        );
    }

    #[test]
    fn digest_only_detection() {
        // A response that is entirely the digest block counts as digest-only.
        assert!(is_digest_only_response(&format!(
            "{DIGEST_BEGIN}\n摘要内容\n{DIGEST_END}"
        )));
        // Trailing whitespace outside an otherwise complete digest still counts
        // as digest-only.
        assert!(is_digest_only_response(&format!(
            "{DIGEST_BEGIN}摘要{DIGEST_END}\n\n"
        )));
        // Narration outside the digest means the user sees real content -> not
        // digest-only.
        assert!(!is_digest_only_response(&format!(
            "我来看看。{DIGEST_BEGIN}摘要{DIGEST_END}答案是 X"
        )));
        // No sentinels at all -> not digest-only.
        assert!(!is_digest_only_response("普通回复"));
        // BEGIN without END keeps the body visible -> not digest-only.
        assert!(!is_digest_only_response(&format!("{DIGEST_BEGIN} 未闭合")));
        // Empty / blank input is not a digest-only response.
        assert!(!is_digest_only_response(""));
        assert!(!is_digest_only_response("   "));
    }

    #[test]
    fn content_has_image_detects_both_shapes() {
        let with_type = Value::Array(vec![json!({
            "type": "image_url",
            "image_url": { "url": "data:image/png;base64,AAAA" }
        })]);
        assert!(content_has_image(&with_type));

        let text_only = Value::Array(vec![json!({ "type": "text", "text": "hi" })]);
        assert!(!content_has_image(&text_only));

        // Plain-string content contains no images.
        assert!(!content_has_image(&Value::String("hi".to_string())));
    }

    #[test]
    fn swap_replaces_image_keeps_question_drops_instruction() {
        let mut content = Value::Array(vec![
            json!({ "type": "text", "text": "上下文提醒" }),
            json!({
                "type": "image_url",
                "image_url": { "url": "data:image/png;base64,AAAA" }
            }),
            json!({ "type": "text", "text": "帮我看看这个界面" }),
            json!({ "type": "text", "text": digest_instruction() }),
        ]);
        let paths = vec!["/tmp/shot.png".to_string()];
        let swapped = swap_images_with_digest(&mut content, "顶部是标题栏", &paths);
        assert!(swapped);

        let parts = content.as_array().unwrap();
        // Both the image part and the instruction part are removed.
        assert!(!parts.iter().any(is_image_part));
        assert!(!parts.iter().any(is_instruction_part));
        // The original context reminder and the user's question body are kept.
        assert!(
            parts
                .iter()
                .any(|p| p.get("text").and_then(Value::as_str) == Some("上下文提醒"))
        );
        assert!(
            parts
                .iter()
                .any(|p| p.get("text").and_then(Value::as_str) == Some("帮我看看这个界面"))
        );
        // The appended digest text contains the original image path and the
        // digest body.
        let digest_part = parts
            .last()
            .and_then(|p| p.get("text"))
            .and_then(Value::as_str)
            .unwrap();
        assert!(digest_part.contains("/tmp/shot.png"));
        assert!(digest_part.contains("顶部是标题栏"));
    }

    #[test]
    fn swap_noop_when_no_image() {
        let mut content = Value::Array(vec![json!({ "type": "text", "text": "只有文字" })]);
        assert!(!swap_images_with_digest(&mut content, "x", &[]));
        // Plain strings are likewise untouched.
        let mut plain = Value::String("hello".to_string());
        assert!(!swap_images_with_digest(&mut plain, "x", &[]));
        assert_eq!(plain, Value::String("hello".to_string()));
    }

    #[test]
    fn digest_instruction_message_follows_the_image_turn_and_leaves_with_it() {
        fn user(content: Value) -> Message {
            Message {
                role: "user".to_string(),
                content,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }
        }
        let image = json!({
            "type": "image_url",
            "image_url": { "url": "data:image/png;base64,AAAA" }
        });
        let mut messages = vec![user(Value::Array(vec![
            json!({ "type": "text", "text": "看图" }),
            image,
        ]))];
        let current_turn = messages.clone();
        assert!(push_digest_instruction_message(
            &mut messages,
            &current_turn
        ));
        // The user message itself is untouched; the instruction is synthetic.
        assert_eq!(messages[0].content.as_array().map(Vec::len), Some(2));
        assert!(crate::ai::history::is_runtime_synthetic_user_message(&messages[1]));
        assert_eq!(messages[1].content, Value::String(digest_instruction()));

        // A text-only turn gets no instruction.
        let mut text_only = vec![user(Value::String("看图".to_string()))];
        let current_turn = text_only.clone();
        assert!(!push_digest_instruction_message(
            &mut text_only,
            &current_turn
        ));
        assert_eq!(text_only.len(), 1);

        // The swap drops the image; the instruction message goes with it.
        assert!(swap_images_with_digest(&mut messages[0].content, "摘要", &[]));
        assert!(remove_digest_instruction_message(&mut messages));
        assert_eq!(messages.len(), 1);

        // A real user message that merely repeats the instruction text is kept:
        // recognition needs the synthetic origin, not the content.
        let mut forged = vec![user(Value::String(digest_instruction()))];
        assert!(!remove_digest_instruction_message(&mut forged));
        assert_eq!(forged.len(), 1);
    }

    #[test]
    fn swap_is_idempotent_second_call_noop() {
        let mut content = Value::Array(vec![
            json!({
                "type": "image_url",
                "image_url": { "url": "data:image/png;base64,AAAA" }
            }),
            json!({ "type": "text", "text": "问题" }),
        ]);
        assert!(swap_images_with_digest(&mut content, "摘要", &[]));
        // No images left; the second replacement should be a no-op (avoid
        // appending the digest twice).
        assert!(!swap_images_with_digest(&mut content, "摘要", &[]));
    }

    #[test]
    fn digest_reference_requires_reopening_original_for_exact_visual_followups() {
        let text = build_digest_text("文字不清晰", &["/tmp/shot.png".to_string()]);
        assert!(text.contains("MUST call `read_file`"));
        assert!(text.contains("reattach the image as visual input"));
        assert!(text.contains("Do not claim that the original image is unavailable"));
        assert!(text.contains("/tmp/shot.png"));
    }

    fn test_msg(role: &str, content: Value) -> Message {
        Message {
            role: role.to_string(),
            content,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    fn image_content(url: &str, question: &str) -> Value {
        Value::Array(vec![
            json!({ "type": "image_url", "image_url": { "url": url } }),
            json!({ "type": "text", "text": question }),
        ])
    }

    #[test]
    fn image_message_fingerprint_stable_and_distinct() {
        let a = image_content("data:image/png;base64,AAAA", "问题");
        let b = image_content("data:image/png;base64,BBBB", "问题");
        // The fingerprint is stable for identical content (reproducible across
        // processes; used as the history metadata key).
        assert_eq!(image_message_fingerprint(&a), image_message_fingerprint(&a));
        // Different image content yields different fingerprints, avoiding digest
        // mismatches.
        assert_ne!(image_message_fingerprint(&a), image_message_fingerprint(&b));
    }

    #[test]
    fn last_image_user_message_fingerprint_targets_last_image_user() {
        let first = image_content("data:image/png;base64,AAAA", "q1");
        let second = image_content("data:image/png;base64,BBBB", "q2");
        let msgs = vec![
            test_msg("user", first.clone()),
            test_msg("assistant", Value::String("a1".into())),
            test_msg("user", second.clone()),
        ];
        // Takes the last image-bearing user message (the image of the current turn).
        assert_eq!(
            last_image_user_message_fingerprint(&msgs).as_deref(),
            Some(image_message_fingerprint(&second).as_str())
        );
        // No images -> None.
        assert_eq!(
            last_image_user_message_fingerprint(&[test_msg("user", Value::String("无图".into()))]),
            None
        );
    }

    #[test]
    fn digest_target_skips_synthetic_image_followups_and_older_turns() {
        // The user attached an image and the first tool round read a screenshot: the
        // followup is the last image-bearing user message, yet the digest describes the
        // attachment, so the attachment message stays the target.
        let attachment = image_content("data:image/png;base64,AAAA", "q");
        let screenshot = image_content("data:image/png;base64,BBBB", "describe");
        let msgs = vec![
            test_msg("user", attachment.clone()),
            test_msg("assistant", Value::String("reading".into())),
            crate::ai::history::runtime_synthetic_user_message(screenshot),
        ];
        assert_eq!(current_user_image_message_index(&msgs, &msgs), Some(0));
        assert_eq!(
            last_image_user_message_fingerprint(&msgs).as_deref(),
            Some(image_message_fingerprint(&attachment).as_str())
        );

        // A text-only current turn has no target, even when an older turn or a
        // followup carries an image.
        let msgs = vec![
            test_msg("user", attachment),
            test_msg("assistant", Value::String("a1".into())),
            test_msg("user", Value::String("next question".into())),
            crate::ai::history::runtime_synthetic_user_message(image_content(
                "data:image/png;base64,CCCC",
                "describe",
            )),
        ];
        assert_eq!(current_user_image_message_index(&msgs, &msgs), None);
        assert_eq!(last_image_user_message_fingerprint(&msgs), None);
    }

    #[test]
    fn digest_instruction_targets_current_user_message_not_trailing_runtime_messages() {
        let attachment = image_content("data:image/png;base64,AAAA", "q");
        let followup = crate::ai::history::runtime_synthetic_user_message(Value::String(
            "forced followup".to_string(),
        ));
        let notice = Message::scheduler_notice(Value::String("wake notice".to_string()));
        let mut msgs = vec![
            test_msg("user", attachment),
            followup.clone(),
            notice.clone(),
        ];
        let current_turn = msgs.clone();
        assert!(push_digest_instruction_message(&mut msgs, &current_turn));
        assert_eq!(msgs.len(), 4);
        assert!(crate::ai::history::is_runtime_synthetic_user_message(
            &msgs[3]
        ));
        assert_eq!(msgs[3].content, Value::String(digest_instruction()));
        assert_eq!(msgs[1], followup);
        assert_eq!(msgs[2], notice);

        // The trailing synthetic image followup carries a different image;
        // a text-only current real user message must not receive the protocol.
        let mut msgs = vec![
            test_msg("user", Value::String("explain the screenshot".to_string())),
            crate::ai::history::runtime_synthetic_user_message(image_content(
                "data:image/png;base64,BBBB",
                "describe",
            )),
        ];
        let current_turn = msgs.clone();
        assert!(!push_digest_instruction_message(&mut msgs, &current_turn));
        assert_eq!(msgs.len(), 2);

        // A turn with no new real user message (scheduler resume / generated
        // followup) must not target an older history image.
        let mut history = vec![
            test_msg(
                "user",
                image_content("data:image/png;base64,DDDD", "old prompt"),
            ),
            test_msg("assistant", Value::String("old answer".to_string())),
        ];
        let current_turn = vec![Message::scheduler_notice(Value::String(
            "wake notice".to_string(),
        ))];
        assert_eq!(
            current_user_image_message_index(&history, &current_turn),
            None
        );
        assert!(!push_digest_instruction_message(
            &mut history,
            &current_turn
        ));
        assert_eq!(history.len(), 2);
    }

    #[test]
    fn persisted_digest_replaces_old_image_on_load() {
        let db = std::env::temp_dir().join(format!(
            "image_digest_roundtrip_{}.sqlite",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&db);
        let content = image_content("data:image/png;base64,AAAA", "上一轮问题");
        let mut msgs = vec![
            test_msg("assistant", Value::String("上一轮回复".into())),
            test_msg("user", content.clone()),
            test_msg("user", Value::String("本轮新问题".into())),
        ];
        let fp = image_message_fingerprint(&content);
        crate::ai::history::upsert_image_digest_sqlite(
            &db,
            &fp,
            "顶部是标题栏，左侧是导航",
            &["/tmp/shot.png".to_string()],
        )
        .expect("upsert digest");
        // Replacement on load: old images with a persisted digest are swapped for
        // the digest text.
        let outcome =
            replace_old_images_with_persisted_digests(&db, &mut msgs, None).expect("replace");
        assert_eq!(outcome.replaced, 1);
        assert!(!content_has_image(&msgs[1].content));
        let joined = msgs[1].content.to_string();
        assert!(joined.contains("顶部是标题栏，左侧是导航"));
        assert!(joined.contains("/tmp/shot.png"));
        // Plain user messages without images are unaffected.
        assert_eq!(msgs[2].content, Value::String("本轮新问题".into()));

        // Image messages without a persisted digest keep the original image
        // (first-send semantics).
        let mut fresh = vec![test_msg(
            "user",
            image_content("data:image/png;base64,BBBB", "另一张"),
        )];
        let fresh_outcome =
            replace_old_images_with_persisted_digests(&db, &mut fresh, None).expect("replace");
        assert_eq!(fresh_outcome.replaced, 0);
        assert!(content_has_image(&fresh[0].content));
        // A legacy inline image has no source file to describe, so it is not queued for
        // the backfill retry either.
        assert!(fresh_outcome.pending.is_empty());

        let _ = std::fs::remove_file(&db);
        let _ = std::fs::remove_file(db.with_file_name(format!(
            ".{}.state.lock",
            db.file_name().unwrap().to_string_lossy()
        )));
    }

    #[test]
    fn undigested_reference_images_are_reported_as_pending() {
        let db = std::env::temp_dir().join(format!(
            "image_digest_pending_{}.sqlite",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&db);
        let assets_dir = std::env::temp_dir().join(format!(
            "image_digest_assets_{}",
            std::process::id()
        ));
        let image_path = assets_dir.join("attachments").join("shot.png");
        std::fs::create_dir_all(image_path.parent().unwrap()).unwrap();
        std::fs::write(&image_path, b"png-bytes").unwrap();
        let content = json!([
            {
                "type": "reference",
                "kind": "image",
                "name": "shot.png",
                "asset": "attachments/shot.png",
            },
            { "type": "text", "text": "看这张图" },
        ]);
        let mut msgs = vec![test_msg("user", content.clone())];
        assert!(content_has_image(&content));
        let expected_fp = image_message_fingerprint(&content);

        // No digest persisted: the message keeps its image (first-send semantics) and is
        // reported, so a later turn can retry persisting the digest instead of re-sending
        // this image on every turn.
        let outcome =
            replace_old_images_with_persisted_digests(&db, &mut msgs, Some(assets_dir.as_path()))
                .expect("pass");
        assert_eq!(outcome.replaced, 0);
        assert!(content_has_image(&msgs[0].content));
        assert_eq!(outcome.pending.len(), 1);
        assert_eq!(outcome.pending[0].fingerprint, expected_fp);
        let expected_path = image_path
            .canonicalize()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(outcome.pending[0].image_paths, vec![expected_path.clone()]);

        // After the backfill persists the digest under that same fingerprint, the next
        // load swaps the image for the digest text (including the readable original path)
        // and stops reporting it.
        crate::ai::history::upsert_image_digest_sqlite(
            &db,
            &expected_fp,
            "顶部是标题栏",
            &outcome.pending[0].image_paths,
        )
        .expect("backfill upsert");
        let mut reloaded = vec![test_msg("user", content)];
        let second =
            replace_old_images_with_persisted_digests(&db, &mut reloaded, Some(assets_dir.as_path()))
                .expect("pass");
        assert_eq!(second.replaced, 1);
        assert!(second.pending.is_empty());
        let joined = reloaded[0].content.to_string();
        assert!(joined.contains("顶部是标题栏"));
        assert!(joined.contains(&expected_path));

        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn image_references_without_a_readable_asset_are_not_reported_as_pending() {
        let db = std::env::temp_dir().join(format!(
            "image_digest_no_asset_{}.sqlite",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&db);
        let assets_dir = std::env::temp_dir().join(format!(
            "image_digest_missing_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&assets_dir).unwrap();
        // The referenced snapshot is gone: nothing left to describe, and materialization
        // degrades it to a text marker anyway.
        let mut missing = vec![test_msg(
            "user",
            json!([
                {
                    "type": "reference",
                    "kind": "image",
                    "name": "gone.png",
                    "asset": "attachments/missing/gone.png",
                },
                { "type": "text", "text": "文件已删" },
            ]),
        )];
        let outcome =
            replace_old_images_with_persisted_digests(&db, &mut missing, Some(assets_dir.as_path()))
                .expect("pass");
        assert_eq!(outcome.replaced, 0);
        assert!(outcome.pending.is_empty());
        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn backfill_batch_is_bounded_and_requires_a_vl_model() {
        let pending: Vec<PendingImageDigest> = (0..3)
            .map(|i| PendingImageDigest {
                fingerprint: format!("fp{i}"),
                image_paths: vec![format!("/tmp/shot{i}.png")],
            })
            .collect();
        let Some(vl_model) = crate::ai::model_names::all()
            .iter()
            .find(|m| models::supports_image_input(&m.name))
            .map(|m| m.name.clone())
        else {
            eprintln!(
                "[test] skipping backfill_batch_is_bounded_and_requires_a_vl_model: \
                 no image-capable model present in model registry"
            );
            return;
        };
        assert_eq!(backfill_batch(&pending, &vl_model, 2).len(), 2);
        assert_eq!(backfill_batch(&pending, &vl_model, 9).len(), 3);
        // A model that cannot see images gets no batch: the raw image never reaches it, so
        // a digest would be wasted work.
        assert!(backfill_batch(&pending, "model-absent-from-registry", 2).is_empty());
        assert!(backfill_batch(&[], &vl_model, 2).is_empty());
    }
}
