//! Auxiliary LLM requests for history summaries and session titles.
//!
//! Usage accounting is shared with the main request path.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

use super::builder::build_request_body;
use super::types::StreamUsage;
use super::{
    apply_request_auth, control_model_for_aux_tasks, control_model_for_aux_tasks_from,
    endpoint_for_request_model, extract_router_content,
};
#[cfg(test)]
use crate::ai::history::compress::summary_input::render_summary_message;
use crate::ai::history::compress::summary_input::{
    SUMMARY_TRANSCRIPT_MAX_CHARS, build_summary_history_input,
};
use crate::ai::{
    history::{
        HistoryMessageSummarizer, Message, compress::is_preserved_user_or_image_stub,
        is_proxy_transcript_message, is_runtime_synthetic_user_message,
        normalize_generated_session_title, strip_session_title_image_placeholders,
    },
    models,
    provider::adapter_for,
    types::{App, AppConfig},
};

/// Timeout for session-title requests (seconds). A background auxiliary task, given a generous timeout so it does not block the main flow.
pub(super) const SESSION_TITLE_REQUEST_TIMEOUT_SECS: u64 = 90;
pub(super) const SESSION_TITLE_BODY_TIMEOUT_SECS: u64 = 45;
const HISTORY_SUMMARY_USER_PREFIX: &str = "Please compress the earlier conversation below:\n\n";

/// Caller-provided runtime pieces an auxiliary model request needs.
///
/// Deliberately narrower than `App`: the serve daemon generates a session
/// title once the turn child has exited, where no `App` exists but the config,
/// an HTTP client, and the session id do.
pub(crate) struct AuxRequestContext<'a> {
    pub(crate) config: &'a AppConfig,
    pub(crate) client: &'a reqwest::Client,
    pub(crate) session_id: &'a str,
}

/// Provider key candidates for title and summary requests.
/// Resolve the model's primary key, then collect provider-specific candidates
/// through the same adapter hook used by the main request path.
fn aux_request_key_candidates(model: &str, endpoint: &str, global_fallback: &str) -> Vec<String> {
    let primary = models::api_key_for_model(model, global_fallback);
    adapter_for(models::model_adapter(model), endpoint).collect_api_keys(&primary)
}

/// Send an auxiliary HTTP request with key rotation until one succeeds.
///
/// Each key gets its own timeout so one hung key cannot stall a background
/// auxiliary task. `overall_deadline` optionally bounds the whole rotation so
/// callers cannot multiply their latency budget by the number of keys. Returns
/// the 2xx response body; when every key fails it returns the last error as
/// (kind, message), with the same kind classification as
/// [`record_title_failure`].
pub(super) async fn send_aux_chat_request_with_key_rotation(
    ctx: &AuxRequestContext<'_>,
    model: &str,
    endpoint: &str,
    http_body: Vec<u8>,
    header_timeout: Duration,
    body_timeout: Duration,
    overall_deadline: Option<Instant>,
) -> Result<String, (String, String)> {
    let keys = aux_request_key_candidates(model, endpoint, &ctx.config.api_key);
    send_aux_chat_request_for_keys(
        ctx,
        endpoint,
        http_body,
        &keys,
        header_timeout,
        body_timeout,
        overall_deadline,
    )
    .await
}

/// Send one auxiliary request with only the highest-priority configured key.
///
/// Automatic history compression uses this path because a failed attempt must
/// preserve the current projection rather than fan the same summary out across
/// fallback keys. Other auxiliary tasks retain key rotation through
/// [`send_aux_chat_request_with_key_rotation`].
async fn send_aux_chat_request_once(
    ctx: &AuxRequestContext<'_>,
    model: &str,
    endpoint: &str,
    http_body: Vec<u8>,
    header_timeout: Duration,
    body_timeout: Duration,
) -> Result<String, (String, String)> {
    let keys = aux_request_key_candidates(model, endpoint, &ctx.config.api_key);
    let Some(api_key) = keys.first() else {
        return Err((
            "request_error".to_string(),
            "no API key candidate available".to_string(),
        ));
    };
    send_aux_chat_request_for_keys(
        ctx,
        endpoint,
        http_body,
        std::slice::from_ref(api_key),
        header_timeout,
        body_timeout,
        None,
    )
    .await
}

async fn send_aux_chat_request_for_keys(
    ctx: &AuxRequestContext<'_>,
    endpoint: &str,
    http_body: Vec<u8>,
    keys: &[String],
    header_timeout: Duration,
    body_timeout: Duration,
    overall_deadline: Option<Instant>,
) -> Result<String, (String, String)> {
    let mut last_err: (String, String) = ("http_error".to_string(), "unknown".to_string());

    for (idx, api_key) in keys.iter().enumerate() {
        if overall_deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            last_err = (
                "request_timeout".to_string(),
                "auxiliary request deadline exceeded".to_string(),
            );
            break;
        }
        if idx > 0 {
            super::emit_request_diagnostic(format_args!(
                "[aux] key #{} failed, trying next key #{} ({} remaining)",
                idx - 1,
                idx,
                keys.len() - idx
            ));
        }

        let send_future =
            apply_request_auth(ctx.client.post(endpoint), endpoint, api_key, ctx.session_id)
                .header("Content-Type", "application/json")
                .body(http_body.clone())
                .send();

        let Some(header_limit) = phase_timeout(header_timeout, overall_deadline) else {
            last_err = (
                "request_timeout".to_string(),
                "auxiliary request deadline exceeded".to_string(),
            );
            break;
        };
        let response = match tokio::time::timeout(header_limit, send_future).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                last_err = ("request_error".to_string(), e.to_string());
                continue;
            }
            Err(_) => {
                last_err = (
                    "request_timeout".to_string(),
                    format!("{}s", header_limit.as_secs()),
                );
                continue;
            }
        };

        let status = response.status();
        if !status.is_success() {
            last_err = ("http_error".to_string(), format!("HTTP {status}"));
            continue;
        }

        let Some(body_limit) = phase_timeout(body_timeout, overall_deadline) else {
            last_err = (
                "request_timeout".to_string(),
                "auxiliary request deadline exceeded".to_string(),
            );
            break;
        };
        let text = match tokio::time::timeout(body_limit, response.text()).await {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => {
                last_err = ("body_read_error".to_string(), e.to_string());
                continue;
            }
            Err(_) => {
                last_err = (
                    "body_timeout".to_string(),
                    format!("{}s", body_limit.as_secs()),
                );
                continue;
            }
        };
        return Ok(text);
    }
    Err(last_err)
}

fn phase_timeout(phase: Duration, overall_deadline: Option<Instant>) -> Option<Duration> {
    match overall_deadline {
        None => Some(phase),
        Some(deadline) => {
            let remaining = deadline.saturating_duration_since(Instant::now());
            (!remaining.is_zero()).then(|| phase.min(remaining))
        }
    }
}

fn is_exported_message_heading(line: &str) -> bool {
    ["### 👤 ", "### 🤖 ", "### ⚙️ ", "### 🔧 ", "### 📝 "]
        .iter()
        .any(|prefix| line.starts_with(prefix))
}

/// Preserve message roles when extracting key lines from a truncated middle section, so old assistant conclusions are not mistaken for tool facts.
fn extract_middle_keypoints(
    middle_segment: &str,
    initial_heading: Option<&str>,
    char_budget: usize,
) -> String {
    let mut current_heading = initial_heading;
    let mut emitted_heading: Option<&str> = None;
    let mut keypoints = String::new();
    let mut keypoint_chars = 0usize;

    for line in middle_segment.lines() {
        if is_exported_message_heading(line) {
            current_heading = Some(line);
            continue;
        }

        let lower = line.to_lowercase();
        let is_key = lower.contains("error")
            || lower.contains("fail")
            || lower.contains("panic")
            || lower.contains("fix")
            || lower.contains("diff")
            || lower.contains("apply_patch")
            || lower.contains("write_file")
            || lower.contains("decision")
            || lower.contains("conclusion")
            || lower.contains("结论")
            || lower.contains("修复")
            || lower.contains("错误");
        let trimmed = line.trim();
        if !is_key || trimmed.is_empty() {
            continue;
        }

        let heading_chars = if current_heading != emitted_heading {
            current_heading.map_or(0, |heading| heading.chars().count() + 1)
        } else {
            0
        };
        let chunk_chars = heading_chars + trimmed.chars().count() + 1;
        if keypoint_chars + chunk_chars > char_budget {
            break;
        }

        if current_heading != emitted_heading
            && let Some(heading) = current_heading
        {
            keypoints.push_str(heading);
            keypoints.push('\n');
            emitted_heading = Some(heading);
        }
        keypoints.push_str(trimmed);
        keypoints.push('\n');
        keypoint_chars += chunk_chars;
    }

    keypoints
}

#[cfg(test)]
#[path = "tests/side_note_summary.rs"]
mod side_note_summary_tests;

#[cfg(test)]
mod summary_prompt_tests {
    use super::*;

    #[test]
    fn summary_prompt_configuration_preserves_default_and_literal_preferences() {
        let default = format!(include_str!("prompts/history_compressor.md"), 4_000);
        assert_eq!(history_summary_prompt(4_000, ""), default);
        assert_eq!(history_summary_prompt(4_000, " \n\t"), default);
        let configured = history_summary_prompt(4_000, "Keep {file:line} citations.");
        assert!(configured.starts_with(&default));
        assert!(configured.ends_with("Keep {file:line} citations."));
        assert!(
            configured
                .contains("subject to the provenance, uncertainty, and output-limit rules above")
        );
    }

    #[test]
    fn phase_timeout_clamps_to_deadline() {
        assert_eq!(
            phase_timeout(Duration::from_secs(15), None),
            Some(Duration::from_secs(15))
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        let limit = phase_timeout(Duration::from_secs(15), Some(deadline)).expect("time remains");
        assert!(limit <= Duration::from_secs(10));
        assert!(limit > Duration::ZERO);
    }
}

fn history_summary_prompt(max_chars: usize, additional: &str) -> String {
    let mut prompt = format!(include_str!("prompts/history_compressor.md"), max_chars);
    let additional = additional.trim();
    if !additional.is_empty() {
        prompt.push_str("\n\nAdditional summary preferences (subject to the provenance, uncertainty, and output-limit rules above):\n");
        prompt.push_str(additional);
    }
    prompt
}

struct HistoryCompressionProgress {
    local: Option<super::TransientStatusLine>,
    remote: bool,
}

impl HistoryCompressionProgress {
    fn start() -> Self {
        let remote = crate::ai::background::serve_live_streaming();
        if remote {
            crate::ai::background::publish_serve_frame(
                crate::ai::background::ServeLiveKind::CompressionStart,
                "",
            );
        }
        let mut local = (!remote).then(super::TransientStatusLine::new).flatten();
        if let Some(line) = local.as_mut() {
            line.update("Compressing history with the language model…");
        }
        Self { local, remote }
    }
}

impl Drop for HistoryCompressionProgress {
    fn drop(&mut self) {
        if let Some(line) = self.local.as_mut() {
            line.clear();
        }
        if self.remote {
            crate::ai::background::publish_serve_frame(
                crate::ai::background::ServeLiveKind::CompressionDone,
                "",
            );
        }
    }
}

/// Summarize older dialogue for context compression. Priority sampling preserves
/// recent requests, errors and decisions without letting one large message consume
/// the entire input budget.
pub(crate) async fn summarize_history_via_model(
    app: &App,
    messages: &[Message],
    max_chars: usize,
) -> Option<String> {
    if messages.is_empty() || max_chars == 0 {
        return None;
    }

    // Present priority-selected messages in their original chronological order.
    let transcript = build_summary_history_input(messages, SUMMARY_TRANSCRIPT_MAX_CHARS);
    if transcript.is_empty() {
        return None;
    }
    let cfg = crate::commonw::configw::get_all_config();
    let additional = cfg.get(
        crate::ai::config_schema::AiConfig::HISTORY_SUMMARY_PROMPT,
        "",
    );

    let messages = vec![
        Message {
            role: "system".to_string(),
            content: Value::String(history_summary_prompt(max_chars, &additional)),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "user".to_string(),
            content: Value::String(format!("{HISTORY_SUMMARY_USER_PREFIX}{transcript}")),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];

    let control_model = control_model_for_aux_tasks(app);
    let mut request_body = build_request_body(
        &control_model,
        &messages,
        false,
        false,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
    let endpoint = endpoint_for_request_model(app, &control_model);
    let http_body =
        super::protocol::build_http_body_for_request(&control_model, &endpoint, &mut request_body);
    // A summary attempt is one bounded model request. On any failure the caller
    // preserves the original projection; it must not retry the same summary
    // through fallback keys and multiply compression latency or cost.
    let ctx = AuxRequestContext {
        config: &app.config,
        client: &app.client,
        session_id: &app.session_id,
    };
    let _progress = HistoryCompressionProgress::start();
    let text = match send_aux_chat_request_once(
        &ctx,
        &control_model,
        &endpoint,
        http_body,
        Duration::from_secs(60),
        Duration::from_secs(30),
    )
    .await
    {
        Ok(text) => text,
        Err((kind, msg)) => {
            super::emit_request_diagnostic(format_args!(
                "[summary] request failed ({kind}: {msg}), skipping"
            ));
            return None;
        }
    };
    let v: Value = serde_json::from_str(&text).ok()?;
    let content = extract_router_content(&v)?;
    let trimmed = content.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

impl HistoryMessageSummarizer for App {
    fn summarize_history_messages<'a>(
        &'a self,
        messages: &'a [Message],
        max_chars: usize,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send + 'a>> {
        Box::pin(summarize_history_via_model(self, messages, max_chars))
    }
}

fn session_title_text_content(content: &Value) -> String {
    let text = match content {
        Value::Array(parts) => parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) != Some("image_url"))
            .filter_map(|part| {
                let text = super::types::extract_displayable_text(part);
                let text = text.trim();
                (!text.is_empty()).then(|| text.to_string())
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::String(text) => text.trim().to_string(),
        other => crate::ai::history::value_to_string(other)
            .trim()
            .to_string(),
    };
    // The terminal's startup-resume selection prompt can be echoed into the
    // first user message; strip that UI noise so the title model summarizes
    // the real request instead of the prompt itself.
    let (text, _) = strip_session_title_image_placeholders(&text);
    crate::ai::history::strip_terminal_prompt_echo(&text)
}

/// Letter counts by script family.
///
/// This is script detection, not language identification: every Latin-script
/// language shares one family, and Han, Kana, and Hangul are told apart by code
/// point range alone. `latin` also collects letters of other non-CJK scripts
/// (Cyrillic, Greek, ...), since the gate never needs to separate them.
#[derive(Default)]
struct TitleScriptCounts {
    han: usize,
    kana: usize,
    hangul: usize,
    latin: usize,
}

impl TitleScriptCounts {
    fn of(text: &str) -> Self {
        let mut counts = Self::default();
        for ch in text.chars().filter(|ch| ch.is_alphabetic()) {
            match ch {
                '\u{3400}'..='\u{9fff}' => counts.han += 1,
                '\u{3040}'..='\u{30ff}' => counts.kana += 1,
                '\u{ac00}'..='\u{d7a3}' => counts.hangul += 1,
                _ => counts.latin += 1,
            }
        }
        counts
    }

    fn has_letters(&self) -> bool {
        self.han + self.kana + self.hangul + self.latin > 0
    }
}

/// The script families a user writes in, for the title's wrong-script gate.
///
/// A family counts only once it has more letters than a quoted character or an
/// identifier (`/bg`) would supply. Kana implies Han, because Japanese is
/// written with both.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct UserTitleScripts {
    han: bool,
    kana: bool,
    hangul: bool,
    latin: bool,
}

/// The first user input is the only title source: later turns and the
/// assistant's answer must not change the title.
fn first_session_title_user_text(messages: &[crate::ai::history::Message]) -> Option<String> {
    messages.iter().find_map(|message| {
        if message.role != "user"
            || is_runtime_synthetic_user_message(message)
            || is_proxy_transcript_message(message)
        {
            return None;
        }
        let text = session_title_text_content(&message.content);
        if text.is_empty()
            || is_preserved_content_message(&text)
            || crate::ai::history::is_command_only_user_text(&text)
        {
            return None;
        }
        Some(text)
    })
}

fn session_title_user_script(messages: &[crate::ai::history::Message]) -> Option<UserTitleScripts> {
    let text = first_session_title_user_text(messages)?;
    let counts = TitleScriptCounts::of(&text);
    let scripts = UserTitleScripts {
        han: counts.han >= 2 || counts.kana > 0,
        kana: counts.kana > 0,
        hangul: counts.hangul > 0,
        latin: counts.latin >= 3,
    };
    (scripts.han || scripts.kana || scripts.hangul || scripts.latin).then_some(scripts)
}

/// True only for a pure wrong-script title: it has letters, and none of them
/// belong to a script family the user writes in. A French title for a French
/// user and a Japanese title for a Japanese user share the user's script and
/// pass; a Chinese-script-only title for an English user does not.
fn title_script_mismatch(title: &str, user: &UserTitleScripts) -> bool {
    let title = TitleScriptCounts::of(title);
    let shares_script = (title.han > 0 && user.han)
        || (title.kana > 0 && user.kana)
        || (title.hangul > 0 && user.hangul)
        || (title.latin > 0 && user.latin);
    title.has_letters() && !shares_script
}

/// Archive pointers are recovery metadata, not session-title material.
fn is_preserved_content_message(text: &str) -> bool {
    is_preserved_user_or_image_stub(text.trim_start())
}

fn session_title_first_user_lines(messages: &[crate::ai::history::Message]) -> Vec<String> {
    first_session_title_user_text(messages)
        .map(|content| vec![format!("user: {content}")])
        .unwrap_or_default()
}

/// Record a failed title request in the decision log, so a transport failure is
/// distinguishable from "model answered but the quality filter rejected it".
fn record_title_failure(ctx: &AuxRequestContext<'_>, reason: &str, detail: &str) {
    crate::ai::driver::decision_log::log_session_title_failure(
        crate::ai::driver::decision_log::get_decision_log_store(),
        ctx.session_id,
        crate::ai::driver::runtime_ctx::current_turn_id_or_zero(),
        reason,
        detail,
    );
}

const SESSION_TITLE_TRANSCRIPT_MAX_CHARS: usize = 8_000;
const SESSION_TITLE_TRANSCRIPT_HEAD_CHARS: usize = 2_400;

/// A long first-user message keeps its opening intent and its closing detail;
/// only the middle is dropped.
fn compact_session_title_transcript(dialog: &[String]) -> String {
    let transcript = dialog.join("\n");
    if transcript.chars().count() <= SESSION_TITLE_TRANSCRIPT_MAX_CHARS {
        return transcript;
    }

    let head: String = transcript
        .chars()
        .take(SESSION_TITLE_TRANSCRIPT_HEAD_CHARS)
        .collect();
    let tail_len = SESSION_TITLE_TRANSCRIPT_MAX_CHARS - SESSION_TITLE_TRANSCRIPT_HEAD_CHARS - 3;
    let mut tail: Vec<char> = transcript.chars().rev().take(tail_len).collect();
    tail.reverse();
    format!("{head}\n…\n{}", tail.into_iter().collect::<String>())
}

#[cfg(test)]
mod session_title_tests {
    use super::*;
    use crate::ai::history::Message;

    fn title_user_message(content: &str) -> Message {
        Message {
            role: "user".to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn title_user_script_is_detected_by_script_not_language() {
        // Latin-script languages share one family, so a French prompt is not
        // English; Han plus Kana is Japanese, not Chinese; Hangul is Korean.
        // Only the script can be told apart reliably, so that is all the gate
        // learns.
        let script = |content: &str| session_title_user_script(&[title_user_message(content)]);
        let latin_only = UserTitleScripts {
            latin: true,
            ..Default::default()
        };
        assert_eq!(
            script("why does the retry loop stop after success?"),
            Some(latin_only.clone())
        );
        assert_eq!(
            script("Pourquoi la boucle de nouvelle tentative s'arrête-t-elle ?"),
            Some(latin_only)
        );
        assert_eq!(
            script("修复 /bg 相关的问题"),
            Some(UserTitleScripts {
                han: true,
                ..Default::default()
            })
        );
        assert_eq!(
            script("再試行ループはなぜ成功後に停止するのか？"),
            Some(UserTitleScripts {
                han: true,
                kana: true,
                ..Default::default()
            })
        );
        // Kana alone still implies Han: a kanji-only title is valid Japanese.
        assert_eq!(
            script("なにこれ？"),
            Some(UserTitleScripts {
                han: true,
                kana: true,
                ..Default::default()
            })
        );
        assert_eq!(
            script("재시도 루프가 성공 후 왜 멈추나요?"),
            Some(UserTitleScripts {
                hangul: true,
                ..Default::default()
            })
        );
        // A command-only transcript has no script to gate against.
        assert_eq!(script("/cd src"), None);
    }

    #[test]
    fn only_pure_wrong_script_titles_are_rejected() {
        let user = |content: &str| {
            session_title_user_script(&[title_user_message(content)]).expect("user script")
        };
        // English user: a Chinese-script-only title is wrong-script.
        let english = user("why does the retry loop stop after success?");
        assert!(title_script_mismatch("修复重试循环", &english));
        assert!(!title_script_mismatch("Fix retry loop", &english));
        // French user: a French title shares the Latin script and must pass.
        let french = user("Pourquoi la boucle de nouvelle tentative s'arrête-t-elle ?");
        assert!(!title_script_mismatch(
            "Réparer la boucle de nouvelle tentative",
            &french
        ));
        assert!(title_script_mismatch("修复重试循环", &french));
        // Chinese user: a Latin-only title is wrong-script; mixed is fine.
        let chinese = user("修复 /bg 相关的问题");
        assert!(title_script_mismatch("Fix retry loop", &chinese));
        assert!(!title_script_mismatch("修复 /bg 确认", &chinese));
        // Japanese user: kanji, kana, or both are all valid Japanese titles.
        let japanese = user("再試行ループはなぜ成功後に停止するのか？");
        assert!(!title_script_mismatch("再試行ループの停止原因", &japanese));
        assert!(!title_script_mismatch("リトライループの修正", &japanese));
        assert!(!title_script_mismatch("再試行停止", &japanese));
        assert!(title_script_mismatch("Fix retry loop", &japanese));
        // Korean user: a Hangul title passes.
        let korean = user("재시도 루프가 성공 후 왜 멈추나요?");
        assert!(!title_script_mismatch("재시도 루프 수정", &korean));
        assert!(title_script_mismatch("Fix retry loop", &korean));
        // A letterless title has no script to be wrong in.
        assert!(!title_script_mismatch("2024", &chinese));
    }

    #[test]
    fn middle_keypoints_keep_role_provenance() {
        let middle =
            "Conclusion: guessed cause\n\n---\n\n### 🔧 TOOL\n\nError: direct diagnostic\n";

        let keypoints = extract_middle_keypoints(middle, Some("### 🤖 ASSISTANT"), 1_000);

        assert!(keypoints.contains("### 🤖 ASSISTANT\nConclusion: guessed cause"));
        assert!(keypoints.contains("### 🔧 TOOL\nError: direct diagnostic"));
    }

    #[test]
    fn summary_input_keeps_later_user_request_after_huge_message() {
        let messages = vec![
            Message {
                role: "tool".to_string(),
                content: Value::String("early-noise".repeat(20_000)),
                tool_calls: None,
                tool_call_id: Some("call-huge".to_string()),
                reasoning_content: None,
            },
            Message {
                role: "user".to_string(),
                content: Value::String("LATEST_EXPLICIT_REQUEST".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];

        let transcript = build_summary_history_input(&messages, 8_000);

        assert!(
            transcript.contains("LATEST_EXPLICIT_REQUEST"),
            "{transcript}"
        );
        assert!(transcript.chars().count() <= 8_000);
    }

    #[test]
    fn summary_message_keeps_tool_identity_when_arguments_are_huge() {
        let message: Message = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": "tool dispatch",
            "tool_calls": [{
                "id": "call-important",
                "type": "function",
                "function": {
                    "name": "execute_command",
                    "arguments": "x".repeat(100_000)
                }
            }],
            "tool_call_id": null,
            "reasoning_content": null
        }))
        .unwrap();

        let rendered = render_summary_message(&message, 2_000);

        assert!(rendered.contains("id=call-important"), "{rendered}");
        assert!(rendered.contains("name=execute_command"), "{rendered}");
        assert!(rendered.chars().count() <= 2_000);
    }

    #[test]
    fn title_transcript_keeps_text_and_omits_images() {
        let messages = vec![Message {
            role: "user".to_string(),
            content: Value::Array(vec![
                serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": "data:image/png;base64,abc" }
                }),
                serde_json::json!({ "type": "text", "text": "优化图片请求的 session title" }),
            ]),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];

        let dialog = session_title_first_user_lines(&messages);

        assert_eq!(dialog, vec!["user: 优化图片请求的 session title"]);
        assert!(!dialog[0].contains("image_url"));
        assert!(!dialog[0].contains("base64"));
    }

    #[test]
    fn title_transcript_skips_image_only_messages() {
        let messages = [
            title_user_message("[[image:one.png]]\n [[image:two.png]]"),
            Message {
                role: "user".to_string(),
                content: serde_json::json!([{
                    "type": "image_url",
                    "image_url": { "url": "data:image/png;base64,abc" }
                }]),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];

        assert!(session_title_first_user_lines(&messages).is_empty());
    }

    #[test]
    fn title_transcript_strips_inline_image_placeholders() {
        let messages = [title_user_message(
            "[[image:lead.png]]\nFix[[image:inline.png]]  the title\nKeep [[image:unfinished",
        )];

        assert_eq!(
            session_title_first_user_lines(&messages),
            ["user: Fix the title\nKeep [[image:unfinished"]
        );
    }

    #[test]
    fn title_response_rejects_placeholder_only_echoes() {
        for output in [
            "[[image:image.png]]",
            "「[[image:one.png]]\n[[image:two.png]]」",
            "`[[image:image.png]]`",
        ] {
            assert!(
                normalize_session_title_response(output).is_empty(),
                "{output}"
            );
            assert!(crate::ai::history::is_low_quality_session_title(output));
        }
        assert_eq!(
            normalize_session_title_response("[[image:image.png]]\nFix proxy titles"),
            "Fix proxy titles"
        );
    }

    #[test]
    fn title_transcript_skips_preserved_content_stubs() {
        let messages = [
            r#"[[PRESERVED_CONTENT_STUB_V1]]{"kind":"image","file_path":"/tmp/x"}"#,
            "[preserved-message-pointer-v2]\ncontent_kind: image\narchive_file_path: /tmp/x",
            "较早的用户图片内容已归档，原文未丢失。\n归档文件: /tmp/x",
        ]
        .into_iter()
        .map(|content| Message {
            role: "user".to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        })
        .collect::<Vec<_>>();

        assert!(session_title_first_user_lines(&messages).is_empty());
    }

    #[test]
    fn title_transcript_skips_command_only_user_messages() {
        let messages = vec![
            Message {
                role: "user".to_string(),
                content: Value::String("/skills pin code".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "user".to_string(),
                content: Value::String("修复渲染问题".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];

        assert_eq!(
            session_title_first_user_lines(&messages),
            vec!["user: 修复渲染问题"]
        );
    }

    #[test]
    fn title_transcript_skips_runtime_synthetic_user_messages() {
        use crate::ai::history::runtime_synthetic_user_message;
        let messages = vec![
            Message {
                role: "user".to_string(),
                content: Value::String("修复 session title".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            // In multi-subagent scenarios such as agent-team: subagent evidence handoffs are written as runtime-synthesized user messages,
            // and must not leak into the title transcript as "user: ...".
            runtime_synthetic_user_message(Value::String(
                "[Subagent evidence] 子代理交接内容...".to_string(),
            )),
        ];

        let dialog = session_title_first_user_lines(&messages);

        assert_eq!(dialog, vec!["user: 修复 session title"]);
    }

    #[test]
    fn title_transcript_uses_only_first_user_message() {
        let messages = vec![
            Message {
                role: "user".to_string(),
                content: Value::String("修复 session title".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".to_string(),
                content: Value::String("无关且很长的工具输出".repeat(100)),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".to_string(),
                content: Value::String("已改为在完整回复后生成标题".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "user".to_string(),
                content: Value::String("后续请求".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".to_string(),
                content: Value::String("后续回复".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];

        let dialog = session_title_first_user_lines(&messages);

        assert_eq!(dialog, vec!["user: 修复 session title"]);
    }

    #[test]
    fn long_title_transcript_keeps_first_user_message_head_and_tail() {
        let dialog = vec![format!("user: 任务意图{}", "a".repeat(9_000))];

        let transcript = compact_session_title_transcript(&dialog);

        assert!(transcript.starts_with("user: 任务意图"));
        assert!(transcript.ends_with('a'));
        assert!(transcript.contains("\n…\n"));
        assert!(transcript.chars().count() <= SESSION_TITLE_TRANSCRIPT_MAX_CHARS);
    }

    #[test]
    fn session_title_transcript_keeps_question_after_session_reference() {
        let first = "看看这个会话：a61322b7-e2c4-4704-8947-38014f57acf0\n\
这个会话的最后一个问题，我没有引用任何内容，为什么模型的回答看起来我引用了？是agent runtime的问题吗？";
        let messages = vec![
            title_user_message(first),
            title_user_message("改为讨论 Redis 连接"),
        ];

        let transcript =
            compact_session_title_transcript(&session_title_first_user_lines(&messages));

        assert_eq!(transcript, format!("user: {first}"));
        assert!(transcript.contains("为什么模型的回答看起来我引用了"));
        assert!(!transcript.contains("Redis"));
    }

    #[test]
    fn title_transcript_strips_terminal_resume_echo() {
        // The terminal's resume-selection prompt echoed into the first user
        // message must not reach the title model.
        let messages = vec![Message {
            role: "user".to_string(),
            content: Value::String(
                "修复一个 \"/bg\" 相关的问题。为什么一个terminal，只挂了一个session，还要确认？\n\
[resume] 当前 terminal 有 1 个挂起 session：\n\
  1. 6ebee611-40ca-4c15-9361-81d2de4e8c62  persona=default  modified=2026-09-17 15:03  suspended=2026-09-17 15:03\n\
选择要恢复的 session [回车=恢复，n=新 session]: "
                    .to_string(),
            ),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];

        let dialog = session_title_first_user_lines(&messages);

        assert_eq!(
            dialog,
            vec![
                "user: 修复一个 \"/bg\" 相关的问题。为什么一个terminal，只挂了一个session，还要确认？"
            ]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn summary_request_uses_only_the_preferred_provider_key() {
        // Named provider keys precede the global fallback. Summary requests use
        // only the preferred candidate, so a failure cannot trigger a second send.
        // Select the model from the registry to survive entry renames.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());

        let old_configw_path = std::env::var_os("CONFIGW_PATH");
        let dir = std::env::temp_dir().join(format!("configw_aux_key_test_{}", std::process::id()));
        let path = dir.join("configW");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            "api_key = \"global-invalid\"\nopencode.api_key_grewwc = \"named-valid\"\n",
        )
        .unwrap();
        unsafe { std::env::set_var("CONFIGW_PATH", &path) };
        crate::commonw::configw::refresh();

        let model = crate::ai::model_names::all()
            .iter()
            .find(|m| {
                m.adapter == crate::ai::provider::ApiProvider::OpenCode
                    && !m.name.starts_with("enc:")
            })
            .copied()
            .expect("registry must contain an OpenCode entry with a plaintext name");

        let keys = aux_request_key_candidates(
            &model.key,
            crate::ai::provider::OPENCODE_DEFAULT_ENDPOINT,
            "global-invalid",
        );
        assert_eq!(keys, vec!["named-valid", "global-invalid"]);

        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 4_096];
            let _ = socket.read(&mut request).await.unwrap();
            socket
                .write_all(
                    b"HTTP/1.1 400 Bad Request\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                )
                .await
                .unwrap();
            if let Ok(Ok((mut retry, _))) =
                tokio::time::timeout(Duration::from_millis(250), listener.accept()).await
            {
                let _ = retry.read(&mut request).await.unwrap();
                retry
                    .write_all(
                        b"HTTP/1.1 400 Bad Request\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    )
                    .await
                    .unwrap();
                true
            } else {
                false
            }
        });
        let config = AppConfig {
            api_key: "global-invalid".to_string(),
            base_history_file: Default::default(),
            history_file: Default::default(),
            endpoint: String::new(),
            vl_default_model: String::new(),
            history_max_chars: 0,
            history_keep_last: 0,
            history_summary_max_chars: 0,
            intent_model: None,
        };
        let client = reqwest::Client::new();
        let ctx = AuxRequestContext {
            config: &config,
            client: &client,
            session_id: "summary-single-request-test",
        };
        let result = send_aux_chat_request_once(
            &ctx,
            &model.key,
            &endpoint,
            b"{}".to_vec(),
            Duration::from_secs(2),
            Duration::from_secs(2),
        )
        .await;
        assert!(result.is_err());
        assert!(
            !server.await.unwrap(),
            "summary failure must not retry with the fallback API key"
        );

        // Restore the previous CONFIGW_PATH (if any) so later tests in this process are unaffected.
        match old_configw_path {
            Some(old) => unsafe { std::env::set_var("CONFIGW_PATH", old) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Generate a short summarizing title for the conversation with the LLM.
/// Feeds the session list and the prompt's top line.
pub(crate) async fn generate_session_title_via_model(
    app: &App,
    messages: &[crate::ai::history::Message],
) -> Option<String> {
    let ctx = AuxRequestContext {
        config: &app.config,
        client: &app.client,
        session_id: &app.session_id,
    };
    generate_session_title_with_context(&ctx, &app.current_model, messages).await
}

/// [`generate_session_title_via_model`] for callers that hold an
/// [`AuxRequestContext`] instead of an `App` (the serve daemon generates the
/// title once the turn child has exited; see
/// `driver::turn_runtime::generate_session_title_outside_turn`).
pub(crate) async fn generate_session_title_with_context(
    ctx: &AuxRequestContext<'_>,
    current_model: &str,
    messages: &[crate::ai::history::Message],
) -> Option<String> {
    if messages.is_empty() {
        return None;
    }

    // The title is generated from the first user input only; the assistant's
    // answer and later turns must not affect it. Omit image_url parts so
    // screenshot content cannot skew the title.
    let dialog = session_title_first_user_lines(messages);

    if dialog.is_empty() {
        return None;
    }

    let transcript = compact_session_title_transcript(&dialog);
    let user_script = session_title_user_script(messages);

    // The language policy lives in the system prompt alone; the user turn
    // carries only the first user message, so no per-request language label
    // can misname a French or Japanese conversation.
    let system_prompt = include_str!("prompts/session_title.md");
    // End with a complete output instruction instead of a colon cue: "Generate
    // the title:" invites a labeled completion ("Chinese title: ..."). The
    // system prompt owns the output contract; the user turn supplies only the
    // source message.
    let user_prompt = format!(
        "User's first message:\n\n{transcript}\n\nWrite the title. Output only the title text, nothing else."
    );

    let control_model = control_model_for_aux_tasks_from(ctx.config, current_model);
    let title_model = control_model;
    let user_content = Value::String(user_prompt);

    let title_messages = vec![
        crate::ai::history::Message {
            role: "system".to_string(),
            content: serde_json::Value::String(system_prompt.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        crate::ai::history::Message {
            role: "user".to_string(),
            content: user_content,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];

    let mut request_body = build_request_body(
        &title_model,
        &title_messages,
        false,
        false,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
    let endpoint = models::endpoint_for_model(&title_model, &ctx.config.endpoint);
    let http_body =
        super::protocol::build_http_body_for_request(&title_model, &endpoint, &mut request_body);

    // Try provider key candidates in adapter priority order so named keys can
    // precede the global fallback. If all fail, log the last error.
    let text = match send_aux_chat_request_with_key_rotation(
        ctx,
        &title_model,
        &endpoint,
        http_body,
        Duration::from_secs(SESSION_TITLE_REQUEST_TIMEOUT_SECS),
        Duration::from_secs(SESSION_TITLE_BODY_TIMEOUT_SECS),
        None,
    )
    .await
    {
        Ok(text) => text,
        Err((kind, msg)) => {
            record_title_failure(ctx, &kind, &msg);
            return None;
        }
    };

    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            record_title_failure(ctx, "json_parse_error", &e.to_string());
            return None;
        }
    };
    let content = match extract_router_content(&v) {
        Some(c) => c,
        None => {
            record_title_failure(ctx, "extract_router_content_none", "");
            return None;
        }
    };
    // Strip reasoning before removing wrapping quotes and before logging failures.
    let content = crate::ai::history::strip_think_tags(&content);
    let result = normalize_session_title_response(&content);
    if result.is_empty() {
        record_title_failure(ctx, "empty_title_after_cleanup", &content);
        return None;
    }

    if let Some(user_script) = user_script.as_ref()
        && title_script_mismatch(&result, user_script)
    {
        record_title_failure(
            ctx,
            "script_mismatch",
            &format!("{user_script:?}: {result}"),
        );
        return None;
    }

    Some(result)
}

fn normalize_session_title_response(content: &str) -> String {
    normalize_generated_session_title(
        content
            .trim_matches(|ch: char| ch.is_whitespace() || matches!(ch, '"' | '「' | '」' | '\'')),
    )
}

/// Submit parsed `StreamUsage` and model/latency information to the kernel's
/// LLM device. Shared by foreground and auxiliary request paths; callers
/// without an `App` can use [`charge_llm_usage_via_kernel`].
///
/// The kernel takes care of:
///   - converting prompt/completion tokens to cost_micros (via `llm_price`)
///   - calling `rusage_charge` so rlimit enforcement stays authoritative
///   - emitting a `trace_event("llm.account", ...)` for observability
pub(crate) fn charge_llm_usage_to_kernel(
    app: &App,
    requested_model: &str,
    usage: &StreamUsage,
    latency_ms: u64,
) -> Option<aios_kernel::primitives::LlmAccountOutcome> {
    charge_llm_usage_via_kernel(&app.os, requested_model, usage, latency_ms)
}

/// Equivalent to [`charge_llm_usage_to_kernel`], but takes a `SharedKernel`
/// directly. Intended for callers without an `App` handle (e.g. background
/// reflection callers): `GLOBAL_OS` and `App.os` share the same
/// `Arc<Mutex<Kernel>>`, so the accounting semantics are identical.
pub(crate) fn charge_llm_usage_via_kernel(
    os: &aios_kernel::kernel::SharedKernel,
    requested_model: &str,
    usage: &StreamUsage,
    latency_ms: u64,
) -> Option<aios_kernel::primitives::LlmAccountOutcome> {
    // Fast path: a zero-usage report is noise.
    if usage.prompt_tokens == 0 && usage.completion_tokens == 0 {
        return None;
    }
    let cached = usage
        .prompt_tokens_details
        .as_ref()
        .map(|d| d.cached_tokens)
        .unwrap_or(0);
    let reasoning = usage
        .completion_tokens_details
        .as_ref()
        .map(|d| d.reasoning_tokens)
        .unwrap_or(0);
    let report = aios_kernel::primitives::LlmUsageReport {
        model: requested_model.to_string(),
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        reasoning_tokens: reasoning,
        cached_prompt_tokens: cached,
        latency_ms,
    };
    settle_kernel_usage(os, None, |kernel, pid| {
        kernel.llm_account_attributed(pid, report, current_usage_attribution())
    })
}

pub(super) fn current_usage_attribution() -> aios_kernel::primitives::LlmUsageAttribution {
    let source = if crate::ai::driver::runtime_ctx::current_subagent_depth() > 0 {
        "subagent:kernel"
    } else {
        "main"
    };
    aios_kernel::primitives::LlmUsageAttribution {
        source: Some(source),
        receipt: None,
    }
}

/// Billing owner captured before dispatching an external process or blocking worker.
#[derive(Clone)]
pub(crate) struct LlmUsageAccount {
    pub(crate) os: aios_kernel::kernel::SharedKernel,
    pub(crate) pid: u64,
    _temporary: Option<Arc<PreTurnUsageProcess>>,
}

impl LlmUsageAccount {
    pub(crate) fn new(os: aios_kernel::kernel::SharedKernel, pid: u64) -> Self {
        Self {
            os,
            pid,
            _temporary: None,
        }
    }

    pub(crate) fn capture_for_sync_external(os: &aios_kernel::kernel::SharedKernel) -> Option<Self> {
        let mut kernel = os.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pid) = kernel.current_process_id() {
            return Some(Self::new(os.clone(), pid));
        }
        // Image pre-parse can dispatch before the parent foreground turn.
        // Reserve a non-foreground owner and withdraw it from the ready queue
        // under the same lock so pending settlements cannot park the REPL.
        let pid = match kernel.spawn(
            None,
            "External subagent usage".to_string(),
            String::new(),
            10,
            usize::MAX,
            None,
            None,
        ) {
            Ok(pid) => pid,
            Err(error) => {
                eprintln!("[TokenUsage] could not allocate a pre-turn usage owner: {error}");
                return None;
            }
        };
        kernel
            .take_ready_process(pid)
            .expect("new billing owner is ready");
        Some(Self {
            os: os.clone(),
            pid,
            _temporary: Some(Arc::new(PreTurnUsageProcess {
                os: os.clone(),
                pid,
            })),
        })
    }

    pub(crate) fn record_reported_tokens(
        &self,
        model: &str,
        tokens: aios_kernel::primitives::LlmReportedTokens,
        attribution: aios_kernel::primitives::LlmUsageAttribution,
    ) {
        use crate::ai::tools::storage::token_usage_store as store;

        // Claim before configuration or lock work so even a direct receipt
        // caller is visible to a shutdown timeout snapshot.
        let claim = attribution.receipt.is_some().then(ReceiptSettlementClaim::new);
        if attribution.receipt.is_some() && store::is_enabled() {
            // The claim lives in a pending receipt until its durable commit.
            let _drain_guard = store::drain_lock();
            let record = self
                .os
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .llm_prepare_reported_usage(self.pid, model.to_string(), tokens, attribution);
            let pending = PendingReceipt {
                account: self.clone(),
                record,
                _claim: claim.expect("receipt branch creates a settlement claim"),
            };
            if let Err(error) = pending.commit(store::persist_receipted) {
                eprintln!("[TokenUsage] receipt settlement deferred: {error}");
                pending_usage().receipts.push(pending);
            }
            return;
        }

        // A queued report can settle after its task PID is reclaimed. The
        // kernel still appends the usage row. Per-PID quota and usage counters
        // need the process table entry.
        let _ = settle_kernel_usage(&self.os, Some(self.pid), |kernel, pid| {
            kernel.llm_account_reported_attributed(pid, model.to_string(), tokens, attribution)
        });
    }
}

static RECEIPT_SETTLEMENT_CLAIMS: AtomicUsize = AtomicUsize::new(0);

/// A nonblocking signal that a receipt is active or awaiting durable settlement.
/// This is deliberately independent of the drain and store locks: shutdown can
/// inspect it even when ordinary SQLite persistence is stalled.
struct ReceiptSettlementClaim;

impl ReceiptSettlementClaim {
    fn new() -> Self {
        RECEIPT_SETTLEMENT_CLAIMS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for ReceiptSettlementClaim {
    fn drop(&mut self) {
        RECEIPT_SETTLEMENT_CLAIMS.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(crate) fn receipt_settlement_pending() -> bool {
    RECEIPT_SETTLEMENT_CLAIMS.load(Ordering::SeqCst) != 0
}

struct PendingReceipt {
    account: LlmUsageAccount,
    record: aios_kernel::primitives::LlmUsageRecord,
    _claim: ReceiptSettlementClaim,
}

impl PendingReceipt {
    fn commit(
        &self,
        persist: impl FnOnce(&aios_kernel::primitives::LlmUsageRecord) -> Result<bool, String>,
    ) -> Result<(), String> {
        // SQLite owns the cross-process decision. A crash after commit leaves
        // the durable row intact; kernel counters are local to this process.
        if persist(&self.record)? {
            self.account
                .os
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .llm_account_prepared_usage(self.record.clone());
        }
        Ok(())
    }
}

#[derive(Default)]
struct PendingUsage {
    ledger: Vec<aios_kernel::primitives::LlmUsageRecord>,
    ledger_head: u64,
    receipts: Vec<PendingReceipt>,
}

impl PendingUsage {
    fn persist_ledger(
        &mut self,
        persist: impl FnOnce(&[aios_kernel::primitives::LlmUsageRecord], u64) -> Result<(), String>,
    ) -> Result<(), String> {
        if !self.ledger.is_empty() {
            persist(&self.ledger, self.ledger_head)?;
            self.ledger.clear();
        }
        Ok(())
    }

    fn retry_once(
        &mut self,
        deadline: Instant,
        persist_ledger: impl FnOnce(
            &[aios_kernel::primitives::LlmUsageRecord],
            u64,
        ) -> Result<(), String>,
        mut persist_receipt: impl FnMut(
            &aios_kernel::primitives::LlmUsageRecord,
        ) -> Result<bool, String>,
    ) -> Result<(), String> {
        if self.ledger.is_empty() && self.receipts.is_empty() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            // Ordinary usage is telemetry: leave it queued for a later
            // best-effort attempt rather than reversing a successful turn.
            return if self.receipts.is_empty() {
                Ok(())
            } else {
                Err("timed out retrying uncommitted receipted usage".to_string())
            };
        }
        if let Err(error) = self.persist_ledger(persist_ledger) {
            // Keep the batch for a future attempt, but do not make ordinary
            // telemetry persistence a condition for turn success.
            eprintln!("[TokenUsage] ordinary ledger settlement deferred: {error}");
        }
        let mut error = None;
        self.receipts.retain(|receipt| {
            if Instant::now() >= deadline {
                return true;
            }
            match receipt.commit(&mut persist_receipt) {
                Ok(()) => false,
                Err(failure) => {
                    error = Some(failure);
                    true
                }
            }
        });
        if self.receipts.is_empty() {
            Ok(())
        } else {
            Err(error
                .unwrap_or_else(|| "timed out retrying uncommitted receipted usage".to_string()))
        }
    }
}

fn pending_usage() -> std::sync::MutexGuard<'static, PendingUsage> {
    static PENDING: std::sync::LazyLock<std::sync::Mutex<PendingUsage>> =
        std::sync::LazyLock::new(Default::default);
    PENDING.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Retry receipt-bearing records strictly, while ordinary token telemetry stays
/// best-effort and cannot change the outcome of an already-successful turn.
pub(crate) fn retry_pending_usage_once(deadline: Instant) -> Result<(), String> {
    use crate::ai::tools::storage::token_usage_store as store;

    let _drain_guard = store::drain_lock();
    pending_usage().retry_once(deadline, store::persist_drained, store::persist_receipted)
}

/// Keep the pre-turn billing owner alive for the reader and queued settlements.
/// A descendant holding stdout open can keep its account alive until the
/// reader exits or the host process ends. This owner stays outside scheduling.
struct PreTurnUsageProcess {
    os: aios_kernel::kernel::SharedKernel,
    pid: u64,
}

impl Drop for PreTurnUsageProcess {
    fn drop(&mut self) {
        use crate::ai::driver::{TASK_PID, terminate_and_cleanup};
        TASK_PID.sync_scope(None, || {
            let mut kernel = self
                .os
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let current = kernel.current_process_id();
            terminate_and_cleanup(kernel.as_mut(), self.pid, "Usage settled".to_string(), true);
            kernel.set_current_pid(current.filter(|pid| *pid != self.pid));
        });
    }
}

pub(super) fn settle_kernel_usage(
    os: &aios_kernel::kernel::SharedKernel,
    pid: Option<u64>,
    account: impl FnOnce(
        &mut (dyn aios_kernel::kernel::Kernel + Send),
        u64,
    ) -> aios_kernel::primitives::LlmAccountOutcome,
) -> Option<aios_kernel::primitives::LlmAccountOutcome> {
    use crate::ai::tools::storage::token_usage_store as store;

    let _drain_guard = store::drain_lock();
    let mut pending = pending_usage();
    let outcome = {
        let mut guard = match os.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        // Synchronous kernel tasks use the same caller context for billing,
        // quota checks, and syscalls. Their usage is skipped when that context
        // has no PID until the driver gives them a full process lifecycle.
        let pid = pid.or_else(|| guard.current_process_id())?;
        let outcome = account(guard.as_mut(), pid);
        // Hold failed records outside the bounded kernel ring until commit.
        let cursor = pending.ledger_head.max(store::drain_cursor());
        pending.ledger.extend(
            guard
                .llm_usage_drain_since(cursor)
                .into_iter()
                // Receipted reports were either committed before they reached
                // the kernel or accounted with persistence disabled.
                .filter(|record| record.attribution.receipt.is_none()),
        );
        pending.ledger_head = guard.llm_usage_head_seq();
        outcome
    };
    if let Err(error) = pending.persist_ledger(store::persist_drained) {
        eprintln!("[TokenUsage] ledger settlement deferred: {error}");
    }
    Some(outcome)
}

#[cfg(test)]
mod usage_account_tests {
    use super::*;
    use aios_kernel::primitives::{LlmReportedTokens, LlmUsageAttribution, LlmUsageReceipt};

    fn pending_receipt_fixture() -> PendingReceipt {
        let os = aios_kernel::kernel::new_shared_kernel(aios_kernel::local::LocalOS::new());
        let account = LlmUsageAccount::capture_for_sync_external(&os).unwrap();
        let record = os.lock().unwrap().llm_prepare_reported_usage(
            account.pid,
            "fixture".into(),
            LlmReportedTokens {
                prompt_tokens: Some(25),
                ..Default::default()
            },
            LlmUsageAttribution {
                source: Some("proxy:traecli"),
                receipt: Some(LlmUsageReceipt {
                    backend: "traecli",
                    thread_id: "thread".into(),
                    turn_id: "turn".into(),
                }),
            },
        );
        PendingReceipt {
            account,
            record,
            _claim: ReceiptSettlementClaim::new(),
        }
    }

    #[test]
    fn token_usage_commit_failure_retains_ledger_batch_and_receipt_replay_skips_charge() {
        let first = pending_receipt_fixture();
        let replay = pending_receipt_fixture();
        let used_tokens = |receipt: &PendingReceipt| {
            let kernel = receipt.account.os.lock().unwrap();
            kernel.rusage_get(receipt.record.pid).unwrap().tokens_in
        };
        let mut batch = PendingUsage {
            ledger: vec![first.record.clone()],
            ledger_head: 4,
            ..Default::default()
        };
        assert!(
            batch
                .persist_ledger(|_, _| Err("database locked".into()))
                .is_err()
        );
        assert_eq!(batch.ledger.len(), 1);
        batch
            .persist_ledger(|rows, head| {
                assert_eq!(rows[0].prompt_tokens, 25);
                assert_eq!(head, 4);
                Ok(())
            })
            .unwrap();
        assert!(batch.ledger.is_empty());

        assert!(first.commit(|_| Err("database locked".into())).is_err());
        assert_eq!(used_tokens(&first), 0);
        first.commit(|_| Ok(true)).unwrap();
        assert_eq!(used_tokens(&first), 25);
        replay.commit(|_| Ok(false)).unwrap();
        assert_eq!(used_tokens(&replay), 0);
        assert!(
            replay
                .account
                .os
                .lock()
                .unwrap()
                .llm_usage_drain_since(0)
                .is_empty()
        );
    }

    #[test]
    fn ordinary_usage_persistence_failure_does_not_fail_turn_settlement() {
        let fixture = pending_receipt_fixture();
        let mut record = fixture.record.clone();
        record.attribution.receipt = None;
        let mut pending = PendingUsage {
            ledger: vec![record],
            ledger_head: 4,
            ..Default::default()
        };
        let mut receipt_attempts = 0;
        pending
            .retry_once(
                Instant::now() + Duration::from_secs(1),
                |_, _| Err("database locked".into()),
                |_| {
                    receipt_attempts += 1;
                    Ok(true)
                },
            )
            .unwrap();
        assert_eq!(pending.ledger.len(), 1, "ordinary usage remains retryable");
        assert_eq!(receipt_attempts, 0);

        // Even an expired best-effort retry is not a turn failure.
        pending
            .retry_once(Instant::now(), |_, _| Ok(()), |_| Ok(true))
            .unwrap();
    }

    #[test]
    fn receipted_usage_persistence_failure_remains_strict_and_retries() {
        let fixture = pending_receipt_fixture();
        let mut pending = PendingUsage {
            receipts: vec![fixture],
            ..Default::default()
        };
        let error = pending
            .retry_once(
                Instant::now() + Duration::from_secs(1),
                |_, _| Ok(()),
                |_| Err("migration failed".into()),
            )
            .unwrap_err();
        assert!(error.contains("migration failed"), "{error}");
        assert_eq!(pending.receipts.len(), 1);

        pending
            .retry_once(
                Instant::now() + Duration::from_secs(1),
                |_, _| Ok(()),
                |_| Ok(true),
            )
            .unwrap();
        assert!(pending.receipts.is_empty());
    }

    #[test]
    fn sync_external_usage_pid_survives_until_last_account_drops() {
        let os = aios_kernel::kernel::new_shared_kernel(aios_kernel::local::LocalOS::new());
        let account = LlmUsageAccount::capture_for_sync_external(&os).unwrap();
        let pid = account.pid;
        let queued = account.clone();
        drop(account);
        let foreground = {
            let mut kernel = os.lock().unwrap();
            assert_eq!(kernel.current_process_id(), None);
            assert!(!kernel.has_pending_foreground_process());
            assert!(!kernel.has_ready());
            assert!(kernel.get_process(pid).is_some());
            kernel.begin_foreground("next".into(), String::new(), 10, 0, None)
        };
        drop(queued);
        let kernel = os.lock().unwrap();
        assert!(kernel.get_process(pid).is_none());
        assert_eq!(kernel.current_process_id(), Some(foreground));
    }
}
