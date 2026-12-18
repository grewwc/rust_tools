// =============================================================================
// Note/Memo Search + Knowledge Consolidation CLI Subsystem
// =============================================================================
// =============================================================================

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::ai::cli::ParsedCli;
use crate::ai::theme::{BOLD, DIM, RESET};
use crate::ai::tools::service::memory::normalized_memory_id;
use crate::ai::tools::storage::memory_store::{AgentMemoryEntry, MemoryStore};
use crate::ai::types::{App, clear_stream_cancel};

use super::signal::ForegroundTurnGuard;

/// Read recent history entries from the session file.
/// Used by auto-routing to understand conversation context.
pub(super) fn read_recent_history(app: &App) -> Vec<crate::ai::history::Message> {
    use crate::ai::history::{build_message_arr, read_recent_messages_sqlite};

    let is_sqlite_history = matches!(
        app.session_history_file
            .extension()
            .and_then(|ext| ext.to_str()),
        Some("sqlite") | Some("db")
    );

    if is_sqlite_history {
        return read_recent_messages_sqlite(app.session_history_file.as_path(), 10)
            .unwrap_or_default();
    }

    build_message_arr(10, &app.session_history_file)
        .map(|entries| entries.into_iter().rev().collect())
        .unwrap_or_default()
}

pub(super) fn note_search_interactive_mode(cli: &ParsedCli) -> bool {
    if !cli.note_search {
        return false;
    }
    if cli.interactive {
        return true;
    }
    // `a -ns` with no substantive query content (whitespace does not count)
    // automatically enters interactive mode, equivalent to `a -ns -i`; only a query
    // with content stays a one-shot single-round retrieval.
    !cli.args.iter().any(|arg| !arg.trim().is_empty())
}

/// If the clipboard holds an image, a vision model interprets the content;
/// otherwise use the text following `-n`; if there is no text either, open the
/// multi-line input box for the user to type it.
pub(super) async fn handle_note_save(app: &mut App) -> Result<(), Box<dyn std::error::Error>> {
    use arboard::Clipboard;
    use image::buffer::ConvertBuffer;
    use image::{ImageBuffer, Rgb, Rgba};
    use std::fs;

    let store = MemoryStore::from_env_or_config();
    // -n is a string flag and only captures the first token after it (e.g. in
    // `a -n aeolus prod log path: ...` only "aeolus" becomes the note value), and the
    // remaining tokens fall into positional args. The positional args are joined back
    // here so the content is not truncated and later retrieval can find the full note.
    let provided_text = {
        let mut parts: Vec<String> = Vec::new();
        if let Some(text) = app.cli.note.clone() {
            let text = text.trim();
            if !text.is_empty() {
                parts.push(text.to_string());
            }
        }
        let extra = app.cli.args.join(" ");
        let extra = extra.trim();
        if !extra.is_empty() {
            parts.push(extra.to_string());
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" "))
        }
    };

    // Store clipboard images beside the memory file so saved memos retain
    // their attachment paths.
    let images_dir = store
        .path()
        .parent()
        .map(|parent| parent.join("note_images"))
        .unwrap_or_else(|| PathBuf::from("note_images"));

    let clipboard_image_path: Option<String> = match Clipboard::new() {
        Ok(mut clipboard) => {
            if let Ok(image) = clipboard.get_image() {
                let data = image.bytes;
                if !data.is_empty() {
                    let image_buf = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(
                        image.width as u32,
                        image.height as u32,
                        data.to_vec(),
                    );
                    if let Some(buf) = image_buf {
                        let rgb_buf: ImageBuffer<Rgb<u8>, Vec<u8>> = buf.convert();
                        if let Err(err) = fs::create_dir_all(&images_dir) {
                            eprintln!("[note] Failed to create image dir: {}", err);
                            None
                        } else {
                            let file_name = format!(
                                "note_{}_{}.png",
                                chrono::Local::now().format("%Y%m%d_%H%M%S"),
                                std::process::id()
                            );
                            let save_path = images_dir.join(file_name);
                            if rgb_buf.save(&save_path).is_ok() {
                                Some(save_path.to_string_lossy().into_owned())
                            } else {
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        }
        Err(_) => None,
    };

    let (note_content, note_model): (String, Option<String>) = if let Some(image_path) =
        &clipboard_image_path
    {
        println!("[note] Detected image in clipboard, analyzing...");

        let model = crate::ai::models::determine_vl_model(&app.current_model);

        let content = crate::ai::request::build_content(
            &model,
            "请详细描述这张图片的内容，包括关键信息、文字、数据等。用中文回答。",
            &[image_path.clone()],
        )?;

        let messages = vec![serde_json::json!({
            "role": "user",
            "content": content,
        })];

        match crate::ai::request::do_request_json(app, &model, &messages, false, false).await {
            Ok(response) => (
                crate::ai::request::extract_response_text(&response)
                    .unwrap_or_else(|| "无法获取模型响应".to_string()),
                Some(model),
            ),
            Err(err) => {
                eprintln!("[note] Failed to analyze image: {}", err);
                let _ = fs::remove_file(image_path);
                return Err(err);
            }
        }
    } else {
        // Ask the model to organize CLI/editor text before saving; retain raw
        // input if organization fails or returns no text.
        let raw = if let Some(text) = provided_text.filter(|t| !t.trim().is_empty()) {
            text
        } else {
            // Neither image nor text: open the multi-line input box so the user can
            // enter the content to save.
            println!("[note] 剪贴板没有图片，请输入要保存的内容（多行；提交后保存，留空取消）：");
            let input = match app.prompt_editor.as_mut() {
                Some(editor) => editor.read_multi_line().ok().flatten(),
                None => None,
            };
            match input {
                Some(s) if !s.trim().is_empty() => s,
                _ => {
                    eprintln!("[note] 未输入任何内容，已取消");
                    return Err("no content to save".into());
                }
            }
        };

        // Ask the model to interpret and organize the user input so it works better
        // as a knowledge-base memo.
        println!("[note] 正在整理内容...");
        let model = crate::ai::models::initial_model(&app.cli);
        let messages = vec![
            serde_json::json!({
                "role": "system",
                "content": "你是一个笔记整理助手。请把用户输入的内容理解、整理、改写为一条清晰、结构化、便于日后检索的笔记。\
                            保留所有关键信息和事实，去除口语化冗余，必要时用简洁的要点组织。直接输出整理后的笔记正文，不要添加任何解释或前后缀。用中文回答。",
            }),
            serde_json::json!({
                "role": "user",
                "content": raw,
            }),
        ];
        match crate::ai::request::do_request_json(app, &model, &messages, false, false).await {
            Ok(response) => {
                match crate::ai::request::extract_response_text(&response)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                {
                    Some(text) => (text, Some(model.clone())),
                    // An empty response retains raw input without model attribution.
                    None => (raw, None),
                }
            }
            Err(err) => {
                // On organization failure fall back to saving the raw input so user
                // content is not lost.
                eprintln!("[note] 整理失败，保存原始输入: {}", err);
                (raw, None)
            }
        }
    };

    // Save to the knowledge base (the image is already persisted; its path is
    // written to image_path for later reference)
    let now = chrono::Local::now().to_rfc3339();
    let entry = AgentMemoryEntry {
        id: Some(format!("mem_{}", uuid::Uuid::new_v4().simple())),
        timestamp: now,
        category: "memo".to_string(),
        note: note_content.clone(),
        tags: vec![],
        source: Some("cli_note".to_string()),
        priority: Some(150),
        owner_pid: None,
        owner_pgid: None,
        image_path: clipboard_image_path.clone(),
        distilled: None,
        model: note_model,
    };

    match store.append(&entry) {
        Ok(()) => {
            if let Some(image_path) = &clipboard_image_path {
                println!(
                    "[note] Image content saved to knowledge base [memo] (image: {}):",
                    image_path
                );
            } else {
                println!("[note] Saved to knowledge base [memo]:");
            }
            println!("  {}", note_content.chars().take(200).collect::<String>());
            if note_content.chars().count() > 200 {
                println!("  ...");
            }
        }
        Err(err) => {
            eprintln!("[note] Failed to save: {}", err);
            return Err(err.into());
        }
    }
    Ok(())
}

/// A lightweight terminal "Searching..." spinner.
///
/// Refreshes the spinner in place on stderr using carriage returns `\r`; on
/// `stop()` / drop it clears the current line so the following formal output
/// (formal results go to stdout) is not polluted. Enabled only when stderr is a
/// TTY; silently disabled for pipes/redirects to avoid writing garbage characters.
struct SearchSpinner {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl SearchSpinner {
    fn start(label: &str) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        // With a non-TTY (piped/redirected) stderr, draw no animation and return an
        // inert spinner.
        if !std::io::IsTerminal::is_terminal(&std::io::stderr()) {
            return Self { stop, handle: None };
        }
        let label = label.to_string();
        let stop_cloned = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            use std::io::Write as _;
            const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let mut i = 0usize;
            while !stop_cloned.load(Ordering::Relaxed) {
                let mut err = std::io::stderr();
                let _ = write!(err, "\r{} {}...", FRAMES[i % FRAMES.len()], label);
                let _ = err.flush();
                i += 1;
                std::thread::sleep(Duration::from_millis(80));
            }
            // Clear the current line (wide enough to cover "<frame> <label>...").
            let mut err = std::io::stderr();
            let _ = write!(err, "\r{}\r", " ".repeat(label.len() + 8));
            let _ = err.flush();
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }

    fn stop(self) {
        drop(self);
    }
}

impl Drop for SearchSpinner {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

const NOTE_SEARCH_QUERY_HISTORY_MAX_MESSAGES: usize = 4;
const NOTE_SEARCH_QUERY_HISTORY_MAX_CHARS: usize = 200;

fn truncate_note_search_excerpt(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out = trimmed.chars().take(max_chars).collect::<String>();
    out.push_str("...");
    out
}

fn build_note_search_retrieval_query(
    question: &str,
    _recent_history: &[crate::ai::history::Message],
) -> String {
    // Lexical retrieval scores only the current question. Mixing recent turns
    // into this string adds their tokens to the overlap denominator and
    // promotes stale matches; the model receives history separately for
    // pronoun/follow-up understanding.
    let question = question.trim();
    if question.is_empty() {
        return String::new();
    }
    question.to_string()
}

fn build_note_search_history_query(recent_history: &[crate::ai::history::Message]) -> String {
    let snippets = recent_history
        .iter()
        .filter(|message| matches!(message.role.as_str(), "user" | "assistant"))
        .filter_map(|message| {
            let content = crate::ai::history::value_to_string(&message.content);
            let content =
                truncate_note_search_excerpt(&content, NOTE_SEARCH_QUERY_HISTORY_MAX_CHARS);
            if content.is_empty() {
                return None;
            }
            let role = if message.role == "user" {
                "用户"
            } else {
                "助手"
            };
            Some(format!("{role}: {content}"))
        })
        .take(NOTE_SEARCH_QUERY_HISTORY_MAX_MESSAGES)
        .collect::<Vec<_>>();
    let mut snippets = snippets;
    snippets.reverse();

    snippets.join("\n")
}

fn build_note_search_chat_history(
    app: &App,
    history_count: usize,
) -> Result<Vec<serde_json::Value>, Box<dyn std::error::Error>> {
    let overflow_dir = {
        let store = crate::ai::history::SessionStore::new(app.config.history_file.as_path());
        Some(store.session_assets_dir(&app.session_id))
    };
    let history = crate::ai::history::build_context_history(
        history_count,
        &app.session_history_file,
        app.config.history_max_chars,
        app.config.history_keep_last,
        app.config.history_summary_max_chars,
        overflow_dir,
        crate::ai::driver::runtime_ctx::effective_cwd()
            .ok()
            .as_deref(),
    )?;

    Ok(history
        .into_iter()
        .filter(|message| matches!(message.role.as_str(), "user" | "assistant"))
        .filter_map(|message| {
            let content = crate::ai::history::value_to_string(&message.content);
            let content = content.trim().to_string();
            if content.is_empty() {
                return None;
            }
            Some(serde_json::json!({
                "role": message.role,
                "content": content,
            }))
        })
        .collect())
}

fn select_note_search_candidates<'a>(
    candidates: &'a [crate::ai::tools::service::memory::ScoredMemo],
) -> Vec<&'a crate::ai::tools::service::memory::ScoredMemo> {
    candidates
        .iter()
        .filter(|candidate| note_search_candidate_is_relevant(candidate))
        .collect()
}

fn note_search_candidate_is_relevant(
    candidate: &crate::ai::tools::service::memory::ScoredMemo,
) -> bool {
    if candidate.score >= 3.0 {
        return true;
    }
    if candidate.matched_tokens == 0 {
        return false;
    }
    candidate.query_token_count <= 2 || candidate.matched_tokens * 2 >= candidate.query_token_count
}

async fn answer_memo_search(
    app: &App,
    question: &str,
    history_count: usize,
) -> Result<String, Box<dyn std::error::Error>> {
    let question = question.trim().to_string();
    if question.is_empty() {
        eprintln!("[note-search] 用法: a -ns <查询内容>");
        return Err("note-search requires a query".into());
    }

    // Retrieval plus model summarization can both take a while; show a
    // "Searching..." spinner (cleared automatically before output).
    let _spinner = SearchSpinner::start("Searching memo");
    let interactive = note_search_interactive_mode(&app.cli);
    let recent_history = if interactive {
        read_recent_history(app)
    } else {
        Vec::new()
    };
    let retrieval_query = if interactive {
        build_note_search_retrieval_query(&question, &recent_history)
    } else {
        question.clone()
    };

    // Notes saved by `a -n` are always memos; notebook retrieval never mixes in
    // other internal knowledge categories.
    let mut candidates = match crate::ai::tools::service::memory::search_memo_candidates_scored(
        &retrieval_query,
        20,
        true,
    ) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("[note-search] 检索失败: {}", err);
            return Err(err.into());
        }
    };
    // Context-only follow-ups (for example "再展开第一条") may contain no
    // lexical terms of their own. Only then fall back to searching with the
    // recent conversation instead of diluting every normal query.
    if interactive && select_note_search_candidates(&candidates).is_empty() {
        let history_query = build_note_search_history_query(&recent_history);
        if !history_query.is_empty()
            && let Ok(fallback) = crate::ai::tools::service::memory::search_memo_candidates_scored(
                &history_query,
                20,
                true,
            )
            && !select_note_search_candidates(&fallback).is_empty()
        {
            candidates = fallback;
        }
    }
    if candidates.is_empty() {
        return Ok(format!("没有在知识库中找到与「{}」相关的内容。", question));
    }

    let selected = select_note_search_candidates(&candidates);
    if selected.is_empty() {
        return Ok(format!(
            "没有在知识库中找到与「{}」相关的 memo 笔记。",
            question
        ));
    }

    // Feed the retrieved entries as context so the model answers the user's
    // question from them.
    let mut context = String::new();
    for (idx, candidate) in selected.iter().enumerate() {
        context.push_str(&format!("[{}] {}\n", idx + 1, candidate.entry.note));
    }

    let mut messages = vec![serde_json::json!({
        "role": "system",
        "content": "你处于 notebook 检索问答模式。下面会给出当前问题，以及本轮从用户 notebook（memo）里检索到的若干条笔记。\
                    每一轮都必须优先依据本轮检索结果回答。最近对话仅用于理解省略、代词和追问；如果最近对话与本轮检索结果冲突，以本轮检索结果为准。\
                    如果检索结果里没有足够信息回答，就直接说明。用中文回答，使用 Markdown 格式。",
    })];
    if note_search_interactive_mode(&app.cli) {
        messages.extend(build_note_search_chat_history(app, history_count)?);
    }
    messages.push(serde_json::json!({
        "role": "user",
        "content": format!("当前问题：{}\n\n本轮 notebook 检索结果：\n{}", question, context),
    }));

    match crate::ai::request::do_request_json(app, &app.current_model, &messages, false, true).await
    {
        Ok(response) => {
            let answer = crate::ai::request::extract_response_text(&response)
                .unwrap_or_default()
                .trim()
                .to_string();
            if answer.is_empty() {
                // When the model produced no output, fall back to listing the selected
                // raw entries (reusing the retrieval above; no second search).
                Ok(selected
                    .iter()
                    .enumerate()
                    .map(|(i, candidate)| format!("{}. {}", i + 1, candidate.entry.note))
                    .collect::<Vec<_>>()
                    .join("\n\n"))
            } else {
                Ok(answer)
            }
        }
        Err(err) => {
            eprintln!("[note-search] 总结失败: {}", err);
            Err(err.into())
        }
    }
}

fn persist_note_search_turn(app: &App, question: &str, answer: &str) {
    let question = question.trim();
    let answer = answer.trim();
    if question.is_empty() || answer.is_empty() {
        return;
    }

    let messages = vec![
        crate::ai::history::Message {
            role: "user".to_string(),
            content: serde_json::Value::String(question.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        crate::ai::history::Message {
            role: "assistant".to_string(),
            content: serde_json::Value::String(answer.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];
    if let Err(err) =
        crate::ai::history::append_history_messages(&app.session_history_file, &messages)
    {
        eprintln!("[Warning] Failed to save notebook search history: {}", err);
    }
}

fn validate_note_search_references(
    question: &str,
    selectors: &[crate::ai::history::reply_reference::ReplySelector],
) -> std::io::Result<()> {
    let mut question = question.to_string();
    let inline = crate::ai::history::reply_reference::extract_selectors(&mut question)?;
    if !selectors.is_empty() || !inline.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Reply references are not supported in note-search mode; use a regular session turn",
        ));
    }
    Ok(())
}

pub(super) async fn handle_note_search_interactive_turn(
    app: &App,
    question: &str,
    history_count: usize,
    reply_selectors: &[crate::ai::history::reply_reference::ReplySelector],
) -> Result<(), Box<dyn std::error::Error>> {
    validate_note_search_references(question, reply_selectors)?;
    clear_stream_cancel(app);
    crate::ai::tools::registry::common::clear_tool_cancel();
    let _guard = ForegroundTurnGuard::enter();
    let answer = answer_memo_search(app, question, history_count).await?;
    crate::ai::stream::render_markdown_block(&answer).ok();
    persist_note_search_turn(app, question, &answer);
    Ok(())
}

/// Handle --note-search / -ns: retrieve memo entries from the knowledge base,
/// then have the model summarize them and answer the user's question (rather
/// than dumping the raw entries directly).
pub(super) async fn handle_memo_search(app: &App) -> Result<(), Box<dyn std::error::Error>> {
    let query = app.cli.args.join(" ");
    validate_note_search_references(&query, &[])?;
    let answer = answer_memo_search(app, &query, 0).await?;
    crate::ai::stream::render_markdown_block(&answer).ok();
    Ok(())
}

#[derive(Clone, Copy)]
enum ConsolidationScope {
    Memo,
    OtherKnowledge,
}

impl ConsolidationScope {
    fn label(self) -> &'static str {
        match self {
            Self::Memo => "memo 笔记",
            Self::OtherKnowledge => "非 memo 知识",
        }
    }

    fn matches(self, entry: &AgentMemoryEntry) -> bool {
        match self {
            // Memos with images keep their original entries, so merging cannot
            // lose the attachment association.
            Self::Memo => entry.category == "memo" && entry.image_path.is_none(),
            // Image-backed entries are not text-mergeable either: a merged
            // replacement would drop the attachment association.
            Self::OtherKnowledge => entry.category != "memo" && entry.image_path.is_none(),
        }
    }

    fn merged_category(self) -> &'static str {
        match self {
            Self::Memo => "memo",
            Self::OtherKnowledge => "user_memory",
        }
    }

    fn merged_source(self) -> Option<&'static str> {
        match self {
            Self::Memo => Some("cli_note"),
            Self::OtherKnowledge => None,
        }
    }

    fn curator_rule(self) -> &'static str {
        match self {
            Self::Memo => {
                "Retain every concrete fact, troubleshooting step, command, identifier, and database detail when merging memos."
            }
            Self::OtherKnowledge => "Keep useful knowledge and its intent intact when merging.",
        }
    }
}

fn consolidation_candidates<'a>(
    all_entries: &'a [AgentMemoryEntry],
    scope: ConsolidationScope,
) -> Vec<&'a AgentMemoryEntry> {
    // Rotation archives can hold the same ID multiple times (including older
    // revisions of an edited entry). Collapse by ID to the newest revision so
    // archived copies cannot crowd out other notes or masquerade as duplicates.
    let mut by_id: FxHashMap<&'a str, &'a AgentMemoryEntry> = FxHashMap::default();
    let mut blocked_ids = FxHashSet::default();
    for entry in all_entries {
        // Legacy entries without an ID cannot be precisely replaced by
        // apply_batch_update; the model gets no plan over them.
        let Some(id) = normalized_memory_id(entry.id.as_deref()) else {
            continue;
        };
        if entry.priority.unwrap_or(100) >= 200
            || !scope.matches(entry)
            || crate::ai::knowledge::distilled::active_distilled_metadata(entry).is_some()
        {
            // ID deletion erases all revisions, not just the admitted row.
            // Never erase a protected, image-backed, distilled, or other-scope revision.
            blocked_ids.insert(id);
            continue;
        }
        match by_id.get(id) {
            Some(existing) if existing.timestamp > entry.timestamp => {}
            _ => {
                by_id.insert(id, entry);
            }
        }
    }
    let mut candidates: Vec<&AgentMemoryEntry> = by_id
        .into_iter()
        .filter(|(id, _)| !blocked_ids.contains(id))
        .map(|(_, entry)| entry)
        .collect();
    candidates.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
    candidates.truncate(15);
    candidates
}

fn same_preserved_revision(a: &AgentMemoryEntry, b: &AgentMemoryEntry) -> bool {
    // Distilled content digests hash the raw note; whitespace-equivalent notes
    // with different digests must not collapse and hide an active revision.
    let notes_match = if a.distilled.is_some() || b.distilled.is_some() {
        a.note == b.note
    } else {
        a.note.trim() == b.note.trim()
    };
    notes_match
        && a.timestamp == b.timestamp
        && a.category == b.category
        && a.source == b.source
        && a.model == b.model
        && a.tags == b.tags
        && a.priority == b.priority
        && a.image_path == b.image_path
        && a.distilled == b.distilled
}

/// Every distinct revision of a normalized ID across the deletion snapshot.
/// Merges append all of them so deleting an ID across archives never
/// drops an archived older revision of an edited note.
fn consolidation_revisions_by_id(
    all_entries: &[AgentMemoryEntry],
) -> FxHashMap<&str, Vec<&AgentMemoryEntry>> {
    let mut by_id: FxHashMap<&str, Vec<&AgentMemoryEntry>> = FxHashMap::default();
    for entry in all_entries {
        let Some(id) = normalized_memory_id(entry.id.as_deref()) else {
            continue;
        };
        let revisions = by_id.entry(id).or_default();
        if !revisions
            .iter()
            .any(|existing| same_preserved_revision(existing, entry))
        {
            revisions.push(entry);
        }
    }
    for revisions in by_id.values_mut() {
        revisions.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
    }
    by_id
}

/// Current entries whose ID is safe to admit to one scope: every deletable
/// revision in the snapshot must stay within the protected-priority bound,
/// belong to the scope, and carry no active verified distilled provenance.
fn consolidation_scope_entries<'a>(
    all_entries: &[AgentMemoryEntry],
    revisions_by_id: &FxHashMap<&str, Vec<&'a AgentMemoryEntry>>,
    scope: ConsolidationScope,
) -> Vec<AgentMemoryEntry> {
    all_entries
        .iter()
        .filter(|entry| {
            normalized_memory_id(entry.id.as_deref()).is_some_and(|id| {
                revisions_by_id.get(id).is_some_and(|revisions| {
                    revisions.iter().all(|revision| {
                        revision.priority.unwrap_or(100) < 200
                            && scope.matches(revision)
                            && crate::ai::knowledge::distilled::active_distilled_metadata(revision)
                                .is_none()
                    })
                })
            })
        })
        .cloned()
        .collect()
}

type ConsolidationDuplicateKey = (
    String,
    String,
    Vec<String>,
    Option<String>,
    u8,
    Option<String>,
);

fn consolidation_duplicate_key(entry: &AgentMemoryEntry) -> ConsolidationDuplicateKey {
    let mut tags = entry.tags.clone();
    tags.sort();
    (
        entry.note.trim().to_string(),
        entry.category.clone(),
        tags,
        entry.source.clone(),
        entry.priority.unwrap_or(100),
        entry
            .distilled
            .as_ref()
            .map(|metadata| serde_json::to_string(metadata).unwrap_or_default()),
    )
}

/// The old curator plan's `delete_ids` are advisory only. Honor an ID only when
/// its content is an exact duplicate of another candidate, at least one copy
/// survives (or a merge preserves it), and every archived revision of that ID
/// is the same duplicate. Unique/obsolete entries are never deleted this way;
/// real consolidation must use the lossless merge path.
fn filter_safe_duplicate_deletes(
    candidates: &[&AgentMemoryEntry],
    requested_delete_ids: &[&str],
    eligible_ids: &FxHashSet<&str>,
    merge_delete_ids: &FxHashSet<String>,
    revisions_by_id: &FxHashMap<&str, Vec<&AgentMemoryEntry>>,
) -> (Vec<String>, usize) {
    let mut groups: FxHashMap<ConsolidationDuplicateKey, Vec<String>> = FxHashMap::default();
    for entry in candidates {
        if let Some(id) = normalized_memory_id(entry.id.as_deref()) {
            groups
                .entry(consolidation_duplicate_key(entry))
                .or_default()
                .push(id.to_string());
        }
    }
    let requested: FxHashSet<&str> = requested_delete_ids
        .iter()
        .copied()
        .filter_map(|id| normalized_memory_id(Some(id)))
        .filter(|id| eligible_ids.contains(id))
        .collect();

    let mut safe = Vec::new();
    let mut skipped = 0usize;
    for (key, ids) in &groups {
        let requested_in_group: Vec<&str> = ids
            .iter()
            .map(String::as_str)
            .filter(|id| requested.contains(id) && !merge_delete_ids.contains(*id))
            .collect();
        if requested_in_group.is_empty() {
            continue;
        }
        if ids.len() < 2 {
            skipped += requested_in_group.len();
            continue;
        }

        let merge_preserves_group = ids.iter().any(|id| merge_delete_ids.contains(id.as_str()));
        let has_unrequested_copy = ids.iter().any(|id| !requested.contains(id.as_str()));
        let mut retain_first = !merge_preserves_group && !has_unrequested_copy;
        let first_id = ids.first().map(String::as_str);

        for id in requested_in_group {
            if retain_first && first_id == Some(id) {
                // Never delete the last remaining copy of a duplicate group.
                retain_first = false;
                skipped += 1;
                continue;
            }
            let Some(revisions) = revisions_by_id.get(id) else {
                skipped += 1;
                continue;
            };
            let all_revisions_match = revisions
                .iter()
                .all(|revision| consolidation_duplicate_key(revision) == *key);
            if !all_revisions_match {
                // Deleting by ID across archives would also erase a distinct
                // archived revision of this note.
                skipped += 1;
                continue;
            }
            safe.push(id.to_string());
        }
    }
    (safe, skipped)
}

// Process merge items in a consolidate plan: generate new entries only for valid
// merges (non-empty ids and non-empty merged_content), and fold the source IDs
// into the delete set automatically, avoiding "old entry + merged entry"
// coexistence.
//
// originals provides an id -> full-entry lookup for **lossless merging**: the
// model only sees truncated previews, and a merged_content rewritten from memory
// loses detail; user memos are non-recoverable note data, so a new entry must
// equal model summary + the full text of every source entry. Consolidation never
// compresses or drops content.
fn build_consolidation_merge_entries(
    category: &str,
    source: Option<&str>,
    model_name: &str,
    merge_plan: &[&serde_json::Value],
    eligible_ids: &FxHashSet<&str>,
    revisions_by_id: &FxHashMap<&str, Vec<&AgentMemoryEntry>>,
) -> (
    FxHashSet<String>,
    usize,
    Vec<crate::ai::tools::storage::memory_store::AgentMemoryEntry>,
) {
    let mut merge_delete_ids = FxHashSet::default();
    let mut merged_count = 0usize;
    let mut new_entries = Vec::new();

    for item in merge_plan {
        let mut seen_in_item: FxHashSet<&str> = FxHashSet::default();
        let ids: Vec<&str> = item["ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>())
            .unwrap_or_default()
            .into_iter()
            .filter_map(|id| normalized_memory_id(Some(id)))
            .filter(|id| {
                eligible_ids.contains(*id)
                    && revisions_by_id
                        .get(*id)
                        .is_some_and(|revisions| !revisions.is_empty())
                    && !merge_delete_ids.contains(*id)
                    && seen_in_item.insert(*id)
            })
            .collect();
        let content = item["merged_content"].as_str().unwrap_or("").trim();
        // A single rewritten entry is not a merge; at least two actionable entries
        // are required to be replaced by one merged entry.
        if ids.len() < 2 || content.is_empty() {
            continue;
        }

        // Lossless merge: model summary first, then every distinct source
        // revision's full text with its provenance header, so rotation
        // archives and edits cannot hide detail or origin.
        let mut note = content.to_string();
        let mut original_texts = Vec::new();
        let mut merged_tags: FxHashSet<String> = FxHashSet::default();
        let mut merged_priority = 150u8;
        for id in &ids {
            if let Some(revisions) = revisions_by_id.get(*id) {
                for entry in revisions {
                    merged_priority = merged_priority.max(entry.priority.unwrap_or(100));
                    for tag in &entry.tags {
                        if !tag.trim().is_empty() {
                            merged_tags.insert(tag.clone());
                        }
                    }
                    let trimmed = entry.note.trim();
                    if !trimmed.is_empty() {
                        original_texts.push(
                            crate::ai::tools::service::memory::format_preserved_source(
                                entry, trimmed,
                            ),
                        );
                    }
                }
            }
        }
        if !original_texts.is_empty() {
            note.push_str("\n\n--- 原文保留（合并来源）---\n");
            note.push_str(&original_texts.join("\n\n"));
        }
        let mut tags: Vec<String> = merged_tags.into_iter().collect();
        tags.sort();
        if !tags.iter().any(|tag| tag == "consolidated") {
            tags.push("consolidated".to_string());
        }

        merged_count += ids.len();
        merge_delete_ids.extend(ids.iter().map(|id| (*id).to_string()));
        new_entries.push(crate::ai::tools::storage::memory_store::AgentMemoryEntry {
            id: Some(crate::ai::tools::service::memory::next_memory_id()),
            timestamp: chrono::Local::now().to_rfc3339(),
            category: category.into(),
            note,
            tags,
            source: source.map(str::to_string),
            priority: Some(merged_priority),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            distilled: None,
            model: (!model_name.trim().is_empty()).then(|| model_name.to_string()),
        });
    }

    (merge_delete_ids, merged_count, new_entries)
}

async fn consolidate_scope(
    app: &App,
    store: &MemoryStore,
    scope: ConsolidationScope,
    candidates: &[&AgentMemoryEntry],
    snapshot: &[AgentMemoryEntry],
    revisions_by_id: &FxHashMap<&str, Vec<&AgentMemoryEntry>>,
) -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::Value;

    let mut entries_json = Vec::new();
    for entry in candidates {
        let id = entry.id.as_deref().unwrap_or("unknown");
        let prio = entry.priority.unwrap_or(100);
        let ts_short: String = entry.timestamp.chars().take(10).collect();
        // Bound previews for model decisions and mark truncation explicitly.
        // `build_consolidation_merge_entries` appends full source text when
        // constructing merged notes.
        let note_len = entry.note.chars().count();
        let preview: String = if note_len > 500 {
            entry.note.chars().take(500).collect::<String>()
                + &format!("…[truncated, total {} chars]", note_len)
        } else {
            entry.note.clone()
        };
        entries_json.push(serde_json::json!({
            "id": id,
            "cat": entry.category,
            "pri": prio,
            "tags": entry.tags,
            "date": ts_short,
            "src": entry.source.as_deref().unwrap_or(""),
            "model": entry.model.as_deref().unwrap_or(""),
            "text": preview,
        }));
    }

    let sys = format!(
        include_str!("prompts/note_curator.md"),
        scope = scope.label(),
        curator_rule = scope.curator_rule(),
    );
    let prompt = format!(
        "Analyze these {} {} entries:\n{}",
        candidates.len(),
        scope.label(),
        serde_json::to_string(&entries_json).unwrap()
    );
    let messages = vec![
        serde_json::json!({"role": "system", "content": sys}),
        serde_json::json!({"role": "user", "content": prompt}),
    ];

    let model = crate::ai::models::initial_model(&app.cli);
    let spinner = SearchSpinner::start(&format!("整理{}", scope.label()));
    let raw = match crate::ai::request::do_request_text_streaming(app, &model, &messages).await {
        Ok(text) => {
            spinner.stop();
            text
        }
        Err(err) => {
            spinner.stop();
            eprintln!("[consolidate:{}] Request failed: {}", scope.label(), err);
            return Err(err);
        }
    };

    let raw = raw.trim();
    let cleaned = raw
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    if cleaned.is_empty() || raw.is_empty() {
        println!("⚠ [{}] Empty response. No changes.", scope.label());
        return Ok(());
    }

    let plan: Value = match serde_json::from_str(cleaned) {
        Ok(value) => value,
        Err(err) => {
            eprintln!("[consolidate:{}] JSON parse error: {}", scope.label(), err);
            eprintln!(
                "[consolidate:{}] Raw: {}",
                scope.label(),
                raw.chars().take(200).collect::<String>()
            );
            return Ok(());
        }
    };
    if let Some(reasoning) = plan["reasoning"].as_str() {
        println!("\n🔍 [{}] {}\n", scope.label(), reasoning);
    }

    let eligible_ids: FxHashSet<&str> = candidates
        .iter()
        .filter_map(|entry| normalized_memory_id(entry.id.as_deref()))
        .collect();
    let requested_delete_ids: Vec<&str> = plan["delete_ids"]
        .as_array()
        .map(|entries| entries.iter().filter_map(|value| value.as_str()).collect())
        .unwrap_or_default();
    let merge_plan: Vec<&Value> = plan["merge_plan"]
        .as_array()
        .map(|entries| entries.iter().collect())
        .unwrap_or_default();
    let (merge_delete_ids, merged_count, new_entries) = build_consolidation_merge_entries(
        scope.merged_category(),
        scope.merged_source(),
        &model,
        &merge_plan,
        &eligible_ids,
        revisions_by_id,
    );

    // Model output can only affect the current batch's candidate IDs, so memos
    // and other categories can never delete or merge each other. `delete_ids`
    // is honored only for exact duplicates whose content remains elsewhere;
    // unique content can only move through the lossless merge path.
    let (safe_delete_ids, skipped_delete_count) = filter_safe_duplicate_deletes(
        candidates,
        &requested_delete_ids,
        &eligible_ids,
        &merge_delete_ids,
        revisions_by_id,
    );
    if skipped_delete_count > 0 {
        println!(
            "⚠ [{}] 跳过 {} 个非重复条目的 delete_ids（内容未删除）",
            scope.label(),
            skipped_delete_count
        );
    }
    let mut delete_id_set: FxHashSet<String> = safe_delete_ids.into_iter().collect();
    delete_id_set.extend(merge_delete_ids);

    if delete_id_set.is_empty() && new_entries.is_empty() {
        println!(
            "✅ [{}] Already well-organized. Nothing to change.",
            scope.label()
        );
        return Ok(());
    }

    let delete_refs: Vec<&str> = delete_id_set.iter().map(String::as_str).collect();
    let report = store
        .apply_batch_update_if_unchanged(&delete_refs, &new_entries, snapshot, &eligible_ids)
        .map_err(|err| format!("[consolidate:{}] {err}", scope.label()))?;
    if !delete_refs.is_empty() {
        println!("🗑  [{}] Deleted {} entries", scope.label(), report.deleted);
    }
    if !new_entries.is_empty() {
        println!(
            "💾 [{}] Merged {} entries into {} new",
            scope.label(),
            merged_count,
            report.appended
        );
    }

    Ok(())
}

/// Consolidate memos and other knowledge in separate bounded batches.
/// Exclude protected priorities, missing IDs, and image-backed entries. Rotation
/// copies are collapsed by ID to the newest revision, merges retain every
/// distinct source revision alongside the model summary, and model `delete_ids`
/// only remove exact duplicates whose content remains elsewhere.
///
/// Revalidate the current and archived revisions before committing each plan.
pub(super) async fn handle_consolidate_knowledge(
    app: &App,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = MemoryStore::from_env_or_config();
    let all_entries = store
        .all_with_archives()
        .map_err(|e| format!("读取失败：{}", e))?;

    if all_entries.is_empty() {
        println!("📭 知识库为空，无需整理。");
        return Ok(());
    }
    let snapshot = store
        .consolidation_snapshot()
        .map_err(|e| format!("读取失败：{}", e))?;
    let revisions_by_id = consolidation_revisions_by_id(&snapshot);

    let mut scopes_with_candidates = 0usize;
    // Memos run first; even if the later non-memo model request fails, the user's
    // notes were already processed independently.
    for scope in [ConsolidationScope::Memo, ConsolidationScope::OtherKnowledge] {
        // Legacy backups supply preservation evidence, never new candidates.
        // Check every deletable revision before the bounded admission window.
        let scope_entries = consolidation_scope_entries(&all_entries, &revisions_by_id, scope);
        let candidates = consolidation_candidates(&scope_entries, scope);
        if candidates.is_empty() {
            continue;
        }
        scopes_with_candidates += 1;
        println!("📚 整理 {}（{} 条）", scope.label(), candidates.len());
        consolidate_scope(app, &store, scope, &candidates, &snapshot, &revisions_by_id).await?;
    }

    if scopes_with_candidates == 0 {
        println!("📭 没有可整理的条目（仅处理有 ID、优先级 < 200 的文本记录）。");
        return Ok(());
    }

    println!("\n✨ Done.");
    Ok(())
}

/// Handle --distill-session <zip|session-id>: distill a session into knowledge
/// entries and exit. Uses model-backed verification inside the persona
/// memory scope like the other knowledge one-shot commands.
pub(super) async fn handle_distill_session(app: &App) -> Result<(), Box<dyn std::error::Error>> {
    use crate::ai::history::SessionStore;
    use crate::ai::tools::service::session_distill::{DistillInput, run_distill_source_command};

    let Some(value) = app.cli.distill_session.as_deref() else {
        return Err("Missing --distill-session <archive.zip|session-id>".into());
    };
    let store = SessionStore::new(app.config.history_file.as_path());
    let input = DistillInput::resolve(value, &super::runtime_ctx::effective_cwd()?, &store)?;
    let report =
        run_distill_source_command(app, &input, app.cli.distill_limit, app.cli.distill_dry_run)
            .await?;
    println!(
        "{}",
        crate::ai::tools::service::session_distill::format_report(&report, input.path())
    );
    Ok(())
}

/// Handle --note-delete / -nd <text>: have the model match the most relevant memo
/// entries in the knowledge base, resolve their ids, and ask the user to confirm
/// before deleting.
pub(super) async fn handle_note_delete(
    app: &mut App,
    query: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;

    // Join the query: flag value + remaining positional args; if both are empty,
    // open the multi-line input box.
    let mut query = query.trim().to_string();
    if !app.cli.args.is_empty() {
        let extra = app.cli.args.join(" ");
        if !query.is_empty() {
            query.push(' ');
        }
        query.push_str(extra.trim());
    }
    let query = query.trim().to_string();
    let query = if query.is_empty() {
        println!("[note-delete] 请描述你想删除的内容（多行；提交后开始匹配，留空取消）：");
        let input = match app.prompt_editor.as_mut() {
            Some(editor) => editor.read_multi_line().ok().flatten(),
            None => None,
        };
        match input {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => {
                eprintln!("[note-delete] 未输入任何内容，已取消");
                return Ok(());
            }
        }
    } else {
        query
    };

    let candidates =
        match crate::ai::tools::service::memory::search_memo_candidates(&query, 10, false) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("[note-delete] 检索失败: {}", err);
                return Err(err.into());
            }
        };
    if candidates.is_empty() {
        println!(
            "[note-delete] 没有找到与「{}」相关的可删除 memo 条目。",
            query
        );
        return Ok(());
    }

    // Have the model pick the best-matching entries from the candidates (returns
    // their indices, or NONE).
    let mut listing = String::new();
    for (idx, e) in candidates.iter().enumerate() {
        let note_preview: String = e.note.chars().take(300).collect();
        listing.push_str(&format!("{}. {}\n", idx + 1, note_preview));
    }

    let model = crate::ai::models::initial_model(&app.cli);
    let messages = vec![
        serde_json::json!({
            "role": "system",
            "content": "你是一个知识库删除助手。用户会给出一段描述，以及若干条带编号的候选笔记。\
                        请判断哪些条目符合用户想删除的内容——可能是一条，也可能是多条。\
                        只输出这些条目的编号，用英文逗号分隔（如 1 或 1,3,4）。\
                        如果没有任何一条明显匹配，只输出 NONE。不要输出任何解释或多余字符。",
        }),
        serde_json::json!({
            "role": "user",
            "content": format!("用户描述：{}\n\n候选条目：\n{}", query, listing),
        }),
    ];

    let chosen =
        match crate::ai::request::do_request_json(app, &model, &messages, false, false).await {
            Ok(response) => crate::ai::request::extract_response_text(&response)
                .map(|s| s.trim().to_string())
                .unwrap_or_default(),
            Err(err) => {
                eprintln!("[note-delete] 模型匹配失败: {}", err);
                String::new()
            }
        };

    // Parse the indices returned by the model (supports comma / space /
    // enumeration-comma separators), dedupe, and keep ascending order.
    let mut chosen_indices: Vec<usize> = Vec::new();
    {
        let mut num = String::new();
        let flush = |num: &mut String, out: &mut Vec<usize>| {
            if let Ok(n) = num.parse::<usize>() {
                if n >= 1 && n <= candidates.len() {
                    let idx = n - 1;
                    if !out.contains(&idx) {
                        out.push(idx);
                    }
                }
            }
            num.clear();
        };
        for c in chosen.chars() {
            if c.is_ascii_digit() {
                num.push(c);
            } else {
                flush(&mut num, &mut chosen_indices);
            }
        }
        flush(&mut num, &mut chosen_indices);
    }
    chosen_indices.sort_unstable();

    if chosen_indices.is_empty() {
        println!(
            "[note-delete] 模型未能从候选中确定要删除的条目，已取消。可换个更具体的描述重试。"
        );
        return Ok(());
    }

    let targets: Vec<&crate::ai::tools::storage::memory_store::AgentMemoryEntry> =
        chosen_indices.iter().map(|&i| &candidates[i]).collect();

    // Confirmation + selection before deleting. After listing, the user can:
    //   - press Enter directly / y / all / a: delete all listed entries
    //   - enter indices (e.g. 1,3): delete only those entries
    //   - n / any other cancel word: cancel
    println!("\n[note-delete] 匹配到以下 {} 条条目：", targets.len());
    for (n, target) in targets.iter().enumerate() {
        println!("  [{}]", n + 1);
        if let Some(id) = target.id.as_deref().filter(|s| !s.is_empty()) {
            println!("    id: {}", id);
        }
        println!("    时间: {}", target.timestamp);
        println!(
            "    内容: {}",
            target.note.chars().take(500).collect::<String>()
        );
    }
    print!("\n请输入要删除的编号（如 1,3；输入 all 删除全部，直接回车=全部，n=取消）: ");
    std::io::stdout().flush().ok();

    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer).ok();
    let answer = answer.trim().to_lowercase();

    // Parse the user's choice into the final subset of targets to delete.
    let selected: Vec<&crate::ai::tools::storage::memory_store::AgentMemoryEntry> = if answer
        .is_empty()
        || answer == "y"
        || answer == "yes"
        || answer == "all"
        || answer == "a"
    {
        targets.clone()
    } else if answer == "n" || answer == "no" || answer == "q" || answer == "cancel" {
        println!("[note-delete] 已取消，未删除任何内容。");
        return Ok(());
    } else {
        // Parse the index list (against the 1..=targets.len() listing above).
        let mut picks: Vec<usize> = Vec::new();
        let mut num = String::new();
        let flush = |num: &mut String, out: &mut Vec<usize>| {
            if let Ok(n) = num.parse::<usize>() {
                if n >= 1 && n <= targets.len() {
                    let idx = n - 1;
                    if !out.contains(&idx) {
                        out.push(idx);
                    }
                }
            }
            num.clear();
        };
        for c in answer.chars() {
            if c.is_ascii_digit() {
                num.push(c);
            } else {
                flush(&mut num, &mut picks);
            }
        }
        flush(&mut num, &mut picks);
        picks.sort_unstable();
        if picks.is_empty() {
            println!("[note-delete] 未识别到有效编号，已取消，未删除任何内容。");
            return Ok(());
        }
        picks.into_iter().map(|i| targets[i]).collect()
    };

    let mut deleted = 0usize;
    let mut failed = 0usize;
    for target in &selected {
        match crate::ai::tools::service::memory::delete_memo_entry(target) {
            Ok(_) => deleted += 1,
            Err(err) => {
                failed += 1;
                eprintln!(
                    "[note-delete] 删除失败 (时间 {}): {}",
                    target.timestamp, err
                );
            }
        }
    }
    println!(
        "[note-delete] 完成：已删除 {} 条，失败 {} 条。",
        deleted, failed
    );
    if failed > 0 && deleted == 0 {
        return Err("all deletions failed".into());
    }
    Ok(())
}

/// Handle --note-edit / -ne <text>: have the model match related memo entries in
/// the knowledge base; with several matches the user picks exactly one, the
/// original text is prefilled in the editor, and the rewrite is saved (id kept,
/// timestamp updated).
pub(super) async fn handle_note_edit(
    app: &mut App,
    query: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;

    // Use the active theme so notebook edit screens match terminal output.
    let theme = crate::ai::theme::current();
    let ne = format!("{BOLD}{}[note-edit]{RESET}", theme.accent_primary);
    let field = DIM;
    let hint = format!("{BOLD}{}", theme.accent_success);
    let idx = format!("{BOLD}{}", theme.accent_warn);
    let rst = RESET;

    // Join the query: flag value + remaining positional args; if both are empty,
    // open the multi-line input box.
    let mut query = query.trim().to_string();
    if !app.cli.args.is_empty() {
        let extra = app.cli.args.join(" ");
        if !query.is_empty() {
            query.push(' ');
        }
        query.push_str(extra.trim());
    }
    let query = query.trim().to_string();
    let query = if query.is_empty() {
        println!("{ne} 请描述你想修改的内容（多行；提交后开始匹配，留空取消）：");
        let input = match app.prompt_editor.as_mut() {
            Some(editor) => editor.read_multi_line().ok().flatten(),
            None => None,
        };
        match input {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => {
                eprintln!("{ne} 未输入任何内容，已取消");
                return Ok(());
            }
        }
    } else {
        query
    };

    // Retrieval plus model matching can both take a while; show a spinner (cleared
    // automatically before output), same as -ns.
    let spinner = SearchSpinner::start("匹配知识库条目");

    let candidates =
        match crate::ai::tools::service::memory::search_memo_candidates(&query, 10, false) {
            Ok(c) => c,
            Err(err) => {
                spinner.stop();
                eprintln!("{ne} 检索失败: {}", err);
                return Err(err.into());
            }
        };
    if candidates.is_empty() {
        spinner.stop();
        println!("{ne} 没有找到与「{}」相关的可修改 memo 条目。", query);
        return Ok(());
    }

    // Have the model pick the matching entries from the candidates (possibly
    // several), returning their indices.
    let mut listing = String::new();
    for (idx, e) in candidates.iter().enumerate() {
        let note_preview: String = e.note.chars().take(300).collect();
        listing.push_str(&format!("{}. {}\n", idx + 1, note_preview));
    }

    let model = crate::ai::models::initial_model(&app.cli);
    let messages = vec![
        serde_json::json!({
            "role": "system",
            "content": "你是一个知识库编辑助手。用户会给出一段描述，以及若干条带编号的候选笔记。\
                        请判断哪些条目符合用户想修改的内容——可能是一条，也可能是多条。\
                        只输出这些条目的编号，用英文逗号分隔（如 1 或 1,3,4）。\
                        如果没有任何一条明显匹配，只输出 NONE。不要输出任何解释或多余字符。",
        }),
        serde_json::json!({
            "role": "user",
            "content": format!("用户描述：{}\n\n候选条目：\n{}", query, listing),
        }),
    ];

    let mut matched_err: Option<String> = None;
    let chosen =
        match crate::ai::request::do_request_json(app, &model, &messages, false, false).await {
            Ok(response) => crate::ai::request::extract_response_text(&response)
                .map(|s| s.trim().to_string())
                .unwrap_or_default(),
            Err(err) => {
                matched_err = Some(format!("{}", err));
                String::new()
            }
        };
    spinner.stop();
    if let Some(err) = matched_err {
        eprintln!("{ne} 模型匹配失败: {}", err);
    }

    let parse_indices = |s: &str, max: usize| -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        let mut num = String::new();
        let flush = |num: &mut String, out: &mut Vec<usize>| {
            if let Ok(n) = num.parse::<usize>() {
                if n >= 1 && n <= max {
                    let idx = n - 1;
                    if !out.contains(&idx) {
                        out.push(idx);
                    }
                }
            }
            num.clear();
        };
        for c in s.chars() {
            if c.is_ascii_digit() {
                num.push(c);
            } else {
                flush(&mut num, &mut out);
            }
        }
        flush(&mut num, &mut out);
        out.sort_unstable();
        out
    };

    let mut matched = parse_indices(&chosen, candidates.len());
    if matched.is_empty() {
        println!("{ne} 模型未能从候选中确定要修改的条目，已取消。可换个更具体的描述重试。");
        return Ok(());
    }

    // Several matches: list them and let the user pick exactly one to edit
    // (editing operates on a single entry).
    let target_idx = if matched.len() == 1 {
        matched[0]
    } else {
        println!("\n{ne} 匹配到以下 {idx}{}{rst} 条条目：", matched.len());
        for (n, &ci) in matched.iter().enumerate() {
            let e = &candidates[ci];
            println!("  {idx}[{}]{rst}", n + 1);
            if let Some(id) = e.id.as_deref().filter(|s| !s.is_empty()) {
                println!("    {field}id:{rst} {}", id);
            }
            println!("    {field}时间:{rst} {}", e.timestamp);
            println!(
                "    {field}内容:{rst} {}",
                e.note.chars().take(500).collect::<String>()
            );
        }
        print!("\n{hint}请输入要修改的编号（只能选一条；n=取消）:{rst} ");
        std::io::stdout().flush().ok();
        let mut answer = String::new();
        std::io::stdin().read_line(&mut answer).ok();
        let answer = answer.trim().to_lowercase();
        if answer == "n" || answer == "no" || answer == "q" || answer == "cancel" {
            println!("{ne} 已取消，未修改任何内容。");
            return Ok(());
        }
        let picks = parse_indices(&answer, matched.len());
        match picks.first() {
            Some(&p) => matched.remove(p),
            None => {
                println!("{ne} 未识别到有效编号，已取消，未修改任何内容。");
                return Ok(());
            }
        }
    };

    let target = candidates[target_idx].clone();

    // Prefill the original text in the editor for the user to rewrite.
    println!("\n{ne} 将打开编辑器修改以下条目（原文已预填；留空或不改动即取消）：");
    if let Some(id) = target.id.as_deref().filter(|s| !s.is_empty()) {
        println!("    {field}id:{rst} {}", id);
    }
    println!("    {field}时间:{rst} {}", target.timestamp);

    let new_note = match app.prompt_editor.as_mut() {
        Some(editor) => {
            editor.set_prefill(target.note.clone());
            editor.read_multi_line().ok().flatten()
        }
        None => None,
    };
    let new_note = match new_note {
        Some(s) if !s.trim().is_empty() => s.trim().to_string(),
        _ => {
            println!("{ne} 未输入新内容，已取消。");
            return Ok(());
        }
    };
    if new_note == target.note.trim() {
        println!("{ne} 内容未变化，已取消。");
        return Ok(());
    }

    // Before saving, use the LLM to tidy the user's rewritten content: polish
    // formatting/wording only, strictly forbidden from changing semantics. On
    // tidy failure fall back to the user's edited text; saving is never blocked.
    let final_note = {
        let spinner = SearchSpinner::start("整理修改内容");
        let mut tidy_err: Option<String> = None;
        let tidy_messages = vec![
            serde_json::json!({
                "role": "system",
                "content": "你是一个知识库整理助手。用户会给出一段刚刚在编辑器里改写完的笔记内容。\
                            请帮用户整理这段内容，使其更清晰、更易读。\
                            \n严格约束：\n\
                            1. 绝对不要改变内容的语义、事实或意图，只能调整格式、排版、标点和表达方式；\n\
                            2. 不要增删任何实质性信息；\n\
                            3. 保留原文的语言（中文保持中文，英文保持英文）；\n\
                            4. 只输出整理后的正文，不要输出任何解释、前后缀或 markdown 代码块标记。",
            }),
            serde_json::json!({
                "role": "user",
                "content": new_note.clone(),
            }),
        ];
        let result =
            match crate::ai::request::do_request_json(app, &model, &tidy_messages, false, false)
                .await
            {
                Ok(response) => crate::ai::request::extract_response_text(&response)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                Err(err) => {
                    tidy_err = Some(format!("{}", err));
                    None
                }
            };
        spinner.stop();
        if let Some(err) = tidy_err {
            eprintln!("{ne} 模型整理失败（将保存原文）: {}", err);
        }
        match result {
            Some(tidied) if tidied != new_note => {
                println!("{ne} 已整理修改内容（语义未变）：");
                println!(
                    "  {field}整理后:{rst} {}",
                    tidied.chars().take(500).collect::<String>()
                );
                tidied
            }
            _ => new_note,
        }
    };

    match crate::ai::tools::service::memory::update_memo_entry(&target, &final_note) {
        Ok(_) => {
            println!("{ne} 已更新该条目。");
            Ok(())
        }
        Err(err) => {
            eprintln!("{ne} 更新失败: {}", err);
            Err(err.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::history::Message;

    #[test]
    fn note_search_mode_detection() {
        // `a -ns xxx`: with query content → one-shot single-round retrieval.
        let one_shot = crate::ai::cli::parse_cli_args(
            vec![
                "a".to_string(),
                "-ns".to_string(),
                "trait object".to_string(),
            ]
            .into_iter(),
        );
        assert!(one_shot.note_search);
        assert!(!note_search_interactive_mode(&one_shot));

        // `a -ns`: no substantive content → automatically interactive (equivalent
        // to `a -ns -i`).
        let auto =
            crate::ai::cli::parse_cli_args(vec!["a".to_string(), "-ns".to_string()].into_iter());
        assert!(auto.note_search);
        assert!(note_search_interactive_mode(&auto));

        // Blank/empty strings do not count as content.
        let blank = crate::ai::cli::parse_cli_args(
            vec!["a".to_string(), "-ns".to_string(), "   ".to_string()].into_iter(),
        );
        assert!(note_search_interactive_mode(&blank));

        // `a -ns -i`: explicit interactive mode, original semantics kept.
        let explicit = crate::ai::cli::parse_cli_args(
            vec!["a".to_string(), "-ns".to_string(), "-i".to_string()].into_iter(),
        );
        assert!(note_search_interactive_mode(&explicit));

        // Without -ns: even with no content this is not notebook-search
        // interactive mode.
        let no_ns = crate::ai::cli::parse_cli_args(vec!["a".to_string()].into_iter());
        assert!(!note_search_interactive_mode(&no_ns));
    }

    #[test]
    fn note_search_retrieval_query_isolated_from_recent_history() {
        let history = vec![
            Message {
                role: "assistant".to_string(),
                content: serde_json::Value::String(
                    "第一条讲的是 trait object 和 dyn 的区别。".to_string(),
                ),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "user".to_string(),
                content: serde_json::Value::String("帮我找 trait object 的笔记".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];

        let query = build_note_search_retrieval_query("再展开第一条", &history);
        assert_eq!(query, "再展开第一条");

        let fallback = build_note_search_history_query(&history);
        assert!(fallback.contains("用户: 帮我找 trait object 的笔记"));
        assert!(fallback.contains("助手: 第一条讲的是 trait object 和 dyn 的区别。"));
        let user_pos = fallback
            .find("用户: 帮我找 trait object 的笔记")
            .expect("user context should be present");
        let assistant_pos = fallback
            .find("助手: 第一条讲的是 trait object 和 dyn 的区别。")
            .expect("assistant context should be present");
        assert!(user_pos < assistant_pos);
    }

    #[test]
    fn note_search_filters_low_relevance_single_token_matches() {
        let entry = AgentMemoryEntry {
            distilled: None,
            id: Some("memo".to_string()),
            timestamp: "2026-07-24T00:00:00Z".to_string(),
            category: "memo".to_string(),
            note: "任意 note".to_string(),
            tags: Vec::new(),
            source: Some("cli_note".to_string()),
            priority: Some(150),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            model: None,
        };
        let scored = |score: f64, matched_tokens: usize, query_token_count: usize| {
            crate::ai::tools::service::memory::ScoredMemo {
                entry: entry.clone(),
                score,
                matched_tokens,
                query_token_count,
            }
        };
        // One shared bigram out of a four-token query is noise, not a hit.
        assert!(!note_search_candidate_is_relevant(&scored(0.625, 1, 4)));
        // Three of four query tokens match: handover notes for an unknown project.
        assert!(note_search_candidate_is_relevant(&scored(1.875, 3, 4)));
        // Short queries may be answered by one token; phrases always qualify.
        assert!(note_search_candidate_is_relevant(&scored(1.25, 1, 2)));
        assert!(note_search_candidate_is_relevant(&scored(3.2, 1, 8)));
        assert!(!note_search_candidate_is_relevant(&scored(0.0, 0, 4)));
    }

    #[test]
    fn consolidation_merge_plan_auto_deletes_valid_merge_ids() {
        let merge_plan = [
            serde_json::json!({
                "ids": ["id_a", "id_b"],
                "merged_content": "合并后的内容"
            }),
            serde_json::json!({
                "ids": ["ignored"],
                "merged_content": ""
            }),
        ];
        let merge_plan_refs: Vec<&serde_json::Value> = merge_plan.iter().collect();

        let eligible_ids = FxHashSet::from_iter(["id_a", "id_b", "ignored"].into_iter());
        // Source entry text: must be preserved losslessly after merging, not just
        // the model summary.
        let entry_a = AgentMemoryEntry {
            distilled: None,
            id: Some("id_a".to_string()),
            timestamp: "2026-07-24T00:00:00Z".to_string(),
            category: "memo".to_string(),
            note: "完整原文A：详细的排障步骤与具体命令".to_string(),
            tags: Vec::new(),
            source: Some("cli_note".to_string()),
            priority: Some(150),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            model: Some("test-model-a".to_string()),
        };
        let entry_b = AgentMemoryEntry {
            distilled: None,
            id: Some("id_b".to_string()),
            timestamp: "2026-07-24T00:00:00Z".to_string(),
            category: "memo".to_string(),
            note: "完整原文B：关键标识符与复现步骤".to_string(),
            tags: Vec::new(),
            source: Some("cli_note".to_string()),
            priority: Some(150),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            model: None,
        };
        let revisions_by_id =
            FxHashMap::from_iter([("id_a", vec![&entry_a]), ("id_b", vec![&entry_b])]);
        let (delete_ids, merged_count, new_entries) = build_consolidation_merge_entries(
            "memo",
            Some("test"),
            "test-model",
            &merge_plan_refs,
            &eligible_ids,
            &revisions_by_id,
        );

        assert_eq!(merged_count, 2);
        assert_eq!(delete_ids.len(), 2);
        assert!(delete_ids.contains("id_a"));
        assert!(delete_ids.contains("id_b"));
        assert!(!delete_ids.contains("ignored"));
        assert_eq!(new_entries.len(), 1);
        assert!(
            new_entries[0]
                .id
                .as_deref()
                .is_some_and(|id| id.starts_with("mem_"))
        );
        // Lossless merge: summary + every source entry's full text with its
        // provenance header; the merged entry is attributed to the merging model.
        assert_eq!(
            new_entries[0].note,
            "合并后的内容\n\n--- 原文保留（合并来源）---\n[id: id_a | category: memo | timestamp: 2026-07-24T00:00:00Z | source: cli_note | model: test-model-a]\n完整原文A：详细的排障步骤与具体命令\n\n[id: id_b | category: memo | timestamp: 2026-07-24T00:00:00Z | source: cli_note]\n完整原文B：关键标识符与复现步骤"
        );
        assert_eq!(new_entries[0].tags, vec!["consolidated".to_string()]);
        assert_eq!(new_entries[0].model.as_deref(), Some("test-model"));
    }

    #[test]
    fn memo_consolidation_isolated_from_other_categories() {
        let entry = |id: &str, category: &str, image_path: Option<&str>| AgentMemoryEntry {
            distilled: None,
            id: Some(id.to_string()),
            timestamp: "2026-07-24T00:00:00Z".to_string(),
            category: category.to_string(),
            note: format!("{id} 内容"),
            tags: Vec::new(),
            source: Some("cli_note".to_string()),
            priority: Some(150),
            owner_pid: None,
            owner_pgid: None,
            image_path: image_path.map(str::to_string),
            model: None,
        };
        let entries = vec![
            entry("memo_a", "memo", None),
            entry("memo_b", "memo", None),
            entry("memo_image", "memo", Some("/tmp/note.png")),
            entry("knowledge_a", "user_memory", None),
            entry("knowledge_image", "user_memory", Some("/tmp/knowledge.png")),
        ];

        let candidates = consolidation_candidates(&entries, ConsolidationScope::Memo);
        assert_eq!(candidates.len(), 2);
        assert!(candidates.iter().all(|entry| entry.category == "memo"));
        assert!(candidates.iter().all(|entry| entry.image_path.is_none()));

        let eligible_ids: FxHashSet<&str> = candidates
            .iter()
            .filter_map(|entry| entry.id.as_deref())
            .collect();
        let merge_plan = [serde_json::json!({
            "ids": ["memo_a", "memo_b", "knowledge_a"],
            "merged_content": "合并后的 memo"
        })];
        let merge_plan_refs: Vec<&serde_json::Value> = merge_plan.iter().collect();
        let revisions_by_id: FxHashMap<&str, Vec<&AgentMemoryEntry>> = candidates
            .iter()
            .filter_map(|entry| entry.id.as_deref().map(|id| (id, vec![*entry])))
            .collect();
        let (delete_ids, merged_count, new_entries) = build_consolidation_merge_entries(
            "memo",
            Some("cli_note"),
            "test-model",
            &merge_plan_refs,
            &eligible_ids,
            &revisions_by_id,
        );

        assert_eq!(merged_count, 2);
        assert!(delete_ids.contains("memo_a"));
        assert!(delete_ids.contains("memo_b"));
        assert!(!delete_ids.contains("knowledge_a"));
        assert_eq!(new_entries.len(), 1);
        assert_eq!(new_entries[0].category, "memo");
        assert_eq!(new_entries[0].source.as_deref(), Some("cli_note"));
        // Lossless merge: the source memos' full text must be preserved in the new
        // entry.
        assert!(new_entries[0].note.contains("合并后的 memo"));
        assert!(new_entries[0].note.contains("memo_a 内容"));
        assert!(new_entries[0].note.contains("memo_b 内容"));

        let other_candidates =
            consolidation_candidates(&entries, ConsolidationScope::OtherKnowledge);
        assert_eq!(other_candidates.len(), 1);
        assert_eq!(other_candidates[0].id.as_deref(), Some("knowledge_a"));
    }

    #[test]
    fn consolidation_candidates_collapse_rotation_revisions() {
        let entry = |id: &str, note: &str, ts: &str| AgentMemoryEntry {
            distilled: None,
            id: Some(id.to_string()),
            timestamp: ts.to_string(),
            category: "memo".to_string(),
            note: note.to_string(),
            tags: Vec::new(),
            source: Some("cli_note".to_string()),
            priority: Some(150),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            model: None,
        };
        let entries = vec![
            entry("same", "旧归档版本", "2026-01-01T00:00:00Z"),
            entry("same", "当前最新版本", "2026-07-01T00:00:00Z"),
            entry("other", "另一条", "2026-06-01T00:00:00Z"),
        ];
        let candidates = consolidation_candidates(&entries, ConsolidationScope::Memo);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].id.as_deref(), Some("same"));
        assert_eq!(candidates[0].note, "当前最新版本");

        let revisions = consolidation_revisions_by_id(&entries);
        assert_eq!(revisions.get("same").map(Vec::len), Some(2));
    }

    #[test]
    fn consolidation_merge_preserves_archived_revisions_tags_and_priority() {
        let entry = |id: &str, note: &str, ts: &str, tags: Vec<&str>, prio: u8| AgentMemoryEntry {
            distilled: None,
            id: Some(id.to_string()),
            timestamp: ts.to_string(),
            category: "memo".to_string(),
            note: note.to_string(),
            tags: tags.into_iter().map(str::to_string).collect(),
            source: Some("cli_note".to_string()),
            priority: Some(prio),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            model: None,
        };
        let latest_a = entry("id_a", "最新步骤", "2026-07-02T00:00:00Z", vec!["ops"], 180);
        let old_a = entry(
            "id_a",
            "旧版细节",
            "2026-07-01T00:00:00Z",
            vec!["archive"],
            150,
        );
        let b = entry("id_b", "补充说明", "2026-07-01T00:00:00Z", vec!["ops"], 150);
        let revisions =
            FxHashMap::from_iter([("id_a", vec![&latest_a, &old_a]), ("id_b", vec![&b])]);
        let merge_plan = [serde_json::json!({
            "ids": ["id_a", "id_b"],
            "merged_content": "摘要"
        })];
        let merge_refs: Vec<&serde_json::Value> = merge_plan.iter().collect();
        let eligible_ids = FxHashSet::from_iter(["id_a", "id_b"].into_iter());
        let (delete_ids, _, new_entries) = build_consolidation_merge_entries(
            "memo",
            Some("cli_note"),
            "test-model",
            &merge_refs,
            &eligible_ids,
            &revisions,
        );
        assert_eq!(delete_ids.len(), 2);
        assert!(new_entries[0].note.contains("最新步骤"));
        assert!(new_entries[0].note.contains("旧版细节"));
        assert!(new_entries[0].note.contains("补充说明"));
        assert_eq!(new_entries[0].priority, Some(180));
        assert!(new_entries[0].tags.contains(&"ops".to_string()));
        assert!(new_entries[0].tags.contains(&"archive".to_string()));
    }

    #[test]
    fn consolidation_delete_ids_only_allow_safe_duplicates() {
        let entry = |id: &str, note: &str, ts: &str| AgentMemoryEntry {
            distilled: None,
            id: Some(id.to_string()),
            timestamp: ts.to_string(),
            category: "memo".to_string(),
            note: note.to_string(),
            tags: Vec::new(),
            source: Some("cli_note".to_string()),
            priority: Some(150),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            model: None,
        };
        let unique = entry("unique", "不可删除的旧笔记", "2026-01-01T00:00:00Z");
        let duplicate = entry("dup", "重复内容", "2026-07-02T00:00:00Z");
        let kept = entry("kept", "重复内容", "2026-07-01T00:00:00Z");
        let candidates = vec![&unique, &duplicate, &kept];
        let eligible_ids = FxHashSet::from_iter(["unique", "dup", "kept"].into_iter());
        let revision_entries = [unique.clone(), duplicate.clone(), kept.clone()];
        let revisions = consolidation_revisions_by_id(&revision_entries);
        let merge_delete_ids: FxHashSet<String> = FxHashSet::default();

        let (safe, skipped) = filter_safe_duplicate_deletes(
            &candidates,
            &["unique", "dup"],
            &eligible_ids,
            &merge_delete_ids,
            &revisions,
        );
        assert_eq!(safe, vec!["dup".to_string()]);
        assert_eq!(skipped, 1);

        // If every duplicate is requested, one copy must survive.
        let (safe_all, skipped_all) = filter_safe_duplicate_deletes(
            &candidates,
            &["dup", "kept"],
            &eligible_ids,
            &merge_delete_ids,
            &revisions,
        );
        assert_eq!(safe_all.len(), 1);
        assert_eq!(skipped_all, 1);

        // A distinct archived revision makes the ID unsafe to delete wholesale.
        let old_revision = entry("dup", "旧版不同内容", "2026-01-01T00:00:00Z");
        let revisions_with_history = FxHashMap::from_iter([
            ("unique", vec![&unique]),
            ("dup", vec![&duplicate, &old_revision]),
            ("kept", vec![&kept]),
        ]);
        let (safe_history, skipped_history) = filter_safe_duplicate_deletes(
            &candidates,
            &["dup"],
            &eligible_ids,
            &merge_delete_ids,
            &revisions_with_history,
        );
        assert!(safe_history.is_empty());
        assert_eq!(skipped_history, 1);
    }

    #[test]
    fn consolidation_normalizes_candidates_and_preserves_all_deleted_revisions() {
        let dir =
            std::env::temp_dir().join(format!("consolidation_identity_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("agent_memory.jsonl");
        let archive = dir.join("agent_memory.jsonl.20260101000000");
        let backup = dir.join("agent_memory.legacy-migrate-20260101000000.jsonl.bak");
        let row = |id: &str, note: &str, timestamp: &str| AgentMemoryEntry {
            id: Some(id.into()),
            category: "memo".into(),
            note: note.into(),
            timestamp: timestamp.into(),
            priority: Some(150),
            ..AgentMemoryEntry::default()
        };
        let old = row(" a ", "archived unique steps", "2026-01-01T00:00:00Z");
        let legacy = row("\ta\n", "legacy unique commands", "2026-01-02T00:00:00Z");
        let latest = row("a", "current unique steps", "2026-03-01T00:00:00Z");
        let other = row(" b ", "other unique details", "2026-03-02T00:00:00Z");
        let untouched = row("keep", "unmerged content", "2026-03-03T00:00:00Z");
        let backup_only = row("backup-only", "not a candidate", "2026-03-04T00:00:00Z");
        MemoryStore::write_all_entries(&path, &[latest.clone(), other.clone(), untouched.clone()])
            .unwrap();
        MemoryStore::write_all_entries(&archive, &[old.clone(), untouched.clone()]).unwrap();
        MemoryStore::write_all_entries(
            &backup,
            &[legacy.clone(), untouched.clone(), backup_only.clone()],
        )
        .unwrap();
        let store = MemoryStore::for_tests_with_path(path.clone());
        let admitted = store.all_with_archives().unwrap();
        let candidates = consolidation_candidates(&admitted, ConsolidationScope::Memo);
        assert_eq!(candidates.len(), 3);
        assert!(candidates.iter().any(|entry| entry.note == latest.note));
        assert!(
            candidates
                .iter()
                .all(|entry| entry.id.as_deref() != Some("backup-only"))
        );
        let snapshot = store.consolidation_snapshot().unwrap();
        let revisions = consolidation_revisions_by_id(&snapshot);
        assert_eq!(revisions.get("a").map(Vec::len), Some(3));
        let eligible = FxHashSet::from_iter(["a", "b", "keep"]);
        let plan = serde_json::json!({"ids": [" a ", "a", "\tb\n"], "merged_content": "summary"});
        let (deleted, count, merged) = build_consolidation_merge_entries(
            "memo",
            Some("cli_note"),
            "test",
            &[&plan],
            &eligible,
            &revisions,
        );
        assert_eq!(count, 2);
        assert_eq!(
            deleted,
            FxHashSet::from_iter(["a".to_string(), "b".to_string()])
        );
        assert_eq!(merged.len(), 1);
        for text in [
            "archived unique steps",
            "legacy unique commands",
            "current unique steps",
            "other unique details",
        ] {
            assert!(
                merged[0].note.contains(text),
                "missing preserved text: {text}"
            );
        }
        let delete_refs: Vec<&str> = deleted.iter().map(String::as_str).collect();
        let current_before = std::fs::read(&path).unwrap();
        let archive_before = std::fs::read(&archive).unwrap();
        let backup_before = std::fs::read(&backup).unwrap();
        let mut changed_legacy = legacy.clone();
        changed_legacy.note = "concurrently changed backup".into();
        MemoryStore::write_all_entries(
            &backup,
            &[changed_legacy, untouched.clone(), backup_only.clone()],
        )
        .unwrap();
        let changed_backup = std::fs::read(&backup).unwrap();
        let err = store
            .apply_batch_update_if_unchanged(&delete_refs, &merged, &snapshot, &eligible)
            .unwrap_err();
        assert!(err.contains("changed during consolidation"));
        assert_eq!(std::fs::read(&path).unwrap(), current_before);
        assert_eq!(std::fs::read(&archive).unwrap(), archive_before);
        assert_eq!(std::fs::read(&backup).unwrap(), changed_backup);
        std::fs::write(&backup, backup_before).unwrap();
        let report = store
            .apply_batch_update_if_unchanged(&delete_refs, &merged, &snapshot, &eligible)
            .unwrap();
        assert_eq!(report.deleted, 4);
        assert_eq!(report.appended, 1);
        for file in [&path, &archive, &backup] {
            let rows: Vec<AgentMemoryEntry> = std::fs::read_to_string(file)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert!(rows.iter().all(|entry| !matches!(
                normalized_memory_id(entry.id.as_deref()),
                Some("a" | "b")
            )));
            assert!(rows.contains(&untouched));
            if file == &path {
                assert!(rows.contains(&merged[0]));
            }
            if file == &backup {
                assert!(rows.contains(&backup_only));
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn consolidation_excludes_ids_with_protected_image_or_cross_scope_revisions() {
        let row = |id: &str, category: &str, priority: u8, image: Option<&str>, timestamp: &str| {
            AgentMemoryEntry {
                id: Some(id.into()),
                category: category.into(),
                note: "content".into(),
                priority: Some(priority),
                image_path: image.map(str::to_string),
                timestamp: timestamp.into(),
                ..AgentMemoryEntry::default()
            }
        };
        let entries = vec![
            row(" recat ", "memo", 150, None, "2026-01-01"),
            row("recat", "user_memory", 150, None, "2026-03-01"),
            row("protected", "memo", 255, None, "2026-01-01"),
            row(" protected ", "memo", 150, None, "2026-03-01"),
            row("image", "memo", 150, Some("image.png"), "2026-01-01"),
            row(" image ", "memo", 150, None, "2026-03-01"),
            row("safe", "memo", 150, None, "2026-03-01"),
        ];
        let candidates = consolidation_candidates(&entries, ConsolidationScope::Memo);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].id.as_deref(), Some("safe"));
        assert!(consolidation_candidates(&entries, ConsolidationScope::OtherKnowledge).is_empty());
    }

    #[test]
    fn consolidation_duplicate_guard_checks_whitespace_equivalent_revisions() {
        let row = |id: &str, note: &str| AgentMemoryEntry {
            id: Some(id.into()),
            category: "memo".into(),
            note: note.into(),
            timestamp: "2026-03-01".into(),
            priority: Some(150),
            ..AgentMemoryEntry::default()
        };
        let duplicate = row(" dup ", "duplicate");
        let kept = row("kept", "duplicate");
        let older = row("\tdup", "unique archived text");
        let eligible = FxHashSet::from_iter(["dup", "kept"]);
        let entries = [duplicate.clone(), kept.clone(), older];
        let (safe, skipped) = filter_safe_duplicate_deletes(
            &[&duplicate, &kept],
            &["\tdup\n"],
            &eligible,
            &FxHashSet::default(),
            &consolidation_revisions_by_id(&entries),
        );
        assert!(safe.is_empty());
        assert_eq!(skipped, 1);
        let copies = [duplicate.clone(), kept.clone()];
        let (safe, skipped) = filter_safe_duplicate_deletes(
            &[&duplicate, &kept],
            &["\tdup\n"],
            &eligible,
            &FxHashSet::default(),
            &consolidation_revisions_by_id(&copies),
        );
        assert_eq!(safe, vec!["dup".to_string()]);
        assert_eq!(skipped, 0);
    }

    fn distilled_consolidation_entry(id: &str, note: &str) -> AgentMemoryEntry {
        use crate::ai::knowledge::distilled::{
            DISTILLED_SCHEMA, DistilledEvidence, DistilledMetadata, digest, entry_content_digest,
        };
        let mut entry = AgentMemoryEntry {
            id: Some(id.into()),
            category: "project_memory".into(),
            note: note.into(),
            timestamp: "2026-03-01".into(),
            priority: Some(150),
            ..AgentMemoryEntry::default()
        };
        entry.distilled = Some(DistilledMetadata {
            schema: DISTILLED_SCHEMA,
            scope: "/project".into(),
            revision: 1,
            topic_key: "build".into(),
            verified: true,
            content_digest: entry_content_digest(&entry),
            evidence: vec![DistilledEvidence {
                source_digest: digest("source-1"),
                message_id: "message-1".into(),
                role: "user".into(),
                quote: note.into(),
                text_digest: digest(note),
            }],
            source_digests: vec![digest("source-1")],
            previous_revisions: Vec::new(),
        });
        entry
    }

    #[test]
    fn consolidation_candidates_skip_active_distilled_entries() {
        let distilled = distilled_consolidation_entry("distilled", "verified decision");
        let plain = AgentMemoryEntry {
            id: Some("plain".into()),
            category: "project_memory".into(),
            note: "ordinary note".into(),
            timestamp: "2026-03-01".into(),
            priority: Some(150),
            ..AgentMemoryEntry::default()
        };
        let entries = [distilled, plain];
        let candidates = consolidation_candidates(&entries, ConsolidationScope::OtherKnowledge);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].id.as_deref(), Some("plain"));
    }

    #[test]
    fn consolidation_duplicate_guard_separates_priority_and_distilled_copies() {
        let row = |id: &str, priority: u8| AgentMemoryEntry {
            id: Some(id.into()),
            category: "memo".into(),
            note: "duplicate".into(),
            timestamp: "2026-03-01".into(),
            priority: Some(priority),
            ..AgentMemoryEntry::default()
        };
        let high = row("high", 150);
        let low = row("low", 100);
        let eligible = FxHashSet::from_iter(["high", "low"]);
        let entries = [high.clone(), low.clone()];
        let (safe, skipped) = filter_safe_duplicate_deletes(
            &[&high, &low],
            &["high"],
            &eligible,
            &FxHashSet::default(),
            &consolidation_revisions_by_id(&entries),
        );
        assert!(safe.is_empty());
        assert_eq!(skipped, 1);

        let mut distilled = distilled_consolidation_entry("distilled-copy", "duplicate");
        distilled.distilled.as_mut().unwrap().verified = false;
        let plain = AgentMemoryEntry {
            id: Some("plain-copy".into()),
            category: "project_memory".into(),
            note: "duplicate".into(),
            timestamp: "2026-03-01".into(),
            priority: Some(150),
            ..AgentMemoryEntry::default()
        };
        let eligible = FxHashSet::from_iter(["distilled-copy", "plain-copy"]);
        let entries = [distilled.clone(), plain.clone()];
        let (safe, skipped) = filter_safe_duplicate_deletes(
            &[&distilled, &plain],
            &["distilled-copy"],
            &eligible,
            &FxHashSet::default(),
            &consolidation_revisions_by_id(&entries),
        );
        assert!(safe.is_empty());
        assert_eq!(skipped, 1);
    }

    #[test]
    fn consolidation_revisions_keep_distinct_distilled_snapshots() {
        let mut first = distilled_consolidation_entry("same", "same note");
        first.distilled.as_mut().unwrap().revision = 1;
        let mut second = distilled_consolidation_entry("same", "same note");
        second.distilled.as_mut().unwrap().revision = 2;
        let entries = [first, second];
        let revisions = consolidation_revisions_by_id(&entries);
        assert_eq!(revisions.get("same").map(Vec::len), Some(2));
    }

    #[test]
    fn consolidation_scope_entries_reject_ids_with_active_distilled_snapshot_revisions() {
        let plain = AgentMemoryEntry {
            id: Some("shared".into()),
            category: "project_memory".into(),
            note: "ordinary note".into(),
            timestamp: "2026-03-01".into(),
            priority: Some(150),
            ..AgentMemoryEntry::default()
        };
        let mut distilled = distilled_consolidation_entry("shared", "verified decision");
        distilled.timestamp = "2026-03-02".into();
        let all_entries = [plain.clone()];
        let snapshot = [plain, distilled];
        let revisions_by_id = consolidation_revisions_by_id(&snapshot);
        let scoped = consolidation_scope_entries(
            &all_entries,
            &revisions_by_id,
            ConsolidationScope::OtherKnowledge,
        );
        assert!(scoped.is_empty());
    }

    #[test]
    fn consolidation_revisions_do_not_collapse_distilled_whitespace_variants() {
        let active = distilled_consolidation_entry("same", "same note");
        let mut stale = active.clone();
        stale.note = "same note ".into();
        let entries = [stale, active];
        let revisions = consolidation_revisions_by_id(&entries);
        assert_eq!(revisions.get("same").map(Vec::len), Some(2));
    }

    #[test]
    fn consolidation_scope_entries_check_priority_image_and_scope_revisions() {
        let row = |id: &str, category: &str, priority: u8, image: Option<&str>| AgentMemoryEntry {
            id: Some(id.into()),
            category: category.into(),
            note: format!("{id} note"),
            timestamp: "2026-03-01".into(),
            priority: Some(priority),
            image_path: image.map(str::to_string),
            ..AgentMemoryEntry::default()
        };
        let cross_scope = row("cross", "memo", 150, None);
        let cross_other = AgentMemoryEntry {
            timestamp: "2026-03-02".into(),
            category: "project_memory".into(),
            ..cross_scope.clone()
        };
        let entries = [
            row("memo_ok", "memo", 150, None),
            row("protected", "memo", 200, None),
            row("image", "memo", 150, Some("/tmp/shot.png")),
            cross_scope,
            cross_other,
            row("other", "project_memory", 150, None),
        ];
        let revisions_by_id = consolidation_revisions_by_id(&entries);
        let scoped =
            consolidation_scope_entries(&entries, &revisions_by_id, ConsolidationScope::Memo);
        let ids: Vec<&str> = scoped
            .iter()
            .filter_map(|entry| entry.id.as_deref())
            .collect();
        assert_eq!(ids, vec!["memo_ok"]);
    }
}

#[cfg(test)]
mod reply_reference_tests {
    use super::*;
    use crate::ai::history::reply_reference::ReplySelector;

    #[tokio::test]
    async fn reply_reference_note_search_rejects_before_retrieval_and_persistence() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut app = crate::ai::driver::tests::test_app("build");
        app.cli =
            crate::ai::cli::parse_cli_args(["a", "-ns", "-i"].into_iter().map(str::to_string));
        assert!(note_search_interactive_mode(&app.cli));
        let dir = std::env::temp_dir().join(format!(
            "reply-reference-note-search-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        app.session_history_file = dir.join("history.sqlite");
        let message = |role: &str, text: &str| crate::ai::history::Message {
            role: role.into(),
            content: serde_json::json!(text),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        crate::ai::history::append_history_messages(
            &app.session_history_file,
            &[
                message("user", "prior question"),
                message("assistant", "committed reply"),
            ],
        )
        .unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        app.config.endpoint = format!("http://{}", listener.local_addr().unwrap());
        for selector in [
            ReplySelector::Message(2),
            ReplySelector::Message(999),
            ReplySelector::Last,
        ] {
            let error =
                handle_note_search_interactive_turn(&app, "Explain the reply", 0, &[selector])
                    .await
                    .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("not supported in note-search mode")
            );
        }
        for prompt in [
            "@reply:m2 Explain",
            "@reply:m999 Explain",
            "@reply:m0 Explain",
        ] {
            app.cli = crate::ai::cli::parse_cli_args(
                ["a", "-ns", prompt].into_iter().map(str::to_string),
            );
            assert!(app.cli.note_search);
            assert!(!note_search_interactive_mode(&app.cli));
            let original = app.cli.args.clone();
            let error = handle_memo_search(&app).await.unwrap_err();
            assert!(
                error.to_string().contains("reply reference")
                    || error.to_string().contains("Reply references")
            );
            assert_eq!(app.cli.args, original);
        }
        let conn = rusqlite::Connection::open(&app.session_history_file).unwrap();
        assert_eq!(
            conn.query_row("SELECT COUNT(*) FROM messages", [], |row| row
                .get::<_, i64>(0))
                .unwrap(),
            2
        );
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        assert!(validate_note_search_references("`@reply:m2` literal search", &[]).is_ok());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
