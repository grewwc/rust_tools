/// 知识库工具 — 为用户提供知识管理功能
///
/// ## 与 Memory 系统的区别
/// - **Knowledge (知识库)**:
///   用户主动保存的项目知识、决策记录、偏好设置等
///   - 工具: `knowledge_save`, `knowledge_forget`, `knowledge_search`, `knowledge_list`
///   - 用途: 用户显式管理的事实性知识，以及明确要求长期记住的原则/偏好/约束
///   - 类别: `user_memory`, `project_info`, `architecture`, `decision_log`,
///     `common_sense`, `coding_guideline`, `preference`, `user_preference`, `safety_rules`
///
/// - **Memory (记忆)**: Agent 内部自动学习的行为规则、安全策略、自我反思
///   - 已废弃对外工具，功能并入 `knowledge_save`/`knowledge_search`
///   - 用途: Agent 自动积累的行为指导，如安全规则、编码规范、自我反思笔记
///   - 类别: `safety_rules`, `coding_guideline`, `self_note`, `common_sense` 等
///
/// 两者共享底层存储 (`MemoryStore`)，但用途和访问方式不同。
/// 知识库面向用户，记忆面向 Agent 自身。
///
/// 包含工具：
/// - `knowledge_save` — 保存用户知识
/// - `knowledge_forget` — 删除指定知识
/// - `knowledge_search` — 按关键词搜索知识
/// - `knowledge_list` — 列出最近的知识条目（默认 20 条，最多 100）
/// - `knowledge_consolidate` — AI 驱动的记忆整理（读全部 → 分析 → 执行整理）
///
/// ## 记忆整理流程（`knowledge_consolidate`）
///
/// `knowledge_consolidate` 是一个**双阶段工具**，由 Agent 协调完成：
///
/// **第一阶段 — 读取全部**
/// ```
/// knowledge_consolidate(action: "read_all")
/// ```
/// 工具返回所有知识条目（id, category, tags, source, priority, content, timestamp），
/// Agent 据此分析哪些条目有用、哪些过时、哪些可以合并。
///
/// **第二阶段 — 执行整理**
/// ```
/// knowledge_consolidate(
///   action: "execute",
///   delete_ids: ["id1", "id2"],
///   save_entries: [{
///     content: "合并后的内容",
///     category: "user_memory",
///     source_ids: ["id1", "id2"],  // 合并来源条目，保证无损
///     ...
///   }]
/// )
/// ```
/// 工具把删除和新增合成为一次原子重写，避免“先删后增”中途失败导致丢数。
///
/// ## Source preservation
/// `read_all` exposes at most 500 characters per entry. Use
/// `save_entries[].source_ids` to preserve source notes during a merge.
/// `execute_consolidation` appends each known source's note with surrounding
/// whitespace trimmed, then includes its ID in the deletion set.
/// Entries named only in `delete_ids` are removed without source preservation.
///
/// ## 整理原则（Agent 自行判断）
/// - **保留**：仍有参考价值的决策、偏好、项目信息、安全规则
/// - **删除**：过时的记录、重复的内容、不再相关的临时信息、低优先级的琐碎笔记
/// - **合并**：多条相关的内容可以合并为一条概括性的条目
///
use serde_json::Value;

use crate::ai::knowledge::types::Category;
use crate::ai::tools::common::{
    ToolParallelPolicy, ToolParallelPolicyRegistration, ToolRegistration, ToolRetryPolicy,
    ToolRetryPolicyRegistration, ToolSpec,
};
use crate::ai::tools::service::memory::{
    MemoryOwnerScope, current_write_model, format_preserved_source, next_memory_id,
    prepare_memory_save_entry,
};
use crate::ai::tools::storage::memory_store::{
    AgentMemoryEntry, KnowledgeAppendOutcome, MemoryStore,
};
use chrono::Local;

// ─── knowledge_save ──────────────────────────────────────────────────────────

fn execute_knowledge_save(args: &Value) -> Result<String, String> {
    let prepared = prepare_memory_save_entry(
        args,
        "user_memory",
        &[],
        "knowledge_save",
        MemoryOwnerScope::Global,
        "knowledge_save_downgraded",
    )?;
    let crate::ai::tools::service::memory::PreparedMemorySave {
        requested_category,
        downgraded,
        assessment: _assessment,
        entry,
    } = prepared;

    let store = MemoryStore::from_env_or_config();
    let outcome = store.append_idempotent_knowledge(&entry)?;
    if let KnowledgeAppendOutcome::Duplicate { existing_id } = outcome {
        let mut result = format!(
            "Knowledge already exists and was not saved again [{}]:\n  {}\n",
            entry.category, entry.note
        );
        if let Some(existing_id) = existing_id {
            result.push_str(&format!("  Existing ID: {existing_id}\n"));
        }
        result.push_str(
            "  Reuse this durable fact; do not call `knowledge_save` again for the same content in this turn.\n",
        );
        return Ok(result);
    }

    let mut result = format!(
        "Saved to knowledge [{}]:\n  {}\n",
        entry.category, entry.note
    );
    if let Some(id) = entry.id.as_deref() {
        result.push_str(&format!("  ID: {}\n", id));
    }
    if !entry.tags.is_empty() {
        result.push_str(&format!("  Tags: {}\n", entry.tags.join(", ")));
    }
    if let Some(src) = &entry.source {
        result.push_str(&format!("  Source: {}\n", src));
    }
    result.push_str(&format!("  Priority: {}\n", entry.priority.unwrap_or(100)));
    if downgraded && entry.category == "self_note" {
        result.push_str(&format!(
            "  Note: requested category '{}' was downgraded to 'self_note' because the content is too generic for durable knowledge.\n",
            requested_category
        ));
        result.push_str(
            "  Saved as short-term self_note; retrieve it explicitly with knowledge_search if needed.\n",
        );
    } else if Category::from_str(&entry.category).is_guideline() {
        result.push_str("  Saved as durable guidance; retrieve it explicitly with knowledge_search when needed.\n");
    } else {
        result
            .push_str("  Saved as searchable knowledge; it will not be injected automatically.\n");
    }

    Ok(result)
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "knowledge_save",
        description: "",

        execute: execute_knowledge_save,
    }
});

// ─── knowledge_forget ────────────────────────────────────────────────────────

fn execute_knowledge_forget(args: &Value) -> Result<String, String> {
    let id = args["id"]
        .as_str()
        .ok_or("Missing 'id'. Provide the memory entry id to forget.")?;

    let store = MemoryStore::from_env_or_config();

    let deleted = store
        .delete_by_id(id)
        .map_err(|e| format!("Failed to delete memory entry: {e}"))?
        .ok_or_else(|| {
            format!(
                "No memory entry found with id '{}'. Use knowledge_list to find valid ids.",
                id
            )
        })?;

    let preview: String = if deleted.note.chars().count() > 100 {
        let s: String = deleted.note.chars().take(100).collect();
        format!("{}...", s)
    } else {
        deleted.note.clone()
    };

    Ok(format!(
        "Forgotten knowledge entry:\n  id: {}\n  category: {}\n  content: {}",
        id, deleted.category, preview
    ))
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "knowledge_forget",
        description: "",

        execute: execute_knowledge_forget,
    }
});

// Deletes a knowledge entry; the `get` inside `forget` is not a read marker.
inventory::submit!(ToolParallelPolicyRegistration {
    name: "knowledge_forget",
    policy: ToolParallelPolicy::Serial,
});

// ─── knowledge_search ────────────────────────────────────────────────────────

fn execute_knowledge_search(args: &Value) -> Result<String, String> {
    let query = args["query"]
        .as_str()
        .ok_or("Missing 'query'. Provide a search term.")?;
    let category = args["category"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let limit = args["limit"].as_u64().map(|v| v as usize).unwrap_or(10);

    let store = MemoryStore::from_env_or_config();
    // category 是硬过滤，不再拼进 query 里做“软提示”。默认搜索也不返回
    // tool_cache：这类条目通常包含某个项目的工具输出/绝对路径，跨项目召回会污染上下文。
    // 用户显式传 category=tool_cache 时仍可查询。
    let fetch_limit = limit.saturating_mul(10).min(100).max(limit);
    let results = store.search(query, fetch_limit)?;
    let entries: Vec<_> = results
        .into_iter()
        .filter_map(|(entry, _score)| {
            knowledge_search_entry_visible(&entry, category).then_some(entry)
        })
        .take(limit)
        .collect();

    if entries.is_empty() {
        return Ok(format!("No knowledge entries found for query: '{}'", query));
    }

    let mut result = format!(
        "🔍 Search results for '{}' ({} found):\n\n",
        query,
        entries.len()
    );
    for (idx, entry) in entries.iter().enumerate() {
        let entry_id = entry.id.as_deref().unwrap_or("N/A");
        let note = truncate_for_output(&entry.note, 600);
        result.push_str(&format!(
            "{}. [id:{}] [{}] {}\n",
            idx + 1,
            entry_id,
            entry.category,
            note
        ));
        if !entry.tags.is_empty() {
            result.push_str(&format!("   Tags: {}\n", entry.tags.join(", ")));
        }
        if let Some(src) = &entry.source {
            result.push_str(&format!("   Source: {}\n", src));
        }
        result.push_str(&format!("   Priority: {}\n", entry.priority.unwrap_or(100)));
        result.push('\n');
    }

    Ok(result)
}

/// Cap a note's displayed length so a single long knowledge entry cannot
/// dominate the tool result. Keeps the head and an explicit truncation marker.
fn truncate_for_output(note: &str, max_chars: usize) -> String {
    if note.chars().count() <= max_chars {
        return note.to_string();
    }
    let mut out: String = note.chars().take(max_chars).collect();
    out.push_str("\n… [truncated]");
    out
}

fn knowledge_search_entry_visible(entry: &AgentMemoryEntry, category: Option<&str>) -> bool {
    if let Some(category) = category {
        return entry.category == category;
    }

    entry.category != "tool_cache"
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "knowledge_search",
        description: "",

        execute: execute_knowledge_search,
    }
});

inventory::submit!(ToolParallelPolicyRegistration {
    name: "knowledge_search",
    policy: ToolParallelPolicy::ReadOnly,
});

inventory::submit!(ToolRetryPolicyRegistration {
    name: "knowledge_search",
    policy: ToolRetryPolicy::RetrySafe,
});

// ─── knowledge_list ──────────────────────────────────────────────────────────

fn execute_knowledge_list(args: &Value) -> Result<String, String> {
    let limit = args["limit"]
        .as_u64()
        .map(|v| v as usize)
        .unwrap_or(20)
        .min(100);

    let store = MemoryStore::from_env_or_config();
    let path = store.path().to_path_buf();

    use std::fs;

    if !path.exists() {
        return Ok("Knowledge base is empty. Use knowledge_save to add entries.".to_string());
    }

    let content =
        fs::read_to_string(&path).map_err(|e| format!("Failed to read memory file: {e}"))?;

    let mut entries: Vec<AgentMemoryEntry> = Vec::new();
    let mut skipped_lines = 0usize;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<AgentMemoryEntry>(line) {
            Ok(entry) => entries.push(entry),
            // 坏行不能静默吞掉——否则模型会把"部分列表"当成"完整列表"。累计计数后
            // 在结果里明确提示，避免其基于不完整数据做决策。
            Err(_) => skipped_lines += 1,
        }
    }

    entries.retain(|entry| knowledge_search_entry_visible(entry, None));

    if entries.is_empty() {
        if skipped_lines > 0 {
            return Ok(format!(
                "Knowledge base has no visible entries, but {skipped_lines} line(s) were unparseable and skipped. The memory file may be corrupted."
            ));
        }
        return Ok("Knowledge base is empty. Use knowledge_save to add entries.".to_string());
    }

    let start = entries.len().saturating_sub(limit);
    let recent: &[AgentMemoryEntry] = &entries[start..];

    let mut result = format!(
        "📋 Recent knowledge entries (showing {} of {}):\n\n",
        recent.len(),
        entries.len()
    );
    for entry in recent.iter().rev() {
        let entry_id = entry.id.as_deref().unwrap_or("N/A");
        let preview: String = if entry.note.chars().count() > 120 {
            let s: String = entry.note.chars().take(120).collect();
            format!("{}...", s)
        } else {
            entry.note.clone()
        };
        result.push_str(&format!(
            "• [id:{}] [{}] {}\n",
            entry_id, entry.category, preview
        ));
        if !entry.tags.is_empty() {
            result.push_str(&format!("  Tags: {}\n", entry.tags.join(", ")));
        }
        result.push_str(&format!(
            "  Priority: {}\n\n",
            entry.priority.unwrap_or(100)
        ));
    }

    if skipped_lines > 0 {
        result.push_str(&format!(
            "\n⚠️ Note: {skipped_lines} line(s) in the memory file were unparseable and skipped; this listing may be incomplete.\n"
        ));
    }

    Ok(result)
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "knowledge_list",
        description: "",

        execute: execute_knowledge_list,
    }
});

inventory::submit!(ToolParallelPolicyRegistration {
    name: "knowledge_list",
    policy: ToolParallelPolicy::ReadOnly,
});

inventory::submit!(ToolRetryPolicyRegistration {
    name: "knowledge_list",
    policy: ToolRetryPolicy::RetrySafe,
});

// ─── knowledge_consolidate ─────────────────────────────────────────────────

fn execute_knowledge_consolidate(args: &Value) -> Result<String, String> {
    let action = args["action"].as_str().ok_or("Missing 'action'.")?;

    match action {
        "read_all" => read_all_entries(),
        "execute" => execute_consolidation(args),
        _ => Err(format!(
            "Unknown action '{}'. Use 'read_all' or 'execute'.",
            action
        )),
    }
}

fn read_all_entries() -> Result<String, String> {
    let store = MemoryStore::from_env_or_config();
    let entries = store.all()?;

    if entries.is_empty() {
        return Ok("Knowledge base is empty. Nothing to consolidate.".to_string());
    }

    let mut result = format!("📚 Total knowledge entries: {}\n\n", entries.len());

    // Group by category for better readability
    let mut by_category: std::collections::BTreeMap<String, Vec<&AgentMemoryEntry>> =
        std::collections::BTreeMap::new();
    for entry in &entries {
        by_category
            .entry(entry.category.clone())
            .or_default()
            .push(entry);
    }

    for (cat, cat_entries) in &by_category {
        result.push_str(&format!(
            "── [{}] ({} entries) ──\n",
            cat,
            cat_entries.len()
        ));
        for entry in cat_entries {
            let entry_id = entry.id.as_deref().unwrap_or("N/A");
            let ts = &entry.timestamp;
            let prio = entry.priority.unwrap_or(100);
            // Preview truncation leaves the stored note untouched; consolidation
            // reads source notes from storage.
            let preview: String = if entry.note.chars().count() > 500 {
                entry.note.chars().take(500).collect::<String>()
                    + &format!(
                        "\n       …[truncated, total {} chars]",
                        entry.note.chars().count()
                    )
            } else {
                entry.note.clone()
            };

            result.push_str(&format!("   id: {}\n", entry_id));
            if !entry.tags.is_empty() {
                result.push_str(&format!("   tags: {}\n", entry.tags.join(", ")));
            }
            if let Some(src) = &entry.source {
                result.push_str(&format!("   source: {}\n", src));
            }
            if let Some(model) = entry.model.as_deref().filter(|m| !m.trim().is_empty()) {
                result.push_str(&format!("   model: {}\n", model));
            }
            result.push_str(&format!("   priority: {}  |  timestamp: {}\n", prio, ts));
            result.push_str(&format!("   content: {}\n\n", preview));
        }
    }

    result.push_str("──\n");
    result.push_str("Analysis: Review the entries above. Identify which to keep, delete (obsolete/duplicate), or merge into consolidated summaries.\n");
    result
        .push_str("Then call knowledge_consolidate with action=\"execute\" to apply your plan.\n");

    Ok(result)
}

fn execute_consolidation(args: &Value) -> Result<String, String> {
    let store = MemoryStore::from_env_or_config();

    let mut delete_ids: Vec<String> = args["delete_ids"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    let save_entries_raw: Vec<&Value> = args["save_entries"]
        .as_array()
        .map(|arr| arr.iter().collect())
        .unwrap_or_default();

    if delete_ids.is_empty() && save_entries_raw.is_empty() {
        return Err("No changes specified. Provide delete_ids, save_entries, or both.".to_string());
    }

    let mut report = String::new();
    report.push_str("📦 Consolidation report:\n");

    // Read source notes from storage because `read_all` exposes truncated previews.
    let all_entries = store.all()?;
    let originals: std::collections::HashMap<&str, &AgentMemoryEntry> = all_entries
        .iter()
        .filter_map(|entry| entry.id.as_deref().map(|id| (id, entry)))
        .collect();

    let mut new_entries: Vec<AgentMemoryEntry> = Vec::new();
    let mut preserved_count = 0usize;
    for entry_val in &save_entries_raw {
        let content = entry_val["content"]
            .as_str()
            .ok_or("Each save_entries item must have a 'content' field.")?;
        let category = entry_val["category"].as_str().unwrap_or("user_memory");
        let tags: Vec<String> = entry_val["tags"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let source = entry_val["source"].as_str().map(String::from);
        let priority = entry_val["priority"]
            .as_u64()
            .map(|p| p as u8)
            .unwrap_or(150);

        // Append non-empty source notes after the summary, trimming surrounding
        // whitespace. Add known source IDs to the deletion set so the merged entry
        // replaces them.
        let mut note = content.to_string();
        if let Some(source_ids) = entry_val["source_ids"].as_array() {
            let mut preserved_originals: Vec<String> = Vec::new();
            for v in source_ids {
                let Some(sid) = v.as_str() else { continue };
                if let Some(src) = originals.get(sid) {
                    if consolidation_protected(src) {
                        report.push_str(&format!(
                            "   ⚠️ source_ids references protected entry (kept): {sid}\n"
                        ));
                        continue;
                    }
                    let trimmed = src.note.trim();
                    if !trimmed.is_empty() {
                        preserved_originals.push(format_preserved_source(src, trimmed));
                    }
                    if !delete_ids.iter().any(|d| d == sid) {
                        delete_ids.push(sid.to_string());
                    }
                } else {
                    report.push_str(&format!(
                        "   ⚠️ source_ids references unknown entry: {sid}\n"
                    ));
                }
            }
            if !preserved_originals.is_empty() {
                note.push_str("\n\n--- 原文保留（合并来源）---\n");
                note.push_str(&preserved_originals.join("\n\n"));
                preserved_count += preserved_originals.len();
            }
        }

        new_entries.push(AgentMemoryEntry {
            id: Some(next_memory_id()),
            timestamp: Local::now().to_rfc3339(),
            category: category.to_string(),
            note,
            tags,
            source,
            distilled: None,
            priority: Some(priority),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            model: current_write_model(),
        });
    }

    let id_refs: Vec<&str> = delete_ids.iter().map(String::as_str).collect();
    let (deleted_count, saved_count) = match store.apply_batch_update_guarded(
        &id_refs,
        &new_entries,
        consolidation_protected,
    ) {
        Ok((result, skipped_protected)) => {
            if !skipped_protected.is_empty() {
                report.push_str(&format!(
                    "   ⚠️ Skipped protected entries (priority >= 200 or verified distilled): {}\n",
                    skipped_protected.join(", ")
                ));
            }
            if preserved_count > 0 {
                report.push_str(&format!(
                    "   Appended note text from {preserved_count} source entr{} (surrounding whitespace trimmed)\n",
                    if preserved_count == 1 { "y" } else { "ies" }
                ));
            }
            if !delete_ids.is_empty() {
                report.push_str(&format!("   Deleted: {} entries\n", result.deleted));
            }
            if !new_entries.is_empty() {
                report.push_str(&format!("   Saved: {} new entries\n", result.appended));
            }
            (result.deleted, result.appended)
        }
        Err(e) => {
            report.push_str(&format!("   Consolidation error: {}\n", e));
            (0, 0)
        }
    };

    if deleted_count == 0 && saved_count == 0 {
        report.push_str("   No changes were made.\n");
    }

    Ok(report)
}

/// Model-driven consolidation must not erase verified distilled provenance or
/// priority-protected rows; explicit deletion uses `knowledge_forget` instead.
fn consolidation_protected(entry: &AgentMemoryEntry) -> bool {
    entry.priority.unwrap_or(100) >= 200
        || crate::ai::knowledge::distilled::active_distilled_metadata(entry).is_some()
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "knowledge_consolidate",
        description: "",

        execute: execute_knowledge_consolidate,
    }
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::test_support::ENV_LOCK;
    use crate::ai::tools::storage::memory_store::AgentMemoryEntry;
    use std::path::Path;
    use std::sync::MutexGuard;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn env_lock_guard() -> MutexGuard<'static, ()> {
        ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    fn cleanup_memory_artifacts(path: &Path) {
        let db_path = path.with_extension("db");
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
        let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
    }

    fn read_entries(path: &Path) -> Vec<AgentMemoryEntry> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str::<AgentMemoryEntry>(line.trim()).ok())
            .collect()
    }

    fn write_entries(path: &Path, entries: &[AgentMemoryEntry]) {
        let mut buf = String::new();
        for entry in entries {
            buf.push_str(&serde_json::to_string(entry).unwrap());
            buf.push('\n');
        }
        std::fs::write(path, buf).unwrap();
    }

    fn test_entry(category: &str, note: &str) -> AgentMemoryEntry {
        AgentMemoryEntry {
            id: Some(format!("mem_{}", category)),
            timestamp: "2025-01-01T00:00:00Z".to_string(),
            category: category.to_string(),
            note: note.to_string(),
            tags: Vec::new(),
            source: None,
            distilled: None,
            priority: Some(100),
            owner_pid: None,
            owner_pgid: None,
            image_path: None,
            model: None,
        }
    }

    #[test]
    fn test_knowledge_save_params() {
        let params = crate::ai::tools::registry::tool_metadata::tool_parameters("knowledge_save");
        assert!(
            params["required"]
                .as_array()
                .unwrap()
                .contains(&Value::String("content".to_string()))
        );
        assert!(params["properties"]["content"].is_object());
    }

    #[test]
    fn test_knowledge_forget_params() {
        let params = crate::ai::tools::registry::tool_metadata::tool_parameters("knowledge_forget");
        assert!(
            params["required"]
                .as_array()
                .unwrap()
                .contains(&Value::String("id".to_string()))
        );
    }

    #[test]
    fn test_knowledge_search_params() {
        let params = crate::ai::tools::registry::tool_metadata::tool_parameters("knowledge_search");
        assert!(
            params["required"]
                .as_array()
                .unwrap()
                .contains(&Value::String("query".to_string()))
        );
    }

    #[test]
    fn test_knowledge_search_hides_tool_cache_by_default() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rt_knowledge_search_tool_cache_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        write_entries(
            &path,
            &[
                test_entry(
                    "tool_cache",
                    "needle cached tool result from /tmp/unrelated_project/src/lib.rs",
                ),
                test_entry("user_memory", "needle durable user preference"),
            ],
        );

        let default_result =
            execute_knowledge_search(&serde_json::json!({ "query": "needle" })).unwrap();
        assert!(default_result.contains("needle durable user preference"));
        assert!(!default_result.contains("cached tool result"));
        assert!(!default_result.contains("[tool_cache]"));

        let tool_cache_result = execute_knowledge_search(
            &serde_json::json!({ "query": "needle", "category": "tool_cache" }),
        )
        .unwrap();
        assert!(tool_cache_result.contains("cached tool result"));
        assert!(!tool_cache_result.contains("durable user preference"));

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_knowledge_search_category_is_hard_filter() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rt_knowledge_search_category_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        write_entries(
            &path,
            &[
                test_entry("user_memory", "needle user-scoped fact"),
                test_entry("common_sense", "needle durable rule"),
            ],
        );

        let result = execute_knowledge_search(
            &serde_json::json!({ "query": "needle", "category": "common_sense" }),
        )
        .unwrap();
        assert!(result.contains("needle durable rule"));
        assert!(!result.contains("user-scoped fact"));

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_knowledge_list_params() {
        let params = crate::ai::tools::registry::tool_metadata::tool_parameters("knowledge_list");
        // limit is optional, so no required
        assert!(
            params["required"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(true)
        );
    }

    #[test]
    fn test_knowledge_list_hides_tool_cache_by_default() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rt_knowledge_list_tool_cache_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        write_entries(
            &path,
            &[
                test_entry(
                    "tool_cache",
                    "cached tool result from /tmp/unrelated_project/src/lib.rs",
                ),
                test_entry("user_memory", "durable user preference"),
            ],
        );

        let result = execute_knowledge_list(&serde_json::json!({ "limit": 10 })).unwrap();
        assert!(result.contains("durable user preference"));
        assert!(!result.contains("cached tool result"));
        assert!(!result.contains("[tool_cache]"));

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_knowledge_consolidate_params() {
        let params =
            crate::ai::tools::registry::tool_metadata::tool_parameters("knowledge_consolidate");
        assert!(
            params["required"]
                .as_array()
                .unwrap()
                .contains(&Value::String("action".to_string()))
        );
        assert_eq!(
            params["properties"]["action"]["enum"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        let actions: Vec<&str> = params["properties"]["action"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(actions.contains(&"read_all"));
        assert!(actions.contains(&"execute"));
    }

    #[test]
    fn test_knowledge_save_assigns_id_and_forget_can_delete_it() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rt_knowledge_save_forget_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        let save_msg = execute_knowledge_save(&serde_json::json!({
            "content": "Always confirm before deleting user files or sessions.",
            "category": "common_sense",
            "tags": ["safety", "principle"]
        }))
        .unwrap();
        assert!(save_msg.contains("ID: mem_"));

        let entries = read_entries(&path);
        assert_eq!(entries.len(), 1);
        let id = entries[0]
            .id
            .clone()
            .expect("knowledge_save should assign id");

        let forget_msg = execute_knowledge_forget(&serde_json::json!({ "id": id })).unwrap();
        assert!(forget_msg.contains("Forgotten knowledge entry"));
        assert!(read_entries(&path).is_empty());

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_knowledge_save_is_idempotent_and_skips_duplicate_rag_sync() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rt_knowledge_save_idempotent_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }
        let args = serde_json::json!({
            "content": "The project requires targeted Cargo verification only.",
            "category": "project_info",
            "tags": ["test", "workflow"],
            "source": "project:rust_tools"
        });

        let first = execute_knowledge_save(&args).unwrap();
        let duplicate = execute_knowledge_save(&args).unwrap();
        assert!(first.contains("Saved to knowledge"));
        assert!(duplicate.contains("already exists and was not saved again"));
        assert_eq!(read_entries(&path).len(), 1);

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_knowledge_save_guideline_category_uses_persistent_priority() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rt_knowledge_save_guideline_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        let save_msg = execute_knowledge_save(&serde_json::json!({
            "content": "Do: require explicit confirmation before destructive file operations.",
            "category": "common_sense"
        }))
        .unwrap();
        assert!(save_msg.contains("Saved as durable guidance"));

        let entries = read_entries(&path);
        assert_eq!(entries.len(), 1);
        assert!(
            entries[0]
                .id
                .as_deref()
                .is_some_and(|id| id.starts_with("mem_"))
        );
        assert_eq!(entries[0].category, "common_sense");
        assert_eq!(entries[0].priority, Some(210));

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_knowledge_save_downgrades_low_signal_long_term_entry() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rt_knowledge_save_downgrade_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        let save_msg = execute_knowledge_save(&serde_json::json!({
            "content": "be careful",
            "category": "common_sense"
        }))
        .unwrap();
        assert!(save_msg.contains("downgraded to 'self_note'"));

        let entries = read_entries(&path);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].category, "self_note");
        assert_eq!(entries[0].priority, Some(120));
        assert!(entries[0].tags.iter().any(|tag| tag == "auto_downgraded"));

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_execute_consolidation_applies_delete_and_save_atomically() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rt_knowledge_consolidate_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        let seed = [
            AgentMemoryEntry {
                id: Some("mem_old_1".to_string()),
                distilled: None,
                timestamp: "2025-01-01T00:00:00Z".to_string(),
                category: "user_memory".to_string(),
                note: "old memo 1".to_string(),
                tags: vec!["old".to_string()],
                source: None,
                priority: Some(150),
                owner_pid: None,
                owner_pgid: None,
                image_path: None,
                model: None,
            },
            AgentMemoryEntry {
                id: Some("mem_old_2".to_string()),
                distilled: None,
                timestamp: "2025-01-01T00:00:01Z".to_string(),
                category: "user_memory".to_string(),
                note: "old memo 2".to_string(),
                tags: vec!["old".to_string()],
                source: None,
                priority: Some(150),
                owner_pid: None,
                owner_pgid: None,
                image_path: None,
                model: None,
            },
        ];
        let mut buf = String::new();
        for entry in &seed {
            buf.push_str(&serde_json::to_string(entry).unwrap());
            buf.push('\n');
        }
        std::fs::write(&path, buf).unwrap();

        let report = execute_consolidation(&serde_json::json!({
            "delete_ids": ["mem_old_1", "mem_old_2"],
            "save_entries": [{
                "content": "merged memo",
                "category": "user_memory",
                "tags": ["consolidated"],
                "priority": 150
            }]
        }))
        .unwrap();

        assert!(report.contains("Deleted: 2 entries"));
        assert!(report.contains("Saved: 1 new entries"));

        let entries: Vec<AgentMemoryEntry> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .filter_map(|line| serde_json::from_str::<AgentMemoryEntry>(line.trim()).ok())
            .collect();
        assert_eq!(entries.len(), 1);
        assert!(
            entries[0]
                .id
                .as_deref()
                .is_some_and(|id| id.starts_with("mem_"))
        );
        assert_eq!(entries[0].note, "merged memo");
        assert_eq!(entries[0].category, "user_memory");

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_execute_consolidation_preserves_full_source_content() {
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rt_knowledge_consolidate_lossless_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        let long_note_1 = format!(
            "文档链接 https://example.com/docs/{} 完整路径\n第一行细节\n第二行细节\n第三行细节",
            "abc123xyz"
        );
        let long_note_2 =
            "另一条完整原文，模型在 read_all 里只能看到前 500 字预览\n第二行原文\n第三行原文";

        let seed = [
            AgentMemoryEntry {
                id: Some("mem_src_1".to_string()),
                distilled: None,
                timestamp: "2025-01-01T00:00:00Z".to_string(),
                category: "user_memory".to_string(),
                note: long_note_1.clone(),
                tags: vec!["a".to_string()],
                source: Some("cli_note".to_string()),
                priority: Some(150),
                owner_pid: None,
                owner_pgid: None,
                image_path: None,
                model: Some("seed-model-1".to_string()),
            },
            AgentMemoryEntry {
                id: Some("mem_src_2".to_string()),
                distilled: None,
                timestamp: "2025-01-01T00:00:01Z".to_string(),
                category: "user_memory".to_string(),
                note: long_note_2.to_string(),
                tags: vec!["b".to_string()],
                source: Some("session:s1".to_string()),
                priority: Some(150),
                owner_pid: None,
                owner_pgid: None,
                image_path: None,
                model: None,
            },
        ];
        let mut buf = String::new();
        for entry in &seed {
            buf.push_str(&serde_json::to_string(entry).unwrap());
            buf.push('\n');
        }
        std::fs::write(&path, buf).unwrap();

        // Source IDs alone cause the merged entry to replace the originals.
        let report = execute_consolidation(&serde_json::json!({
            "save_entries": [{
                "content": "合并后的简短摘要",
                "category": "user_memory",
                "tags": ["consolidated"],
                "priority": 150,
                "source_ids": ["mem_src_1", "mem_src_2"]
            }]
        }))
        .unwrap();

        assert!(report.contains("Deleted: 2 entries"));
        assert!(report.contains("Saved: 1 new entries"));
        assert!(
            report.contains(
                "Appended note text from 2 source entries (surrounding whitespace trimmed)"
            )
        );

        let entries: Vec<AgentMemoryEntry> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .filter_map(|line| serde_json::from_str::<AgentMemoryEntry>(line.trim()).ok())
            .collect();
        assert_eq!(entries.len(), 1);
        // The merged note includes the source text, not just the summary.
        assert!(entries[0].note.contains(long_note_1.as_str()));
        assert!(entries[0].note.contains(long_note_2));
        assert!(entries[0].note.contains("--- 原文保留（合并来源）---"));
        assert!(entries[0].note.starts_with("合并后的简短摘要"));
        // Provenance: each preserved source keeps its id/category/timestamp,
        // plus source/model when the source row carries them.
        assert!(entries[0].note.contains(
            "[id: mem_src_1 | category: user_memory | timestamp: 2025-01-01T00:00:00Z | source: cli_note | model: seed-model-1]"
        ));
        assert!(entries[0].note.contains(
            "[id: mem_src_2 | category: user_memory | timestamp: 2025-01-01T00:00:01Z | source: session:s1]"
        ));
        // Absent optional provenance stays absent: mem_src_2 carries no model,
        // so its header line must not grow a model segment.
        let src2_header = entries[0]
            .note
            .lines()
            .find(|line| line.contains("id: mem_src_2"))
            .unwrap();
        assert!(!src2_header.contains("model:"));

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }

    #[test]
    fn test_execute_consolidation_skips_protected_and_distilled_entries() {
        use crate::ai::knowledge::distilled::{
            DISTILLED_SCHEMA, DistilledEvidence, DistilledMetadata, digest, entry_content_digest,
        };
        let _guard = env_lock_guard();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rt_knowledge_consolidate_protected_{ts}.jsonl"));
        unsafe {
            std::env::set_var("RUST_TOOLS_MEMORY_FILE", &path);
        }

        let mut priority_protected = test_entry("user_memory", "keep protected priority");
        priority_protected.id = Some("mem_priority".to_string());
        priority_protected.priority = Some(200);
        let mut distilled = test_entry("project_memory", "verified decision");
        distilled.id = Some("mem_distilled".to_string());
        distilled.priority = Some(150);
        distilled.distilled = Some(DistilledMetadata {
            schema: DISTILLED_SCHEMA,
            scope: "/project".to_string(),
            revision: 1,
            topic_key: "build".to_string(),
            verified: true,
            content_digest: entry_content_digest(&distilled),
            evidence: vec![DistilledEvidence {
                source_digest: digest("source-1"),
                message_id: "message-1".to_string(),
                role: "user".to_string(),
                quote: "verified decision".to_string(),
                text_digest: digest("verified decision"),
            }],
            source_digests: vec![digest("source-1")],
            previous_revisions: Vec::new(),
        });
        let mut ordinary = test_entry("user_memory", "obsolete note");
        ordinary.id = Some("mem_plain".to_string());
        write_entries(&path, &[priority_protected, distilled, ordinary]);

        let report = execute_consolidation(&serde_json::json!({
            "delete_ids": ["mem_priority", "mem_distilled", "mem_plain"],
            "save_entries": [{
                "content": "merged summary",
                "category": "user_memory",
                "source_ids": ["mem_distilled"]
            }]
        }))
        .unwrap();

        assert!(report.contains("Skipped protected entries"));
        assert!(report.contains("mem_priority"));
        assert!(report.contains("mem_distilled"));
        assert!(report.contains("Deleted: 1 entries"));

        let entries = read_entries(&path);
        let ids: Vec<&str> = entries
            .iter()
            .filter_map(|entry| entry.id.as_deref())
            .collect();
        assert!(ids.contains(&"mem_priority"));
        assert!(ids.contains(&"mem_distilled"));
        assert!(!ids.contains(&"mem_plain"));
        let saved = entries
            .iter()
            .find(|entry| entry.note == "merged summary")
            .unwrap();
        assert!(!saved.note.contains("verified decision"));

        cleanup_memory_artifacts(&path);
        unsafe {
            std::env::remove_var("RUST_TOOLS_MEMORY_FILE");
        }
    }
}
