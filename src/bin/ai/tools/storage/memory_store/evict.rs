use super::*;
use crate::ai::tools::service::memory::{
    execute_memory_dedup, execute_memory_gc, is_retention_protected, normalized_memory_id,
};
use crate::commonw::configw;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::json;
use std::fs;
use std::time::{Duration, SystemTime};

/// Restored memo rows never grow a normalized ID past the current revision plus
/// one archived revision. Searches and edits already collapse duplicate IDs to
/// the newest revision, so keeping older copies only re-inflates the file.
const MAX_MEMO_REVISIONS_PER_ID: usize = 2;

impl MemoryStore {
    pub(crate) fn rotate_if_exceeds(&self, max_bytes: u64) -> Result<bool, String> {
        let path = self.path();
        self.with_lock(|| {
            let meta = match fs::metadata(path) {
                Ok(m) => m,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                Err(err) => return Err(format!("Failed to stat memory file: {err}")),
            };
            if meta.len() <= max_bytes {
                return Ok(false);
            }

            let content = fs::read_to_string(path)
                .map_err(|e| format!("Failed to read memory file before rotate: {}", e))?;
            let mut head = String::new();
            let mut preserved_total = 0usize;
            let mut archived_total = 0usize;
            let mut evictable_bytes = 0u64;
            for line in content.split_inclusive('\n') {
                if let Ok(entry) = serde_json::from_str::<AgentMemoryEntry>(line.trim()) {
                    archived_total += 1;
                    if is_retention_protected(&entry) {
                        head.push_str(line);
                        preserved_total += 1;
                    } else {
                        evictable_bytes += line.len() as u64;
                    }
                }
            }
            // Once the protected rows fill the live budget, give evictable rows
            // their own budget so each small append does not rotate the same memos.
            if evictable_bytes == 0
                || (head.len() as u64 >= max_bytes && evictable_bytes <= max_bytes)
            {
                return Ok(false);
            }

            // Link the complete snapshot before replacing the main file so a failed
            // replacement leaves the current rows intact. A collision cannot overwrite an archive.
            let timestamp = chrono::Local::now().format("%Y%m%d%H%M%S%9f");
            let mut archive = path.as_os_str().to_os_string();
            archive.push(format!(".{timestamp}"));
            let archive = PathBuf::from(archive);
            fs::hard_link(path, &archive)
                .map_err(|err| format!("Failed to archive memory file: {err}"))?;
            if let Err(err) = atomic_write_file(path, head.as_bytes()) {
                let _ = fs::remove_file(&archive);
                return Err(format!(
                    "Failed to replace memory file after rotation: {err}"
                ));
            }

            trace_memory_event(
                "memory.rotate",
                "memory file rotated; permanent entries preserved in head",
                &[
                    ("path", path.display().to_string()),
                    ("archive", archive.display().to_string()),
                    ("archived_total", archived_total.to_string()),
                    ("preserved_permanent", preserved_total.to_string()),
                    ("max_bytes", max_bytes.to_string()),
                    ("file_size", meta.len().to_string()),
                ],
            );
            // Rotation moves the vast majority of entries to the archive, leaving the index content badly stale.
            // Trigger a rebuild directly here — the main file now holds only permanent entries, so the rebuild is cheap.
            if let Some(idx) = memory_index_for(path) {
                let _ = idx.rebuild_from_source();
            }
            Ok(true)
        })
    }

    pub(crate) fn maintain_after_append(&self) {
        let cfg = configw::get_all_config();
        let max_bytes = cfg
            .get_opt("ai.memory.auto_rotate.max_bytes")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(8 * 1024 * 1024);
        let gc_days = cfg
            .get_opt("ai.memory.auto_gc.days")
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(30);
        let min_keep = cfg
            .get_opt("ai.memory.auto_gc.min_keep")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(200);
        let prob = cfg
            .get_opt("ai.memory.auto_maintain.probability")
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.05);
        let max_entries = cfg
            .get_opt("ai.memory.quota.max_entries")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(10000);
        let rotated = self.rotate_if_exceeds(max_bytes).unwrap_or(false);
        let _ = if rotated {
            self.cleanup_archives_auto()
        } else {
            Ok(())
        };
        let _ = self.enforce_max_entries(max_entries, min_keep);
        let roll = rand::random::<f64>();
        if roll < prob {
            let _ = execute_memory_dedup(&json!({}));
            let _ = execute_memory_gc(&json!({ "max_days": gc_days, "min_keep": min_keep }));
            let _ = self.cleanup_archives_auto();
        }
    }

    pub(super) fn enforce_max_entries(
        &self,
        max_entries: usize,
        min_keep: usize,
    ) -> Result<(), String> {
        self.with_lock(|| {
            let content = std::fs::read_to_string(&self.path)
                .map_err(|e| format!("Failed to read memory file: {}", e))?;

            let mut entries: Vec<AgentMemoryEntry> = content
                .lines()
                .filter_map(|line| {
                    let line = line.trim();
                    if line.is_empty() {
                        return None;
                    }
                    serde_json::from_str::<AgentMemoryEntry>(line).ok()
                })
                .collect();

            let original_total = entries.len();
            if original_total <= max_entries {
                return Ok(());
            }

            // Sort key: retention-protected entries (memos, safety/preference/coding_guideline/
            // project_memory/...) always last; the rest by ascending priority then ascending ts.
            // Deletion then cuts the lowest-priority, oldest entries from the front.
            entries.sort_by(|a, b| {
                let perm_a = crate::ai::tools::service::memory::is_retention_protected(a);
                let perm_b = crate::ai::tools::service::memory::is_retention_protected(b);
                if perm_a && !perm_b {
                    return std::cmp::Ordering::Greater;
                }
                if perm_b && !perm_a {
                    return std::cmp::Ordering::Less;
                }
                let pa = a.priority.unwrap_or(100);
                let pb = b.priority.unwrap_or(100);
                pa.cmp(&pb).then_with(|| a.timestamp.cmp(&b.timestamp))
            });

            // Deleting leaves the next entry at i; advance i only when preserving a permanent entry.
            // Stop once the entry quota is met.
            let target = max_entries.saturating_sub(min_keep);
            let mut removed = 0usize;
            let mut skipped_permanent = 0usize;
            let mut i = 0usize;
            while i < entries.len() && entries.len() > max_entries {
                if crate::ai::tools::service::memory::is_retention_protected(&entries[i]) {
                    // Retention-protected entries are always skipped and must not be removed.
                    skipped_permanent += 1;
                    i += 1;
                    continue;
                }
                entries.remove(i);
                removed += 1;
                if target > 0 && removed >= target && entries.len() <= max_entries {
                    break;
                }
            }

            // Replace the main file atomically so readers do not see a partial quota rewrite.
            Self::write_all_entries(&self.path, &entries)?;

            // Rebuild the index after the rewrite; a rebuild failure does not fail quota enforcement.
            if let Some(idx) = memory_index_for(&self.path) {
                let _ = idx.rebuild_from_source();
            }

            trace_memory_event(
                "memory.enforce_max_entries",
                "memory quota enforced",
                &[
                    ("path", self.path.display().to_string()),
                    ("before", original_total.to_string()),
                    ("after", entries.len().to_string()),
                    ("removed", removed.to_string()),
                    ("skipped_permanent", skipped_permanent.to_string()),
                    ("max_entries", max_entries.to_string()),
                    ("min_keep", min_keep.to_string()),
                ],
            );
            Ok(())
        })
    }

    /// Delete an entry by id (returns the deleted entry)
    pub(crate) fn delete_by_id(&self, id: &str) -> Result<Option<AgentMemoryEntry>, String> {
        let id = normalized_memory_id(Some(id));
        self.with_lock(|| {
            let Some(id) = id else {
                return Ok(None);
            };
            let content = std::fs::read_to_string(&self.path)
                .map_err(|e| format!("Failed to read memory file: {}", e))?;

            let mut deleted_entry: Option<AgentMemoryEntry> = None;

            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Ok(entry) = serde_json::from_str::<AgentMemoryEntry>(line) {
                    if normalized_memory_id(entry.id.as_deref()) == Some(id) {
                        if deleted_entry
                            .as_ref()
                            .is_none_or(|old| old.timestamp <= entry.timestamp)
                        {
                            deleted_entry = Some(entry);
                        }
                        continue;
                    }
                }
            }

            let Some(deleted_entry) = deleted_entry else {
                return Ok(None);
            };
            self.delete_memo_revisions_while_locked(&deleted_entry)?;
            Ok(Some(deleted_entry))
        })
    }

    fn cleanup_archives_auto(&self) -> Result<(), String> {
        let cfg = configw::get_all_config();
        let retain_days = cfg
            .get_opt("ai.memory.archives.retain_days")
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(60);
        let keep_last = cfg
            .get_opt("ai.memory.archives.keep_last")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(10);
        let max_total = cfg
            .get_opt("ai.memory.archives.max_bytes")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(64 * 1024 * 1024);
        self.cleanup_archives(retain_days, keep_last, max_total)
    }

    pub(crate) fn cleanup_archives(
        &self,
        retain_days: i64,
        keep_last: usize,
        max_total_bytes: u64,
    ) -> Result<(), String> {
        self.with_lock(|| {
            let archives = self.collect_archive_files(false)?;
            let sizes = archives
                .iter()
                .map(|(path, _)| {
                    fs::metadata(path)
                        .map(|meta| meta.len())
                        .map_err(|err| format!("Failed to stat archive {}: {err}", path.display()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let archive_count = archives.len();
            let mut total: u64 = sizes.iter().sum();
            let cutoff = (retain_days > 0).then(|| {
                let seconds = (retain_days as u64).saturating_mul(86_400);
                SystemTime::now()
                    .checked_sub(Duration::from_secs(seconds))
                    .unwrap_or(SystemTime::UNIX_EPOCH)
            });

            let mut expired = Vec::new();
            for (index, ((path, modified), size)) in archives.into_iter().zip(sizes).enumerate() {
                if !cutoff.is_some_and(|cutoff| modified < cutoff)
                    && archive_count - index <= keep_last
                    && total <= max_total_bytes
                {
                    break;
                }
                total -= size;
                expired.push(path);
            }
            if !expired.is_empty() {
                self.recover_archived_protected_rows(&expired)?;
                for path in expired {
                    fs::remove_file(&path).map_err(|err| {
                        format!("Failed to remove expired archive {}: {err}", path.display())
                    })?;
                }
            }
            Ok(())
        })
    }

    /// Restore retention-protected history before removing its rolling archives.
    /// Exact copies are skipped, so an interrupted cleanup can retry without
    /// duplicating rows. Memo revisions with the same normalized ID are capped,
    /// while other retention-protected entries with a canonical ID restore at
    /// most the newest archived revision and never duplicate an ID already
    /// present in the current file.
    fn recover_archived_protected_rows(&self, expired: &[PathBuf]) -> Result<(), String> {
        let current = match fs::read_to_string(&self.path) {
            Ok(content) => content,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(err) => return Err(format!("Failed to read current memory: {err}")),
        };
        let mut seen = FxHashSet::default();
        let mut current_memo_revisions: FxHashMap<String, usize> = FxHashMap::default();
        // Canonical IDs already claimed by a current row. Non-memo protected
        // entries must not restore an archived revision alongside one of these.
        let mut occupied_ids: FxHashSet<String> = FxHashSet::default();
        for line in current.lines() {
            let Ok(entry) = serde_json::from_str::<AgentMemoryEntry>(line.trim()) else {
                continue;
            };
            if let Some(id) = normalized_memory_id(entry.id.as_deref()) {
                occupied_ids.insert(id.to_string());
            }
            if !is_retention_protected(&entry) {
                continue;
            }
            let key = serde_json::to_string(&entry)
                .map_err(|err| format!("Failed to serialize current memory: {err}"))?;
            seen.insert(key);
            if entry.category == "memo"
                && let Some(id) = normalized_memory_id(entry.id.as_deref())
            {
                *current_memo_revisions.entry(id.to_string()).or_insert(0) += 1;
            }
        }

        struct RecoveredRow {
            timestamp: String,
            line: String,
            memo_id: Option<String>,
            unique_id: Option<String>,
        }

        let mut recovered = Vec::new();
        for path in expired {
            let content = fs::read_to_string(path)
                .map_err(|err| format!("Failed to read archive {}: {err}", path.display()))?;
            for line in content.lines() {
                let Ok(entry) = serde_json::from_str::<AgentMemoryEntry>(line.trim()) else {
                    continue;
                };
                if !is_retention_protected(&entry) {
                    continue;
                }
                let key = serde_json::to_string(&entry)
                    .map_err(|err| format!("Failed to serialize archived memory: {err}"))?;
                if !seen.insert(key) {
                    continue;
                }
                let canonical_id = normalized_memory_id(entry.id.as_deref()).map(str::to_string);
                let (memo_id, unique_id) = if entry.category == "memo" {
                    (canonical_id, None)
                } else {
                    (None, canonical_id)
                };
                recovered.push(RecoveredRow {
                    timestamp: entry.timestamp,
                    line: line.to_string(),
                    memo_id,
                    unique_id,
                });
            }
        }
        if !recovered.is_empty() {
            // Prepend recovered rows to preserve the append order of the current file.
            recovered.sort_by(|a, b| a.timestamp.cmp(&b.timestamp));
            let mut retained = Vec::with_capacity(recovered.len());
            let mut remaining_revisions: FxHashMap<String, usize> = FxHashMap::default();
            for row in recovered.into_iter().rev() {
                if let Some(id) = &row.memo_id {
                    let remaining = remaining_revisions.entry(id.clone()).or_insert_with(|| {
                        MAX_MEMO_REVISIONS_PER_ID
                            .saturating_sub(current_memo_revisions.get(id).copied().unwrap_or(0))
                    });
                    if *remaining == 0 {
                        continue;
                    }
                    *remaining -= 1;
                } else if let Some(id) = &row.unique_id
                    && !occupied_ids.insert(id.clone())
                {
                    continue;
                }
                retained.push(row);
            }
            retained.reverse();
            let mut output = String::new();
            for row in retained {
                output.push_str(&row.line);
                output.push('\n');
            }
            output.push_str(&current);
            atomic_write_file(&self.path, output.as_bytes())
                .map_err(|err| format!("Failed to restore archived memory rows: {err}"))?;
            rebuild_index_for_path(&self.path);
        }
        Ok(())
    }
}
