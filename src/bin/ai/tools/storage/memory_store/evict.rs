use super::*;
use crate::ai::tools::service::memory::{
    execute_memory_dedup, execute_memory_gc, is_retention_protected, normalized_memory_id,
};
use crate::commonw::configw;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::json;
use std::fs;
use std::time::{Duration, SystemTime};

/// Memo recovery keeps the newest distinct revisions per normalized ID.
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
        struct RecoveryRow {
            timestamp: String,
            line: String,
            current_index: Option<usize>,
            distinct: bool,
        }

        fn dedup_key(entry: &mut AgentMemoryEntry) -> Result<String, String> {
            if entry.category == "memo" {
                entry.id = normalized_memory_id(entry.id.as_deref()).map(str::to_owned);
            }
            serde_json::to_string(entry)
                .map_err(|err| format!("Failed to serialize protected memory: {err}"))
        }

        let current = match fs::read_to_string(&self.path) {
            Ok(content) => content,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(err) => return Err(format!("Failed to read current memory: {err}")),
        };
        let mut seen = FxHashSet::default();
        let mut current_memos: FxHashMap<String, Vec<RecoveryRow>> = FxHashMap::default();
        // Canonical IDs already claimed by a current row. Non-memo protected
        // entries must not restore an archived revision alongside one of these.
        let mut occupied_ids: FxHashSet<String> = FxHashSet::default();
        for (index, line) in current.split_inclusive('\n').enumerate() {
            let Ok(mut entry) = serde_json::from_str::<AgentMemoryEntry>(line.trim()) else {
                continue;
            };
            if let Some(id) = normalized_memory_id(entry.id.as_deref()) {
                occupied_ids.insert(id.to_string());
            }
            if !is_retention_protected(&entry) {
                continue;
            }
            let distinct = seen.insert(dedup_key(&mut entry)?);
            if entry.category == "memo"
                && let Some(id) = normalized_memory_id(entry.id.as_deref())
            {
                current_memos
                    .entry(id.to_owned())
                    .or_default()
                    .push(RecoveryRow {
                        timestamp: entry.timestamp,
                        line: String::new(),
                        current_index: Some(index),
                        distinct,
                    });
            }
        }

        let mut archived_memos: FxHashMap<String, Vec<RecoveryRow>> = FxHashMap::default();
        let mut other = Vec::new();
        for path in expired {
            let content = fs::read_to_string(path)
                .map_err(|err| format!("Failed to read archive {}: {err}", path.display()))?;
            for line in content.lines() {
                let Ok(mut entry) = serde_json::from_str::<AgentMemoryEntry>(line.trim()) else {
                    continue;
                };
                if !is_retention_protected(&entry) {
                    continue;
                }
                let key = dedup_key(&mut entry)?;
                let canonical_id = normalized_memory_id(entry.id.as_deref()).map(str::to_string);
                let memo_rows = if entry.category == "memo" {
                    canonical_id
                        .as_ref()
                        .map(|id| archived_memos.entry(id.clone()).or_default())
                } else {
                    None
                };
                if !seen.insert(key) {
                    continue;
                }
                let row = RecoveryRow {
                    timestamp: entry.timestamp,
                    line: line.to_owned(),
                    current_index: None,
                    distinct: true,
                };
                if let Some(rows) = memo_rows {
                    rows.push(row);
                } else {
                    other.push((canonical_id, row));
                }
            }
        }

        other.sort_by(|first, second| first.1.timestamp.cmp(&second.1.timestamp));
        let mut retained: Vec<_> = other
            .into_iter()
            .rev()
            .filter_map(|(id, row)| id.is_none_or(|id| occupied_ids.insert(id)).then_some(row))
            .collect();
        let mut replaced = FxHashSet::default();
        for (id, mut rows) in archived_memos {
            rows.extend(current_memos.remove(&id).into_iter().flatten());
            rows.retain(|row| {
                if !row.distinct
                    && let Some(index) = row.current_index
                {
                    replaced.insert(index);
                }
                row.distinct
            });
            rows.sort_by_cached_key(|row| {
                let time = chrono::DateTime::parse_from_rfc3339(&row.timestamp).ok();
                let fallback = time.is_none().then(|| row.timestamp.clone());
                (time, fallback, row.current_index)
            });
            for (rank, row) in rows.into_iter().rev().enumerate() {
                match (rank < MAX_MEMO_REVISIONS_PER_ID, row.current_index) {
                    (true, None) => retained.push(row),
                    (false, Some(index)) => {
                        replaced.insert(index);
                    }
                    _ => {}
                }
            }
        }
        if !retained.is_empty() || !replaced.is_empty() {
            retained.sort_by(|first, second| {
                first
                    .timestamp
                    .cmp(&second.timestamp)
                    .then_with(|| first.line.cmp(&second.line))
            });
            let mut output = String::new();
            for row in retained {
                output.push_str(&row.line);
                output.push('\n');
            }
            for (index, line) in current.split_inclusive('\n').enumerate() {
                if !replaced.contains(&index) {
                    output.push_str(line);
                }
            }
            atomic_write_file(&self.path, output.as_bytes())
                .map_err(|err| format!("Failed to restore archived memory rows: {err}"))?;
            rebuild_index_for_path(&self.path);
        }
        Ok(())
    }
}
