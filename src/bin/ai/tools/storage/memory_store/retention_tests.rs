use super::*;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("rt_mem_retention_{tag}_{nanos}.jsonl"))
}

fn entry(category: &str, note: &str, ts: &str, priority: u8) -> AgentMemoryEntry {
    AgentMemoryEntry {
        distilled: None,
        id: None,
        timestamp: ts.to_string(),
        category: category.to_string(),
        note: note.to_string(),
        tags: vec![],
        source: None,
        priority: Some(priority),
        owner_pid: None,
        owner_pgid: None,
        image_path: None,
        model: None,
    }
}

fn entry_with_id(id: &str, category: &str, note: &str, ts: &str, priority: u8) -> AgentMemoryEntry {
    let mut entry = entry(category, note, ts, priority);
    entry.id = Some(id.to_string());
    entry
}

fn write_lines(path: &Path, entries: &[AgentMemoryEntry]) {
    let mut buf = String::new();
    for e in entries {
        buf.push_str(&serde_json::to_string(e).unwrap());
        buf.push('\n');
    }
    std::fs::write(path, buf).unwrap();
}

fn read_entries(path: &Path) -> Vec<AgentMemoryEntry> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<AgentMemoryEntry>(l.trim()).ok())
        .collect()
}

/// Low-value pruning removes every matching ID while keeping entries that fail
/// the age or priority filters.
#[test]
fn prune_low_value_removes_matching_ids_in_one_pass() {
    let path = unique_path("prune_batch");
    let mut all = Vec::new();
    // Old low-priority entries: must be pruned.
    for i in 0..3 {
        all.push(entry_with_id(
            &format!("old-{i}"),
            "tool_stat",
            &format!("old-{i}"),
            "2025-01-01T00:00:00Z",
            50,
        ));
    }
    // Old but permanent: must survive regardless of age.
    all.push(entry_with_id(
        "perm",
        "safety_rules",
        "keep",
        "2025-01-01T00:00:00Z",
        255,
    ));
    // Low priority but too recent: must survive.
    all.push(entry_with_id(
        "fresh",
        "tool_stat",
        "fresh",
        "2099-01-01T00:00:00Z",
        50,
    ));
    write_lines(&path, &all);

    let store = MemoryStore::for_tests_with_path(path.clone());
    // Old tool_stat entries fall below the score threshold; priority >= 200
    // and the recent timestamp keep the two survivors out of the removal set.
    let removed = store.prune_low_value_memories(0.2, 365).unwrap();
    assert_eq!(removed, 3);

    let kept = read_entries(&path);
    assert_eq!(kept.len(), 2);
    assert!(kept.iter().any(|e| e.id.as_deref() == Some("perm")));
    assert!(kept.iter().any(|e| e.id.as_deref() == Some("fresh")));
    assert!(
        kept.iter()
            .all(|e| !e.id.as_deref().unwrap_or("").starts_with("old-"))
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn enforce_max_entries_keeps_all_permanent_entries() {
    let path = unique_path("enforce_perm");
    let mut all = Vec::new();
    // Ordinary entries provide enough removable rows to exceed the quota.
    for i in 0..100 {
        all.push(entry(
            "tool_stat",
            &format!("note-{i}"),
            &format!("2025-01-01T00:00:{:02}Z", i % 60),
            50,
        ));
    }
    // 5 permanent entries (safety_rules)
    for i in 0..5 {
        all.push(entry(
            "safety_rules",
            &format!("perm-{i}"),
            &format!("2025-02-01T00:00:{:02}Z", i),
            255,
        ));
    }
    write_lines(&path, &all);

    let store = MemoryStore::for_tests_with_path(path.clone());
    store.enforce_max_entries(50, 10).unwrap();

    let kept = read_entries(&path);
    assert!(
        kept.len() <= 50,
        "expected <=50 entries, got {}",
        kept.len()
    );
    let perm_kept = kept.iter().filter(|e| e.priority == Some(255)).count();
    assert_eq!(perm_kept, 5, "all permanent entries must survive");

    let _ = std::fs::remove_file(&path);
}

/// Rotation retains permanent entries in the main file and archives the complete source.
#[test]
fn rotate_preserves_permanent_entries_in_main_file() {
    let path = unique_path("rotate_perm");
    let mut all = Vec::new();
    // Inflate the file to a few KB with a large enough note
    let big = "x".repeat(2048);
    for i in 0..20 {
        all.push(entry(
            "tool_cache",
            &format!("{}-{}", big, i),
            &format!("2025-01-01T00:00:{:02}Z", i),
            80,
        ));
    }
    all.push(entry(
        "safety_rules",
        "do not run rm -rf /",
        "2025-02-02T00:00:00Z",
        255,
    ));
    all.push(entry(
        "self_note",
        "always read before edit",
        "2025-02-02T00:00:01Z",
        255,
    ));
    write_lines(&path, &all);

    let store = MemoryStore::for_tests_with_path(path.clone());
    // Threshold deliberately smaller than the current size to force a rotate
    let rotated = store.rotate_if_exceeds(1024).unwrap();
    assert!(rotated, "expected rotate to happen");

    // Main file keeps only permanent entries
    let head = read_entries(&path);
    assert_eq!(head.len(), 2);
    assert!(head.iter().all(|e| e.priority == Some(255)));

    // Archive file exists and contains all original entries
    let parent = path.parent().unwrap();
    let archives: Vec<_> = std::fs::read_dir(parent)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let head_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.starts_with(head_name) && p != &path
        })
        .collect();
    assert_eq!(archives.len(), 1, "expected exactly one archive");
    let archived = read_entries(&archives[0]);
    assert_eq!(archived.len(), all.len());

    let _ = std::fs::remove_file(&path);
    for a in archives {
        let _ = std::fs::remove_file(a);
    }
}

/// Explicit archive retrieval scans every rotated archive and legacy migration backup,
/// bypassing configured recent-archive limits so older memos remain retrievable.
#[test]
fn entries_by_category_include_archives_scans_all_archives() {
    let path = unique_path("memo_arch_scan");
    let parent = path.parent().unwrap();
    std::fs::create_dir_all(parent).unwrap();
    let base = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap()
        .to_string();
    let legacy_base = path
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap()
        .to_string();

    // Main file: 1 memo
    write_lines(
        &path,
        &[entry("memo", "main memo", "2026-07-16T00:00:00Z", 100)],
    );

    // Create 5 archive files (beyond the default keep_last_archives=3 window).
    // Put "二次分析" in the oldest archive, simulating a user record moved out by rotation.
    let archive_notes = [
        "oldest: 二次分析问题排查",
        "archive2 memo",
        "archive3 memo",
        "archive4 memo",
        "archive5 memo",
    ];
    let mut archive_paths = Vec::new();
    for (i, note) in archive_notes.iter().enumerate() {
        let ap = parent.join(format!("{base}.2026070{}170000", i + 1));
        write_lines(&ap, &[entry("memo", note, "2026-07-01T00:00:00Z", 100)]);
        // Set increasing mtimes so ordering is deterministic (oldest -> newest)
        let times = std::fs::FileTimes::new();
        let _ = times
            .set_modified(UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000 + i as u64));
        std::fs::File::open(&ap).unwrap().set_times(times).unwrap();
        archive_paths.push(ap);
    }

    // Older versions left pre-migration data in this naming format; it is not an ordinary rotation archive.
    let legacy_path = parent.join(format!(
        "{legacy_base}.legacy-migrate-20260701180745.jsonl.bak"
    ));
    write_lines(
        &legacy_path,
        &[entry(
            "memo",
            "legacy: 二次分析问题排查 mysql",
            "2026-06-30T00:00:00Z",
            100,
        )],
    );

    let store = MemoryStore::for_tests_with_path(path.clone());
    let memos = store.entries_by_category("memo", 100_000, true).unwrap();

    // Main file 1 + normal archives 5 + legacy migration backup 1 = 7 entries.
    assert_eq!(
        memos.len(),
        7,
        "include_archives=true 必须扫描全部归档及旧迁移备份，不应被 keep_last 截断"
    );
    assert!(
        memos.iter().any(|m| m.note.contains("二次分析")),
        "最旧归档和旧迁移备份中的 memo 都必须可检索"
    );

    let _ = std::fs::remove_file(&path);
    for p in archive_paths {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_file(legacy_path);
}

#[test]
fn category_search_resolves_normalized_ids_before_category_and_limit() {
    let dir = unique_path("category_identity").with_extension("");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("agent_memory.jsonl");
    let archive = dir.join("agent_memory.jsonl.20260101000000");
    write_lines(
        &archive,
        &[
            entry_with_id(" recat ", "memo", "old memo", "2026-01-01T00:00:00Z", 150),
            entry_with_id("topic", "memo", "old topic", "2026-01-01T00:00:00Z", 150),
        ],
    );
    let latest = entry_with_id(
        " topic ",
        "memo",
        "latest topic",
        "2026-03-01T00:00:00Z",
        150,
    );
    let blank_a = entry_with_id(" ", "memo", "anonymous a", "2026-02-01T00:00:00Z", 150);
    let blank_b = entry_with_id("\t", "memo", "anonymous b", "2026-02-02T00:00:00Z", 150);
    write_lines(
        &path,
        &[
            entry_with_id(
                "recat",
                "memo",
                "recovered memo",
                "2026-01-02T00:00:00Z",
                150,
            ),
            entry_with_id(
                "\trecat\n",
                "user_memory",
                "recategorized",
                "2026-03-02T00:00:00Z",
                150,
            ),
            blank_a.clone(),
            blank_b.clone(),
            latest.clone(),
            entry_with_id(
                "topic",
                "memo",
                "late recovered old topic",
                "2026-01-03T00:00:00Z",
                150,
            ),
        ],
    );
    let store = MemoryStore::for_tests_with_path(path);
    assert_eq!(
        store.entries_by_category("memo", 3, true).unwrap(),
        vec![latest.clone(), blank_b.clone(), blank_a.clone()]
    );
    assert_eq!(
        store.entries_by_category_current_file("memo", 3).unwrap(),
        vec![latest.clone(), blank_b.clone(), blank_a.clone()]
    );
    assert_eq!(
        store.entries_by_category("memo", 1, true).unwrap(),
        vec![latest]
    );
    assert!(
        store
            .entries_by_category("memo", 0, true)
            .unwrap()
            .is_empty()
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn entries_by_category_current_file_ignores_global_archive_search() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let cfg_path = unique_path("current_only_config");
    std::fs::write(
        &cfg_path,
        "ai.memory.search_archives.enable = true\nai.memory.search_archives.keep_last = 10\n",
    )
    .unwrap();
    let old_cfg = std::env::var_os("CONFIGW_PATH");
    unsafe { std::env::set_var("CONFIGW_PATH", &cfg_path) };
    crate::commonw::configw::refresh();

    let path = unique_path("current_only");
    let parent = path.parent().unwrap();
    std::fs::create_dir_all(parent).unwrap();
    let base = path.file_name().and_then(|n| n.to_str()).unwrap();
    let archive_path = parent.join(format!("{base}.20260729120000"));

    write_lines(
        &path,
        &[entry("memo", "main memo", "2026-07-29T00:00:00Z", 100)],
    );
    write_lines(
        &archive_path,
        &[entry("memo", "archive memo", "2026-07-28T00:00:00Z", 100)],
    );

    let store = MemoryStore::for_tests_with_path(path.clone());
    let configured_scan = store.entries_by_category("memo", 10, false).unwrap();
    let current_only = store.entries_by_category_current_file("memo", 10).unwrap();

    match old_cfg {
        Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
        None => unsafe { std::env::remove_var("CONFIGW_PATH") },
    }
    crate::commonw::configw::refresh();

    let _ = std::fs::remove_file(cfg_path);
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(archive_path);

    assert_eq!(configured_scan.len(), 2);
    assert_eq!(current_only.len(), 1);
    assert_eq!(current_only[0].note, "main memo");
}

#[test]
fn retention_maintenance_keeps_memo_entries() {
    let path = unique_path("memo_retention");
    let mut all = Vec::new();
    let big = "x".repeat(2048);
    for i in 0..10 {
        all.push(entry(
            "tool_cache",
            &format!("{big}-{i}"),
            &format!("2025-01-01T00:00:{i:02}Z"),
            80,
        ));
    }
    all.push(entry_with_id(
        "memo_1",
        "memo",
        "很久以前但仍重要的交接信息",
        "2024-01-01T00:00:00Z",
        150,
    ));
    all.push(entry_with_id(
        "memo_2",
        "memo",
        "第二条历史笔记",
        "2024-01-02T00:00:00Z",
        150,
    ));
    for i in 0..30 {
        all.push(entry_with_id(
            &format!("tool_{i}"),
            "tool_stat",
            &format!("note-{i}"),
            "2024-01-03T00:00:00Z",
            50,
        ));
    }
    write_lines(&path, &all);

    let store = MemoryStore::for_tests_with_path(path.clone());

    // Quota enforcement must never evict memos just to meet max_entries.
    store.enforce_max_entries(15, 5).unwrap();
    let after_quota = read_entries(&path);
    assert_eq!(
        after_quota.iter().filter(|e| e.category == "memo").count(),
        2
    );

    // Rotation keeps memos in the live file instead of moving them only to archives.
    store.rotate_if_exceeds(1024).unwrap();
    let after_rotate = read_entries(&path);
    assert_eq!(
        after_rotate.iter().filter(|e| e.category == "memo").count(),
        2
    );

    let _ = std::fs::remove_file(&path);
    let parent = path.parent().unwrap();
    if let Ok(entries) = std::fs::read_dir(parent) {
        let base = path.file_name().unwrap().to_string_lossy().to_string();
        for item in entries.flatten() {
            let name = item.file_name().to_string_lossy().to_string();
            if name.starts_with(&base) {
                let _ = std::fs::remove_file(item.path());
            }
        }
    }
}

fn distilled_entry(id: &str, category: &str, note: &str, ts: &str) -> AgentMemoryEntry {
    let mut entry = entry_with_id(id, category, note, ts, 150);
    let source_digest = "source-1".to_string();
    entry.distilled = Some(crate::ai::knowledge::distilled::DistilledMetadata {
        schema: crate::ai::knowledge::distilled::DISTILLED_SCHEMA,
        scope: "/tmp/project".to_string(),
        revision: 1,
        topic_key: format!("topic-{id}"),
        verified: true,
        content_digest: crate::ai::knowledge::distilled::entry_content_digest(&entry),
        evidence: vec![crate::ai::knowledge::distilled::DistilledEvidence {
            source_digest: source_digest.clone(),
            message_id: "message-1".to_string(),
            role: "user".to_string(),
            quote: "verified conclusion".to_string(),
            text_digest: "text-1".to_string(),
        }],
        source_digests: vec![source_digest],
        previous_revisions: Vec::new(),
    });
    entry
}

#[test]
fn retention_protects_verified_distilled_entries() {
    let path = unique_path("distilled_retention");
    let mut all = Vec::new();
    for i in 0..20 {
        all.push(entry(
            "tool_stat",
            &format!("disposable-{i}"),
            "2024-01-01T00:00:00Z",
            200,
        ));
    }
    let distilled = distilled_entry(
        "distilled-1",
        "decision_log",
        "verified semantic fact",
        "2024-01-01T00:00:00Z",
    );
    let mut inactive = entry_with_id(
        "distilled-inactive",
        "decision_log",
        "digest no longer matches",
        "2024-01-01T00:00:00Z",
        150,
    );
    inactive.distilled = distilled.distilled.clone();
    all.push(distilled.clone());
    all.push(inactive.clone());
    write_lines(&path, &all);

    assert!(crate::ai::tools::service::memory::is_retention_protected(
        &distilled
    ));
    assert!(!crate::ai::tools::service::memory::is_retention_protected(
        &inactive
    ));
    let store = MemoryStore::for_tests_with_path(path.clone());
    store.enforce_max_entries(5, 2).unwrap();
    let after_quota = read_entries(&path);
    assert_eq!(after_quota.len(), 5);
    assert!(
        after_quota
            .iter()
            .any(|e| e.id.as_deref() == Some("distilled-1"))
    );
    assert!(
        !after_quota
            .iter()
            .any(|e| e.id.as_deref() == Some("distilled-inactive"))
    );

    store.prune_low_value_memories(0.9, 1).unwrap();
    let after_prune = read_entries(&path);
    assert!(
        after_prune
            .iter()
            .any(|e| e.id.as_deref() == Some("distilled-1"))
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn archive_cleanup_enforces_limits_and_preserves_memo_revisions() {
    let dir = unique_path("memo_cleanup").with_extension("");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("memory.jsonl");
    let current = entry_with_id("memo", "memo", "current", "2026-07-29T00:00:00Z", 150);
    let old = entry_with_id("memo", "memo", "old revision", "2024-01-01T00:00:00Z", 150);
    let archive_only = entry("memo", "archive-only memo", "2024-01-02T00:00:00Z", 150);
    let size_limited = entry("memo", "memo in large archive", "2024-01-03T00:00:00Z", 150);
    let cache = entry("tool_cache", "disposable cache", "2024-01-04T00:00:00Z", 80);
    write_lines(&path, std::slice::from_ref(&current));

    let now = SystemTime::now();
    let write_archive = |suffix, age_secs, entries: &[AgentMemoryEntry]| {
        let archive = path.with_extension(format!("jsonl.{suffix}"));
        write_lines(&archive, entries);
        let mtime = now - std::time::Duration::from_secs(age_secs);
        let times = std::fs::FileTimes::new().set_modified(mtime);
        std::fs::File::open(&archive)
            .unwrap()
            .set_times(times)
            .unwrap();
        archive
    };
    let aged = write_archive(1, 86_400 * 3, &[archive_only.clone(), cache.clone()]);
    let over_count = write_archive(2, 300, &[old.clone(), archive_only.clone(), cache.clone()]);
    let over_size = write_archive(3, 200, &[size_limited.clone(), cache.clone()]);
    let newest = write_archive(4, 100, &[current.clone(), cache]);
    let cap = std::fs::metadata(&newest).unwrap().len();
    let store = MemoryStore::for_tests_with_path(path.clone());

    store.cleanup_archives(1, usize::MAX, u64::MAX).unwrap();
    assert!(!aged.exists());
    assert!(over_count.exists());
    store.cleanup_archives(0, 2, u64::MAX).unwrap();
    assert!(!over_count.exists());
    assert!(over_size.exists());
    store.cleanup_archives(0, usize::MAX, cap).unwrap();
    assert!(!over_size.exists());
    assert!(newest.exists());
    store.cleanup_archives(0, 0, 0).unwrap();
    assert!(!newest.exists());

    let mut retained = read_entries(&path);
    retained.sort_by(|a, b| a.timestamp.cmp(&b.timestamp));
    assert_eq!(retained, vec![old, archive_only, size_limited, current]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rotate_waits_for_evictable_bytes_when_protected_rows_fill_budget() {
    let dir = unique_path("rotate_protected").with_extension("");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("memory.jsonl");
    let memo = entry("memo", &"p".repeat(2048), "2026-01-01T00:00:00Z", 150);
    let cache = entry("tool_cache", "small", "2026-01-02T00:00:00Z", 80);
    let store = MemoryStore::for_tests_with_path(path.clone());

    write_lines(&path, std::slice::from_ref(&memo));
    assert!(!store.rotate_if_exceeds(1024).unwrap());
    write_lines(&path, &[memo.clone(), cache]);
    assert!(!store.rotate_if_exceeds(1024).unwrap());
    assert!(store.collect_archive_files(false).unwrap().is_empty());

    let cache = entry("tool_cache", &"c".repeat(2048), "2026-01-03T00:00:00Z", 80);
    write_lines(&path, &[memo.clone(), cache]);
    assert!(store.rotate_if_exceeds(1024).unwrap());
    assert!(!store.rotate_if_exceeds(1024).unwrap());
    assert_eq!(store.collect_archive_files(false).unwrap().len(), 1);
    assert_eq!(read_entries(&path), vec![memo]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn archive_cleanup_recovers_retention_protected_non_memo_rows() {
    let dir = unique_path("protected_cleanup").with_extension("");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("memory.jsonl");
    let current = entry_with_id(
        "cache-current",
        "tool_cache",
        "current cache",
        "2026-07-29T00:00:00Z",
        80,
    );
    let safety = entry_with_id(
        "safety-1",
        "safety_rules",
        "keep safety guidance",
        "2024-01-01T00:00:00Z",
        150,
    );
    let preference = entry_with_id(
        "pref-1",
        "preference",
        "keep user preference",
        "2024-01-02T00:00:00Z",
        150,
    );
    let project = entry_with_id(
        "project-1",
        "project_memory",
        "keep project memory",
        "2024-01-03T00:00:00Z",
        100,
    );
    let ordinary = entry_with_id(
        "old-cache",
        "tool_cache",
        "expired disposable cache",
        "2024-01-04T00:00:00Z",
        80,
    );
    write_lines(&path, std::slice::from_ref(&current));
    let first = path.with_extension("jsonl.1");
    let second = path.with_extension("jsonl.2");
    write_lines(
        &first,
        &[safety.clone(), ordinary.clone(), preference.clone()],
    );
    write_lines(&second, &[safety.clone(), project.clone()]);
    let store = MemoryStore::for_tests_with_path(path.clone());

    store.cleanup_archives(0, 0, 0).unwrap();

    assert!(!first.exists());
    assert!(!second.exists());
    assert_eq!(
        read_entries(&path),
        vec![safety, preference, project, current]
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn archive_cleanup_keeps_single_newest_distilled_revision_per_id() {
    let dir = unique_path("distilled_archive_dedup").with_extension("");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("memory.jsonl");
    let current = distilled_entry(
        "distilled-current",
        "decision_log",
        "current revision",
        "2026-07-29T00:00:00Z",
    );
    let stale = distilled_entry(
        "distilled-current",
        "decision_log",
        "stale revision",
        "2026-07-28T00:00:00Z",
    );
    let archived_old = distilled_entry(
        "distilled-archived",
        "decision_log",
        "older archived revision",
        "2024-01-01T00:00:00Z",
    );
    let archived_new = distilled_entry(
        "distilled-archived",
        "decision_log",
        "newer archived revision",
        "2024-01-02T00:00:00Z",
    );
    write_lines(&path, std::slice::from_ref(&current));
    let first = path.with_extension("jsonl.1");
    let second = path.with_extension("jsonl.2");
    write_lines(&first, &[stale, archived_old]);
    write_lines(&second, std::slice::from_ref(&archived_new));
    let store = MemoryStore::for_tests_with_path(path.clone());

    store.cleanup_archives(0, 0, 0).unwrap();

    let retained = read_entries(&path);
    let current_rows: Vec<_> = retained
        .iter()
        .filter(|entry| entry.id.as_deref() == Some("distilled-current"))
        .collect();
    assert_eq!(current_rows.len(), 1);
    assert_eq!(current_rows[0].note, "current revision");
    let archived_rows: Vec<_> = retained
        .iter()
        .filter(|entry| entry.id.as_deref() == Some("distilled-archived"))
        .collect();
    assert_eq!(archived_rows.len(), 1);
    assert_eq!(archived_rows[0].note, "newer archived revision");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn archive_cleanup_replaces_an_older_memo_revision_across_batches() {
    let dir = unique_path("memo_revision_across_batches").with_extension("");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("memory.jsonl");
    let latest = entry_with_id("memo-1", "memo", "current", "2026-01-03T00:00:00Z", 150);
    let middle = entry_with_id(" memo-1 ", "memo", "middle", "2026-01-02T00:00:00Z", 150);
    let oldest = entry_with_id("memo-1", "memo", "oldest", "2026-01-01T00:00:00Z", 150);
    write_lines(&path, std::slice::from_ref(&latest));
    let store = MemoryStore::for_tests_with_path(path.clone());

    let first = path.with_extension("jsonl.1");
    write_lines(&first, std::slice::from_ref(&oldest));
    store.cleanup_archives(0, 0, 0).unwrap();
    assert_eq!(read_entries(&path), [oldest, latest.clone()]);

    let second = path.with_extension("jsonl.2");
    write_lines(&second, std::slice::from_ref(&middle));
    store.cleanup_archives(0, 0, 0).unwrap();
    assert!(!second.exists());
    assert_eq!(read_entries(&path), [middle, latest]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn archive_cleanup_deduplicates_current_memos_when_archive_only_contains_copies() {
    let dir = unique_path("memo_duplicate_archive").with_extension("");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("memory.jsonl");
    let latest = entry_with_id("memo-1", "memo", "current", "2026-01-03T00:00:00Z", 150);
    let middle = entry_with_id("memo-1", "memo", "middle", "2026-01-02T00:00:00Z", 150);
    let oldest = entry_with_id("memo-1", "memo", "oldest", "2026-01-01T00:00:00Z", 150);
    write_lines(&path, &[oldest, middle.clone(), latest.clone(), latest.clone()]);
    let archive = path.with_extension("jsonl.1");
    write_lines(&archive, std::slice::from_ref(&latest));
    let store = MemoryStore::for_tests_with_path(path.clone());

    store.cleanup_archives(0, 0, 0).unwrap();

    assert!(!archive.exists());
    assert_eq!(read_entries(&path), [middle, latest]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn archive_cleanup_caps_restored_memo_revisions_per_id() {
    let dir = unique_path("memo_revision_cap").with_extension("");
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("memory.jsonl");
    let current = entry_with_id(
        "topic-1",
        "memo",
        "current topic revision",
        "2026-02-01T00:00:00Z",
        150,
    );
    write_lines(&path, std::slice::from_ref(&current));

    let topic_revisions: Vec<_> = (1..=5)
        .map(|day| {
            entry_with_id(
                "topic-1",
                "memo",
                &format!("topic revision {day}"),
                &format!("2024-01-0{day}T00:00:00Z"),
                150,
            )
        })
        .collect();
    let archive_only_revisions: Vec<_> = (1..=4)
        .map(|day| {
            entry_with_id(
                "archive-only",
                "memo",
                &format!("archive revision {day}"),
                &format!("2024-02-0{day}T00:00:00Z"),
                150,
            )
        })
        .collect();
    let idless_a = entry(
        "memo",
        "distinct idless memo a",
        "2024-03-01T00:00:00Z",
        150,
    );
    let idless_b = entry(
        "memo",
        "distinct idless memo b",
        "2024-03-02T00:00:00Z",
        150,
    );

    let first = path.with_extension("jsonl.1");
    let mut first_rows = topic_revisions.clone();
    first_rows.extend(archive_only_revisions.clone());
    first_rows.push(idless_a.clone());
    write_lines(&first, &first_rows);
    let second = path.with_extension("jsonl.2");
    write_lines(
        &second,
        &[
            topic_revisions[4].clone(),
            archive_only_revisions[3].clone(),
            idless_b.clone(),
        ],
    );
    let store = MemoryStore::for_tests_with_path(path.clone());

    store.cleanup_archives(0, 0, 0).unwrap();

    assert!(!first.exists());
    assert!(!second.exists());
    assert_eq!(
        read_entries(&path),
        vec![
            topic_revisions[4].clone(),
            archive_only_revisions[2].clone(),
            archive_only_revisions[3].clone(),
            idless_a,
            idless_b,
            current,
        ]
    );
    std::fs::remove_dir_all(dir).unwrap();
}
