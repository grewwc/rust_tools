//! Plan state persistence: tool entry points explicitly pass `&App` (session context
//! resolution lives in the driver); the session asset path is derived from the same
//! helper as side_note (`driver::side_note::assets_dir_for_history`); atomic writes
//! (temp file + rename) plus an in-process mutex prevent concurrent read-modify-write
//! races on the state file.
//!
//! Loads go through a process-wide cache keyed by the plan-state path, so plan
//! gates and checkpoints do not re-read and re-parse the JSON on every check. Every
//! load still stats the file and compares its stamp (device, inode, mtime, length)
//! with the cached one: a hit returns exactly what a read would have parsed, and any
//! writer (this process or another one) invalidates by changing the stamp. The
//! cache is bounded (`CACHE_MAX_ENTRIES`, least-recently-used eviction).
//!
//! Layer responsibilities: `model` is pure data (no I/O, no rendering), `store` is
//! persistence only, `render` produces user-facing text. `update_plan_step` enriches
//! "step not found" error with the full rendered plan and read-only inspection guidance so
//! step numbers remain discoverable after the plan-creation turn leaves the context.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use rust_tools::commonw::{FastMap, FastSet};
use serde_json::Value;

use crate::ai::driver::side_note::assets_dir_for_history;
use crate::ai::types::App;

use super::model::{PlanState, PlanUpdate, StepStatus, StepTransition};

pub(crate) const PLAN_STATE_FILE_NAME: &str = "plan-state.json";

/// Persistent path of the session's active plan (under the session assets root).
pub(crate) fn plan_state_path(app: &App) -> PathBuf {
    // Derived from the same session assets root as side_note / checkpoint:
    // `session_history_file` is `<sessions_root>/<id>.sqlite`; its parent dir + stem
    // give `<sessions_root>/<id>.assets` (see `assets_dir_for_history`).
    assets_dir_for_history(&app.session_history_file).join(PLAN_STATE_FILE_NAME)
}

/// Identity of one on-disk version of the plan-state file. A load compares the
/// current stamp with the cached one, so any change invalidates the cached state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    mtime: SystemTime,
    len: u64,
    /// An atomic tmp+rename always lands on a new inode, so a replacement is
    /// detected even when it repeats the previous mtime and length (same-length
    /// rewrite within the filesystem's timestamp granularity).
    #[cfg(unix)]
    inode: (u64, u64),
}

impl FileStamp {
    /// `None` when the platform reports no mtime: such files are never cached,
    /// because a stamp without a time could match across rewrites.
    fn of(metadata: &std::fs::Metadata) -> Option<Self> {
        Some(Self {
            mtime: metadata.modified().ok()?,
            len: metadata.len(),
            #[cfg(unix)]
            inode: {
                use std::os::unix::fs::MetadataExt;
                (metadata.dev(), metadata.ino())
            },
        })
    }
}

/// Upper bound on cached sessions. One process normally serves one session (a few
/// in serve mode or with subagents); once full, inserting a new path evicts the
/// least recently used entry, so a long-lived process never accumulates entries for
/// finished sessions. Entries are also dropped when their file goes missing or
/// fails to load.
const CACHE_MAX_ENTRIES: usize = 16;

struct CacheEntry {
    stamp: FileStamp,
    state: PlanState,
    /// Touch order driving least-recently-used eviction.
    last_used: u64,
    /// Loads served from this entry; test-only observability.
    #[cfg(test)]
    hits: u64,
}

#[derive(Default)]
struct PlanCache {
    entries: FastMap<PathBuf, CacheEntry>,
    tick: u64,
}

/// Process-wide plan-state cache. The mutex is only held to look up, replace, or
/// drop an entry, never across file I/O, so a slow read never blocks other
/// sessions. A poisoned cache only costs performance: loads fall through to the
/// file.
static PLAN_CACHE: LazyLock<Mutex<PlanCache>> = LazyLock::new(|| Mutex::new(PlanCache::default()));

/// Cached state for `path` when its stamp still matches. A mismatched entry is
/// dropped right away, so a failed re-read never leaves it behind.
fn cache_get(path: &Path, stamp: FileStamp) -> Option<PlanState> {
    let mut cache = PLAN_CACHE.lock().ok()?;
    cache.tick += 1;
    let tick = cache.tick;
    if cache
        .entries
        .get(path)
        .is_some_and(|entry| entry.stamp != stamp)
    {
        cache.entries.remove(path);
        return None;
    }
    let entry = cache.entries.get_mut(path)?;
    entry.last_used = tick;
    #[cfg(test)]
    {
        entry.hits += 1;
    }
    Some(entry.state.clone())
}

fn cache_insert(path: PathBuf, stamp: FileStamp, state: PlanState) {
    let Ok(mut cache) = PLAN_CACHE.lock() else {
        return;
    };
    cache.tick += 1;
    let tick = cache.tick;
    if let Some(entry) = cache.entries.get_mut(&path) {
        entry.stamp = stamp;
        entry.state = state;
        entry.last_used = tick;
        // Hit counts describe the cached version, which was just replaced.
        #[cfg(test)]
        {
            entry.hits = 0;
        }
        return;
    }
    if cache.entries.len() >= CACHE_MAX_ENTRIES {
        let oldest = cache
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| key.clone());
        if let Some(oldest) = oldest {
            cache.entries.remove(&oldest);
        }
    }
    cache.entries.insert(
        path,
        CacheEntry {
            stamp,
            state,
            last_used: tick,
            #[cfg(test)]
            hits: 0,
        },
    );
}

fn cache_remove(path: &Path) {
    if let Ok(mut cache) = PLAN_CACHE.lock() {
        cache.entries.remove(path);
    }
}

/// Test-only views of the cache that bypass the file system: the cached state
/// with its hit count for one session, and the total number of entries.
#[cfg(test)]
fn cached_plan_state(app: &App) -> Option<(PlanState, u64)> {
    let cache = PLAN_CACHE.lock().ok()?;
    let entry = cache.entries.get(&plan_state_path(app))?;
    Some((entry.state.clone(), entry.hits))
}

#[cfg(test)]
fn cached_entry_count() -> usize {
    PLAN_CACHE
        .lock()
        .map(|cache| cache.entries.len())
        .unwrap_or(0)
}

pub(crate) fn load_plan_state(app: &App) -> Result<Option<PlanState>, String> {
    load_plan_state_with_cache(app, true)
}

/// Validation reads do not even touch cache bookkeeping on rejected updates.
fn load_plan_state_with_cache(app: &App, use_cache: bool) -> Result<Option<PlanState>, String> {
    let path = plan_state_path(app);
    // Stamp before reading: the cached stamp is then never newer than the content
    // it describes, so a writer racing the read surfaces as a stamp mismatch on the
    // next load instead of hiding behind a matching stamp.
    let stamp = match std::fs::metadata(&path) {
        Ok(metadata) => FileStamp::of(&metadata),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if use_cache {
                cache_remove(&path);
            }
            return Ok(None);
        }
        Err(e) => return Err(format!("read plan state {}: {e}", path.display())),
    };
    if use_cache
        && let Some(stamp) = stamp
        && let Some(state) = cache_get(&path, stamp)
    {
        return Ok(Some(state));
    }
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        // Removed between the stat and the read: still "no plan".
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if use_cache {
                cache_remove(&path);
            }
            return Ok(None);
        }
        Err(e) => return Err(format!("read plan state {}: {e}", path.display())),
    };
    // Errors are never cached, so a repaired file loads on the next call.
    let state = match serde_json::from_slice::<PlanState>(&bytes) {
        Ok(state) => state,
        Err(e) => {
            if use_cache {
                cache_remove(&path);
            }
            return Err(format!("plan state {} is corrupt: {e}", path.display()));
        }
    };
    if use_cache && let Some(stamp) = stamp {
        cache_insert(path, stamp, state.clone());
    }
    Ok(Some(state))
}

/// Monotonic sequence used to give temp files unique names (see `save_plan_state`).
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Read-modify-write mutex for plan state: the load→mutate→save sequence in
/// `record_plan` / `update_plan_step` must be atomic, or concurrent calls (parallel
/// tools in one round, background subagents) would overwrite each other's state.
/// Only guards threads inside this process; cross-process safety comes from the
/// atomic tmp+rename (last writer wins).
static PLAN_LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn save_plan_state(app: &App, state: &PlanState) -> Result<(), String> {
    let path = plan_state_path(app);
    let parent = path
        .parent()
        .ok_or_else(|| "invalid plan-state path".to_string())?;
    std::fs::create_dir_all(parent).map_err(|e| format!("cannot create plan-state dir: {e}"))?;
    // Temp names are unique per process id + monotonic sequence, so concurrent
    // writers never clobber each other's temp files; rename is atomic, so the final
    // path only ever contains a complete JSON document.
    let tmp = parent.join(format!(
        ".{}.{}-{}.tmp",
        PLAN_STATE_FILE_NAME,
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let bytes =
        serde_json::to_vec_pretty(state).map_err(|e| format!("serialize plan-state: {e}"))?;
    if let Err(e) = std::fs::write(&tmp, &bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write plan state {}: {e}", path.display()));
    }
    // The temp file's stamp is exactly the stamp of the final path once renamed
    // (same inode, mtime, and length), so the cache is primed without a re-read;
    // a later writer still changes the stamp and invalidates it.
    let stamp = std::fs::metadata(&tmp).ok().and_then(|m| FileStamp::of(&m));
    std::fs::rename(&tmp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("persist plan state {}: {e}", path.display())
    })?;
    match stamp {
        Some(stamp) => cache_insert(path, stamp, state.clone()),
        None => cache_remove(&path),
    }
    Ok(())
}

pub(crate) fn record_plan(
    app: &App,
    summary: &str,
    raw_steps: &[Value],
) -> Result<PlanState, String> {
    let _guard = PLAN_LOCK
        .lock()
        .map_err(|_| "plan-state lock poisoned".to_string())?;
    let previous = load_plan_state(app)?.filter(|plan| plan_binds_current_turn(app, plan));
    let mut state = PlanState::build(summary, raw_steps, previous.as_ref())?;
    stamp_current_turn(&mut state);
    save_plan_state(app, &state)?;
    Ok(state)
}

/// Record the writing turn. Turn ids come from the session's persistent turn
/// sequence (monotonic across restarts and rollbacks); outside a turn this is 0.
fn stamp_current_turn(state: &mut PlanState) {
    state.turn_id = crate::ai::driver::runtime_ctx::current_turn_id_or_zero() as u64;
}

/// Whether `plan` constrains the running turn: it was written in this turn, or the
/// turn continues the same work by construction (process wake-up resume, goal
/// mode). Decided from runtime state only, never from user wording. An older plan
/// stays visible as carried context and becomes binding again once this turn
/// writes it with `plan` / `plan_update`.
pub(crate) fn plan_binds_current_turn(app: &App, plan: &PlanState) -> bool {
    plan.turn_id == crate::ai::driver::runtime_ctx::current_turn_id_or_zero() as u64
        || crate::ai::driver::runtime_ctx::is_resume_turn()
        || app
            .goal_mode
            .as_deref()
            .is_some_and(|goal| !goal.is_empty())
}

pub(crate) fn update_plan_step(
    app: &App,
    step: u64,
    status: StepStatus,
    note: Option<String>,
) -> Result<(PlanState, StepTransition), String> {
    let (state, mut transitions) = update_plan_steps(
        app,
        &[PlanUpdate {
            step,
            status,
            note,
            verification: None,
        }],
    )?;
    Ok((state, transitions.remove(0)))
}

/// One validated candidate and one write under the existing in-process lock.
/// Other processes still follow the existing last-writer-wins contract.
pub(crate) fn update_plan_steps(
    app: &App,
    updates: &[PlanUpdate],
) -> Result<(PlanState, Vec<StepTransition>), String> {
    if updates.is_empty() || updates.len() > 20 {
        return Err("'updates' must contain 1..20 items.".into());
    }
    let mut seen = FastSet::default();
    for update in updates {
        if !seen.insert(update.step) {
            return Err(format!("Duplicate step {} in updates.", update.step));
        }
    }
    let _guard = PLAN_LOCK
        .lock()
        .map_err(|_| "plan-state lock poisoned".to_string())?;
    let mut state = match load_plan_state_with_cache(app, false)? {
        Some(state) => state,
        None => {
            return Err(
                "No active plan in this session. Call `plan` (or plan again) to create the step list first."
                    .to_string(),
            )
        }
    };
    // Check every target before mutating the candidate; error recovery shows the
    // original plan, not a partially applied batch.
    for update in updates {
        if !state.steps.iter().any(|step| step.step == update.step) {
            // The plan-creation turns may be folded away by context compression, so a bare
            // "Step N not found" would leave the model guessing step numbers from memory.
            // Attach the full rendered plan plus read-only inspection guidance to make
            // the error self-healing. The pointer must NOT suggest calling `plan` to "view":
            // `plan` only creates/replaces the plan and requires `steps`, so a view call
            // would either fail or silently replace the plan.
            let msg = format!("Step {} not found in the active plan.", update.step);
            return Err(format!(
                "{msg}\nCurrent plan:\n{}Plan state persists in the session assets (plan-state.json) and survives context compression; use `plan_read` to inspect the stored plan without changing it. `plan` only creates or replaces the plan — use `plan_update` for status changes.\n",
                state.render()
            ));
        }
    }
    let transitions = updates
        .iter()
        .map(|update| {
            state.apply_update_with_verification(
                update.step,
                update.status,
                update.note.clone(),
                update.verification.clone(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    stamp_current_turn(&mut state);
    save_plan_state(app, &state)?;
    Ok((state, transitions))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Removes the temporary session dir even when an assertion panics.
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Per-process counter so tests starting in the same millisecond never share a
    /// temp dir (pid + timestamp alone collided and the tests destroyed each other's
    /// plan-state files; reproduced as flaky failures under parallel test threads).
    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    /// Test app whose plan-state file lands in a fresh temp dir (never the shared
    /// `default.assets/` fallback), mirroring the plan_tools test setup.
    fn test_app() -> (App, TempDirGuard) {
        let base = std::env::temp_dir().join(format!(
            "plan-state-store-test-{}-{}-{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let guard = TempDirGuard(base.clone());
        let mut app = crate::ai::middleware::test_util::test_app();
        app.session_history_file = base.join("session.sqlite");
        app.session_id = "plan-state-store-test".to_string();
        (app, guard)
    }

    fn three_step_plan(app: &App) {
        let steps = serde_json::json!([
            { "step": 1, "action": "Read", "tool": "read_file" },
            { "step": 2, "action": "Patch", "tool": "apply_patch" },
            { "step": 3, "action": "Verify", "tool": "execute_command" }
        ]);
        record_plan(app, "Demo", steps.as_array().unwrap()).unwrap();
    }

    fn one_step_plan(summary: &str) -> PlanState {
        let steps = serde_json::json!([{ "step": 1, "action": "Read", "tool": "read_file" }]);
        PlanState::build(summary, steps.as_array().unwrap(), None).unwrap()
    }

    /// Another process persisting plan state: the same tmp+rename protocol under a
    /// different temp name, so the final file lands on a new inode.
    fn external_save(app: &App, state: &PlanState) {
        let path = plan_state_path(app);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let tmp = path.with_extension(format!(
            "external-{}.tmp",
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&tmp, serde_json::to_vec_pretty(state).unwrap()).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
    }

    #[test]
    fn update_missing_step_reports_full_plan_for_self_healing() {
        let (app, _guard) = test_app();
        three_step_plan(&app);
        // Give step 1 a visible terminal status so the reported plan shows suffixes.
        update_plan_step(&app, 1, StepStatus::Done, None).unwrap();

        let err = update_plan_step(&app, 9, StepStatus::Done, None).unwrap_err();
        assert!(
            err.contains("Step 9 not found in the active plan."),
            "{err}"
        );
        assert!(err.contains("Current plan:"), "{err}");
        // Real step numbers and statuses are listed, so the model can pick one instead
        // of guessing.
        assert!(err.contains("Step 1. [read_file] Read (done)"), "{err}");
        assert!(err.contains("Step 2. [apply_patch] Patch"), "{err}");
        assert!(err.contains("3 step(s) planned."), "{err}");
        // Persistence pointer: the plan survives compression at plan-state.json.
        assert!(err.contains("plan-state.json"), "{err}");
        // The recovery pointer routes step lookup to `plan_read`, never a direct read of
        // the session asset or `plan` (create/replace-only) as a view.
        assert!(
            err.contains("use `plan_read` to inspect the stored plan without changing it"),
            "{err}"
        );
        assert!(!err.contains("read it with read_file"), "{err}");
        assert!(!err.contains("re-view"), "{err}");

        // The failed update must not have mutated any state.
        let state = load_plan_state(&app).unwrap().unwrap();
        assert_eq!(state.done_count(), 1);
        assert_eq!(state.steps[1].status, StepStatus::Pending);
    }

    #[test]
    fn update_without_plan_asks_to_create_one() {
        let (app, _guard) = test_app();
        let err = update_plan_step(&app, 1, StepStatus::Done, None).unwrap_err();
        assert!(err.contains("No active plan"), "{err}");
        assert!(err.contains("Call `plan`"), "{err}");
    }

    #[test]
    fn plan_batch_rejections_leave_disk_stamp_cache_and_turn_untouched() {
        let (app, _guard) = test_app();
        three_step_plan(&app);
        let path = plan_state_path(&app);
        let bytes = std::fs::read(&path).unwrap();
        let stamp = FileStamp::of(&std::fs::metadata(&path).unwrap());
        let cache = cached_plan_state(&app);
        let update = |step| PlanUpdate {
            step,
            status: StepStatus::Done,
            note: None,
            verification: None,
        };
        let cases = [
            vec![],
            vec![update(1); 21],
            vec![update(1), update(1)],
            vec![update(1), update(99)],
            vec![update(99), update(1)],
        ];
        for updates in cases {
            crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(
                (app.session_id.clone(), 42),
                || {
                    let err = update_plan_steps(&app, &updates).unwrap_err();
                    if updates.iter().any(|update| update.step == 99) {
                        assert!(err.contains("Current plan:"), "{err}");
                        assert!(err.contains("Step 1. [read_file] Read\n"), "{err}");
                        assert!(err.contains("plan_read"), "{err}");
                    }
                },
            );
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert_eq!(FileStamp::of(&std::fs::metadata(&path).unwrap()), stamp);
            assert_eq!(cached_plan_state(&app), cache);
        }
        // Parameter failures also stop before any validation read or save.
        for args in super::super::tests::malformed_updates() {
            assert!(super::super::parse_updates(&args).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert_eq!(cached_plan_state(&app), cache);
        }
    }

    #[test]
    fn plan_batch_persists_once_and_reloads_notes_metadata_and_turn() {
        let (app, _guard) = test_app();
        three_step_plan(&app);
        let path = plan_state_path(&app);
        let before = TMP_SEQ.load(Ordering::Relaxed);
        let args = serde_json::json!({"updates": [
            {"step": 1, "status": "done", "note": " located ", "verification": {"status": "partial", "evidence": "file.rs:1", "gap": "runtime pending"}},
            {"step": 2, "status": "running", "note": "editing"}
        ]});
        let (updates, _) = super::super::parse_updates(&args).unwrap();
        let (state, transitions) = crate::ai::driver::runtime_ctx::TURN_IDENTITY
            .sync_scope((app.session_id.clone(), 9), || {
                update_plan_steps(&app, &updates).unwrap()
            });
        assert_eq!(transitions.len(), 2);
        assert_eq!(state.turn_id, 9);
        assert_eq!(state.steps[0].note.as_deref(), Some("located"));
        assert_eq!(state.steps[1].status, StepStatus::Running);
        assert_eq!(state.steps[2].status, StepStatus::Pending);
        // Other tests may save concurrently; file content and cache identify this save.
        assert!(TMP_SEQ.load(Ordering::Relaxed) > before);
        let persisted: PlanState = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(persisted, state);
        cache_remove(&path);
        assert_eq!(load_plan_state(&app).unwrap(), Some(state.clone()));
        let verification = state.steps[0].verification.clone();
        for note in [None, Some(Value::Null), Some(serde_json::json!(""))] {
            let mut args = serde_json::json!({"updates": [{"step": 1, "status": "done"}]});
            if let Some(note) = note {
                args["updates"][0]["note"] = note;
            }
            let (updates, _) = super::super::parse_updates(&args).unwrap();
            let (state, _) = update_plan_steps(&app, &updates).unwrap();
            assert_eq!(state.steps[0].note, None);
            assert_eq!(state.steps[0].verification, verification);
        }
        let (state, _) = update_plan_steps(
            &app,
            &[PlanUpdate {
                step: 1,
                status: StepStatus::Running,
                note: None,
                verification: None,
            }],
        )
        .unwrap();
        assert_eq!(state.steps[0].verification, None);
        cache_remove(&path);
        assert_eq!(load_plan_state(&app).unwrap(), Some(state));
    }

    #[test]
    fn replan_carries_progress_only_for_work_bound_to_the_current_turn() {
        use crate::ai::driver::runtime_ctx::{IS_RESUME_TURN, TURN_IDENTITY};
        use serde_json::json;

        for (turn, resume, goal, carries) in [
            (2, false, None, false),
            (1, false, None, true),
            (2, true, None, true),
            (2, false, Some("finish the work"), true),
        ] {
            let (mut app, _guard) = test_app();
            let steps = [json!({"action": "Inspect"}), json!({"action": "Verify"})];
            let previous = TURN_IDENTITY.sync_scope((app.session_id.clone(), 1), || {
                record_plan(&app, "Demo", &steps).unwrap();
                let (updates, _) = super::super::parse_updates(&json!({
                    "step": 1, "status": "done", "note": "inspected",
                    "verification": {"status": "verified", "evidence": "file.rs:1"}
                }))
                .unwrap();
                update_plan_steps(&app, &updates).unwrap().0
            });
            app.goal_mode = goal.map(str::to_owned);
            let reordered = [steps[1].clone(), steps[0].clone()];
            TURN_IDENTITY.sync_scope((app.session_id.clone(), turn), || {
                IS_RESUME_TURN.sync_scope(resume, || {
                    // An identical title does not make a new turn a continuation;
                    // a different title does not discard progress in a bound replan.
                    let summary = if carries { "Reordered" } else { "Demo" };
                    let state = record_plan(&app, summary, &reordered).unwrap();
                    assert_eq!(state.turn_id, turn as u64);
                    assert!(plan_binds_current_turn(&app, &state));
                    let step = &state.steps[1];
                    assert_eq!((step.step, step.action.as_str()), (2, "Inspect"));
                    if carries {
                        assert_eq!(step.status, previous.steps[0].status);
                        assert_eq!(step.note, previous.steps[0].note);
                        assert_eq!(step.verification, previous.steps[0].verification);
                    } else {
                        assert_eq!(step.status, StepStatus::Pending);
                        assert_eq!(step.note, None);
                        assert_eq!(step.verification, None);
                    }
                    let (updated, transition) =
                        update_plan_step(&app, 1, StepStatus::Running, None).unwrap();
                    assert_eq!(transition.from, StepStatus::Pending);
                    assert_eq!(updated.steps[0].action, "Verify");
                    assert_eq!(updated.steps[0].status, StepStatus::Running);
                    assert_eq!(&updated.steps[1], step);
                    assert_eq!(load_plan_state(&app).unwrap(), Some(updated));
                });
            });
        }
    }

    #[test]
    fn writes_stamp_the_turn_and_legacy_files_bind_no_numbered_turn() {
        let (app, _guard) = test_app();
        let steps = serde_json::json!([{ "step": 1, "action": "Read", "tool": "read_file" }]);
        let in_turn = |turn: usize, f: &dyn Fn()| {
            crate::ai::driver::runtime_ctx::TURN_IDENTITY
                .sync_scope((app.session_id.clone(), turn), f)
        };
        in_turn(3, &|| {
            record_plan(&app, "Demo", steps.as_array().unwrap()).unwrap();
        });
        assert_eq!(load_plan_state(&app).unwrap().unwrap().turn_id, 3);
        in_turn(9, &|| {
            update_plan_step(&app, 1, StepStatus::Done, None).unwrap();
        });
        let state = load_plan_state(&app).unwrap().unwrap();
        assert_eq!(state.turn_id, 9);
        in_turn(9, &|| assert!(plan_binds_current_turn(&app, &state)));
        in_turn(10, &|| assert!(!plan_binds_current_turn(&app, &state)));

        // Files written before turn stamping deserialize as turn 0.
        let mut legacy: Value =
            serde_json::from_slice(&std::fs::read(plan_state_path(&app)).unwrap()).unwrap();
        legacy.as_object_mut().unwrap().remove("turn_id");
        std::fs::write(plan_state_path(&app), legacy.to_string()).unwrap();
        let legacy = load_plan_state(&app).unwrap().unwrap();
        assert_eq!(legacy.turn_id, 0);
        in_turn(1, &|| assert!(!plan_binds_current_turn(&app, &legacy)));
    }

    #[test]
    fn load_miss_reads_the_file_and_caches_the_parsed_state() {
        let (app, _guard) = test_app();
        let state = one_step_plan("Demo");
        external_save(&app, &state);
        assert_eq!(cached_plan_state(&app), None);
        assert_eq!(load_plan_state(&app).unwrap(), Some(state.clone()));
        assert_eq!(cached_plan_state(&app), Some((state.clone(), 0)));
        // The second load is served from the cache.
        assert_eq!(load_plan_state(&app).unwrap(), Some(state.clone()));
        assert_eq!(cached_plan_state(&app), Some((state.clone(), 1)));
    }

    #[test]
    fn save_primes_the_cache_so_the_next_load_is_a_hit() {
        let (app, _guard) = test_app();
        let state = one_step_plan("Demo");
        save_plan_state(&app, &state).unwrap();
        assert_eq!(cached_plan_state(&app), Some((state.clone(), 0)));
        assert_eq!(load_plan_state(&app).unwrap(), Some(state.clone()));
        assert_eq!(cached_plan_state(&app), Some((state.clone(), 1)));
        // A second save replaces the cached value.
        let mut updated = state.clone();
        updated.apply_update(1, StepStatus::Done, None).unwrap();
        save_plan_state(&app, &updated).unwrap();
        assert_eq!(cached_plan_state(&app), Some((updated.clone(), 0)));
        assert_eq!(load_plan_state(&app).unwrap(), Some(updated));
    }

    #[test]
    fn external_atomic_rewrite_invalidates_the_cached_state() {
        let (app, _guard) = test_app();
        let first = one_step_plan("Demo");
        save_plan_state(&app, &first).unwrap();
        assert_eq!(load_plan_state(&app).unwrap(), Some(first.clone()));

        // Same length as the cached document (`pending` and `running` both have
        // seven characters) and written right after it, so the mtime may repeat:
        // the rename still lands on a new inode, which the stamp must detect.
        let mut second = first.clone();
        second.apply_update(1, StepStatus::Running, None).unwrap();
        assert_eq!(
            serde_json::to_vec_pretty(&first).unwrap().len(),
            serde_json::to_vec_pretty(&second).unwrap().len()
        );
        external_save(&app, &second);
        assert_eq!(load_plan_state(&app).unwrap(), Some(second.clone()));
        assert_eq!(cached_plan_state(&app), Some((second.clone(), 0)));
    }

    #[test]
    fn in_place_rewrite_is_detected_by_the_new_length() {
        let (app, _guard) = test_app();
        let first = one_step_plan("Demo");
        save_plan_state(&app, &first).unwrap();
        assert_eq!(load_plan_state(&app).unwrap(), Some(first.clone()));
        // Same inode: only mtime and length can reveal this change.
        let mut second = first.clone();
        second.summary = "A longer summary".to_string();
        std::fs::write(
            plan_state_path(&app),
            serde_json::to_vec_pretty(&second).unwrap(),
        )
        .unwrap();
        assert_eq!(load_plan_state(&app).unwrap(), Some(second.clone()));
    }

    #[test]
    fn update_after_an_external_rewrite_starts_from_the_latest_file() {
        let (app, _guard) = test_app();
        three_step_plan(&app);
        update_plan_step(&app, 1, StepStatus::Done, None).unwrap();
        // Another process replaces the plan with a fresh two-step one.
        let steps = serde_json::json!([
            { "step": 1, "action": "Read", "tool": "read_file" },
            { "step": 2, "action": "Patch", "tool": "apply_patch" }
        ]);
        external_save(
            &app,
            &PlanState::build("External", steps.as_array().unwrap(), None).unwrap(),
        );
        // The read-modify-write must start from the external file, not the cache.
        update_plan_step(&app, 2, StepStatus::Done, None).unwrap();
        let state = load_plan_state(&app).unwrap().unwrap();
        assert_eq!(state.summary, "External");
        assert_eq!(state.steps.len(), 2);
        assert_eq!(state.steps[0].status, StepStatus::Pending);
        assert_eq!(state.steps[1].status, StepStatus::Done);
    }

    #[test]
    fn missing_file_returns_none_and_drops_the_cached_entry() {
        let (app, _guard) = test_app();
        assert_eq!(load_plan_state(&app).unwrap(), None);
        let state = one_step_plan("Demo");
        save_plan_state(&app, &state).unwrap();
        assert!(cached_plan_state(&app).is_some());
        std::fs::remove_file(plan_state_path(&app)).unwrap();
        assert_eq!(load_plan_state(&app).unwrap(), None);
        assert_eq!(cached_plan_state(&app), None);
        // A later file at the same path is read, not served from the dropped entry.
        external_save(&app, &state);
        assert_eq!(load_plan_state(&app).unwrap(), Some(state));
    }

    #[test]
    fn corrupt_file_returns_the_same_error_and_is_never_cached() {
        let (app, _guard) = test_app();
        let path = plan_state_path(&app);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"{not json").unwrap();
        let expected = format!(
            "plan state {} is corrupt: {}",
            path.display(),
            serde_json::from_slice::<PlanState>(b"{not json").unwrap_err()
        );
        assert_eq!(load_plan_state(&app).unwrap_err(), expected);
        assert_eq!(cached_plan_state(&app), None);
        // A repaired file loads.
        let state = one_step_plan("Demo");
        external_save(&app, &state);
        assert_eq!(load_plan_state(&app).unwrap(), Some(state.clone()));
        // A cached good state never masks a file that turned corrupt.
        std::fs::write(&path, b"{corrupt again").unwrap();
        let err = load_plan_state(&app).unwrap_err();
        assert!(
            err.contains(&format!("plan state {} is corrupt:", path.display())),
            "{err}"
        );
        assert_eq!(cached_plan_state(&app), None);
    }

    #[test]
    fn cache_stays_bounded_and_evicts_the_least_recently_used_entry() {
        let mut apps = Vec::new();
        for _ in 0..CACHE_MAX_ENTRIES + 4 {
            let (app, guard) = test_app();
            save_plan_state(&app, &one_step_plan("Demo")).unwrap();
            apps.push((app, guard));
        }
        assert!(cached_entry_count() <= CACHE_MAX_ENTRIES);
        // The most recent session is cached; the oldest one was evicted.
        assert!(cached_plan_state(&apps.last().unwrap().0).is_some());
        assert!(cached_plan_state(&apps[0].0).is_none());
    }
}
