//! Session checkpoints and movable branch pointers.
//!
//! Each session's conversation history lives in its own SQLite WAL file.
//! Checkpoints create a consistent snapshot via the SQLite Online Backup API
//! and also save the session assets, so that copying the main database cannot
//! miss WAL pages or context-checkpoint bodies.
//!
//! The context-history cache keys invalidation on file len/mtime and
//! `meta.history_revision`; copying files changes those values, which
//! invalidates the cache automatically, so the correct history is readable
//! after a rollback.
//!
//! Each generation also records its parent (the live base at save time) in a
//! `checkpoint-v2` manifest, and the checkpoints directory tracks the live
//! base in `BASE.ref` (updated on every save and checkout). Branch files are
//! movable pointers to immutable generations; `HEAD.ref` either names a
//! detached generation or an attached branch. `list` fills missing parents
//! (pre-tracking `checkpoint-v1` snapshots, legacy layouts)
//! by chaining in save order so the tree still reads top-down.

#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(target_os = "macos")]
use std::{ffi::CString, os::unix::ffi::OsStrExt};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, RwLock},
    time::{Instant, SystemTime},
};

use base64::Engine as _;
use chrono::{DateTime, Local};
#[cfg(unix)]
use libc::{LOCK_EX, LOCK_SH, LOCK_UN, flock};
use rust_tools::commonw::FastMap;

use crate::ai::history::SessionStore;

#[cfg(test)]
use super::sqlite::restore_sqlite_after_rollback_with_transaction;
use super::{
    sqlite::{
        backup_sqlite, clear_session_history_sqlite, close_cached_write_conn,
        live_rollback_transaction_is_published, message_count_sqlite_read_only,
        read_all_messages_sqlite_read_only, restore_sqlite_after_rollback,
        restore_staged_sqlite_after_rollback,
    },
    types::Message,
};
pub(in crate::ai) const MAX_CHECKPOINTS_PER_SESSION: usize = 50;
pub(in crate::ai) const MAX_CHECKPOINT_STORAGE_BYTES: u64 = 1024 * 1024 * 1024;
const SQLITE_SIDECAR_SUFFIXES: [&str; 3] = ["-wal", "-shm", "-journal"];
const GENERATION_SQLITE_FILE: &str = "history.sqlite";
const GENERATION_ASSETS_DIR: &str = "assets";
const GENERATION_MANIFEST_FILE: &str = "checkpoint.manifest";
const GENERATION_STAGE_MARKER: &str = ".stage-";
const GENERATION_PREVIOUS_MARKER: &str = ".previous-";
const GENERATION_PUBLISH_READY_MARKER: &str = ".publish-ready";
/// Present when the generation omitted disposable `assets/tmp` scratch to
/// stay within the storage quota.
const GENERATION_SCRATCH_OMITTED_MARKER: &str = ".scratch-omitted";
/// Per-generation metadata fingerprints for asset files. It lives beside the
/// manifest (not inside `assets/`) so a restore never materializes it into the
/// live session directory. A missing or unreadable index only disables the
/// incremental and restore-skip fast paths; the snapshot itself stays valid.
const GENERATION_ASSET_INDEX_FILE: &str = "asset-index";
const ASSET_INDEX_MAGIC: &[u8; 8] = b"CKPTAIDX";
const ASSET_INDEX_VERSION: u32 = 1;
const ASSET_INDEX_HEADER_BYTES: u64 = 20;
const ASSET_INDEX_ENTRY_FIXED_BYTES: u64 = 44;
const ASSET_INDEX_MAX_PATH_BYTES: usize = 1 << 20;
/// HEAD state: an attached `ref: branches/<name>` pointer or a detached
/// checkpoint name, resolved by the `HEAD` (`@`) alias. This plain ref file
/// never appears in checkpoint listings. `-` resolves the previous checkout
/// instead (see `PREV_HEAD_REF_FILE`).
const HEAD_REF_FILE: &str = "HEAD.ref";
const HEAD_BRANCH_PREFIX: &str = "ref: branches/";
const BRANCHES_DIR: &str = "branches";
const DEFAULT_BRANCH_NAME: &str = "main";
/// Live-base pointer: which checkpoint the live history was last saved from
/// or rolled back to. The next `save` records it as the new checkpoint's
/// parent, so `tree` shows real lineage. Like `HEAD.ref` it is a plain file,
/// never a listing entry.
const BASE_REF_FILE: &str = "BASE.ref";
/// Previous-HEAD pointer for Git-style `switch -` / `checkout -`: the raw
/// `HEAD.ref` content before the last successful branch/checkout navigation.
/// A plain file, never a listing entry; absent until the first navigation.
const PREV_HEAD_REF_FILE: &str = "PREV_HEAD.ref";
const LIVE_ROLLBACK_PREFIX: &str = ".live-rollback-";
const LIVE_ROLLBACK_MANIFEST: &str = "rollback.manifest";

/// In-process mutexes combined with `flock` cover the checkpoint lifecycle of
/// one session. Each session holds its own Mutex so snapshot operations of
/// different sessions do not serialize against each other.
static CHECKPOINT_SESSION_LOCKS: LazyLock<Mutex<FastMap<PathBuf, Arc<Mutex<()>>>>> =
    LazyLock::new(|| Mutex::new(FastMap::default()));

/// Shared/exclusive gate for the checkpoint root directory. Normal operations
/// hold the shared lock, `clear-all` holds the exclusive lock, so the latter
/// cannot interleave with a just-created session checkpoint.
static CHECKPOINT_ROOT_LOCKS: LazyLock<Mutex<FastMap<PathBuf, Arc<RwLock<()>>>>> =
    LazyLock::new(|| Mutex::new(FastMap::default()));

const CHECKPOINT_DIRECTORY_CACHE_LIMIT: usize = 32;
const CHECKPOINT_DIRECTORY_ENTRY_CACHE_LIMIT: usize = MAX_CHECKPOINTS_PER_SESSION * 4;
const CHECKPOINT_MANIFEST_CACHE_LIMIT: usize =
    CHECKPOINT_DIRECTORY_CACHE_LIMIT * MAX_CHECKPOINTS_PER_SESSION;
const CHECKPOINT_MANIFEST_CACHE_MAX_BYTES: u64 = 64 * 1024;

/// Namespace snapshots survive store reconstruction before each prompt. File
/// identities are checked on every refresh; only directory scans and manifest
/// contents are cached, so edits inside an existing generation remain visible.
static CHECKPOINT_READ_CACHE: LazyLock<Mutex<CheckpointReadCache>> =
    LazyLock::new(|| Mutex::new(CheckpointReadCache::default()));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CheckpointMetadataIdentity {
    modified: SystemTime,
    len: u64,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    #[cfg(unix)]
    ctime: (i64, i64),
}

impl CheckpointMetadataIdentity {
    fn from_metadata(metadata: &fs::Metadata) -> Option<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;

        Some(Self {
            modified: metadata.modified().ok()?,
            len: metadata.len(),
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
            #[cfg(unix)]
            ctime: (metadata.ctime(), metadata.ctime_nsec()),
        })
    }
}

#[derive(Debug, Clone)]
struct CheckpointDirectoryEntry {
    name: String,
    file_type: fs::FileType,
}

type CheckpointDirectoryEntries = Arc<Vec<CheckpointDirectoryEntry>>;

struct CachedCheckpointDirectory {
    identity: CheckpointMetadataIdentity,
    entries: CheckpointDirectoryEntries,
    last_used: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GenerationManifestIdentity {
    directory: CheckpointMetadataIdentity,
    manifest: CheckpointMetadataIdentity,
}

struct CachedGenerationManifest {
    identity: GenerationManifestIdentity,
    manifest: Option<GenerationManifest>,
    last_used: Instant,
}

#[derive(Default)]
struct CheckpointReadCache {
    directories: FastMap<PathBuf, CachedCheckpointDirectory>,
    manifests: FastMap<PathBuf, CachedGenerationManifest>,
}

#[cfg(test)]
thread_local! {
    static CHECKPOINT_CACHE_IO: std::cell::Cell<(usize, usize)> = const {
        std::cell::Cell::new((0, 0))
    };
}

#[derive(Debug, Clone)]
pub(in crate::ai) struct CheckpointInfo {
    pub(in crate::ai) name: String,
    pub(in crate::ai) message: Option<String>,
    pub(in crate::ai) modified_local: Option<DateTime<Local>>,
    pub(in crate::ai) size_bytes: u64,
    /// Bytes charged to the per-session checkpoint quota. Newly copied asset
    /// data is charged; COW clones and hard links reused from a parent are not.
    pub(in crate::ai) storage_bytes: u64,
    /// Parent checkpoint name (`None` for roots). A parent that no longer
    /// exists (deleted after the child was saved) is kept as-is so the tree
    /// can mark the child as an orphan instead of a false root.
    pub(in crate::ai) parent: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::ai) struct CheckpointBranch {
    pub(in crate::ai) name: String,
    /// `None` means the branch exists but has not received its first
    /// checkpoint yet.
    pub(in crate::ai) target: Option<String>,
    /// The branch names a checkpoint object that is no longer present.
    pub(in crate::ai) is_dangling: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::ai) enum CheckpointHead {
    Attached {
        branch: String,
        target: Option<String>,
    },
    Detached(Option<String>),
}

const CHECKPOINT_STATUS_PART_CHARS: usize = 10;

fn compact_checkpoint_status_part(value: &str) -> String {
    if value.chars().count() <= CHECKPOINT_STATUS_PART_CHARS {
        return value.to_string();
    }
    value
        .chars()
        .take(CHECKPOINT_STATUS_PART_CHARS - 1)
        .chain(std::iter::once('…'))
        .collect()
}

pub(in crate::ai) fn checkpoint_status_label(head: &CheckpointHead) -> Option<String> {
    match head {
        CheckpointHead::Attached { branch, target } => Some(format!(
            "{}@{}",
            compact_checkpoint_status_part(branch),
            target
                .as_deref()
                .map(compact_checkpoint_status_part)
                .unwrap_or_else(|| "-".to_string())
        )),
        CheckpointHead::Detached(Some(target)) => {
            Some(format!("det@{}", compact_checkpoint_status_part(target)))
        }
        CheckpointHead::Detached(None) => None,
    }
}

#[derive(Debug, Clone)]
pub(in crate::ai) struct CheckpointStore {
    /// The live sqlite file of the current session.
    session_file: PathBuf,
    /// The assets directory of the current session.
    session_assets: PathBuf,
    /// The checkpoint directory of this session.
    dir: PathBuf,
    /// Recovery and listing share one namespace snapshot while the session
    /// lock is held. Unlocked stores always leave this unset.
    directory_entries: Option<CheckpointDirectoryEntries>,
}

#[derive(Debug, Clone)]
enum CheckpointSource {
    Generation { sqlite: PathBuf, assets: PathBuf },
    Legacy { sqlite: PathBuf },
}

#[derive(Debug, Clone)]
struct RefSnapshot {
    head: Option<String>,
    base: Option<String>,
    branch: Option<(PathBuf, Option<String>)>,
}

impl CheckpointStore {
    pub(in crate::ai) fn new(history_file: &Path, session_id: &str) -> Self {
        let store = SessionStore::new(history_file);
        Self::from_session_store(&store, session_id)
    }

    pub(in crate::ai) fn from_session_store(store: &SessionStore, session_id: &str) -> Self {
        Self::from_session_paths(
            store.session_history_file(session_id),
            store.session_assets_dir(session_id),
            store.checkpoints_dir(session_id),
        )
    }

    pub(super) fn from_session_paths(
        session_file: PathBuf,
        session_assets: PathBuf,
        dir: PathBuf,
    ) -> Self {
        Self {
            session_file,
            session_assets,
            dir,
            directory_entries: None,
        }
    }

    fn checkpoint_path(&self, name: &str) -> PathBuf {
        self.generation_dir(name).join(GENERATION_SQLITE_FILE)
    }

    fn checkpoint_assets_path(&self, name: &str) -> PathBuf {
        self.generation_dir(name).join(GENERATION_ASSETS_DIR)
    }

    /// Whether a saved generation omitted disposable `assets/tmp` scratch to
    /// stay within the storage quota.
    pub(in crate::ai) fn checkpoint_omitted_scratch(&self, generation: &Path) -> bool {
        generation.join(GENERATION_SCRATCH_OMITTED_MARKER).is_file()
    }

    fn generation_dir(&self, name: &str) -> PathBuf {
        self.dir.join(sanitize_name(name))
    }

    fn legacy_checkpoint_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{}.sqlite", sanitize_name(name)))
    }

    fn legacy_checkpoint_assets_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{}.assets", sanitize_name(name)))
    }

    fn branches_dir(&self) -> PathBuf {
        self.dir.join(BRANCHES_DIR)
    }

    fn branch_path(&self, name: &str) -> PathBuf {
        self.branches_dir().join(sanitize_name(name))
    }

    fn aliases_default_branch_unlocked(&self, branch: &str) -> io::Result<bool> {
        if branch == DEFAULT_BRANCH_NAME {
            return Ok(true);
        }
        if !self.branch_path(branch).exists() || !self.branch_path(DEFAULT_BRANCH_NAME).exists() {
            return Ok(false);
        }
        let exact_entry_exists = fs::read_dir(self.branches_dir())?.any(|entry| {
            entry
                .ok()
                .and_then(|entry| entry.file_name().into_string().ok())
                .is_some_and(|name| name == branch)
        });
        Ok(!exact_entry_exists)
    }

    fn initialize_default_branch_unlocked(&self) -> io::Result<()> {
        if self.dir.exists() {
            let head_path = self.dir.join(HEAD_REF_FILE);
            if !head_path.exists() && self.list_unlocked()?.is_empty() {
                self.reset_to_unborn_default_branch_unlocked()?;
                self.clear_base_unlocked()?;
            }
            return Ok(());
        }
        self.reset_to_unborn_default_branch_unlocked()
    }

    fn reset_to_unborn_default_branch_unlocked(&self) -> io::Result<()> {
        fs::create_dir_all(self.branches_dir())?;
        self.write_ref_unlocked(&self.branch_path(DEFAULT_BRANCH_NAME), "")?;
        if let Err(error) = self.set_attached_head_unlocked(DEFAULT_BRANCH_NAME) {
            let _ = fs::remove_file(self.branch_path(DEFAULT_BRANCH_NAME));
            return Err(error);
        }
        Ok(())
    }

    /// Save the current session history as a checkpoint named `name`.
    /// Returns the checkpoint file path.
    pub(in crate::ai) fn save(&self, name: &str) -> io::Result<PathBuf> {
        self.save_with_message(name, None)
    }

    /// Save the current session history with an optional commit message.
    pub(in crate::ai) fn save_with_message(
        &self,
        name: &str,
        message: Option<&str>,
    ) -> io::Result<PathBuf> {
        let normalized_name = sanitize_name(name);
        if is_reserved_checkpoint_name(name) || is_reserved_checkpoint_name(&normalized_name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "'{normalized_name}' is reserved for a checkpoint pointer; \
                     pick another checkpoint name"
                ),
            ));
        }
        self.with_locked(|store| {
            if !store.session_file.exists() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "current session has no history yet; nothing to checkpoint",
                ));
            }

            let checkpoints = store.list_unlocked()?;
            let branches = store.list_branches_unlocked()?;
            if store
                .checkpoint_source_unlocked(&normalized_name)?
                .is_some()
            {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!(
                        "checkpoint '{normalized_name}' already exists; checkpoint commits are immutable"
                    ),
                ));
            }
            let parent = store.base_target_unlocked()?;
            let refs = store.capture_ref_snapshot_unlocked()?;
            let branch_growth = store.active_branch_growth_unlocked(&normalized_name)?;
            let current_size = checkpoints
                .iter()
                .fold(0u64, |total, checkpoint| {
                    total.saturating_add(checkpoint.storage_bytes)
                })
                .saturating_add(store.branch_storage_size_unlocked(&branches)?);
            validate_checkpoint_count(checkpoints.len(), MAX_CHECKPOINTS_PER_SESSION)?;
            let parent_base = parent
                .as_deref()
                .and_then(|name| store.snapshot_base(name));
            // On non-macOS targets, estimate materialized snapshot bytes before
            // staging so an oversized live asset tree fails before being copied.
            // When the full tree does not fit but the durable assets do, leave
            // the disposable scratch directory out instead of failing.
            #[cfg(not(target_os = "macos"))]
            let scope = preflight_checkpoint_storage(
                store,
                current_size,
                branch_growth,
                parent.as_deref(),
                parent_base.as_ref(),
                message,
                MAX_CHECKPOINT_STORAGE_BYTES,
            )?;
            #[cfg(target_os = "macos")]
            let scope = SnapshotScope::All;
            let staged = store.stage_generation(
                &normalized_name,
                parent.as_deref(),
                message,
                parent_base.as_ref(),
                scope,
            )?;
            let sqlite = staged.path.join(GENERATION_SQLITE_FILE);
            // Reading the count can create SQLite sidecars. Do it before sizing
            // so the cached storage includes every byte the generation keeps.
            let staged_messages = message_count_sqlite_read_only(&sqlite).ok();
            let sqlite_bytes = sqlite_storage_size(&sqlite)?;
            let logical_base = sqlite_bytes.saturating_add(staged.logical_asset_bytes);
            let storage_base = sqlite_bytes.saturating_add(staged.copied_asset_bytes);
            // Cache the size and message count in the staged manifest so later
            // `list` skips the recursive walk and the dirty check can skip
            // opening the snapshot SQLite on a count mismatch. Logical size is
            // displayed; storage size charges only bytes materialized instead
            // of COW-cloned from the live assets.
            let saved_at = read_generation_manifest(&staged.path)
                .and_then(|manifest| manifest.saved_at)
                .unwrap_or_else(unix_now_secs);
            let (manifest, _staged_size, staged_storage) = generation_manifest_with_sizes(
                parent.as_deref(),
                saved_at,
                logical_base,
                storage_base,
                staged_messages,
                message,
            );
            fs::write(staged.path.join(GENERATION_MANIFEST_FILE), manifest)?;
            let mut result = validate_checkpoint_budget(
                checkpoints.len(),
                false,
                current_size,
                0,
                staged_storage.saturating_add(branch_growth),
                MAX_CHECKPOINTS_PER_SESSION,
                MAX_CHECKPOINT_STORAGE_BYTES,
            )
            .and_then(|()| store.mark_generation_publish_ready(&staged.path))
            .and_then(|()| store.publish_generation(&normalized_name, &staged.path));
            if result.is_ok()
                && let Err(pointer_error) = store.advance_after_save_unlocked(&normalized_name)
            {
                result = match store.restore_ref_snapshot_unlocked(&refs) {
                    Ok(()) => {
                        let _ = fs::remove_dir_all(store.generation_dir(&normalized_name));
                        Err(pointer_error)
                    }
                    Err(restore_error) => Err(io::Error::other(format!(
                        "saved checkpoint '{normalized_name}' but failed to advance its ref ({pointer_error}) and failed to restore the previous refs ({restore_error})"
                    ))),
                };
            }
            if result.is_err() {
                let _ = fs::remove_dir_all(&staged.path);
            }
            result.map(|()| store.checkpoint_path(&normalized_name))
        })
    }

    /// List this session's checkpoints newest first by save timestamp, with
    /// filesystem-time fallbacks for older layouts. Size includes assets.
    pub(in crate::ai) fn list(&self) -> io::Result<Vec<CheckpointInfo>> {
        self.with_locked(|store| store.list_unlocked())
    }

    /// Best-effort completion refresh under one lock and one namespace scan,
    /// including refreshes that recover an interrupted checkpoint mutation.
    pub(in crate::ai) fn completion_names(&self) -> (Vec<String>, Vec<String>) {
        self.with_locked(|store| {
            let names = store
                .list_unlocked()
                .map(|checkpoints| checkpoints.into_iter().map(|cp| cp.name).collect())
                .unwrap_or_default();
            let branches = store
                .list_branches_unlocked()
                .map(|branches| branches.into_iter().map(|branch| branch.name).collect())
                .unwrap_or_default();
            Ok((names, branches))
        })
        .unwrap_or_default()
    }

    /// Roll the checkpoint named `name` back into the current session
    /// (overwrites the live history).
    pub(in crate::ai) fn rollback(&self, name: &str) -> io::Result<()> {
        let normalized_name = sanitize_name(name);
        self.with_locked(|store| {
            let refs = store.capture_ref_snapshot_unlocked()?;
            let old_head_raw = store.head_raw_unlocked()?;
            if let Err(error) = store.set_detached_current_unlocked(&normalized_name) {
                return match store.restore_ref_snapshot_unlocked(&refs) {
                    Ok(()) => Err(error),
                    Err(restore_error) => Err(io::Error::other(format!(
                        "failed to move HEAD to '{normalized_name}' ({error}) and failed to restore the previous refs ({restore_error})"
                    ))),
                };
            }
            if let Err(error) = store.restore_checkpoint_unlocked(&normalized_name) {
                return match store.restore_ref_snapshot_unlocked(&refs) {
                    Ok(()) => Err(error),
                    Err(restore_error) => Err(io::Error::other(format!(
                        "failed to restore checkpoint '{normalized_name}' ({error}) and failed to restore the previous refs ({restore_error})"
                    ))),
                };
            }
            store.record_previous_head_unlocked(old_head_raw.as_deref(), &normalized_name);
            Ok(())
        })
    }

    /// Create a movable branch pointer at `start`. When omitted, use the
    /// current HEAD state; only a detached/unset HEAD falls back to the live
    /// base. An attached unborn branch creates another unborn branch. Creating
    /// a branch never moves HEAD; checkout/switch owns that transition.
    pub(in crate::ai) fn create_branch(&self, name: &str, start: Option<&str>) -> io::Result<()> {
        let branch = sanitize_name(name);
        self.with_locked(|store| {
            let target = store.prepare_branch_unlocked(name, &branch, start)?;
            store.write_ref_unlocked(
                &store.branch_path(&branch),
                target.as_deref().unwrap_or_default(),
            )
        })
    }

    /// Validate branch creation and resolve its start without creating the
    /// requested branch.
    pub(in crate::ai) fn prepare_branch(
        &self,
        name: &str,
        start: Option<&str>,
    ) -> io::Result<Option<String>> {
        let branch = sanitize_name(name);
        self.with_locked(|store| store.prepare_branch_unlocked(name, &branch, start))
    }

    pub(in crate::ai) fn list_branches(&self) -> io::Result<Vec<CheckpointBranch>> {
        self.with_locked(|store| store.list_branches_unlocked())
    }

    /// Whether this session has checkpoint state that must survive empty-live
    /// session cleanup. The default unborn `main` scaffold alone is disposable.
    pub(in crate::ai) fn has_persisted_state(&self) -> io::Result<bool> {
        self.with_locked(|store| {
            if !store.list_unlocked()?.is_empty() {
                return Ok(true);
            }
            if store
                .list_branches_unlocked()?
                .iter()
                .any(|branch| branch.name != DEFAULT_BRANCH_NAME || branch.target.is_some())
            {
                return Ok(true);
            }

            let default_head = format!("{HEAD_BRANCH_PREFIX}{DEFAULT_BRANCH_NAME}");
            let head = Self::read_optional_ref_unlocked(&store.dir.join(HEAD_REF_FILE))?;
            if head.as_deref().is_some_and(|head| head != default_head) {
                return Ok(true);
            }
            Ok(
                Self::read_optional_ref_unlocked(&store.dir.join(BASE_REF_FILE))?.is_some()
                    || Self::read_optional_ref_unlocked(&store.dir.join(PREV_HEAD_REF_FILE))?
                        .is_some(),
            )
        })
    }

    /// Return a compact status label only when every displayed checkpoint ref
    /// resolves to a stored checkpoint object.
    pub(in crate::ai) fn current_status_label(&self) -> io::Result<Option<String>> {
        self.with_locked(|store| {
            let head = match store.head_state_unlocked()? {
                CheckpointHead::Detached(None) => match store.base_target_unlocked()? {
                    Some(base) if store.checkpoint_source_unlocked(&base)?.is_some() => {
                        CheckpointHead::Detached(Some(base))
                    }
                    _ => CheckpointHead::Detached(None),
                },
                head => head,
            };
            let target = match &head {
                CheckpointHead::Attached { target, .. } | CheckpointHead::Detached(target) => {
                    target.as_deref()
                }
            };
            if let Some(target) = target
                && store.checkpoint_source_unlocked(target)?.is_none()
            {
                return Ok(None);
            }
            Ok(checkpoint_status_label(&head))
        })
    }

    /// Delete a branch pointer without deleting its checkpoint history.
    pub(in crate::ai) fn delete_branch(&self, name: &str) -> io::Result<bool> {
        let branch = sanitize_name(name);
        self.with_locked(|store| {
            if store.aliases_default_branch_unlocked(&branch)? {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("cannot delete protected default branch '{DEFAULT_BRANCH_NAME}'"),
                ));
            }
            if store.head_branch_unlocked()?.as_deref() == Some(branch.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("cannot delete the checked-out branch '{branch}'"),
                ));
            }
            match fs::remove_file(store.branch_path(&branch)) {
                Ok(()) => Ok(true),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
                Err(error) => Err(error),
            }
        })
    }

    /// Attach HEAD to `name` without restoring its target. The caller must
    /// already have verified that the live history matches the branch target.
    pub(in crate::ai) fn attach_branch(&self, name: &str) -> io::Result<()> {
        let branch = sanitize_name(name);
        self.with_locked(|store| {
            store.branch_target_unlocked(&branch)?.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("branch '{branch}' not found"),
                )
            })?;
            let old_head_raw = store.head_raw_unlocked()?;
            store.set_attached_head_unlocked(&branch)?;
            let new_raw = format!("{HEAD_BRANCH_PREFIX}{branch}");
            store.record_previous_head_unlocked(old_head_raw.as_deref(), &new_raw);
            Ok(())
        })
    }

    /// Restore a branch target into the live session and attach HEAD to it.
    pub(in crate::ai) fn switch_branch(&self, name: &str) -> io::Result<()> {
        let branch = sanitize_name(name);
        self.with_locked(|store| {
            let target = store.branch_target_unlocked(&branch)?.ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("branch '{branch}' not found"))
            })?;
            let Some(target) = target else {
                if matches!(
                    store.head_state_unlocked()?,
                    CheckpointHead::Attached {
                        branch: current,
                        target: None,
                    } if current == branch
                ) {
                    return store.clear_base_unlocked();
                }
                let old_head_raw = store.head_raw_unlocked()?;
                let transaction = store.stage_empty_live_rollback()?;
                store.complete_live_rollback(&transaction)?;
                store.set_attached_head_unlocked(&branch)?;
                store.clear_base_unlocked()?;
                let new_raw = format!("{HEAD_BRANCH_PREFIX}{branch}");
                store.record_previous_head_unlocked(old_head_raw.as_deref(), &new_raw);
                return Ok(());
            };
            let previous = store.base_target_unlocked()?;
            let refs = store.capture_ref_snapshot_unlocked()?;
            let old_head_raw = store.head_raw_unlocked()?;
            store.restore_checkpoint_unlocked(&target)?;
            if let Err(error) = store
                .set_attached_head_unlocked(&branch)
                .and_then(|()| store.set_base_unlocked(&target))
            {
                let refs_error = store.restore_ref_snapshot_unlocked(&refs).err();
                let mut live_error = None;
                if let Some(previous) = previous {
                    live_error = store.restore_checkpoint_unlocked(&previous).err();
                }
                if refs_error.is_some() || live_error.is_some() {
                    return Err(io::Error::other(format!(
                        "failed to switch branch '{branch}' ({error}); ref rollback: {}; live rollback: {}",
                        refs_error
                            .map(|error| error.to_string())
                            .unwrap_or_else(|| "ok".to_string()),
                        live_error
                            .map(|error| error.to_string())
                            .unwrap_or_else(|| "ok".to_string())
                    )));
                }
                return Err(error);
            }
            let new_raw = format!("{HEAD_BRANCH_PREFIX}{branch}");
            store.record_previous_head_unlocked(old_head_raw.as_deref(), &new_raw);
            Ok(())
        })
    }

    /// Delete the checkpoint named `name`. Returns whether any file was
    /// actually deleted.
    pub(in crate::ai) fn delete(&self, name: &str) -> io::Result<bool> {
        let normalized_name = sanitize_name(name);
        self.with_locked(|store| {
            let branches = store.branches_pointing_to_unlocked(&normalized_name)?;
            if !branches.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "checkpoint '{normalized_name}' is referenced by branch{} {}; delete the branch first",
                        if branches.len() == 1 { "" } else { "es" },
                        branches.join(", ")
                    ),
                ));
            }
            let generation = store.generation_dir(&normalized_name);
            invalidate_checkpoint_read_cache(&store.dir, Some(&normalized_name));
            let mut deleted = false;
            match fs::remove_dir_all(generation) {
                Ok(()) => deleted = true,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            let deleted = store.remove_legacy_checkpoint(&normalized_name)? || deleted;
            if deleted {
                // Dropping history is only allowed through explicit delete:
                // when the deleted checkpoint was the HEAD target, drop the
                // pointer as well so it never dangles.
                store.clear_head_if_points_to_unlocked(&normalized_name)?;
                store.clear_previous_if_points_to_unlocked(&normalized_name)?;
                // The live base is intentionally left alone: the live history
                // still derives from the deleted checkpoint, so the next save
                // shows up as an orphan instead of a false root.
            }
            Ok(deleted)
        })
    }

    /// Delete this session's checkpoint generations and legacy files, then
    /// reset branches and HEAD to unborn `main`. The live history is untouched.
    /// Returns the number of checkpoints removed. The live-base pointer is
    /// kept on purpose, mirroring `delete`: the live history still derives
    /// from a now-deleted checkpoint, so the next save shows up as an
    /// orphan instead of a false root.
    pub(in crate::ai) fn clear(&self) -> io::Result<usize> {
        self.with_locked(|store| {
            let count = store.list_unlocked()?.len();
            invalidate_checkpoint_read_cache(&store.dir, None);
            for entry in fs::read_dir(&store.dir)? {
                let path = entry?.path();
                if path.file_name().and_then(|name| name.to_str()) == Some(BASE_REF_FILE) {
                    continue;
                }
                let remove_result = if path.is_dir() {
                    fs::remove_dir_all(&path)
                } else {
                    fs::remove_file(&path)
                };
                match remove_result {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            store.reset_to_unborn_default_branch_unlocked()?;
            Ok(count)
        })
    }

    /// Read the resolved HEAD checkpoint target.
    /// Returns `None` when HEAD has no target, including an unborn branch.
    pub(in crate::ai) fn head_target(&self) -> io::Result<Option<String>> {
        self.with_locked(|store| store.head_target_unlocked())
    }

    pub(in crate::ai) fn head_state(&self) -> io::Result<CheckpointHead> {
        self.with_locked(|store| store.head_state_unlocked())
    }

    /// Read the previous HEAD state for Git-style `switch -` / `checkout -`.
    /// Returns `None` until the first successful branch/checkout navigation.
    pub(in crate::ai) fn previous_head_state(&self) -> io::Result<Option<CheckpointHead>> {
        self.with_locked(|store| store.previous_head_state_unlocked())
    }

    /// Point HEAD at `name` (sanitized). Used to heal legacy or dangling
    /// pointers; normal save and restore operations move BASE and HEAD together.
    pub(in crate::ai) fn set_head(&self, name: &str) -> io::Result<()> {
        let normalized_name = sanitize_name(name);
        self.with_locked(|store| {
            fs::create_dir_all(&store.dir)?;
            fs::write(
                store.dir.join(HEAD_REF_FILE),
                format!("{normalized_name}\n"),
            )?;
            Ok(())
        })
    }

    fn head_target_unlocked(&self) -> io::Result<Option<String>> {
        match fs::read_to_string(self.dir.join(HEAD_REF_FILE)) {
            Ok(content) => {
                let target = content.trim().to_string();
                if target.is_empty() {
                    Ok(None)
                } else if let Some(branch) = target.strip_prefix(HEAD_BRANCH_PREFIX) {
                    Ok(self.branch_target_unlocked(branch)?.flatten())
                } else {
                    Ok(Some(target))
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn head_branch_unlocked(&self) -> io::Result<Option<String>> {
        match fs::read_to_string(self.dir.join(HEAD_REF_FILE)) {
            Ok(content) => Ok(content
                .trim()
                .strip_prefix(HEAD_BRANCH_PREFIX)
                .filter(|branch| !branch.is_empty())
                .map(str::to_string)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn head_state_unlocked(&self) -> io::Result<CheckpointHead> {
        if let Some(branch) = self.head_branch_unlocked()? {
            let target = self.branch_target_unlocked(&branch)?.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("HEAD points to missing branch '{branch}'"),
                )
            })?;
            Ok(CheckpointHead::Attached { branch, target })
        } else {
            Ok(CheckpointHead::Detached(self.head_target_unlocked()?))
        }
    }

    fn clear_head_if_points_to_unlocked(&self, normalized_name: &str) -> io::Result<()> {
        match self.head_target_unlocked()? {
            Some(target) if target == normalized_name => {
                match fs::remove_file(self.dir.join(HEAD_REF_FILE)) {
                    Ok(()) => Ok(()),
                    Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
                    Err(err) => Err(err),
                }
            }
            _ => Ok(()),
        }
    }

    /// Read the resolved HEAD target, falling back to the live-base pointer
    /// when HEAD has no target. The base may name a deleted checkpoint so the
    /// next save preserves orphan lineage.
    pub(in crate::ai) fn base_target(&self) -> io::Result<Option<String>> {
        self.with_locked(|store| store.base_target_unlocked())
    }

    fn base_target_unlocked(&self) -> io::Result<Option<String>> {
        if let Some(target) = self.head_target_unlocked()? {
            return Ok(Some(target));
        }
        match fs::read_to_string(self.dir.join(BASE_REF_FILE)) {
            Ok(content) => {
                let target = content.trim().to_string();
                if target.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(target))
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn set_base_unlocked(&self, normalized_name: &str) -> io::Result<()> {
        self.write_ref_unlocked(&self.dir.join(BASE_REF_FILE), normalized_name)
    }

    fn clear_base_unlocked(&self) -> io::Result<()> {
        match fs::remove_file(self.dir.join(BASE_REF_FILE)) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err),
        }
    }

    fn set_detached_current_unlocked(&self, normalized_name: &str) -> io::Result<()> {
        self.write_ref_unlocked(&self.dir.join(HEAD_REF_FILE), normalized_name)?;
        self.set_base_unlocked(normalized_name)
    }

    fn set_attached_head_unlocked(&self, branch: &str) -> io::Result<()> {
        self.write_ref_unlocked(
            &self.dir.join(HEAD_REF_FILE),
            &format!("{HEAD_BRANCH_PREFIX}{branch}"),
        )
    }

    fn write_ref_unlocked(&self, path: &Path, value: &str) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temp = path.with_extension(format!("tmp-{}", std::process::id()));
        fs::write(&temp, format!("{value}\n"))?;
        match fs::rename(&temp, path) {
            Ok(()) => Ok(()),
            Err(error) => {
                let _ = fs::remove_file(temp);
                Err(error)
            }
        }
    }

    fn read_optional_ref_unlocked(path: &Path) -> io::Result<Option<String>> {
        match fs::read_to_string(path) {
            Ok(content) => Ok(Some(content.trim().to_string())),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Raw `HEAD.ref` content (`ref: branches/<name>` when attached).
    fn head_raw_unlocked(&self) -> io::Result<Option<String>> {
        match Self::read_optional_ref_unlocked(&self.dir.join(HEAD_REF_FILE))? {
            Some(raw) if !raw.is_empty() => Ok(Some(raw)),
            _ => Ok(None),
        }
    }

    fn previous_head_state_unlocked(&self) -> io::Result<Option<CheckpointHead>> {
        let raw = match Self::read_optional_ref_unlocked(&self.dir.join(PREV_HEAD_REF_FILE))? {
            Some(raw) if !raw.is_empty() => raw,
            _ => return Ok(None),
        };
        if let Some(branch) = raw.strip_prefix(HEAD_BRANCH_PREFIX) {
            // A deleted branch still reports its name so the caller can say
            // where `-` used to point instead of pretending nothing happened.
            let target = match self.branch_target_unlocked(branch)? {
                Some(target) => target,
                None => None,
            };
            return Ok(Some(CheckpointHead::Attached {
                branch: branch.to_string(),
                target,
            }));
        }
        Ok(Some(CheckpointHead::Detached(Some(raw))))
    }

    /// Remember `old_raw` as the previous HEAD, but only when it differs from
    /// the new raw HEAD value: no-op navigations must not clobber `-`.
    /// A missing old value means there is nothing to go back to, so the
    /// previous pointer is left untouched.
    /// This auxiliary navigation record is best-effort: HEAD and live history
    /// have already committed, so failure must not report a failed checkout.
    /// Atomic ref writes preserve the old pointer on failure; `-` may stay stale.
    fn record_previous_head_unlocked(&self, old_raw: Option<&str>, new_raw: &str) {
        if let Some(old) = old_raw.filter(|old| !old.is_empty() && *old != new_raw) {
            let _ = self.write_ref_unlocked(&self.dir.join(PREV_HEAD_REF_FILE), old);
        }
    }

    /// Drop the previous pointer when it resolves to the deleted checkpoint.
    /// A previous attached branch is left alone: the caller reports the
    /// dangling branch by name instead.
    fn clear_previous_if_points_to_unlocked(&self, normalized_name: &str) -> io::Result<()> {
        let previous_points_here = matches!(self.previous_head_state_unlocked()?, Some(CheckpointHead::Detached(Some(target))) if target == normalized_name);
        if previous_points_here {
            match fs::remove_file(self.dir.join(PREV_HEAD_REF_FILE)) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    fn capture_ref_snapshot_unlocked(&self) -> io::Result<RefSnapshot> {
        let head_path = self.dir.join(HEAD_REF_FILE);
        let head = Self::read_optional_ref_unlocked(&head_path)?;
        let base = Self::read_optional_ref_unlocked(&self.dir.join(BASE_REF_FILE))?;
        let branch = head
            .as_deref()
            .and_then(|value| value.strip_prefix(HEAD_BRANCH_PREFIX))
            .map(|name| {
                let path = self.branch_path(name);
                Self::read_optional_ref_unlocked(&path).map(|value| (path, value))
            })
            .transpose()?;
        Ok(RefSnapshot { head, base, branch })
    }

    fn restore_optional_ref_unlocked(&self, path: &Path, value: Option<&str>) -> io::Result<()> {
        match value {
            Some(value) => self.write_ref_unlocked(path, value),
            None => match fs::remove_file(path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(error),
            },
        }
    }

    fn restore_ref_snapshot_unlocked(&self, refs: &RefSnapshot) -> io::Result<()> {
        if let Some((path, value)) = &refs.branch {
            self.restore_optional_ref_unlocked(path, value.as_deref())?;
        }
        self.restore_optional_ref_unlocked(&self.dir.join(HEAD_REF_FILE), refs.head.as_deref())?;
        self.restore_optional_ref_unlocked(&self.dir.join(BASE_REF_FILE), refs.base.as_deref())
    }

    fn active_branch_growth_unlocked(&self, target: &str) -> io::Result<u64> {
        let Some(branch) = self.head_branch_unlocked()? else {
            return Ok(0);
        };
        let old_size = fs::metadata(self.branch_path(&branch))
            .map(|metadata| metadata.len())
            .or_else(|error| {
                if error.kind() == io::ErrorKind::NotFound {
                    Ok(0)
                } else {
                    Err(error)
                }
            })?;
        Ok((target.len().saturating_add(1) as u64).saturating_sub(old_size))
    }

    fn advance_after_save_unlocked(&self, normalized_name: &str) -> io::Result<()> {
        if let Some(branch) = self.head_branch_unlocked()? {
            self.write_ref_unlocked(&self.branch_path(&branch), normalized_name)?;
        } else {
            self.write_ref_unlocked(&self.dir.join(HEAD_REF_FILE), normalized_name)?;
        }
        self.set_base_unlocked(normalized_name)
    }

    /// The outer option reports whether the branch exists; the inner option
    /// is its checkpoint target (`None` for an unborn branch).
    fn branch_target_unlocked(&self, branch: &str) -> io::Result<Option<Option<String>>> {
        match fs::read_to_string(self.branch_path(branch)) {
            Ok(content) => {
                let target = content.trim().to_string();
                if target.is_empty() {
                    Ok(Some(None))
                } else {
                    Ok(Some(Some(target)))
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn list_branches_unlocked(&self) -> io::Result<Vec<CheckpointBranch>> {
        let mut branches = Vec::new();
        let entries = match fs::read_dir(self.branches_dir()) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(branches),
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            let target = fs::read_to_string(entry.path())?.trim().to_string();
            let target = (!target.is_empty()).then_some(target);
            let is_dangling = match target.as_deref() {
                Some(target) => self.checkpoint_source_unlocked(target)?.is_none(),
                None => false,
            };
            branches.push(CheckpointBranch {
                name,
                target,
                is_dangling,
            });
        }
        branches.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(branches)
    }

    fn branches_pointing_to_unlocked(&self, target: &str) -> io::Result<Vec<String>> {
        Ok(self
            .list_branches_unlocked()?
            .into_iter()
            .filter(|branch| branch.target.as_deref() == Some(target))
            .map(|branch| branch.name)
            .collect())
    }

    fn branch_storage_size_unlocked(&self, branches: &[CheckpointBranch]) -> io::Result<u64> {
        branches.iter().try_fold(0u64, |total, branch| {
            Ok(total.saturating_add(fs::metadata(self.branch_path(&branch.name))?.len()))
        })
    }

    fn prepare_branch_unlocked(
        &self,
        name: &str,
        branch: &str,
        start: Option<&str>,
    ) -> io::Result<Option<String>> {
        if is_reserved_checkpoint_name(name) || is_reserved_checkpoint_name(branch) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("'{branch}' is reserved and cannot be used as a branch name"),
            ));
        }
        if self.branch_path(branch).exists() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("branch '{branch}' already exists"),
            ));
        }
        let target = match start {
            Some(start) => Some(self.resolve_revision_unlocked(start)?),
            None => match self.head_state_unlocked()? {
                CheckpointHead::Attached { target, .. } => target,
                CheckpointHead::Detached(Some(target)) => Some(target),
                CheckpointHead::Detached(None) => self.base_target_unlocked()?,
            },
        };
        if let Some(target) = target.as_deref()
            && self.checkpoint_source_unlocked(target)?.is_none()
        {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("cannot create branch '{branch}': checkpoint '{target}' does not exist"),
            ));
        }
        let checkpoints = self.list_unlocked()?;
        let branches = self.list_branches_unlocked()?;
        validate_checkpoint_budget(
            checkpoints.len().saturating_add(branches.len()),
            false,
            checkpoints
                .iter()
                .fold(0u64, |total, checkpoint| {
                    total.saturating_add(checkpoint.storage_bytes)
                })
                .saturating_add(self.branch_storage_size_unlocked(&branches)?),
            0,
            target
                .as_ref()
                .map_or(1, |target| target.len().saturating_add(1)) as u64,
            MAX_CHECKPOINTS_PER_SESSION,
            MAX_CHECKPOINT_STORAGE_BYTES,
        )?;
        Ok(target)
    }

    fn resolve_revision_unlocked(&self, name: &str) -> io::Result<String> {
        let normalized = sanitize_name(name);
        if let Some(target) = self.branch_target_unlocked(&normalized)? {
            let target = target.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("branch '{normalized}' has no checkpoint yet"),
                )
            })?;
            if self.checkpoint_source_unlocked(&target)?.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("branch '{normalized}' points to missing checkpoint '{target}'"),
                ));
            }
            return Ok(target);
        }
        if self.checkpoint_source_unlocked(&normalized)?.is_some() {
            return Ok(normalized);
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("checkpoint or branch '{normalized}' not found"),
        ))
    }

    fn restore_checkpoint_unlocked(&self, normalized_name: &str) -> io::Result<()> {
        let Some(source) = self.checkpoint_source_unlocked(normalized_name)? else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("checkpoint '{normalized_name}' not found"),
            ));
        };
        invalidate_checkpoint_read_cache(&self.dir, Some(normalized_name));
        match source {
            CheckpointSource::Legacy { sqlite } => {
                if let Some(parent) = self.session_file.parent() {
                    fs::create_dir_all(parent)?;
                }
                restore_sqlite_after_rollback(&sqlite, &self.session_file)
            }
            CheckpointSource::Generation { sqlite, .. } => {
                let transaction = self.stage_live_rollback(&sqlite, Some(normalized_name))?;
                self.complete_live_rollback(&transaction)
            }
        }
    }

    /// Read the recorded parent of one generation directory: `None` when the
    /// checkpoint predates parent tracking (v1 manifest) or the manifest is
    /// missing/unparseable; otherwise the v2 parent (`None` for a root).
    fn generation_parent_unlocked(
        &self,
        normalized_name: &str,
    ) -> io::Result<Option<Option<String>>> {
        Ok(read_generation_parent(
            &self.generation_dir(normalized_name),
        ))
    }

    /// Recover unfinished live rollbacks at startup and before every
    /// checkpoint operation.
    pub(super) fn recover(&self) -> io::Result<()> {
        self.with_locked(|_| Ok(()))
    }

    fn with_locked<T>(&self, operation: impl FnOnce(&Self) -> io::Result<T>) -> io::Result<T> {
        with_checkpoint_lock(&self.dir, || {
            let mut entries = checkpoint_directory_entries(&self.dir)?;
            self.recover_live_rollbacks_unlocked(&mut entries)?;
            self.recover_incomplete_generations_unlocked(&mut entries)?;
            let store = Self {
                directory_entries: Some(entries),
                ..self.clone()
            };
            store.initialize_default_branch_unlocked()?;
            operation(&store)
        })
    }

    /// Whether the live canonical messages match the named checkpoint.
    /// Runtime-owned assets may be compacted, archived, or regenerated without
    /// adding a turn, so asset-directory drift must not mint an auto checkpoint.
    /// The checkpoint database opens read-only. Missing checkpoints return
    /// `Ok(false)`; I/O errors pass through so the caller can
    /// fall back to preserving (fail safe, never fail lossy).
    pub(in crate::ai) fn live_matches_checkpoint(
        &self,
        live: &[Message],
        name: &str,
    ) -> io::Result<bool> {
        self.with_locked(|store| store.live_matches_checkpoint_unlocked(live, name))
    }

    /// Whether live canonical messages still match the last restored or saved
    /// checkpoint. An unborn history is clean only while it remains empty.
    pub(in crate::ai) fn live_matches_base(&self, live: &[Message]) -> io::Result<bool> {
        self.with_locked(|store| {
            store
                .live_matches_base_unlocked(live, None)
                .map(|(matches, _)| matches)
        })
    }

    /// Retain the diff from a full BASE comparison when BASE is also the switch target.
    /// Count mismatches still avoid reading the checkpoint messages; callers compute
    /// the target diff separately when no full comparison was needed.
    pub(in crate::ai) fn live_matches_base_with_target_diff(
        &self,
        live: &[Message],
        target: &str,
    ) -> io::Result<(bool, Option<(usize, usize)>)> {
        self.with_locked(|store| store.live_matches_base_unlocked(live, Some(target)))
    }

    fn live_matches_base_unlocked(
        &self,
        live: &[Message],
        diff_target: Option<&str>,
    ) -> io::Result<(bool, Option<(usize, usize)>)> {
        if matches!(
            self.head_state_unlocked()?,
            CheckpointHead::Attached { target: None, .. }
        ) {
            return Ok((live.is_empty(), None));
        }
        let Some(base) = self.base_target_unlocked()? else {
            return Ok((live.is_empty(), None));
        };
        let (matches, diff) = self.live_matches_checkpoint_and_diff_unlocked(live, &base)?;
        let diff = diff.filter(|_| diff_target.is_some_and(|target| sanitize_name(target) == base));
        Ok((matches, diff))
    }

    /// Summary of what switching to `name` would replace.
    /// Returns `(target_len, common_prefix_len)` where the prefix is the
    /// leading run of identical canonical messages shared by live and the
    /// target. Callers derive dropped as `live.len() - common` so prompts
    /// report messages actually lost instead of the live total. Returns
    /// `Ok(None)` when the target does not exist.
    pub(in crate::ai) fn checkpoint_live_diff(
        &self,
        live: &[Message],
        name: &str,
    ) -> io::Result<Option<(usize, usize)>> {
        self.with_locked(|store| store.checkpoint_live_diff_unlocked(live, name))
    }

    fn checkpoint_live_diff_unlocked(
        &self,
        live: &[Message],
        name: &str,
    ) -> io::Result<Option<(usize, usize)>> {
        let normalized = sanitize_name(name);
        let Some(source) = self.checkpoint_source_unlocked(&normalized)? else {
            return Ok(None);
        };
        let sqlite = match &source {
            CheckpointSource::Generation { sqlite, .. } | CheckpointSource::Legacy { sqlite } => {
                sqlite
            }
        };
        let target = read_all_messages_sqlite_read_only(sqlite)?;
        Ok(Some(Self::canonical_message_diff(live, &target)))
    }

    fn live_matches_checkpoint_unlocked(&self, live: &[Message], name: &str) -> io::Result<bool> {
        self.live_matches_checkpoint_and_diff_unlocked(live, name)
            .map(|(matches, _)| matches)
    }

    fn live_matches_checkpoint_and_diff_unlocked(
        &self,
        live: &[Message],
        name: &str,
    ) -> io::Result<(bool, Option<(usize, usize)>)> {
        let normalized = sanitize_name(name);
        // Manifest count first: avoids opening the snapshot SQLite entirely
        // when a new turn already proves dirty. Falls back below for
        // pre-caching manifests and legacy layouts.
        if generation_is_ready(&self.generation_dir(&normalized))
            && let Some(cached) = read_generation_manifest(&self.generation_dir(&normalized))
                .and_then(|manifest| manifest.message_count)
            && cached != live.len()
        {
            return Ok((false, None));
        }
        let Some(source) = self.checkpoint_source_unlocked(&normalized)? else {
            return Ok((false, None));
        };
        let sqlite = match &source {
            CheckpointSource::Generation { sqlite, .. } | CheckpointSource::Legacy { sqlite } => {
                sqlite
            }
        };
        // Fast path like `git diff --quiet`: a count mismatch already proves
        // dirty without deserializing every row. Fail open to the full compare
        // when the count query itself fails (missing table, corrupt DB).
        if let Ok(count) = message_count_sqlite_read_only(sqlite)
            && count != live.len()
        {
            return Ok((false, None));
        }
        let target = read_all_messages_sqlite_read_only(sqlite)?;
        let (target_len, common) = Self::canonical_message_diff(live, &target);
        // Equal lengths and a prefix covering both histories preserve full decoded
        // Message equality, including tool calls and runtime reasoning metadata.
        Ok((
            common == target_len && common == live.len(),
            Some((target_len, common)),
        ))
    }

    fn canonical_message_diff(live: &[Message], target: &[Message]) -> (usize, usize) {
        let common = live
            .iter()
            .zip(target.iter())
            .take_while(|(a, b)| a == b)
            .count();
        (target.len(), common)
    }

    fn list_unlocked(&self) -> io::Result<Vec<CheckpointInfo>> {
        let entries = match &self.directory_entries {
            Some(entries) => Arc::clone(entries),
            None => checkpoint_directory_entries(&self.dir)?,
        };
        let mut out: Vec<(CheckpointInfo, Option<Option<String>>)> = Vec::new();
        let mut legacy_entries = Vec::new();
        for entry in entries.iter() {
            // Recovery namespaces never reach metadata reads or completion.
            if entry.name.starts_with('.') {
                continue;
            }
            let path = self.dir.join(&entry.name);
            let metadata = match fs::symlink_metadata(&path) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if metadata.is_dir() {
                let manifest_metadata = match fs::metadata(path.join(GENERATION_MANIFEST_FILE)) {
                    Ok(metadata) if metadata.is_file() => metadata,
                    _ => continue,
                };
                if !path.join(GENERATION_SQLITE_FILE).is_file()
                    || !path.join(GENERATION_ASSETS_DIR).is_dir()
                {
                    continue;
                }
                // `None` here means pre-tracking (v1); the save-order fallback
                // below fills it in after sorting. SQLite sidecars can change
                // directory mtime without a new save, so prefer the manifest's
                // save timestamp. Older manifests fall back to the manifest
                // file mtime, then the directory mtime.
                let known =
                    read_generation_manifest_with_metadata(&path, &metadata, &manifest_metadata);
                let manifest_mtime = manifest_metadata
                    .modified()
                    .ok()
                    .map(DateTime::<Local>::from);
                let mtime = metadata.modified().ok().map(DateTime::<Local>::from);
                // Prefer the size cached at save time; only pre-caching
                // generations pay the recursive walk.
                let size_bytes = match known.as_ref().and_then(|manifest| manifest.size_bytes) {
                    Some(cached) => cached,
                    None => directory_storage_size(&path)?,
                };
                let storage_bytes = known
                    .as_ref()
                    .and_then(|manifest| manifest.storage_bytes)
                    .unwrap_or(size_bytes);
                let message = known.as_ref().and_then(|manifest| manifest.message.clone());
                out.push((
                    CheckpointInfo {
                        name: entry.name.clone(),
                        message,
                        modified_local: manifest_saved_time(known.as_ref())
                            .or(manifest_mtime)
                            .or(mtime),
                        size_bytes,
                        storage_bytes,
                        parent: None,
                    },
                    known.map(|manifest| manifest.parent),
                ));
            } else if metadata.is_file()
                && path.extension().and_then(|s| s.to_str()) == Some("sqlite")
            {
                legacy_entries.push((path, metadata));
            }
        }
        for (path, metadata) in legacy_entries {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if out.iter().any(|checkpoint| checkpoint.0.name == stem) {
                continue;
            }
            let size_bytes =
                checkpoint_storage_size(&path, &self.legacy_checkpoint_assets_path(stem))?;
            out.push((
                CheckpointInfo {
                    name: stem.to_string(),
                    message: None,
                    modified_local: metadata.modified().ok().map(DateTime::<Local>::from),
                    size_bytes,
                    storage_bytes: size_bytes,
                    parent: None,
                },
                None,
            ));
        }
        // Newest-first; break timestamp ties by name so the order stays
        // deterministic (and matches timestamped `auto-*` names) instead of
        // depending on directory read order.
        out.sort_by(|a, b| {
            b.0.modified_local
                .cmp(&a.0.modified_local)
                .then_with(|| b.0.name.cmp(&a.0.name))
        });
        // Recorded v2 parent links win; invalid self-links become roots.
        // Pre-tracking snapshots have no lineage on disk, so they
        // chain in save order and the tree still reads top-down.
        let names: Vec<String> = out.iter().map(|(cp, _)| cp.name.clone()).collect();
        for (index, (cp, known)) in out.iter_mut().enumerate() {
            cp.parent = match known {
                Some(Some(parent)) if parent == &cp.name => None,
                Some(Some(parent)) => Some(parent.clone()),
                Some(None) => None,
                None => names.get(index + 1).cloned(),
            };
        }
        Ok(out.into_iter().map(|(cp, _)| cp).collect())
    }

    fn checkpoint_source_unlocked(&self, name: &str) -> io::Result<Option<CheckpointSource>> {
        let generation = self.generation_dir(name);
        if generation_is_ready(&generation) {
            return Ok(Some(CheckpointSource::Generation {
                sqlite: generation.join(GENERATION_SQLITE_FILE),
                assets: generation.join(GENERATION_ASSETS_DIR),
            }));
        }
        let legacy = self.legacy_checkpoint_path(name);
        if legacy.exists() {
            return Ok(Some(CheckpointSource::Legacy { sqlite: legacy }));
        }
        Ok(None)
    }

    /// Check generation readiness or legacy snapshot existence after recovery,
    /// without collecting listing metadata or calculating checkpoint sizes.
    pub(in crate::ai) fn checkpoint_exists(&self, name: &str) -> io::Result<bool> {
        let normalized = sanitize_name(name);
        self.with_locked(|store| Ok(store.checkpoint_source_unlocked(&normalized)?.is_some()))
    }

    fn checkpoint_storage_size_for_name(&self, name: &str) -> io::Result<u64> {
        let generation = self.generation_dir(name);
        let mut size = if generation_is_ready(&generation) {
            directory_storage_size(&generation)?
        } else {
            0
        };
        size = size.saturating_add(checkpoint_storage_size(
            &self.legacy_checkpoint_path(name),
            &self.legacy_checkpoint_assets_path(name),
        )?);
        Ok(size)
    }

    fn snapshot_base(&self, name: &str) -> Option<SnapshotBase> {
        let generation = self.generation_dir(name);
        if !generation_is_ready(&generation) {
            return None;
        }
        Some(SnapshotBase {
            assets: generation.join(GENERATION_ASSETS_DIR),
            index: read_asset_index(&generation.join(GENERATION_ASSET_INDEX_FILE))
                .unwrap_or_default(),
        })
    }

    fn stage_generation(
        &self,
        name: &str,
        parent: Option<&str>,
        message: Option<&str>,
        parent_assets: Option<&SnapshotBase>,
        scope: SnapshotScope,
    ) -> io::Result<StagedGeneration> {
        fs::create_dir_all(&self.dir)?;
        let staged = self.dir.join(format!(
            ".{name}{GENERATION_STAGE_MARKER}{}",
            uuid::Uuid::new_v4()
        ));
        let result = (|| {
            fs::create_dir_all(&staged)?;
            backup_sqlite(&self.session_file, &staged.join(GENERATION_SQLITE_FILE))?;
            let copy = copy_directory_snapshot(
                &self.session_assets,
                &staged.join(GENERATION_ASSETS_DIR),
                &staged.join(GENERATION_ASSET_INDEX_FILE),
                parent_assets,
                scope,
            )?;
            if scope == SnapshotScope::DurableOnly {
                fs::write(staged.join(GENERATION_SCRATCH_OMITTED_MARKER), b"")?;
            }
            fs::write(
                staged.join(GENERATION_MANIFEST_FILE),
                generation_manifest_body(parent, unix_now_secs(), None, None, None, message),
            )?;
            Ok(copy)
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&staged);
        }
        result.map(|copy| StagedGeneration {
            path: staged,
            copied_asset_bytes: copy.copied,
            logical_asset_bytes: copy.logical,
        })
    }

    fn publish_generation(&self, name: &str, staged: &Path) -> io::Result<()> {
        invalidate_checkpoint_read_cache(&self.dir, Some(name));
        let destination = self.generation_dir(name);
        let previous = self.dir.join(format!(
            ".{name}{GENERATION_PREVIOUS_MARKER}{}",
            uuid::Uuid::new_v4()
        ));
        let had_previous = destination.exists();
        if had_previous {
            fs::rename(&destination, &previous)?;
        }
        if let Err(error) = fs::rename(staged, &destination) {
            if had_previous {
                let _ = fs::rename(&previous, &destination);
            }
            return Err(error);
        }
        if had_previous {
            let _ = fs::remove_dir_all(previous);
        }
        let _ = fs::remove_dir(destination.join(GENERATION_PUBLISH_READY_MARKER));
        // The new generation is now the single source of truth; the legacy
        // layout is only kept for compatible reads. A later cleanup failure
        // cannot break the published checkpoint; the next lock-held operation
        // reaps it again.
        let _ = self.remove_legacy_checkpoint(name);
        Ok(())
    }

    fn mark_generation_publish_ready(&self, staged: &Path) -> io::Result<()> {
        // Directory creation atomically publishes the approval after quota
        // validation. Recovery can distinguish it from an earlier interrupted
        // stage without adding bytes to the checkpoint's quota accounting.
        fs::create_dir(staged.join(GENERATION_PUBLISH_READY_MARKER))
    }

    fn remove_legacy_checkpoint(&self, name: &str) -> io::Result<bool> {
        let path = self.legacy_checkpoint_path(name);
        let assets = self.legacy_checkpoint_assets_path(name);
        let mut deleted = false;
        match fs::remove_file(&path) {
            Ok(()) => deleted = true,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        for suffix in SQLITE_SIDECAR_SUFFIXES {
            let sidecar = PathBuf::from(format!("{}{}", path.display(), suffix));
            match fs::remove_file(sidecar) {
                Ok(()) => deleted = true,
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
        match fs::remove_dir_all(&assets) {
            Ok(()) => deleted = true,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        Ok(deleted)
    }

    fn stage_empty_live_rollback(&self) -> io::Result<PathBuf> {
        fs::create_dir_all(&self.dir)?;
        let transaction = self
            .dir
            .join(format!("{LIVE_ROLLBACK_PREFIX}{}", uuid::Uuid::new_v4()));
        let result = (|| {
            let new_state = transaction.join("new");
            fs::create_dir_all(new_state.join(GENERATION_ASSETS_DIR))?;
            let sqlite = new_state.join(GENERATION_SQLITE_FILE);
            if self.session_file.is_file() {
                backup_sqlite(&self.session_file, &sqlite)?;
            }
            let cleared = clear_session_history_sqlite(&sqlite);
            // The clear hands its connection back to the process-wide write
            // pool. A cached handle keeps the staged DB's `-wal`/`-shm` on
            // disk, which makes `restore_staged_sqlite_after_rollback` skip the
            // clonefile fast path, and it pins the staging inode after cleanup.
            // Close it while the staged file is still the one at this path.
            close_cached_write_conn(&sqlite);
            cleared?;
            fs::write(
                transaction.join(LIVE_ROLLBACK_MANIFEST),
                b"commit\nsource: -\n",
            )?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&transaction);
        }
        result.map(|()| transaction)
    }

    fn stage_live_rollback(&self, sqlite: &Path, source_name: Option<&str>) -> io::Result<PathBuf> {
        // Only the SQLite snapshot is staged: generation assets are immutable,
        // so `complete_live_rollback` restores them from the source generation
        // (recorded in the manifest) instead of paying a second full-tree copy
        // checkpoint -> txn.
        fs::create_dir_all(&self.dir)?;
        let transaction = self
            .dir
            .join(format!("{LIVE_ROLLBACK_PREFIX}{}", uuid::Uuid::new_v4()));
        let result = (|| {
            let new_state = transaction.join("new");
            fs::create_dir_all(&new_state)?;
            backup_sqlite(sqlite, &new_state.join(GENERATION_SQLITE_FILE))?;
            let source_line = match source_name {
                Some(name) => format!("commit\nsource: {name}\n"),
                None => "commit\nsource: -\n".to_string(),
            };
            fs::write(transaction.join(LIVE_ROLLBACK_MANIFEST), source_line)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&transaction);
        }
        result.map(|()| transaction)
    }

    fn complete_live_rollback(&self, transaction: &Path) -> io::Result<()> {
        let new_state = transaction.join("new");
        let sqlite = new_state.join(GENERATION_SQLITE_FILE);
        let staged_assets = new_state.join(GENERATION_ASSETS_DIR);
        let transaction_id = live_rollback_transaction_id(transaction)?;
        if !live_rollback_is_ready(transaction) {
            return Err(io::Error::other(format!(
                "incomplete checkpoint rollback transaction: {}",
                transaction.display()
            )));
        }
        invalidate_checkpoint_read_cache(&self.dir, None);
        if live_rollback_transaction_is_published(&self.session_file, &transaction_id)? {
            // Assets are restored before the marker-bearing SQLite DB is
            // published, so a matching marker means only cleanup remains.
            // Replaying either state would clobber post-rollback writes.
            cleanup_live_rollback_transaction(transaction);
            return Ok(());
        }
        if let Some(parent) = self.session_file.parent() {
            fs::create_dir_all(parent)?;
        }
        // Assets come straight from the source generation (immutable), not via
        // the transaction copy. Old transactions without a `source:` line keep
        // restoring from their staged copy; `source: -` means an empty target
        // and skips the restore (same no-op as restoring an empty dir).
        match live_rollback_source_name(transaction)? {
            Some(name) => {
                let generation = self.generation_dir(&name);
                let source_assets = generation.join(GENERATION_ASSETS_DIR);
                if generation_is_ready(&generation) {
                    let index = read_asset_index(&generation.join(GENERATION_ASSET_INDEX_FILE));
                    restore_checkpoint_assets(
                        &source_assets,
                        &self.session_assets,
                        index.as_ref(),
                    )?;
                } else if staged_assets.is_dir() {
                    restore_checkpoint_assets(&staged_assets, &self.session_assets, None)?;
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("checkpoint '{name}' not found"),
                    ));
                }
            }
            None if staged_assets.is_dir() => {
                restore_checkpoint_assets(&staged_assets, &self.session_assets, None)?;
            }
            None => {}
        }
        restore_staged_sqlite_after_rollback(&sqlite, &self.session_file, &transaction_id)?;
        cleanup_live_rollback_transaction(transaction);
        Ok(())
    }

    fn recover_live_rollbacks_unlocked(
        &self,
        entries: &mut CheckpointDirectoryEntries,
    ) -> io::Result<()> {
        let transactions: Vec<_> = entries
            .iter()
            .filter(|entry| {
                entry.file_type.is_dir() && entry.name.starts_with(LIVE_ROLLBACK_PREFIX)
            })
            .map(|entry| self.dir.join(&entry.name))
            .collect();
        for path in transactions {
            if live_rollback_is_ready(&path) {
                self.complete_live_rollback(&path)?;
            } else {
                // Staging writes the manifest last and cannot begin a SQLite
                // replacement until the staged source is complete. A malformed
                // directory therefore has no rollback to resume and must not
                // block every later checkpoint operation.
                fs::remove_dir_all(&path)?;
            }
            // A failed best-effort cleanup must remain discoverable next time.
            if !path.exists() {
                update_checkpoint_directory_entry(&self.dir, entries, &path, None);
            }
        }
        Ok(())
    }

    fn recover_incomplete_generations_unlocked(
        &self,
        entries: &mut CheckpointDirectoryEntries,
    ) -> io::Result<()> {
        let mut staged = Vec::new();
        let mut previous = Vec::new();
        for entry in entries.iter() {
            if !entry.file_type.is_dir() {
                continue;
            }
            let name = entry.name.as_str();
            if let Some(base) = staged_generation_base(name, GENERATION_STAGE_MARKER) {
                staged.push((base.to_string(), self.dir.join(name)));
            } else if let Some(base) = staged_generation_base(name, GENERATION_PREVIOUS_MARKER) {
                previous.push((base.to_string(), self.dir.join(name)));
            }
        }

        for (name, stage) in staged {
            if !generation_is_ready(&stage) || !generation_is_publish_ready(&stage) {
                fs::remove_dir_all(&stage)?;
                update_checkpoint_directory_entry(&self.dir, entries, &stage, None);
                continue;
            }
            let destination = self.generation_dir(&name);
            if destination.exists() {
                fs::remove_dir_all(&stage)?;
                update_checkpoint_directory_entry(&self.dir, entries, &stage, None);
                continue;
            }
            fs::rename(&stage, &destination)?;
            update_checkpoint_directory_entry(&self.dir, entries, &stage, Some(&destination));
            let _ = fs::remove_dir(destination.join(GENERATION_PUBLISH_READY_MARKER));
            if let Some(index) = previous
                .iter()
                .position(|(previous_name, _)| previous_name == &name)
            {
                let (_, old) = previous.swap_remove(index);
                if fs::remove_dir_all(&old).is_ok() {
                    update_checkpoint_directory_entry(&self.dir, entries, &old, None);
                }
            }
        }

        for (name, old) in previous {
            let destination = self.generation_dir(&name);
            if destination.exists() {
                fs::remove_dir_all(&old)?;
                update_checkpoint_directory_entry(&self.dir, entries, &old, None);
            } else {
                fs::rename(&old, &destination)?;
                update_checkpoint_directory_entry(&self.dir, entries, &old, Some(&destination));
            }
        }

        // Once a generation is published, leftover legacy `.sqlite` / `.assets`
        // are no longer recoverable state and must be reclaimed so they cannot
        // bypass quota accounting.
        let legacy: Vec<_> = entries
            .iter()
            .filter(|entry| entry.file_type.is_file() && entry.name.ends_with(".sqlite"))
            .map(|entry| self.dir.join(&entry.name))
            .collect();
        for path in legacy {
            let Some(name) = path.file_stem().and_then(|value| value.to_str()) else {
                continue;
            };
            if generation_is_ready(&self.generation_dir(name)) {
                self.remove_legacy_checkpoint(name)?;
                update_checkpoint_directory_entry(&self.dir, entries, &path, None);
            }
        }
        Ok(())
    }
}

fn checkpoint_directory_entries(dir: &Path) -> io::Result<CheckpointDirectoryEntries> {
    let canonical = match fs::canonicalize(dir) {
        Ok(path) => path,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(Arc::new(Vec::new()));
        }
        Err(error) => return Err(error),
    };
    let identity = CheckpointMetadataIdentity::from_metadata(&fs::metadata(&canonical)?);
    if let Some(identity) = identity {
        let mut cache = CHECKPOINT_READ_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = cache.directories.get_mut(&canonical)
            && cached.identity == identity
        {
            cached.last_used = Instant::now();
            return Ok(Arc::clone(&cached.entries));
        }
    }

    let directory = fs::read_dir(&canonical)?;
    #[cfg(test)]
    CHECKPOINT_CACHE_IO.with(|counts| {
        let (scans, reads) = counts.get();
        counts.set((scans + 1, reads));
    });
    let mut entries = Vec::new();
    for entry in directory {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let generation = name != BRANCHES_DIR
            && !is_reserved_checkpoint_name(&name)
            && !name.is_empty()
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
        let recovery = name.starts_with(LIVE_ROLLBACK_PREFIX)
            || staged_generation_base(&name, GENERATION_STAGE_MARKER).is_some()
            || staged_generation_base(&name, GENERATION_PREVIOUS_MARKER).is_some();
        let legacy = !name.starts_with('.') && name.ends_with(".sqlite");
        // Filter the namespace before probing types or opening metadata. The
        // legacy flat SQLite layout is the intentional non-directory exception.
        if !generation && !recovery && !legacy {
            continue;
        }
        let file_type = entry.file_type()?;
        if (file_type.is_dir() && (generation || recovery)) || (file_type.is_file() && legacy) {
            entries.push(CheckpointDirectoryEntry { name, file_type });
        }
    }
    let entries = Arc::new(entries);
    // A scan racing an external writer must not bless a partial namespace with
    // the writer's newer stamp. Oversized namespaces remain uncached, without
    // truncating listings or changing the existing completion candidate cap.
    if let Some(identity) = identity
        && Some(identity)
            == fs::metadata(&canonical)
                .ok()
                .as_ref()
                .and_then(CheckpointMetadataIdentity::from_metadata)
        && entries.len() <= CHECKPOINT_DIRECTORY_ENTRY_CACHE_LIMIT
    {
        let mut cache = CHECKPOINT_READ_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if cache.directories.len() >= CHECKPOINT_DIRECTORY_CACHE_LIMIT
            && !cache.directories.contains_key(&canonical)
            && let Some(evicted) = cache
                .directories
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(path, _)| path.clone())
        {
            cache.directories.remove(&evicted);
        }
        cache.directories.insert(
            canonical,
            CachedCheckpointDirectory {
                identity,
                entries: Arc::clone(&entries),
                last_used: Instant::now(),
            },
        );
    }
    Ok(entries)
}

/// Applies one directory mutation to the caller's listing and to the cached
/// listing of `dir`. The cache holds a second reference to the listing, so
/// `Arc::make_mut` alone would refresh only the caller's copy and leave the
/// cached one stale. The directory identity cannot be relied on to invalidate
/// it: a kernel clock tick can cover both this mutation and the next lookup,
/// so the next operation would replay recovery against a reclaimed entry.
fn update_checkpoint_directory_entry(
    dir: &Path,
    entries: &mut CheckpointDirectoryEntries,
    source: &Path,
    destination: Option<&Path>,
) {
    let source = source.file_name().and_then(|name| name.to_str());
    let listing = Arc::make_mut(entries);
    if let Some(destination) = destination.and_then(|path| path.file_name()) {
        if let Some(entry) = listing
            .iter_mut()
            .find(|entry| Some(entry.name.as_str()) == source)
        {
            entry.name = destination.to_string_lossy().into_owned();
        }
    } else {
        listing.retain(|entry| Some(entry.name.as_str()) != source);
    }
    // Share the refreshed listing with a cached entry for the same directory.
    // Its identity is left as observed: a later lookup in a new tick still
    // rescans, while one in the same tick now sees the mutation.
    let Ok(canonical) = fs::canonicalize(dir) else {
        return;
    };
    let mut cache = CHECKPOINT_READ_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(cached) = cache.directories.get_mut(&canonical) {
        cached.entries = Arc::clone(entries);
    }
}

fn invalidate_checkpoint_read_cache(dir: &Path, generation: Option<&str>) {
    let Ok(canonical) = fs::canonicalize(dir) else {
        return;
    };
    let mut cache = CHECKPOINT_READ_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.directories.remove(&canonical);
    match generation {
        Some(name) => {
            cache.manifests.remove(&canonical.join(name));
        }
        None => cache
            .manifests
            .retain(|path, _| !path.starts_with(&canonical)),
    }
}

/// Hold the in-process and cross-process exclusive lock for one session's
/// checkpoint transactions.
pub(super) fn with_checkpoint_lock<T>(
    checkpoint_dir: &Path,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let lock_dir = checkpoint_lock_dir(checkpoint_dir);
    with_checkpoint_root_shared_lock(&lock_dir, || {
        with_session_checkpoint_lock(&lock_dir, checkpoint_dir, operation)
    })
}

/// Exclusively lock the checkpoint root while clearing all sessions, so
/// clearing cannot interleave with save, rollback, fork, or archive.
pub(super) fn with_checkpoint_root_exclusive_lock<T>(
    checkpoints_root: &Path,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    with_checkpoint_root_exclusive_lock_impl(
        &checkpoint_lock_dir_from_root(checkpoints_root),
        operation,
    )
}

/// Lock files live next to the checkpoint root; cleaning up snapshot
/// directories never unlinks a lock inode that is currently held.
fn checkpoint_lock_dir(checkpoint_dir: &Path) -> PathBuf {
    let checkpoints_root = checkpoint_dir.parent().unwrap_or_else(|| Path::new("."));
    checkpoint_lock_dir_from_root(checkpoints_root)
}

fn checkpoint_lock_dir_from_root(checkpoints_root: &Path) -> PathBuf {
    checkpoints_root
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(".checkpoint-locks")
}

fn with_session_checkpoint_lock<T>(
    lock_dir: &Path,
    checkpoint_dir: &Path,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    fs::create_dir_all(lock_dir)?;
    let name = checkpoint_dir
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("session");
    let lock_path = lock_dir.join(format!("{name}.lock"));
    let local_lock = {
        let mut locks = CHECKPOINT_SESSION_LOCKS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Arc::clone(
            locks
                .entry(lock_path.clone())
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    };
    let guard = local_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let file = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(lock_path)?;

    #[cfg(unix)]
    unsafe {
        if flock(file.as_raw_fd(), LOCK_EX) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let result = operation();
    #[cfg(unix)]
    unsafe {
        let _ = flock(file.as_raw_fd(), LOCK_UN);
    }
    drop(file);
    drop(guard);
    result
}

/// When accessing multiple sessions at once, acquire locks in normalized
/// directory order so two forks in opposite directions cannot wait on each
/// other. Duplicate directories are deduplicated, so degrading to a single
/// session never re-enters the Mutex.
pub(super) fn with_checkpoint_locks<T>(
    checkpoint_dirs: &[&Path],
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let mut dirs = checkpoint_dirs
        .iter()
        .map(|dir| (*dir).to_path_buf())
        .collect::<Vec<_>>();
    dirs.sort();
    dirs.dedup();
    let Some(first) = dirs.first() else {
        return operation();
    };
    let lock_dir = checkpoint_lock_dir(first);
    if dirs
        .iter()
        .any(|checkpoint_dir| checkpoint_lock_dir(checkpoint_dir) != lock_dir)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "checkpoint sessions must share one root directory",
        ));
    }
    with_checkpoint_root_shared_lock(&lock_dir, || {
        with_checkpoint_locks_inner(&dirs, &lock_dir, &mut Some(operation))
    })
}

fn with_checkpoint_locks_inner<T, F>(
    checkpoint_dirs: &[PathBuf],
    lock_dir: &Path,
    operation: &mut Option<F>,
) -> io::Result<T>
where
    F: FnOnce() -> io::Result<T>,
{
    let Some((checkpoint_dir, remaining)) = checkpoint_dirs.split_first() else {
        return operation
            .take()
            .expect("checkpoint lock operation must run once")();
    };
    with_session_checkpoint_lock(lock_dir, checkpoint_dir, || {
        with_checkpoint_locks_inner(remaining, lock_dir, operation)
    })
}

fn with_checkpoint_root_shared_lock<T>(
    lock_dir: &Path,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let lock_path = lock_dir.join(".all.lock");
    let local_lock = checkpoint_root_local_lock(&lock_path);
    let guard = local_lock
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let result = with_checkpoint_root_file_lock(&lock_path, false, operation);
    drop(guard);
    result
}

fn with_checkpoint_root_exclusive_lock_impl<T>(
    lock_dir: &Path,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let lock_path = lock_dir.join(".all.lock");
    let local_lock = checkpoint_root_local_lock(&lock_path);
    let guard = local_lock
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let result = with_checkpoint_root_file_lock(&lock_path, true, operation);
    drop(guard);
    result
}

fn checkpoint_root_local_lock(lock_path: &Path) -> Arc<RwLock<()>> {
    let mut locks = CHECKPOINT_ROOT_LOCKS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    Arc::clone(
        locks
            .entry(lock_path.to_path_buf())
            .or_insert_with(|| Arc::new(RwLock::new(()))),
    )
}

fn with_checkpoint_root_file_lock<T>(
    lock_path: &Path,
    exclusive: bool,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let parent = lock_path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(lock_path)?;
    #[cfg(unix)]
    unsafe {
        let lock_mode = if exclusive { LOCK_EX } else { LOCK_SH };
        if flock(file.as_raw_fd(), lock_mode) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let result = operation();
    #[cfg(unix)]
    unsafe {
        let _ = flock(file.as_raw_fd(), LOCK_UN);
    }
    result
}

fn validate_checkpoint_budget(
    current_count: usize,
    replacing_existing: bool,
    current_size: u64,
    replaced_size: u64,
    snapshot_size: u64,
    max_count: usize,
    max_size: u64,
) -> io::Result<()> {
    if !replacing_existing {
        validate_checkpoint_count(current_count, max_count)?;
    }

    let projected_size = current_size
        .saturating_sub(replaced_size)
        .saturating_add(snapshot_size);
    validate_checkpoint_storage(projected_size, max_size)
}

fn validate_checkpoint_count(current_count: usize, max_count: usize) -> io::Result<()> {
    if current_count >= max_count {
        return Err(io::Error::new(
            io::ErrorKind::StorageFull,
            format!(
                "checkpoint limit reached ({max_count} per session); delete an old checkpoint or save with an existing name to replace it"
            ),
        ));
    }
    Ok(())
}

fn validate_checkpoint_storage(projected_size: u64, max_size: u64) -> io::Result<()> {
    if projected_size > max_size {
        return Err(io::Error::new(
            io::ErrorKind::StorageFull,
            format!(
                "checkpoint storage limit reached ({} MiB per session; projected {} bytes); delete old checkpoints or reduce session assets before saving",
                max_size / (1024 * 1024),
                projected_size,
            ),
        ));
    }
    Ok(())
}

fn checkpoint_storage_size(sqlite: &Path, assets: &Path) -> io::Result<u64> {
    Ok(sqlite_storage_size(sqlite)?.saturating_add(directory_storage_size(assets)?))
}

fn sqlite_storage_size(path: &Path) -> io::Result<u64> {
    let mut size = match fs::metadata(path) {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == io::ErrorKind::NotFound => 0,
        Err(error) => return Err(error),
    };
    for suffix in SQLITE_SIDECAR_SUFFIXES {
        let sidecar = PathBuf::from(format!("{}{}", path.display(), suffix));
        match fs::metadata(sidecar) {
            Ok(metadata) => size = size.saturating_add(metadata.len()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(size)
}

fn directory_storage_size(path: &Path) -> io::Result<u64> {
    let entries = match fs::read_dir(path) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut size = 0u64;
    for entry in entries {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            size = size.saturating_add(directory_storage_size(&entry.path())?);
        } else {
            size = size.saturating_add(entry.metadata()?.len());
        }
    }
    Ok(size)
}

fn generation_is_ready(path: &Path) -> bool {
    path.join(GENERATION_MANIFEST_FILE).is_file()
        && path.join(GENERATION_SQLITE_FILE).is_file()
        && path.join(GENERATION_ASSETS_DIR).is_dir()
}

fn generation_is_publish_ready(path: &Path) -> bool {
    path.join(GENERATION_PUBLISH_READY_MARKER).is_dir()
}

fn cleanup_live_rollback_transaction(transaction: &Path) {
    if let Err(err) = fs::remove_dir_all(transaction) {
        eprintln!(
            "[checkpoint] rollback was published, but failed to remove transaction '{}': {err}",
            transaction.display()
        );
    }
}

fn live_rollback_is_ready(path: &Path) -> bool {
    // New transactions stage only SQLite (assets restore straight from the
    // source generation); old ones also staged an assets copy. Ready means the
    // manifest plus the staged SQLite exist.
    path.join(LIVE_ROLLBACK_MANIFEST).is_file()
        && path.join("new").join(GENERATION_SQLITE_FILE).is_file()
}

/// Source generation recorded in a live-rollback manifest (`source: <name>`).
/// Returns `Ok(None)` for the empty target (`source: -`) and for manifests
/// written before sources were tracked (those transactions carry their own
/// assets copy); `Err` only when the manifest itself is unreadable.
fn live_rollback_source_name(transaction: &Path) -> io::Result<Option<String>> {
    let content = fs::read_to_string(transaction.join(LIVE_ROLLBACK_MANIFEST))?;
    for line in content.lines().skip(1) {
        if let Some(name) = line.strip_prefix("source: ") {
            return Ok(if name == "-" || name.is_empty() {
                None
            } else {
                Some(name.to_string())
            });
        }
    }
    Ok(None)
}

fn live_rollback_transaction_id(transaction: &Path) -> io::Result<String> {
    let Some(name) = transaction.file_name().and_then(|name| name.to_str()) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "rollback transaction has no valid name: {}",
                transaction.display()
            ),
        ));
    };
    let Some(transaction_id) = name.strip_prefix(LIVE_ROLLBACK_PREFIX) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "invalid rollback transaction name: {}",
                transaction.display()
            ),
        ));
    };
    if transaction_id.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "rollback transaction has an empty identifier: {}",
                transaction.display()
            ),
        ));
    }
    Ok(transaction_id.to_string())
}

fn staged_generation_base<'a>(name: &'a str, marker: &str) -> Option<&'a str> {
    name.strip_prefix('.')
        .and_then(|trimmed| trimmed.split_once(marker).map(|(base, _)| base))
        .filter(|base| !base.is_empty())
}

#[derive(Debug)]
struct StagedGeneration {
    path: PathBuf,
    copied_asset_bytes: u64,
    logical_asset_bytes: u64,
}

/// Bytes produced by one asset snapshot. `logical` is what the checkpoint
/// displays; `copied` is the newly allocated data charged to the quota.
/// `index_bytes` is the sidecar's own materialized size; callers add it to both
/// totals because it is stored inside the generation, not inside `assets/`.
#[derive(Debug, Default, Clone, Copy)]
struct SnapshotCopy {
    copied: u64,
    logical: u64,
    index_bytes: u64,
}

/// Which live asset subtrees a generation captures. `DurableOnly` drops the
/// disposable session scratch directory (`assets/tmp`) when including it would
/// exceed the quota; the durable evidence assets still restore normally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SnapshotScope {
    All,
    DurableOnly,
}

/// Immutable asset tree and metadata index of the generation a new checkpoint
/// is based on. Hard links always come from this generation, never from the
/// live assets, so later in-place writes to the live tree cannot mutate an
/// already-published checkpoint.
#[derive(Debug)]
struct SnapshotBase {
    assets: PathBuf,
    index: AssetIndex,
}

/// Metadata identity of one regular asset file. `mtime` and `ctime` are both
/// recorded because a writer can restore an mtime but cannot normally restore
/// ctime; the pair makes an in-place rewrite distinguishable from an untouched
/// file without reading the content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AssetFingerprint {
    len: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

/// Relative asset path -> fingerprint observed when the generation was saved.
#[derive(Debug, Default)]
struct AssetIndex {
    entries: FastMap<PathBuf, AssetFingerprint>,
}

fn copy_directory_snapshot(
    source: &Path,
    destination: &Path,
    index_path: &Path,
    parent: Option<&SnapshotBase>,
    scope: SnapshotScope,
) -> io::Result<SnapshotCopy> {
    if destination.exists() {
        fs::remove_dir_all(destination)?;
    }
    if !source.is_dir() {
        fs::create_dir_all(destination)?;
        #[cfg(not(target_os = "macos"))]
        {
            let index_bytes = write_asset_index(index_path, &AssetIndex::default())?;
            return Ok(SnapshotCopy {
                copied: index_bytes,
                logical: index_bytes,
                index_bytes,
            });
        }
        #[cfg(target_os = "macos")]
        {
            let _ = index_path;
            return Ok(SnapshotCopy::default());
        }
    }
    copy_directory_snapshot_impl(source, destination, index_path, parent, scope)
}

fn asset_fingerprint(metadata: &fs::Metadata) -> AssetFingerprint {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        AssetFingerprint {
            len: metadata.len(),
            mtime_sec: metadata.mtime(),
            mtime_nsec: metadata.mtime_nsec() as i64,
            ctime_sec: metadata.ctime(),
            ctime_nsec: metadata.ctime_nsec() as i64,
        }
    }
    #[cfg(not(unix))]
    {
        let (mtime_sec, mtime_nsec) = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|duration| (duration.as_secs() as i64, duration.subsec_nanos() as i64))
            .unwrap_or((0, 0));
        AssetFingerprint {
            len: metadata.len(),
            mtime_sec,
            mtime_nsec,
            ctime_sec: 0,
            ctime_nsec: 0,
        }
    }
}

fn is_safe_index_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && !path.is_absolute()
        && path
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
}

#[cfg(not(target_os = "macos"))]
fn path_bytes(path: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy().into_owned().into_bytes()
    }
}

fn path_from_bytes(bytes: Vec<u8>) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        Some(PathBuf::from(std::ffi::OsString::from_vec(bytes)))
    }
    #[cfg(not(unix))]
    {
        String::from_utf8(bytes).ok().map(PathBuf::from)
    }
}

#[cfg(not(target_os = "macos"))]
fn write_asset_index(path: &Path, index: &AssetIndex) -> io::Result<u64> {
    let mut bytes = Vec::with_capacity(16 + index.entries.len().saturating_mul(48));
    bytes.extend_from_slice(ASSET_INDEX_MAGIC);
    bytes.extend_from_slice(&ASSET_INDEX_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(index.entries.len() as u64).to_le_bytes());
    for (relative, fingerprint) in &index.entries {
        let path = path_bytes(relative);
        let path_len = u32::try_from(path.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "asset index path too long")
        })?;
        bytes.extend_from_slice(&path_len.to_le_bytes());
        bytes.extend_from_slice(&path);
        bytes.extend_from_slice(&fingerprint.len.to_le_bytes());
        bytes.extend_from_slice(&fingerprint.mtime_sec.to_le_bytes());
        bytes.extend_from_slice(&fingerprint.mtime_nsec.to_le_bytes());
        bytes.extend_from_slice(&fingerprint.ctime_sec.to_le_bytes());
        bytes.extend_from_slice(&fingerprint.ctime_nsec.to_le_bytes());
    }
    fs::write(path, &bytes)?;
    Ok(bytes.len() as u64)
}

#[cfg(not(target_os = "macos"))]
fn asset_index_entry_bytes(relative: &Path) -> u64 {
    (path_bytes(relative).len() as u64).saturating_add(ASSET_INDEX_ENTRY_FIXED_BYTES)
}

fn read_asset_index(path: &Path) -> Option<AssetIndex> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 20 || &bytes[..8] != ASSET_INDEX_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    if version != ASSET_INDEX_VERSION {
        return None;
    }
    let count = u64::from_le_bytes(bytes[12..20].try_into().ok()?);
    // Each entry is at least 45 bytes, so a larger count cannot be genuine and
    // would otherwise make the parser loop over attacker-controlled input.
    if count > bytes.len() as u64 {
        return None;
    }
    let mut cursor = 20usize;
    let mut index = AssetIndex::default();
    for _ in 0..count {
        let path_len = read_index_u32(&bytes, &mut cursor)? as usize;
        if path_len == 0 || path_len > ASSET_INDEX_MAX_PATH_BYTES {
            return None;
        }
        let end = cursor.checked_add(path_len)?;
        let path_bytes = bytes.get(cursor..end)?.to_vec();
        cursor = end;
        let len = read_index_u64(&bytes, &mut cursor)?;
        let mtime_sec = read_index_i64(&bytes, &mut cursor)?;
        let mtime_nsec = read_index_i64(&bytes, &mut cursor)?;
        let ctime_sec = read_index_i64(&bytes, &mut cursor)?;
        let ctime_nsec = read_index_i64(&bytes, &mut cursor)?;
        let relative = path_from_bytes(path_bytes)?;
        if !is_safe_index_path(&relative) {
            return None;
        }
        index.entries.insert(
            relative,
            AssetFingerprint {
                len,
                mtime_sec,
                mtime_nsec,
                ctime_sec,
                ctime_nsec,
            },
        );
    }
    (cursor == bytes.len()).then_some(index)
}

fn read_index_u32(bytes: &[u8], cursor: &mut usize) -> Option<u32> {
    let end = cursor.checked_add(4)?;
    let value = u32::from_le_bytes(bytes.get(*cursor..end)?.try_into().ok()?);
    *cursor = end;
    Some(value)
}

fn read_index_u64(bytes: &[u8], cursor: &mut usize) -> Option<u64> {
    let end = cursor.checked_add(8)?;
    let value = u64::from_le_bytes(bytes.get(*cursor..end)?.try_into().ok()?);
    *cursor = end;
    Some(value)
}

fn read_index_i64(bytes: &[u8], cursor: &mut usize) -> Option<i64> {
    let end = cursor.checked_add(8)?;
    let value = i64::from_le_bytes(bytes.get(*cursor..end)?.try_into().ok()?);
    *cursor = end;
    Some(value)
}

#[cfg(not(target_os = "macos"))]
fn is_checkpoint_asset_debris(name: &std::ffi::OsStr) -> bool {
    let name = name.to_string_lossy();
    name.starts_with('.') && name.ends_with(".tmp")
}

#[cfg(target_os = "macos")]
fn copy_directory_snapshot_impl(
    source: &Path,
    destination: &Path,
    _index_path: &Path,
    _parent: Option<&SnapshotBase>,
    _scope: SnapshotScope,
) -> io::Result<SnapshotCopy> {
    let destination_path = destination;
    let source = CString::new(source.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "asset path contains NUL"))?;
    let destination = CString::new(destination.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "asset path contains NUL"))?;
    // COPYFILE_CLONE recursively creates independent COW files on APFS. If a
    // file cannot be cloned, copyfile safely falls back to a byte copy and
    // reports those materialized bytes through COPYFILE_STATE_COPIED.
    let state = unsafe { libc::copyfile_state_alloc() };
    if state.is_null() {
        return Err(io::Error::last_os_error());
    }
    let result = unsafe {
        libc::copyfile(
            source.as_ptr(),
            destination.as_ptr(),
            state,
            libc::COPYFILE_METADATA
                | libc::COPYFILE_DATA
                | libc::COPYFILE_RECURSIVE
                | libc::COPYFILE_CLONE,
        )
    };
    let copy_error = (result != 0).then(io::Error::last_os_error);
    let mut copied: libc::off_t = 0;
    let state_result = unsafe {
        libc::copyfile_state_get(
            state,
            libc::COPYFILE_STATE_COPIED as u32,
            (&mut copied as *mut libc::off_t).cast(),
        )
    };
    unsafe {
        libc::copyfile_state_free(state);
    }
    if let Some(error) = copy_error {
        return Err(error);
    }
    if state_result != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(SnapshotCopy {
        copied: u64::try_from(copied).unwrap_or(0),
        logical: directory_storage_size(destination_path)?,
        index_bytes: 0,
    })
}

#[cfg(not(target_os = "macos"))]
fn copy_directory_snapshot_impl(
    source: &Path,
    destination: &Path,
    index_path: &Path,
    parent: Option<&SnapshotBase>,
    scope: SnapshotScope,
) -> io::Result<SnapshotCopy> {
    fs::create_dir_all(destination)?;
    let mut copy = SnapshotCopy::default();
    let mut index = AssetIndex::default();
    copy_directory_incremental(
        source,
        Path::new(""),
        destination,
        parent,
        scope,
        &mut copy,
        &mut index,
    )?;
    let index_bytes = write_asset_index(index_path, &index)?;
    copy.index_bytes = index_bytes;
    copy.copied = copy.copied.saturating_add(index_bytes);
    copy.logical = copy.logical.saturating_add(index_bytes);
    Ok(copy)
}

#[cfg(not(target_os = "macos"))]
fn is_session_scratch_dir(relative: &Path, name: &std::ffi::OsStr) -> bool {
    relative.as_os_str().is_empty() && name == std::ffi::OsStr::new("tmp")
}

#[cfg(not(target_os = "macos"))]
fn copy_directory_incremental(
    directory: &Path,
    relative: &Path,
    destination: &Path,
    parent: Option<&SnapshotBase>,
    scope: SnapshotScope,
    copy: &mut SnapshotCopy,
    index: &mut AssetIndex,
) -> io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let path = entry.path();
        let destination_path = destination.join(&name);
        let relative_path = relative.join(&name);
        let file_type = entry.file_type()?;
        if scope == SnapshotScope::DurableOnly && is_session_scratch_dir(relative, &name) {
            continue;
        }
        if file_type.is_dir() {
            fs::create_dir_all(&destination_path)?;
            copy_directory_incremental(
                &path,
                &relative_path,
                &destination_path,
                parent,
                scope,
                copy,
                index,
            )?;
            continue;
        }
        if is_checkpoint_asset_debris(&name) {
            continue;
        }
        // `fs::metadata` follows symlinks because `copy_file_fast` copies the
        // target bytes; only a real regular file can be represented by an
        // index entry and reused through a hard link.
        let metadata = fs::metadata(&path)?;
        let len = metadata.len();
        copy.logical = copy.logical.saturating_add(len);
        let fingerprint = file_type.is_file().then(|| asset_fingerprint(&metadata));
        let copied = if let (Some(fingerprint), Some(parent)) = (fingerprint, parent)
            && parent.index.entries.get(&relative_path) == Some(&fingerprint)
        {
            // Link from the immutable parent generation, never from the live
            // tree: a later in-place write to a live file must not change an
            // older checkpoint's content. Timestamps can collide for a
            // same-length rewrite, so compare the live bytes before reusing.
            let parent_path = parent.assets.join(&relative_path);
            !copy_snapshot_file_from_parent(&path, &destination_path, &parent_path)?
        } else {
            super::sessions::copy_file_fast(&path, &destination_path)?;
            true
        };
        if copied {
            copy.copied = copy.copied.saturating_add(len);
        }
        if let Some(fingerprint) = fingerprint {
            index.entries.insert(relative_path, fingerprint);
        }
    }
    Ok(())
}

/// Compare the live bytes with the immutable parent before copying. Equal
/// files reuse the parent through a hard link; a mismatch, comparison error,
/// or failed hard link falls back to copying the live file. Only the immutable
/// parent generation is eligible to supply a hard link.
#[cfg(not(target_os = "macos"))]
fn copy_snapshot_file_from_parent(
    source: &Path,
    destination: &Path,
    parent: &Path,
) -> io::Result<bool> {
    if files_equal(source, parent).unwrap_or(false) && fs::hard_link(parent, destination).is_ok() {
        return Ok(true);
    }
    super::sessions::copy_file_fast(source, destination)?;
    Ok(false)
}

#[cfg(not(target_os = "macos"))]
fn estimate_snapshot_bytes(
    source: &Path,
    parent: Option<&SnapshotBase>,
    scope: SnapshotScope,
) -> io::Result<SnapshotCopy> {
    if !source.is_dir() {
        return Ok(SnapshotCopy {
            copied: ASSET_INDEX_HEADER_BYTES,
            logical: ASSET_INDEX_HEADER_BYTES,
            index_bytes: ASSET_INDEX_HEADER_BYTES,
        });
    }
    let mut copy = SnapshotCopy {
        index_bytes: ASSET_INDEX_HEADER_BYTES,
        ..SnapshotCopy::default()
    };
    estimate_snapshot_dir(source, Path::new(""), parent, scope, &mut copy)?;
    copy.copied = copy.copied.saturating_add(copy.index_bytes);
    copy.logical = copy.logical.saturating_add(copy.index_bytes);
    Ok(copy)
}

#[cfg(not(target_os = "macos"))]
fn preflight_checkpoint_storage(
    store: &CheckpointStore,
    current_size: u64,
    branch_growth: u64,
    parent: Option<&str>,
    parent_assets: Option<&SnapshotBase>,
    message: Option<&str>,
    max_size: u64,
) -> io::Result<SnapshotScope> {
    let sqlite_upper = sqlite_storage_size(&store.session_file)?;
    let all = projected_checkpoint_storage(
        store,
        current_size,
        branch_growth,
        parent,
        parent_assets,
        message,
        sqlite_upper,
        SnapshotScope::All,
    )?;
    if validate_checkpoint_storage(all, max_size).is_ok() {
        return Ok(SnapshotScope::All);
    }
    let durable = projected_checkpoint_storage(
        store,
        current_size,
        branch_growth,
        parent,
        parent_assets,
        message,
        sqlite_upper,
        SnapshotScope::DurableOnly,
    )?;
    validate_checkpoint_storage(durable, max_size)?;
    Ok(SnapshotScope::DurableOnly)
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn projected_checkpoint_storage(
    store: &CheckpointStore,
    current_size: u64,
    branch_growth: u64,
    parent: Option<&str>,
    parent_assets: Option<&SnapshotBase>,
    message: Option<&str>,
    sqlite_upper: u64,
    scope: SnapshotScope,
) -> io::Result<u64> {
    let estimate = estimate_snapshot_bytes(&store.session_assets, parent_assets, scope)?;
    let logical_base = sqlite_upper.saturating_add(estimate.logical);
    let storage_base = sqlite_upper.saturating_add(estimate.copied);
    let (_, _, storage_with_manifest) = generation_manifest_with_sizes(
        parent,
        unix_now_secs(),
        logical_base,
        storage_base,
        None,
        message,
    );
    // The real message count is known only after staging. Reserve a short line
    // so a save cannot pass preflight just below the cap and then fail only
    // after the live asset tree has already been materialized.
    const MESSAGE_COUNT_LINE_RESERVE: u64 = 64;
    let projected_size = current_size
        .saturating_add(storage_with_manifest)
        .saturating_add(branch_growth)
        .saturating_add(MESSAGE_COUNT_LINE_RESERVE);
    Ok(projected_size)
}

#[cfg(not(target_os = "macos"))]
fn estimate_snapshot_dir(
    directory: &Path,
    relative: &Path,
    parent: Option<&SnapshotBase>,
    scope: SnapshotScope,
    copy: &mut SnapshotCopy,
) -> io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let path = entry.path();
        let relative_path = relative.join(&name);
        let file_type = entry.file_type()?;
        if scope == SnapshotScope::DurableOnly && is_session_scratch_dir(relative, &name) {
            continue;
        }
        if file_type.is_dir() {
            estimate_snapshot_dir(&path, &relative_path, parent, scope, copy)?;
            continue;
        }
        if is_checkpoint_asset_debris(&name) {
            continue;
        }
        let metadata = fs::metadata(&path)?;
        let len = metadata.len();
        copy.logical = copy.logical.saturating_add(len);
        if file_type.is_file() {
            copy.index_bytes = copy
                .index_bytes
                .saturating_add(asset_index_entry_bytes(&relative_path));
        }
        let reusable = file_type.is_file()
            && parent.is_some_and(|parent| {
                parent
                    .index
                    .entries
                    .get(&relative_path)
                    .is_some_and(|expected| *expected == asset_fingerprint(&metadata))
            });
        if !reusable {
            copy.copied = copy.copied.saturating_add(len);
        }
    }
    Ok(())
}

/// Merge snapshotted asset paths into the live directory instead of replacing
/// it wholesale: a concurrent writer may have created a new asset and
/// committed its stub to the canonical DB after the rollback, and deleting
/// that file would leave a `file_path` that can never be read back.
fn restore_checkpoint_assets(
    source: &Path,
    destination: &Path,
    index: Option<&AssetIndex>,
) -> io::Result<()> {
    fs::create_dir_all(destination)?;
    if source.is_dir() {
        copy_dir_skip_identical(source, destination, Path::new(""), index)?;
    }
    Ok(())
}

/// Restore every snapshotted path that changed since the snapshot. The
/// generation index records the live metadata at save time, so a matching
/// fingerprint is a cheap prefilter. The bytes are compared before a live file
/// is left alone because a same-length rewrite can share every timestamp tick
/// with the save. Files without an index entry (legacy generations, symlinks,
/// scratch paths) are replaced. On a fingerprint match, compare bytes before
/// skipping a replacement. macOS tries a COW clone and falls back to a byte copy.
fn copy_dir_skip_identical(
    source: &Path,
    destination: &Path,
    relative: &Path,
    index: Option<&AssetIndex>,
) -> io::Result<()> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let name = entry.file_name();
        let from = entry.path();
        let to = destination.join(&name);
        let relative_path = relative.join(&name);
        if entry.file_type()?.is_dir() {
            fs::create_dir_all(&to)?;
            copy_dir_skip_identical(&from, &to, &relative_path, index)?;
        } else {
            let may_match = index
                .and_then(|index| index.entries.get(&relative_path))
                .is_some_and(|expected| {
                    fs::symlink_metadata(&to).is_ok_and(|metadata| {
                        metadata.file_type().is_file() && asset_fingerprint(&metadata) == *expected
                    })
                });
            replace_snapshot_file(&from, &to, may_match)?;
        }
    }
    Ok(())
}

/// Compare two regular files without holding either body in memory. Metadata
/// timestamps can collide for a same-length in-place rewrite, so a matching
/// fingerprint is only a fast-path hint; the bytes decide whether a restore can
/// leave the live file untouched.
fn files_equal(left: &Path, right: &Path) -> io::Result<bool> {
    const CHUNK_BYTES: usize = 64 * 1024;
    let mut left = fs::File::open(left)?;
    let mut right = fs::File::open(right)?;
    let mut left_chunk = [0u8; CHUNK_BYTES];
    let mut right_chunk = [0u8; CHUNK_BYTES];
    loop {
        let left_read = read_file_chunk(&mut left, &mut left_chunk)?;
        let right_read = read_file_chunk(&mut right, &mut right_chunk)?;
        if left_read != right_read || left_chunk[..left_read] != right_chunk[..right_read] {
            return Ok(false);
        }
        if left_read == 0 {
            return Ok(true);
        }
    }
}

fn read_file_chunk(file: &mut fs::File, buffer: &mut [u8]) -> io::Result<usize> {
    use std::io::Read;
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

#[cfg(target_os = "macos")]
fn replace_snapshot_file(source: &Path, destination: &Path, may_match: bool) -> io::Result<()> {
    if may_match && files_equal(source, destination).unwrap_or(false) {
        return Ok(());
    }
    let temporary = destination.with_extension(format!("restore-{}", uuid::Uuid::new_v4()));
    let source_c = CString::new(source.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "asset path contains NUL"))?;
    let temporary_c = CString::new(temporary.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "asset path contains NUL"))?;
    let cloned = unsafe { libc::clonefile(source_c.as_ptr(), temporary_c.as_ptr(), 0) } == 0;
    if cloned {
        if let Err(error) = fs::rename(&temporary, destination) {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
        return Ok(());
    }
    let _ = fs::remove_file(&temporary);
    replace_file_via_temporary(source, destination, false)
}

/// Own the staged copy before copying starts so partial copies and failed
/// renames both remove their temporary file.
struct TemporaryAssetCopy {
    path: PathBuf,
}

impl TemporaryAssetCopy {
    fn new(source: &Path, destination: &Path, purpose: &str) -> io::Result<Self> {
        let temporary = Self {
            path: destination.with_extension(format!("{purpose}-{}", uuid::Uuid::new_v4())),
        };
        fs::copy(source, &temporary.path)?;
        Ok(temporary)
    }
}

impl Drop for TemporaryAssetCopy {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Replace `destination` with `source` without truncating an existing
/// destination in place. `fs::copy` opens the destination for writing, which
/// fails with `EACCES` when both the snapshot and the live copy are read-only
/// (npm cache entries use mode 0444). Copy to a sibling temporary file and
/// rename it over the destination instead; rename only requires write
/// permission on the containing directory. On a fingerprint match, compare
/// the source with the live destination first; equal files retain the live
/// inode without creating a temporary copy.
fn replace_file_via_temporary(
    source: &Path,
    destination: &Path,
    may_match: bool,
) -> io::Result<()> {
    if may_match && files_equal(source, destination).unwrap_or(false) {
        return Ok(());
    }
    let temporary = TemporaryAssetCopy::new(source, destination, "restore")?;
    fs::rename(&temporary.path, destination)?;
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn replace_snapshot_file(source: &Path, destination: &Path, may_match: bool) -> io::Result<()> {
    replace_file_via_temporary(source, destination, may_match)
}

/// Keep ASCII alphanumerics, `-`, and `_`; replace whitespace, `.`, and `/`
/// with `_` and drop other characters. Trim edge underscores and use
/// `checkpoint` when the result is empty.
fn sanitize_name(name: &str) -> String {
    // Keep in sync with `is_reserved_checkpoint_name` below.
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if ch.is_whitespace() || ch == '.' || ch == '/' {
            out.push('_');
        }
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() {
        "checkpoint".to_string()
    } else {
        out
    }
}

/// A parsed `checkpoint-v2` manifest: the recorded parent link plus the save
/// timestamp. `saved_at` is `None` for manifests written before timestamps
/// were tracked; callers fall back to the manifest file mtime, then the directory mtime.
/// `size_bytes`, `storage_bytes`, and `message_count` are optional fast paths
/// cached at save time. `size_bytes` is the logical snapshot size while
/// `storage_bytes` is the newly allocated data charged to the quota. Like git
/// storing tree sizes in a commit, these caches let `list` skip the recursive
/// size walk and the dirty check skip opening the snapshot SQLite on a count
/// mismatch. `None` means a pre-caching manifest and falls back to the existing
/// walk/query behavior.
#[derive(Clone)]
struct GenerationManifest {
    parent: Option<String>,
    message: Option<String>,
    saved_at: Option<u64>,
    size_bytes: Option<u64>,
    storage_bytes: Option<u64>,
    message_count: Option<usize>,
}

/// Parse a generation manifest into its parent link and save timestamp.
/// Returns `None` when the checkpoint predates parent tracking
/// (`checkpoint-v1`), has no manifest, or the manifest is unparseable.
fn read_generation_manifest(generation: &Path) -> Option<GenerationManifest> {
    let directory_metadata = fs::metadata(generation).ok()?;
    let manifest_metadata = fs::metadata(generation.join(GENERATION_MANIFEST_FILE)).ok()?;
    read_generation_manifest_with_metadata(generation, &directory_metadata, &manifest_metadata)
}

fn read_generation_manifest_with_metadata(
    generation: &Path,
    directory_metadata: &fs::Metadata,
    manifest_metadata: &fs::Metadata,
) -> Option<GenerationManifest> {
    let canonical = fs::canonicalize(generation).ok();
    let identity = CheckpointMetadataIdentity::from_metadata(directory_metadata)
        .zip(CheckpointMetadataIdentity::from_metadata(manifest_metadata))
        .map(|(directory, manifest)| GenerationManifestIdentity {
            directory,
            manifest,
        });
    if let (Some(canonical), Some(identity)) = (&canonical, identity) {
        let mut cache = CHECKPOINT_READ_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = cache.manifests.get_mut(canonical)
            && cached.identity == identity
        {
            cached.last_used = Instant::now();
            return cached.manifest.clone();
        }
    }

    let manifest_path = generation.join(GENERATION_MANIFEST_FILE);
    let content = fs::read_to_string(&manifest_path).ok()?;
    #[cfg(test)]
    CHECKPOINT_CACHE_IO.with(|counts| {
        let (scans, reads) = counts.get();
        counts.set((scans, reads + 1));
    });
    let manifest = parse_generation_manifest(&content);
    // Never cache a read that raced a rewrite. Invalid v1/garbage contents can
    // be cached, but failed reads retry on the next refresh.
    if let (Some(canonical), Some(identity)) = (canonical, identity)
        && manifest_metadata.len() <= CHECKPOINT_MANIFEST_CACHE_MAX_BYTES
        && fs::metadata(generation)
            .ok()
            .as_ref()
            .and_then(CheckpointMetadataIdentity::from_metadata)
            == Some(identity.directory)
        && fs::metadata(&manifest_path)
            .ok()
            .as_ref()
            .and_then(CheckpointMetadataIdentity::from_metadata)
            == Some(identity.manifest)
    {
        let mut cache = CHECKPOINT_READ_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if cache.manifests.len() >= CHECKPOINT_MANIFEST_CACHE_LIMIT
            && !cache.manifests.contains_key(&canonical)
            && let Some(evicted) = cache
                .manifests
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(path, _)| path.clone())
        {
            cache.manifests.remove(&evicted);
        }
        cache.manifests.insert(
            canonical,
            CachedGenerationManifest {
                identity,
                manifest: manifest.clone(),
                last_used: Instant::now(),
            },
        );
    }
    manifest
}

fn parse_generation_manifest(content: &str) -> Option<GenerationManifest> {
    let mut lines = content.lines();
    if lines.next()? != "checkpoint-v2" {
        return None;
    }
    let parent = lines.next()?.strip_prefix("parent: ")?;
    let parent = if parent == "-" {
        None
    } else {
        Some(parent.to_string())
    };
    // Third line is optional: manifests written before timestamps existed
    // have no `saved_at` line and fall back to mtime. Remaining lines are
    // optional caches or encoded commit metadata; missing storage falls back
    // to logical size for pre-COW snapshots.
    let saved_at = match lines.next() {
        None => None,
        Some(line) => Some(line.strip_prefix("saved_at: ")?.parse::<u64>().ok()?),
    };
    let mut size_bytes = None;
    let mut storage_bytes = None;
    let mut message_count = None;
    let mut message = None;
    for line in lines {
        if let Some(value) = line.strip_prefix("size: ")
            && size_bytes.is_none()
        {
            size_bytes = value.parse::<u64>().ok();
            continue;
        }
        if let Some(value) = line.strip_prefix("storage: ")
            && storage_bytes.is_none()
        {
            storage_bytes = value.parse::<u64>().ok();
            continue;
        }
        if let Some(value) = line.strip_prefix("messages: ")
            && message_count.is_none()
        {
            message_count = value.parse::<usize>().ok();
            continue;
        }
        if let Some(value) = line.strip_prefix("message-base64: ")
            && message.is_none()
        {
            message = base64::engine::general_purpose::STANDARD
                .decode(value)
                .ok()
                .and_then(|bytes| String::from_utf8(bytes).ok());
        }
    }
    Some(GenerationManifest {
        parent,
        message,
        saved_at,
        size_bytes,
        storage_bytes,
        message_count,
    })
}

/// Parse a generation manifest into its parent link. Returns `None` when the
/// checkpoint predates parent tracking (`checkpoint-v1`), has no manifest, or
/// the manifest is unparseable; otherwise the v2 parent (`None` = root).
fn read_generation_parent(generation: &Path) -> Option<Option<String>> {
    read_generation_manifest(generation).map(|manifest| manifest.parent)
}

/// Wall-clock seconds for stamping a new manifest. Degenerate clocks fall
/// back to zero rather than failing the save.
fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// Display time for a manifest timestamp: unix seconds rendered in local
/// time. Returns `None` when the manifest carries no timestamp.
fn manifest_saved_time(manifest: Option<&GenerationManifest>) -> Option<DateTime<Local>> {
    let secs = manifest?.saved_at?;
    let utc = chrono::DateTime::<chrono::Utc>::from(
        std::time::UNIX_EPOCH + std::time::Duration::from_secs(secs),
    );
    Some(utc.with_timezone(&Local))
}

/// Render a v2 manifest body for `parent` (`None` = root) stamped with
/// `saved_at` (unix seconds): `SAVED` and newest-first order read this, not
/// the directory mtime. Size, storage, and message count are optional caches;
/// `None` omits the line so old readers (which only require the first three
/// lines) keep parsing.
fn generation_manifest_body(
    parent: Option<&str>,
    saved_at: u64,
    size_bytes: Option<u64>,
    storage_bytes: Option<u64>,
    message_count: Option<usize>,
    message: Option<&str>,
) -> String {
    let parent_line = match parent {
        Some(name) => format!("parent: {name}\n"),
        None => "parent: -\n".to_string(),
    };
    let mut body = format!("checkpoint-v2\n{parent_line}saved_at: {saved_at}\n");
    if let Some(size) = size_bytes {
        body.push_str(&format!("size: {size}\n"));
    }
    if let Some(storage) = storage_bytes {
        body.push_str(&format!("storage: {storage}\n"));
    }
    if let Some(count) = message_count {
        body.push_str(&format!("messages: {count}\n"));
    }
    if let Some(message) = message {
        let encoded = base64::engine::general_purpose::STANDARD.encode(message);
        body.push_str(&format!("message-base64: {encoded}\n"));
    }
    body
}

fn generation_manifest_with_sizes(
    parent: Option<&str>,
    saved_at: u64,
    logical_base: u64,
    storage_base: u64,
    message_count: Option<usize>,
    message: Option<&str>,
) -> (String, u64, u64) {
    let mut logical_size = logical_base;
    let mut storage_size = storage_base;
    loop {
        let body = generation_manifest_body(
            parent,
            saved_at,
            Some(logical_size),
            Some(storage_size),
            message_count,
            message,
        );
        let body_size = body.len() as u64;
        let next_logical = logical_base.saturating_add(body_size);
        let next_storage = storage_base.saturating_add(body_size);
        if next_logical == logical_size && next_storage == storage_size {
            return (body, logical_size, storage_size);
        }
        logical_size = next_logical;
        storage_size = next_storage;
    }
}

/// Whether `name` is reserved for pointer aliases: the HEAD pointer (`HEAD`
/// case-insensitively, plus the git-style aliases `@` and `-`) and the
/// newest-checkpoint alias `latest` (case-insensitive). Reserved names can
/// never become checkpoint directories: on case-insensitive filesystems
/// `head` and `HEAD` would collide, `@` / `-` sanitize to misleading
/// directory names, and `latest` must keep resolving to the newest entry.
pub(in crate::ai) fn is_reserved_checkpoint_name(name: &str) -> bool {
    let trimmed = name.trim();
    trimmed.eq_ignore_ascii_case("head")
        || trimmed.eq_ignore_ascii_case("latest")
        || trimmed == "@"
        || trimmed == "-"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::history::{Message, append_history_messages, build_message_arr};
    use serde_json::Value;
    use std::sync::{Arc, Barrier};

    fn temp_history_file() -> PathBuf {
        let mut p = std::env::temp_dir();
        let unique = format!(
            "ai_ckpt_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        p.push(unique);
        p.push("history.sqlite");
        p
    }

    fn checkpoint_cache_io_counts() -> (usize, usize) {
        CHECKPOINT_CACHE_IO.with(std::cell::Cell::get)
    }

    fn checkpoint_cache_io_since(before: (usize, usize)) -> (usize, usize) {
        let after = checkpoint_cache_io_counts();
        (after.0 - before.0, after.1 - before.1)
    }

    #[cfg(unix)]
    fn inode_ctime(path: &Path) -> (i64, i64) {
        use std::os::unix::fs::MetadataExt;

        let metadata = fs::metadata(path).unwrap();
        (metadata.ctime(), metadata.ctime_nsec())
    }

    /// Waits until the filesystem clock has moved past `ctime`. Inode stamps
    /// come from the kernel's coarse clock, so an external mutation landing in
    /// the same tick as the directory's previous stamp leaves its identity
    /// unchanged and the cache cannot observe it. The probe is written in
    /// `probe_dir`, which must be outside the directory under test, so the
    /// wait itself refreshes nothing.
    #[cfg(unix)]
    fn wait_for_inode_clock_past(probe_dir: &Path, ctime: (i64, i64)) {
        let probe = probe_dir.join(".inode-clock-probe");
        for _ in 0..500 {
            fs::write(&probe, b"probe").unwrap();
            if inode_ctime(&probe) > ctime {
                let _ = fs::remove_file(&probe);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let _ = fs::remove_file(&probe);
        panic!("inode clock did not advance past {ctime:?}");
    }

    fn write_listing_generation(store: &CheckpointStore, name: &str) -> PathBuf {
        let generation = store.dir.join(name);
        fs::create_dir_all(generation.join(GENERATION_ASSETS_DIR)).unwrap();
        fs::write(generation.join(GENERATION_SQLITE_FILE), b"listing fixture").unwrap();
        fs::write(
            generation.join(GENERATION_MANIFEST_FILE),
            generation_manifest_body(None, 100, Some(64), Some(64), Some(0), Some("first")),
        )
        .unwrap();
        generation
    }

    #[test]
    fn checkpoint_metadata_cache_reuses_listing_and_manifest_across_stores() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "cache-hit");
        store.recover().unwrap();
        write_listing_generation(&store, "stable");

        let before = checkpoint_cache_io_counts();
        let listed = store.list().unwrap();
        assert_eq!(listed[0].name, "stable");
        assert_eq!(listed[0].message.as_deref(), Some("first"));
        assert_eq!(checkpoint_cache_io_since(before), (1, 1));

        let before = checkpoint_cache_io_counts();
        let reconstructed = CheckpointStore::new(&history_file, "cache-hit");
        assert_eq!(reconstructed.list().unwrap()[0].name, "stable");
        assert_eq!(
            reconstructed.completion_names(),
            (vec!["stable".to_string()], vec!["main".to_string()])
        );
        assert_eq!(
            read_generation_parent(&store.generation_dir("stable")),
            Some(None)
        );
        let aliased = CheckpointStore::from_session_paths(
            store.session_file.clone(),
            store.session_assets.clone(),
            store.dir.join("."),
        );
        assert_eq!(aliased.list().unwrap()[0].name, "stable");
        assert_eq!(checkpoint_cache_io_since(before), (0, 0));
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_metadata_cache_invalidates_mtime_size_and_directory_changes() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "cache-stamps");
        store.recover().unwrap();
        let generation = write_listing_generation(&store, "stable");
        let manifest = generation.join(GENERATION_MANIFEST_FILE);
        store.list().unwrap();
        let modified = fs::metadata(&manifest).unwrap().modified().unwrap()
            + std::time::Duration::from_secs(1);
        let original_len = fs::metadata(&manifest).unwrap().len();
        fs::write(
            &manifest,
            generation_manifest_body(None, 100, Some(64), Some(64), Some(0), Some("other")),
        )
        .unwrap();
        fs::File::options()
            .write(true)
            .open(&manifest)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(modified))
            .unwrap();
        assert_eq!(fs::metadata(&manifest).unwrap().len(), original_len);
        let before = checkpoint_cache_io_counts();
        assert_eq!(store.list().unwrap()[0].message.as_deref(), Some("other"));
        assert_eq!(checkpoint_cache_io_since(before), (0, 1));
        let before = checkpoint_cache_io_counts();
        store.list().unwrap();
        assert_eq!(checkpoint_cache_io_since(before), (0, 0));

        fs::write(
            &manifest,
            generation_manifest_body(
                None,
                100,
                Some(64),
                Some(64),
                Some(0),
                Some("longer subject"),
            ),
        )
        .unwrap();
        fs::File::options()
            .write(true)
            .open(&manifest)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(modified))
            .unwrap();
        let before = checkpoint_cache_io_counts();
        assert_eq!(
            store.list().unwrap()[0].message.as_deref(),
            Some("longer subject")
        );
        assert_eq!(checkpoint_cache_io_since(before), (0, 1));

        fs::write(generation.join("extra-file"), b"directory mutation").unwrap();
        #[cfg(unix)]
        fs::File::open(&generation)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(modified))
            .unwrap();
        let before = checkpoint_cache_io_counts();
        store.list().unwrap();
        assert_eq!(checkpoint_cache_io_since(before), (0, 1));
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_metadata_cache_invalidates_save_restore_delete_and_clear() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "cache-lifecycle");
        append_history_messages(&store.session_file, &[lineage_msg("first")]).unwrap();
        store.save("first").unwrap();
        store.list().unwrap();
        append_history_messages(&store.session_file, &[lineage_msg("second")]).unwrap();
        store.save("second").unwrap();
        let before = checkpoint_cache_io_counts();
        assert_eq!(store.list().unwrap().len(), 2);
        assert_eq!(checkpoint_cache_io_since(before), (1, 1));

        let second = store.generation_dir("second");
        let second_identity =
            CheckpointMetadataIdentity::from_metadata(&fs::metadata(&second).unwrap());
        store.rollback("first").unwrap();
        assert_eq!(
            CheckpointMetadataIdentity::from_metadata(&fs::metadata(&second).unwrap()),
            second_identity,
            "restoring first must leave the second generation untouched"
        );
        let before = checkpoint_cache_io_counts();
        assert_eq!(store.list().unwrap().len(), 2);
        assert_eq!(checkpoint_cache_io_since(before), (1, 2));
        let before = checkpoint_cache_io_counts();
        store.completion_names();
        assert_eq!(checkpoint_cache_io_since(before), (0, 0));

        assert!(store.delete("first").unwrap());
        let before = checkpoint_cache_io_counts();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "second");
        assert_eq!(listed[0].parent.as_deref(), Some("first"));
        assert_eq!(checkpoint_cache_io_since(before), (1, 0));
        assert_eq!(store.clear().unwrap(), 1);
        assert!(store.list().unwrap().is_empty());
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_metadata_cache_prunes_names_types_and_missing_metadata() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "cache-pruning");
        store.recover().unwrap();
        write_listing_generation(&store, "stable");
        for name in [".outside", "outside.prefix", BRANCHES_DIR, "fake.sqlite"] {
            write_listing_generation(&store, name);
        }
        let missing = write_listing_generation(&store, "missing-metadata");
        fs::remove_file(missing.join(GENERATION_MANIFEST_FILE)).unwrap();
        fs::write(store.dir.join("regular-file"), b"not a generation").unwrap();

        let before = checkpoint_cache_io_counts();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "stable");
        assert_eq!(checkpoint_cache_io_since(before), (1, 1));
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_metadata_cache_refreshes_new_metadata_and_external_deletion() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "cache-external");
        store.recover().unwrap();
        let stable = write_listing_generation(&store, "stable");
        let pending = write_listing_generation(&store, "pending");
        let pending_manifest = pending.join(GENERATION_MANIFEST_FILE);
        fs::remove_file(&pending_manifest).unwrap();
        assert_eq!(
            store.current_status_label().unwrap(),
            Some("main@-".to_string())
        );
        assert_eq!(store.list().unwrap().len(), 1);

        fs::write(
            &pending_manifest,
            generation_manifest_body(None, 200, Some(64), Some(64), Some(0), None),
        )
        .unwrap();
        let before = checkpoint_cache_io_counts();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name, "pending");
        assert_eq!(checkpoint_cache_io_since(before), (0, 1));

        // The external deletion must land in a later clock tick than the
        // directory's previous stamp, or its identity cannot reveal it.
        #[cfg(unix)]
        wait_for_inode_clock_past(history_file.parent().unwrap(), inode_ctime(&store.dir));
        fs::remove_dir_all(stable).unwrap();
        let before = checkpoint_cache_io_counts();
        assert_eq!(store.list().unwrap()[0].name, "pending");
        assert_eq!(checkpoint_cache_io_since(before), (1, 0));
        fs::remove_file(pending_manifest).unwrap();
        let before = checkpoint_cache_io_counts();
        assert!(store.list().unwrap().is_empty());
        assert_eq!(checkpoint_cache_io_since(before), (0, 0));
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_metadata_cache_over_capacity_keeps_listing_complete() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "cache-capacity");
        store.recover().unwrap();
        for index in 0..=CHECKPOINT_DIRECTORY_ENTRY_CACHE_LIMIT {
            write_listing_generation(&store, &format!("entry-{index:04}"));
        }
        let before = checkpoint_cache_io_counts();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), CHECKPOINT_DIRECTORY_ENTRY_CACHE_LIMIT + 1);
        assert_eq!(listed[0].name, "entry-0200");
        assert_eq!(checkpoint_cache_io_since(before).0, 1);
        assert!(
            !CHECKPOINT_READ_CACHE
                .lock()
                .unwrap()
                .directories
                .contains_key(&fs::canonicalize(&store.dir).unwrap())
        );
        let before = checkpoint_cache_io_counts();
        assert_eq!(store.list().unwrap().len(), listed.len());
        assert_eq!(checkpoint_cache_io_since(before).0, 1);
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_metadata_cache_completion_recovers_from_one_scan() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "cache-recovery");
        store.recover().unwrap();
        let staged = write_listing_generation(&store, ".stable.stage-interrupted");
        store.mark_generation_publish_ready(&staged).unwrap();
        let before = checkpoint_cache_io_counts();
        let (names, branches) = store.completion_names();
        assert_eq!(names, vec!["stable".to_string()]);
        assert_eq!(branches, vec!["main".to_string()]);
        assert!(!staged.exists());
        assert_eq!(checkpoint_cache_io_since(before), (1, 1));
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn sanitize_name_handles_unsafe_chars() {
        assert_eq!(sanitize_name("my checkpoint"), "my_checkpoint");
        assert_eq!(sanitize_name("../../etc/passwd"), "etc_passwd");
        assert_eq!(sanitize_name(""), "checkpoint");
        assert_eq!(sanitize_name("v1.2"), "v1_2");
    }

    #[test]
    fn normalized_reserved_names_are_rejected() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-reserved");

        let save_error = store.save("la💥test").unwrap_err();
        assert_eq!(save_error.kind(), io::ErrorKind::InvalidInput);
        let branch_error = store.create_branch("he💥ad", None).unwrap_err();
        assert_eq!(branch_error.kind(), io::ErrorKind::InvalidInput);

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn checkpoint_budget_rejects_over_limit_without_replacing_existing_entry() {
        let count_error = validate_checkpoint_budget(2, false, 10, 0, 1, 2, 100).unwrap_err();
        assert_eq!(count_error.kind(), io::ErrorKind::StorageFull);

        validate_checkpoint_budget(2, true, 10, 5, 6, 2, 100).unwrap();

        let storage_error = validate_checkpoint_budget(1, false, 90, 10, 21, 2, 100).unwrap_err();
        assert_eq!(storage_error.kind(), io::ErrorKind::StorageFull);
    }

    #[test]
    fn checkpoint_recovery_publishes_validated_staged_generation() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-stage");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("staged history".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let staged = store.dir.join(".stable.stage-interrupted");
        fs::create_dir_all(staged.join(GENERATION_ASSETS_DIR)).unwrap();
        backup_sqlite(&store.session_file, &staged.join(GENERATION_SQLITE_FILE)).unwrap();
        fs::write(staged.join(GENERATION_MANIFEST_FILE), b"checkpoint-v1\n").unwrap();
        store.mark_generation_publish_ready(&staged).unwrap();

        let listed = store.list().unwrap();

        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "stable");
        assert!(!staged.exists());
        assert!(store.checkpoint_path("stable").exists());
        assert!(
            !store
                .generation_dir("stable")
                .join(GENERATION_PUBLISH_READY_MARKER)
                .exists()
        );
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn staged_empty_rollback_keeps_the_clonefile_source_sidecar_free() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-empty-rollback");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("cleared by an empty checkout".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        let transaction = store.stage_empty_live_rollback().unwrap();
        let staged = transaction.join("new").join(GENERATION_SQLITE_FILE);
        for suffix in SQLITE_SIDECAR_SUFFIXES {
            let sidecar = PathBuf::from(format!("{}{}", staged.display(), suffix));
            assert!(
                !sidecar.exists(),
                "staged DB kept {suffix}; a cached connection forces the restore path off clonefile"
            );
        }
        // Releasing the writer must checkpoint the clear into the main file;
        // discarding an un-checkpointed WAL would resurrect the cleared rows.
        assert_eq!(message_count_sqlite_read_only(&staged).unwrap(), 0);

        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn checkpoint_recovery_discards_complete_unvalidated_staged_generation() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-stage-unvalidated");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("unvalidated history".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let staged = store
            .stage_generation("unvalidated", None, None, None, SnapshotScope::All)
            .unwrap();
        assert!(generation_is_ready(&staged.path));

        assert!(store.list().unwrap().is_empty());
        assert!(!staged.path.exists());
        assert!(!store.generation_dir("unvalidated").exists());
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn checkpoint_list_reclaims_incomplete_staged_generation() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-stage-cleanup");
        let staged = store.dir.join(".orphan.stage-interrupted");
        fs::create_dir_all(&staged).unwrap();
        fs::write(staged.join("partial-assets.bin"), vec![0u8; 64 * 1024]).unwrap();

        assert!(store.list().unwrap().is_empty());
        assert!(!staged.exists());
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn checkpoint_clear_removes_everything_but_live_history_and_base() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-clear");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("live history".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        store.save("a").unwrap();
        store.save("b").unwrap();
        store.set_head("b").unwrap();
        assert_eq!(store.list().unwrap().len(), 2);

        assert_eq!(store.clear().unwrap(), 2);
        assert!(store.list().unwrap().is_empty());
        assert_eq!(store.head_target().unwrap(), None);
        // Live history survives; the base pointer is kept so the next save
        // shows up as an orphan, not a false root.
        assert!(store.session_file.exists());
        assert_eq!(store.base_target().unwrap(), Some("b".to_string()));
        store.save("c").unwrap();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].parent.as_deref(), Some("b"));

        // Clearing again removes the one resaved checkpoint; an empty store
        // is a no-op returning zero.
        assert_eq!(store.clear().unwrap(), 1);
        assert!(store.list().unwrap().is_empty());
        assert_eq!(store.clear().unwrap(), 0);
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn concurrent_checkpoint_saves_respect_session_limit() {
        let history_file = temp_history_file();
        let store = Arc::new(CheckpointStore::new(&history_file, "sess-concurrent"));
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("source".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        let barrier = Arc::new(Barrier::new(MAX_CHECKPOINTS_PER_SESSION + 1));
        let mut tasks = Vec::new();
        for index in 0..=MAX_CHECKPOINTS_PER_SESSION {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            tasks.push(std::thread::spawn(move || {
                barrier.wait();
                store.save(&format!("checkpoint-{index}")).is_ok()
            }));
        }
        let saved = tasks
            .into_iter()
            .filter_map(|task| task.join().ok())
            .filter(|saved| *saved)
            .count();

        assert_eq!(saved, MAX_CHECKPOINTS_PER_SESSION);
        assert_eq!(store.list().unwrap().len(), MAX_CHECKPOINTS_PER_SESSION);
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn save_list_rollback_delete_roundtrip() {
        let history_file = temp_history_file();
        let session_id = "sess-abc";
        let store = CheckpointStore::new(&history_file, session_id);

        // save must fail before any session file exists.
        assert!(store.save("c1").is_err());

        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("v1".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        let ckpt = store.save("c1").unwrap();
        assert!(ckpt.exists());

        // Change the live history to "v2".
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "assistant".to_string(),
                content: Value::String("v2".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "c1");

        // Roll back to c1; the live history should be restored to only "v1".
        store.rollback("c1").unwrap();
        let restored = build_message_arr(10, &store.session_file).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].content, Value::String("v1".to_string()));

        // Rolling back a nonexistent checkpoint must error.
        assert!(store.rollback("nope").is_err());

        // c1 is main's tip, so deleting it while a branch references it is
        // refused (Git-style). Re-attach to main and move its tip past c1 with
        // a new save; then c1 is unreferenced and becomes deletable.
        let err = store.delete("c1").unwrap_err();
        assert!(
            err.to_string().contains("referenced by branch main"),
            "unexpected error: {err}"
        );
        store.attach_branch("main").unwrap();
        append_history_messages(&store.session_file, &[lineage_msg("v3")]).unwrap();
        store.save("c2").unwrap();
        assert!(store.delete("c1").unwrap());
        assert!(!store.delete("c1").unwrap());
        let remaining = store.list().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].name, "c2");

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn commit_message_roundtrips_without_changing_legacy_saves() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-message");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();

        let message = "Fix login flow\n\nKeep the old checkpoint format readable. 🚀";
        store
            .save_with_message("with-message", Some(message))
            .unwrap();
        store.save("legacy").unwrap();

        let listed = store.list().unwrap();
        assert_eq!(
            listed
                .iter()
                .find(|checkpoint| checkpoint.name == "with-message")
                .and_then(|checkpoint| checkpoint.message.as_deref()),
            Some(message)
        );
        assert_eq!(
            listed
                .iter()
                .find(|checkpoint| checkpoint.name == "legacy")
                .and_then(|checkpoint| checkpoint.message.as_deref()),
            None
        );

        let manifest = read_generation_manifest(&store.generation_dir("with-message")).unwrap();
        assert_eq!(manifest.message.as_deref(), Some(message));
        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn head_pointer_tracks_current_checkpoint_and_clears_on_delete() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-head");
        // An unborn HEAD has no checkpoint target.
        assert_eq!(store.head_target().unwrap(), None);

        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("v1".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        store.save("c1").unwrap();
        assert_eq!(store.head_target().unwrap().as_deref(), Some("c1"));
        // The pointer file must not show up as a checkpoint.
        assert_eq!(
            store
                .list()
                .unwrap()
                .iter()
                .map(|cp| cp.name.clone())
                .collect::<Vec<_>>(),
            vec!["c1".to_string()]
        );

        // Reserved names can never become checkpoint directories.
        assert!(store.save("HEAD").is_err());
        assert!(store.save("@").is_err());
        assert!(store.save("-").is_err());

        // c1 is main's tip, so deleting it while a branch references it is
        // refused. Move the branch tip away, check c1 out detached, then
        // deleting the HEAD target clears the pointer without touching history.
        let err = store.delete("c1").unwrap_err();
        assert!(
            err.to_string().contains("referenced by branch"),
            "unexpected error: {err}"
        );
        append_history_messages(&store.session_file, &[lineage_msg("v2")]).unwrap();
        store.save("c2").unwrap();
        store.rollback("c1").unwrap();
        assert_eq!(store.head_target().unwrap().as_deref(), Some("c1"));
        assert!(store.delete("c1").unwrap());
        assert_eq!(store.head_target().unwrap(), None);

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    fn lineage_msg(content: &str) -> Message {
        Message {
            role: "user".to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    fn lineage_parent_of(store: &CheckpointStore, name: &str) -> Option<String> {
        store
            .list()
            .unwrap()
            .into_iter()
            .find(|cp| cp.name == name)
            .and_then(|cp| cp.parent)
    }

    #[test]
    fn save_chains_parents_linearly_through_live_base() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-lineage");
        assert_eq!(store.base_target().unwrap(), None);

        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("a").unwrap();
        assert_eq!(lineage_parent_of(&store, "a"), None);
        assert_eq!(store.base_target().unwrap().as_deref(), Some("a"));

        append_history_messages(&store.session_file, &[lineage_msg("v2")]).unwrap();
        store.save("b").unwrap();
        // Newest-first: b records the live base (a) as its parent.
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name, "b");
        assert_eq!(listed[0].parent.as_deref(), Some("a"));
        assert_eq!(listed[1].name, "a");
        assert_eq!(listed[1].parent, None);
        assert_eq!(store.base_target().unwrap().as_deref(), Some("b"));
        // The base pointer file must not show up as a checkpoint.
        assert_eq!(listed.len(), 2);

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn rollback_branch_records_branch_parent() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-branch");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("a").unwrap();
        append_history_messages(&store.session_file, &[lineage_msg("v2")]).unwrap();
        store.save("b").unwrap();

        // Roll back to a and continue there: the next save must be a child of
        // a, not of the newest checkpoint b.
        store.rollback("a").unwrap();
        assert_eq!(store.base_target().unwrap().as_deref(), Some("a"));
        append_history_messages(&store.session_file, &[lineage_msg("v3")]).unwrap();
        store.save("c").unwrap();

        assert_eq!(lineage_parent_of(&store, "a"), None);
        assert_eq!(lineage_parent_of(&store, "b"), Some("a".to_string()));
        assert_eq!(lineage_parent_of(&store, "c"), Some("a".to_string()));
        assert_eq!(store.base_target().unwrap().as_deref(), Some("c"));

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn checkpoint_names_are_immutable() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-resave");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("a").unwrap();
        store.save("b").unwrap();
        let error = store.save("b").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(lineage_parent_of(&store, "b"), Some("a".to_string()));
        assert_eq!(lineage_parent_of(&store, "a"), None);

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn new_store_starts_on_unborn_main_and_advances_it() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-unborn-branch");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();

        assert_eq!(
            store.list_branches().unwrap(),
            vec![CheckpointBranch {
                name: "main".to_string(),
                target: None,
                is_dangling: false,
            }]
        );
        assert_eq!(
            store.head_state().unwrap(),
            CheckpointHead::Attached {
                branch: "main".to_string(),
                target: None,
            }
        );
        assert_eq!(
            store.delete_branch("main").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );

        store.save("first").unwrap();
        assert_eq!(lineage_parent_of(&store, "first"), None);
        assert_eq!(
            store.head_state().unwrap(),
            CheckpointHead::Attached {
                branch: "main".to_string(),
                target: Some("first".to_string()),
            }
        );
        assert_eq!(
            store.list_branches().unwrap()[0].target.as_deref(),
            Some("first")
        );
        store.create_branch("topic", Some("first")).unwrap();
        store.switch_branch("topic").unwrap();
        let error = store.delete_branch("main").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            error
                .to_string()
                .contains("cannot delete protected default branch 'main'")
        );
        // Case-insensitive filesystems must not let a differently-cased path
        // bypass the default-branch protection.
        if store.branch_path("MAIN").exists() {
            assert_eq!(
                store.delete_branch("MAIN").unwrap_err().kind(),
                io::ErrorKind::PermissionDenied
            );
        }

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn clear_recreates_unborn_main() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-clear-main");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("first").unwrap();

        assert_eq!(store.clear().unwrap(), 1);
        assert!(store.list().unwrap().is_empty());
        assert_eq!(
            store.head_state().unwrap(),
            CheckpointHead::Attached {
                branch: "main".to_string(),
                target: None,
            }
        );

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn previous_checkout_toggles_between_branches_and_detached() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-previous-checkout");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();

        // No navigation yet: nothing to go back to.
        assert_eq!(store.previous_head_state().unwrap(), None);

        store.save("c1").unwrap();
        // Saving moves HEAD with the branch; it is not a navigation.
        assert_eq!(store.previous_head_state().unwrap(), None);

        store.create_branch("b2", None).unwrap();
        store.switch_branch("b2").unwrap();
        assert_eq!(
            store.previous_head_state().unwrap(),
            Some(CheckpointHead::Attached {
                branch: "main".to_string(),
                target: Some("c1".to_string()),
            })
        );

        // A no-op re-attach must not clobber `-`.
        store.attach_branch("b2").unwrap();
        assert_eq!(
            store.previous_head_state().unwrap(),
            Some(CheckpointHead::Attached {
                branch: "main".to_string(),
                target: Some("c1".to_string()),
            })
        );

        // Toggling back records the branch we just left.
        store.switch_branch("main").unwrap();
        assert_eq!(
            store.previous_head_state().unwrap(),
            Some(CheckpointHead::Attached {
                branch: "b2".to_string(),
                target: Some("c1".to_string()),
            })
        );

        // Detaching records the attached branch we left ...
        store.rollback("c1").unwrap();
        assert_eq!(
            store.previous_head_state().unwrap(),
            Some(CheckpointHead::Attached {
                branch: "main".to_string(),
                target: Some("c1".to_string()),
            })
        );

        // ... and re-attaching records the detached checkout we left.
        store.attach_branch("main").unwrap();
        assert_eq!(
            store.previous_head_state().unwrap(),
            Some(CheckpointHead::Detached(Some("c1".to_string())))
        );

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn repaired_unborn_main_can_create_an_unborn_branch() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-repair-unborn-main");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        assert_eq!(store.list_branches().unwrap().len(), 1);
        store.set_base_unlocked("next_1").unwrap();
        store
            .write_ref_unlocked(&store.branch_path(DEFAULT_BRANCH_NAME), "next_1")
            .unwrap();
        fs::remove_file(store.dir.join(HEAD_REF_FILE)).unwrap();

        assert_eq!(
            store.current_status_label().unwrap().as_deref(),
            Some("main@-")
        );
        assert_eq!(store.base_target().unwrap(), None);
        assert_eq!(
            store.branch_target_unlocked(DEFAULT_BRANCH_NAME).unwrap(),
            Some(None)
        );
        assert_eq!(
            store.head_state().unwrap(),
            CheckpointHead::Attached {
                branch: "main".to_string(),
                target: None,
            }
        );

        store.create_branch("check", None).unwrap();
        assert_eq!(
            store.current_status_label().unwrap().as_deref(),
            Some("main@-")
        );
        assert_eq!(store.branch_target_unlocked("main").unwrap(), Some(None));
        assert_eq!(store.branch_target_unlocked("check").unwrap(), Some(None));
        assert!(
            !store
                .live_matches_base(&build_message_arr(10, &store.session_file).unwrap())
                .unwrap()
        );

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn dangling_branch_targets_are_reported_and_not_reused() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-dangling-branch");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("first").unwrap();
        fs::remove_dir_all(store.generation_dir("first")).unwrap();

        let branches = store.list_branches().unwrap();
        assert_eq!(branches.len(), 1);
        assert_eq!(branches[0].name, "main");
        assert_eq!(branches[0].target.as_deref(), Some("first"));
        assert!(branches[0].is_dangling);
        assert_eq!(store.current_status_label().unwrap(), None);

        let error = store.create_branch("topic", None).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert!(
            error
                .to_string()
                .contains("checkpoint 'first' does not exist")
        );

        let error = store.prepare_branch("topic", Some("main")).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert!(
            error
                .to_string()
                .contains("branch 'main' points to missing checkpoint 'first'")
        );

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn switching_to_unborn_branch_clears_other_branch_live_state() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-unborn-switch");
        store.create_branch("b2", None).unwrap();
        store.create_branch("b1", None).unwrap();
        store.switch_branch("b1").unwrap();
        append_history_messages(&store.session_file, &[lineage_msg("b1-unsaved")]).unwrap();
        assert_eq!(build_message_arr(10, &store.session_file).unwrap().len(), 1);

        store.switch_branch("b2").unwrap();

        assert!(
            build_message_arr(10, &store.session_file)
                .unwrap()
                .is_empty()
        );
        assert!(store.live_matches_base(&[]).unwrap());
        assert_eq!(
            store.head_state().unwrap(),
            CheckpointHead::Attached {
                branch: "b2".to_string(),
                target: None,
            }
        );

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn empty_live_session_with_checkpoint_state_is_not_disposable() {
        let history_file = temp_history_file();
        let session_id = "sess-empty-live-with-checkpoint";
        let store = CheckpointStore::new(&history_file, session_id);
        store.create_branch("check", None).unwrap();
        store.switch_branch("check").unwrap();
        append_history_messages(&store.session_file, &[lineage_msg("branch-history")]).unwrap();
        store.save("verified_tag").unwrap();
        store.switch_branch(DEFAULT_BRANCH_NAME).unwrap();

        assert!(
            build_message_arr(10, &store.session_file)
                .unwrap()
                .is_empty()
        );
        assert!(
            !SessionStore::new(&history_file)
                .is_empty_session(session_id)
                .unwrap()
        );

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn attached_branch_advances_without_losing_alternate_history() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-branch");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("c1").unwrap();
        store.create_branch("c2", Some("c1")).unwrap();
        store.switch_branch("c2").unwrap();

        append_history_messages(&store.session_file, &[lineage_msg("branch-v2")]).unwrap();
        store.save("c2-1").unwrap();
        assert_eq!(
            store.head_state().unwrap(),
            CheckpointHead::Attached {
                branch: "c2".to_string(),
                target: Some("c2-1".to_string()),
            }
        );

        store.rollback("c1").unwrap();
        append_history_messages(&store.session_file, &[lineage_msg("alternate-v2")]).unwrap();
        store.save("alternate").unwrap();
        store.switch_branch("c2").unwrap();
        let restored = build_message_arr(10, &store.session_file).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[1].content, Value::String("branch-v2".to_string()));
        assert_eq!(lineage_parent_of(&store, "c2-1"), Some("c1".to_string()));
        assert_eq!(
            lineage_parent_of(&store, "alternate"),
            Some("c1".to_string())
        );
        assert_eq!(
            store.delete("c2-1").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );

        store.rollback("alternate").unwrap();
        assert!(store.delete_branch("c2").unwrap());
        assert!(store.delete("c2-1").unwrap());

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn attach_branch_does_not_restore_the_session_database() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-attach-only");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("c1").unwrap();
        store.create_branch("topic", Some("c1")).unwrap();

        let connection = rusqlite::Connection::open(&store.session_file).unwrap();
        connection
            .execute_batch(
                "CREATE TABLE attach_marker(value INTEGER); \
                 INSERT INTO attach_marker VALUES (7);",
            )
            .unwrap();
        drop(connection);

        store.attach_branch("topic").unwrap();
        assert_eq!(
            store.head_state().unwrap(),
            CheckpointHead::Attached {
                branch: "topic".to_string(),
                target: Some("c1".to_string()),
            }
        );
        let connection = rusqlite::Connection::open(&store.session_file).unwrap();
        let marker: i64 = connection
            .query_row("SELECT value FROM attach_marker", [], |row| row.get(0))
            .unwrap();
        assert_eq!(marker, 7);

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn previous_head_write_failure_does_not_fail_committed_navigation() {
        for operation in ["rollback", "attach", "switch", "unborn"] {
            for block_rename in [false, true] {
                let history_file = temp_history_file();
                let store = CheckpointStore::new(&history_file, "sess-prev-failure");
                store.create_branch("empty", None).unwrap();
                append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
                store.save("c1").unwrap();
                append_history_messages(&store.session_file, &[lineage_msg("v2")]).unwrap();
                store.save("c2").unwrap();
                let target = if operation == "attach" { "c2" } else { "c1" };
                store.create_branch("topic", Some(target)).unwrap();
                let before = build_message_arr(10, &store.session_file).unwrap();
                let previous = store.dir.join(PREV_HEAD_REF_FILE);
                let temp = previous.with_extension(format!("tmp-{}", std::process::id()));
                if block_rename {
                    fs::create_dir(&previous).unwrap();
                } else {
                    fs::write(&previous, "c1\n").unwrap();
                    fs::create_dir(&temp).unwrap();
                }

                let (result, head, base, count) = match operation {
                    "rollback" => (store.rollback("c1"), "c1", Some("c1"), 1),
                    "attach" => (
                        store.attach_branch("topic"),
                        "ref: branches/topic",
                        Some("c2"),
                        2,
                    ),
                    "switch" => (
                        store.switch_branch("topic"),
                        "ref: branches/topic",
                        Some("c1"),
                        1,
                    ),
                    _ => (store.switch_branch("empty"), "ref: branches/empty", None, 0),
                };
                assert!(
                    result.is_ok(),
                    "{operation}, block_rename={block_rename}: {result:?}"
                );
                assert_eq!(store.head_raw_unlocked().unwrap().as_deref(), Some(head));
                assert_eq!(store.base_target().unwrap().as_deref(), base);
                assert_eq!(
                    CheckpointStore::read_optional_ref_unlocked(&store.dir.join(BASE_REF_FILE))
                        .unwrap()
                        .as_deref(),
                    base
                );
                assert_eq!(
                    build_message_arr(10, &store.session_file).unwrap(),
                    before[..count]
                );
                if block_rename {
                    assert!(previous.is_dir());
                    assert!(!temp.exists());
                } else {
                    assert_eq!(fs::read_to_string(previous).unwrap(), "c1\n");
                }
                fs::remove_dir_all(history_file.parent().unwrap()).unwrap();
            }
        }
    }

    #[test]
    fn rollback_ref_write_failure_leaves_live_history_unchanged() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-ref-failure");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("c1").unwrap();
        append_history_messages(&store.session_file, &[lineage_msg("v2")]).unwrap();
        store.save("c2").unwrap();
        append_history_messages(&store.session_file, &[lineage_msg("unsaved")]).unwrap();
        let before = build_message_arr(10, &store.session_file).unwrap();

        let blocked_temp = store
            .dir
            .join(BASE_REF_FILE)
            .with_extension(format!("tmp-{}", std::process::id()));
        fs::create_dir(&blocked_temp).unwrap();
        assert!(store.rollback("c1").is_err());

        assert_eq!(build_message_arr(10, &store.session_file).unwrap(), before);
        assert_eq!(store.head_target().unwrap().as_deref(), Some("c2"));
        assert_eq!(
            fs::read_to_string(store.dir.join(BASE_REF_FILE))
                .unwrap()
                .trim(),
            "c2"
        );

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn deleting_parent_keeps_child_as_orphan() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-orphan");
        append_history_messages(&store.session_file, &[lineage_msg("v1")]).unwrap();
        store.save("a").unwrap();
        store.save("b").unwrap();
        assert!(store.delete("a").unwrap());
        // The child keeps its (now dangling) parent so the tree can mark it.
        assert_eq!(lineage_parent_of(&store, "b"), Some("a".to_string()));
        // b is main's tip, so deleting it while a branch references it is
        // refused. Move the branch tip past b, then b is unreferenced and
        // deletable; the live history still derives from the new tip.
        let err = store.delete("b").unwrap_err();
        assert!(
            err.to_string().contains("referenced by branch"),
            "unexpected error: {err}"
        );
        append_history_messages(&store.session_file, &[lineage_msg("v2")]).unwrap();
        store.save("c").unwrap();
        assert!(store.delete("b").unwrap());
        assert_eq!(store.base_target().unwrap().as_deref(), Some("c"));

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn legacy_v1_checkpoints_chain_in_save_order() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-legacy-chain");
        // Creation order matches name-descending tie-break, so the fallback
        // chain is deterministic whatever the filesystem timestamp granularity.
        for name in ["chain-aa", "chain-bb"] {
            let dir = store.generation_dir(name);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join(GENERATION_MANIFEST_FILE), b"checkpoint-v1\n").unwrap();
            // `generation_is_ready` also gates on these; `list` never opens them.
            fs::write(dir.join(GENERATION_SQLITE_FILE), b"").unwrap();
            fs::create_dir_all(dir.join(GENERATION_ASSETS_DIR)).unwrap();
        }
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name, "chain-bb");
        assert_eq!(listed[0].parent.as_deref(), Some("chain-aa"));
        assert_eq!(listed[1].name, "chain-aa");
        assert_eq!(listed[1].parent, None);

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn manifest_parent_parse_covers_v1_v2_and_garbage() {
        let history_file = temp_history_file();
        let root = history_file.parent().unwrap().join("manifests");
        let write = |name: &str, body: &[u8]| {
            let dir = root.join(name);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join(GENERATION_MANIFEST_FILE), body).unwrap();
            dir
        };
        assert_eq!(
            read_generation_parent(&write("v1", b"checkpoint-v1\n")),
            None
        );
        assert_eq!(
            read_generation_parent(&write("root", b"checkpoint-v2\nparent: -\n")),
            Some(None)
        );
        assert_eq!(
            read_generation_parent(&write("child", b"checkpoint-v2\nparent: a\n")),
            Some(Some("a".to_string()))
        );
        assert_eq!(read_generation_parent(&write("garbage", b"nope\n")), None);
        assert_eq!(read_generation_parent(&root.join("missing")), None);
        assert_eq!(
            generation_manifest_body(None, 0, None, None, None, None),
            "checkpoint-v2\nparent: -\nsaved_at: 0\n"
        );
        assert_eq!(
            generation_manifest_body(Some("a"), 7, None, None, None, None),
            "checkpoint-v2\nparent: a\nsaved_at: 7\n"
        );
        // Pre-timestamp manifests still parse (timestamp falls back to mtime).
        assert_eq!(
            read_generation_manifest(&write("old", b"checkpoint-v2\nparent: a\n"))
                .map(|manifest| (manifest.parent, manifest.saved_at)),
            Some((Some("a".to_string()), None))
        );
        assert_eq!(
            read_generation_manifest(&write("new", b"checkpoint-v2\nparent: a\nsaved_at: 7\n"))
                .map(|manifest| (manifest.parent, manifest.saved_at)),
            Some((Some("a".to_string()), Some(7)))
        );

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn live_matches_checkpoint_tracks_live_edits() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-match");
        let message = |content: &str| Message {
            role: "user".to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };

        assert!(store.live_matches_base(&[]).unwrap());
        append_history_messages(&store.session_file, &[message("v1")]).unwrap();
        let unsaved = build_message_arr(10, &store.session_file).unwrap();
        assert!(!store.live_matches_base(&unsaved).unwrap());
        store.save("c1").unwrap();
        assert_eq!(store.base_target().unwrap().as_deref(), Some("c1"));
        assert_eq!(store.head_target().unwrap().as_deref(), Some("c1"));
        let live = build_message_arr(10, &store.session_file).unwrap();
        // Just saved: live matches the snapshot.
        assert!(store.live_matches_checkpoint(&live, "c1").unwrap());
        assert!(store.live_matches_base(&live).unwrap());
        // Runtime asset churn without a new canonical turn is still clean.
        fs::create_dir_all(&store.session_assets).unwrap();
        fs::write(store.session_assets.join("runtime-cache"), b"derived").unwrap();
        assert!(store.live_matches_checkpoint(&live, "c1").unwrap());
        // Unknown names never match.
        assert!(!store.live_matches_checkpoint(&live, "nope").unwrap());

        // A new turn diverges live from the snapshot.
        append_history_messages(&store.session_file, &[message("v2")]).unwrap();
        let live = build_message_arr(10, &store.session_file).unwrap();
        assert!(!store.live_matches_checkpoint(&live, "c1").unwrap());
        assert!(!store.live_matches_base(&live).unwrap());

        // Rolling back restores the match.
        store.rollback("c1").unwrap();
        let live = build_message_arr(10, &store.session_file).unwrap();
        assert!(store.live_matches_checkpoint(&live, "c1").unwrap());
        assert!(store.live_matches_base(&live).unwrap());
        assert_eq!(store.base_target().unwrap().as_deref(), Some("c1"));
        assert_eq!(store.head_target().unwrap().as_deref(), Some("c1"));

        // Rewinding all canonical messages is still dirty against a non-empty BASE.
        clear_session_history_sqlite(&store.session_file).unwrap();
        let live = build_message_arr(10, &store.session_file).unwrap();
        assert!(live.is_empty());
        assert!(!store.live_matches_base(&live).unwrap());

        // Saved listings carry the manifest timestamp, not the dir mtime.
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert!(listed[0].modified_local.is_some());

        if let Some(grandparent) = history_file.parent() {
            let _ = fs::remove_dir_all(grandparent);
        }
    }

    #[test]
    fn checkpoint_live_match_equal_count_checks_every_message_field() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-equal-count");
        let messages: Vec<Message> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": "request"},
            {
                "role": "assistant",
                "content": {"text": "answer", "version": 1},
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
                }],
                "tool_call_id": "reply-1",
                "reasoning_content": "original reasoning"
            },
            {"role": "tool", "content": "result", "tool_call_id": "call-1"}
        ]))
        .unwrap();
        append_history_messages(&store.session_file, &messages).unwrap();
        store.save("c1").unwrap();
        assert!(store.live_matches_checkpoint(&messages, "c1").unwrap());

        let mutations: [(&str, fn(&mut Message)); 9] = [
            ("role", |message| message.role = "tool".to_string()),
            ("content", |message| {
                message.content["version"] = Value::from(2)
            }),
            ("tool_calls", |message| message.tool_calls = None),
            ("tool_call_id", |message| message.tool_call_id = None),
            ("reasoning_content", |message| {
                message.reasoning_content = None
            }),
            ("tool call id", |message| {
                message.tool_calls.as_mut().unwrap()[0].id = "call-2".to_string();
            }),
            ("tool call type", |message| {
                message.tool_calls.as_mut().unwrap()[0].tool_type = "other".to_string();
            }),
            ("tool function name", |message| {
                message.tool_calls.as_mut().unwrap()[0].function.name = "write_file".to_string();
            }),
            ("tool arguments", |message| {
                message.tool_calls.as_mut().unwrap()[0].function.arguments =
                    "{ \"path\": \"a.rs\" }".to_string();
            }),
        ];
        for (field, mutate) in mutations {
            let mut live = messages.clone();
            mutate(&mut live[1]);
            assert!(
                !store.live_matches_checkpoint(&live, "c1").unwrap(),
                "{field}"
            );
            assert!(!store.live_matches_base(&live).unwrap(), "{field}");
            assert_eq!(
                store
                    .live_matches_base_with_target_diff(&live, "c1")
                    .unwrap(),
                (false, Some((3, 1))),
                "{field}"
            );
            assert_eq!(
                store.checkpoint_live_diff(&live, "c1").unwrap(),
                Some((3, 1)),
                "{field}"
            );
        }
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_live_match_retains_diff_only_for_compared_base_target() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-cached-diff");
        assert_eq!(
            store.live_matches_base_with_target_diff(&[], "c1").unwrap(),
            (true, None)
        );
        let messages: Vec<Message> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": "request"},
            {"role": "assistant", "content": "answer"}
        ]))
        .unwrap();
        append_history_messages(&store.session_file, &messages).unwrap();
        assert_eq!(
            store
                .live_matches_base_with_target_diff(&messages, "c1")
                .unwrap(),
            (false, None)
        );
        store.save("c1").unwrap();
        assert_eq!(
            store
                .live_matches_base_with_target_diff(&messages, "c1")
                .unwrap(),
            (true, Some((2, 2)))
        );
        assert_eq!(
            store
                .live_matches_base_with_target_diff(&messages, "other")
                .unwrap(),
            (true, None)
        );

        let mut longer = messages.clone();
        longer.push(messages[0].clone());
        assert_eq!(
            store
                .live_matches_base_with_target_diff(&longer, "c1")
                .unwrap(),
            (false, None)
        );
        assert_eq!(
            store.checkpoint_live_diff(&longer, "c1").unwrap(),
            Some((2, 2))
        );
        assert_eq!(
            store.checkpoint_live_diff(&messages, "missing").unwrap(),
            None
        );
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_live_match_preserves_decoded_json_semantics() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-decoded-match");
        let messages: Vec<Message> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": "plain text"},
            {"role": "assistant", "content": {"a": 1, "b": 2}}
        ]))
        .unwrap();
        append_history_messages(&store.session_file, &messages).unwrap();
        store.save("c1").unwrap();
        let source = store.checkpoint_source_unlocked("c1").unwrap().unwrap();
        let sqlite = match source {
            CheckpointSource::Generation { sqlite, .. } | CheckpointSource::Legacy { sqlite } => {
                sqlite
            }
        };
        let conn = rusqlite::Connection::open(&sqlite).unwrap();
        // Raw text and malformed tool calls retain the existing tolerant decoding.
        conn.execute(
            "UPDATE messages SET content = ?1, tool_calls = ?2 WHERE id = 1",
            rusqlite::params!["plain text", "invalid tool calls"],
        )
        .unwrap();
        conn.execute(
            "UPDATE messages SET content = ?1 WHERE id = 2",
            ["{ \"b\": 2, \"a\": 1 }"],
        )
        .unwrap();
        drop(conn);

        assert_eq!(
            read_all_messages_sqlite_read_only(&sqlite).unwrap(),
            messages
        );
        assert!(store.live_matches_checkpoint(&messages, "c1").unwrap());
        assert!(store.live_matches_base(&messages).unwrap());
        assert_eq!(
            store
                .live_matches_base_with_target_diff(&messages, "c1")
                .unwrap(),
            (true, Some((2, 2)))
        );
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn checkpoint_restores_wal_history_and_context_assets() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-assets");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("before checkpoint".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let checkpoint_asset = store
            .session_assets
            .join("context-checkpoints")
            .join("durable.md");
        fs::create_dir_all(checkpoint_asset.parent().unwrap()).unwrap();
        fs::write(&checkpoint_asset, "before asset").unwrap();
        let scratch_asset = store.session_assets.join("tmp").join("workspace.bin");
        fs::create_dir_all(scratch_asset.parent().unwrap()).unwrap();
        fs::write(&scratch_asset, "before scratch").unwrap();

        store.save("stable").unwrap();
        assert!(store.checkpoint_assets_path("stable").exists());
        assert!(
            store
                .checkpoint_assets_path("stable")
                .join("tmp/workspace.bin")
                .exists()
        );
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert!(
            listed[0].size_bytes
                >= fs::metadata(store.checkpoint_path("stable")).unwrap().len()
                    + "before asset".len() as u64
        );
        #[cfg(target_os = "macos")]
        assert!(listed[0].storage_bytes < listed[0].size_bytes);

        append_history_messages(
            &store.session_file,
            &[Message {
                role: "assistant".to_string(),
                content: Value::String("after checkpoint".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        fs::write(&checkpoint_asset, "after asset").unwrap();
        fs::write(&scratch_asset, "after_ scratch").unwrap();

        store.rollback("stable").unwrap();
        let restored = build_message_arr(10, &store.session_file).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(
            restored[0].content,
            Value::String("before checkpoint".to_string())
        );
        assert_eq!(
            fs::read_to_string(checkpoint_asset).unwrap(),
            "before asset"
        );
        assert_eq!(fs::read_to_string(scratch_asset).unwrap(), "before scratch");

        assert_eq!(store.clear().unwrap(), 1);
        assert!(!store.checkpoint_assets_path("stable").exists());
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cow_snapshot_charges_allocated_copy_not_logical_asset_size() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-large-cow");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("large workspace".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let sparse = store.session_assets.join("tmp/large-workspace.bin");
        fs::create_dir_all(sparse.parent().unwrap()).unwrap();
        fs::File::create(&sparse)
            .unwrap()
            .set_len(MAX_CHECKPOINT_STORAGE_BYTES + 1)
            .unwrap();

        store.save("large-cow").unwrap();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert!(listed[0].size_bytes > MAX_CHECKPOINT_STORAGE_BYTES);
        assert!(listed[0].storage_bytes < MAX_CHECKPOINT_STORAGE_BYTES);

        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn legacy_sqlite_only_checkpoint_keeps_current_assets() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-legacy");
        let legacy_path = store.legacy_checkpoint_path("legacy");
        append_history_messages(
            &legacy_path,
            &[Message {
                role: "user".to_string(),
                content: Value::String("legacy history".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let live_asset = store
            .session_assets
            .join("context-checkpoints")
            .join("live.md");
        fs::create_dir_all(live_asset.parent().unwrap()).unwrap();
        fs::write(&live_asset, "current asset").unwrap();

        store.rollback("legacy").unwrap();

        assert_eq!(
            build_message_arr(10, &store.session_file).unwrap()[0].content,
            Value::String("legacy history".to_string())
        );
        assert_eq!(fs::read_to_string(live_asset).unwrap(), "current asset");
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn startup_recovery_completes_interrupted_live_rollback() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-rollback-recovery");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("before".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let live_asset = store
            .session_assets
            .join("context-checkpoints")
            .join("state.md");
        fs::create_dir_all(live_asset.parent().unwrap()).unwrap();
        fs::write(&live_asset, "before asset").unwrap();
        store.save("stable").unwrap();

        append_history_messages(
            &store.session_file,
            &[Message {
                role: "assistant".to_string(),
                content: Value::String("after".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        fs::write(&live_asset, "after asset").unwrap();

        let transaction = store
            .stage_live_rollback(&store.checkpoint_path("stable"), Some("stable"))
            .unwrap();
        assert!(transaction.exists());

        store.recover().unwrap();

        let restored = build_message_arr(10, &store.session_file).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].content, Value::String("before".to_string()));
        assert_eq!(fs::read_to_string(live_asset).unwrap(), "before asset");
        assert!(!transaction.exists());
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn startup_recovery_does_not_replay_published_live_rollback() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-rollback-idempotent-recovery");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("before".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let live_asset = store
            .session_assets
            .join("context-checkpoints")
            .join("working-checkpoint.md");
        fs::create_dir_all(live_asset.parent().unwrap()).unwrap();
        fs::write(&live_asset, "before working checkpoint").unwrap();
        store.save("stable").unwrap();

        append_history_messages(
            &store.session_file,
            &[Message {
                role: "assistant".to_string(),
                content: Value::String("after".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        fs::write(&live_asset, "after working checkpoint").unwrap();

        let transaction = store
            .stage_live_rollback(&store.checkpoint_path("stable"), Some("stable"))
            .unwrap();
        let transaction_id = live_rollback_transaction_id(&transaction).unwrap();
        restore_checkpoint_assets(
            &store.checkpoint_assets_path("stable"),
            &store.session_assets,
            None,
        )
        .unwrap();
        restore_sqlite_after_rollback_with_transaction(
            &transaction.join("new").join(GENERATION_SQLITE_FILE),
            &store.session_file,
            Some(&transaction_id),
        )
        .unwrap();
        assert!(
            live_rollback_transaction_is_published(&store.session_file, &transaction_id).unwrap()
        );

        append_history_messages(
            &store.session_file,
            &[Message {
                role: "assistant".to_string(),
                content: Value::String("after published rollback".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        fs::write(&live_asset, "after published rollback working checkpoint").unwrap();

        store.recover().unwrap();

        let restored = build_message_arr(10, &store.session_file).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[0].content, Value::String("before".to_string()));
        assert_eq!(
            restored[1].content,
            Value::String("after published rollback".to_string())
        );
        assert_eq!(
            fs::read_to_string(live_asset).unwrap(),
            "after published rollback working checkpoint"
        );
        assert!(!transaction.exists());
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn rollback_publish_removes_sidecars_without_a_live_main_db() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-rollback-sidecar-publish");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("checkpoint history".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        store.save("stable").unwrap();
        let transaction = store
            .stage_live_rollback(&store.checkpoint_path("stable"), Some("stable"))
            .unwrap();
        let transaction_id = live_rollback_transaction_id(&transaction).unwrap();

        fs::remove_file(&store.session_file).unwrap();
        let sidecars = ["-wal", "-shm", "-journal"]
            .map(|suffix| PathBuf::from(format!("{}{}", store.session_file.display(), suffix)));
        for sidecar in &sidecars {
            fs::write(sidecar, b"stale sidecar").unwrap();
        }

        restore_sqlite_after_rollback_with_transaction(
            &transaction.join("new").join(GENERATION_SQLITE_FILE),
            &store.session_file,
            Some(&transaction_id),
        )
        .unwrap();

        assert!(store.session_file.is_file());
        assert!(sidecars.iter().all(|sidecar| !sidecar.exists()));
        assert_eq!(
            build_message_arr(10, &store.session_file).unwrap()[0].content,
            Value::String("checkpoint history".to_string())
        );
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn startup_recovery_reclaims_incomplete_live_rollback_transaction() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-rollback-stage-cleanup");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("live history".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let transaction = store
            .dir
            .join(format!("{LIVE_ROLLBACK_PREFIX}{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&transaction).unwrap();
        fs::write(transaction.join(LIVE_ROLLBACK_MANIFEST), b"commit\n").unwrap();

        store.recover().unwrap();

        assert!(!transaction.exists());
        assert_eq!(
            build_message_arr(10, &store.session_file).unwrap()[0].content,
            Value::String("live history".to_string())
        );
        assert!(store.save("stable").unwrap().exists());
        if let Some(root) = history_file.parent() {
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn restoring_checkpoint_assets_preserves_concurrent_unique_files() {
        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-assets-restore-{}",
            uuid::Uuid::new_v4()
        ));
        let checkpoint_assets = root.join("checkpoint");
        let live_assets = root.join("live");
        fs::create_dir_all(&checkpoint_assets).unwrap();
        fs::create_dir_all(&live_assets).unwrap();
        fs::write(checkpoint_assets.join("existing.md"), "checkpoint").unwrap();
        fs::write(live_assets.join("existing.md"), "newer").unwrap();
        fs::write(live_assets.join("concurrent.md"), "concurrent output").unwrap();

        restore_checkpoint_assets(&checkpoint_assets, &live_assets, None).unwrap();

        assert_eq!(
            fs::read_to_string(live_assets.join("existing.md")).unwrap(),
            "checkpoint"
        );
        assert_eq!(
            fs::read_to_string(live_assets.join("concurrent.md")).unwrap(),
            "concurrent output"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn restoring_checkpoint_assets_replaces_read_only_files() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-assets-read-only-{}",
            uuid::Uuid::new_v4()
        ));
        let checkpoint_assets = root.join("checkpoint");
        let live_assets = root.join("live");
        fs::create_dir_all(&checkpoint_assets).unwrap();
        fs::create_dir_all(&live_assets).unwrap();
        let source = checkpoint_assets.join("cache-entry");
        let destination = live_assets.join("cache-entry");
        fs::write(&source, "checkpoint").unwrap();
        fs::write(&destination, "newer").unwrap();
        fs::set_permissions(&source, fs::Permissions::from_mode(0o444)).unwrap();
        fs::set_permissions(&destination, fs::Permissions::from_mode(0o444)).unwrap();

        restore_checkpoint_assets(&checkpoint_assets, &live_assets, None).unwrap();

        assert_eq!(fs::read_to_string(&destination).unwrap(), "checkpoint");
        assert_eq!(
            fs::metadata(&destination).unwrap().permissions().mode() & 0o777,
            0o444
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn asset_index_round_trips_and_rejects_corruption() {
        let root =
            std::env::temp_dir().join(format!("ai-checkpoint-index-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let path = root.join(GENERATION_ASSET_INDEX_FILE);
        let key = PathBuf::from("nested").join("asset.bin");
        let mut index = AssetIndex::default();
        index.entries.insert(
            key.clone(),
            AssetFingerprint {
                len: 7,
                mtime_sec: 1,
                mtime_nsec: 2,
                ctime_sec: 3,
                ctime_nsec: 4,
            },
        );
        write_asset_index(&path, &index).unwrap();
        let read = read_asset_index(&path).unwrap();
        assert_eq!(read.entries.len(), 1);
        assert_eq!(read.entries.get(&key), index.entries.get(&key));

        fs::write(&path, b"corrupt").unwrap();
        assert!(read_asset_index(&path).is_none());
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn snapshot_estimate_charges_only_changed_files() {
        let root =
            std::env::temp_dir().join(format!("ai-checkpoint-estimate-{}", uuid::Uuid::new_v4()));
        let source = root.join("assets");
        let parent = root.join("parent-assets");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&parent).unwrap();
        fs::write(source.join("stable.bin"), vec![1u8; 64]).unwrap();
        fs::write(source.join("changed.bin"), vec![2u8; 8]).unwrap();
        fs::write(parent.join("stable.bin"), vec![1u8; 64]).unwrap();

        let mut parent_index = AssetIndex::default();
        parent_index.entries.insert(
            PathBuf::from("stable.bin"),
            asset_fingerprint(&fs::metadata(source.join("stable.bin")).unwrap()),
        );
        let base = SnapshotBase {
            assets: parent,
            index: parent_index,
        };
        let estimate = estimate_snapshot_bytes(&source, Some(&base), SnapshotScope::All).unwrap();
        let index_bytes = ASSET_INDEX_HEADER_BYTES
            .saturating_add(asset_index_entry_bytes(Path::new("stable.bin")))
            .saturating_add(asset_index_entry_bytes(Path::new("changed.bin")));
        assert_eq!(estimate.logical, 72 + index_bytes);
        assert_eq!(estimate.copied, 8 + index_bytes);

        let error = validate_checkpoint_storage(estimate.copied, 4).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn preflight_rejects_oversized_assets_before_staging() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-preflight");
        fs::create_dir_all(&store.session_assets).unwrap();
        fs::write(store.session_assets.join("big.bin"), vec![0u8; 64]).unwrap();

        let error = preflight_checkpoint_storage(&store, 0, 0, None, None, None, 32).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        let staged = store.dir.exists() && fs::read_dir(&store.dir).unwrap().next().is_some();
        assert!(!staged, "preflight must fail before staging");
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn preflight_charges_manifest_message_before_staging() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-preflight-message");
        fs::create_dir_all(&store.session_assets).unwrap();
        fs::write(store.session_assets.join("small.bin"), vec![0u8; 8]).unwrap();
        let message = "x".repeat(4096);

        let estimate =
            estimate_snapshot_bytes(&store.session_assets, None, SnapshotScope::All).unwrap();
        assert!(
            estimate.copied < 128,
            "the asset estimate alone must fit under the cap"
        );
        let error = preflight_checkpoint_storage(&store, 0, 0, None, None, Some(&message), 128)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn preflight_omits_disposable_scratch_when_the_full_snapshot_is_too_large() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-preflight-scratch");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("scratch quota".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        fs::create_dir_all(store.session_assets.join("tmp")).unwrap();
        fs::write(store.session_assets.join("durable.bin"), vec![0u8; 8]).unwrap();
        fs::write(
            store.session_assets.join("tmp").join("huge.bin"),
            vec![0u8; 1024],
        )
        .unwrap();

        let sqlite_upper = sqlite_storage_size(&store.session_file).unwrap();
        let durable = projected_checkpoint_storage(
            &store,
            0,
            0,
            None,
            None,
            None,
            sqlite_upper,
            SnapshotScope::DurableOnly,
        )
        .unwrap();
        let all = projected_checkpoint_storage(
            &store,
            0,
            0,
            None,
            None,
            None,
            sqlite_upper,
            SnapshotScope::All,
        )
        .unwrap();
        assert!(durable < all);
        let max = durable + (all - durable) / 2;
        let scope = preflight_checkpoint_storage(&store, 0, 0, None, None, None, max).unwrap();
        assert_eq!(scope, SnapshotScope::DurableOnly);

        let staged = store
            .stage_generation("scratch", None, None, None, scope)
            .unwrap();
        let assets = staged.path.join(GENERATION_ASSETS_DIR);
        assert!(assets.join("durable.bin").is_file());
        assert!(!assets.join("tmp").exists());
        assert!(store.checkpoint_omitted_scratch(&staged.path));
        let index = read_asset_index(&staged.path.join(GENERATION_ASSET_INDEX_FILE)).unwrap();
        assert!(index.entries.contains_key(Path::new("durable.bin")));
        assert!(!index.entries.contains_key(Path::new("tmp/huge.bin")));
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn checkpoint_storage_cache_charges_asset_index() {
        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-index-quota");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("index-quota".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        fs::create_dir_all(&store.session_assets).unwrap();
        fs::write(store.session_assets.join("asset.bin"), vec![0u8; 8]).unwrap();
        store.save("one").unwrap();

        let generation = store.generation_dir("one");
        let actual = directory_storage_size(&generation).unwrap();
        let listed = store.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(
            listed[0].storage_bytes, actual,
            "cached storage must include the asset index and manifest"
        );
        assert!(
            fs::metadata(generation.join(GENERATION_ASSET_INDEX_FILE))
                .unwrap()
                .len()
                > 0
        );
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn incremental_snapshot_hardlinks_unchanged_assets_and_charges_only_copies() {
        use std::os::unix::fs::MetadataExt;

        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-incremental");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("incremental".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        fs::create_dir_all(&store.session_assets).unwrap();
        fs::write(
            store.session_assets.join("stable.bin"),
            vec![7u8; 1024 * 1024],
        )
        .unwrap();
        store.save("one").unwrap();

        fs::write(store.session_assets.join("changed.bin"), b"new").unwrap();
        store.save("two").unwrap();

        let one_assets = store.checkpoint_assets_path("one");
        let two_assets = store.checkpoint_assets_path("two");
        assert_eq!(
            fs::metadata(one_assets.join("stable.bin")).unwrap().ino(),
            fs::metadata(two_assets.join("stable.bin")).unwrap().ino(),
            "unchanged asset must be hard-linked from the parent generation"
        );
        assert_eq!(
            fs::read(two_assets.join("changed.bin")).unwrap(),
            b"new".to_vec()
        );
        assert!(
            store
                .generation_dir("two")
                .join(GENERATION_ASSET_INDEX_FILE)
                .is_file()
        );

        let listed = store.list().unwrap();
        let two = listed
            .iter()
            .find(|checkpoint| checkpoint.name == "two")
            .unwrap();
        assert!(
            two.storage_bytes < two.size_bytes,
            "hard-linked bytes must not be charged again"
        );
        store.delete("one").unwrap();
        assert_eq!(
            fs::read(two_assets.join("stable.bin")).unwrap().len(),
            1024 * 1024,
            "a child hardlink must survive deleting its parent generation"
        );
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn incremental_snapshot_compares_content_before_reusing_parent() {
        use std::os::unix::fs::MetadataExt;

        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-link-collision-{}",
            uuid::Uuid::new_v4()
        ));
        let source = root.join("source");
        let parent_assets = root.join("parent");
        let destination = root.join("destination");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&parent_assets).unwrap();
        fs::write(source.join("same.md"), "tampered").unwrap();
        fs::write(parent_assets.join("same.md"), "snapshot").unwrap();

        let mut parent_index = AssetIndex::default();
        parent_index.entries.insert(
            PathBuf::from("same.md"),
            asset_fingerprint(&fs::metadata(source.join("same.md")).unwrap()),
        );
        let parent = SnapshotBase {
            assets: parent_assets.clone(),
            index: parent_index,
        };
        copy_directory_snapshot(
            &source,
            &destination,
            &root.join(GENERATION_ASSET_INDEX_FILE),
            Some(&parent),
            SnapshotScope::All,
        )
        .unwrap();

        assert_eq!(
            fs::read_to_string(destination.join("same.md")).unwrap(),
            "tampered",
            "a fingerprint match must not reuse different bytes"
        );
        assert_ne!(
            fs::metadata(destination.join("same.md")).unwrap().ino(),
            fs::metadata(parent_assets.join("same.md")).unwrap().ino(),
            "different content must be copied, not hard-linked"
        );
        assert_eq!(
            fs::read_dir(&destination).unwrap().count(),
            1,
            "publishing changed bytes must not leave a temporary copy"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn incremental_snapshot_reuses_parent_without_temporary_residue() {
        use std::os::unix::fs::MetadataExt;

        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-link-cleanup-{}",
            uuid::Uuid::new_v4()
        ));
        let source = root.join("source");
        let parent_assets = root.join("parent");
        let destination = root.join("destination");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&parent_assets).unwrap();
        let live_file = source.join("same.md");
        let parent_file = parent_assets.join("same.md");
        fs::write(&live_file, "snapshot").unwrap();
        fs::write(&parent_file, "snapshot").unwrap();
        let mut parent_index = AssetIndex::default();
        parent_index.entries.insert(
            PathBuf::from("same.md"),
            asset_fingerprint(&fs::metadata(&live_file).unwrap()),
        );
        let parent = SnapshotBase {
            assets: parent_assets,
            index: parent_index,
        };

        let copy = copy_directory_snapshot(
            &source,
            &destination,
            &root.join(GENERATION_ASSET_INDEX_FILE),
            Some(&parent),
            SnapshotScope::All,
        )
        .unwrap();

        let saved_file = destination.join("same.md");
        assert_eq!(
            fs::metadata(&saved_file).unwrap().ino(),
            fs::metadata(&parent_file).unwrap().ino()
        );
        assert_ne!(
            fs::metadata(&saved_file).unwrap().ino(),
            fs::metadata(&live_file).unwrap().ino(),
            "mutable live assets must not supply a hard link"
        );
        assert_eq!(copy.copied, copy.index_bytes);
        assert_eq!(
            fs::read_dir(&destination).unwrap().count(),
            1,
            "reusing the parent must not leave temporary copies"
        );
        fs::write(&live_file, "modified").unwrap();
        assert_eq!(fs::read_to_string(&parent_file).unwrap(), "snapshot");
        assert_eq!(fs::read_to_string(&saved_file).unwrap(), "snapshot");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn incremental_snapshot_copies_live_bytes_after_hardlink_failure() {
        use std::os::unix::fs::MetadataExt;

        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-link-failure-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).unwrap();
        let source = root.join("source");
        let parent = root.join("parent");
        let destination = root.join("destination");
        fs::write(&source, "snapshot").unwrap();
        fs::write(&parent, "snapshot").unwrap();
        // An existing destination makes hard_link fail, while copy_file_fast
        // can still copy the live bytes.
        fs::write(&destination, "old").unwrap();

        assert!(!copy_snapshot_file_from_parent(&source, &destination, &parent).unwrap());

        assert_eq!(fs::read_to_string(&destination).unwrap(), "snapshot");
        assert_ne!(
            fs::metadata(&destination).unwrap().ino(),
            fs::metadata(&parent).unwrap().ino()
        );
        assert_eq!(fs::read_dir(&root).unwrap().count(), 3);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn incremental_snapshot_hardlinks_unchanged_assets_without_creating_a_temporary_copy() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-link-no-copy-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).unwrap();
        let source = root.join("live");
        let parent = root.join("parent");
        // The asset name fits the filesystem's 255-byte component limit,
        // while adding a temporary-copy extension would exceed that limit.
        let destination = root.join("a".repeat(240));
        fs::write(&source, "snapshot").unwrap();
        fs::write(&parent, "snapshot").unwrap();
        fs::set_permissions(&parent, fs::Permissions::from_mode(0o444)).unwrap();
        let parent_before = fs::metadata(&parent).unwrap();

        assert!(copy_snapshot_file_from_parent(&source, &destination, &parent).unwrap());

        let saved = fs::metadata(&destination).unwrap();
        assert_eq!(saved.dev(), parent_before.dev());
        assert_eq!(saved.ino(), parent_before.ino());
        assert_ne!(saved.ino(), fs::metadata(&source).unwrap().ino());
        assert_eq!(saved.nlink(), parent_before.nlink() + 1);
        assert_eq!(saved.modified().unwrap(), parent_before.modified().unwrap());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 3);
        fs::write(&source, "modified").unwrap();
        assert_eq!(fs::read_to_string(&parent).unwrap(), "snapshot");
        assert_eq!(fs::read_to_string(&destination).unwrap(), "snapshot");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn restore_skips_unchanged_assets_when_the_index_matches() {
        use std::os::unix::fs::MetadataExt;

        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-restore-skip-{}",
            uuid::Uuid::new_v4()
        ));
        let source = root.join("checkpoint");
        let live = root.join("live");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&live).unwrap();
        fs::write(source.join("same.md"), "same").unwrap();
        fs::write(source.join("changed.md"), "snapshot").unwrap();
        fs::write(live.join("same.md"), "same").unwrap();
        fs::write(live.join("changed.md"), "old").unwrap();

        let mut index = AssetIndex::default();
        index.entries.insert(
            PathBuf::from("same.md"),
            asset_fingerprint(&fs::symlink_metadata(live.join("same.md")).unwrap()),
        );
        index.entries.insert(
            PathBuf::from("changed.md"),
            asset_fingerprint(&fs::symlink_metadata(live.join("changed.md")).unwrap()),
        );
        let same_inode = fs::symlink_metadata(live.join("same.md")).unwrap().ino();
        let changed_inode = fs::symlink_metadata(live.join("changed.md")).unwrap().ino();

        fs::write(live.join("changed.md"), "modified").unwrap();
        restore_checkpoint_assets(&source, &live, Some(&index)).unwrap();

        assert_eq!(fs::read_to_string(live.join("same.md")).unwrap(), "same");
        assert_eq!(
            fs::symlink_metadata(live.join("same.md")).unwrap().ino(),
            same_inode,
            "an unchanged asset must not be rewritten"
        );
        assert_eq!(
            fs::read_to_string(live.join("changed.md")).unwrap(),
            "snapshot"
        );
        assert_ne!(
            fs::symlink_metadata(live.join("changed.md")).unwrap().ino(),
            changed_inode,
            "a changed asset must be replaced"
        );
        assert_eq!(
            fs::read_dir(&live).unwrap().count(),
            2,
            "equal and changed restores must not leave temporary copies"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn restore_skips_unchanged_assets_without_creating_a_temporary_copy() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-restore-no-copy-{}",
            uuid::Uuid::new_v4()
        ));
        let source = root.join("checkpoint");
        let live = root.join("live");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&live).unwrap();
        // The asset name fits the filesystem's 255-byte component limit,
        // while adding a restore extension would exceed that limit.
        let name = "a".repeat(240);
        let live_file = live.join(&name);
        fs::write(source.join(&name), "snapshot").unwrap();
        fs::write(&live_file, "snapshot").unwrap();
        fs::set_permissions(&live_file, fs::Permissions::from_mode(0o444)).unwrap();
        let live_before = fs::metadata(&live_file).unwrap();
        let mut index = AssetIndex::default();
        index
            .entries
            .insert(PathBuf::from(name), asset_fingerprint(&live_before));

        restore_checkpoint_assets(&source, &live, Some(&index)).unwrap();

        let live_after = fs::metadata(&live_file).unwrap();
        assert_eq!(live_after.dev(), live_before.dev());
        assert_eq!(live_after.ino(), live_before.ino());
        assert_eq!(live_after.nlink(), live_before.nlink());
        assert_eq!(
            live_after.modified().unwrap(),
            live_before.modified().unwrap()
        );
        assert_eq!(live_after.mode(), live_before.mode());
        assert_eq!(fs::read_to_string(&live_file).unwrap(), "snapshot");
        assert_eq!(
            fs::read_dir(&live)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect::<Vec<_>>(),
            vec![live_file]
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn rollback_skips_unchanged_assets_end_to_end() {
        use std::os::unix::fs::MetadataExt;

        let history_file = temp_history_file();
        let store = CheckpointStore::new(&history_file, "sess-restore-skip");
        append_history_messages(
            &store.session_file,
            &[Message {
                role: "user".to_string(),
                content: Value::String("restore-skip".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        fs::create_dir_all(&store.session_assets).unwrap();
        fs::write(store.session_assets.join("same.bin"), vec![9u8; 4096]).unwrap();
        fs::write(store.session_assets.join("changed.bin"), "snapshot").unwrap();
        store.save("one").unwrap();

        let same_inode = fs::metadata(store.session_assets.join("same.bin"))
            .unwrap()
            .ino();
        let changed_inode = fs::metadata(store.session_assets.join("changed.bin"))
            .unwrap()
            .ino();
        fs::write(
            store.session_assets.join("changed.bin"),
            "modified-after-save",
        )
        .unwrap();
        fs::write(store.session_assets.join("concurrent.bin"), "keep").unwrap();

        store.rollback("one").unwrap();

        assert_eq!(
            fs::read(store.session_assets.join("same.bin")).unwrap(),
            vec![9u8; 4096]
        );
        assert_eq!(
            fs::metadata(store.session_assets.join("same.bin"))
                .unwrap()
                .ino(),
            same_inode,
            "unchanged assets must not be rewritten during rollback"
        );
        assert_eq!(
            fs::read_to_string(store.session_assets.join("changed.bin")).unwrap(),
            "snapshot"
        );
        assert_ne!(
            fs::metadata(store.session_assets.join("changed.bin"))
                .unwrap()
                .ino(),
            changed_inode,
            "changed assets must be restored"
        );
        assert_eq!(
            fs::read_to_string(store.session_assets.join("concurrent.bin")).unwrap(),
            "keep"
        );
        let _ = fs::remove_dir_all(history_file.parent().unwrap());
    }

    #[test]
    fn restoring_checkpoint_assets_replaces_same_length_content_when_fingerprint_matches() {
        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-restore-collision-{}",
            uuid::Uuid::new_v4()
        ));
        let source = root.join("checkpoint");
        let live = root.join("live");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&live).unwrap();
        fs::write(source.join("same.md"), "snapshot").unwrap();
        fs::write(live.join("same.md"), "tampered").unwrap();
        let mut index = AssetIndex::default();
        index.entries.insert(
            PathBuf::from("same.md"),
            asset_fingerprint(&fs::symlink_metadata(live.join("same.md")).unwrap()),
        );

        restore_checkpoint_assets(&source, &live, Some(&index)).unwrap();

        assert_eq!(
            fs::read_to_string(live.join("same.md")).unwrap(),
            "snapshot",
            "matching metadata must not suppress the byte comparison"
        );
        assert_eq!(
            fs::read_dir(&live).unwrap().count(),
            1,
            "different staged bytes must be renamed without temporary residue"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restoring_checkpoint_assets_cleans_temporary_after_copy_failure() {
        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-restore-copy-failure-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).unwrap();

        let error =
            replace_file_via_temporary(&root.join("missing"), &root.join("destination"), false)
                .unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restoring_checkpoint_assets_cleans_temporary_after_rename_failure() {
        let root = std::env::temp_dir().join(format!(
            "ai-checkpoint-restore-rename-failure-{}",
            uuid::Uuid::new_v4()
        ));
        let source = root.join("checkpoint");
        let live = root.join("live");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(live.join("asset")).unwrap();
        fs::write(source.join("asset"), "snapshot").unwrap();
        fs::write(live.join("asset").join("concurrent.md"), "keep").unwrap();

        assert!(restore_checkpoint_assets(&source, &live, None).is_err());

        assert_eq!(
            fs::read_to_string(source.join("asset")).unwrap(),
            "snapshot"
        );
        assert_eq!(
            fs::read_to_string(live.join("asset").join("concurrent.md")).unwrap(),
            "keep"
        );
        assert_eq!(fs::read_dir(&live).unwrap().count(), 1);
        let _ = fs::remove_dir_all(root);
    }
}
