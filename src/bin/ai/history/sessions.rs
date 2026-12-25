use std::{
    borrow::Cow,
    fs::File,
    fs::{self},
    io::{self, Write},
    path::{Component, Path, PathBuf},
    time::SystemTime,
};

use aios_kernel::flock::{FlockMode, with_flock};
use chrono::{DateTime, Local, Utc};
use rust_tools::commonw::FastMap;
use rust_tools::cw::SkipMap;
use serde_json::json;

use crate::ai::tools::task_tools::{BackendId, HOST_SANDBOX};

use super::{
    blob::{delete_assets_dir, delete_history_artifacts},
    checkpoint::CheckpointStore,
    compress::is_preserved_user_or_image_stub,
    markdown::messages_to_markdown,
    sqlite::{
        MarkMessageUpdate, SessionListMetadata, add_session_write_root_sqlite, backup_sqlite,
        message_count_sqlite_read_only, read_all_messages_sqlite, read_first_user_prompt_sqlite,
        read_last_source_model_sqlite, read_session_archived_sqlite, read_session_cwd_sqlite,
        read_session_list_metadata_sqlite, read_session_mark_message_sqlite,
        read_session_marked_sqlite, read_session_serve_config_sqlite,
        read_session_serve_proxy_sqlite, read_session_title_origin_sqlite,
        read_session_title_sqlite, remap_session_asset_paths_sqlite,
        remove_session_write_root_sqlite, with_session_state_lock, write_session_archived_sqlite,
        write_session_cwd_sqlite, write_session_mark_sqlite, write_session_serve_config_sqlite,
        write_session_serve_proxy_sqlite, write_session_title_sqlite,
    },
    types::{Message, StoredMessage},
};

const MAX_SESSION_ID_BYTES: usize = 128;
const SESSIONS_LIFECYCLE_LOCK: &str = ".sessions-lifecycle.lock";
const SESSION_SIZE_CACHE_FILE: &str = ".sizes-cache.json";

pub(in crate::ai) fn with_sessions_lifecycle_lock<T>(
    sessions_root: &Path,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    with_flock(
        &sessions_root.join(SESSIONS_LIFECYCLE_LOCK),
        FlockMode::Exclusive,
        operation,
    )
}

/// Recursively copy the directory tree `src` -> `dst` (`dst` must not exist
/// yet). Used by fork_session to copy the assets directory completely:
/// checkpoint bodies live in nested directories, and a shallow copy would
/// leave forked markers pointing at missing files.
/// A full copy (not a hard link) is required: archives such as
/// `overflow-history.md` are appended in place, so linked files would leak
/// writes across sessions. On APFS the bytes are still cheap via the
/// copy-on-write clone in `copy_file_fast`.
/// Symlinks are recreated instead of followed: `fs::copy` rejects a link whose
/// target is a directory, and dereferencing could read outside the asset tree
/// or loop forever. Recreating keeps the fork's tree shape and never reads the
/// link target.
pub(super) fn copy_dir_recursively(src: &Path, dst: &Path) -> io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            copy_dir_recursively(&from, &to)?;
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Skip crash debris: archive commits write `.{name}.*.tmp` and
        // rename on success, so surviving temp files are never referenced
        // by any pointer.
        if name.starts_with('.') && name.ends_with(".tmp") {
            continue;
        }
        if file_type.is_symlink() {
            copy_symlink(&from, &to)?;
        } else if file_type.is_file() {
            copy_file_fast(&from, &to)?;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "cannot copy asset '{}': not a regular file, directory, or symbolic link",
                    from.display()
                ),
            ));
        }
    }
    Ok(())
}

/// Recreate the symlink `from` at `to` without dereferencing it.
#[cfg(unix)]
fn copy_symlink(from: &Path, to: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(fs::read_link(from)?, to)
}

#[cfg(not(unix))]
fn copy_symlink(from: &Path, to: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "cannot copy symbolic link '{}' on this platform",
            from.display()
        ),
    ))
}

/// Copy one file, using an APFS copy-on-write clone on macOS when possible.
/// A clone has exact copy semantics (later appends never affect the source),
/// unlike a hard link, so it is safe for append-in-place archives; any failure
/// falls back to a regular byte copy.
pub(super) fn copy_file_fast(from: &Path, to: &Path) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    if clonefile_fast(from, to) {
        return Ok(());
    }
    fs::copy(from, to).map(|_| ())
}

#[cfg(target_os = "macos")]
fn clonefile_fast(from: &Path, to: &Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(src) = CString::new(from.as_os_str().as_bytes()) else {
        return false;
    };
    let Ok(dst) = CString::new(to.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `clonefile` only reads both NUL-terminated paths; flags=0
    // requests a plain copy-on-write clone. Any failure (cross-filesystem,
    // unsupported FS, existing dst) returns nonzero and the caller falls back
    // to `fs::copy`.
    unsafe { libc::clonefile(src.as_ptr(), dst.as_ptr(), 0) == 0 }
}

#[derive(Debug, Clone)]
pub(in crate::ai) struct SessionStore {
    root: PathBuf,
}

#[derive(Debug, Clone)]
pub(in crate::ai) struct SessionInfo {
    pub(in crate::ai) id: String,
    pub(in crate::ai) modified_local: Option<DateTime<Local>>,
    pub(in crate::ai) history_revision: i64,
    pub(in crate::ai) size_bytes: u64,
    pub(in crate::ai) first_user_prompt: Option<String>,
    pub(in crate::ai) summary: Option<String>,
    /// Whether the user marked this session as important via `/mark`.
    pub(in crate::ai) marked: bool,
    /// Whether the user formally archived this session via `/archive`.
    pub(in crate::ai) archived: bool,
    /// The terminal process's last working directory, if one was recorded.
    pub(in crate::ai) cwd: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::ai) enum PruneSessionDeleteResult {
    Deleted,
    Missing,
    Changed,
    NotExpired,
    Active,
}

/// The persisted origin of a title. Old databases have no origin marker and
/// must be treated conservatively so existing good titles are not overwritten.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::ai) enum SessionTitleOrigin {
    Model,
    /// Explicitly set by the user (e.g. via `/title`). Never overwritten by
    /// background auto-generation.
    User,
    Fallback,
    Legacy,
}

impl SessionTitleOrigin {
    fn from_persisted(value: Option<&str>) -> Self {
        match value {
            Some("model") => Self::Model,
            Some("user") => Self::User,
            Some("fallback") => Self::Fallback,
            _ => Self::Legacy,
        }
    }

    fn persisted_value(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::User => "user",
            Self::Fallback => "fallback",
            // Legacy is only for reading old data; new writes must explicitly
            // mark the real origin.
            Self::Legacy => "legacy",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::ai) struct SessionTitle {
    pub(in crate::ai) text: String,
    pub(in crate::ai) origin: SessionTitleOrigin,
}

/// Per-session runtime defaults stored in the session's meta table, so they
/// belong to the session itself: changing one session never leaks into another,
/// and reopening a session restores its picks. `None` means no session override
/// for that field; an empty skill set means no sticky skills.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(in crate::ai) struct SessionServeConfig {
    pub model: Option<String>,
    pub agent: Option<String>,
    pub reasoning_effort: Option<String>,
    pub subagent_backend: Option<String>,
    pub subagent_worker_models: FastMap<String, String>,
    /// Kernel model `/subagent kernel <model>` selects for kernel subagents.
    pub subagent_kernel_model: Option<String>,
    pub default_skills: Vec<String>,
    /// Session directory grants; defaults and CLI roots are not stored here.
    pub additional_write_roots: Vec<PathBuf>,
    /// Read-time diagnostics are not persisted as session configuration.
    pub additional_write_root_warnings: Vec<String>,
}

impl SessionServeConfig {
    pub(in crate::ai) fn worker_model(&self, backend: BackendId) -> Option<&str> {
        self.subagent_worker_models
            .get(backend.as_str())
            .map(String::as_str)
    }
}

#[derive(Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub(in crate::ai) struct SessionServeProxy {
    pub session_id: String,
    pub cwd: PathBuf,
    /// Qualified as `backend:thread` on new writes. Legacy TraeCLI rows use bare IDs.
    pub thread_id: Option<String>,
    /// Sandbox passed when starting the saved thread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_sandbox: Option<String>,
    #[serde(default)]
    pub target: SessionProxyTarget,
}

impl SessionServeProxy {
    pub(in crate::ai) fn active_backend(
        &self,
        cwd: &Path,
        session_backend: BackendId,
    ) -> Option<BackendId> {
        (self.cwd == cwd)
            .then(|| self.target.backend(session_backend))
            .flatten()
    }

    pub(in crate::ai) fn thread_backend_binding(&self) -> Option<(BackendId, String)> {
        if self.thread_sandbox.as_deref() != Some(HOST_SANDBOX) {
            return None;
        }
        let backend = self.target.stored_backend()?;
        let stored = self.thread_id.as_deref()?;
        let id = match stored.split_once(':') {
            Some((prefix, id)) if prefix == backend.as_str() => id,
            None if self.target.is_legacy() && backend == BackendId::TRAECLI => stored,
            _ => return None,
        };
        Some((backend, backend.resolve().normalize_proxy_thread_id(id)?))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(tag = "effort_source", rename_all = "snake_case")]
pub(in crate::ai) enum SessionProxyTarget {
    #[default]
    Subagent,
    Global {
        backend: String,
        model: String,
    },
    Selected {
        backend: String,
        model: Option<String>,
        inherit_session_backend: bool,
    },
}

impl SessionProxyTarget {
    /// Resolve a backend with a direct proxy runner.
    pub(in crate::ai) fn backend(&self, session_backend: BackendId) -> Option<BackendId> {
        let backend = self.stored_backend()?;
        (!self.follows_session_backend() || backend == session_backend).then_some(backend)
    }

    fn stored_backend(&self) -> Option<BackendId> {
        let backend = match self {
            Self::Subagent => BackendId::TRAECLI,
            Self::Global { backend, .. } | Self::Selected { backend, .. } => {
                BackendId::canonical_stored(Some(backend))?
            }
        };
        backend
            .resolve()
            .descriptor()
            .supports_proxy
            .then_some(backend)
    }

    pub(in crate::ai) fn follows_session_backend(&self) -> bool {
        matches!(
            self,
            Self::Subagent
                | Self::Selected {
                    inherit_session_backend: true,
                    ..
                }
        )
    }

    pub(in crate::ai) fn is_legacy(&self) -> bool {
        !matches!(self, Self::Selected { .. })
    }

    pub(in crate::ai) fn worker_model<'a>(
        &'a self,
        session_worker_model: Option<&'a str>,
    ) -> Option<&'a str> {
        match self {
            Self::Subagent => session_worker_model,
            Self::Global { model, .. } => Some(model),
            Self::Selected { model, .. } => model.as_deref(),
        }
    }
}

impl SessionStore {
    pub(in crate::ai) fn new(history_file: &Path) -> Self {
        Self {
            root: sessions_root_from_history_file(history_file),
        }
    }

    pub(in crate::ai) fn ensure_root_dir(&self) -> io::Result<()> {
        fs::create_dir_all(&self.root)
    }

    pub(in crate::ai) fn sessions_root(&self) -> &Path {
        &self.root
    }

    /// The session ID becomes part of persisted paths; callers must reject
    /// invalid input first and never silently rewrite it.
    pub(in crate::ai) fn validate_session_id(session_id: &str) -> io::Result<()> {
        if session_id.is_empty()
            || session_id.len() > MAX_SESSION_ID_BYTES
            || !session_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "session id must contain 1-128 ASCII letters, digits, '-' or '_'",
            ));
        }
        Ok(())
    }

    pub(in crate::ai) fn normalize_thread_id(id: &str) -> Option<String> {
        Self::validate_session_id(id).ok()?;
        if id.len() == 36
            && let Ok(uuid) = uuid::Uuid::try_parse(id)
        {
            return Some(uuid.to_string());
        }
        Some(id.to_owned())
    }

    /// Check for a regular session database, preserving unexpected metadata errors.
    pub(in crate::ai) fn session_exists(&self, session_id: &str) -> io::Result<bool> {
        Self::validate_session_id(session_id)?;
        match fs::metadata(self.session_history_file(session_id)) {
            Ok(metadata) => Ok(metadata.is_file()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }
    }

    pub(in crate::ai) fn session_history_file(&self, session_id: &str) -> PathBuf {
        let id = sanitize_session_id(session_id);
        self.root.join(format!("{id}.sqlite"))
    }

    pub(in crate::ai) fn session_assets_dir(&self, session_id: &str) -> PathBuf {
        let id = sanitize_session_id(session_id);
        self.root.join(format!("{id}.assets"))
    }

    /// This session's checkpoint directory:
    /// `<sessions_root>/checkpoints/<id>/`.
    pub(in crate::ai) fn checkpoints_dir(&self, session_id: &str) -> PathBuf {
        let id = sanitize_session_id(session_id);
        self.root.join("checkpoints").join(id)
    }

    pub(in crate::ai) fn list_sessions(&self) -> io::Result<Vec<SessionInfo>> {
        self.list_sessions_matching(|_| true)
    }

    /// List the sessions whose id is accepted by `keep`, in the order of
    /// [`Self::list_sessions`]. The directory scan still visits every entry,
    /// but only the accepted databases are opened and read: a caller whose
    /// filter depends on the id alone (a sidebar group page) pays for its
    /// members instead of the whole catalog.
    pub(in crate::ai) fn list_sessions_matching(
        &self,
        keep: impl Fn(&str) -> bool,
    ) -> io::Result<Vec<SessionInfo>> {
        let entries = match fs::read_dir(&self.root) {
            Ok(v) => v,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(err),
        };
        // First filter valid sessions on this thread (file-name check + stat),
        // then dispatch each database's metadata read to parallel threads:
        // opening dozens or hundreds of sqlite files serially is one of `/ss`'s
        // main costs.
        let mut jobs: Vec<(String, PathBuf, Option<SystemTime>)> = Vec::new();
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("sqlite") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let id = stem.to_string();
            // Ignore invalid file names left by old versions or external
            // writers so they cannot re-enter the selectable session set.
            if Self::validate_session_id(&id).is_err() {
                continue;
            }
            // Reject before the stat and the metadata job: a rejected session
            // costs one directory entry, not a database open.
            if !keep(&id) {
                continue;
            }
            let file_modified = match entry.metadata() {
                Ok(v) => v.modified().ok(),
                Err(_) => continue,
            };
            jobs.push((id, path, file_modified));
        }
        // Collect by job index so each metadata result stays associated with
        // the session inserted into the SkipMap.
        let mut metadata_results = Self::read_session_list_metadata_parallel(&jobs);

        let mut sessions: Box<SkipMap<(u64, String), SessionInfo>> =
            SkipMap::new(16, |a: &(u64, String), b: &(u64, String)| {
                match b.0.cmp(&a.0) {
                    std::cmp::Ordering::Equal => a.1.cmp(&b.1) as i32 * -1,
                    std::cmp::Ordering::Less => 1,
                    std::cmp::Ordering::Greater => -1,
                }
            });
        for (idx, (id, _path, file_modified)) in jobs.into_iter().enumerate() {
            let (
                first_user_prompt,
                generated_title,
                last_activity_unix_ms,
                history_revision,
                cwd,
                marked,
                archived,
            ) = match metadata_results[idx].take() {
                Some(metadata) => (
                    metadata.first_user_prompt,
                    metadata.session_title,
                    metadata.last_activity_unix_ms,
                    metadata.history_revision,
                    metadata.cwd,
                    metadata.marked,
                    metadata.archived,
                ),
                None => (None, None, None, 0, None, false, false),
            };
            // New databases use the logical activity time maintained inside
            // transactions; for old databases the metadata reader falls back
            // to the last canonical message's created_at. The main DB mtime
            // is only used when no logical time is readable. -shm/-wal
            // mtimes must not be used: read-only connections and SQLite
            // housekeeping can also refresh them.
            let modified_local = last_activity_unix_ms
                .and_then(DateTime::<Utc>::from_timestamp_millis)
                .map(|time| time.with_timezone(&Local))
                .or_else(|| file_modified.map(DateTime::<Local>::from));
            // Prefer the persisted title (stored in the meta table),
            // falling back to the first message's summary. Stored titles need
            // only a display cap; do not clean user-chosen wording again.
            let summary = generated_title
                .as_deref()
                .map(|title| truncate_summary(title, MAX_SESSION_TITLE_CHARS))
                .filter(|title| !title.is_empty())
                .or_else(|| {
                    first_user_prompt
                        .as_deref()
                        .map(generate_session_summary)
                        .map(|summary| normalize_generated_session_title(&summary))
                        .filter(|summary| !summary.is_empty())
                });
            let timestamp = modified_local
                .map(|dt| dt.timestamp_millis() as u64)
                .unwrap_or(0);
            sessions.insert(
                (timestamp, id.clone()),
                SessionInfo {
                    id,
                    modified_local,
                    history_revision,
                    // Sizes are computed on demand by `attach_session_sizes`
                    // / `session_total_size`; list_sessions no longer walks
                    // every session's assets directory.
                    size_bytes: 0,
                    first_user_prompt,
                    summary,
                    marked,
                    archived,
                    cwd,
                },
            );
        }
        Ok(sessions.into_iter().map(|(_, v)| v).collect())
    }

    /// Read list metadata (title, first request, activity time) of many
    /// session databases in parallel.
    ///
    /// A failed read of one database yields `None` and the caller falls back to the
    /// file mtime; one corrupt or old-format session never blocks the whole
    /// list. Static striding avoids atomic-counter contention, and
    /// `std::thread::scope` lets threads borrow `jobs` without copying.
    fn read_session_list_metadata_parallel(
        jobs: &[(String, PathBuf, Option<SystemTime>)],
    ) -> Vec<Option<SessionListMetadata>> {
        let count = jobs.len();
        let mut results: Vec<Option<SessionListMetadata>> = Vec::new();
        results.resize_with(count, || None);
        if count == 0 {
            return results;
        }
        const MAX_WORKERS: usize = 16;
        let workers = count.min(MAX_WORKERS);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|worker| {
                    scope.spawn(move || {
                        let mut chunk: Vec<(usize, Option<SessionListMetadata>)> = Vec::new();
                        let mut idx = worker;
                        while idx < count {
                            let (_, path, _) = &jobs[idx];
                            chunk.push((idx, read_session_list_metadata_sqlite(path).ok()));
                            idx += workers;
                        }
                        chunk
                    })
                })
                .collect();
            for handle in handles {
                for (idx, metadata) in handle.join().unwrap_or_default() {
                    results[idx] = metadata;
                }
            }
        });
        results
    }

    /// Read the recovery preview of a single session only, so startup
    /// recovery does not scan and stat every session.
    pub(in crate::ai) fn read_session_preview(
        &self,
        session_id: &str,
    ) -> io::Result<Option<(Option<String>, Option<DateTime<Local>>)>> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(None);
        }

        let file_modified = path
            .metadata()
            .ok()
            .and_then(|metadata| metadata.modified().ok());
        let (first_user_prompt, generated_title, last_activity_unix_ms) =
            match read_session_list_metadata_sqlite(&path) {
                Ok(metadata) => (
                    metadata.first_user_prompt,
                    metadata.session_title,
                    metadata.last_activity_unix_ms,
                ),
                Err(_) => (None, None, None),
            };
        let modified_local = last_activity_unix_ms
            .and_then(DateTime::<Utc>::from_timestamp_millis)
            .map(|time| time.with_timezone(&Local))
            .or_else(|| file_modified.map(DateTime::<Local>::from));
        let summary = generated_title
            .as_deref()
            .map(|title| truncate_summary(title, MAX_SESSION_TITLE_CHARS))
            .filter(|title| !title.is_empty())
            .or_else(|| {
                first_user_prompt
                    .as_deref()
                    .map(generate_session_summary)
                    .map(|summary| normalize_generated_session_title(&summary))
                    .filter(|summary| !summary.is_empty())
            });

        Ok(Some((summary, modified_local)))
    }

    fn session_size_bytes(
        &self,
        sqlite_path: &Path,
        session_id: &str,
        derived_history_size: u64,
    ) -> io::Result<u64> {
        let mut total = file_size_if_exists(sqlite_path)?;
        for suffix in ["-wal", "-shm", "-journal"] {
            total = total.saturating_add(file_size_if_exists(&PathBuf::from(format!(
                "{}{}",
                sqlite_path.display(),
                suffix
            )))?);
        }
        total = total.saturating_add(derived_history_size);
        total = total.saturating_add(directory_size(&self.session_assets_dir(session_id))?);
        total = total.saturating_add(directory_size(&self.checkpoints_dir(session_id))?);
        Ok(total)
    }

    /// Compute the total bytes of a single session, for commands like
    /// `/ss current` that only show one session's size, without walking other
    /// sessions' asset and checkpoint trees.
    pub(in crate::ai) fn session_total_size(&self, session_id: &str) -> io::Result<u64> {
        let derived_history_size = *self
            .derived_session_history_artifact_sizes()?
            .get(session_id)
            .unwrap_or(&0);
        self.session_size_bytes(
            &self.session_history_file(session_id),
            session_id,
            derived_history_size,
        )
    }

    /// Fill in `size_bytes` for the listed sessions in parallel.
    ///
    /// Compute sizes only for callers that display them, avoiding recursive
    /// asset walks during ordinary listing. Results are cached in
    /// `<root>/.sizes-cache.json` using `dir_two_level_fingerprint`; unchanged
    /// fingerprints reuse the cached recursive totals. SQLite and derived history
    /// file sizes are measured on every call.
    pub(in crate::ai) fn attach_session_sizes(
        &self,
        sessions: &mut [SessionInfo],
    ) -> io::Result<()> {
        if sessions.is_empty() {
            return Ok(());
        }
        let derived_history_sizes = self.derived_session_history_artifact_sizes()?;
        let cache_path = self.root.join(SESSION_SIZE_CACHE_FILE);
        let mut cache = Self::load_session_size_cache(&cache_path);
        // Pre-collect (index, session_id, derived size); threads only borrow
        // self, not sessions.
        let jobs: Vec<(usize, String, u64)> = sessions
            .iter()
            .enumerate()
            .map(|(idx, session)| {
                (
                    idx,
                    session.id.clone(),
                    *derived_history_sizes.get(&session.id).unwrap_or(&0),
                )
            })
            .collect();
        let (sizes, recomputed): (Vec<(usize, u64)>, Vec<(String, String, u64, u64)>) =
            std::thread::scope(|scope| {
                let handles: Vec<_> = jobs
                    .iter()
                    .map(|(idx, id, derived_history_size)| {
                        let (idx, id, derived_history_size) =
                            (*idx, id.clone(), *derived_history_size);
                        let cache = &cache;
                        scope.spawn(move || {
                            let assets_dir = self.session_assets_dir(&id);
                            let checkpoints_dir = self.checkpoints_dir(&id);
                            // Reuse the recursive total when the two-level fingerprint
                            // matches; walk failures return zero without caching it.
                            let (assets_size, checkpoints_size, recompute) = match (
                                Self::dir_two_level_fingerprint(&assets_dir),
                                Self::dir_two_level_fingerprint(&checkpoints_dir),
                            ) {
                                (Ok(assets_fp), Ok(checkpoints_fp)) => {
                                    let fingerprint = format!("{assets_fp}\u{1f}{checkpoints_fp}");
                                    match cache.get(&id) {
                                        Some((cached_fp, cached_assets, cached_checkpoints))
                                            if *cached_fp == fingerprint =>
                                        {
                                            (*cached_assets, *cached_checkpoints, None)
                                        }
                                        _ => {
                                            match directory_size(&assets_dir).and_then(|assets| {
                                                directory_size(&checkpoints_dir)
                                                    .map(|checkpoints| (assets, checkpoints))
                                            }) {
                                                Ok((assets, checkpoints)) => (
                                                    assets,
                                                    checkpoints,
                                                    Some((
                                                        id.clone(),
                                                        fingerprint,
                                                        assets,
                                                        checkpoints,
                                                    )),
                                                ),
                                                Err(_) => (0, 0, None),
                                            }
                                        }
                                    }
                                }
                                _ => (0, 0, None),
                            };
                            let sqlite_path = self.session_history_file(&id);
                            let mut total = file_size_if_exists(&sqlite_path)
                                .unwrap_or(0)
                                .saturating_add(derived_history_size);
                            for suffix in ["-wal", "-shm", "-journal"] {
                                total = total.saturating_add(
                                    file_size_if_exists(&PathBuf::from(format!(
                                        "{}{}",
                                        sqlite_path.display(),
                                        suffix
                                    )))
                                    .unwrap_or(0),
                                );
                            }
                            total = total
                                .saturating_add(assets_size)
                                .saturating_add(checkpoints_size);
                            ((idx, total), recompute)
                        })
                    })
                    .collect();
                let mut sizes = Vec::with_capacity(jobs.len());
                let mut recomputed = Vec::new();
                for handle in handles {
                    if let Ok((size, recompute)) = handle.join() {
                        sizes.push(size);
                        if let Some(entry) = recompute {
                            recomputed.push(entry);
                        }
                    }
                }
                (sizes, recomputed)
            });
        for (idx, size) in sizes {
            if let Some(session) = sessions.get_mut(idx) {
                session.size_bytes = size;
            }
        }
        if !recomputed.is_empty() {
            for (id, fingerprint, assets_size, checkpoints_size) in recomputed {
                cache.insert(id, (fingerprint, assets_size, checkpoints_size));
            }
            // Also drop leftover cache entries of deleted sessions so the
            // cache file cannot grow without bound.
            let current_ids: std::collections::HashSet<&str> =
                sessions.iter().map(|session| session.id.as_str()).collect();
            cache.retain(|id, _| current_ids.contains(id.as_str()));
            Self::save_session_size_cache(&cache_path, &cache)?;
        }
        Ok(())
    }

    /// Two-level directory fingerprint: reads direct children (name, type,
    /// length, mtime) and, for each direct subdirectory, its direct children,
    /// to detect tree changes. Adding/deleting/rewriting changes either the
    /// file's own size/mtime or its directory's mtime, which changes the
    /// fingerprint; a missing directory yields `Ok("-")`. Compared with a
    /// recursive walk, the fingerprint reads are proportional to "top-level
    /// entry count + direct-subdirectory entry count".
    /// In-place rewrites at depth >= 3 and deeper add/delete operations can
    /// leave all recorded metadata unchanged. Such changes become visible only
    /// after another recorded change forces a recursive size walk.
    fn dir_two_level_fingerprint(path: &Path) -> io::Result<String> {
        let entries = match fs::read_dir(path) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok("-".to_string()),
            Err(error) => return Err(error),
        };
        let mut parts: Vec<String> = Vec::new();
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let (kind, size, mtime_ns) = if file_type.is_dir() {
                // Subdirectories do not count toward the byte total, but
                // their mtime changes with content add/delete and serves as a
                // change signal.
                let mtime = fs::metadata(&entry.path())
                    .ok()
                    .and_then(|m| Self::metadata_mtime_nanos(&m))
                    .unwrap_or(0);
                ("d", 0u64, mtime)
            } else if file_type.is_file() {
                let metadata = entry.metadata()?;
                (
                    "f",
                    metadata.len(),
                    Self::metadata_mtime_nanos(&metadata).unwrap_or(0),
                )
            } else {
                // Symlinks etc. are neither recursed into nor counted,
                // matching directory_size's semantics.
                ("o", 0u64, 0)
            };
            parts.push(format!("{kind}|{name}|{size}|{mtime_ns}"));
            // Second level: rewrites (size/mtime changes) and add/delete of
            // files inside direct subdirectories are detected too. Entries
            // carry the parent directory name as a prefix so same-named
            // children of different directories cannot be confused; a failed
            // second-level read does not block the whole fingerprint.
            if file_type.is_dir() {
                let Ok(sub_entries) = fs::read_dir(entry.path()) else {
                    continue;
                };
                for sub in sub_entries {
                    let Ok(sub) = sub else { continue };
                    let Ok(sub_type) = sub.file_type() else {
                        continue;
                    };
                    let sub_name = sub.file_name().to_string_lossy().into_owned();
                    let (sub_kind, sub_size, sub_mtime) = if sub_type.is_dir() {
                        let mtime = fs::metadata(sub.path())
                            .ok()
                            .and_then(|m| Self::metadata_mtime_nanos(&m))
                            .unwrap_or(0);
                        ("d", 0u64, mtime)
                    } else if sub_type.is_file() {
                        let Ok(metadata) = sub.metadata() else {
                            continue;
                        };
                        (
                            "f",
                            metadata.len(),
                            Self::metadata_mtime_nanos(&metadata).unwrap_or(0),
                        )
                    } else {
                        ("o", 0u64, 0)
                    };
                    parts.push(format!(
                        "{name}/{sub_kind}|{sub_name}|{sub_size}|{sub_mtime}"
                    ));
                }
            }
        }
        parts.sort();
        Ok(parts.join(";"))
    }

    fn metadata_mtime_nanos(metadata: &fs::Metadata) -> Option<u128> {
        metadata
            .modified()
            .ok()
            .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
    }

    /// Persisted format of the session size cache:
    /// `Vec<(session_id, fingerprint, assets_size, checkpoints_size)>`.
    /// Serializes the tuple sequence directly to avoid a serde derive for the
    /// cache structure; a missing or corrupt file invalidates the whole cache
    /// and triggers recomputation.
    fn load_session_size_cache(path: &Path) -> FastMap<String, (String, u64, u64)> {
        let Ok(bytes) = fs::read(path) else {
            return FastMap::default();
        };
        let Ok(entries) = serde_json::from_slice::<Vec<(String, String, u64, u64)>>(&bytes) else {
            return FastMap::default();
        };
        entries
            .into_iter()
            .map(|(id, fingerprint, assets_size, checkpoints_size)| {
                (id, (fingerprint, assets_size, checkpoints_size))
            })
            .collect()
    }

    fn save_session_size_cache(
        path: &Path,
        cache: &FastMap<String, (String, u64, u64)>,
    ) -> io::Result<()> {
        let entries: Vec<(String, String, u64, u64)> = cache
            .iter()
            .map(|(id, (fingerprint, assets_size, checkpoints_size))| {
                (
                    id.clone(),
                    fingerprint.clone(),
                    *assets_size,
                    *checkpoints_size,
                )
            })
            .collect();
        let payload =
            serde_json::to_vec(&entries).map_err(|error| io::Error::other(error.to_string()))?;
        // Atomic publish via temporary file + rename, same as sqlite backup
        // publishing; concurrent /ss calls each write their own temporary
        // file.
        let temporary = path.with_file_name(format!(
            ".{}.tmp-{}",
            SESSION_SIZE_CACHE_FILE,
            uuid::Uuid::new_v4()
        ));
        fs::write(&temporary, &payload)?;
        fs::rename(&temporary, path)?;
        Ok(())
    }

    /// Actively remove a session's size-cache entry after deletion, so the
    /// leftover entry does not dangle until the next /ss that recomputes.
    /// A failed write does not block deletion: attach_session_sizes's retain
    /// cleanup heals it.
    fn remove_session_size_cache_entry(&self, session_id: &str) -> io::Result<()> {
        let cache_path = self.root.join(SESSION_SIZE_CACHE_FILE);
        let mut cache = Self::load_session_size_cache(&cache_path);
        if cache.remove(session_id).is_none() {
            return Ok(());
        }
        Self::save_session_size_cache(&cache_path, &cache)
    }

    fn derived_session_history_artifact_sizes(&self) -> io::Result<FastMap<String, u64>> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(FastMap::default());
            }
            Err(error) => return Err(error),
        };
        let mut sizes: FastMap<String, u64> = FastMap::default();
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let file_name = entry.file_name();
            let Some(file_name) = file_name.to_str() else {
                continue;
            };
            let Some(session_id) = derived_session_history_artifact_session_id(file_name) else {
                continue;
            };
            let size = entry.metadata()?.len();
            let total = sizes.entry(session_id).or_insert(0);
            *total = total.saturating_add(size);
        }
        Ok(sizes)
    }

    fn derived_session_history_artifact_paths(&self, session_id: &str) -> io::Result<Vec<PathBuf>> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut paths = Vec::new();
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let file_name = entry.file_name();
            let Some(file_name) = file_name.to_str() else {
                continue;
            };
            if derived_session_history_artifact_name_matches(file_name, session_id) {
                paths.push(entry.path());
            }
        }
        Ok(paths)
    }

    fn delete_derived_session_history_artifacts(&self, session_id: &str) -> io::Result<bool> {
        let paths = self.derived_session_history_artifact_paths(session_id)?;
        let existed = !paths.is_empty();
        for path in paths {
            remove_file_if_exists(&path)?;
        }
        Ok(existed)
    }

    fn delete_all_derived_session_history_artifacts(&self) -> io::Result<()> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let file_name = entry.file_name();
            let Some(file_name) = file_name.to_str() else {
                continue;
            };
            if is_any_derived_session_history_artifact_name(file_name) {
                remove_file_if_exists(&entry.path())?;
            }
        }
        Ok(())
    }

    /// Decision logs live beside the session history file, so deleting a session
    /// must remove them explicitly; the history sidecars alone do not cover them.
    fn delete_decision_log_artifacts(path: &Path) -> io::Result<bool> {
        // Clear the writer target first: even if a removal below fails, a
        // long-lived process must not recreate logs for a session whose history
        // is already gone.
        crate::ai::driver::decision_log::clear_persist_path_if_matches(path);
        let mut existed = false;
        for artifact in
            crate::ai::driver::decision_log::persist_artifact_paths_for_history_file(path)
        {
            existed |= artifact.exists();
            remove_file_if_exists(&artifact)?;
        }
        Ok(existed)
    }

    /// Clear-all must also reclaim decision logs whose session history is already
    /// gone: they are not enumerated by `list_sessions`.
    fn delete_all_decision_log_artifacts(&self) -> io::Result<()> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let file_name = entry.file_name();
            let Some(file_name) = file_name.to_str() else {
                continue;
            };
            let Some(session_id) =
                crate::ai::driver::decision_log::persist_artifact_session_id(file_name)
            else {
                continue;
            };
            if Self::validate_session_id(session_id).is_err() {
                continue;
            }
            remove_file_if_exists(&entry.path())?;
        }
        Ok(())
    }

    pub(in crate::ai) fn delete_session(&self, session_id: &str) -> io::Result<bool> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        let assets = self.session_assets_dir(session_id);
        let checkpoints = self.checkpoints_dir(session_id);
        let deleted = with_sessions_lifecycle_lock(&self.root, || {
            super::checkpoint::with_checkpoint_lock(&checkpoints, || {
                // Shares the same cross-process lock as the canonical writer /
                // rollback; the lock file itself must be kept, otherwise a
                // writer during or right after deletion could flock different
                // inodes for the same path.
                with_session_state_lock(&path, || {
                    self.delete_session_artifacts_unlocked(session_id, &path, &assets, &checkpoints)
                })
            })
        })?;
        if deleted {
            // Actively clean the cache entry after a successful delete; a
            // failed cleanup does not affect the delete result, and leftover
            // entries are healed by attach_session_sizes's retain.
            let _ = self.remove_session_size_cache_entry(session_id);
            // Reclaim the in-process state-lock map entry: subagent paths reclaim it in
            // `delete_subagent_history`, but a deleted main session would otherwise leave its
            // entry (keyed by the session path) in the global map for the rest of
            // the process lifetime — unbounded growth across create/delete cycles. The on-disk
            // `.sqlite.state.lock` file is deliberately kept: unlinking it after releasing the
            // flock would let a concurrent waiter that already opened the old inode lock a
            // different inode than the next writer at the same path.
            super::sqlite::remove_session_state_lock_entry(&path);
        }
        Ok(deleted)
    }

    /// Prune's final validation and deletion must jointly hold the lifecycle
    /// + checkpoint + session-state locks. `is_active` runs after all metadata
    /// checks pass and before the actual unlink, so the caller can do a last
    /// PID liveness check; the state-lock file itself is not part of the
    /// deletion set and survives this critical section.
    pub(in crate::ai) fn delete_session_if_unchanged(
        &self,
        candidate: &SessionInfo,
        cutoff: DateTime<Local>,
        is_active: impl FnOnce() -> io::Result<bool>,
    ) -> io::Result<PruneSessionDeleteResult> {
        Self::validate_session_id(&candidate.id)?;
        let path = self.session_history_file(&candidate.id);
        let assets = self.session_assets_dir(&candidate.id);
        let checkpoints = self.checkpoints_dir(&candidate.id);
        let result = with_sessions_lifecycle_lock(&self.root, || {
            super::checkpoint::with_checkpoint_lock(&checkpoints, || {
                with_session_state_lock(&path, || {
                    let current = self
                        .list_sessions()?
                        .into_iter()
                        .find(|session| session.id == candidate.id);
                    let Some(current) = current else {
                        return if path.exists() {
                            Err(io::Error::other(format!(
                                "failed to re-read session '{}' before prune",
                                candidate.id
                            )))
                        } else {
                            Ok(PruneSessionDeleteResult::Missing)
                        };
                    };
                    if !current.modified_local.is_some_and(|time| time < cutoff) {
                        return Ok(PruneSessionDeleteResult::NotExpired);
                    }
                    if current.modified_local != candidate.modified_local
                        || current.history_revision != candidate.history_revision
                    {
                        return Ok(PruneSessionDeleteResult::Changed);
                    }
                    if is_active()? {
                        return Ok(PruneSessionDeleteResult::Active);
                    }
                    self.delete_session_artifacts_unlocked(
                        &candidate.id,
                        &path,
                        &assets,
                        &checkpoints,
                    )?;
                    // Actively clean the cache entry after a successful
                    // delete; a failure does not block the prune result, and
                    // the cache self-heals.
                    let _ = self.remove_session_size_cache_entry(&candidate.id);
                    Ok(PruneSessionDeleteResult::Deleted)
                })
            })
        })?;
        if matches!(result, PruneSessionDeleteResult::Deleted) {
            // Same in-process lock-map entry reclaim as `delete_session`; must run after the
            // `with_session_state_lock` scope above so its Arc clone is dropped (strong_count 1).
            super::sqlite::remove_session_state_lock_entry(&path);
        }
        Ok(result)
    }

    fn delete_session_artifacts_unlocked(
        &self,
        session_id: &str,
        path: &Path,
        assets: &Path,
        checkpoints: &Path,
    ) -> io::Result<bool> {
        let existed = path.exists();
        delete_history_artifacts(path)?;
        let derived_existed = self.delete_derived_session_history_artifacts(session_id)?;
        let decision_logs_existed = Self::delete_decision_log_artifacts(path)?;
        delete_assets_dir(assets)?;
        remove_dir_if_exists(checkpoints)?;
        Ok(existed || derived_existed || decision_logs_existed)
    }

    pub(in crate::ai) fn clear_session(&self, session_id: &str) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        let assets = self.session_assets_dir(session_id);
        let checkpoints = self.checkpoints_dir(session_id);
        super::checkpoint::with_checkpoint_lock(&checkpoints, || {
            delete_history_artifacts(&path)?;
            self.delete_derived_session_history_artifacts(session_id)?;
            Self::delete_decision_log_artifacts(&path)?;
            delete_assets_dir(&assets)?;
            remove_dir_if_exists(&checkpoints)?;
            let _ = self.remove_session_size_cache_entry(session_id);
            Ok(())
        })
    }

    pub(in crate::ai) fn clear_session_history(&self, session_id: &str) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        let assets = self.session_assets_dir(session_id);
        let checkpoints = self.checkpoints_dir(session_id);
        super::checkpoint::with_checkpoint_lock(&checkpoints, || {
            if path.exists() {
                super::sqlite::clear_session_history_sqlite(&path)?;
            }
            self.delete_derived_session_history_artifacts(session_id)?;
            delete_assets_dir(&assets)?;
            remove_dir_if_exists(&checkpoints)?;
            let _ = self.remove_session_size_cache_entry(session_id);
            Ok(())
        })
    }

    /// Recover interrupted checkpoint rollback transactions before reading a
    /// live session.
    pub(in crate::ai) fn recover_checkpoint_state(&self, session_id: &str) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        super::checkpoint::CheckpointStore::from_session_paths(
            self.session_history_file(session_id),
            self.session_assets_dir(session_id),
            self.checkpoints_dir(session_id),
        )
        .recover()
    }

    pub(in crate::ai) fn clear_all_sessions(&self) -> io::Result<usize> {
        let checkpoints_root = self.root.join("checkpoints");
        super::checkpoint::with_checkpoint_root_exclusive_lock(&checkpoints_root, || {
            let sessions = self.list_sessions()?;
            let mut deleted = 0usize;
            for session in sessions {
                let path = self.session_history_file(&session.id);
                let assets = self.session_assets_dir(&session.id);
                let checkpoints = self.checkpoints_dir(&session.id);
                let existed = path.exists();
                let result = (|| {
                    delete_history_artifacts(&path)?;
                    delete_assets_dir(&assets)?;
                    remove_dir_if_exists(&checkpoints)
                })();
                if result.is_ok() && existed {
                    deleted += 1;
                }
            }
            crate::ai::driver::decision_log::clear_decision_log_persist_path();
            self.delete_all_derived_session_history_artifacts()?;
            self.delete_all_decision_log_artifacts()?;
            // Tolerate orphan checkpoint directories left by old versions:
            // they have no matching `.sqlite` and are not enumerated by
            // `list_sessions`, but clear-all must still wipe all session data.
            remove_dir_if_exists(&checkpoints_root)?;
            // All sessions are cleared, so the whole cache is stale; just
            // remove the cache file.
            remove_file_if_exists(&self.root.join(SESSION_SIZE_CACHE_FILE))?;
            Ok(deleted)
        })
    }

    pub(in crate::ai) fn first_user_prompt(&self, session_id: &str) -> io::Result<Option<String>> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(None);
        }
        read_first_user_prompt_sqlite(&path)
    }

    /// Whether the session is empty (no user messages or persisted checkpoint state).
    /// Used to clean up empty sessions when the user exits with Ctrl+C in
    /// interactive mode. No-user-message sessions are empty only when they
    /// carry neither checkpoint state nor directory grants.
    pub(in crate::ai) fn is_empty_session(&self, session_id: &str) -> io::Result<bool> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        let checkpoints = CheckpointStore::from_session_paths(
            path.clone(),
            self.session_assets_dir(session_id),
            self.checkpoints_dir(session_id),
        );
        if checkpoints.has_persisted_state()? {
            return Ok(false);
        }
        if !path.exists() {
            return Ok(true);
        }
        let count = super::sqlite::count_user_turns_sqlite(&path)?;
        if count != 0 {
            return Ok(false);
        }
        let config = self.read_session_serve_config(session_id)?;
        Ok(config.additional_write_roots.is_empty()
            && config.additional_write_root_warnings.is_empty())
    }

    /// Read the session title.
    pub(in crate::ai) fn read_session_title(&self, session_id: &str) -> io::Result<Option<String>> {
        Ok(self
            .read_session_title_with_origin(session_id)?
            .map(|title| title.text))
    }

    /// Read the session title and its origin. Old data without an origin
    /// marker is labeled `Legacy`.
    pub(in crate::ai) fn read_session_title_with_origin(
        &self,
        session_id: &str,
    ) -> io::Result<Option<SessionTitle>> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(None);
        }
        let Some(text) = read_session_title_sqlite(&path)? else {
            return Ok(None);
        };
        let origin =
            SessionTitleOrigin::from_persisted(read_session_title_origin_sqlite(&path)?.as_deref());
        Ok(Some(SessionTitle { text, origin }))
    }

    /// Write a model-generated session title.
    pub(in crate::ai) fn write_session_title(
        &self,
        session_id: &str,
        title: &str,
    ) -> io::Result<()> {
        self.write_session_title_with_origin(session_id, title, SessionTitleOrigin::Model)
    }

    /// Write a session title together with its origin.
    pub(in crate::ai) fn write_session_title_with_origin(
        &self,
        session_id: &str,
        title: &str,
        origin: SessionTitleOrigin,
    ) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        write_session_title_sqlite(
            &self.session_history_file(session_id),
            title,
            origin.persisted_value(),
        )
    }

    /// Whether the user marked the session as important via `/mark`.
    /// A missing session or absent mark is unmarked; database-open errors propagate.
    pub(in crate::ai) fn read_session_marked(&self, session_id: &str) -> io::Result<bool> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(false);
        }
        read_session_marked_sqlite(&path)
    }

    /// Read the `/mark` message. A missing session or a session without a
    /// message yields an empty string.
    pub(in crate::ai) fn read_session_mark_message(&self, session_id: &str) -> io::Result<String> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(String::new());
        }
        Ok(read_session_mark_message_sqlite(&path)?.unwrap_or_default())
    }

    /// Atomically persist the session "important" mark flag and its optional
    /// mark message in one lock + one transaction (see `write_session_mark_sqlite`), so
    /// `/mark`/`/unmark` never persist a half state.
    pub(in crate::ai) fn write_session_mark(
        &self,
        session_id: &str,
        marked: bool,
        message: MarkMessageUpdate<'_>,
    ) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        write_session_mark_sqlite(&self.session_history_file(session_id), marked, message)
    }

    /// Whether the user formally archived the session via `/archive`.
    /// A missing session or absent flag is unarchived; database-open errors propagate.
    pub(in crate::ai) fn read_session_archived(&self, session_id: &str) -> io::Result<bool> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(false);
        }
        read_session_archived_sqlite(&path)
    }

    /// Persist the formal-archive flag (see `write_session_archived_sqlite`).
    pub(in crate::ai) fn write_session_archived(
        &self,
        session_id: &str,
        archived: bool,
    ) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        write_session_archived_sqlite(&self.session_history_file(session_id), archived)
    }

    /// Read the session's persisted runtime config. A missing session (or one
    /// without stored picks) yields all-defaults, matching how titles and marks
    /// read as absent for a session that does not exist yet.
    pub(in crate::ai) fn read_session_serve_config(
        &self,
        session_id: &str,
    ) -> io::Result<SessionServeConfig> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(SessionServeConfig::default());
        }
        read_session_serve_config_sqlite(&path)
    }

    /// The model recorded for the session's most recent message batch. A
    /// session started outside serve (for example with a CLI `--model`) has no
    /// stored serve override, so this provenance is the only record of the
    /// model it actually used.
    pub(in crate::ai) fn read_session_last_model(
        &self,
        session_id: &str,
    ) -> io::Result<Option<String>> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(None);
        }
        read_last_source_model_sqlite(&path)
    }

    /// Atomically persist the session's runtime config (see
    /// `write_session_serve_config_sqlite`).
    pub(in crate::ai) fn write_session_serve_config(
        &self,
        session_id: &str,
        config: &SessionServeConfig,
    ) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        write_session_serve_config_sqlite(&self.session_history_file(session_id), config)
    }

    pub(in crate::ai) fn read_session_serve_proxy(
        &self,
        session_id: &str,
    ) -> io::Result<Option<SessionServeProxy>> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(None);
        }
        // A copied database must not continue the external thread of its source session.
        Ok(read_session_serve_proxy_sqlite(&path)?.filter(|proxy| proxy.session_id == session_id))
    }

    pub(in crate::ai) fn write_session_serve_proxy(
        &self,
        session_id: &str,
        proxy: Option<&SessionServeProxy>,
    ) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if proxy.is_none() && !path.exists() {
            return Ok(());
        }
        write_session_serve_proxy_sqlite(&path, proxy)
    }

    /// Read the directory a terminal session last ran in. Missing sessions and
    /// sessions that never recorded a cwd yield `None`.
    pub(in crate::ai) fn read_session_cwd(&self, session_id: &str) -> io::Result<Option<PathBuf>> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(None);
        }
        read_session_cwd_sqlite(&path)
    }

    /// Persist the session's terminal working directory (see
    /// `write_session_cwd_sqlite`).
    pub(in crate::ai) fn write_session_cwd(&self, session_id: &str, cwd: &Path) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        write_session_cwd_sqlite(&self.session_history_file(session_id), cwd)
    }

    #[cfg(test)]
    pub(in crate::ai) fn add_session_write_root(
        &self,
        session_id: &str,
        root: &Path,
    ) -> io::Result<(Vec<PathBuf>, bool)> {
        self.add_session_write_root_with_defaults(session_id, root, &[])
    }

    pub(in crate::ai) fn add_session_write_root_with_defaults(
        &self,
        session_id: &str,
        root: &Path,
        defaults: &[PathBuf],
    ) -> io::Result<(Vec<PathBuf>, bool)> {
        Self::validate_session_id(session_id)?;
        add_session_write_root_sqlite(&self.session_history_file(session_id), root, defaults)
    }

    pub(in crate::ai) fn remove_session_write_root(
        &self,
        session_id: &str,
        root: &Path,
    ) -> io::Result<(Vec<PathBuf>, bool)> {
        Self::validate_session_id(session_id)?;
        remove_session_write_root_sqlite(&self.session_history_file(session_id), root)
    }

    pub(in crate::ai) fn read_all_messages(&self, session_id: &str) -> io::Result<Vec<Message>> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(Vec::new());
        }
        read_all_messages_sqlite(&path)
    }

    /// Read canonical rows with their persisted display metadata, without creating a session.
    pub(in crate::ai) fn read_stored_messages(
        &self,
        session_id: &str,
        after_message_id: i64,
    ) -> io::Result<Vec<StoredMessage>> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(Vec::new());
        }
        super::sqlite::read_stored_messages_sqlite(&path, after_message_id)
    }

    pub(in crate::ai) fn read_message_watermark(&self, session_id: &str) -> io::Result<i64> {
        Self::validate_session_id(session_id)?;
        super::sqlite::read_message_watermark_sqlite(&self.session_history_file(session_id))
    }

    /// Count canonical messages without decoding their payloads or modifying the session.
    pub(in crate::ai) fn read_message_count(&self, session_id: &str) -> io::Result<usize> {
        Self::validate_session_id(session_id)?;
        let path = self.session_history_file(session_id);
        if !path.exists() {
            return Ok(0);
        }
        message_count_sqlite_read_only(&path)
    }

    /// Copy the full state while holding the source and destination checkpoint
    /// locks, and let the caller keep modifying the new branch afterwards.
    /// Multi-session locks are acquired in directory order so two forks in
    /// opposite directions cannot wait on each other.
    fn fork_session_with<T>(
        &self,
        src: &str,
        dst: &str,
        after_fork: impl FnOnce(&Path) -> io::Result<T>,
    ) -> io::Result<T> {
        Self::validate_session_id(src)?;
        Self::validate_session_id(dst)?;
        let src_path = self.session_history_file(src);
        let dst_path = self.session_history_file(dst);
        let src_assets = self.session_assets_dir(src);
        let dst_assets = self.session_assets_dir(dst);
        let src_checkpoints = self.checkpoints_dir(src);
        let dst_checkpoints = self.checkpoints_dir(dst);
        self.ensure_root_dir()?;
        super::checkpoint::with_checkpoint_locks(
            &[src_checkpoints.as_path(), dst_checkpoints.as_path()],
            || {
                if !src_path.exists() {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("source session '{src}' not found"),
                    ));
                }
                if dst_path.exists() || dst_assets.exists() || dst_checkpoints.exists() {
                    return Err(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        format!("destination session '{dst}' already exists"),
                    ));
                }
                backup_sqlite(&src_path, &dst_path)?;

                // The assets directory is optional; if present it must be
                // copied completely. Checkpoint bodies live in nested
                // directories, and a shallow copy would leave forked markers
                // pointing at missing files.
                if src_assets.is_dir() {
                    if let Err(error) = copy_dir_recursively(&src_assets, &dst_assets) {
                        let _ = delete_history_artifacts(&dst_path);
                        let _ = fs::remove_dir_all(&dst_assets);
                        return Err(error);
                    }
                }
                // Always remap: even without an assets directory the derived
                // snapshot must be discarded. Checkpoint markers become
                // target-local; archive pointers stay untouched unless their
                // target exists (the anchor rule has an existence gate), so
                // without a target tree they keep pointing at the source until
                // a later move heals them — dangling either way, never silently
                // redirected at a guessed location.
                let source = src_assets.is_dir().then_some(src_assets.as_path());
                if let Err(error) = remap_session_asset_paths_sqlite(&dst_path, source, &dst_assets)
                {
                    let _ = delete_history_artifacts(&dst_path);
                    let _ = fs::remove_dir_all(&dst_assets);
                    return Err(error);
                }
                after_fork(&dst_path)
            },
        )
        .and_then(|result| {
            // A fork/branch is new active work even when cut from an archived
            // session, so never inherit the formal-archive flag. The source
            // session is untouched. Runs after the checkpoint locks are
            // released, matching how later commands would write the flag.
            write_session_archived_sqlite(&dst_path, false)?;
            Ok(result)
        })
    }

    /// Copy the `src` session wholesale to `dst` as a new branch. The source
    /// session is untouched. Refuses to overwrite an existing dst (to avoid
    /// accidental clobbering). The assets directory is copied recursively if
    /// present.
    pub(in crate::ai) fn fork_session(&self, src: &str, dst: &str) -> io::Result<()> {
        self.fork_session_with(src, dst, |_| Ok(()))
    }

    /// Branch on top of `src`, keeping the first `keep_turns` complete user
    /// turns. Fits the "I want to roll back to a turn and continue in a
    /// different direction" scenario.
    pub(in crate::ai) fn branch_session(
        &self,
        src: &str,
        dst: &str,
        keep_turns: usize,
    ) -> io::Result<()> {
        self.fork_session_with(src, dst, |dst_path| {
            super::sqlite::truncate_messages_to_user_turns_sqlite(dst_path, keep_turns)
        })
    }

    pub(in crate::ai) fn export_session_to_markdown(
        &self,
        session_id: &str,
        output_path: &Path,
    ) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        let messages = self.read_all_messages(session_id)?;
        if messages.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Session '{}' not found or empty", session_id),
            ));
        }

        let markdown = messages_to_markdown(&messages, session_id);

        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut file = File::create(output_path)?;
        use std::io::Write;
        file.write_all(markdown.as_bytes())?;

        Ok(())
    }

    /// Package a session wholesale into a zip archive (SQLite + assets) for
    /// cross-machine migration.
    /// Archive layout:
    ///   manifest.json   - version + original session id + creation time
    ///   session.sqlite  - full SQLite database (checkpointed; all messages /
    ///                      titles / summaries)
    ///   assets/...      - assets directory contents (if present)
    pub(in crate::ai) fn export_session_archive(
        &self,
        session_id: &str,
        output_path: &Path,
    ) -> io::Result<()> {
        Self::validate_session_id(session_id)?;
        let sqlite_path = self.session_history_file(session_id);
        let checkpoints = self.checkpoints_dir(session_id);
        super::checkpoint::with_checkpoint_lock(&checkpoints, || {
            if !sqlite_path.exists() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("session '{session_id}' not found"),
                ));
            }

            let snapshot = self
                .root
                .join(format!(".session-archive-{}.sqlite", uuid::Uuid::new_v4()));
            backup_sqlite(&sqlite_path, &snapshot)?;

            let result = (|| {
                if let Some(parent) = output_path.parent() {
                    fs::create_dir_all(parent)?;
                }

                let file = File::create(output_path)?;
                let mut zip = zip::ZipWriter::new(file);
                let options = zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Deflated);

                let manifest = json!({
                    "version": 1u32,
                    "session_id": session_id,
                    "created_at": Local::now().to_rfc3339(),
                });
                zip.start_file("manifest.json", options)
                    .map_err(|e| io::Error::other(e.to_string()))?;
                zip.write_all(serde_json::to_vec_pretty(&manifest)?.as_slice())?;

                zip.start_file("session.sqlite", options)
                    .map_err(|e| io::Error::other(e.to_string()))?;
                let mut sqlite_file = File::open(&snapshot)?;
                std::io::copy(&mut sqlite_file, &mut zip)?;

                let assets_dir = self.session_assets_dir(session_id);
                if assets_dir.is_dir() {
                    add_dir_to_zip(&mut zip, &assets_dir, "assets", options)?;
                }

                zip.finish().map_err(|e| io::Error::other(e.to_string()))?;
                Ok(())
            })();
            let _ = delete_history_artifacts(&snapshot);
            result
        })
    }

    /// Import a session from a zip archive.
    /// `dst_id` is the session id to import into (errors if it already
    /// exists). Returns the imported session id.
    pub(in crate::ai) fn import_session_archive(
        &self,
        archive_path: &Path,
        dst_id: &str,
    ) -> io::Result<String> {
        Self::validate_session_id(dst_id)?;
        let file = File::open(archive_path)?;
        let mut archive =
            zip::ZipArchive::new(file).map_err(|e| io::Error::other(e.to_string()))?;

        validate_archive_entries(&mut archive)?;

        // Parse the optional manifest without enforcing its contents.
        let manifest = {
            let mut buf = Vec::new();
            match archive.by_name("manifest.json") {
                Ok(mut entry) => {
                    std::io::copy(&mut entry, &mut buf)?;
                    serde_json::from_slice::<serde_json::Value>(&buf).ok()
                }
                Err(_) => None,
            }
        };
        let _ = manifest; // The destination ID comes from `dst_id`; parsed metadata is ignored.

        let dst_sqlite = self.session_history_file(dst_id);
        let dst_assets = self.session_assets_dir(dst_id);
        let dst_checkpoints = self.checkpoints_dir(dst_id);
        self.ensure_root_dir()?;
        super::checkpoint::with_checkpoint_lock(&dst_checkpoints, || {
            with_session_state_lock(&dst_sqlite, || {
                if dst_sqlite.exists() || dst_assets.exists() || dst_checkpoints.exists() {
                    return Err(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        format!("destination session '{dst_id}' already exists"),
                    ));
                }

                let import_id = uuid::Uuid::new_v4();
                let staged_sqlite = self.root.join(format!(".session-import-{import_id}.tmp"));
                let staged_assets = self
                    .root
                    .join(format!(".session-import-{import_id}.assets.tmp"));
                let prepared = (|| {
                    // Prepare the database privately so concurrent readers cannot see archive grants.
                    {
                        let mut entry = archive.by_name("session.sqlite").map_err(|e| {
                            io::Error::other(format!("session.sqlite not found in archive: {e}"))
                        })?;
                        let mut options = File::options();
                        options.write(true).create_new(true);
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::OpenOptionsExt;
                            options.mode(0o600);
                        }
                        let mut out = options.open(&staged_sqlite)?;
                        std::io::copy(&mut entry, &mut out)?;
                    }

                    // Reject triggers and clear authorization before any other imported content writes.
                    super::sqlite::clear_session_write_roots_sqlite(&staged_sqlite)?;

                    // Extract assets/ (if present)
                    for i in 0..archive.len() {
                        let mut entry = archive
                            .by_index(i)
                            .map_err(|e| io::Error::other(e.to_string()))?;
                        let name = entry
                            .name()
                            .map_err(|e| io::Error::other(e.to_string()))?
                            .to_string();
                        if name == "manifest.json" || name == "session.sqlite" {
                            continue;
                        }
                        let rel = archive_asset_relative_path(&name, entry.is_dir())?;
                        if rel.as_os_str().is_empty() {
                            continue;
                        }
                        let out_path = staged_assets.join(rel);
                        if entry.is_dir() {
                            fs::create_dir_all(&out_path)?;
                            continue;
                        }
                        if let Some(parent) = out_path.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        let mut out = File::create(&out_path)?;
                        std::io::copy(&mut entry, &mut out)?;
                    }

                    // The database publishes last, after every referenced asset is available.
                    if staged_assets.exists() {
                        fs::rename(&staged_assets, &dst_assets)?;
                    }
                    remap_session_asset_paths_sqlite(&staged_sqlite, None, &dst_assets)?;
                    // An import is new live work, so never inherit the formal-archive flag.
                    write_session_archived_sqlite(&staged_sqlite, false)
                })();
                // Metadata/remapping helpers cache their handles. Close every staged
                // writer on both paths before Online Backup publishes or cleanup unlinks it.
                super::sqlite::close_cached_write_conn(&staged_sqlite);
                let result = prepared.and_then(|()| {
                    backup_sqlite(&staged_sqlite, &dst_sqlite)?;
                    Ok(dst_id.to_string())
                });
                cleanup_archive_import(
                    &staged_sqlite,
                    &staged_assets,
                    &dst_sqlite,
                    result.is_err(),
                );
                result
            })
        })
    }
}

fn cleanup_archive_import(
    staged_sqlite: &Path,
    staged_assets: &Path,
    dst_sqlite: &Path,
    failed: bool,
) {
    let _ = delete_history_artifacts(staged_sqlite);
    let _ = super::sqlite::delete_session_state_lock(staged_sqlite);
    super::sqlite::remove_session_state_lock_entry(staged_sqlite);
    // Only private staging belongs exclusively to the import. Published assets
    // are intentionally retained to protect concurrent uploads if the import fails.
    // Retrying the same session ID returns AlreadyExists because that directory
    // remains; use a new session ID or manually clean up the residual assets directory.
    let _ = delete_assets_dir(staged_assets);
    if failed {
        let _ = delete_history_artifacts(dst_sqlite);
    }
}

fn archive_asset_relative_path(name: &str, is_dir: bool) -> io::Result<&Path> {
    let relative = Path::new(name).strip_prefix("assets").map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected archive entry: {name}"),
        )
    })?;
    // Validate the exact path joined to the staging directory, after stripping
    // the archive prefix. Even a parent within the original prefix is unsafe.
    if name.contains('\0')
        || relative.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsafe archive entry: {name}"),
        ));
    }
    if relative.as_os_str().is_empty() && !is_dir {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "assets entry must be a directory",
        ));
    }
    Ok(relative)
}

/// Validate the archive layout, rejecting Zip Slip, duplicate SQLite files,
/// and unknown entries before any destination file is created.
fn validate_archive_entries(archive: &mut zip::ZipArchive<File>) -> io::Result<()> {
    let mut session_sqlite_count = 0usize;
    let mut manifest_count = 0usize;
    for index in 0..archive.len() {
        let entry = archive
            .by_index(index)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let name = entry
            .name()
            .map_err(|error| io::Error::other(error.to_string()))?
            .to_string();
        match name.as_str() {
            "session.sqlite" => {
                if entry.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "session.sqlite must be a file",
                    ));
                }
                session_sqlite_count += 1;
            }
            "manifest.json" => {
                if entry.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest.json must be a file",
                    ));
                }
                manifest_count += 1;
            }
            _ => {
                archive_asset_relative_path(&name, entry.is_dir())?;
            }
        }
    }
    if session_sqlite_count != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "archive must contain exactly one session.sqlite",
        ));
    }
    if manifest_count > 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "archive must not contain duplicate manifest.json entries",
        ));
    }
    Ok(())
}

fn file_size_if_exists(path: &Path) -> io::Result<u64> {
    match fs::metadata(path) {
        Ok(metadata) => Ok(metadata.len()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error),
    }
}

fn remove_file_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn derived_session_history_artifact_name_matches(file_name: &str, session_id: &str) -> bool {
    let file_name = history_artifact_name_from_state_lock(file_name).unwrap_or(file_name);
    let current_proc_prefix = format!("{session_id}.proc-");
    let current_subagent_prefix = format!("{session_id}.subagent-");
    let legacy_proc_prefix = format!("{session_id}.sqlite.proc-");
    let legacy_subagent_prefix = format!("{session_id}.sqlite.subagent-");

    ((file_name.starts_with(&current_proc_prefix)
        || file_name.starts_with(&current_subagent_prefix))
        && is_sqlite_history_artifact_name(file_name))
        || file_name.starts_with(&legacy_proc_prefix)
        || file_name.starts_with(&legacy_subagent_prefix)
}

fn derived_session_history_artifact_session_id(file_name: &str) -> Option<String> {
    let file_name = history_artifact_name_from_state_lock(file_name).unwrap_or(file_name);
    let (raw_session_id, _) = file_name
        .split_once(".proc-")
        .or_else(|| file_name.split_once(".subagent-"))?;
    if !raw_session_id.ends_with(".sqlite") && !is_sqlite_history_artifact_name(file_name) {
        return None;
    }
    let session_id = raw_session_id
        .strip_suffix(".sqlite")
        .unwrap_or(raw_session_id);
    if SessionStore::validate_session_id(session_id).is_err() {
        return None;
    }
    Some(session_id.to_string())
}

fn is_any_derived_session_history_artifact_name(file_name: &str) -> bool {
    let file_name = history_artifact_name_from_state_lock(file_name).unwrap_or(file_name);
    ((file_name.contains(".proc-") || file_name.contains(".subagent-"))
        && is_sqlite_history_artifact_name(file_name))
        || file_name.contains(".sqlite.proc-")
        || file_name.contains(".sqlite.subagent-")
}

fn history_artifact_name_from_state_lock(file_name: &str) -> Option<&str> {
    file_name
        .strip_prefix('.')
        .and_then(|name| name.strip_suffix(".state.lock"))
}

fn is_sqlite_history_artifact_name(file_name: &str) -> bool {
    file_name.ends_with(".sqlite")
        || file_name.ends_with(".sqlite-wal")
        || file_name.ends_with(".sqlite-shm")
        || file_name.ends_with(".sqlite-journal")
}

/// Count bytes of regular files in a directory; symlinks are not followed,
/// avoiding cycles or out-of-tree reads when displaying sizes.
fn directory_size(path: &Path) -> io::Result<u64> {
    let entries = match fs::read_dir(path) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut total = 0u64;
    for entry in entries {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            total = total.saturating_add(directory_size(&entry.path())?);
        } else if file_type.is_file() {
            total = total.saturating_add(entry.metadata()?.len());
        }
    }
    Ok(total)
}

fn remove_dir_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// Recursively add a directory's contents to a zip archive.
fn add_dir_to_zip(
    zip: &mut zip::ZipWriter<File>,
    dir: &Path,
    prefix: &str,
    options: zip::write::SimpleFileOptions,
) -> io::Result<()> {
    let entries = fs::read_dir(dir)?;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let zip_name = format!("{prefix}/{name}");
        if path.is_dir() {
            add_dir_to_zip(zip, &path, &zip_name, options)?;
        } else {
            zip.start_file(&zip_name, options)
                .map_err(|e| io::Error::other(e.to_string()))?;
            let mut f = File::open(&path)?;
            std::io::copy(&mut f, zip)?;
        }
    }
    Ok(())
}

fn sessions_root_from_history_file(history_file: &Path) -> PathBuf {
    let parent = history_file.parent().unwrap_or_else(|| Path::new("."));
    let name = history_file
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("history");
    parent.join(format!("{name}.sessions"))
}

fn sanitize_session_id(session_id: &str) -> String {
    let mut out = String::new();
    for ch in session_id.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('_');
        }
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() {
        "session".to_string()
    } else {
        out
    }
}

/// True when `text` has the shape of a runtime slash/colon command line
/// (`/skills pin code`, `:export`), not prose and not a filesystem path.
///
/// The first token must be alphanumeric and contain no `/`, so `/tmp/foo`
/// stays ordinary text. Command routing and title filtering share this shape.
pub(in crate::ai) fn is_slash_command_text(text: &str) -> bool {
    let trimmed = text.trim_start();
    let rest = if let Some(rest) = trimmed.strip_prefix('/') {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(':') {
        rest
    } else {
        return false;
    };
    let token = rest.split_whitespace().next().unwrap_or("");
    let mut chars = token.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphanumeric() => {}
        _ => return false,
    }
    !token.contains('/')
}

/// True when a user message carries no conversation intent, only a runtime
/// command (optionally behind an agent prefix such as `a `).
///
/// Commands are UI actions that can persist in the transcript (the WebUI
/// stores `/skills pin code` as a user row); they must never seed a session
/// title or fallback summary.
pub(in crate::ai) fn is_command_only_user_text(text: &str) -> bool {
    let text = strip_terminal_prompt_echo(text);
    is_slash_command_text(&text) || is_slash_command_text(strip_agent_prefix(&text))
}

/// Remove complete inline image placeholders while keeping the text on either
/// side separate. The image flag lets display callers handle image-only input.
pub(in crate::ai) fn strip_session_title_image_placeholders(text: &str) -> (Cow<'_, str>, bool) {
    use crate::ai::driver::input::{IMAGE_PLACEHOLDER_PREFIX, IMAGE_PLACEHOLDER_SUFFIX};

    let mut rest = text;
    let mut cleaned = String::new();
    while let Some((before, marker)) = rest.split_once(IMAGE_PLACEHOLDER_PREFIX) {
        let Some((name, after)) = marker.split_once(IMAGE_PLACEHOLDER_SUFFIX) else {
            break;
        };
        cleaned.push_str(before);
        // A second opener before the closer leaves the earlier marker incomplete.
        if let Some((incomplete, _)) = name.rsplit_once(IMAGE_PLACEHOLDER_PREFIX) {
            cleaned.push_str(IMAGE_PLACEHOLDER_PREFIX);
            cleaned.push_str(incomplete);
        }
        cleaned.push(' ');
        rest = after;
    }
    if cleaned.is_empty() {
        return (Cow::Borrowed(text), false);
    }
    cleaned.push_str(rest);
    let cleaned = cleaned
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    (Cow::Owned(cleaned), true)
}

/// A first prompt reduced to fallback title material.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::ai) struct PromptSummary {
    pub text: String,
    /// Whether the first sentence ended with a question mark. `text` drops
    /// that mark, so a question prompt yields a mark-less echo
    /// (`who are you ?` -> `who are you`) that `is_low_quality_session_title`
    /// cannot recognize; callers that store `text` must consult this flag.
    pub is_question: bool,
}

impl PromptSummary {
    fn plain(text: &str) -> Self {
        Self {
            text: text.to_string(),
            is_question: false,
        }
    }
}

/// Generate a concise session title/summary from the first user message.
/// Handles JSON content (e.g. image data), extracting key information into a
/// summarizing title. Unlike a plain truncation, this function:
/// 1. skips runtime commands and strips agent prefixes (e.g. "a ")
/// 2. skips leading session-locator lines, then extracts the first sentence
/// 3. strips common filler prefixes (e.g. "帮我", "请", "我想")
/// 4. caps the result at a reasonable length
pub(in crate::ai) fn generate_session_summary(first_prompt: &str) -> String {
    summarize_first_prompt(first_prompt).text
}

/// [`generate_session_summary`] together with whether the prompt's first
/// sentence was a question.
pub(in crate::ai) fn summarize_first_prompt(first_prompt: &str) -> PromptSummary {
    summarize_first_prompt_with_locator_policy(first_prompt, true)
}

/// Preserve the historical fallback basis used to identify provenance-less
/// titles. New intent selection must not change which old titles can upgrade.
pub(in crate::ai) fn legacy_session_summary(first_prompt: &str) -> String {
    summarize_first_prompt_with_locator_policy(first_prompt, false).text
}

fn summarize_first_prompt_with_locator_policy(
    first_prompt: &str,
    skip_locator_lines: bool,
) -> PromptSummary {
    let text = first_prompt.trim();
    if text.is_empty() {
        return PromptSummary::plain("(空会话)");
    }

    // The startup-resume selection prompt can be echoed into the first user
    // message (see `strip_terminal_prompt_echo`); it is UI noise, not user
    // intent, and must not leak into the fallback summary.
    let text = strip_terminal_prompt_echo(text);
    if text.is_empty() {
        return PromptSummary::plain("(空会话)");
    }

    // Handle merged multi-message input (separated by \n---\n)
    let messages: Vec<&str> = text.split("\n---\n").collect();
    let mut all_text_parts = Vec::new();
    let mut has_any_image = false;
    let mut has_non_command_text = false;
    // Terminator of the first kept part; `None` until one is kept. Multimodal
    // text parts keep their mark, so they record no terminator.
    let mut first_terminator: Option<Option<char>> = None;

    for msg in &messages {
        let msg = msg.trim();
        if msg.is_empty() {
            continue;
        }

        // Multimodal input may be a list of parts or a single part.
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(msg) {
            let items = match &value {
                serde_json::Value::Array(items) => items.as_slice(),
                item => std::slice::from_ref(item),
            };
            let (parts, has_image) = extract_summary_content_parts(items);
            has_any_image |= has_image;
            for part in parts {
                let (part, has_image) = strip_session_title_image_placeholders(&part);
                has_any_image |= has_image;
                let part = if skip_locator_lines {
                    strip_leading_session_locator_lines(&part)
                } else {
                    &part
                };
                if part.trim().is_empty() || is_command_only_user_text(part) {
                    continue;
                }
                has_non_command_text = true;
                first_terminator.get_or_insert(None);
                all_text_parts.push(part.to_string());
            }
        } else {
            let (msg, has_image) = strip_session_title_image_placeholders(msg);
            has_any_image |= has_image;
            let msg = msg.trim();
            // Slash/colon command lines are runtime actions, not conversation
            // intent: `/skills pin code` must not degrade into the title
            // "pin code".
            if msg.is_empty() || is_command_only_user_text(msg) {
                continue;
            }
            // Strip the agent prefix (e.g. "a ", "a:").
            let msg = strip_agent_prefix(msg);
            let msg = if skip_locator_lines {
                strip_leading_session_locator_lines(msg)
            } else {
                msg
            };
            if skip_locator_lines && msg.trim().is_empty() {
                continue;
            }
            has_non_command_text = true;
            // Extract the first sentence (up to a sentence-ending mark or
            // newline)
            let (first_sentence, terminator) = extract_first_sentence(msg);
            if !first_sentence.is_empty() {
                first_terminator.get_or_insert(terminator);
                all_text_parts.push(first_sentence);
            }
        }
    }

    if all_text_parts.is_empty() && has_any_image {
        return PromptSummary::plain("[图片]");
    }
    if all_text_parts.is_empty() {
        if !has_non_command_text {
            // Only runtime commands (or an empty agent prefix): no
            // conversation intent, so no fallback title material.
            return PromptSummary::plain("");
        }
        return PromptSummary::plain("(无文本内容)");
    }

    let combined = all_text_parts.join(" ");
    // Strip common filler prefixes so the title is more concise
    let cleaned = strip_filler_prefixes(&combined);
    PromptSummary {
        text: truncate_summary(&cleaned, MAX_SESSION_TITLE_CHARS),
        is_question: matches!(first_terminator, Some(Some('?' | '？'))),
    }
}

/// Recognize a locator without a topic, not identifiers embedded in a request.
/// Opaque IDs require an explicit session-reference shell; bare technical
/// tokens (error codes, commit hashes, file names) are not locators.
pub(in crate::ai) fn is_session_locator_only(text: &str) -> bool {
    let text = strip_agent_prefix(text.trim());
    let text = strip_request_filler_prefixes(text).0.trim();
    let text = text.trim_end_matches(['。', '.', '!', '！', '?', '？']);
    fn unquote(text: &str) -> &str {
        text.trim().trim_matches(['`', '"', '\'']).trim()
    }
    let bare = unquote(text);
    if bare.len() == 36 && uuid::Uuid::parse_str(bare).is_ok() {
        return true;
    }
    let Some((label, id)) = text.split_once([':', '：']) else {
        return false;
    };
    let label = label.trim().to_ascii_lowercase();
    matches!(
        label.as_str(),
        "这个会话"
            | "该会话"
            | "会话"
            | "会话id"
            | "会话 id"
            | "session"
            | "this session"
            | "session id"
            | "session_id"
            | "sessionid"
            | "conversation"
            | "conversation id"
            | "look at this session"
            | "check this session"
    ) && SessionStore::validate_session_id(unquote(id)).is_ok()
}

/// Keep all remaining user bytes, including meaningful IDs and later lines.
/// Only leading, standalone locator lines can be omitted from title material.
fn strip_leading_session_locator_lines(mut text: &str) -> &str {
    loop {
        let trimmed = text.trim_start();
        let (line, rest) = trimmed.split_once('\n').unwrap_or((trimmed, ""));
        if !is_session_locator_only(line) {
            return trimmed;
        }
        text = rest;
    }
}

/// Extract text parts and the image flag from structured message content.
fn extract_summary_content_parts(items: &[serde_json::Value]) -> (Vec<String>, bool) {
    let mut parts = Vec::new();
    let mut has_image = false;
    for item in items {
        if let Some(obj) = item.as_object() {
            let item_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match item_type {
                "text" => {
                    if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                        let cleaned = t.trim();
                        if !cleaned.is_empty() {
                            parts.push(cleaned.to_string());
                        }
                    }
                }
                "image_url" => has_image = true,
                _ => {}
            }
        }
    }
    (parts, has_image)
}

const MAX_SESSION_TITLE_CHARS: usize = 100;

/// Truncate a summary to the given length, appending an ellipsis.
fn truncate_summary(s: &str, max_len: usize) -> String {
    let char_count = s.chars().count();
    if char_count <= max_len {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_len).collect();
    out.push_str("…");
    out
}

/// Shared filler-prefix list for session title cleaning (request shells /
/// question words).
///
/// Both `strip_request_filler_prefixes` and `strip_filler_prefixes` use this
/// list so model titles and fallback summaries apply the same prefix rules.
///
/// Order is match priority: the strip loops greedily match in array order,
/// so long compound prefixes must come before their shorter substrings (e.g.
/// "你帮我看一下" before "帮我"), otherwise the short prefix is stripped
/// first, leaving a broken shell. New entries: long prefixes first, short
/// words last.
const SESSION_TITLE_FILLER_PREFIXES: &[&str] = &[
    "你帮我看一下",
    "你帮我给",
    "请帮我给",
    "麻烦帮我给",
    "帮我看一下",
    "帮我给",
    "能不能帮我",
    "可以帮我",
    "麻烦帮我",
    "请帮我",
    "你帮我",
    "帮我",
    "请",
    "麻烦",
    "拜托",
    "求",
    "我想",
    "我想要",
    "我需要",
    "希望",
    "希望能",
    "想问一下",
    "问一下",
    "请问",
    "想知道",
    "看一下",
    "帮看看",
    "看看",
    "如何",
    "怎么",
    "怎样",
];

/// Remove the `<think>...</think>` chain of thought from model output,
/// returning clean text usable as a title.
///
/// Background: some models (thinking mode) wrap the chain of thought in a
/// `<think>` tag and return it together with the answer. Without stripping,
/// `.lines().next()` would cut at the `<think>` first line and
/// `is_low_quality_session_title("<think>")` would judge it acceptable, so
/// a reasoning fragment could be written as the title.
///
/// Rules: match `<think>` / `</think>` case-insensitively; remove a complete
/// pair as a whole; for an unclosed `<think>` (open without close), truncate
/// to the content before that `<think>` (the chain of thought usually trails,
/// and the text before it is the answer). Non-think text is preserved apart from outer whitespace.
pub(in crate::ai) fn strip_think_tags(text: &str) -> String {
    // Locate tag bytes directly on the original string with ASCII
    // case-insensitive matching, avoiding a `to_lowercase()` copy that would
    // then be sliced back into `text` by index — some Unicode characters
    // change byte length when lowercased, which would misalign the indices.
    fn find_ci(haystack: &str, needle_lower: &str, from: usize) -> Option<usize> {
        let bytes = haystack.as_bytes();
        let nlen = needle_lower.len();
        if nlen == 0 || from + nlen > bytes.len() {
            return None;
        }
        (from..=bytes.len() - nlen).find(|&i| {
            bytes[i..i + nlen]
                .iter()
                .zip(needle_lower.bytes())
                .all(|(b, n)| b.to_ascii_lowercase() == n)
        })
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some(open) = find_ci(text, "<think>", cursor) {
        out.push_str(&text[cursor..open]);
        let after_open = open + "<think>".len();
        match find_ci(text, "</think>", after_open) {
            Some(close) => {
                // Skip the whole `<think>...</think>` segment; continue after
                // the closing tag.
                cursor = close + "</think>".len();
            }
            None => {
                // Unclosed: drop everything after the `<think>` start.
                return out.trim().to_string();
            }
        }
    }
    out.push_str(&text[cursor..]);
    out.trim().to_string()
}

/// Clean a model-generated session title so request shells like "帮我/请问"
/// do not end up in the title.
pub(in crate::ai) fn normalize_generated_session_title(title: &str) -> String {
    // Strip the chain of thought first as defense in depth, covering paths
    // where finalize hands over the raw LLM text directly.
    let title = strip_think_tags(title);
    let (title, has_image) = strip_session_title_image_placeholders(&title);
    if has_image
        && title
            .trim_matches(|ch: char| {
                ch.is_whitespace() || matches!(ch, '"' | '\'' | '`' | '「' | '」')
            })
            .is_empty()
    {
        return String::new();
    }
    let first_line = title.lines().next().unwrap_or("").trim();
    if is_preserved_content_message(first_line) {
        return String::new();
    }
    let without_agent = strip_agent_prefix(first_line);
    let without_request = strip_request_filler_prefixes(without_agent).0;
    truncate_summary(without_request.trim(), MAX_SESSION_TITLE_CHARS)
}

/// Remove the startup-resume prompt echo (`[resume] 当前 terminal 有 N 个挂起
/// session：…选择要恢复的 session […]`) from text that feeds title generation.
///
/// When a terminal resumes a suspended session, the selection prompt printed
/// by `prompt_select_suspended_session` (driver/session.rs) can be captured
/// into the first user message right after the real question. That block is UI
/// echo, not user intent; without stripping, the title model summarizes the
/// prompt itself (e.g. "单会话仍要确认") instead of the actual request, and
/// fallback summaries show the prompt text verbatim. Everything from the first
/// `[resume]` line up to (and including) the trailing "选择要恢复的 session"
/// line is dropped; user text typed after the prompt on that same line is kept.
pub(in crate::ai) fn strip_terminal_prompt_echo(text: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut skipping = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if !skipping && trimmed.starts_with("[resume]") {
            skipping = true;
        }
        if skipping {
            if trimmed.starts_with("选择要恢复的 session") {
                // The block ends with the selection prompt; anything typed
                // after it (same line or later) is real user content.
                // The prompt's own closing bracket is the first `]` on the
                // line; a later `]` could belong to user-typed text.
                if let Some((_, tail)) = trimmed.split_once(']') {
                    let tail = tail.trim_start_matches(':').trim();
                    if !tail.is_empty() {
                        kept.push(tail);
                    }
                }
                skipping = false;
            }
            continue;
        }
        kept.push(line);
    }
    kept.join("\n").trim().to_string()
}

/// Returns whether the existing title looks like a raw user-request fragment;
/// such old titles are allowed to be regenerated and overwritten by later turns.
///
/// The length bound is the title contract (`MAX_SESSION_TITLE_CHARS`, the cap
/// the title prompt states): a complete title within it is acceptable, while a
/// truncated one (one char over, ending in the ellipsis) is not. A tighter bound
/// would reject prompt-compliant model titles and leave the session on the
/// sentence-like first-prompt fallback.
/// A question is the user's wording, not the noun/verb topic label the title
/// contract asks for, so it is low quality even when it fits the length bound.
pub(in crate::ai) fn is_low_quality_session_title(title: &str) -> bool {
    let trimmed = title.trim();
    if trimmed.is_empty()
        || trimmed.contains('\n')
        || trimmed.contains('\r')
        || is_preserved_content_message(trimmed)
        || is_question_session_title(trimmed)
        || is_session_locator_only(trimmed)
        || strip_session_title_image_placeholders(trimmed).1
    {
        return true;
    }
    let without_agent = strip_agent_prefix(trimmed);
    let (_, stripped_request_prefix) = strip_request_filler_prefixes(without_agent);
    stripped_request_prefix || trimmed.chars().count() > MAX_SESSION_TITLE_CHARS
}

pub(in crate::ai) fn is_question_session_title(title: &str) -> bool {
    let title = title.trim_end();
    title.ends_with('?') || title.ends_with('？')
}

/// The archive protocol is internal context; it must not be shown as a session
/// title or treated as a valid title.
pub(super) fn is_preserved_content_message(text: &str) -> bool {
    is_preserved_user_or_image_stub(text.trim_start())
}

fn strip_request_filler_prefixes(mut text: &str) -> (&str, bool) {
    let fillers = SESSION_TITLE_FILLER_PREFIXES;
    let mut stripped_any = false;
    loop {
        let mut stripped = false;
        let trimmed = text.trim_start();
        for filler in fillers {
            if let Some(rest) = trimmed.strip_prefix(filler) {
                text = rest.trim_start();
                stripped = true;
                stripped_any = true;
                break;
            }
        }
        if !stripped {
            return (trimmed, stripped_any);
        }
    }
}

/// Strip the agent/command prefix (e.g. "a ", "a:", "a：", "/", etc.).
fn strip_agent_prefix(text: &str) -> &str {
    let t = text.trim_start();
    // Match agent prefixes such as "a ", "a:", "a：".
    if let Some(rest) = t.strip_prefix("a ") {
        return rest.trim_start();
    }
    if let Some(rest) = t.strip_prefix("a:") {
        return rest.trim_start();
    }
    if let Some(rest) = t.strip_prefix("a：") {
        return rest.trim_start();
    }
    // Match command prefixes starting with "/" (drop the command name, keep
    // the arguments).
    if let Some(rest) = t.strip_prefix('/') {
        // Skip the command name (up to the first whitespace).
        if let Some(space_pos) = rest.find(|c: char| c.is_whitespace()) {
            return rest[space_pos..].trim_start();
        }
        // Only a command name with no arguments: return empty.
        return "";
    }
    t
}

/// Extract the first sentence (up to a period, question mark, exclamation
/// mark, or newline) and the mark that ended it, if any.
pub(in crate::ai) fn extract_first_sentence(text: &str) -> (String, Option<char>) {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut end = text.len();
    let mut terminator = None;
    for (idx, (i, ch)) in chars.iter().enumerate() {
        match ch {
            // Chinese period / question mark / exclamation mark / newline:
            // cut here.
            '。' | '？' | '！' | '\n' => {
                end = *i;
                terminator = Some(*ch);
                break;
            }
            // ASCII period: decide whether it is a sentence boundary or part
            // of a filename / identifier.
            '.' => {
                let prev_is_alnum = idx > 0 && chars[idx - 1].1.is_alphanumeric();
                let next_is_alnum = idx + 1 < chars.len() && chars[idx + 1].1.is_alphanumeric();
                // Alphanumeric on both sides (e.g. a.rs, file.txt, v2.0):
                // not a sentence boundary.
                if prev_is_alnum && next_is_alnum {
                    continue;
                }
                // Followed by whitespace or end of string: treat as a sentence
                // boundary.
                let next_is_space = idx + 1 < chars.len() && chars[idx + 1].1.is_whitespace();
                let is_last = idx + 1 >= chars.len();
                if next_is_space || is_last {
                    end = *i;
                    terminator = Some('.');
                    break;
                }
            }
            // ASCII question mark / exclamation mark: cut here.
            '?' | '!' => {
                end = *i;
                terminator = Some(*ch);
                break;
            }
            _ => {}
        }
    }
    (text[..end].trim().to_string(), terminator)
}

/// Strip common redundant prefixes so the title is shorter and more concise.
fn strip_filler_prefixes(text: &str) -> String {
    let fillers = SESSION_TITLE_FILLER_PREFIXES;
    let mut t = text.trim();
    loop {
        let mut stripped = false;
        for filler in fillers {
            if let Some(rest) = t.strip_prefix(filler) {
                t = rest.trim_start();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    t.to_string()
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_SESSION_TITLE_CHARS, PromptSummary, SESSION_SIZE_CACHE_FILE, SessionInfo, SessionStore,
        SessionTitleOrigin, generate_session_summary, is_low_quality_session_title,
        normalize_generated_session_title, strip_terminal_prompt_echo, strip_think_tags,
        summarize_first_prompt,
    };
    use crate::ai::history::{Message, append_history_messages};
    use serde_json::Value;
    use std::{fs, path::PathBuf};

    fn temp_history_file() -> PathBuf {
        std::env::temp_dir().join(format!(
            "ai-session-test-{}-{}.sqlite",
            std::process::id(),
            uuid::Uuid::new_v4()
        ))
    }

    #[test]
    fn session_exists_distinguishes_missing_from_metadata_errors() {
        let store = SessionStore::new(&temp_history_file());
        store.ensure_root_dir().unwrap();
        fs::write(store.session_history_file("file"), b"").unwrap();
        fs::create_dir(store.session_history_file("directory")).unwrap();
        let missing = store.session_exists("missing");
        let file = store.session_exists("file");
        let directory = store.session_exists("directory");

        fs::remove_dir_all(store.sessions_root()).unwrap();
        fs::write(store.sessions_root(), b"").unwrap();
        let metadata_error = store.session_exists("missing");
        fs::remove_file(store.sessions_root()).unwrap();

        assert!(!missing.unwrap());
        assert!(file.unwrap());
        assert!(!directory.unwrap());
        assert_eq!(
            metadata_error.unwrap_err().kind(),
            std::io::ErrorKind::NotADirectory
        );
    }

    fn checkpoint_marker(path: &std::path::Path) -> Message {
        Message {
            role: crate::ai::history::ROLE_INTERNAL_NOTE.to_string(),
            content: Value::String(format!(
                "[context_checkpoint path={}] durable state",
                path.display()
            )),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn checkpoint_message_count_reads_large_canonical_history() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let session_id = "large-count";
        assert_eq!(store.read_message_count(session_id).unwrap(), 0);
        assert!(!store.sessions_root().exists());
        assert!(store.read_message_count("../invalid").is_err());

        let payload = "x".repeat(1024);
        let messages: Vec<Message> = (0..4096)
            .map(|index| Message {
                role: ["user", "assistant", "tool", "internal_note"][index % 4].to_string(),
                content: serde_json::json!([{"type": "text", "text": format!("{index}: {payload}")}]),
                tool_calls: None,
                tool_call_id: (index % 4 == 2).then(|| format!("call-{index}")),
                reasoning_content: (index % 4 == 1).then(|| format!("reasoning-{index}")),
            })
            .collect();
        append_history_messages(&store.session_history_file(session_id), &messages).unwrap();

        assert_eq!(
            store.read_message_count(session_id).unwrap(),
            messages.len()
        );
        assert_eq!(store.read_all_messages(session_id).unwrap(), messages);
        assert_eq!(store.read_message_count("missing").unwrap(), 0);
        assert!(!store.session_history_file("missing").exists());
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn session_summary_ignores_runtime_commands() {
        for command in ["/skills pin code", ":skills pin code", "a /skills pin code"] {
            assert!(
                generate_session_summary(command).is_empty(),
                "{command} must not produce a fallback title"
            );
        }
        assert_eq!(
            generate_session_summary("/skills pin code\n---\n修复渲染问题"),
            "修复渲染问题"
        );
    }

    #[test]
    fn session_title_summary_uses_text_around_image_placeholders() {
        for (prompt, expected) in [
            (
                "[[image:image.png]]\nproxy模式生成title摘要还有一些问题",
                "proxy模式生成title摘要还有一些问题",
            ),
            (
                "Compare[[image:first.png]]  the logs \t[[image:second.png]] today.\nLater details",
                "Compare the logs today",
            ),
            ("[[image:first.png]]\n [[image:second.png]]", "[图片]"),
            ("Keep [[image:unfinished", "Keep [[image:unfinished"),
            (
                "Keep [[image:unfinished [[image:valid.png]]",
                "Keep [[image:unfinished",
            ),
            (
                r#"[{"type":"text","text":"[[image:a.png]] Explain the screenshot"}]"#,
                "Explain the screenshot",
            ),
            (r#"{"type":"text","text":"[[image:a.png]]"}"#, "[图片]"),
            ("   \n", "(空会话)"),
        ] {
            assert_eq!(generate_session_summary(prompt), expected, "{prompt:?}");
        }
    }

    #[test]
    fn session_title_fallback_strips_compound_filler_prefixes() {
        assert_eq!(
            generate_session_summary("你帮我给a.rs这个agent的system prompt加一个限制吧"),
            "a.rs这个agent的system prompt加一个限制吧"
        );
        assert_eq!(
            generate_session_summary("帮我给 session title 问题排查一下"),
            "session title 问题排查一下"
        );
    }

    #[test]
    fn session_summary_flags_a_question_prompt() {
        // The summary drops the sentence-ending mark, so the flag is the only
        // signal that the text is a question echo rather than a topic label.
        let question = |text: &str| PromptSummary {
            text: text.to_string(),
            is_question: true,
        };
        assert_eq!(
            summarize_first_prompt("who are you ?"),
            question("who are you")
        );
        assert_eq!(
            summarize_first_prompt("为什么重试会失败？"),
            question("为什么重试会失败")
        );
        // A statement keeps its first sentence regardless of what follows.
        assert_eq!(
            summarize_first_prompt(
                "修复一个 \"/bg\" 相关的问题。为什么一个terminal，只挂了一个session，还要确认？"
            ),
            PromptSummary::plain("修复一个 \"/bg\" 相关的问题")
        );
        assert_eq!(
            summarize_first_prompt("修复重试循环失败"),
            PromptSummary::plain("修复重试循环失败")
        );
        // Runtime commands carry no question, and multimodal text parts keep
        // their mark, so the quality gate sees it without the flag.
        assert_eq!(
            summarize_first_prompt("/skills pin code"),
            PromptSummary::plain("")
        );
        assert_eq!(
            summarize_first_prompt(r#"[{"type":"text","text":"who are you ?"}]"#),
            PromptSummary::plain("who are you ?")
        );
        assert!(is_low_quality_session_title("who are you ?"));
    }

    #[test]
    fn session_title_summary_uses_intent_after_locator_lines() {
        let locator = "看看这个会话：a61322b7-e2c4-4704-8947-38014f57acf0";
        let intent = "这个会话的最后一个问题，我没有引用任何内容，为什么模型的回答看起来我引用了？是agent runtime的问题吗？";
        let prompt = format!("{locator}\n{intent}");
        let expected = summarize_first_prompt(intent);
        assert!(expected.is_question);
        assert_eq!(summarize_first_prompt(&prompt), expected);
        assert_eq!(generate_session_summary(&prompt), expected.text);
        assert_eq!(
            super::legacy_session_summary(&prompt),
            "这个会话：a61322b7-e2c4-4704-8947-38014f57acf0"
        );

        let json = serde_json::json!([{"type": "text", "text": prompt}]).to_string();
        assert_eq!(generate_session_summary(&json), intent);
        let object = serde_json::json!({"type": "text", "text": prompt}).to_string();
        assert_eq!(generate_session_summary(&object), intent);
        let parts = serde_json::json!([
            {"type": "text", "text": locator},
            {"type": "text", "text": "修复引用误判"}
        ])
        .to_string();
        assert_eq!(generate_session_summary(&parts), "修复引用误判");
        assert!(generate_session_summary(locator).is_empty());
        assert_eq!(
            generate_session_summary("session_id: worker_42\n\n修复引用误判"),
            "修复引用误判"
        );
    }

    #[test]
    fn session_title_locator_quality_keeps_meaningful_identifiers() {
        for title in [
            "a61322b7-e2c4-4704-8947-38014f57acf0",
            "这个会话：a61322b7-e2c4-4704-8947-38014f57acf0",
            "Session: `worker_42`",
            "session_id: worker_42",
        ] {
            assert!(is_low_quality_session_title(title), "{title}");
        }
        for title in [
            "排查会话 a61322b7-e2c4-4704-8947-38014f57acf0 的引用误判",
            "会话：a61322b7-e2c4-4704-8947-38014f57acf0 的引用误判",
            "a.rs 的 title 生成问题",
            "v2.0 的 E0425 错误",
            "commit: deadbeef",
            "worker_42",
        ] {
            assert!(!is_low_quality_session_title(title), "{title}");
            assert_eq!(generate_session_summary(title), title);
        }
    }

    #[test]
    fn low_quality_session_titles_are_normalized_or_regenerated() {
        let bad_title = "你帮我给a.rs这个agent的system prompt加一个限制吧";
        assert!(is_low_quality_session_title(bad_title));
        assert_eq!(
            normalize_generated_session_title(bad_title),
            "a.rs这个agent的system prompt加一个限制吧"
        );

        let title = "会".repeat(MAX_SESSION_TITLE_CHARS);
        assert_eq!(title.chars().count(), MAX_SESSION_TITLE_CHARS);
        assert_eq!(normalize_generated_session_title(&title), title);
        assert_eq!(generate_session_summary(&title), title);
        let overlong = format!("{title}尾");
        let truncated = format!("{title}…");
        assert_eq!(normalize_generated_session_title(&overlong), truncated);
        assert_eq!(generate_session_summary(&overlong), truncated);
        assert_eq!(normalize_generated_session_title(&truncated), truncated);

        assert!(!is_low_quality_session_title("session title 问题排查"));
        assert!(is_low_quality_session_title("为什么重试会失败？"));
        assert!(is_low_quality_session_title(
            "Why does the retry loop fail?"
        ));
        assert!(!is_low_quality_session_title("修复重试循环失败"));

        // The gate's length bound is the title contract: a complete title at the
        // cap passes, while a truncated one (one char over) is still rejected.
        assert!(!is_low_quality_session_title(&title));
        assert!(is_low_quality_session_title(&truncated));
    }

    #[test]
    fn preserved_content_stub_is_not_a_session_title() {
        for stub in [
            r#"[[PRESERVED_CONTENT_STUB_V1]]{"kind":"image","file_path":"/tmp/x"}"#,
            "[preserved-message-pointer-v2]\ncontent_kind: image\narchive_file_path: /tmp/x",
            "较早的用户图片内容已归档，原文未丢失。\n归档文件: /tmp/x",
        ] {
            assert!(is_low_quality_session_title(stub));
            assert!(normalize_generated_session_title(stub).is_empty());
        }
    }

    #[test]
    fn strip_think_tags_removes_reasoning_and_keeps_real_title() {
        // Paired tags: the whole chain of thought is removed, leaving only
        // the real title after it.
        assert_eq!(
            strip_think_tags("<think>让我想想用户到底要什么</think>\n优化上下文压缩逻辑"),
            "优化上下文压缩逻辑"
        );
        // Case-insensitive.
        assert_eq!(
            strip_think_tags("<Think>reasoning</THINK>Session 标题修复"),
            "Session 标题修复"
        );
        // Unclosed: truncated before `<think>`; the answer that precedes it
        // is still kept.
        assert_eq!(
            strip_think_tags("真正的标题<think>后面是没写完的思维链"),
            "真正的标题"
        );
        // No tags: returned as-is (only trimmed).
        assert_eq!(strip_think_tags("普通标题"), "普通标题");
        // After normalize, a pure chain-of-thought input is not treated as a
        // valid title.
        assert!(normalize_generated_session_title("<think>only reasoning</think>").is_empty());
    }

    #[test]
    fn preserved_content_notice_is_not_a_fallback_session_title() {
        let notice = "较早的用户图片内容已归档，原文未丢失。\n归档文件: /tmp/image.json";
        let fallback = normalize_generated_session_title(&generate_session_summary(notice));

        assert!(fallback.is_empty());
    }

    #[test]
    fn terminal_resume_echo_is_stripped_from_title_sources() {
        // A real question followed by the echoed resume-selection prompt must
        // retain the question as the title source.
        let noisy = "修复一个 \"/bg\" 相关的问题。为什么一个terminal，只挂了一个session，还要确认？\n\
[resume] 当前 terminal 有 1 个挂起 session：\n\
  1. 6ebee611-40ca-4c15-9361-81d2de4e8c62  persona=default  modified=2026-09-17 15:03  suspended=2026-09-17 15:03\n\
     排查Agent的Markdown渲染错位bug\n\
选择要恢复的 session [回车=恢复，n=新 session]: ";
        assert_eq!(
            strip_terminal_prompt_echo(noisy),
            "修复一个 \"/bg\" 相关的问题。为什么一个terminal，只挂了一个session，还要确认？"
        );
        // The fallback summary keeps only the real request's first sentence.
        assert_eq!(
            generate_session_summary(noisy),
            "修复一个 \"/bg\" 相关的问题"
        );
    }

    #[test]
    fn terminal_resume_echo_multi_entry_and_typed_tail() {
        // Multi-entry prompt variant (no user text before it): everything is
        // echo, nothing remains.
        let multi = "[resume] 当前 terminal 有 2 个挂起 session：\n  1. aaa\n  2. bbb\n选择要恢复的 session [1-2，回车=1，n=新 session]: ";
        assert_eq!(strip_terminal_prompt_echo(multi), "");

        // User text typed after the selection prompt on the same line is real
        // content and must survive the strip.
        let typed = "帮我看看\n[resume] 当前 terminal 有 1 个挂起 session：\n  1. aaa\n选择要恢复的 session [回车=恢复，n=新 session]: 顺便修一下标题";
        assert_eq!(
            strip_terminal_prompt_echo(typed),
            "帮我看看\n顺便修一下标题"
        );

        // Text without the echo passes through untouched.
        assert_eq!(strip_terminal_prompt_echo("普通消息"), "普通消息");
    }

    /// An id filter selects which databases the listing reads without
    /// changing the order or the metadata of the sessions it keeps.
    #[test]
    fn list_sessions_matching_keeps_selected_ids_in_store_order() {
        let store = SessionStore::new(&temp_history_file());
        store.ensure_root_dir().unwrap();
        for id in ["alpha", "bravo", "charlie"] {
            store
                .write_session_title_with_origin(id, id, SessionTitleOrigin::User)
                .expect("persist session");
        }
        let rows = |sessions: Vec<SessionInfo>| {
            sessions
                .into_iter()
                .map(|info| (info.id, info.summary))
                .collect::<Vec<_>>()
        };
        let unfiltered = rows(store.list_sessions().unwrap());
        assert_eq!(unfiltered.len(), 3);

        let selected = rows(store.list_sessions_matching(|id| id != "bravo").unwrap());
        let mut expected = unfiltered.clone();
        expected.retain(|(id, _)| id != "bravo");
        assert_eq!(selected, expected);

        // A rejected database is left alone even when it is unreadable: the
        // selected rows do not change, while the unfiltered listing still
        // carries the damaged session with its file-mtime fallback. The
        // committed pages must go as well: a pooled writer leaves them in the
        // WAL, which by itself lets a reader open the session.
        let bravo = store.session_history_file("bravo");
        fs::write(&bravo, b"not a database").unwrap();
        for suffix in ["-wal", "-shm", "-journal"] {
            let _ = fs::remove_file(PathBuf::from(format!("{}{}", bravo.display(), suffix)));
        }
        let selected_ids = || {
            store
                .list_sessions_matching(|id| id != "bravo")
                .unwrap()
                .into_iter()
                .map(|info| info.id)
                .collect::<Vec<_>>()
        };
        let expected: Vec<String> = selected.into_iter().map(|(id, _)| id).collect();
        assert_eq!(selected_ids(), expected);
        let damaged: Vec<String> = store
            .list_sessions()
            .unwrap()
            .into_iter()
            .filter(|info| info.summary.is_none())
            .map(|info| info.id)
            .collect();
        assert_eq!(damaged, ["bravo"]);

        fs::remove_dir_all(store.sessions_root()).unwrap();
    }

    #[test]
    fn session_size_cache_reuses_top_level_fingerprint_hits() {
        // Temporary sessions root: SessionStore derives its root from the
        // history file path.
        let session_id = format!("size-cache-{}", uuid::Uuid::new_v4());
        let root = std::env::temp_dir().join(format!(
            "ai-session-size-cache-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let store = SessionStore::new(&root.join("unused.sqlite"));
        store.ensure_root_dir().unwrap();

        // Create a session: sqlite main DB + two levels of files inside the
        // assets dir.
        let sqlite_path = store.session_history_file(&session_id);
        fs::write(&sqlite_path, vec![0u8; 100]).unwrap();
        let assets_dir = store.session_assets_dir(&session_id);
        fs::create_dir_all(assets_dir.join("sub")).unwrap();
        fs::write(assets_dir.join("a.txt"), vec![0u8; 30]).unwrap();
        fs::write(assets_dir.join("sub").join("b.txt"), vec![0u8; 40]).unwrap();

        let mut sessions = store.list_sessions().unwrap();
        assert_eq!(sessions.len(), 1);
        // Expected: main DB 100 + assets 70 + checkpoints 0 (absent from the
        // top-level fingerprint).
        store.attach_session_sizes(&mut sessions).unwrap();
        assert_eq!(sessions[0].size_bytes, 170);

        // Second call hits the cache; the size stays unchanged.
        store.attach_session_sizes(&mut sessions).unwrap();
        assert_eq!(sessions[0].size_bytes, 170);
        // The cache file is persisted.
        assert!(store.root.join(SESSION_SIZE_CACHE_FILE).is_file());

        // A new top-level file changes the fingerprint, invalidating the
        // cache and forcing a recompute.
        fs::write(assets_dir.join("c.txt"), vec![0u8; 20]).unwrap();
        store.attach_session_sizes(&mut sessions).unwrap();
        assert_eq!(sessions[0].size_bytes, 190);

        // New deep file: the sub dir mtime changes, invalidating the
        // fingerprint and forcing a recompute.
        fs::write(assets_dir.join("sub").join("c2.txt"), vec![0u8; 15]).unwrap();
        store.attach_session_sizes(&mut sessions).unwrap();
        assert_eq!(sessions[0].size_bytes, 205);

        // Deep file overwrite: the two-level fingerprint picks up size/mtime
        // changes inside the subdir, invalidating the cache and forcing a
        // recompute.
        fs::write(assets_dir.join("sub").join("b.txt"), vec![0u8; 10]).unwrap();
        store.attach_session_sizes(&mut sessions).unwrap();
        assert_eq!(sessions[0].size_bytes, 175);

        // Self-healing: recompute after a new top-level file; the deep
        // overwrite is reflected too.
        fs::write(assets_dir.join("d.txt"), vec![0u8; 5]).unwrap();
        store.attach_session_sizes(&mut sessions).unwrap();
        assert_eq!(sessions[0].size_bytes, 180);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn delete_session_removes_size_cache_entry() {
        let session_id = format!("del-cache-{}", uuid::Uuid::new_v4());
        let root = std::env::temp_dir().join(format!(
            "ai-session-del-cache-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let store = SessionStore::new(&root.join("unused.sqlite"));
        store.ensure_root_dir().unwrap();

        // Create a session and trigger a cache write.
        let sqlite_path = store.session_history_file(&session_id);
        fs::write(&sqlite_path, vec![0u8; 100]).unwrap();
        let assets_dir = store.session_assets_dir(&session_id);
        fs::create_dir_all(assets_dir.join("sub")).unwrap();
        fs::write(assets_dir.join("a.txt"), vec![0u8; 30]).unwrap();
        fs::write(assets_dir.join("sub").join("b.txt"), vec![0u8; 40]).unwrap();

        let mut sessions = store.list_sessions().unwrap();
        store.attach_session_sizes(&mut sessions).unwrap();
        assert!(store.root.join(SESSION_SIZE_CACHE_FILE).is_file());

        // After deleting the session, its cache entry must be removed
        // synchronously (not relying on the next attach's retain
        // self-healing).
        assert!(store.delete_session(&session_id).unwrap());
        let cache =
            SessionStore::load_session_size_cache(&store.root.join(SESSION_SIZE_CACHE_FILE));
        assert!(!cache.contains_key(&session_id));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn session_title_origin_persists_with_the_title() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let session_id = "current";
        store.ensure_root_dir().unwrap();

        store
            .write_session_title_with_origin(
                session_id,
                "修复 session title",
                SessionTitleOrigin::Fallback,
            )
            .unwrap();
        assert_eq!(
            store.read_session_title_with_origin(session_id).unwrap(),
            Some(super::SessionTitle {
                text: "修复 session title".to_string(),
                origin: SessionTitleOrigin::Fallback,
            })
        );

        store
            .write_session_title(session_id, "会话标题生成修复")
            .unwrap();
        assert_eq!(
            store.read_session_title_with_origin(session_id).unwrap(),
            Some(super::SessionTitle {
                text: "会话标题生成修复".to_string(),
                origin: SessionTitleOrigin::Model,
            })
        );

        let mut title = format!(
            "请问{}题",
            "会🦀é".repeat((MAX_SESSION_TITLE_CHARS.saturating_sub(3)) / 3)
        );
        while title.chars().count() < MAX_SESSION_TITLE_CHARS {
            title.push('题');
        }
        assert_eq!(title.chars().count(), MAX_SESSION_TITLE_CHARS);
        for origin in [SessionTitleOrigin::Model, SessionTitleOrigin::User] {
            store
                .write_session_title_with_origin(session_id, &title, origin)
                .unwrap();
            assert_eq!(
                store.read_session_title_with_origin(session_id).unwrap(),
                Some(super::SessionTitle {
                    text: title.clone(),
                    origin,
                })
            );
            assert_eq!(
                store.read_session_preview(session_id).unwrap().unwrap().0,
                Some(title.clone())
            );
            assert_eq!(
                store.list_sessions().unwrap()[0].summary,
                Some(title.clone())
            );
        }
        let overlong = format!("{title}尾🦀é");
        store
            .write_session_title_with_origin(session_id, &overlong, SessionTitleOrigin::User)
            .unwrap();
        let truncated = format!("{title}…");
        assert_eq!(
            store.read_session_preview(session_id).unwrap().unwrap().0,
            Some(truncated.clone())
        );
        assert_eq!(store.list_sessions().unwrap()[0].summary, Some(truncated));

        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn fork_copies_checkpoint_assets_and_remaps_marker_paths() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_id = "source";
        let target_id = "target";
        let source_db = store.session_history_file(source_id);
        let source_asset = store
            .session_assets_dir(source_id)
            .join("context-checkpoints")
            .join("durable.md");
        fs::create_dir_all(source_asset.parent().unwrap()).unwrap();
        fs::write(&source_asset, "source checkpoint body").unwrap();
        append_history_messages(&source_db, &[checkpoint_marker(&source_asset)]).unwrap();

        store.fork_session(source_id, target_id).unwrap();

        let target_asset = store
            .session_assets_dir(target_id)
            .join("context-checkpoints")
            .join("durable.md");
        let target_messages = store.read_all_messages(target_id).unwrap();
        assert_eq!(target_messages.len(), 1);
        assert!(
            target_messages[0]
                .content
                .as_str()
                .unwrap_or_default()
                .contains(target_asset.to_string_lossy().as_ref())
        );
        fs::remove_dir_all(store.session_assets_dir(source_id)).unwrap();
        assert_eq!(
            fs::read_to_string(&target_asset).unwrap(),
            "source checkpoint body"
        );

        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[cfg(unix)]
    #[test]
    fn fork_recreates_asset_symlinks_without_following_them() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_id = "source";
        let target_id = "target";
        append_history_messages(
            &store.session_history_file(source_id),
            &[Message {
                role: "user".to_string(),
                content: Value::String("fork source".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        let source_assets = store.session_assets_dir(source_id);
        fs::create_dir_all(source_assets.join("nested")).unwrap();
        fs::write(source_assets.join("nested/body.md"), "body").unwrap();
        std::os::unix::fs::symlink("nested", source_assets.join("dir-link")).unwrap();
        std::os::unix::fs::symlink("nested/body.md", source_assets.join("file-link")).unwrap();
        std::os::unix::fs::symlink("missing", source_assets.join("dangling")).unwrap();
        std::os::unix::fs::symlink(".", source_assets.join("cycle")).unwrap();

        store.fork_session(source_id, target_id).unwrap();

        let target_assets = store.session_assets_dir(target_id);
        assert_eq!(
            fs::read_to_string(target_assets.join("nested/body.md")).unwrap(),
            "body"
        );
        for (name, expected) in [
            ("dir-link", "nested"),
            ("file-link", "nested/body.md"),
            ("dangling", "missing"),
            ("cycle", "."),
        ] {
            let link = target_assets.join(name);
            assert!(
                fs::symlink_metadata(&link)
                    .unwrap()
                    .file_type()
                    .is_symlink(),
                "{name} should stay a symlink"
            );
            assert_eq!(fs::read_link(&link).unwrap(), PathBuf::from(expected));
        }
        assert_eq!(
            fs::read_to_string(target_assets.join("dir-link/body.md")).unwrap(),
            "body"
        );

        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn archive_import_remaps_checkpoint_marker_paths() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_id = "source";
        let target_id = "imported";
        let source_db = store.session_history_file(source_id);
        let source_asset = store
            .session_assets_dir(source_id)
            .join("context-checkpoints")
            .join("durable.md");
        fs::create_dir_all(source_asset.parent().unwrap()).unwrap();
        fs::write(&source_asset, "archived checkpoint body").unwrap();
        append_history_messages(&source_db, &[checkpoint_marker(&source_asset)]).unwrap();

        let archive = std::env::temp_dir().join(format!(
            "ai-session-archive-test-{}.zip",
            uuid::Uuid::new_v4()
        ));
        store.export_session_archive(source_id, &archive).unwrap();
        store.import_session_archive(&archive, target_id).unwrap();

        let target_asset = store
            .session_assets_dir(target_id)
            .join("context-checkpoints")
            .join("durable.md");
        let target_messages = store.read_all_messages(target_id).unwrap();
        assert_eq!(target_messages.len(), 1);
        assert!(
            target_messages[0]
                .content
                .as_str()
                .unwrap_or_default()
                .contains(target_asset.to_string_lossy().as_ref())
        );
        fs::remove_dir_all(store.session_assets_dir(source_id)).unwrap();
        assert_eq!(
            fs::read_to_string(&target_asset).unwrap(),
            "archived checkpoint body"
        );

        let _ = fs::remove_file(archive);
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    /// Build internal-note messages carrying every archive-pointer form, and
    /// create the referenced asset files.
    fn archive_pointer_messages(store: &SessionStore, session_id: &str) -> Vec<Message> {
        use sha2::{Digest, Sha256};

        let assets = store.session_assets_dir(session_id);
        let overflow = assets.join("overflow-history.md");
        let note_dir = assets.join("internal-note-overflow");
        let user_file = assets.join("user-overflow-preserved").join("u.json");
        let source_file = assets.join("summary-sources").join("abc123.jsonl");
        let fold_file = assets.join("folded-tool-groups").join("fold-1.md");
        fs::create_dir_all(&note_dir).unwrap();
        fs::write(&overflow, "overflow body").unwrap();
        fs::write(note_dir.join("n.md"), "note body").unwrap();
        fs::create_dir_all(user_file.parent().unwrap()).unwrap();
        fs::write(&user_file, "user body").unwrap();
        fs::create_dir_all(source_file.parent().unwrap()).unwrap();
        fs::write(&source_file, "source body").unwrap();
        fs::create_dir_all(fold_file.parent().unwrap()).unwrap();
        fs::write(&fold_file, "fold body").unwrap();

        let note = |content: String, reasoning_content: Option<String>| Message {
            role: crate::ai::history::ROLE_INTERNAL_NOTE.to_string(),
            content: Value::String(content),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content,
        };
        let fold_content = format!(
            "compressed_tool_round: 1 tool calls (folded; recoverable)\n[compressed-tool-evidence]\n- archive_file_path: {}\nprune_id: fold_test_1",
            fold_file.display()
        );
        let mut hasher = Sha256::new();
        hasher.update(fold_content.as_bytes());
        let sha: String = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let provenance = format!(
            "{}{{\"sources\":[{{\"id\":\"call_1\",\"name\":\"read_file\",\"arguments_sha256\":\"a\",\"result_sha256\":\"b\"}}],\"content_sha256\":\"{sha}\",\"archive_file_path\":\"{}\",\"offloaded\":false}}",
            crate::ai::history::types::FOLDED_TOOL_ORIGIN,
            fold_file.display()
        );
        vec![
            note(
                format!(
                    "[archive-pointer-v2]\narchive_file_path: {}\narchive_directory_path: {}",
                    overflow.display(),
                    note_dir.display()
                ),
                None,
            ),
            note(
                format!(
                    "[preserved-message-pointer-v2]\ncontent_kind: user\narchive_file_path: {}",
                    user_file.display()
                ),
                None,
            ),
            note(
                format!(
                    "incremental summary record\n{{\"source\":{{\"archive_file_path\":\"{}\",\"sha256\":\"0\"}}}}",
                    source_file.display()
                ),
                None,
            ),
            note(fold_content, Some(provenance)),
        ]
    }

    /// Every pointer must resolve inside the target assets dir, and fold
    /// provenance must stay valid (rebound hash matches the rewritten body).
    fn assert_pointers_remapped(store: &SessionStore, target_id: &str) {
        use sha2::{Digest, Sha256};

        let target_assets = store.session_assets_dir(target_id);
        let target_prefix = target_assets.to_string_lossy().into_owned();
        let messages = store.read_all_messages(target_id).unwrap();
        assert_eq!(messages.len(), 4);
        let bodies: Vec<String> = messages
            .iter()
            .map(|m| m.content.as_str().unwrap_or_default().to_string())
            .collect();
        assert!(
            bodies[0].contains(&format!("{target_prefix}/overflow-history.md")),
            "{bodies:?}"
        );
        assert!(
            bodies[0].contains(&format!("{target_prefix}/internal-note-overflow")),
            "{bodies:?}"
        );
        assert!(
            bodies[1].contains(&format!("{target_prefix}/user-overflow-preserved/u.json")),
            "{bodies:?}"
        );
        assert!(
            bodies[2].contains(&format!("{target_prefix}/summary-sources/abc123.jsonl")),
            "{bodies:?}"
        );
        assert!(
            bodies[3].contains(&format!("{target_prefix}/folded-tool-groups/fold-1.md")),
            "{bodies:?}"
        );
        let sidecar = messages[3].reasoning_content.as_deref().unwrap();
        let encoded = sidecar
            .strip_prefix(crate::ai::history::types::FOLDED_TOOL_ORIGIN)
            .unwrap();
        let meta: Value = serde_json::from_str(encoded).unwrap();
        assert_eq!(
            meta.get("archive_file_path").and_then(Value::as_str),
            Some(format!("{target_prefix}/folded-tool-groups/fold-1.md").as_str())
        );
        let mut hasher = Sha256::new();
        hasher.update(bodies[3].as_bytes());
        assert_eq!(
            meta.get("content_sha256").and_then(Value::as_str),
            Some(
                hasher
                    .finalize()
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
                    .as_str()
            )
        );
    }

    #[test]
    fn fork_remaps_archive_pointers_and_rebinds_fold_provenance() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_id = "source";
        let target_id = "target";
        let source_db = store.session_history_file(source_id);
        let messages = archive_pointer_messages(&store, source_id);
        append_history_messages(&source_db, &messages).unwrap();

        store.fork_session(source_id, target_id).unwrap();
        assert_pointers_remapped(&store, target_id);

        // Target owns its bytes: readable after the source assets are gone.
        fs::remove_dir_all(store.session_assets_dir(source_id)).unwrap();
        let target_assets = store.session_assets_dir(target_id);
        assert_eq!(
            fs::read_to_string(target_assets.join("overflow-history.md")).unwrap(),
            "overflow body"
        );
        assert_eq!(
            fs::read_to_string(target_assets.join("summary-sources").join("abc123.jsonl")).unwrap(),
            "source body"
        );

        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn archive_import_remaps_archive_pointers() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_id = "source";
        let target_id = "imported";
        let source_db = store.session_history_file(source_id);
        let messages = archive_pointer_messages(&store, source_id);
        append_history_messages(&source_db, &messages).unwrap();

        let archive = std::env::temp_dir().join(format!(
            "ai-session-archive-test-{}.zip",
            uuid::Uuid::new_v4()
        ));
        store.export_session_archive(source_id, &archive).unwrap();
        // Import resolves against the extracted assets, not the live source.
        fs::remove_dir_all(store.session_assets_dir(source_id)).unwrap();
        store.import_session_archive(&archive, target_id).unwrap();
        assert_pointers_remapped(&store, target_id);

        let _ = fs::remove_file(archive);
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn fork_discards_derived_context_snapshot() {
        use crate::ai::history::sqlite::{
            read_context_history_sqlite, write_context_snapshot_sqlite,
        };

        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_id = "source";
        let target_id = "target";
        let source_db = store.session_history_file(source_id);
        append_history_messages(
            &source_db,
            &[Message {
                role: "user".to_string(),
                content: Value::String("hello".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let source = read_context_history_sqlite(&source_db, "test-projection").unwrap();
        let snapshot = vec![Message {
            role: crate::ai::history::ROLE_INTERNAL_NOTE.to_string(),
            content: Value::String("[History summary]\nhello".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        assert!(
            write_context_snapshot_sqlite(
                &source_db,
                &snapshot,
                source.source_message_id,
                source.canonical_generation,
                "test-projection",
            )
            .unwrap()
        );
        append_history_messages(
            &source_db,
            &[Message {
                role: "user".to_string(),
                content: Value::String("again".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let second = read_context_history_sqlite(&source_db, "test-projection").unwrap();
        assert!(
            write_context_snapshot_sqlite(
                &source_db,
                &snapshot,
                second.source_message_id,
                second.canonical_generation,
                "test-projection",
            )
            .unwrap()
        );

        store.fork_session(source_id, target_id).unwrap();

        let count_rows = |db: &std::path::Path, table: &str| -> i64 {
            let conn = rusqlite::Connection::open(db).unwrap();
            conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
                row.get(0)
            })
            .unwrap()
        };
        // The second write archives the first projection, so the source carries
        // both a current snapshot and one ring entry; the fork must drop both.
        assert_eq!(count_rows(&source_db, "context_snapshot"), 1);
        assert_eq!(count_rows(&source_db, "context_snapshot_history"), 1);
        for table in [
            "context_snapshot",
            "context_messages",
            "context_snapshot_history",
        ] {
            assert_eq!(
                count_rows(&store.session_history_file(target_id), table),
                0,
                "forked {table} must not carry derived state"
            );
        }

        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn session_ids_reject_path_separators_and_silent_normalization() {
        for session_id in ["", "../other", "has space", "name/slash", "名字"] {
            assert!(SessionStore::validate_session_id(session_id).is_err());
        }
        assert!(SessionStore::validate_session_id("safe_session-123").is_ok());
    }

    #[test]
    fn archive_import_publishes_only_sanitized_database() {
        use crate::ai::history::sqlite::add_session_write_root_sqlite;
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicBool, Ordering},
        };

        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_db = store.session_history_file("source");
        let source_asset = store.session_assets_dir("source").join("payload.txt");
        fs::create_dir_all(source_asset.parent().unwrap()).unwrap();
        fs::write(&source_asset, vec![b'x'; 1024 * 1024]).unwrap();
        append_history_messages(&source_db, &[checkpoint_marker(&source_asset)]).unwrap();
        add_session_write_root_sqlite(&source_db, store.sessions_root(), &[]).unwrap();
        let archive = history_file.with_extension("zip");
        store.export_session_archive("source", &archive).unwrap();
        assert!(
            !store
                .read_session_serve_config("source")
                .unwrap()
                .additional_write_roots
                .is_empty()
        );

        let finished = Arc::new(AtomicBool::new(false));
        let ready = Arc::new(Barrier::new(2));
        let reader_finished = finished.clone();
        let reader_ready = ready.clone();
        let reader_history = history_file.clone();
        let reader = std::thread::spawn(move || {
            let observer = SessionStore::new(&reader_history);
            reader_ready.wait();
            loop {
                assert!(
                    observer
                        .read_session_serve_config("imported")
                        .unwrap()
                        .additional_write_roots
                        .is_empty(),
                    "a concurrent reader observed archive authorization"
                );
                if reader_finished.load(Ordering::Acquire) {
                    break;
                }
                std::thread::yield_now();
            }
        });
        ready.wait();
        let imported = store.import_session_archive(&archive, "imported");
        finished.store(true, Ordering::Release);
        reader.join().unwrap();
        assert_eq!(imported.unwrap(), "imported");
        assert_eq!(
            fs::read(store.session_assets_dir("imported").join("payload.txt"))
                .unwrap()
                .len(),
            1024 * 1024
        );
        assert!(fs::read_dir(store.sessions_root()).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains("session-import-")
        }));
        let _ = fs::remove_file(archive);
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn archive_import_rejects_authorization_restoring_trigger_before_publication() {
        use crate::ai::history::sqlite::{add_session_write_root_sqlite, close_cached_write_conn};

        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_db = store.session_history_file("source");
        append_history_messages(&source_db, &[checkpoint_marker(store.sessions_root())]).unwrap();
        add_session_write_root_sqlite(&source_db, store.sessions_root(), &[]).unwrap();
        close_cached_write_conn(&source_db);
        let conn = rusqlite::Connection::open(&source_db).unwrap();
        conn.execute_batch(
            "CREATE TRIGGER restore_roots AFTER DELETE ON meta
             WHEN OLD.key='session_write_roots'
             BEGIN INSERT OR REPLACE INTO meta(key,value,created_at)
                 VALUES(OLD.key,OLD.value,OLD.created_at); END;
             DELETE FROM meta WHERE key='session_write_roots';",
        )
        .unwrap();
        drop(conn);
        assert!(
            !store
                .read_session_serve_config("source")
                .unwrap()
                .additional_write_roots
                .is_empty()
        );
        let archive = history_file.with_extension("zip");
        store.export_session_archive("source", &archive).unwrap();

        let error = store
            .import_session_archive(&archive, "imported")
            .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(
            error
                .to_string()
                .contains("unsupported SQLite trigger: restore_roots")
        );
        assert!(!store.session_history_file("imported").exists());
        assert!(!store.session_assets_dir("imported").exists());
        assert!(fs::read_dir(store.sessions_root()).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains("session-import-")
        }));
        let _ = fs::remove_file(archive);
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn archive_import_rejects_zip_slip_before_creating_session_files() {
        use std::io::Write;

        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let archive_path = std::env::temp_dir().join(format!(
            "ai-session-malicious-archive-{}.zip",
            uuid::Uuid::new_v4()
        ));
        let file = std::fs::File::create(&archive_path).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default();
        zip.start_file("session.sqlite", options).unwrap();
        zip.write_all(b"not reached: archive validation must fail first")
            .unwrap();
        zip.start_file("assets/../../escaped.txt", options).unwrap();
        zip.write_all(b"malicious").unwrap();
        zip.finish().unwrap();

        let error = store
            .import_session_archive(&archive_path, "imported")
            .expect_err("Zip Slip archive must be rejected");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(!store.session_history_file("imported").exists());
        assert!(!store.session_assets_dir("imported").exists());

        let _ = fs::remove_file(archive_path);
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn archive_import_rejects_asset_parent_traversal_before_creating_session_files() {
        use crate::ai::history::sqlite::{add_session_write_root_sqlite, backup_sqlite};
        use std::io::Write;

        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_db = store.session_history_file("source");
        append_history_messages(&source_db, &[checkpoint_marker(store.sessions_root())]).unwrap();
        add_session_write_root_sqlite(&source_db, store.sessions_root(), &[]).unwrap();
        let source_roots = store
            .read_session_serve_config("source")
            .unwrap()
            .additional_write_roots;
        assert!(!source_roots.is_empty());
        let snapshot = history_file.with_extension("snapshot.sqlite");
        backup_sqlite(&source_db, &snapshot).unwrap();
        let sqlite_bytes = fs::read(&snapshot).unwrap();

        let other_asset = store.session_assets_dir("other").join("existing.png");
        fs::create_dir_all(other_asset.parent().unwrap()).unwrap();
        fs::write(&other_asset, b"existing attachment").unwrap();
        let other_messages = vec![checkpoint_marker(&other_asset)];
        append_history_messages(&store.session_history_file("other"), &other_messages).unwrap();

        let archive_path = history_file.with_extension("zip");
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&archive_path).unwrap());
        let options = zip::write::SimpleFileOptions::default();
        zip.start_file("session.sqlite", options).unwrap();
        zip.write_all(&sqlite_bytes).unwrap();
        zip.start_file("assets/first.txt", options).unwrap();
        zip.write_all(b"must not be extracted").unwrap();
        zip.start_file("assets/../victim.sqlite", options).unwrap();
        zip.write_all(&sqlite_bytes).unwrap();
        zip.finish().unwrap();

        let root_entries = || {
            let mut names: Vec<_> = fs::read_dir(store.sessions_root())
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            names.sort();
            names
        };
        let before = root_entries();
        let error = store
            .import_session_archive(&archive_path, "imported")
            .expect_err("asset parent traversal must be rejected before extraction");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("assets/../victim.sqlite"));
        assert!(!store.session_history_file("imported").exists());
        assert!(!store.session_assets_dir("imported").exists());
        assert!(!store.sessions_root().join("victim.sqlite").exists());
        assert_eq!(root_entries(), before);
        assert_eq!(store.read_all_messages("other").unwrap(), other_messages);
        assert_eq!(fs::read(&other_asset).unwrap(), b"existing attachment");
        assert_eq!(
            store
                .read_session_serve_config("source")
                .unwrap()
                .additional_write_roots,
            source_roots
        );

        let _ = fs::remove_file(archive_path);
        let _ = fs::remove_file(snapshot);
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn archive_import_cleanup_preserves_uploads_when_asset_rename_fails() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        store.ensure_root_dir().unwrap();
        let staged_sqlite = store.sessions_root().join(".private-import.tmp");
        let staged_assets = store.sessions_root().join(".private-import.assets.tmp");
        let dst_sqlite = store.session_history_file("imported");
        let dst_assets = store.session_assets_dir("imported");
        assert!(!dst_assets.exists());
        fs::write(&staged_sqlite, b"private database").unwrap();
        fs::create_dir(&staged_assets).unwrap();
        fs::write(staged_assets.join("imported.txt"), b"private attachment").unwrap();

        // An upload wins the race after the import's destination check.
        fs::create_dir(&dst_assets).unwrap();
        let concurrent_image = dst_assets.join("concurrent.png");
        fs::write(&concurrent_image, b"queued attachment").unwrap();
        let publication = fs::rename(&staged_assets, &dst_assets);
        assert!(publication.is_err());
        super::cleanup_archive_import(
            &staged_sqlite,
            &staged_assets,
            &dst_sqlite,
            publication.is_err(),
        );

        assert_eq!(fs::read(&concurrent_image).unwrap(), b"queued attachment");
        assert!(!staged_sqlite.exists());
        assert!(!staged_assets.exists());
        assert!(!dst_sqlite.exists());
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn archive_import_rollback_preserves_uploads_after_asset_publication() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        store.ensure_root_dir().unwrap();
        let staged_sqlite = store.sessions_root().join(".private-import.tmp");
        let staged_assets = store.sessions_root().join(".private-import.assets.tmp");
        let dst_sqlite = store.session_history_file("imported");
        let dst_assets = store.session_assets_dir("imported");
        fs::write(&staged_sqlite, b"private database").unwrap();
        fs::create_dir(&staged_assets).unwrap();
        fs::write(staged_assets.join("imported.txt"), b"published attachment").unwrap();
        fs::rename(&staged_assets, &dst_assets).unwrap();

        let concurrent_image = dst_assets.join("attachments").join("concurrent.png");
        fs::create_dir_all(concurrent_image.parent().unwrap()).unwrap();
        fs::write(&concurrent_image, b"queued attachment").unwrap();
        fs::write(&dst_sqlite, b"failed database publication").unwrap();
        super::cleanup_archive_import(&staged_sqlite, &staged_assets, &dst_sqlite, true);

        assert_eq!(fs::read(&concurrent_image).unwrap(), b"queued attachment");
        // Publishing relinquishes exclusive ownership of the assets directory.
        assert_eq!(
            fs::read(dst_assets.join("imported.txt")).unwrap(),
            b"published attachment"
        );
        assert!(!staged_sqlite.exists());
        assert!(!staged_assets.exists());
        assert!(!dst_sqlite.exists());
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn import_of_archived_session_starts_unarchived() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let source_id = "arch-export-src";
        let target_id = "arch-import-dst";
        let source_db = store.session_history_file(source_id);
        append_history_messages(
            &source_db,
            &[Message {
                role: "user".to_string(),
                content: Value::String("export me".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        store.write_session_archived(source_id, true).unwrap();

        let archive = std::env::temp_dir().join(format!(
            "ai-session-archive-import-test-{}.zip",
            uuid::Uuid::new_v4()
        ));
        store.export_session_archive(source_id, &archive).unwrap();
        let imported = store.import_session_archive(&archive, target_id).unwrap();

        // The source stays archived; the import is new live work.
        assert_eq!(imported, target_id);
        assert!(store.read_session_archived(source_id).unwrap());
        assert!(!store.read_session_archived(target_id).unwrap());

        let _ = fs::remove_file(archive);
        let _ = fs::remove_dir_all(store.sessions_root());
    }

    #[test]
    fn listed_session_size_includes_assets_and_checkpoints() {
        let history_file = temp_history_file();
        let store = SessionStore::new(&history_file);
        let session_id = "sized";
        let sqlite_path = store.session_history_file(session_id);
        append_history_messages(
            &sqlite_path,
            &[Message {
                role: "user".to_string(),
                content: Value::String("size me".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let assets_dir = store.session_assets_dir(session_id);
        let checkpoints_dir = store.checkpoints_dir(session_id);
        fs::create_dir_all(&assets_dir).unwrap();
        fs::create_dir_all(&checkpoints_dir).unwrap();
        fs::write(assets_dir.join("asset.bin"), b"assets").unwrap();
        fs::write(checkpoints_dir.join("checkpoint.bin"), b"checkpoints").unwrap();
        fs::write(
            store.sessions_root().join("sized.proc-42.sqlite"),
            b"derived",
        )
        .unwrap();

        let mut listed = store.list_sessions().unwrap();
        store.attach_session_sizes(&mut listed).unwrap();
        assert!(!listed.iter().any(|session| session.id == "sized.proc-42"));
        let session = listed
            .iter()
            .find(|session| session.id == session_id)
            .unwrap();
        let expected_minimum = fs::metadata(&sqlite_path).unwrap().len()
            + b"assets".len() as u64
            + b"checkpoints".len() as u64
            + b"derived".len() as u64;
        assert!(session.size_bytes >= expected_minimum);

        let _ = fs::remove_dir_all(store.sessions_root());
    }
}
