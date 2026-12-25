use std::fs;
use std::path::{Path, PathBuf};

use crate::ai::driver::runtime_ctx;
use crate::ai::errors::AiError;
use crate::ai::history::compress::SESSION_ASSET_ALIAS_DIRS;
use crate::ai::path_utils::normalize_lexical;
use crate::ai::tools::storage::temp_registry;
use crate::ai::types::App;
use aios_kernel::local::{FILE_CHANGED_MSG, decode_range_utf8};
use aios_kernel::primitives::{VfsError, VfsReadRange, VfsStat};

/// Targets larger than this are not fully read for the mutation-log pre-change snapshot. Reading
/// (and later diffing) a multi-hundred-MB file while holding the shared kernel lock would stall
/// every other tenant for the whole file, for little audit value; the write entry is still
/// recorded with explicit prior existence, even when the pre-write content is unavailable.
const SNAPSHOT_FULL_READ_MAX_BYTES: u64 = 16 * 1024 * 1024;

pub(crate) struct FileStore {
    /// Original path as passed by the caller (unresolved), shown in error messages so the model
    /// can map a resolved absolute path back to its own input.
    original: PathBuf,
    path: PathBuf,
}

impl FileStore {
    pub(crate) fn new(path: PathBuf) -> Self {
        let original = path.clone();
        Self {
            original,
            path: resolve_effective_path(path),
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The path as originally passed in (unresolved spelling, e.g. a relative path).
    pub(crate) fn original(&self) -> &Path {
        &self.original
    }

    pub(crate) fn validate_read_access(&self) -> Result<(), AiError> {
        // The overflow archive is the only complete post-compression snapshot on the request side and must stay readable; otherwise, to the model, it is
        // equivalent to dropping it. Historical line numbers in read_file archives are stripped by service::file before rendering to avoid
        // nested line numbers on re-read. The snapshot must still be scoped to the current session so absolute paths cannot pull
        // neighboring sessions' history into the current context.
        if let Some(reason) = blocked_overflow_read_reason(&self.path) {
            return Err(AiError::file(self.path.display().to_string(), reason));
        }
        Ok(())
    }

    pub(crate) fn validate_write_access(&self) -> Result<(), AiError> {
        self.validate_write_access_inner(false)
    }

    /// Validate a direct `write_file` target, including the OS-selected system temp directory and
    /// the classic Unix shared temp directories (`/tmp`, `/var/tmp`).
    ///
    /// Direct scratch writes may use system temp paths without widening `apply_patch` targets.
    pub(crate) fn validate_write_file_access(&self) -> Result<(), AiError> {
        self.validate_write_access_inner(true)
    }

    fn validate_write_access_inner(&self, allow_system_temp: bool) -> Result<(), AiError> {
        self.validate_read_access()?;
        if path_within_allowed_roots(&self.path)
            || (allow_system_temp
                && (path_within_system_temp_dir(&self.path)
                    || path_within_shared_temp_dir(&self.path)))
        {
            return Ok(());
        }
        // Same-session temp files: write_file(temp=true) has registered the resolved absolute path in the
        // temp registry. Even if the path is outside effective_cwd / allowed_roots / the current temp_dir
        // (e.g. a file created by a subagent in an isolated temp dir), write_file / apply_patch must still
        // be allowed to proceed rather than being blocked by the sandbox. This is the most authoritative check for a "same-session temp file".
        if temp_registry::is_registered(&self.path.display().to_string()) {
            return Ok(());
        }
        let resolved = self.path.display();
        // List effective writable roots so the model can select a valid artifact path,
        // including added projects outside the cwd.
        let roots = writable_roots_for_hint(allow_system_temp);
        let root_hint = if roots.is_empty() {
            "\nHint: for temporary/scratch files, use temp=true with a \
             relative filename to write under the session temp directory. \
             Do NOT retry the same absolute path — it will keep failing."
                .to_string()
        } else {
            format!(
                "\nWritable roots: {}. To fix, write to a path under one of \
                 these roots, or for scratch/intermediate files use write_file \
                 with a relative filename and temp=true. \
                 Do NOT retry the same absolute path — it will keep failing.",
                roots
                    .iter()
                    .map(|root| format!("'{}'", root.display()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        Err(AiError::file(
            self.original.display().to_string(),
            format!(
                "Write blocked: path '{resolved}' is outside the allowed write \
                 roots.{root_hint}"
            ),
        ))
    }

    pub(crate) fn ensure_exists(&self) -> Result<(), AiError> {
        if !self.path.exists() {
            return Err(AiError::file(
                self.path.display().to_string(),
                "File not found",
            ));
        }
        Ok(())
    }

    pub(crate) fn read_to_string(&self) -> Result<String, AiError> {
        // Route through AIOS VfsOps first (with trace + rusage_charge); fall back to bare std::fs when the kernel is not bound.
        if let Some(result) = try_vfs_read(&self.path) {
            return result.map_err(|e| vfs_to_ai_err(&self.path, e));
        }
        fs::read_to_string(&self.path).map_err(|e| {
            AiError::file(
                self.path.display().to_string(),
                format!("Failed to read file: {}", e),
            )
        })
    }

    /// Query file metadata (size / type). Routed through the kernel when bound so sensitive-path
    /// enforcement stays on the kernel side; bare `std::fs` otherwise.
    pub(crate) fn stat(&self) -> Result<VfsStat, AiError> {
        if let Some(result) = try_vfs_stat(&self.path) {
            return result.map_err(|e| vfs_to_ai_err(&self.path, e));
        }
        let meta = fs::metadata(&self.path)
            .map_err(|e| AiError::file(self.path.display().to_string(), e.to_string()))?;
        Ok(VfsStat {
            size: meta.len(),
            is_file: meta.is_file(),
            is_dir: meta.is_dir(),
        })
    }

    /// Read at most `max_bytes` from byte `offset`, mirroring the kernel's bounded range read.
    ///
    /// Each call holds the shared kernel lock for a single bounded chunk (see the VFS safety note
    /// in `aios_kernel/src/local/vfs.rs`), so a caller streaming a large file never stalls other
    /// kernel tenants for the whole file. The tail is trimmed at a UTF-8 character boundary and
    /// `next_offset` advances only by the returned bytes, matching `vfs_read_range`.
    pub(crate) fn read_range(
        &self,
        offset: u64,
        max_bytes: usize,
    ) -> Result<VfsReadRange, AiError> {
        if let Some(result) = try_vfs_read_range(&self.path, offset, max_bytes) {
            return result.map_err(|e| vfs_to_ai_err(&self.path, e));
        }
        // Same guard as the kernel's `vfs_read_range`: a zero-byte chunk can never advance a paged
        // caller, so reject it instead of returning (offset, empty content, hit_eof=false).
        if max_bytes == 0 {
            return Err(AiError::file(
                self.path.display().to_string(),
                "Failed to read file: max_bytes must be at least 1 to make progress".to_string(),
            ));
        }
        // Fallback when the kernel is not bound (unit tests / CLI): reproduce the kernel's bounded
        // read semantics, including the tail char-boundary trim.
        let mut file = fs::File::open(&self.path).map_err(|e| {
            AiError::file(
                self.path.display().to_string(),
                format!("Failed to read file: {}", e),
            )
        })?;
        use std::io::{Read, Seek, SeekFrom};
        file.seek(SeekFrom::Start(offset)).map_err(|e| {
            AiError::file(
                self.path.display().to_string(),
                format!("Failed to read file: {}", e),
            )
        })?;
        let mut raw = Vec::with_capacity(max_bytes);
        let read = file
            .by_ref()
            .take(max_bytes as u64)
            .read_to_end(&mut raw)
            .map_err(|e| {
                AiError::file(
                    self.path.display().to_string(),
                    format!("Failed to read file: {}", e),
                )
            })?;
        // Mirror of the kernel's `vfs_read_range`: a chunk that exactly fills `max_bytes` may still
        // be at the true end of the file (remaining bytes == max_bytes), so peek one byte past the
        // chunk to keep `hit_eof` faithful to the "next read would be empty" contract. The probe
        // runs only on full chunks, never on short (final) reads.
        let mut probe = [0u8; 1];
        let probe_read = if read == max_bytes {
            file.read(&mut probe).map_err(|e| {
                AiError::file(
                    self.path.display().to_string(),
                    format!("Failed to read file: {}", e),
                )
            })?
        } else {
            0
        };
        let reached_eof = read < max_bytes || probe_read == 0;
        // The kernel decoder only ever fails with `VfsError::Io`, carrying the message verbatim.
        let (content, consumed) = decode_range_utf8(&raw, reached_eof).map_err(|err| {
            let msg = match err {
                VfsError::Io(msg) => msg,
                other => other.to_string(),
            };
            AiError::file(self.path.display().to_string(), msg)
        })?;
        Ok(VfsReadRange {
            content,
            next_offset: offset + consumed as u64,
            hit_eof: reached_eof && consumed as usize == read,
        })
    }

    pub(crate) fn write_all(&self, content: &str) -> Result<(), AiError> {
        self.write_all_with_before_hint(content, None)
    }

    /// Like `write_all`, but accepts a caller-supplied snapshot of the pre-write content (e.g. the
    /// content a patch engine already verified is current).
    ///
    /// When `known_before` is `Some`, the write becomes a compare-and-swap (`write_all_cas_inner`):
    /// the file is re-read and compared to `known_before` in the same kernel-lock hold as the
    /// write, so another writer using the same kernel cannot interleave. External writers do not
    /// participate in that lock. When `None`, the
    /// write proceeds unconditionally (best-effort pre-write snapshot for the log only).
    pub(crate) fn write_all_with_before_hint(
        &self,
        content: &str,
        known_before: Option<&str>,
    ) -> Result<(), AiError> {
        // Snapshot availability and prior existence are separate: an omitted or unreadable
        // preimage must not make an overwrite look like a newly created file in the audit log.
        // For targets above SNAPSHOT_FULL_READ_MAX_BYTES the whole-file snapshot read is
        // skipped: it would hold the shared kernel lock for the whole file, for little audit
        // value. The write entry itself is still recorded, and the mutation-log diff is bounded
        // to the first 1 MiB of content by mutation_log::entry_diff, so a large rewrite never
        // materializes a full-content diff.
        use crate::ai::tools::storage::mutation_log::BeforeState;
        let (before, before_state) = match known_before {
            Some(known) => (Some(known.to_string()), BeforeState::Present),
            None => match self.stat() {
                Ok(st) => (
                    if st.size > SNAPSHOT_FULL_READ_MAX_BYTES {
                        None
                    } else {
                        self.read_to_string().ok()
                    },
                    BeforeState::Present,
                ),
                Err(_) => {
                    let state = match fs::symlink_metadata(&self.path) {
                        Ok(_) => BeforeState::Present,
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            BeforeState::Absent
                        }
                        Err(_) => BeforeState::Unknown,
                    };
                    (None, state)
                }
            },
        };
        // A caller-supplied snapshot is enforced by compare-and-swap (never trusts the hint);
        // otherwise the plain write path is used.
        let result = match known_before {
            Some(known) => self.write_all_cas_inner(known, content),
            None => self.write_all_inner(content),
        };
        if result.is_ok() {
            // Record into the session-level mutation log (best-effort; never affects the write result).
            // On the CAS path success also proves `before` equals the actual pre-write content.
            crate::ai::tools::storage::mutation_log::record_with_before_state(
                &self.path,
                "write",
                before.as_deref(),
                Some(content),
                before_state,
            );
        }
        result
    }

    /// Create-only write for "Add File" patches: writes `content` only if the target does not
    /// exist yet. Both paths use OS-level `create_new`, so a concurrent creator's file or symlink
    /// cannot be overwritten. Content is written after creation; a later I/O failure may leave a
    /// partial file. This differs from `write_all_with_before_hint(content, None)`,
    /// where `None` skips compare-and-swap and the write proceeds unconditionally; here the
    /// absence of the file is the enforced precondition. The mutation-log entry records
    /// `before = None` (a brand-new file).
    pub(crate) fn write_new_file_if_absent(&self, content: &str) -> Result<(), AiError> {
        let result = if let Some(vfs_result) = try_vfs_write_if_unchanged(&self.path, None, content)
        {
            vfs_result.map_err(|e| vfs_to_ai_err(&self.path, e))
        } else {
            // An existence pre-check races with external creators even without a bound kernel.
            use std::io::Write;
            if let Some(parent) = self.path.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    AiError::file(
                        self.path.display().to_string(),
                        format!("Failed to create directory: {}", e),
                    )
                })?;
            }
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&self.path)
                .map_err(|err| {
                    AiError::file(
                        self.path.display().to_string(),
                        if err.kind() == std::io::ErrorKind::AlreadyExists {
                            FILE_CHANGED_MSG.to_string()
                        } else {
                            format!("Failed to create file: {err}")
                        },
                    )
                })?;
            if let Err(write_err) = file.write_all(content.as_bytes()) {
                // Mirror the kernel-bound cleanup of a failed create-only write. A remaining
                // strict prefix is removed best-effort; content comparison cannot identify
                // a concurrent replacement with the same prefix.
                remove_partial_create_file(&self.path, content);
                return Err(AiError::file(
                    self.path.display().to_string(),
                    format!("Failed to write file: {write_err}"),
                ));
            }
            Ok(())
        };
        if result.is_ok() {
            crate::ai::tools::storage::mutation_log::record(
                &self.path,
                "write",
                None,
                Some(content),
            );
        }
        result
    }

    /// Compare-and-swap write used when a caller supplied a `known_before` snapshot: writes
    /// `content` only if the file still equals `expected`.
    ///
    /// Kernel-bound, `vfs_write_if_unchanged` performs check+write under one kernel-lock hold, so
    /// no in-process VFS operation (read or write from any other agent) can interleave between
    /// them. Without a kernel the read-compare-write fallback is best-effort. Neither path can
    /// serialize writes by arbitrary external processes to existing files.
    fn write_all_cas_inner(&self, expected: &str, content: &str) -> Result<(), AiError> {
        if let Some(result) = try_vfs_write_if_unchanged(&self.path, Some(expected), content) {
            return result.map_err(|e| vfs_to_ai_err(&self.path, e));
        }
        let current = if self.path.exists() {
            Some(self.read_to_string()?)
        } else {
            None
        };
        if current.as_deref() != Some(expected) {
            return Err(AiError::file(
                self.path.display().to_string(),
                FILE_CHANGED_MSG.to_string(),
            ));
        }
        self.write_all_inner(content)
    }

    /// Compare-and-swap delete: removes the file only if its content still equals `expected`.
    /// Same atomicity contract as `write_all_cas_inner` (kernel-lock-atomic when bound), so a
    /// delete detects changes since preparation. External writers do not share the kernel lock.
    pub(crate) fn remove_file_if_unchanged(&self, expected: &str) -> Result<(), AiError> {
        if let Some(result) = try_vfs_remove_if_unchanged(&self.path, Some(expected)) {
            return result.map_err(|e| vfs_to_ai_err(&self.path, e));
        }
        let current = if self.path.exists() {
            Some(self.read_to_string()?)
        } else {
            None
        };
        if current.as_deref() != Some(expected) {
            return Err(AiError::file(
                self.path.display().to_string(),
                FILE_CHANGED_MSG.to_string(),
            ));
        }
        fs::remove_file(&self.path).map_err(|e| {
            AiError::file(
                self.path.display().to_string(),
                format!("Failed to delete file: {}", e),
            )
        })
    }

    fn write_all_inner(&self, content: &str) -> Result<(), AiError> {
        if let Some(result) = try_vfs_write(&self.path, content) {
            return result.map_err(|e| vfs_to_ai_err(&self.path, e));
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                AiError::file(
                    self.path.display().to_string(),
                    format!("Failed to create directory: {}", e),
                )
            })?;
        }
        fs::write(&self.path, content).map_err(|e| {
            AiError::file(
                self.path.display().to_string(),
                format!("Failed to write file: {}", e),
            )
        })
    }
}

fn vfs_to_ai_err(path: &Path, err: VfsError) -> AiError {
    AiError::file(path.display().to_string(), err.to_string())
}

/// Try the kernel VfsOps path; returning None means the kernel is not ready yet (e.g. during unit test startup) and the caller should fall back to bare std::fs.
fn try_vfs_read(path: &Path) -> Option<Result<String, VfsError>> {
    use crate::ai::tools::os_tools::GLOBAL_OS;

    let guard = GLOBAL_OS.lock().ok()?;
    let os_arc = guard.as_ref()?.clone();
    drop(guard);
    let mut os = os_arc.lock().ok()?;
    let pid = os.current_process_id();
    Some(os.vfs_read_to_string(pid, path))
}

fn try_vfs_write(path: &Path, content: &str) -> Option<Result<(), VfsError>> {
    use crate::ai::tools::os_tools::GLOBAL_OS;

    let guard = GLOBAL_OS.lock().ok()?;
    let os_arc = guard.as_ref()?.clone();
    drop(guard);
    let mut os = os_arc.lock().ok()?;
    let pid = os.current_process_id();
    Some(os.vfs_write_all(pid, path, content))
}

/// Behavior-identical copy of the kernel's `remove_partial_create_file`
/// (crates/aios_kernel/src/local/vfs.rs): best-effort cleanup for a `create_new` write
/// that failed partway through `content`. Removes the file only while its current bytes
/// are a strict prefix of `content`; other content is left intact. This check does not
/// prove file ownership or serialize external writers. Keep the two in sync.
fn remove_partial_create_file(path: &Path, content: &str) {
    let current = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(_) => return,
    };
    if !content.as_bytes().starts_with(&current) || current.len() == content.len() {
        // Preserve non-prefix content and completed writes for regular compare-and-swap rollback.
        return;
    }
    let _ = fs::remove_file(path);
}

fn try_vfs_write_if_unchanged(
    path: &Path,
    expected: Option<&str>,
    content: &str,
) -> Option<Result<(), VfsError>> {
    use crate::ai::tools::os_tools::GLOBAL_OS;

    let guard = GLOBAL_OS.lock().ok()?;
    let os_arc = guard.as_ref()?.clone();
    drop(guard);
    let mut os = os_arc.lock().ok()?;
    let pid = os.current_process_id();
    Some(os.vfs_write_if_unchanged(pid, path, expected, content))
}

fn try_vfs_remove_if_unchanged(
    path: &Path,
    expected: Option<&str>,
) -> Option<Result<(), VfsError>> {
    use crate::ai::tools::os_tools::GLOBAL_OS;

    let guard = GLOBAL_OS.lock().ok()?;
    let os_arc = guard.as_ref()?.clone();
    drop(guard);
    let mut os = os_arc.lock().ok()?;
    let pid = os.current_process_id();
    Some(os.vfs_remove_if_unchanged(pid, path, expected))
}

fn try_vfs_stat(path: &Path) -> Option<Result<VfsStat, VfsError>> {
    use crate::ai::tools::os_tools::GLOBAL_OS;

    let guard = GLOBAL_OS.lock().ok()?;
    let os_arc = guard.as_ref()?.clone();
    drop(guard);
    let mut os = os_arc.lock().ok()?;
    Some(os.vfs_stat(path))
}

fn try_vfs_read_range(
    path: &Path,
    offset: u64,
    max_bytes: usize,
) -> Option<Result<VfsReadRange, VfsError>> {
    use crate::ai::tools::os_tools::GLOBAL_OS;

    let guard = GLOBAL_OS.lock().ok()?;
    let os_arc = guard.as_ref()?.clone();
    drop(guard);
    let mut os = os_arc.lock().ok()?;
    let pid = os.current_process_id();
    Some(os.vfs_read_range(pid, path, offset, max_bytes))
}

/// If `path` lies under one of the internal artifact directories generated by the session compressor, return the matched directory name.
///
/// Files in these directories are intermediate products of the context compression mechanism: offloaded tool results, folded archives, etc.
/// Only same-named directories anchored under `*.assets/` or `.history_file.sessions/<id>/` count,
/// to avoid collateral damage to ordinary same-named directories in user projects.
fn session_overflow_dir_component(path: &Path) -> Option<&'static str> {
    let components = path
        .components()
        .filter_map(|component| component.as_os_str().to_str())
        .collect::<Vec<_>>();
    components.iter().enumerate().find_map(|(idx, name)| {
        let dir = match *name {
            "tool-overflow-compressed" => "tool-overflow-compressed",
            "user-overflow-preserved" => "user-overflow-preserved",
            "image-overflow-preserved" => "image-overflow-preserved",
            _ => return None,
        };
        let anchored = components
            .get(idx.saturating_sub(1))
            .is_some_and(|parent| parent.ends_with(".assets"))
            || (idx >= 2 && components[idx - 2] == ".history_file.sessions");
        anchored.then_some(dir)
    })
}

/// Whether this is a `read_file` result snapshot saved by the session compressor.
///
/// Such files must be readable normally, but the service layer must preserve the original display form from the archive so that
/// `read_file` does not add asset-relative line numbers again. Relying on `original_file_path` alone is unsafe: the original
/// file may have changed, been deleted, or can no longer reproduce the original truncation result.
pub(crate) fn is_read_file_overflow_artifact(path: &Path) -> bool {
    session_overflow_dir_component(path) == Some("tool-overflow-compressed")
        && overflow_artifact_tool_name(path).as_deref() == Some("read_file")
}

/// Extract the tool name from an overflow artifact filename `{timestamp}-{tool}-{uuid}.txt`.
///
/// The writer side always uses the `%Y%m%dT%H%M%SZ` timestamp (no `-`) and uuid simple format (no `-`),
/// so the tool name is between the first and last `-`. Return None on parse failure (conservatively allow, never mis-block).
fn overflow_artifact_tool_name(path: &Path) -> Option<String> {
    let stem = path.file_stem().and_then(|value| value.to_str())?;
    let first = stem.find('-')?;
    let last = stem.rfind('-')?;
    if last <= first + 1 {
        return None;
    }
    let tool = &stem[first + 1..last];
    (!tool.is_empty()).then(|| tool.to_string())
}

/// Session asset root for the current turn. Conservatively return None when there is no active driver context,
/// never mistaking test/one-shot environments as having read access to arbitrary historical sessions.
pub(crate) fn current_session_assets_dir() -> Option<PathBuf> {
    let ctx = crate::ai::driver::runtime_ctx::try_current()?;
    let turn_session_id = crate::ai::driver::runtime_ctx::current_session_id_or_empty();
    let session_id = if turn_session_id.is_empty() {
        ctx.app_proto.session_id.as_str()
    } else {
        turn_session_id.as_str()
    };
    if session_id.is_empty() {
        return None;
    }
    Some(
        crate::ai::history::SessionStore::new(ctx.app_proto.config.history_file.as_path())
            .session_assets_dir(session_id),
    )
}

/// Whether `raw` is a bare file name: a single relative path component with no
/// directory parts.
///
/// Shortened overflow stubs carry only the archive file name instead of the
/// absolute session path (the directory prefix repeats verbatim across hundreds
/// of stubs while carrying no per-stub information). A bare name cannot
/// traverse directories, so resolving it against a known session asset dir is
/// safe; anything else must keep the original resolution rules.
pub(crate) fn is_bare_file_name(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    let path = Path::new(raw);
    path.is_relative()
        && path.file_name().is_some()
        && path
            .parent()
            .is_none_or(|parent| parent.as_os_str().is_empty())
}

/// Resolves a bare archive file name against `<session_assets>/tool-overflow-compressed`.
///
/// Pure join with no existence check: callers apply their own canonicalization /
/// existence / boundary checks so read-back and compression-reuse keep their
/// existing guarantees. Returns `None` for anything that is not a bare file
/// name (see [`is_bare_file_name`]).
pub(crate) fn session_overflow_asset_for_bare_name(
    name: &str,
    session_assets: &Path,
) -> Option<PathBuf> {
    if !is_bare_file_name(name) {
        return None;
    }
    Some(session_assets.join("tool-overflow-compressed").join(name))
}

/// Resolves a typed model-visible alias for a live or compressed tool-output artifact.
///
/// The alias encodes its asset class, so it cannot collide with a project path
/// or another session asset directory. Only one direct child is accepted;
/// absolute paths and traversal components fail closed.
pub(crate) fn session_asset_for_alias(alias: &str, session_assets: &Path) -> Option<PathBuf> {
    let (directory, name) = parse_session_asset_alias(alias)?;
    Some(session_assets.join(directory).join(name))
}

/// Validate a `session-asset:<dir>/<name>` reference without resolving it.
/// Only allowlisted asset directories and single-component file names pass;
/// anything else (absolute paths, traversal, unknown dirs) fails closed.
pub(crate) fn parse_session_asset_alias(alias: &str) -> Option<(&str, &str)> {
    let (directory, name) = alias.strip_prefix("session-asset:")?.split_once('/')?;
    if !SESSION_ASSET_ALIAS_DIRS.contains(&directory) || !is_bare_file_name(name) {
        return None;
    }
    Some((directory, name))
}

fn blocked_overflow_read_reason(path: &Path) -> Option<String> {
    blocked_overflow_read_reason_for_assets(path, current_session_assets_dir().as_deref())
}

/// Read-side authorization for command path arguments.
///
/// Read-only command segments may inspect any readable path, including another
/// session's persisted state under the session store (assets, archives, and
/// database files), so cross-session inspection is available from commands.
/// Writing and lifecycle operations stay under the writable-root policy, and
/// `read_file` keeps its stricter per-session artifact rule in
/// `validate_read_access`.
pub(crate) fn path_read_allowed(_path: &Path) -> bool {
    true
}

fn blocked_overflow_read_reason_for_assets(
    path: &Path,
    current_session_assets: Option<&Path>,
) -> Option<String> {
    if !is_read_file_overflow_artifact(path) {
        return None;
    }

    let is_current_session_artifact = current_session_assets.is_some_and(|assets_dir| {
        let expected_dir = normalize_lexical(assets_dir).join("tool-overflow-compressed");
        normalize_lexical(path).parent() == Some(expected_dir.as_path())
    });
    if is_current_session_artifact {
        return None;
    }

    Some(
        "Access blocked: this read_file overflow artifact does not belong to the current session. \
         For exact historical output, read only the current session's saved `file_path` snapshot; \
         if unavailable, keep unsupported historical details unknown. Only for current content, \
         use the stub's `original_file_path` (+ a small relevant `original_range`)."
            .to_string(),
    )
}

#[cfg(test)]
fn is_session_overflow_asset_path(path: &Path) -> bool {
    session_overflow_dir_component(path).is_some()
}

fn resolve_effective_path(path: PathBuf) -> PathBuf {
    // Expand a leading `~` first: models often follow shell habit and pass `~/.config/...`, but `~` is only
    // expanded by shells; in Rust it is not absolute and would be wrongly joined after effective_cwd.
    let path = match path.to_str() {
        Some(s) => PathBuf::from(crate::commonw::utils::expanduser(s).as_ref()),
        None => path,
    };
    if path.is_absolute() {
        return normalize_lexical(&path);
    }
    let base =
        crate::ai::driver::runtime_ctx::effective_cwd().unwrap_or_else(|_| PathBuf::from("."));
    normalize_lexical(&base.join(path))
}

/// Whether `path` is below the operating system's default temporary directory without traversing
/// a symlink introduced beneath that directory.
///
/// `std::env::temp_dir()` delegates the location choice to the target OS and its environment
/// (`TMPDIR`-style locations on Unix and `%TEMP%`-style locations on Windows); do not hardcode
/// `/tmp` here. The temp root itself may be an OS-provided symlink, but a symlink in a caller-
/// supplied descendant could redirect the write outside the permitted temp tree.
fn path_within_system_temp_dir(path: &Path) -> bool {
    path_within_temp_root(path, &normalize_lexical(&std::env::temp_dir()))
}

/// Whether `path` is below one of the classic Unix shared temp directories (`/tmp`, `/var/tmp`,
/// plus the `/private/...` real spellings used on macOS).
///
/// `path_within_system_temp_dir` alone does not cover these: on macOS `std::env::temp_dir()`
/// returns the per-user `$TMPDIR` (e.g. `/var/folders/...`), so a model writing a scratch file to
/// the classic `/tmp` would be blocked. On macOS `/tmp` and `/var/tmp` are symlinks to
/// `/private/tmp` and `/private/var/tmp`; the lexical spelling is rewritten to the canonical root
/// and then checked with the same no-symlink walk as `path_within_system_temp_dir`.
fn path_within_shared_temp_dir(path: &Path) -> bool {
    let path = normalize_lexical(path);
    shared_temp_roots().iter().any(|(spelling, real)| {
        let Ok(relative) = path.strip_prefix(spelling) else {
            return false;
        };
        let mut candidate = real.clone();
        for component in relative.components() {
            candidate.push(component.as_os_str());
        }
        path_within_temp_root(&normalize_lexical(&candidate), real)
    })
}

/// Classic Unix shared temp roots: lexical spelling paired with its canonicalized real path.
/// Roots that do not exist (e.g. on Windows) are skipped, making the whole check a no-op there.
fn shared_temp_roots() -> Vec<(PathBuf, PathBuf)> {
    ["/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"]
        .iter()
        .filter_map(|spelling| {
            let real = normalize_lexical(&fs::canonicalize(spelling).ok()?);
            Some((PathBuf::from(*spelling), real))
        })
        .collect()
}

/// Whether `path` is below `root` without traversing a symlink introduced beneath `root`.
///
/// `root` must be fully canonicalized (no symlink components). `path` is normalized lexically;
/// every component below `root` is checked with `symlink_metadata`, which reports the link itself
/// rather than following it, so a symlink (including a dangling one that `canonicalize` could not
/// resolve) anywhere beneath `root` blocks the write instead of redirecting it outside the tree.
/// Non-existent components are fine: the caller is about to create them.
fn path_within_temp_root(path: &Path, root: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return false;
    };
    let mut current = root.to_path_buf();
    for component in relative.components() {
        current.push(component.as_os_str());
        let metadata = match fs::symlink_metadata(&current) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(_) => return false,
        };
        if metadata.file_type().is_symlink() {
            return false;
        }
    }
    true
}

/// Read `ai.sandbox.extra_sensitive_paths` (comma-separated, whitespace trimmed).
fn config_extra_sensitive_substrings() -> Vec<String> {
    let raw = crate::commonw::configw::get_all_config().get(
        crate::ai::config_schema::AiConfig::SANDBOX_EXTRA_SENSITIVE_PATHS,
        "",
    );
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Compute the effective writable root set: use `ai.sandbox.allowed_roots` when non-empty;
/// fall back to `effective_cwd()` when empty (default), then append the session's `--add-dir`
/// roots. The session temp dir, user skills dir
/// (`ai.skills.dir`, default `~/.config/rust_tools/skills`), and the rust_tools user config dir
/// (default `~/.config/rust_tools`) are always appended as writable roots.
/// The result feeds both the write-permission check and the writable-path suggestions in "write denied" errors, keeping them from drifting apart.
pub(in crate::ai) fn configured_write_roots(base: &Path) -> Vec<PathBuf> {
    resolve_write_roots(
        base,
        runtime_ctx::additional_write_roots(),
        runtime_ctx::temp_dir().ok(),
    )
}

/// Proxy mode launches outside the native driver context and owns the live App snapshot.
pub(in crate::ai) fn app_configured_write_roots(base: &Path, app: &App) -> Vec<PathBuf> {
    resolve_write_roots(
        base,
        runtime_ctx::app_additional_write_roots(app),
        runtime_ctx::app_temp_dir(app).ok(),
    )
}

fn resolve_write_roots(
    base: &Path,
    additional: Vec<PathBuf>,
    temp: Option<PathBuf>,
) -> Vec<PathBuf> {
    let raw = crate::commonw::configw::get_all_config().get(
        crate::ai::config_schema::AiConfig::SANDBOX_ALLOWED_ROOTS,
        "",
    );
    let mut roots: Vec<PathBuf> = raw
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| normalize_lexical(Path::new(s)))
        .collect();
    if roots.is_empty() {
        roots.push(normalize_lexical(base));
    }
    for directory in additional {
        if !roots.iter().any(|root| directory.starts_with(root)) {
            roots.push(directory);
        }
    }
    // The session temp dir is always writable: the model may discover a temp path in earlier tool output and then
    // write to it by absolute path (without temp=true); that must not be blocked by the sandbox.
    if let Some(temp) = temp {
        let temp = normalize_lexical(&temp);
        if !roots.iter().any(|r| temp.starts_with(r)) {
            roots.push(temp);
        }
    }
    // The user skills dir (ai.skills.dir, default ~/.config/rust_tools/skills) is always writable:
    // the model needs to create / edit user .skill files, and this dir sits outside effective_cwd / allowed_roots,
    // so it must not be blocked by the apply_patch / write_file sandbox (save_skill already writes there directly).
    let skills = crate::ai::skills::skills_dir();
    let skills = if skills.is_absolute() {
        normalize_lexical(&skills)
    } else {
        normalize_lexical(&base.join(skills))
    };
    if !roots.iter().any(|r| skills.starts_with(r)) {
        roots.push(skills);
    }
    // The rust_tools user config dir (default ~/.config/rust_tools) is always writable:
    // the model needs write_file / apply_patch to create and maintain user-supplied
    // per-project instruction files (~/.config/rust_tools/<project>/agents.md) and other
    // user config, so the sandbox must not block it.
    if let Some(config_dir) = crate::commonw::utils::get_config_dir().map(|d| d.join("rust_tools"))
    {
        let config_dir = normalize_lexical(&config_dir);
        if !roots.iter().any(|r| config_dir.starts_with(r)) {
            roots.push(config_dir);
        }
    }
    roots
}

/// Writable roots for the "write denied" error message: prefer effective_cwd-style project roots,
/// listed first so the model can correct course (the session temp dir is unsuitable for final artifacts and is not suggested first).
fn writable_roots_for_hint(allow_system_temp: bool) -> Vec<PathBuf> {
    let base =
        crate::ai::driver::runtime_ctx::effective_cwd().unwrap_or_else(|_| PathBuf::from("."));
    let mut roots = configured_write_roots(&base);
    if allow_system_temp {
        for directory in std::iter::once(normalize_lexical(&std::env::temp_dir())).chain(
            shared_temp_roots()
                .into_iter()
                .flat_map(|(spelling, real)| [spelling, real]),
        ) {
            if !roots.iter().any(|root| directory.starts_with(root)) {
                roots.push(directory);
            }
        }
    }
    roots
}

/// When `ai.sandbox.allowed_roots` is non-empty, file paths must lie under one of its roots.
/// When empty (default), fall back to `effective_cwd()`. Session `--add-dir` roots and
/// runtime-managed writable directories are appended in either case.
pub(crate) fn path_within_allowed_roots(path: &Path) -> bool {
    // Relative paths are resolved against effective_cwd into absolute paths before normalization.
    let base =
        crate::ai::driver::runtime_ctx::effective_cwd().unwrap_or_else(|_| PathBuf::from("."));
    let roots = configured_write_roots(&base);
    path_within_roots(path, &base, &roots)
}

/// Normalize `path` (relative paths resolve against `base`) and check whether it lies under any
/// of `roots`. An empty root list allows every path.
pub(crate) fn path_within_roots(path: &Path, base: &Path, roots: &[PathBuf]) -> bool {
    if roots.is_empty() {
        return true;
    }
    let resolved = if path.is_absolute() {
        normalize_lexical(path)
    } else {
        normalize_lexical(&base.join(path))
    };
    roots.iter().any(|root| resolved.starts_with(root))
}

#[cfg(test)]
mod tests {
    use super::{
        FileStore, blocked_overflow_read_reason_for_assets, config_extra_sensitive_substrings,
        is_bare_file_name, is_read_file_overflow_artifact, is_session_overflow_asset_path,
        overflow_artifact_tool_name, path_read_allowed, path_within_allowed_roots,
        path_within_roots, remove_partial_create_file, session_asset_for_alias,
        session_overflow_asset_for_bare_name, temp_registry,
    };
    use crate::ai::path_utils::normalize_lexical;
    use crate::ai::test_support::ENV_LOCK;
    use aios_kernel::local::is_sensitive_fs_path;
    use std::path::{Path, PathBuf};

    struct AddDirFixture {
        root: PathBuf,
        cwd: PathBuf,
        added: PathBuf,
        configured: PathBuf,
        outside: PathBuf,
        previous_config: Option<std::ffi::OsString>,
        previous_agent_command: Option<std::ffi::OsString>,
        context: std::sync::Arc<crate::ai::driver::runtime_ctx::DriverContext>,
    }

    impl AddDirFixture {
        // Callers hold ENV_LOCK while the fixture overrides CONFIGW_PATH.
        fn new(configured_roots: bool) -> Self {
            let root =
                std::env::temp_dir().join(format!("file-store-add-dir-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&root).unwrap();
            let root = root.canonicalize().unwrap();
            let cwd = root.join("cwd");
            let added = root.join("added");
            let configured = root.join("configured");
            for directory in [&cwd, &added, &configured] {
                std::fs::create_dir_all(directory).unwrap();
            }
            let config_path = root.join("test.configw");
            std::fs::write(
                &config_path,
                if configured_roots {
                    format!("ai.sandbox.allowed_roots={}\n", configured.display())
                } else {
                    String::new()
                },
            )
            .unwrap();
            let mut app = crate::ai::tests::test_app_with_cancel_stream(std::sync::Arc::new(
                std::sync::atomic::AtomicBool::new(false),
            ));
            app.cli.add_dirs = vec![added.clone()];
            app.session_id = format!("add-dir-{}", uuid::Uuid::new_v4());
            app.config.history_file = root.join("history.sqlite");
            app.config.base_history_file = app.config.history_file.clone();
            app.session_history_file = root.join("session.sqlite");
            let context = crate::ai::driver::runtime_ctx::DriverContext::new(
                app,
                std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new())),
                std::sync::Arc::new(Vec::new()),
                std::sync::Arc::new(Vec::new()),
            );
            let outside = std::env::current_dir()
                .unwrap()
                .join(format!("add-dir-outside-{}.txt", uuid::Uuid::new_v4()));
            let previous_config = std::env::var_os("CONFIGW_PATH");
            // Directory grants are user commands and are rejected while the
            // execute_command origin marker is inherited from an outer agent
            // session; these tests exercise the user-facing grant path.
            let marker = crate::ai::write_roots::AGENT_COMMAND_ENV;
            let previous_agent_command = std::env::var_os(marker);
            unsafe { std::env::remove_var(marker) };
            unsafe { std::env::set_var("CONFIGW_PATH", config_path) };
            crate::commonw::configw::refresh();
            Self {
                root,
                cwd,
                added,
                configured,
                outside,
                previous_config,
                previous_agent_command,
                context,
            }
        }

        fn run<T>(&self, f: impl FnOnce() -> T) -> T {
            crate::ai::driver::runtime_ctx::DRIVER_CTX.sync_scope(self.context.clone(), || {
                crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(self.cwd.clone(), f)
            })
        }
    }

    impl Drop for AddDirFixture {
        fn drop(&mut self) {
            match self.previous_config.take() {
                Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
                None => unsafe { std::env::remove_var("CONFIGW_PATH") },
            }
            let marker = crate::ai::write_roots::AGENT_COMMAND_ENV;
            match self.previous_agent_command.take() {
                Some(value) => unsafe { std::env::set_var(marker, value) },
                None => unsafe { std::env::remove_var(marker) },
            }
            crate::commonw::configw::refresh();
            let _ = std::fs::remove_dir_all(&self.root);
            let _ = std::fs::remove_file(&self.outside);
        }
    }

    #[test]
    fn add_dir_command_origin_marker_preserves_existing_shell_boundary() {
        use crate::ai::tools::service::command::execute_command;
        let _guard = ENV_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let fixture = AddDirFixture::new(false);
        fixture.run(|| {
            assert!(FileStore::new(fixture.outside.clone()).validate_write_access().is_err());
            let unlisted = fixture.outside.parent().unwrap();
            for command in [
                format!("a -- '/add-dir {}'", unlisted.display()),
                format!("a --add-dir {} --help", unlisted.display()),
            ] { assert!(crate::ai::tools::validate_execute_command(&command).is_ok()); }
            let quote = crate::ai::shell_quote::shell_single_quote;
            execute_command(&serde_json::json!({"command": format!("printf outside > {}", quote(fixture.outside.to_str().unwrap())), "cwd": fixture.cwd})).unwrap();
            assert_eq!(std::fs::read_to_string(&fixture.outside).unwrap(), "outside");
            execute_command(&serde_json::json!({"command": format!("printf tee | tee {}", quote(fixture.outside.to_str().unwrap())), "cwd": fixture.cwd})).unwrap();
            assert_eq!(std::fs::read_to_string(&fixture.outside).unwrap(), "tee");
            for (name, yielding) in [("marker.txt", false), ("session-marker.txt", true)] {
                let marker = fixture.cwd.join(name);
                let mut args = serde_json::json!({"command": format!("printf '%s' \"$AI_AGENT_COMMAND\" > {}", quote(marker.to_str().unwrap())), "cwd": fixture.cwd});
                if yielding { args["yield_time_ms"] = serde_json::json!(1000); }
                execute_command(&args).unwrap();
                assert_eq!(std::fs::read_to_string(marker).unwrap(), "1");
            }
            let probe = format!("{} --exact ai::write_roots::tests::add_dir_tool_subprocess_origin_is_rejected --nocapture", quote(std::env::current_exe().unwrap().to_str().unwrap()));
            let result = execute_command(&serde_json::json!({"command": probe, "cwd": fixture.cwd})).unwrap();
            assert!(result.contains("1 passed"), "{result}");
        });
    }

    #[test]
    fn add_dir_checkpoint_rollback_refreshes_memory_and_reopened_write_access() {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        let _guard = ENV_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let fixture = AddDirFixture::new(false);
        fixture.run(|| {
            let mut app = fixture.context.app_proto.clone();
            let store = crate::ai::history::SessionStore::new(&app.config.history_file);
            app.session_history_file = store.session_history_file(&app.session_id);
            crate::ai::history::append_history_messages(
                &app.session_history_file,
                &[crate::ai::history::Message {
                    role: "user".into(),
                    content: serde_json::json!("initial task"),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                }],
            )
            .unwrap();
            let checkpoints =
                crate::ai::history::CheckpointStore::new(&app.config.history_file, &app.session_id);
            checkpoints.save("before").unwrap();
            let extra = fixture.outside.parent().unwrap().canonicalize().unwrap();
            assert!(
                crate::ai::driver::commands::try_handle_local_command(
                    &mut app,
                    &format!("/add-dir {}", extra.display())
                )
                .unwrap()
            );
            crate::ai::history::append_history_messages(
                &app.session_history_file,
                &[crate::ai::history::Message {
                    role: "user".into(),
                    content: serde_json::json!("work after granting the directory"),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                }],
            )
            .unwrap();
            app.cli.session_add_dirs.clear();
            crate::ai::driver::commands::checkpoint::restore_and_refresh_runtime(&mut app, || {
                checkpoints.rollback("before")
            })
            .unwrap();
            assert_eq!(store.read_all_messages(&app.session_id).unwrap().len(), 1);
            assert_eq!(app.cli.session_add_dirs, [extra.clone()]);
            let mut reopened = fixture.context.app_proto.clone();
            reopened.session_history_file = app.session_history_file;
            crate::ai::driver::commands::session::refresh_session_write_roots(&mut reopened)
                .unwrap();
            assert_eq!(reopened.cli.session_add_dirs, [extra]);
            let context = DriverContext::new(
                reopened,
                fixture.context.mcp_client.clone(),
                fixture.context.skill_manifests.clone(),
                fixture.context.agent_manifests.clone(),
            );
            DRIVER_CTX.sync_scope(context, || {
                crate::ai::tools::service::file::execute_write_file(
                    &serde_json::json!({"file_path": fixture.outside, "content": "after rollback"}),
                )
                .unwrap();
            });
            assert_eq!(
                std::fs::read_to_string(&fixture.outside).unwrap(),
                "after rollback"
            );
        });
    }

    #[test]
    fn add_dir_roots_preserve_cwd_and_reject_unlisted_paths() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let fixture = AddDirFixture::new(false);
        fixture.run(|| {
            FileStore::new(fixture.cwd.join("file.txt"))
                .validate_write_access()
                .unwrap();
            FileStore::new(fixture.added.join("file.txt"))
                .validate_write_access()
                .unwrap();
            let error = FileStore::new(fixture.outside.clone())
                .validate_write_access()
                .unwrap_err()
                .to_string();
            assert!(error.contains("Write blocked: path '"), "{error}");
            assert!(error.contains("Writable roots:"), "{error}");
            for root in [&fixture.cwd, &fixture.added] {
                assert!(error.contains(&root.display().to_string()), "{error}");
            }
        });
        assert!(!fixture.outside.exists());
    }

    #[test]
    fn add_dir_roots_keep_allowed_roots_replacement_semantics() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let fixture = AddDirFixture::new(true);
        fixture.run(|| {
            FileStore::new(fixture.configured.join("file.txt"))
                .validate_write_access()
                .unwrap();
            FileStore::new(fixture.added.join("file.txt"))
                .validate_write_access()
                .unwrap();
            assert!(!path_within_allowed_roots(&fixture.cwd.join("file.txt")));
            assert!(!path_within_allowed_roots(&fixture.outside));
            let error = FileStore::new(fixture.outside.clone())
                .validate_write_access()
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&fixture.configured.display().to_string()),
                "{error}"
            );
            assert!(
                error.contains(&fixture.added.display().to_string()),
                "{error}"
            );
        });
    }

    #[test]
    fn add_dir_file_mutations_share_roots_and_preserve_patch_source_limits() {
        use crate::ai::tools::patch_tools::{execute_apply_patch, execute_apply_patch_streaming};
        use crate::ai::tools::service::file::{execute_write_file, execute_write_file_streaming};
        use serde_json::json;

        let _guard = ENV_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let fixture = AddDirFixture::new(false);
        fixture.run(|| {
            let first = fixture.added.join("main.txt");
            let streamed = fixture.added.join("streamed.txt");
            execute_write_file(&json!({"file_path": first, "content": "before\n"})).unwrap();
            let mut output = Vec::new();
            execute_write_file_streaming(&json!({"file_path": streamed, "content": "streamed\n"}), &mut |chunk| output.extend_from_slice(chunk)).unwrap();
            assert_eq!(std::fs::read_to_string(&streamed).unwrap(), "streamed\n");
            assert!(!output.is_empty());
            let created = fixture.added.join("created.txt");
            execute_apply_patch(&json!({"patch": format!(
                "*** Begin Patch\n*** Update File: {}\n@@\n-before\n+after\n*** Add File: {}\n+created\n*** End Patch\n", first.display(), created.display()
            )})).unwrap();
            assert_eq!(std::fs::read_to_string(&first).unwrap(), "after\n");
            assert_eq!(std::fs::read_to_string(&created).unwrap(), "created");
            execute_apply_patch_streaming(&json!({"patch": format!(
                "*** Begin Patch\n*** Delete File: {}\n*** End Patch\n", created.display()
            )}), &mut |_| {}).unwrap();
            assert!(!created.exists());
            let outside_args = json!({"file_path": fixture.outside, "content": "blocked"});
            assert!(execute_write_file(&outside_args).unwrap_err().contains("Write blocked"));
            assert!(execute_write_file_streaming(&outside_args, &mut |_| {}).unwrap_err().contains("Write blocked"));
            assert!(execute_apply_patch(&json!({"patch": format!(
                "*** Begin Patch\n*** Add File: {}\n+blocked\n*** End Patch\n", fixture.outside.display()
            )})).unwrap_err().contains("Write blocked"));
            assert!(!fixture.outside.exists());
            let patch_file = fixture.added.join("source.patch");
            std::fs::write(&patch_file, "*** Begin Patch\n*** End Patch\n").unwrap();
            assert!(execute_apply_patch(&json!({"patch_file": patch_file})).unwrap_err().contains("not an allowed patch source"));
            execute_write_file(&json!({"file_path": "scratch.txt", "content": "scratch", "temp": true})).unwrap();
            let scratch = crate::ai::driver::runtime_ctx::temp_dir().unwrap().join("scratch.txt");
            assert_eq!(std::fs::read_to_string(scratch).unwrap(), "scratch");
        });
    }

    #[test]
    fn normalize_lexical_resolves_dot_and_dotdot() {
        assert_eq!(
            normalize_lexical(Path::new("/home/user/proj/../proj/./src")),
            PathBuf::from("/home/user/proj/src")
        );
    }

    #[test]
    fn path_within_roots_empty_allows_everything() {
        assert!(path_within_roots(
            Path::new("/anywhere/file.txt"),
            Path::new("/base"),
            &[]
        ));
    }

    #[test]
    fn path_within_roots_accepts_inside_and_rejects_outside() {
        let roots = vec![PathBuf::from("/home/user/proj")];
        assert!(path_within_roots(
            Path::new("/home/user/proj/src/main.rs"),
            Path::new("/home/user/proj"),
            &roots
        ));
        // Out-of-bounds absolute path
        assert!(!path_within_roots(
            Path::new("/etc/passwd"),
            Path::new("/home/user/proj"),
            &roots
        ));
        // Escaping via `..` should be blocked after normalization
        assert!(!path_within_roots(
            Path::new("/home/user/proj/../secret"),
            Path::new("/home/user/proj"),
            &roots
        ));
    }

    #[test]
    fn path_within_roots_resolves_relative_against_base() {
        let roots = vec![PathBuf::from("/home/user/proj")];
        assert!(path_within_roots(
            Path::new("src/lib.rs"),
            Path::new("/home/user/proj"),
            &roots
        ));
        assert!(!path_within_roots(
            Path::new("../other/x"),
            Path::new("/home/user/proj"),
            &roots
        ));
    }

    #[test]
    fn sensitive_path_blocks_known_secrets() {
        assert!(is_sensitive_fs_path(
            Path::new("/home/u/.ssh/id_rsa"),
            &config_extra_sensitive_substrings()
        ));
        assert!(is_sensitive_fs_path(
            Path::new("/home/u/.aws/credentials"),
            &config_extra_sensitive_substrings()
        ));
        assert!(!is_sensitive_fs_path(
            Path::new("/home/u/proj/src/main.rs"),
            &config_extra_sensitive_substrings()
        ));
    }

    #[test]
    fn bare_file_name_detection_rejects_paths_with_directories() {
        assert!(is_bare_file_name("spilled-read_file-deadbeef12345678.txt"));
        assert!(!is_bare_file_name(""));
        assert!(!is_bare_file_name("/tmp/spilled.txt"));
        assert!(!is_bare_file_name("sub/dir.txt"));
        assert!(!is_bare_file_name("../evil.txt"));
        assert!(is_bare_file_name("a"));
    }

    #[test]
    fn overflow_asset_join_stays_under_the_archive_dir() {
        let assets = Path::new("/sessions/abc.assets");
        assert_eq!(
            session_overflow_asset_for_bare_name("spilled-x.txt", assets),
            Some(
                assets
                    .join("tool-overflow-compressed")
                    .join("spilled-x.txt")
            )
        );
        assert_eq!(
            session_overflow_asset_for_bare_name("../evil.txt", assets),
            None
        );
        assert_eq!(
            session_overflow_asset_for_bare_name("/tmp/spilled-x.txt", assets),
            None
        );
        assert_eq!(
            session_asset_for_alias(
                "session-asset:tool-overflow/20261011-read_file-id.txt",
                assets
            ),
            Some(
                assets
                    .join("tool-overflow")
                    .join("20261011-read_file-id.txt")
            )
        );
        assert_eq!(
            session_asset_for_alias("session-asset:tool-overflow/../evil.txt", assets),
            None
        );
    }

    #[test]
    fn session_overflow_asset_path_detection_is_precise() {
        assert!(is_session_overflow_asset_path(Path::new(
            "/tmp/abc.assets/tool-overflow-compressed/result.txt"
        )));
        assert!(is_session_overflow_asset_path(Path::new(
            "/tmp/.history_file.sessions/abc/tool-overflow-compressed/result.txt"
        )));
        assert!(!is_session_overflow_asset_path(Path::new(
            "/tmp/project/tool-overflow-compressed/result.txt"
        )));
        assert!(!is_session_overflow_asset_path(Path::new(
            "/tmp/abc.assets/overflow-history.md"
        )));
    }

    #[test]
    fn overflow_artifact_tool_name_parses_write_side_filename() {
        // Writer-side format: {%Y%m%dT%H%M%SZ}-{tool}-{uuid_simple}.txt
        assert_eq!(
            overflow_artifact_tool_name(Path::new(
                "/a.assets/tool-overflow-compressed/20260722T101112Z-read_file-abc123.txt"
            )),
            Some("read_file".to_string())
        );
        assert_eq!(
            overflow_artifact_tool_name(Path::new(
                "/a.assets/tool-overflow-compressed/20260722T101112Z-execute_command-def456.txt"
            )),
            Some("execute_command".to_string())
        );
        // Conservatively return None on unexpected naming (better to allow than to mis-block an ordinary file).
        assert_eq!(
            overflow_artifact_tool_name(Path::new("/a.assets/plain.txt")),
            None
        );
    }

    #[test]
    fn read_file_overflow_artifact_access_is_session_scoped() {
        let current_assets = Path::new("/sessions/current.assets");
        let current_artifact = Path::new(
            "/sessions/current.assets/tool-overflow-compressed/20260722T101112Z-read_file-abc123.txt",
        );
        let other_artifact = Path::new(
            "/sessions/other.assets/tool-overflow-compressed/20260722T101112Z-read_file-def456.txt",
        );

        assert!(is_read_file_overflow_artifact(current_artifact));
        assert!(
            blocked_overflow_read_reason_for_assets(current_artifact, Some(current_assets))
                .is_none()
        );
        assert!(
            blocked_overflow_read_reason_for_assets(other_artifact, Some(current_assets)).is_some()
        );
        assert!(blocked_overflow_read_reason_for_assets(current_artifact, None).is_some());
        let reason =
            blocked_overflow_read_reason_for_assets(other_artifact, Some(current_assets)).unwrap();
        assert!(reason.contains("For exact historical output, read only the current session's saved `file_path` snapshot"));
        assert!(reason.contains("keep unsupported historical details unknown"));
        assert!(reason.contains("Only for current content"));
        assert!(!reason.contains("when the original source changed or was removed"));
        assert!(!is_read_file_overflow_artifact(Path::new(
            "/proj/tool-overflow-compressed/20260722T101112Z-read_file-abc123.txt"
        )));

        // Without an active driver context, the FileStore end-to-end path must reject historical snapshots.
        assert!(
            FileStore::new(current_artifact.to_path_buf())
                .validate_read_access()
                .is_err()
        );
    }

    #[test]
    fn command_read_policy_allows_other_session_storage() {
        // `execute_command` read-only segments may inspect another session's
        // assets, archives, and database; the write policy is a separate gate.
        let other_artifact = Path::new(
            "/sessions/other.assets/tool-overflow-compressed/20260722T101112Z-read_file-def456.txt",
        );
        assert!(path_read_allowed(other_artifact));
        assert!(path_read_allowed(Path::new("/sessions/other.sqlite")));
        assert!(path_read_allowed(Path::new(
            "/sessions/checkpoints/other/plan-state.json"
        )));
    }

    #[test]
    fn read_file_overflow_artifact_cannot_escape_current_assets() {
        let current_assets = Path::new("/sessions/current.assets");
        let escaped = Path::new(
            "/sessions/current.assets/../other.assets/tool-overflow-compressed/20260722T101112Z-read_file-def456.txt",
        );
        assert!(blocked_overflow_read_reason_for_assets(escaped, Some(current_assets)).is_some());

        // Other tools' archives keep their existing readable behavior; their precise evidence recall must not degrade.
        let command_artifact = Path::new(
            "/sessions/other.assets/tool-overflow-compressed/20260722T101112Z-execute_command-def456.txt",
        );
        assert!(
            blocked_overflow_read_reason_for_assets(command_artifact, Some(current_assets))
                .is_none()
        );
    }

    #[test]
    fn default_write_root_falls_back_to_effective_cwd() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let temp_root =
            std::env::temp_dir().join(format!("file-store-cwd-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(temp_root.join("inside")).unwrap();
        let outside = temp_root
            .parent()
            .unwrap_or_else(|| Path::new("/"))
            .join("outside.txt");

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", temp_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        let result =
            crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(temp_root.clone(), || {
                (
                    path_within_allowed_roots(&temp_root.join("inside/file.txt")),
                    path_within_allowed_roots(&outside),
                )
            });

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();
        let _ = std::fs::remove_file(temp_root.join("empty.configw"));
        let _ = std::fs::remove_dir_all(&temp_root);

        assert!(result.0);
        assert!(!result.1);
    }

    #[test]
    fn write_file_access_allows_os_temp_outside_project_root() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let system_temp = normalize_lexical(&std::env::temp_dir());
        let Some(temp_parent) = system_temp.parent() else {
            return;
        };
        let project_root = temp_parent.join(format!("file-store-project-{}", uuid::Uuid::new_v4()));
        let target = system_temp.join(format!("file-store-direct-{}.txt", uuid::Uuid::new_v4()));

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", project_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        let result = crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(project_root, || {
            FileStore::new(target).validate_write_file_access()
        });

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();

        assert!(
            result.is_ok(),
            "system temp write should be allowed: {result:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_file_access_rejects_symlink_escape_from_os_temp() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let system_temp = normalize_lexical(&std::env::temp_dir());
        let Some(temp_parent) = system_temp.parent() else {
            return;
        };
        let project_root = temp_parent.join(format!(
            "file-store-symlink-project-{}",
            uuid::Uuid::new_v4()
        ));
        let outside = project_root.join("outside.txt");
        let link = system_temp.join(format!("file-store-symlink-{}", uuid::Uuid::new_v4()));
        std::os::unix::fs::symlink(&outside, &link).unwrap();

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", project_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        let result = crate::ai::driver::runtime_ctx::SUBAGENT_CWD
            .sync_scope(project_root.clone(), || {
                FileStore::new(link.clone()).validate_write_file_access()
            });

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();
        let _ = std::fs::remove_file(&link);

        assert!(
            result.is_err(),
            "a temp symlink must not escape the system temp directory"
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_file_access_allows_shared_unix_temp_outside_project_root() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let system_temp = normalize_lexical(&std::env::temp_dir());
        let Some(temp_parent) = system_temp.parent() else {
            return;
        };
        let project_root = temp_parent.join(format!(
            "file-store-shared-temp-project-{}",
            uuid::Uuid::new_v4()
        ));
        // Classic shared temp dir (`/tmp`), NOT under `std::env::temp_dir()` on macOS.
        let target =
            Path::new("/tmp").join(format!("file-store-shared-{}.txt", uuid::Uuid::new_v4()));

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", project_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        let result = crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(project_root, || {
            FileStore::new(target).validate_write_file_access()
        });

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();

        assert!(
            result.is_ok(),
            "shared temp (/tmp) write should be allowed: {result:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_file_access_rejects_symlink_escape_from_shared_temp() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let system_temp = normalize_lexical(&std::env::temp_dir());
        let Some(temp_parent) = system_temp.parent() else {
            return;
        };
        let project_root = temp_parent.join(format!(
            "file-store-shared-temp-symlink-project-{}",
            uuid::Uuid::new_v4()
        ));
        let outside = project_root.join("outside.txt");
        let link = Path::new("/tmp").join(format!(
            "file-store-shared-symlink-{}",
            uuid::Uuid::new_v4()
        ));
        std::os::unix::fs::symlink(&outside, &link).unwrap();

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", project_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        let result = crate::ai::driver::runtime_ctx::SUBAGENT_CWD
            .sync_scope(project_root.clone(), || {
                FileStore::new(link.clone()).validate_write_file_access()
            });

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();
        let _ = std::fs::remove_file(&link);

        assert!(
            result.is_err(),
            "a shared-temp symlink must not escape to the project root"
        );
    }

    #[cfg(unix)]
    #[test]
    fn apply_patch_sandbox_still_blocks_shared_unix_temp() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let system_temp = normalize_lexical(&std::env::temp_dir());
        let Some(temp_parent) = system_temp.parent() else {
            return;
        };
        let project_root = temp_parent.join(format!(
            "file-store-patch-temp-project-{}",
            uuid::Uuid::new_v4()
        ));
        let target =
            Path::new("/tmp").join(format!("file-store-patch-{}.txt", uuid::Uuid::new_v4()));

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", project_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        let result = crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(project_root, || {
            FileStore::new(target).validate_write_access()
        });

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();

        assert!(
            result.is_err(),
            "apply_patch targets must stay project-scoped: {result:?}"
        );
    }

    #[test]
    fn blocked_write_error_names_writable_root_and_warns_against_retry() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let temp_root =
            std::env::temp_dir().join(format!("file-store-hint-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).unwrap();
        let outside = temp_root
            .parent()
            .unwrap_or_else(|| Path::new("/"))
            .join(format!("outside-{}.json", uuid::Uuid::new_v4()));

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", temp_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        let err = crate::ai::driver::runtime_ctx::SUBAGENT_CWD
            .sync_scope(temp_root.clone(), || {
                FileStore::new(outside.clone()).validate_write_access()
            })
            .expect_err("write outside effective_cwd must be blocked");
        let msg = err.to_string();

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();
        let _ = std::fs::remove_file(temp_root.join("empty.configw"));
        let _ = std::fs::remove_dir_all(&temp_root);

        // Keep the stable category prefix (parsed by the orchestrator's write_blocked_outside_root_path).
        assert!(msg.contains("Write blocked: path '"), "msg: {msg}");
        // Must state the writable roots explicitly, not just "cannot write here".
        assert!(msg.contains("Writable roots:"), "msg: {msg}");
        assert!(
            msg.contains(&temp_root.display().to_string()),
            "hint must name the effective_cwd root: {msg}"
        );
        // Must discourage retrying the same absolute path.
        assert!(
            msg.contains("Do NOT retry the same absolute path"),
            "msg: {msg}"
        );
    }

    #[test]
    fn read_access_is_not_limited_by_effective_cwd_when_not_sensitive() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let temp_root =
            std::env::temp_dir().join(format!("file-store-read-cwd-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).unwrap();
        let outside = temp_root
            .parent()
            .unwrap_or_else(|| Path::new("/"))
            .join(format!("outside-{}.txt", uuid::Uuid::new_v4()));

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", temp_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        let result = crate::ai::driver::runtime_ctx::SUBAGENT_CWD
            .sync_scope(temp_root.clone(), || {
                FileStore::new(outside.clone()).validate_read_access()
            });

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();
        let _ = std::fs::remove_file(temp_root.join("empty.configw"));
        let _ = std::fs::remove_dir_all(&temp_root);

        assert!(
            result.is_ok(),
            "read access should ignore effective_cwd root"
        );
    }

    #[test]
    fn file_store_resolves_relative_paths_against_effective_cwd() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let temp_root =
            std::env::temp_dir().join(format!("file-store-relative-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(temp_root.join("nested")).unwrap();

        let resolved =
            crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(temp_root.clone(), || {
                FileStore::new(PathBuf::from("nested/file.txt"))
                    .path()
                    .to_path_buf()
            });

        assert_eq!(resolved, temp_root.join("nested/file.txt"));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn read_range_tiny_chunk_errors_instead_of_stalling() {
        // Covers the unbound fallback path (kernel not bound in unit tests): a chunk entirely
        // inside the leading multibyte char, or max_bytes == 0, must error with an actionable
        // message instead of returning (offset, empty content, hit_eof=false).
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let dir = std::env::temp_dir().join(format!("file-store-range-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiny.txt");
        // "中" (3 bytes) + "文" (3 bytes).
        std::fs::write(&p, "中文").unwrap();
        let store = FileStore::new(p.clone());

        let err = store.read_range(0, 1).unwrap_err();
        assert!(
            err.to_string().contains("too small") && err.to_string().contains("max_bytes"),
            "unexpected: {err}"
        );
        let err = store.read_range(0, 0).unwrap_err();
        assert!(err.to_string().contains("max_bytes"), "unexpected: {err}");

        // Normal reads are unaffected: a chunk containing the whole char resumes past it.
        let r = store.read_range(0, 100).unwrap();
        assert_eq!(r.content, "中文");
        assert_eq!(r.next_offset, 6);
        assert!(r.hit_eof);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_range_exact_fill_reports_hit_eof() {
        // Covers the unbound fallback path (kernel not bound in unit tests): a chunk whose
        // max_bytes exactly equals the remaining bytes must report hit_eof=true (contract: the
        // next read at next_offset would be empty) instead of forcing a redundant final read.
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let dir =
            std::env::temp_dir().join(format!("file-store-range-exact-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("exact.txt");
        std::fs::write(&p, "0123456789").unwrap();
        let store = FileStore::new(p.clone());

        let r = store.read_range(0, 10).unwrap();
        assert_eq!(r.content, "0123456789");
        assert_eq!(r.next_offset, 10);
        assert!(r.hit_eof, "exact fill at EOF must report hit_eof");

        let r2 = store.read_range(0, 5).unwrap();
        assert!(!r2.hit_eof);
        let r3 = store.read_range(r2.next_offset, 100).unwrap();
        assert_eq!(r3.content, "56789");
        assert!(r3.hit_eof);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_temp_dir_is_always_writable() {
        // The session temp dir (returned by runtime_ctx::temp_dir()) must remain writable even when it is not
        // under effective_cwd: the model may discover the temp path in earlier tool output
        // and write there by absolute path (without temp=true).
        let temp = crate::ai::driver::runtime_ctx::temp_dir().unwrap();
        let target = temp.join(format!("sandbox-test-{}.txt", uuid::Uuid::new_v4()));
        assert!(
            path_within_allowed_roots(&target),
            "session temp dir path must be within allowed write roots: {}",
            target.display()
        );
    }

    #[test]
    fn skills_dir_is_always_writable() {
        // The user skills dir (ai.skills.dir, default ~/.config/rust_tools/skills) must stay writable even when
        // outside effective_cwd / allowed_roots: the model needs apply_patch / write_file to create and edit
        // user .skill files, so the sandbox must not block it.
        let skills = crate::ai::skills::skills_dir();
        let target = skills.join(format!("sandbox-test-{}.skill", uuid::Uuid::new_v4()));
        assert!(
            path_within_allowed_roots(&target),
            "skills dir path must be within allowed write roots: {}",
            target.display()
        );
    }

    #[test]
    fn rust_tools_config_dir_is_always_writable() {
        // The rust_tools user config dir (default ~/.config/rust_tools) must stay writable even when
        // outside effective_cwd / allowed_roots: the model needs write_file / apply_patch to create
        // and maintain per-project instruction files (~/.config/rust_tools/<project>/agents.md).
        let config_dir = crate::commonw::utils::get_config_dir()
            .expect("HOME must be set in the test env")
            .join("rust_tools");
        let target = config_dir.join(format!("sandbox-test-{}.txt", uuid::Uuid::new_v4()));
        assert!(
            path_within_allowed_roots(&target),
            "rust_tools config dir path must be within allowed write roots: {}",
            target.display()
        );
    }

    #[test]
    fn temp_registry_registered_path_outside_roots_is_writable() {
        // Same-session temp files (e.g. created by a subagent in an isolated temp dir and already registered in the
        // temp registry) must remain writable via write_file / apply_patch even when outside
        // effective_cwd / allowed_roots, instead of being blocked by the sandbox.
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let temp_root =
            std::env::temp_dir().join(format!("file-store-registry-{}", uuid::Uuid::new_v4()));
        // A path outside effective_cwd and also excluded by allowed_roots.
        let outside = temp_root
            .parent()
            .unwrap_or_else(|| Path::new("/"))
            .join(format!("outside-registered-{}.txt", uuid::Uuid::new_v4()));

        let old_cfg = std::env::var_os("CONFIGW_PATH");
        unsafe { std::env::set_var("CONFIGW_PATH", temp_root.join("empty.configw")) };
        crate::commonw::configw::refresh();

        // When unregistered, the out-of-bounds path must be blocked.
        let blocked = crate::ai::driver::runtime_ctx::SUBAGENT_CWD
            .sync_scope(temp_root.clone(), || {
                FileStore::new(outside.clone()).validate_write_access()
            })
            .expect_err("unregistered outside path must be blocked");
        assert!(blocked.to_string().contains("Write blocked"));

        // Once registered (simulating write_file(temp=true) having registered the resolved absolute path), it should be allowed.
        let abs = outside.display().to_string();
        temp_registry::register(&abs).unwrap();
        let allowed = crate::ai::driver::runtime_ctx::SUBAGENT_CWD
            .sync_scope(temp_root.clone(), || {
                FileStore::new(outside.clone()).validate_write_access()
            });
        assert!(allowed.is_ok(), "registered temp path must be writable");
        let _ = temp_registry::unregister(&abs);

        match old_cfg {
            Some(value) => unsafe { std::env::set_var("CONFIGW_PATH", value) },
            None => unsafe { std::env::remove_var("CONFIGW_PATH") },
        }
        crate::commonw::configw::refresh();
        let _ = std::fs::remove_file(temp_root.join("empty.configw"));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn write_all_with_before_hint_stale_hint_aborts_and_preserves_file() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let path =
            std::env::temp_dir().join(format!("file-store-cas-write-{}", uuid::Uuid::new_v4()));
        // The kernel is not bound in unit tests, so this exercises the read-compare-write
        // fallback: a stale snapshot must abort without touching the file, then succeed once the
        // snapshot matches the on-disk content.
        std::fs::write(&path, "current-on-disk").unwrap();
        let store = FileStore::new(path.clone());
        let err = store
            .write_all_with_before_hint("next", Some("stale-snapshot"))
            .expect_err("stale hint must abort the write");
        assert!(err.to_string().contains("[FILE_CHANGED]"), "err: {err}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "current-on-disk",
            "aborted CAS must not modify the file"
        );
        store
            .write_all_with_before_hint("next", Some("current-on-disk"))
            .unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "next");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn remove_file_if_unchanged_stale_hint_aborts_and_preserves_file() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let path =
            std::env::temp_dir().join(format!("file-store-cas-del-{}", uuid::Uuid::new_v4()));
        std::fs::write(&path, "current-on-disk").unwrap();
        let store = FileStore::new(path.clone());
        let err = store
            .remove_file_if_unchanged("stale-snapshot")
            .expect_err("stale hint must abort the delete");
        assert!(err.to_string().contains("[FILE_CHANGED]"), "err: {err}");
        assert!(path.exists(), "aborted CAS delete must keep the file");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "current-on-disk");
        store.remove_file_if_unchanged("current-on-disk").unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn write_new_file_if_absent_requires_absent_target() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let path =
            std::env::temp_dir().join(format!("file-store-create-only-{}", uuid::Uuid::new_v4()));
        // Absent target: the create-only write succeeds.
        FileStore::new(path.clone())
            .write_new_file_if_absent("created\n")
            .expect("absent target must be created");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "created\n");

        // Target created concurrently since prepare: the write must abort and preserve it,
        // instead of the unconditional-write behavior of write_all_with_before_hint(None).
        std::fs::write(&path, "concurrent-create\n").unwrap();
        let err = FileStore::new(path.clone())
            .write_new_file_if_absent("overwrite\n")
            .expect_err("existing target must abort the create-only write");
        assert!(err.to_string().contains("[FILE_CHANGED]"), "err: {err}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "concurrent-create\n",
            "aborted create-only write must preserve the concurrent file"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn write_new_file_if_absent_concurrent_creators_have_one_winner() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let path =
            std::env::temp_dir().join(format!("file-store-create-race-{}", uuid::Uuid::new_v4()));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let workers: Vec<_> = (0..8)
            .map(|id| {
                let path = path.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    let content = format!("creator-{id}\n");
                    barrier.wait();
                    let result = FileStore::new(path).write_new_file_if_absent(&content);
                    (content, result)
                })
            })
            .collect();
        let results: Vec<_> = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect();
        let winners: Vec<_> = results
            .iter()
            .filter(|(_, result)| result.is_ok())
            .collect();
        assert_eq!(
            winners.len(),
            1,
            "create-only writes must have exactly one winner"
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), winners[0].0);
        for (_, result) in &results {
            if let Err(err) = result {
                assert!(err.to_string().contains("[FILE_CHANGED]"), "{err}");
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn write_new_file_if_absent_does_not_follow_dangling_symlink() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let dir =
            std::env::temp_dir().join(format!("file-store-create-link-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let link = dir.join("link.txt");
        let target = dir.join("missing.txt");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = FileStore::new(link.clone())
            .write_new_file_if_absent("new\n")
            .unwrap_err();
        assert!(err.to_string().contains("[FILE_CHANGED]"), "{err}");
        assert_eq!(std::fs::read_link(&link).unwrap(), target);
        assert!(
            !target.exists(),
            "create-only write must not create the symlink's target"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remove_partial_create_file_cleans_only_own_partial_write() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let base = std::env::temp_dir().join(format!(
            "file-store-partial-cleanup-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&base).unwrap();

        // Own partial write (strict prefix) -> removed.
        let partial = base.join("partial.txt");
        std::fs::write(&partial, "hello world, prefix").unwrap();
        remove_partial_create_file(&partial, "hello world, prefix and more");
        assert!(!partial.exists(), "own partial write must be cleaned up");

        // Completed write (content equal to intended) -> left for CAS rollback.
        let full = base.join("full.txt");
        std::fs::write(&full, "exact match").unwrap();
        remove_partial_create_file(&full, "exact match");
        assert!(
            full.exists(),
            "completed write must be left for CAS rollback"
        );

        // Foreign content -> preserved, never deleted.
        let foreign = base.join("foreign.txt");
        std::fs::write(&foreign, "somebody else's bytes").unwrap();
        remove_partial_create_file(&foreign, "our intended content");
        assert!(foreign.exists(), "foreign file must not be deleted");

        let _ = std::fs::remove_dir_all(&base);
    }
}
