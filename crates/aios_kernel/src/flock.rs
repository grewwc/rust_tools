//! Cross-process file locks for session history: per-path state locks that
//! serialize SQLite writers, and advisory leases (`turn` / `open` / `work`)
//! that establish session ownership across processes. One-off critical
//! sections on any lock file use the generic [`FlockGuard`] / [`with_flock`].
//!
//! Everything is `std` + `libc` only. Locks are advisory `flock(2)` locks on
//! Unix; without them, leases fail closed while guard-based critical sections
//! run unprotected. The in-process lock registry is a private process-wide
//! table keyed by path; it never assumes a global PID.

use std::{
    fs,
    fs::OpenOptions,
    io,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant},
};

#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

use crate::types::FastMap;

/// True when `path` denotes a shared session SQLite database.
///
/// Hard-timeout recovery preserves a child history by appending
/// `.timeout-preserved` to the original filename. Classify the preserved artifact
/// by its original extension; otherwise a SQLite database such as
/// `child.sqlite.timeout-preserved` is read as UTF-8 text and recovery loses all
/// of the subagent's recorded progress.
pub fn is_sqlite_path(path: &Path) -> bool {
    let path_text = path.to_string_lossy();
    let logical_path = path_text
        .strip_suffix(".timeout-preserved")
        .unwrap_or(&path_text);
    matches!(
        Path::new(logical_path).extension().and_then(|s| s.to_str()),
        Some("sqlite") | Some("db")
    )
}

// ---------------------------------------------------------------------------
// Generic flock critical section
// ---------------------------------------------------------------------------

/// The `flock(2)` mode taken by [`FlockGuard`] and [`with_flock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlockMode {
    /// `LOCK_EX`: the sole holder, excluding every other locker.
    Exclusive,
    /// `LOCK_SH`: shared with other shared holders, excluded by an exclusive one.
    Shared,
}

impl FlockMode {
    #[cfg(unix)]
    fn operation(self) -> libc::c_int {
        match self {
            Self::Exclusive => libc::LOCK_EX,
            Self::Shared => libc::LOCK_SH,
        }
    }
}

/// A held `flock(2)` lock on an open file; dropping it unlocks and closes the
/// file, so the lock is released on every return path including unwinding.
///
/// Without `flock(2)` the guard only keeps the file open: the critical section
/// then relies on the caller's in-process serialization, like
/// [`with_session_state_lock`].
#[derive(Debug)]
pub struct FlockGuard {
    file: fs::File,
}

impl FlockGuard {
    /// Create the parent directory and the lock file when missing, then take a
    /// blocking lock in `mode` on `path`.
    pub fn acquire(path: &Path, mode: FlockMode) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        Self::lock(file, mode)
    }

    /// Take a blocking lock in `mode` on an already open `file`, for callers
    /// that need their own open flags or validation.
    pub fn lock(file: fs::File, mode: FlockMode) -> io::Result<Self> {
        take_flock(&file, mode, false)?;
        Ok(Self { file })
    }

    /// Like [`FlockGuard::lock`], but return `io::ErrorKind::WouldBlock`
    /// instead of waiting while the lock is held.
    pub fn try_lock(file: fs::File, mode: FlockMode) -> io::Result<Self> {
        take_flock(&file, mode, true)?;
        Ok(Self { file })
    }
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        // Closing the descriptor would release the lock as well; unlocking
        // explicitly keeps the release point independent of other descriptors
        // that may share this open file description.
        #[cfg(unix)]
        unsafe {
            let _ = libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// Run `operation` while holding a blocking lock in `mode` on `path`.
///
/// Acquisition failures surface as `io::Error`; the operation's own result is
/// returned unchanged and the lock is released on every return path.
pub fn with_flock<T>(
    path: &Path,
    mode: FlockMode,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let _guard = FlockGuard::acquire(path, mode)?;
    operation()
}

#[cfg(unix)]
fn take_flock(file: &fs::File, mode: FlockMode, non_blocking: bool) -> io::Result<()> {
    let mut operation = mode.operation();
    if non_blocking {
        operation |= libc::LOCK_NB;
    }
    // SAFETY: `flock` only manipulates the lock attached to this open file
    // description; the descriptor is valid for the lifetime of `file`.
    if unsafe { libc::flock(file.as_raw_fd(), operation) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(unix))]
fn take_flock(_file: &fs::File, _mode: FlockMode, _non_blocking: bool) -> io::Result<()> {
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-path session state lock
// ---------------------------------------------------------------------------

static SESSION_STATE_LOCKS: LazyLock<Mutex<FastMap<PathBuf, Arc<Mutex<()>>>>> =
    LazyLock::new(|| Mutex::new(FastMap::default()));

/// The on-disk lock file that guards `path`'s session state.
pub fn session_state_lock_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("history.sqlite");
    path.with_file_name(format!(".{file_name}.state.lock"))
}

/// Remove the on-disk session state lock file of `path`; a missing file is fine.
pub fn delete_session_state_lock(path: &Path) -> io::Result<()> {
    match fs::remove_file(session_state_lock_path(path)) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// Reclaim a path's per-path lock entry from [`SESSION_STATE_LOCKS`].
///
/// Subagent history files are unique per pid / task_id; if we only deleted the
/// on-disk `.state.lock` file without reclaiming the in-process map entry, the map
/// would grow without bound until process exit after a long-lived main session
/// spawns many subagents. The entry is cleaned up when the subagent lifecycle ends
/// (`delete_subagent_history`); it is removed only when `Arc::strong_count == 1`
/// (no other thread still holds a clone of the lock), so we never yank a lock that
/// `with_session_state_lock` is currently using and break mutual exclusion for
/// that path.
pub fn remove_session_state_lock_entry(path: &Path) {
    let mut locks = SESSION_STATE_LOCKS.lock().unwrap_or_else(|poison| {
        warn_session_lock_poison(path, "history lock registry");
        poison.into_inner()
    });
    if let Some(existing) = locks.get(path)
        && Arc::strong_count(existing) == 1
    {
        locks.remove(path);
    }
}

/// Serialize `operation` against every other writer of `path`'s session state.
///
/// Serializes rollbacks that replace the entire live SQLite file against the
/// regular canonical writer. The in-process mutex avoids `flock` semantic
/// differences between threads of the same process; the file lock handles
/// cross-process mutual exclusion.
pub fn with_session_state_lock<T>(
    path: &Path,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let lock = {
        let mut locks = SESSION_STATE_LOCKS.lock().unwrap_or_else(|poison| {
            warn_session_lock_poison(path, "history lock registry");
            poison.into_inner()
        });
        locks
            .entry(path.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    };
    let _guard = lock.lock().unwrap_or_else(|poison| {
        warn_session_lock_poison(path, "per-session history state lock");
        poison.into_inner()
    });

    let lock_path = session_state_lock_path(path);
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(lock_path)?;
    #[cfg(unix)]
    unsafe {
        if libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let result = operation();
    #[cfg(unix)]
    unsafe {
        let _ = libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN);
    }
    result
}

/// A poisoned lock records an earlier panic while holding an in-process history
/// lock. Recovery still uses the file lock and SQLite transaction boundaries;
/// each recovery warns so the upstream panic remains visible.
fn warn_session_lock_poison(path: &Path, which: &str) {
    eprintln!(
        "[Warning] {} was poisoned (a previous holder panicked). \
         Recovering, but the earlier panic should be investigated. path={}",
        which,
        path.display()
    );
}

fn session_state_lock_timeout(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::WouldBlock,
        format!("timed out acquiring history state lock: {}", path.display()),
    )
}

fn wait_for_session_state_lock(path: &Path, deadline: Instant) -> io::Result<()> {
    if Instant::now() >= deadline {
        return Err(session_state_lock_timeout(path));
    }
    std::thread::sleep(
        deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_millis(10)),
    );
    Ok(())
}

/// Same as [`with_session_state_lock`], but bounds both the in-process mutex and
/// the cross-process flock by the caller-supplied deadline, for short-timeout
/// retry paths.
pub fn with_session_state_lock_until<T>(
    path: &Path,
    deadline: Instant,
    operation: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let lock = loop {
        match SESSION_STATE_LOCKS.try_lock() {
            Ok(mut locks) => {
                break locks
                    .entry(path.to_path_buf())
                    .or_insert_with(|| Arc::new(Mutex::new(())))
                    .clone();
            }
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                warn_session_lock_poison(path, "history lock registry");
                let mut locks = poisoned.into_inner();
                break locks
                    .entry(path.to_path_buf())
                    .or_insert_with(|| Arc::new(Mutex::new(())))
                    .clone();
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                wait_for_session_state_lock(path, deadline)?;
            }
        }
    };
    let _guard = loop {
        match lock.try_lock() {
            Ok(guard) => break guard,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                warn_session_lock_poison(path, "per-session history state lock");
                break poisoned.into_inner();
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                wait_for_session_state_lock(path, deadline)?;
            }
        }
    };

    let lock_path = session_state_lock_path(path);
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(lock_path)?;
    #[cfg(unix)]
    loop {
        // SAFETY: `lock_file` stays open for the whole critical section; the kernel
        // releases the flock automatically when it is dropped.
        let status = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if status == 0 {
            break;
        }
        let error = io::Error::last_os_error();
        if !matches!(
            error.raw_os_error(),
            Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN
        ) {
            return Err(error);
        }
        wait_for_session_state_lock(path, deadline)?;
    }

    operation()
}

// ---------------------------------------------------------------------------
// Advisory session leases
// ---------------------------------------------------------------------------

/// One exclusive cross-process lease backed by a lock file beside the session
/// database. Dropping it (or exiting the process, including a panic) releases
/// the lock. The lock file is never unlinked: removing it while another process
/// is waiting on the same path would let a third opener create a new inode and
/// bypass the waiters.
#[derive(Debug)]
struct FileLease {
    _lock: FlockGuard,
}

impl FileLease {
    fn acquire(
        history_file: &Path,
        suffix: &str,
        state: &str,
        action: &str,
        session_id: &str,
    ) -> io::Result<Self> {
        let Some(parent) = history_file.parent() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "session history path has no parent directory",
            ));
        };
        fs::create_dir_all(parent)?;
        let path = history_file.with_extension(suffix);
        let file = open_lock_file(&path)?;
        match try_lock_exclusive(file) {
            Ok(mut lock) => {
                let _ = write_owner(&mut lock.file);
                Ok(Self { _lock: lock })
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                let owner = read_owner(&path).unwrap_or_else(|| "unknown".to_string());
                Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    format!(
                        "session '{session_id}' is already {state} (pid {owner}); refusing to start a concurrent {action}"
                    ),
                ))
            }
            Err(err) => Err(err),
        }
    }
}

/// The exclusive turn lease for one session.
///
/// A session's SQLite file is writable by every process that opens it, and the
/// serve daemon's per-session mutex only serializes requests inside one daemon.
/// A turn child that outlives its daemon would therefore race a new turn on the
/// same history. This lease is the cross-process authority: the holder keeps an
/// exclusive `flock` for the whole turn, and every other turn fails closed
/// instead of interleaving history rows.
#[derive(Debug)]
pub struct TurnLease {
    _lease: FileLease,
}

impl TurnLease {
    /// Acquire `history_file`'s turn lease without waiting.
    ///
    /// The lock file is `<history_file stem>.turn.lock` beside the session
    /// database, so it follows the exact file the turn writes even when the
    /// session id was sanitized on its way to disk. A lease held by another
    /// live process returns `io::ErrorKind::WouldBlock` with the owner pid when
    /// the owner marker can be read.
    pub fn acquire(history_file: &Path, session_id: &str) -> io::Result<Self> {
        FileLease::acquire(
            history_file,
            "turn.lock",
            "owned by another live turn",
            "turn",
            session_id,
        )
        .map(|lease| Self { _lease: lease })
    }

    /// Acquire the lease for a history file when that file is a shared session
    /// SQLite database. Non-SQLite history files (for example a subagent's
    /// private blob) cannot be opened by a second turn and need no lease.
    pub fn acquire_for_history(
        history_file: &Path,
        session_id: &str,
    ) -> io::Result<Option<Self>> {
        if !is_sqlite_path(history_file) {
            return Ok(None);
        }
        Self::acquire(history_file, session_id).map(Some)
    }
}

/// The exclusive open lease for one session.
///
/// Unlike [`TurnLease`], this is held for as long as a client has the session
/// open, so a second terminal or browser tab cannot attach at all. A turn child
/// does not take this lease: its parent client already holds it.
#[derive(Debug)]
pub struct SessionOpenLease {
    _lease: FileLease,
}

impl SessionOpenLease {
    /// Acquire `history_file`'s open lease without waiting.
    ///
    /// The lock file is `<history_file stem>.open.lock` beside the session
    /// database. A lease held by another live process returns
    /// `io::ErrorKind::WouldBlock` with the owner pid when the owner marker can
    /// be read.
    pub fn acquire(history_file: &Path, session_id: &str) -> io::Result<Self> {
        FileLease::acquire(
            history_file,
            "open.lock",
            "open in another terminal",
            "session",
            session_id,
        )
        .map(|lease| Self { _lease: lease })
    }

    /// Acquire the open lease only for a shared session SQLite database.
    /// Subagent-private history files are single-writer by construction.
    pub fn acquire_for_history(
        history_file: &Path,
        session_id: &str,
    ) -> io::Result<Option<Self>> {
        if !is_sqlite_path(history_file) {
            return Ok(None);
        }
        Self::acquire(history_file, session_id).map(Some)
    }
}

/// The advisory work lease for one session.
///
/// A foreground loop acquires it before execution and retains it until no
/// foreground process or background subagent owns live work. In particular it
/// spans the release and reacquisition of the turn lease around cooperative
/// waits, including scheduler dispatch and result collection. It is not a write
/// lock; the turn lease remains the authority that serializes history writes.
///
/// The lock file is `<history_file stem>.work.lock` beside the session
/// database, so it follows the exact file the work writes even when the session
/// id was sanitized on its way to disk.
#[derive(Debug)]
pub struct SessionWorkLease {
    _lease: FileLease,
}

impl SessionWorkLease {
    /// Acquire `history_file`'s work lease without waiting.
    ///
    /// A lease held by another live process returns
    /// `io::ErrorKind::WouldBlock`; status probes treat that as evidence of
    /// live work, while this holder keeps its own lease.
    pub fn acquire(history_file: &Path, session_id: &str) -> io::Result<Self> {
        FileLease::acquire(
            history_file,
            "work.lock",
            "running background work",
            "work loop",
            session_id,
        )
        .map(|lease| Self { _lease: lease })
    }

    /// Acquire the work lease, retrying briefly when another probe holds the
    /// free lock for the instant it samples ownership.
    ///
    /// A status probe takes the exclusive flock and releases it immediately to
    /// distinguish free from held. If the wait window's acquisition lands in
    /// that microsecond window, one `WouldBlock` must not leave the whole wait
    /// unleased; a few scheduler yields let the probe finish. A genuinely held
    /// lease still returns `WouldBlock` after the bounded attempts.
    pub fn acquire_retrying(history_file: &Path, session_id: &str) -> io::Result<Self> {
        let mut last = None;
        for _ in 0..8 {
            match Self::acquire(history_file, session_id) {
                Ok(lease) => return Ok(lease),
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    last = Some(err);
                    std::thread::yield_now();
                }
                Err(err) => return Err(err),
            }
        }
        Err(last.unwrap_or_else(|| {
            io::Error::new(io::ErrorKind::WouldBlock, "session work lease is held")
        }))
    }
}

#[cfg(unix)]
fn open_lock_file(path: &Path) -> io::Result<fs::File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
}

#[cfg(not(unix))]
fn open_lock_file(path: &Path) -> io::Result<fs::File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(path)
}

#[cfg(unix)]
fn try_lock_exclusive(file: fs::File) -> io::Result<FlockGuard> {
    FlockGuard::try_lock(file, FlockMode::Exclusive)
}

#[cfg(not(unix))]
fn try_lock_exclusive(_file: fs::File) -> io::Result<FlockGuard> {
    // Without an OS file lock there is no cross-process exclusion. Refuse the
    // lease instead of silently pretending this turn owns the session.
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "cross-process turn lease requires an OS file lock (unix flock)",
    ))
}

fn write_owner(file: &mut fs::File) -> io::Result<()> {
    use io::{Seek, SeekFrom, Write};
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    write!(file, "{}", std::process::id())
}

fn read_owner(path: &Path) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|owner| owner.trim().to_string())
        .filter(|owner| !owner.is_empty())
}

/// Result of sampling a lease. Only an inconclusive open or lock probe leaves
/// ownership unknown.
#[derive(Debug, PartialEq, Eq)]
pub enum TurnLeaseProbe {
    Free,
    Held,
    Unknown,
}

/// Sample turn ownership without creating files or reading session history.
/// A stale PID marker alone is never evidence of a running turn.
pub fn probe_turn_lease(history_file: &Path) -> TurnLeaseProbe {
    probe_lease(history_file, "turn.lock")
}

/// Sample whether a live foreground loop still owns background work.
///
/// This is the parked-wait signal: the turn lease is free while a foreground
/// process waits for subagent results, but the session is still owned.
pub fn probe_session_work_lease(history_file: &Path) -> TurnLeaseProbe {
    probe_lease(history_file, "work.lock")
}

fn probe_lease(history_file: &Path, suffix: &str) -> TurnLeaseProbe {
    if !is_sqlite_path(history_file) {
        return TurnLeaseProbe::Free;
    }
    let path = history_file.with_extension(suffix);
    let file = match open_existing_lock_file(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return TurnLeaseProbe::Free,
        Err(_) => return TurnLeaseProbe::Unknown,
    };
    match try_lock_exclusive(file) {
        Ok(_) => TurnLeaseProbe::Free,
        // The flock proves ownership even before or without a successful PID write.
        Err(err) if err.kind() == io::ErrorKind::WouldBlock => TurnLeaseProbe::Held,
        Err(_) => TurnLeaseProbe::Unknown,
    }
}

/// Read-only probe for a turn lease held by another live process.
///
/// The serve daemon uses this to notice a turn started by a terminal or a
/// background `/bg` session, which never appears in its in-process turn table.
/// The probe never creates the lock file and never writes the owner marker: a
/// free lock is acquired and explicitly unlocked on return,
/// and a held lock only reports its owner. Non-Unix targets always report no
/// owner because the lease itself is unsupported there.
pub fn turn_lease_owner(history_file: &Path) -> Option<String> {
    lease_owner(history_file, "turn.lock")
}

/// Read-only probe for a work lease held by another live process.
///
/// A foreground loop releases the turn lease while it waits for background
/// work but keeps this lease, so the owner identifies a turn that is parked
/// between model rounds rather than idle.
pub fn session_work_lease_owner(history_file: &Path) -> Option<String> {
    lease_owner(history_file, "work.lock")
}

fn lease_owner(history_file: &Path, suffix: &str) -> Option<String> {
    if !is_sqlite_path(history_file) {
        return None;
    }
    let path = history_file.with_extension(suffix);
    let file = open_existing_lock_file(&path).ok()?;
    match try_lock_exclusive(file) {
        Ok(_) => None,
        Err(err) if err.kind() == io::ErrorKind::WouldBlock => read_owner(&path),
        Err(_) => None,
    }
}

#[cfg(unix)]
fn open_existing_lock_file(path: &Path) -> io::Result<fs::File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
}

#[cfg(not(unix))]
fn open_existing_lock_file(path: &Path) -> io::Result<fs::File> {
    OpenOptions::new().read(true).write(true).open(path)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn turn_lease_drop_unlocks_a_shared_open_file_description() {
        let root = std::env::temp_dir().join(format!("turn-lease-drop-{}", std::process::id()));
        let history = root.join("session.sqlite");
        let lease = TurnLease::acquire(&history, "session").unwrap();
        // A duplicate shares the lock just like a descriptor inherited by
        // a child that has forked but has not yet executed.
        let duplicate = lease._lease._lock.file.try_clone().unwrap();
        assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Held);
        drop(lease);
        assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Free);
        drop(duplicate);
        fs::remove_dir_all(root).unwrap();
    }
}
