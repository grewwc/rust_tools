use std::{
    collections::VecDeque,
    fs, io,
    marker::PhantomData,
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{LazyLock, Mutex, MutexGuard},
    time::Duration,
};

use rusqlite::{Connection, Error as RusqliteError, ErrorCode, OpenFlags};

// SQLite keeps a WAL file at its high-water mark and reuses the space after a
// checkpoint, so a single large write would leave the extra bytes allocated for
// the life of the session. Limit the retained file to roughly one default
// auto-checkpoint cycle (1000 pages of 4 KiB): SQLite truncates a larger WAL on
// the first commit after a checkpoint resets it, without discarding that
// commit's frames.
pub(super) const HISTORY_WAL_SIZE_LIMIT_BYTES: i64 = 4 * 1024 * 1024;

// Pooling history connections amortizes `Connection::open` + PRAGMA setup
// and reuses `prepare_cached`'s statement cache across calls.
//
// Safety:
// - The pools are shared by all threads, but a connection is removed from the
//   pool under its mutex before use and returned only when idle, so no two
//   callers ever use the same `Connection` concurrently. `HistoryConnection` is
//   `!Send`, so a checked-out handle cannot migrate to another thread either.
// - Read paths do not hold the per-session `Mutex` (concurrent writers still write
//   through their own connections). Each read uses a new transaction or statement
//   snapshot, so caching a connection does not pin an earlier read snapshot.
// - The `(dev, ino, len)` fingerprint has a single job: verify before reuse that
//   the underlying file was not renamed/replaced wholesale. File replacement
//   operations (rollback/reset) change the inode, in which case we drop
//   the old connection and reopen, matching the semantics of opening a fresh one.
//
// Both pools are bounded per process, never per thread: the runtime runs many
// worker threads, and a per-thread bound multiplies by the thread count until
// the process exhausts its descriptor limit. Each idle SQLite connection pins
// its database file and, once it has touched the WAL, its `-wal`/`-shm`
// sidecars too.
const MAX_CACHED_WRITE_CONNS: usize = 8;
const MAX_CACHED_READ_CONNS: usize = 4;

static CACHED_WRITE_CONNS: LazyLock<Mutex<VecDeque<CachedWriteConn>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
static CACHED_READ_CONNS: LazyLock<Mutex<VecDeque<CachedHistoryConn>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));

fn cache_lock<T>(cache: &'static LazyLock<Mutex<T>>) -> MutexGuard<'static, T> {
    // A panic while holding the lock must not disable caching for the rest of
    // the process; the cached connections themselves remain valid.
    cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct CachedHistoryConn {
    path: PathBuf,
    fingerprint: FileFingerprint,
    conn: Connection,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileFingerprint {
    dev: u64,
    ino: u64,
    len: u64,
}

#[cfg(unix)]
fn file_fingerprint(metadata: &fs::Metadata) -> FileFingerprint {
    use std::os::unix::fs::MetadataExt;
    FileFingerprint {
        dev: metadata.dev(),
        ino: metadata.ino(),
        len: metadata.len(),
    }
}

#[cfg(not(unix))]
fn file_fingerprint(metadata: &fs::Metadata) -> FileFingerprint {
    FileFingerprint {
        dev: 0,
        ino: 0,
        len: metadata.len(),
    }
}

struct CachedWriteConn {
    path: PathBuf,
    identity: FileIdentity,
    conn: Connection,
}

/// Identity that changes only when the path is replaced by a different file.
///
/// The read cache also fingerprints `len`, because a read connection must
/// reconnect when another process checkpoints. A write connection's own
/// commits can change the length, so it only tracks device/inode; otherwise
/// every checkpoint would discard a perfectly usable connection.
#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

#[cfg(unix)]
fn file_identity(metadata: &fs::Metadata) -> Option<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    Some(FileIdentity {
        dev: metadata.dev(),
        ino: metadata.ino(),
    })
}

#[cfg(not(unix))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity;

#[cfg(not(unix))]
fn file_identity(_metadata: &fs::Metadata) -> Option<FileIdentity> {
    // Without a stable inode, a cached write connection could keep writing to
    // a file that was replaced at the same path. Preserve fresh-connection
    // semantics on those platforms.
    None
}

/// A connection checked out from the process-wide write pool.
///
/// It dereferences to [`Connection`], so call sites keep using the normal
/// rusqlite API. Dropping it rolls back any open transaction and returns the
/// connection to the cache if the file identity still matches; a failed rollback
/// or identity check closes it.
pub(super) struct HistoryConnection {
    path: PathBuf,
    identity: Option<FileIdentity>,
    conn: Option<Connection>,
    // The pool is shared, but the checked-out handle stays on the thread that
    // took it so callers can never hold one across threads.
    _not_send: PhantomData<Rc<()>>,
}

impl HistoryConnection {
    /// Close the database instead of returning it to the cache. Replacement
    /// paths (`rename`/Online Backup) require the file to have no open users.
    pub(super) fn close(mut self) {
        self.conn = None;
    }
}

impl Deref for HistoryConnection {
    type Target = Connection;

    fn deref(&self) -> &Self::Target {
        self.conn
            .as_ref()
            .expect("history connection is present until drop")
    }
}

impl DerefMut for HistoryConnection {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.conn
            .as_mut()
            .expect("history connection is present until drop")
    }
}

impl Drop for HistoryConnection {
    fn drop(&mut self) {
        let Some(conn) = self.conn.take() else {
            return;
        };
        let Some(identity) = self.identity else {
            return;
        };
        // A transaction left open by an early return must not leak into the
        // next user of this connection.
        if !conn.is_autocommit() && conn.execute_batch("ROLLBACK").is_err() {
            return;
        }
        let Ok(metadata) = fs::metadata(&self.path) else {
            return;
        };
        let Some(current_identity) = file_identity(&metadata) else {
            return;
        };
        if current_identity != identity {
            return;
        }
        let mut evicted = Vec::new();
        {
            let mut slot = cache_lock(&CACHED_WRITE_CONNS);
            // Keep at most one pooled connection per path so one session
            // cannot pin several descriptors.
            slot.retain(|entry| entry.path != self.path);
            while slot.len() >= MAX_CACHED_WRITE_CONNS {
                if let Some(entry) = slot.pop_front() {
                    evicted.push(entry);
                }
            }
            slot.push_back(CachedWriteConn {
                path: std::mem::take(&mut self.path),
                identity,
                conn,
            });
        }
        // Close evicted connections after releasing the pool lock.
        drop(evicted);
    }
}

fn take_cached_write_conn(path: &Path, identity: FileIdentity) -> Option<Connection> {
    let mut slot = cache_lock(&CACHED_WRITE_CONNS);
    let mut found = None;
    while let Some(index) = slot
        .iter()
        .position(|entry| entry.path == path && entry.identity == identity)
    {
        let entry = slot.remove(index).expect("index came from position");
        if entry.conn.is_autocommit() {
            found = Some(entry.conn);
            break;
        }
    }
    // Drop stale or unusable entries for this path.
    slot.retain(|entry| entry.path != path);
    found
}

/// Close every pooled write connection for `path`, on every thread.
///
/// Callers use this before publishing, replacing, or discarding a database file.
/// A cached handle keeps the `-wal`/`-shm` sidecars on disk and keeps the inode
/// alive after the path is removed; closing it later also unlinks the `-wal`
/// path by name, which by then can belong to a different database at the same
/// path. Closing while the caller still controls the path keeps that harmless.
pub(in crate::ai) fn close_cached_write_conn(path: &Path) {
    let mut slot = cache_lock(&CACHED_WRITE_CONNS);
    slot.retain(|entry| entry.path != path);
}

pub(super) fn open_history_db(path: &Path) -> Result<HistoryConnection, io::Error> {
    open_history_db_with_busy_timeout(path, Duration::from_secs(5))
}

pub(super) fn open_history_db_with_busy_timeout(
    path: &Path,
    busy_timeout: Duration,
) -> Result<HistoryConnection, io::Error> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    // This function is synchronous and is reused via `?` by async callers (the
    // compaction read/write paths). It must therefore never retry with a blocking
    // sleep — that would stall a tokio worker. Transient I/O failures (such as
    // SQLITE_IOERR_FSTAT when concurrently opening the WAL for the first time) are
    // reported as `WouldBlock`, as are all busy, locked, and system-I/O errors,
    // and left to the async call site's
    // non-blocking retry loop (`tokio::time::sleep`); purely synchronous call sites
    // rely on SQLite's own busy_timeout. Other errors propagate unchanged.
    try_open_history_db(path, busy_timeout)
}

fn try_open_history_db(
    path: &Path,
    busy_timeout: Duration,
) -> Result<HistoryConnection, io::Error> {
    let path_owned = path.to_path_buf();
    let identity = fs::metadata(path)
        .ok()
        .and_then(|metadata| file_identity(&metadata));
    let cached = match identity {
        Some(identity) => take_cached_write_conn(path, identity).map(|conn| (conn, identity)),
        None => {
            close_cached_write_conn(path);
            None
        }
    };
    let (conn, identity) = match cached {
        Some((conn, identity)) => (conn, Some(identity)),
        None => {
            let conn = fresh_connection(path, busy_timeout)?;
            let identity = fs::metadata(path)
                .ok()
                .and_then(|metadata| file_identity(&metadata));
            (conn, identity)
        }
    };
    conn.busy_timeout(busy_timeout)
        .map_err(|error| sqlite_error(path, "set busy_timeout", error))?;
    Ok(HistoryConnection {
        path: path_owned,
        identity,
        conn: Some(conn),
        _not_send: PhantomData,
    })
}

fn fresh_connection(path: &Path, busy_timeout: Duration) -> Result<Connection, io::Error> {
    let conn = Connection::open(path).map_err(|error| sqlite_error(path, "open", error))?;
    conn.busy_timeout(busy_timeout)
        .map_err(|error| sqlite_error(path, "set busy_timeout", error))?;
    conn.pragma_update(None, "journal_mode", "WAL")
        .map_err(|error| sqlite_error(path, "set journal_mode=WAL", error))?;
    conn.pragma_update(None, "journal_size_limit", HISTORY_WAL_SIZE_LIMIT_BYTES)
        .map_err(|error| sqlite_error(path, "set journal_size_limit", error))?;
    Ok(conn)
}

/// Runs a read-only operation on a cached history connection. Connections come
/// from a small process-wide pool and automatically reconnect when the
/// underlying file's inode/size changes (rollback/reset and other
/// replacement operations), giving the same semantics as opening a fresh
/// connection each time while saving the per-turn open + PRAGMA and statement
/// recompilation costs.
///
/// Note: borrowed data must not escape the closure; the connection returns to
/// the pool when the call ends. Intended only for hot-path read-only queries.
pub(super) fn with_cached_read_conn<T>(
    path: &Path,
    busy_timeout: Duration,
    op: impl FnOnce(&mut Connection) -> io::Result<T>,
) -> Result<T, io::Error> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let metadata = fs::metadata(path)
        .map_err(|error| io::Error::other(format!("metadata {}: {error}", path.display())))?;
    let fingerprint = file_fingerprint(&metadata);
    let path_owned = path.to_path_buf();

    let conn = match take_cached_read_conn(&path_owned, fingerprint) {
        Some(conn) => conn,
        None => fresh_connection(&path_owned, busy_timeout)?,
    };
    let mut checked_out = ReadConnGuard {
        entry: Some(CachedHistoryConn {
            path: path_owned,
            fingerprint,
            conn,
        }),
    };
    let cached = checked_out
        .entry
        .as_mut()
        .expect("read connection just initialized");
    op(&mut cached.conn)
}

fn take_cached_read_conn(path: &Path, fingerprint: FileFingerprint) -> Option<Connection> {
    let mut slot = cache_lock(&CACHED_READ_CONNS);
    let index = slot
        .iter()
        .position(|entry| entry.path == path && entry.fingerprint == fingerprint)?;
    Some(slot.remove(index).expect("index came from position").conn)
}

/// Returns the checked-out connection to the read pool, including on panic, so
/// a failed query does not throw away a usable handle.
struct ReadConnGuard {
    entry: Option<CachedHistoryConn>,
}

impl Drop for ReadConnGuard {
    fn drop(&mut self) {
        let Some(entry) = self.entry.take() else {
            return;
        };
        // A transaction left open by an early return must not leak into the
        // next user of this connection.
        if !entry.conn.is_autocommit() && entry.conn.execute_batch("ROLLBACK").is_err() {
            return;
        }
        let mut evicted = Vec::new();
        {
            let mut slot = cache_lock(&CACHED_READ_CONNS);
            slot.retain(|cached| cached.path != entry.path);
            while slot.len() >= MAX_CACHED_READ_CONNS {
                if let Some(old) = slot.pop_front() {
                    evicted.push(old);
                }
            }
            slot.push_back(entry);
        }
        // Close evicted connections after releasing the pool lock.
        drop(evicted);
    }
}

/// Classifies a rusqlite error for every history SQLite caller: the session
/// store and the task evidence sidecar share this one mapping.
///
/// Only kinds a caller acts on are distinguished. `WouldBlock` marks transient
/// failures (busy, locked, and system I/O such as `SQLITE_IOERR_FSTAT` while a
/// sibling database first opens its WAL) that the async callers retry with a
/// bounded backoff. `InvalidData` marks a malformed database image or a value
/// rusqlite could not decode; the task evidence reader quarantines its sidecar
/// on this kind. Everything else, including read-only and constraint failures,
/// is `Other`: a retry cannot fix it and it does not imply corrupt data.
pub(in crate::ai) fn sqlite_error_kind(error: &RusqliteError) -> io::ErrorKind {
    // `SqlInputError` is a prepare-time failure that also locates the offending
    // token. rusqlite only wraps generic `SQLITE_ERROR` this way, so it resolves
    // to `Other` unless that changes.
    let code = match error {
        RusqliteError::SqliteFailure(inner, _)
        | RusqliteError::SqlInputError { error: inner, .. } => Some(inner.code),
        _ => None,
    };
    match code {
        Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked | ErrorCode::SystemIoFailure) => {
            io::ErrorKind::WouldBlock
        }
        Some(ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase) => io::ErrorKind::InvalidData,
        _ if matches!(
            error,
            RusqliteError::FromSqlConversionFailure(..)
                | RusqliteError::InvalidColumnIndex(..)
                | RusqliteError::InvalidColumnName(..)
                | RusqliteError::InvalidColumnType(..)
        ) =>
        {
            io::ErrorKind::InvalidData
        }
        _ => io::ErrorKind::Other,
    }
}

pub(super) fn sqlite_error(path: &Path, operation: &str, error: RusqliteError) -> io::Error {
    let kind = sqlite_error_kind(&error);
    let detail = match &error {
        RusqliteError::SqliteFailure(inner, message) => {
            let message = message
                .as_deref()
                .map(|message| format!("; message={message}"))
                .unwrap_or_default();
            format!(
                "SQLite {operation} failed for {}: {error}; code={:?}; extended_code={}{}",
                path.display(),
                inner.code,
                inner.extended_code,
                message
            )
        }
        _ => format!("SQLite {operation} failed for {}: {error}", path.display()),
    };
    io::Error::new(kind, detail)
}

/// Read-only metadata for the session list; enumerating must not create
/// directories, initialize the database, or switch the journal mode.
pub(super) fn open_history_db_read_only(path: &Path) -> Result<Connection, io::Error> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|error| io::Error::other(error.to_string()))?;
    conn.busy_timeout(Duration::from_secs(5))
        .map_err(|error| io::Error::other(error.to_string()))?;
    Ok(conn)
}
