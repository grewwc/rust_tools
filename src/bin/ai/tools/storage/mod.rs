#[cfg(unix)]
use libc::{LOCK_EX, LOCK_UN, flock};
use std::fs;
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use aios_kernel::process_registry::{ProcessRegistry, kill_pgids};

pub(crate) mod changes;
pub(crate) mod command_runner;
pub(crate) mod command_session;
pub(in crate::ai) mod decision_receipts;
pub(crate) mod file_store;
pub(crate) mod memory_index;
pub(crate) mod memory_store;
pub(crate) mod mutation_log;
pub(crate) mod overflow_cache;
pub(crate) mod rag_store;
pub(crate) mod read_registry;
pub(crate) mod temp_registry;
pub(crate) mod text_utils;
pub(crate) mod token_usage_store;

/// Serializes in-process operations across all memory files.
static MEMORY_FILE_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

/// Runs a memory operation under the process mutex, with best-effort Unix flock.
pub(crate) fn with_memory_file_lock<F, T>(path: &Path, f: F) -> Result<T, String>
where
    F: FnOnce() -> Result<T, String>,
{
    let _guard = MEMORY_FILE_LOCK
        .lock()
        .map_err(|e| format!("Failed to acquire memory file lock: {}", e))?;

    #[cfg(unix)]
    {
        if let Ok(file) = fs::OpenOptions::new().write(true).open(path) {
            unsafe {
                flock(file.as_raw_fd(), LOCK_EX);
            }
            let result = f();
            unsafe {
                flock(file.as_raw_fd(), LOCK_UN);
            }
            return result;
        }
    }

    // Non-Unix platforms and failed opens rely on the process mutex alone.
    f()
}

/// Process-wide owner of the kernel `ProcessRegistry`. The registry is a plain
/// value with no global state of its own, so the harness keeps one instance for
/// the lifetime of the process. It stays memory-only (a pgid is meaningful only
/// while this process lives) and is keyed by `session_id`, because registration
/// happens inside a turn while cleanup happens outside it.
static PROCESS_REGISTRY: LazyLock<Mutex<ProcessRegistry>> =
    LazyLock::new(|| Mutex::new(ProcessRegistry::new()));

/// Runs `f` with the process-wide process registry. A poisoned lock is
/// recovered: the registry is in-memory bookkeeping only.
pub(crate) fn with_process_registry<T>(f: impl FnOnce(&mut ProcessRegistry) -> T) -> T {
    let mut registry = PROCESS_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut registry)
}

/// Removes the session's registered background process groups and signals them
/// (SIGTERM, then SIGKILL). Returns the number of groups found alive before
/// signalling. The registry lock is dropped before the SIGTERM grace period so
/// other registry users are not blocked for that long.
pub(crate) fn kill_session_processes(session_id: &str) -> usize {
    let pgids = with_process_registry(|registry| registry.take_session(session_id));
    kill_pgids(&pgids)
}
