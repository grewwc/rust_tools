//! Session-scoped background process-group registry (in-memory only).
//!
//! Commands run through `execute_command` may leave resident services behind
//! (`python app.py &` starting Flask, for example): once the foreground command
//! returns, that service survives as an orphan. This registry records the pgids
//! of those leftover process groups per `session_id` so the session end can
//! `killpg` them in one sweep.
//!
//! Key design points:
//! - **Memory only, never persisted.** A pgid is meaningful only while this
//!   process is alive; once it exits the OS may reuse the same number for an
//!   unrelated process, and a stale `killpg` would then hit the wrong target.
//! - **Keyed by `session_id`**, not by a temp-dir path: registration happens
//!   inside a turn (driver context present) while cleanup happens outside it,
//!   and the two resolve different paths.
//! - **No global state.** The registry is a plain value; the owner decides its
//!   lifetime (the agent harness keeps one process-wide instance behind a lock).

use crate::types::{FastMap, FastSet};

/// Owner key used when no session id is available (CLI helpers and tests). It
/// keeps such groups visible to `is_registered_pgid("", ..)` and
/// `kill_session("")` instead of dropping the registration on the floor.
const UNSCOPED_OWNER: &str = "__unscoped__";

fn owner_key(session_id: &str) -> &str {
    if session_id.is_empty() {
        UNSCOPED_OWNER
    } else {
        session_id
    }
}

/// session_id -> the set of background process-group pgids registered for it.
#[derive(Debug, Default)]
pub struct ProcessRegistry {
    sessions: FastMap<String, FastSet<u32>>,
}

impl ProcessRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a background process group. An empty `session_id` lands in the
    /// process-wide unscoped bucket, which `is_registered_pgid("", ..)` /
    /// `kill_session("")` still find. `pgid == 0` is ignored.
    pub fn register(&mut self, session_id: &str, pgid: u32) {
        if pgid == 0 {
            return;
        }
        let session_id = owner_key(session_id);
        self.sessions
            .entry(session_id.to_string())
            .or_default()
            .insert(pgid);
    }

    /// Remove one process group after its session has exited normally. Without
    /// this, a later `kill_session` could signal a recycled pgid.
    pub fn unregister(&mut self, session_id: &str, pgid: u32) {
        if pgid == 0 {
            return;
        }
        let session_id = owner_key(session_id);
        let empty = match self.sessions.get_mut(session_id) {
            Some(pgids) => {
                pgids.remove(&pgid);
                pgids.is_empty()
            }
            None => false,
        };
        if empty {
            self.sessions.remove(session_id);
        }
    }

    /// True when `pgid` is a registered background process group of `session_id`.
    ///
    /// Read-only probe used by the command sandbox to decide whether a
    /// `kill`/`pkill`/`killall` target may be signaled: only process groups this
    /// session started via `execute_command` / `command_session` are killable;
    /// everything else stays blocked.
    pub fn is_registered_pgid(&self, session_id: &str, pgid: u32) -> bool {
        if pgid == 0 {
            return false;
        }
        let session_id = owner_key(session_id);
        self.sessions
            .get(session_id)
            .is_some_and(|pgids| pgids.contains(&pgid))
    }

    /// Remove every group registered for `session_id` and return them, so the
    /// caller can signal them after dropping its own lock on the registry.
    pub fn take_session(&mut self, session_id: &str) -> Vec<u32> {
        let session_id = owner_key(session_id);
        match self.sessions.remove(session_id) {
            Some(set) => set.into_iter().collect(),
            None => Vec::new(),
        }
    }

    /// Remove the session's registered groups and signal them (SIGTERM, then
    /// SIGKILL). Returns the number of groups found alive before signalling;
    /// non-Unix returns zero.
    ///
    /// Prefer [`Self::take_session`] plus [`kill_pgids`] when the registry is
    /// shared behind a lock: this method holds `&mut self` across the SIGTERM
    /// grace period, which would block other registry users for that long.
    pub fn kill_session(&mut self, session_id: &str) -> usize {
        kill_pgids(&self.take_session(session_id))
    }
}

/// Signal each pgid with SIGTERM, wait briefly, then SIGKILL the survivors.
/// Returns the number of groups that were alive when first signalled; non-Unix
/// returns zero without signalling anything.
pub fn kill_pgids(pgids: &[u32]) -> usize {
    #[cfg(unix)]
    {
        let mut signaled = 0usize;
        let mut alive: Vec<i32> = Vec::new();
        for &pgid in pgids {
            // killpg semantics: the negated pgid addresses the whole group.
            let pg = -(pgid as libc::pid_t);
            // Count and SIGTERM only process groups that are still alive.
            if unsafe { libc::kill(pg, 0) } == 0 {
                unsafe {
                    let _ = libc::kill(pg, libc::SIGTERM);
                }
                alive.push(pg);
                signaled += 1;
            }
        }
        if alive.is_empty() {
            return 0;
        }
        // Give SIGTERM a moment to take effect, then SIGKILL any group still alive.
        std::thread::sleep(std::time::Duration::from_millis(200));
        for pg in alive {
            if unsafe { libc::kill(pg, 0) } == 0 {
                unsafe {
                    let _ = libc::kill(pg, libc::SIGKILL);
                }
            }
        }
        signaled
    }
    #[cfg(not(unix))]
    {
        let _ = pgids;
        0
    }
}
