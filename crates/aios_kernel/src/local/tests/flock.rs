use super::*;
#[cfg(unix)]
use crate::flock::with_session_state_lock_until;
use crate::flock::{
    FlockGuard, FlockMode, SessionOpenLease, SessionWorkLease, TurnLease, TurnLeaseProbe,
    delete_session_state_lock, is_sqlite_path, probe_session_work_lease, probe_turn_lease,
    remove_session_state_lock_entry, session_state_lock_path, session_work_lease_owner,
    turn_lease_owner, with_flock, with_session_state_lock,
};
use std::fs;
use std::io;
use std::path::PathBuf;
#[cfg(unix)]
use std::time::{Duration, Instant};

fn temp_root(name: &str) -> PathBuf {
    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "aios_flock_{}_{}_{nanos}_{seq}",
        name,
        std::process::id()
    ));
    std::fs::create_dir_all(&root).expect("create temp root");
    root
}

/// Poll `probe` until it reports `expected` or the deadline passes, then return
/// the last observation so the caller can still assert on it.
///
/// `flock` release on `close()` is not always visible to a probe issued on the
/// very next syscalls: on this kernel a probe right after the holder is dropped
/// can transiently report the lock as still held (reproduced in a standalone
/// binary without any of this crate's code, roughly once per 300k iterations
/// under parallel load), and any intervening syscall clears it. Polling keeps
/// the assertion meaningful (a genuinely leaked lock never clears and fails)
/// without letting the transient flake the suite.
#[cfg(unix)]
fn settle<R: PartialEq + std::fmt::Debug>(mut probe: impl FnMut() -> R, expected: R) -> R {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let observed = probe();
        if observed == expected || Instant::now() >= deadline {
            return observed;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn is_sqlite_path_classifies_shared_databases_and_preserved_artifacts() {
    assert!(is_sqlite_path(std::path::Path::new("/h/session.sqlite")));
    assert!(is_sqlite_path(std::path::Path::new("/h/session.db")));
    // Hard-timeout recovery appends this suffix; the artifact is still a database.
    assert!(is_sqlite_path(std::path::Path::new(
        "/h/child.sqlite.timeout-preserved"
    )));
    assert!(!is_sqlite_path(std::path::Path::new("/h/session.txt")));
    assert!(!is_sqlite_path(std::path::Path::new(
        "/h/session.sqlite.bak"
    )));
    assert!(!is_sqlite_path(std::path::Path::new("/h/sqlite")));
}

#[cfg(unix)]
#[test]
fn second_acquire_fails_until_first_is_dropped() {
    let root = temp_root("turn_drop");
    let history = root.join("session-a.sqlite");
    let first = TurnLease::acquire(&history, "session-a").expect("first lease");
    let err = TurnLease::acquire(&history, "session-a").expect_err("second lease must fail");
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    assert!(err.to_string().contains("already owned"));
    drop(first);
    assert!(
        settle(|| TurnLease::acquire(&history, "session-a").is_ok(), true),
        "lease after drop"
    );
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn different_sessions_do_not_block_each_other() {
    let root = temp_root("turn_independent");
    let first =
        TurnLease::acquire(&root.join("session-a.sqlite"), "session-a").expect("first lease");
    let second = TurnLease::acquire(&root.join("session-b.sqlite"), "session-b")
        .expect("second session lease");
    drop(first);
    drop(second);
    fs::remove_dir_all(&root).ok();
}

#[test]
fn acquire_for_history_skips_non_sqlite_files() {
    let root = temp_root("acquire_for_history");
    let blob = root.join("child.blob");
    assert!(
        TurnLease::acquire_for_history(&blob, "child")
            .unwrap()
            .is_none()
    );
    assert!(
        SessionOpenLease::acquire_for_history(&blob, "child")
            .unwrap()
            .is_none(),
        "subagent-private blobs are single-writer by construction"
    );
    assert!(
        !root.join("child.turn.lock").exists(),
        "no lease means no lock file"
    );
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn acquire_for_history_leases_sqlite_files() {
    let root = temp_root("acquire_for_history_sqlite");
    let lease = TurnLease::acquire_for_history(&root.join("s.sqlite"), "s")
        .unwrap()
        .expect("sqlite histories are leased");
    drop(lease);
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn second_open_lease_fails_until_first_is_dropped() {
    let root = temp_root("open_drop");
    let history = root.join("session-a.sqlite");
    let first = SessionOpenLease::acquire(&history, "session-a").expect("first open lease");
    let err = SessionOpenLease::acquire(&history, "session-a").expect_err("second open must fail");
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    assert!(err.to_string().contains("open in another terminal"));
    drop(first);
    assert!(
        settle(
            || SessionOpenLease::acquire(&history, "session-a").is_ok(),
            true
        ),
        "open after drop"
    );
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn turn_and_open_leases_are_independent() {
    let root = temp_root("turn_open");
    let history = root.join("session-a.sqlite");
    let open = SessionOpenLease::acquire(&history, "session-a").expect("open lease");
    let turn = TurnLease::acquire(&history, "session-a").expect("turn lease beside open");
    drop(turn);
    drop(open);
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn work_lease_is_independent_of_turn_lease() {
    let root = temp_root("work_turn");
    let history = root.join("session-a.sqlite");
    let turn = TurnLease::acquire(&history, "session-a").expect("turn lease");
    let work = SessionWorkLease::acquire(&history, "session-a").expect("work lease");
    assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Held);
    assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Held);
    drop(turn);
    assert_eq!(
        settle(|| probe_turn_lease(&history), TurnLeaseProbe::Free),
        TurnLeaseProbe::Free
    );
    assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Held);
    drop(work);
    assert_eq!(
        settle(|| probe_session_work_lease(&history), TurnLeaseProbe::Free),
        TurnLeaseProbe::Free
    );
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn work_lease_probe_distinguishes_free_held_and_unknown() {
    let root = temp_root("work_probe");
    let history = root.join("session-a.sqlite");
    let lock = history.with_extension("work.lock");
    assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Free);
    assert!(!lock.exists(), "probing must not create a missing lock");

    let lease = SessionWorkLease::acquire(&history, "session-a").expect("work lease");
    assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Held);
    drop(lease);
    assert_eq!(
        settle(|| probe_session_work_lease(&history), TurnLeaseProbe::Free),
        TurnLeaseProbe::Free
    );

    fs::remove_file(&lock).expect("remove free lock");
    fs::create_dir(&lock).expect("make lock unprobeable");
    assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Unknown);
    fs::remove_dir_all(&root).expect("remove test root");
}

#[cfg(unix)]
#[test]
fn retrying_work_lease_reports_a_held_lease_and_acquires_a_free_one() {
    let root = temp_root("work_retry");
    let history = root.join("session-a.sqlite");
    let lease = SessionWorkLease::acquire(&history, "session-a").expect("work lease");
    let err = SessionWorkLease::acquire_retrying(&history, "session-a")
        .expect_err("a held work lease must not be stolen");
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    drop(lease);
    let retried =
        SessionWorkLease::acquire_retrying(&history, "session-a").expect("free work lease");
    drop(retried);
    fs::remove_dir_all(&root).expect("remove test root");
}

#[cfg(unix)]
#[test]
fn probe_reports_a_held_turn_lease_without_touching_it() {
    let root = temp_root("owner_probe");
    let history = root.join("session-a.sqlite");
    fs::write(&history, b"").expect("history file");
    let lock = history.with_extension("turn.lock");
    assert_eq!(turn_lease_owner(&history), None);
    assert!(
        !lock.exists(),
        "an idle probe must not create the lock file"
    );
    let lease = TurnLease::acquire(&history, "session-a").expect("lease");
    assert_eq!(
        turn_lease_owner(&history),
        Some(std::process::id().to_string())
    );
    drop(lease);
    assert_eq!(settle(|| turn_lease_owner(&history), None), None);
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn session_activity_probe_distinguishes_free_held_and_unknown() {
    let root = temp_root("turn_probe");
    let history = root.join("session-a.sqlite");
    let lock = history.with_extension("turn.lock");
    assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Free);
    assert!(!lock.exists(), "probing must not create a missing lock");

    let lease = TurnLease::acquire(&history, "session-a").expect("lease");
    let owner = fs::read(&lock).expect("owner");
    assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Held);
    assert_eq!(fs::read(&lock).expect("unmodified owner"), owner);
    for marker in ["", "not-a-pid", "0"] {
        fs::write(&lock, marker).expect("unreadable owner marker");
        assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Held);
        assert_eq!(
            TurnLease::acquire(&history, "session-a")
                .expect_err("probe must not release the live lease")
                .kind(),
            io::ErrorKind::WouldBlock
        );
    }
    fs::write(&lock, owner).expect("restore owner");
    drop(lease);
    assert_eq!(
        settle(|| probe_turn_lease(&history), TurnLeaseProbe::Free),
        TurnLeaseProbe::Free
    );

    fs::remove_file(&lock).expect("remove free lock");
    fs::create_dir(&lock).expect("make lock unprobeable");
    assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Unknown);
    fs::remove_dir_all(&root).expect("remove test root");
}

#[cfg(unix)]
#[test]
fn work_lease_owner_reports_the_parked_foreground() {
    let root = temp_root("work_owner");
    let history = root.join("session-a.sqlite");
    assert_eq!(session_work_lease_owner(&history), None);
    let work = SessionWorkLease::acquire(&history, "session-a").expect("work lease");
    assert_eq!(
        session_work_lease_owner(&history),
        Some(std::process::id().to_string())
    );
    drop(work);
    assert_eq!(settle(|| session_work_lease_owner(&history), None), None);
    fs::remove_dir_all(&root).ok();
}

// ---- non-Unix: no OS file lock, every lease fails closed ----

#[cfg(not(unix))]
#[test]
fn leases_are_unsupported_without_an_os_file_lock() {
    let root = temp_root("unsupported_leases");
    let history = root.join("session-a.sqlite");
    let errors = [
        TurnLease::acquire(&history, "session-a").expect_err("turn lease"),
        SessionOpenLease::acquire(&history, "session-a").expect_err("open lease"),
        SessionWorkLease::acquire(&history, "session-a").expect_err("work lease"),
        // Only WouldBlock is retried; Unsupported is returned at once.
        SessionWorkLease::acquire_retrying(&history, "session-a").expect_err("retrying work lease"),
        TurnLease::acquire_for_history(&history, "session-a").expect_err("sqlite turn lease"),
        SessionOpenLease::acquire_for_history(&history, "session-a")
            .expect_err("sqlite open lease"),
    ];
    for error in errors {
        assert_eq!(
            error.kind(),
            io::ErrorKind::Unsupported,
            "unexpected: {error}"
        );
    }
    fs::remove_dir_all(&root).ok();
}

#[cfg(not(unix))]
#[test]
fn probes_cannot_classify_an_existing_lock_without_an_os_file_lock() {
    let root = temp_root("unsupported_probes");
    let history = root.join("session-a.sqlite");
    // A missing lock file needs no probe and is still classified as free.
    assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Free);
    assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Free);
    assert_eq!(turn_lease_owner(&history), None);
    assert_eq!(session_work_lease_owner(&history), None);

    // An existing lock file cannot be probed: ownership stays unknown and no
    // owner is ever reported, even when the file carries a pid marker.
    let owner = std::process::id().to_string();
    fs::write(history.with_extension("turn.lock"), &owner).expect("turn lock");
    fs::write(history.with_extension("work.lock"), &owner).expect("work lock");
    assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Unknown);
    assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Unknown);
    assert_eq!(turn_lease_owner(&history), None);
    assert_eq!(session_work_lease_owner(&history), None);
    fs::remove_dir_all(&root).ok();
}

// ---- per-path session state lock ----

#[test]
fn session_state_lock_runs_operation_and_manages_its_lock_file() {
    let root = temp_root("state_basic");
    let history = root.join("session-a.sqlite");
    let lock_path = session_state_lock_path(&history);
    assert_eq!(
        lock_path,
        root.join(".session-a.sqlite.state.lock"),
        "lock file sits beside the history file"
    );
    assert!(!lock_path.exists());

    let value = with_session_state_lock(&history, || {
        assert!(
            lock_path.exists(),
            "lock file exists inside the critical section"
        );
        Ok(42)
    })
    .unwrap();
    assert_eq!(value, 42);

    // The flock is released when the guard is dropped: a second holder succeeds.
    with_session_state_lock(&history, || Ok(())).unwrap();

    delete_session_state_lock(&history).unwrap();
    assert!(!lock_path.exists());
    // Deleting a missing lock file is fine, and reclaiming the map entry is safe.
    delete_session_state_lock(&history).unwrap();
    remove_session_state_lock_entry(&history);
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn session_state_lock_until_times_out_when_another_holder_owns_the_flock() {
    use std::os::fd::AsRawFd;
    let root = temp_root("state_timeout");
    let history = root.join("session-a.sqlite");
    let lock_path = session_state_lock_path(&history);
    let holder = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(&lock_path)
        .unwrap();
    // flock is per open file description, so this handle blocks the helper's own
    // open+lock attempt exactly like another process would.
    assert_eq!(
        unsafe { libc::flock(holder.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );

    let deadline = Instant::now() + Duration::from_millis(40);
    let err = with_session_state_lock_until(&history, deadline, || Ok(()))
        .expect_err("a held flock must not be stolen");
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    assert!(err.to_string().contains("timed out"), "unexpected: {err}");

    drop(holder);
    with_session_state_lock_until(&history, Instant::now() + Duration::from_secs(2), || Ok(()))
        .expect("the lock is free again once the holder closes");
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn session_state_lock_serializes_concurrent_operations() {
    let root = temp_root("state_serial");
    let history = root.join("session-a.sqlite");
    let inside = std::sync::Arc::new(AtomicU64::new(0));
    let workers: Vec<_> = (0..4)
        .map(|_| {
            let history = history.clone();
            let inside = inside.clone();
            std::thread::spawn(move || {
                with_session_state_lock(&history, || {
                    assert_eq!(
                        inside.fetch_add(1, Ordering::SeqCst),
                        0,
                        "another operation is already inside the critical section"
                    );
                    std::thread::sleep(Duration::from_millis(15));
                    inside.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap();
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    fs::remove_dir_all(&root).ok();
}

// ---- generic flock guard ----

#[test]
fn with_flock_creates_missing_parents_and_releases_after_an_error() {
    let root = temp_root("with_flock_error");
    let lock_path = root.join("nested/dir/ops.lock");
    let err = with_flock(&lock_path, FlockMode::Exclusive, || -> io::Result<()> {
        assert!(
            lock_path.exists(),
            "lock file exists inside the critical section"
        );
        Err(io::Error::new(io::ErrorKind::Other, "operation failed"))
    })
    .expect_err("the operation's error is returned unchanged");
    assert_eq!(err.to_string(), "operation failed");
    // The lock was released on the error path: a second holder succeeds at once.
    assert_eq!(
        with_flock(&lock_path, FlockMode::Exclusive, || Ok(7)).unwrap(),
        7
    );
    fs::remove_dir_all(&root).ok();
}

#[test]
fn with_flock_propagates_acquisition_failures_without_running_the_operation() {
    let root = temp_root("with_flock_open_error");
    fs::write(root.join("not-a-dir"), b"").expect("regular file");
    let ran = AtomicU64::new(0);
    with_flock(
        &root.join("not-a-dir/ops.lock"),
        FlockMode::Exclusive,
        || {
            ran.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .expect_err("a lock file cannot be created below a regular file");
    assert_eq!(ran.load(Ordering::SeqCst), 0, "operation must not run");
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn exclusive_guard_blocks_other_holders_until_dropped() {
    let root = temp_root("flock_guard_exclusive");
    let lock_path = root.join("ops.lock");
    // The holder locks a write-only descriptor, the way the memory file lock does.
    let holder = FlockGuard::lock(
        fs::OpenOptions::new()
            .write(true)
            .create(true)
            .open(&lock_path)
            .unwrap(),
        FlockMode::Exclusive,
    )
    .unwrap();
    let contender = |mode| {
        FlockGuard::try_lock(
            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&lock_path)
                .unwrap(),
            mode,
        )
    };
    for mode in [FlockMode::Exclusive, FlockMode::Shared] {
        let err = contender(mode).expect_err("a held exclusive lock must not be stolen");
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    }
    drop(holder);
    assert!(
        settle(|| contender(FlockMode::Exclusive).is_ok(), true),
        "lock after drop"
    );
    fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn shared_guards_coexist_and_exclude_an_exclusive_one() {
    let root = temp_root("flock_guard_shared");
    let lock_path = root.join("ops.lock");
    let open = || {
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&lock_path)
            .unwrap()
    };
    let first = FlockGuard::try_lock(open(), FlockMode::Shared).unwrap();
    let second = FlockGuard::try_lock(open(), FlockMode::Shared).unwrap();
    let err = FlockGuard::try_lock(open(), FlockMode::Exclusive)
        .expect_err("an exclusive lock must wait for shared holders");
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    drop(first);
    drop(second);
    assert!(
        settle(
            || FlockGuard::try_lock(open(), FlockMode::Exclusive).is_ok(),
            true
        ),
        "exclusive lock after the shared holders are dropped"
    );
    fs::remove_dir_all(&root).ok();
}
