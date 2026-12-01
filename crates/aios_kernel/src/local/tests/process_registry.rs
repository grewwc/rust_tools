use crate::process_registry::{kill_pgids, ProcessRegistry};

#[test]
fn register_keeps_unscoped_groups_and_ignores_zero_pgid() {
    let mut registry = ProcessRegistry::new();
    registry.register("", 123);
    assert!(registry.is_registered_pgid("", 123));
    registry.register("sess", 0);
    assert!(!registry.is_registered_pgid("sess", 0));
    registry.unregister("", 123);
    assert!(!registry.is_registered_pgid("", 123));
    assert_eq!(registry.kill_session("sess"), 0);
}

#[test]
fn kill_unknown_session_is_noop() {
    let mut registry = ProcessRegistry::new();
    assert_eq!(registry.kill_session("does-not-exist"), 0);
    assert!(registry.take_session("does-not-exist").is_empty());
}

#[test]
fn kill_session_consumes_entries() {
    // A pgid this high is very unlikely to be alive: kill(-pgid, 0) returns ESRCH,
    // so the signalled count is 0, but the entry must still be removed (the second
    // call returns 0 and the group is no longer registered).
    let mut registry = ProcessRegistry::new();
    registry.register("sess", 0x7FFF_FFF0);
    assert_eq!(registry.kill_session("sess"), 0);
    assert_eq!(registry.kill_session("sess"), 0);
    assert!(!registry.is_registered_pgid("sess", 0x7FFF_FFF0));
}

#[test]
fn unregister_removes_only_the_exited_group() {
    let mut registry = ProcessRegistry::new();
    registry.register("sess", 0x7FFF_FFF0);
    registry.register("sess", 0x7FFF_FFF1);
    registry.unregister("sess", 0x7FFF_FFF0);
    assert!(!registry.is_registered_pgid("sess", 0x7FFF_FFF0));
    assert!(registry.is_registered_pgid("sess", 0x7FFF_FFF1));
    let _ = registry.kill_session("sess");
}

#[test]
fn sessions_are_isolated_and_empty_ids_share_the_unscoped_bucket() {
    let mut registry = ProcessRegistry::new();
    registry.register("a", 100);
    registry.register("b", 200);
    assert!(!registry.is_registered_pgid("a", 200));
    assert!(!registry.is_registered_pgid("b", 100));
    // Removing the last group of a session drops the session entry entirely.
    registry.unregister("a", 100);
    assert!(!registry.is_registered_pgid("a", 100));
    assert_eq!(registry.take_session("a").len(), 0);
    assert_eq!(registry.take_session("b"), vec![200]);
}

#[test]
fn take_session_drains_without_signalling() {
    let mut registry = ProcessRegistry::new();
    registry.register("sess", 0x7FFF_FFF0);
    registry.register("sess", 0x7FFF_FFF1);
    let mut taken = registry.take_session("sess");
    taken.sort_unstable();
    assert_eq!(taken, vec![0x7FFF_FFF0, 0x7FFF_FFF1]);
    assert!(!registry.is_registered_pgid("sess", 0x7FFF_FFF0));
    assert!(registry.take_session("sess").is_empty());
    // Signalling a dead group through the free function is harmless.
    assert_eq!(kill_pgids(&[0x7FFF_FFF0]), 0);
}

#[cfg(unix)]
#[test]
fn kill_session_terminates_a_live_process_group() {
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    let mut child = Command::new("sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("spawn sleep in its own process group");
    let pgid = child.id();
    let mut registry = ProcessRegistry::new();
    registry.register("sess", pgid);
    assert!(registry.is_registered_pgid("sess", pgid));

    // The group is alive, so it is counted, receives SIGTERM, and is deregistered.
    assert_eq!(registry.kill_session("sess"), 1);
    assert!(!registry.is_registered_pgid("sess", pgid));

    let status = child.wait().expect("wait for the signalled child");
    assert!(
        !status.success(),
        "sleep must have been signalled instead of running to completion"
    );
}

#[cfg(unix)]
#[test]
fn take_session_then_kill_pgids_matches_kill_session() {
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    let mut child = Command::new("sleep")
        .arg("30")
        .process_group(0)
        .spawn()
        .expect("spawn sleep in its own process group");
    let pgid = child.id();
    let mut registry = ProcessRegistry::new();
    registry.register("sess", pgid);

    // Lock-free two-step: the registry is drained first, signalling happens after.
    let pgids = registry.take_session("sess");
    assert!(!registry.is_registered_pgid("sess", pgid));
    assert_eq!(kill_pgids(&pgids), 1);

    let status = child.wait().expect("wait for the signalled child");
    assert!(!status.success());
}
