use super::*;
use crate::primitives::{FutexAddr, FutexOps, IpcOps};
use crate::wait::{
    append_current_process_cancel_source, current_process_tool_cancel_futex,
    ensure_process_tool_cancel_futex, epoll_wait_many, epoll_wait_many_channels,
    wait_sources_for_channel_and_futex, EpollWaitManyOutcome, WaitManySource,
    TOOL_CANCEL_FUTEX_ENV,
};

#[test]
fn epoll_wait_many_channels_returns_ready_without_suspending() {
    let mut os = LocalOS::new();
    let root = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);
    let channel = os.channel_create(Some(root), 1, "task-ready".to_string());
    os.channel_send(Some(root), channel, "payload".to_string())
        .unwrap();

    let wait = epoll_wait_many_channels(
        &mut os,
        "task_wait:test-ready",
        &[channel.raw()],
        WaitPolicy::All,
        None,
    )
    .unwrap();

    assert_eq!(
        wait.ready_sources,
        vec![WaitManySource::Channel(channel.raw())]
    );
    assert!(wait.pending_sources.is_empty());
    assert!(!wait.suspended);
    assert!(wait.event_ids.is_empty());
}

#[test]
fn epoll_wait_many_channels_preserves_all_wait_suspension() {
    let mut os = LocalOS::new();
    let root = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);
    let channel_a = os.channel_create(Some(root), 1, "task-a".to_string());
    let channel_b = os.channel_create(Some(root), 1, "task-b".to_string());

    let wait = epoll_wait_many_channels(
        &mut os,
        "task_wait:test-suspend",
        &[channel_a.raw(), channel_b.raw()],
        WaitPolicy::All,
        None,
    )
    .unwrap();

    assert!(wait.ready_sources.is_empty());
    assert_eq!(
        wait.pending_sources,
        vec![
            WaitManySource::Channel(channel_a.raw()),
            WaitManySource::Channel(channel_b.raw())
        ]
    );
    assert_eq!(wait.event_ids.len(), 2);
    assert!(wait.suspended);
    assert!(os.current_process_id().is_none());
}

#[test]
fn epoll_wait_many_supports_mixed_ready_sources() {
    let mut os = LocalOS::new();
    let root = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);
    let channel = os.channel_create(Some(root), 1, "mixed-channel".to_string());
    let futex = os.futex_create(0, "mixed-futex".to_string());
    let event = EventId::new(77);
    os.channel_send(Some(root), channel, "payload".to_string())
        .unwrap();
    let _ = os.futex_store(futex, 1);
    os.notify_events_completed(&[event]);

    let wait = epoll_wait_many(
        &mut os,
        "mixed-ready",
        &[
            WaitManySource::Channel(channel.raw()),
            WaitManySource::Futex {
                addr: futex,
                expected: 0,
            },
            WaitManySource::Event(event),
        ],
        WaitPolicy::Any,
        None,
    )
    .unwrap();

    assert_eq!(
        wait.ready_sources,
        vec![
            WaitManySource::Channel(channel.raw()),
            WaitManySource::Futex {
                addr: futex,
                expected: 0
            },
            WaitManySource::Event(event),
        ]
    );
    assert!(wait.pending_sources.is_empty());
    assert!(!wait.suspended);
}

#[test]
fn epoll_wait_many_supports_mixed_all_wait_suspension() {
    let mut os = LocalOS::new();
    let root = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);
    let channel = os.channel_create(Some(root), 1, "mixed-channel".to_string());
    let futex = os.futex_create(0, "mixed-futex".to_string());
    let event = EventId::new(88);
    os.notify_events_completed(&[event]);

    let wait = epoll_wait_many(
        &mut os,
        "mixed-all",
        &[
            WaitManySource::Channel(channel.raw()),
            WaitManySource::Futex {
                addr: futex,
                expected: 0,
            },
            WaitManySource::Event(event),
        ],
        WaitPolicy::All,
        None,
    )
    .unwrap();

    assert_eq!(wait.ready_sources, vec![WaitManySource::Event(event)]);
    assert_eq!(
        wait.pending_sources,
        vec![
            WaitManySource::Channel(channel.raw()),
            WaitManySource::Futex {
                addr: futex,
                expected: 0
            },
        ]
    );
    assert_eq!(wait.event_ids.len(), 2);
    assert!(wait.suspended);
    assert!(os.current_process_id().is_none());
}

#[test]
fn epoll_wait_many_with_no_sources_never_suspends() {
    let mut os = LocalOS::new();
    let root = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);

    let wait = epoll_wait_many(&mut os, "empty", &[], WaitPolicy::All, None).unwrap();

    assert_eq!(
        wait,
        EpollWaitManyOutcome {
            ready_sources: Vec::new(),
            pending_sources: Vec::new(),
            event_ids: Vec::new(),
            suspended: false,
            timeout_tick: None,
        }
    );
    assert_eq!(os.current_process_id(), Some(root), "must not suspend");
}

#[test]
fn epoll_wait_many_destroys_its_short_lived_epoll_set() {
    let mut os = LocalOS::new();
    let root = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);
    let channel = os.channel_create(Some(root), 1, "epoll-cleanup".to_string());
    os.channel_send(Some(root), channel, "payload".to_string())
        .unwrap();
    let before = os.epolls.len();

    epoll_wait_many_channels(&mut os, "cleanup", &[channel.raw()], WaitPolicy::Any, None)
        .unwrap();

    assert_eq!(os.epolls.len(), before, "temporary epoll set must be destroyed");
}

#[test]
fn tool_cancel_futex_is_persisted_in_process_env_and_reused() {
    let mut os = LocalOS::new();
    let pid = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);

    let addr = ensure_process_tool_cancel_futex(&mut os, pid).unwrap();
    let stored = os
        .get_process(pid)
        .unwrap()
        .env
        .get(TOOL_CANCEL_FUTEX_ENV)
        .unwrap()
        .parse::<u64>()
        .unwrap();
    assert_eq!(stored, addr.raw(), "env must hold the raw futex address");
    assert_eq!(os.futex_load(addr), Some(0), "cancel futex starts un-signalled");

    // A second call resolves the same futex through the env entry.
    assert_eq!(ensure_process_tool_cancel_futex(&mut os, pid).unwrap(), addr);
    // The current-process wrapper resolves through the running pid.
    assert_eq!(current_process_tool_cancel_futex(&mut os).unwrap(), Some(addr));

    // A stored address whose futex no longer loads is stale and gets replaced.
    assert!(os.futex_destroy(addr));
    let fresh = ensure_process_tool_cancel_futex(&mut os, pid).unwrap();
    assert_ne!(fresh, addr);
    assert_eq!(
        os.get_process(pid).unwrap().env[TOOL_CANCEL_FUTEX_ENV],
        fresh.raw().to_string()
    );

    // Unknown pid: nothing to attach the env entry to.
    assert!(ensure_process_tool_cancel_futex(&mut os, pid + 1000).is_err());
}

#[test]
fn tool_cancel_futex_is_none_without_a_current_process() {
    let mut os = LocalOS::new();
    let pid = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);
    os.set_current_pid(None);

    assert_eq!(current_process_tool_cancel_futex(&mut os).unwrap(), None);
    let mut sources = Vec::new();
    append_current_process_cancel_source(&mut os, &mut sources).unwrap();
    assert!(sources.is_empty(), "no current process means no cancel source");
    assert!(
        os.get_process(pid).unwrap().env.is_empty(),
        "no futex must be created without a current process"
    );
}

#[test]
fn cancel_source_wakes_composite_wait_once_the_futex_is_stored() {
    let mut os = LocalOS::new();
    let root = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);
    let channel = os.channel_create(Some(root), 1, "cancel-channel".to_string());
    let mut sources =
        wait_sources_for_channel_and_futex(&mut os, channel.raw(), None).unwrap();
    append_current_process_cancel_source(&mut os, &mut sources).unwrap();
    let cancel_addr = current_process_tool_cancel_futex(&mut os).unwrap().unwrap();
    assert_eq!(
        sources.last(),
        Some(&WaitManySource::Futex {
            addr: cancel_addr,
            expected: 0
        })
    );

    // Un-signalled: the composite wait suspends exactly like a plain task wait.
    let wait = epoll_wait_many(&mut os, "cancel-pending", &sources, WaitPolicy::Any, None)
        .unwrap();
    assert!(wait.suspended);
    assert!(wait.ready_sources.is_empty());
    assert!(os.current_process_id().is_none());

    // Re-arm the foreground and signal cancel: the futex source is ready on its own.
    os.set_current_pid(Some(root));
    let _ = os.futex_store(cancel_addr, 1);
    let wait = epoll_wait_many(&mut os, "cancel-ready", &sources, WaitPolicy::Any, None)
        .unwrap();
    assert!(!wait.suspended);
    assert_eq!(
        wait.ready_sources,
        vec![WaitManySource::Futex {
            addr: cancel_addr,
            expected: 0
        }]
    );
}

#[test]
fn wait_sources_for_channel_and_futex_reject_unknown_channels() {
    let mut os = LocalOS::new();
    let _root = os.begin_foreground("fg".to_string(), "goal".to_string(), 10, 8, None);

    let err = wait_sources_for_channel_and_futex(&mut os, 4242, Some(FutexAddr(1)))
        .expect_err("an unknown channel has no waitable event");
    assert!(err.contains("4242"), "unexpected: {err}");
}
