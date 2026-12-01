//! Composite wait helpers built on top of the `Kernel` trait.
//!
//! Everything here is generic over `&mut dyn Kernel`: it composes existing
//! syscalls (epoll, futex, channels, events) and never touches `LocalOS`
//! internals, global state, or an async runtime. The agent harness calls these
//! while holding its shared kernel lock; suspension is reported through the
//! returned outcome plus the restored yield flag, never by blocking here.

use crate::kernel::{EventId, Kernel, WaitPolicy};
use crate::primitives::{ChannelId, EpollEventMask, EpollSource, EpollWaitResult, FutexAddr};

/// Process environment key holding the raw address of a process's tool-cancel
/// futex. The value is the decimal `FutexAddr::raw()` of a futex that tool
/// waits poll so a cancel request can wake a suspended tool call.
pub const TOOL_CANCEL_FUTEX_ENV: &str = "__ai_tool_cancel_futex_addr";

/// Return the tool-cancel futex of `pid`, creating it on first use.
///
/// The address is persisted in the process environment under
/// [`TOOL_CANCEL_FUTEX_ENV`] so every later call (and every tool wait) resolves
/// to the same futex. A stored address whose futex no longer loads (for example
/// after the futex was destroyed) is treated as stale and replaced.
pub fn ensure_process_tool_cancel_futex(
    os: &mut dyn Kernel,
    pid: u64,
) -> Result<FutexAddr, String> {
    if let Some(addr) = os
        .get_process(pid)
        .and_then(|proc| proc.env.get(TOOL_CANCEL_FUTEX_ENV))
        .and_then(|raw| raw.parse::<u64>().ok())
        .map(FutexAddr)
    {
        if os.futex_load(addr).is_some() {
            return Ok(addr);
        }
    }
    let addr = os.futex_create(0, format!("tool_cancel:pid={pid}"));
    let Some(proc) = os.get_process_mut(pid) else {
        return Err(format!("process {pid} not found for tool cancel futex"));
    };
    proc.env
        .insert(TOOL_CANCEL_FUTEX_ENV.to_string(), addr.raw().to_string());
    Ok(addr)
}

/// Return the current process's tool-cancel futex, or `None` when no process
/// is running (the kernel has no current pid).
pub fn current_process_tool_cancel_futex(
    os: &mut dyn Kernel,
) -> Result<Option<FutexAddr>, String> {
    let Some(pid) = os.current_process_id() else {
        return Ok(None);
    };
    ensure_process_tool_cancel_futex(os, pid).map(Some)
}

/// Outcome of [`epoll_wait_many`]: which sources were ready, which stayed
/// pending, the event ids the pending sources map to, and whether the calling
/// process was suspended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpollWaitManyOutcome {
    pub ready_sources: Vec<WaitManySource>,
    pub pending_sources: Vec<WaitManySource>,
    pub event_ids: Vec<EventId>,
    pub suspended: bool,
    pub timeout_tick: Option<u64>,
}

/// One heterogeneous wait source: a channel (by raw id), a kernel event, or a
/// futex compared against an expected value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaitManySource {
    Channel(u64),
    Event(EventId),
    Futex { addr: FutexAddr, expected: u64 },
}

/// Build the wait sources for a task result channel plus an optional
/// completion futex: the channel itself, its readable event, and the futex.
pub fn wait_sources_for_channel_and_futex(
    os: &mut dyn Kernel,
    channel_id: u64,
    completion_futex_addr: Option<FutexAddr>,
) -> Result<Vec<WaitManySource>, String> {
    let mut sources = vec![WaitManySource::Channel(channel_id)];
    let channel_event = os
        .channel_event_id(ChannelId(channel_id))
        .ok_or_else(|| format!("Channel {} has no waitable event id.", channel_id))?;
    sources.push(WaitManySource::Event(channel_event));
    if let Some(addr) = completion_futex_addr {
        sources.push(WaitManySource::Futex { addr, expected: 0 });
    }
    Ok(sources)
}

/// Append the current process's tool-cancel futex to `sources` so the wait
/// also wakes when the process is asked to cancel. A no-op when no process is
/// current.
pub fn append_current_process_cancel_source(
    os: &mut dyn Kernel,
    sources: &mut Vec<WaitManySource>,
) -> Result<(), String> {
    if let Some(addr) = current_process_tool_cancel_futex(os)? {
        sources.push(WaitManySource::Futex { addr, expected: 0 });
    }
    Ok(())
}

impl WaitManySource {
    fn epoll_source(self) -> EpollSource {
        match self {
            Self::Channel(channel_id) => EpollSource::Channel(ChannelId(channel_id)),
            Self::Event(event_id) => EpollSource::Event(event_id),
            Self::Futex { addr, expected } => EpollSource::Futex { addr, expected },
        }
    }

    fn epoll_mask(self) -> EpollEventMask {
        match self {
            Self::Channel(_) => EpollEventMask::IN | EpollEventMask::HUP | EpollEventMask::ERR,
            Self::Event(_) | Self::Futex { .. } => EpollEventMask::IN | EpollEventMask::ERR,
        }
    }
}

/// Split `sources` into `(ready, pending, event_ids)`. A channel is ready when
/// it has queued messages or is closed; an event when it is completed; a futex
/// when its value already differs from `expected`. `event_ids` lists, in order,
/// the kernel event each pending source waits on.
fn wait_many_snapshot(
    os: &mut dyn Kernel,
    sources: &[WaitManySource],
) -> Result<(Vec<WaitManySource>, Vec<WaitManySource>, Vec<EventId>), String> {
    let mut ready = Vec::new();
    let mut pending = Vec::new();
    let mut event_ids = Vec::new();
    for source in sources {
        let event_id = match *source {
            WaitManySource::Channel(channel_id) => {
                let channel = ChannelId(channel_id);
                let meta = os
                    .channel_meta(channel)
                    .ok_or_else(|| format!("Channel {} no longer exists.", channel_id))?;
                if meta.queued_len > 0 || meta.closed {
                    ready.push(*source);
                    continue;
                }
                os.channel_event_id(channel)
                    .ok_or_else(|| format!("Channel {} has no waitable event id.", channel_id))?
            }
            WaitManySource::Event(event_id) => {
                if os.event_is_completed(event_id) {
                    ready.push(*source);
                    continue;
                }
                event_id
            }
            WaitManySource::Futex { addr, expected } => {
                if os.futex_try_wait(addr, expected).is_some() {
                    ready.push(*source);
                    continue;
                }
                os.futex_event_id(addr)
                    .ok_or_else(|| format!("Futex {} has no waitable event id.", addr.raw()))?
            }
        };
        pending.push(*source);
        event_ids.push(event_id);
    }
    Ok((ready, pending, event_ids))
}

/// Wait on heterogeneous channel, event, and futex sources using the requested policy.
/// A snapshot returns immediately when Any or All is already satisfied. Otherwise,
/// Any uses `epoll_wait`, while All uses `wait_on_events` over the pending event IDs.
///
/// The short-lived epoll set is destroyed before returning. Suspension is exposed
/// through `EpollWaitManyOutcome` and the restored yield flag so the scheduler can resume work.
/// A mixed ready/pending set satisfies Any; All continues waiting on the pending sources.
pub fn epoll_wait_many(
    os: &mut dyn Kernel,
    label: &str,
    sources: &[WaitManySource],
    wait_policy: WaitPolicy,
    timeout_ticks: Option<u64>,
) -> Result<EpollWaitManyOutcome, String> {
    if sources.is_empty() {
        return Ok(EpollWaitManyOutcome {
            ready_sources: Vec::new(),
            pending_sources: Vec::new(),
            event_ids: Vec::new(),
            suspended: false,
            timeout_tick: None,
        });
    }

    let epoll = os.epoll_create(label.to_string());
    let result = (|| {
        for (index, source) in sources.iter().enumerate() {
            os.epoll_ctl_add(
                epoll,
                source.epoll_source(),
                source.epoll_mask(),
                index as u64,
            )?;
        }

        let (ready_sources, pending_sources, event_ids) = wait_many_snapshot(os, sources)?;
        let satisfied = match wait_policy {
            WaitPolicy::Any => !ready_sources.is_empty(),
            WaitPolicy::All => pending_sources.is_empty(),
        };
        if satisfied {
            return Ok(EpollWaitManyOutcome {
                ready_sources,
                pending_sources,
                event_ids,
                suspended: false,
                timeout_tick: None,
            });
        }

        match wait_policy {
            WaitPolicy::Any => match os.epoll_wait(epoll, sources.len(), timeout_ticks)? {
                EpollWaitResult::Ready(_) => {
                    let (ready_sources, pending_sources, event_ids) =
                        wait_many_snapshot(os, sources)?;
                    Ok(EpollWaitManyOutcome {
                        ready_sources,
                        pending_sources,
                        event_ids,
                        suspended: false,
                        timeout_tick: None,
                    })
                }
                EpollWaitResult::Suspended { timeout_tick } => {
                    // epoll_wait internally consumed the yield_requested flag to decide whether it
                    // suspended; it must be re-set here, otherwise the turn-loop's
                    // consume_yield_requested() reads false, control is never returned to the
                    // scheduler, and a ready subagent is never dispatched.
                    os.request_yield();
                    Ok(EpollWaitManyOutcome {
                        ready_sources,
                        pending_sources,
                        event_ids,
                        suspended: true,
                        timeout_tick,
                    })
                }
            },
            WaitPolicy::All => {
                let wake_tick =
                    os.wait_on_events(event_ids.clone(), WaitPolicy::All, timeout_ticks)?;
                let suspended = os.consume_yield_requested() || wake_tick.is_some();
                if suspended {
                    // Same as above: this branch probes suspension via consume_yield_requested(),
                    // which clears the yield intent. Once suspension is confirmed, re-set the flag
                    // so the turn-loop can notice it and hand control back to the scheduler.
                    os.request_yield();
                }
                let (ready_sources, pending_sources, refreshed_event_ids) =
                    wait_many_snapshot(os, sources)?;
                Ok(EpollWaitManyOutcome {
                    ready_sources,
                    pending_sources,
                    event_ids: if suspended {
                        event_ids
                    } else {
                        refreshed_event_ids
                    },
                    suspended,
                    timeout_tick: wake_tick,
                })
            }
        }
    })();
    let _ = os.epoll_destroy(epoll);
    result
}

/// [`epoll_wait_many`] over raw channel ids only.
pub fn epoll_wait_many_channels(
    os: &mut dyn Kernel,
    label: &str,
    channel_ids: &[u64],
    wait_policy: WaitPolicy,
    timeout_ticks: Option<u64>,
) -> Result<EpollWaitManyOutcome, String> {
    let sources = channel_ids
        .iter()
        .copied()
        .map(WaitManySource::Channel)
        .collect::<Vec<_>>();
    epoll_wait_many(os, label, &sources, wait_policy, timeout_ticks)
}
