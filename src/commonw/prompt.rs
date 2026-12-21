use std::{
    io::{IsTerminal, Write},
    sync::{
        Mutex, MutexGuard, TryLockError,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

static STDIN_OWNER: Mutex<()> = Mutex::new(());
static FOREGROUND_STDIN_REQUESTS: AtomicUsize = AtomicUsize::new(0);

/// Upper bound for the foreground stdin-lease handshake. The background
/// side-note listener normally yields within one poll interval (~50ms); if it
/// is wedged in a blocking read, the UI must still come back instead of
/// hanging forever before the input box is drawn.
const FOREGROUND_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(10);
/// Sleep between lease polls while waiting for the background listener.
const FOREGROUND_ACQUIRE_POLL: Duration = Duration::from_millis(20);

/// In-process exclusive lease on stdin / termios. A foreground confirmation first publishes a preemption request, then waits for the background listener to hand the lease back.
#[doc(hidden)]
pub struct StdinOwnerGuard {
    /// `None` only on the degraded path: the handshake timed out and the
    /// foreground proceeds without the lease so the UI stays reachable.
    owner: Option<MutexGuard<'static, ()>>,
    foreground: bool,
}

impl Drop for StdinOwnerGuard {
    fn drop(&mut self) {
        // stdin must be released before withdrawing the preemption request; otherwise the background listener may restore cbreak first
        // and race with the not-yet-exited foreground prompt over termios.
        self.owner.take();
        if self.foreground {
            FOREGROUND_STDIN_REQUESTS.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

fn lock_stdin_owner() -> MutexGuard<'static, ()> {
    STDIN_OWNER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[doc(hidden)]
pub fn foreground_stdin_requested() -> bool {
    FOREGROUND_STDIN_REQUESTS.load(Ordering::SeqCst) != 0
}

/// Foreground interactions must call this before printing the prompt or reading
/// stdin. Publishing the preemption flag makes the streaming side-note listener
/// stop poll/read, restore termios, and release its stdin lease. The handshake
/// is bounded by [`FOREGROUND_ACQUIRE_TIMEOUT`]: on timeout the foreground
/// proceeds without the lease (degraded: a wedged listener may briefly race
/// for input, but it exits on its next read and releases the lease then) so a
/// stuck background reader can never wedge the UI forever.
#[doc(hidden)]
pub fn acquire_foreground_stdin() -> StdinOwnerGuard {
    acquire_foreground_stdin_with_timeout(FOREGROUND_ACQUIRE_TIMEOUT)
}

/// Same as [`acquire_foreground_stdin`] with an explicit handshake bound.
/// Exposed so tests can pin the degraded path without waiting out the
/// production timeout.
#[doc(hidden)]
pub fn acquire_foreground_stdin_with_timeout(timeout: Duration) -> StdinOwnerGuard {
    FOREGROUND_STDIN_REQUESTS.fetch_add(1, Ordering::SeqCst);
    let deadline = Instant::now() + timeout;
    loop {
        match STDIN_OWNER.try_lock() {
            Ok(owner) => {
                return StdinOwnerGuard {
                    owner: Some(owner),
                    foreground: true,
                };
            }
            Err(TryLockError::Poisoned(poisoned)) => {
                return StdinOwnerGuard {
                    owner: Some(poisoned.into_inner()),
                    foreground: true,
                };
            }
            Err(TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    eprintln!(
                        "[Warning] stdin lease still held by the background listener after {:?}; proceeding without exclusive stdin. Input may interleave until the listener yields; press Enter if keys seem eaten.",
                        timeout
                    );
                    return StdinOwnerGuard {
                        owner: None,
                        foreground: true,
                    };
                }
                thread::sleep(FOREGROUND_ACQUIRE_POLL);
            }
        }
    }
}

/// Background lease for the streaming side-note listener. If a foreground interaction request is already pending, it does not take over stdin.
#[doc(hidden)]
pub fn acquire_background_stdin() -> Option<StdinOwnerGuard> {
    if foreground_stdin_requested() {
        return None;
    }
    let owner = lock_stdin_owner();
    if foreground_stdin_requested() {
        return None;
    }
    Some(StdinOwnerGuard {
        owner: Some(owner),
        foreground: false,
    })
}

pub fn read_line(prompt: &str) -> String {
    if !prompt.is_empty() {
        print!("{prompt}");
        let _ = std::io::stdout().flush();
    }
    let mut buf = String::new();
    std::io::stdin().read_line(&mut buf).ok();
    buf.trim_end_matches(['\n', '\r']).to_string()
}

pub fn prompt_yes_or_no(prompt: &str) -> bool {
    loop {
        let s = read_line(prompt);
        match s.trim().to_lowercase().as_str() {
            "y" | "yes" => return true,
            "n" | "no" => return false,
            _ => {}
        }
    }
}

/// High-risk operation confirmation: the prompt text is shown in red and the color is reset immediately after the prompt is printed.
pub fn prompt_yes_or_no_danger(prompt: &str) -> Option<bool> {
    // \x1b[31m red, \x1b[0m reset; the color is reset right after printing inside the prompt and does not affect later output.
    prompt_yes_or_no_interruptible(&format!("\x1b[31m{prompt}\x1b[0m"))
}

pub fn prompt_yes_or_no_interruptible(prompt: &str) -> Option<bool> {
    if !std::io::stdin().is_terminal() {
        return Some(prompt_yes_or_no(prompt));
    }

    // SideNoteInputGuard and tool confirmation may coexist in one turn. stdin must be preempted first, waiting for
    // side-note to restore termios, before printing the prompt, enabling raw mode, or reading the confirmation key.
    let _stdin_owner = acquire_foreground_stdin();

    use crossterm::{
        event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
        terminal::{disable_raw_mode, enable_raw_mode},
    };

    if !prompt.is_empty() {
        print!("{prompt}");
        let _ = std::io::stdout().flush();
    }

    if enable_raw_mode().is_err() {
        return Some(prompt_yes_or_no(prompt));
    }

    struct RawModeGuard;
    impl Drop for RawModeGuard {
        fn drop(&mut self) {
            let _ = disable_raw_mode();
        }
    }
    let _guard = RawModeGuard;

    loop {
        let evt = match event::read() {
            Ok(e) => e,
            Err(_) => {
                // In raw mode \n does not return the carriage, so \r\n is required for a proper newline
                let _ = write!(std::io::stdout(), "\r\n");
                let _ = std::io::stdout().flush();
                return None;
            }
        };

        let Event::Key(key) = evt else {
            continue;
        };
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            continue;
        }

        match (key.code, key.modifiers) {
            (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                let _ = write!(std::io::stdout(), "\r\n");
                let _ = std::io::stdout().flush();
                return None;
            }
            (KeyCode::Esc, _) => {
                let _ = write!(std::io::stdout(), "\r\n");
                let _ = std::io::stdout().flush();
                return None;
            }
            (KeyCode::Char(ch), _) => match ch.to_ascii_lowercase() {
                'y' => {
                    let _ = write!(std::io::stdout(), "y\r\n");
                    let _ = std::io::stdout().flush();
                    return Some(true);
                }
                'n' => {
                    let _ = write!(std::io::stdout(), "n\r\n");
                    let _ = std::io::stdout().flush();
                    return Some(false);
                }
                _ => {}
            },
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    /// Serializes the lease tests: they share the process-global stdin lease
    /// and request counter, so parallel execution would flake on interleavings.
    static TEST_LEASE_SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn foreground_request_preempts_background_stdin_owner() {
        let _serial = TEST_LEASE_SERIAL.lock().unwrap();
        let background = acquire_background_stdin().expect("background should acquire stdin");
        let (acquired_tx, acquired_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let foreground = thread::spawn(move || {
            let _owner = acquire_foreground_stdin();
            let _ = acquired_tx.send(());
            let _ = release_rx.recv();
        });

        let deadline = Instant::now() + Duration::from_secs(1);
        while !foreground_stdin_requested() && Instant::now() < deadline {
            thread::yield_now();
        }
        let request_visible = foreground_stdin_requested();
        let background_reacquire_denied = request_visible && acquire_background_stdin().is_none();

        drop(background);
        let foreground_acquired = acquired_rx.recv_timeout(Duration::from_secs(1)).is_ok();
        let _ = release_tx.send(());
        let _ = foreground.join();

        assert!(request_visible, "foreground request was not published");
        assert!(background_reacquire_denied);
        assert!(
            foreground_acquired,
            "foreground did not receive stdin ownership"
        );
        assert!(!foreground_stdin_requested());
    }

    /// Regression test for the turn-end UI wedge: when the background lease
    /// holder never yields (e.g. wedged in a blocking stdin read), the
    /// foreground handshake must time out and proceed degraded instead of
    /// hanging forever before the input box is drawn.
    #[test]
    fn foreground_acquire_degrades_after_timeout_when_lease_wedged() {
        let _serial = TEST_LEASE_SERIAL.lock().unwrap();
        // Wedge the lease directly: hold the mutex without honoring the
        // foreground request, like a listener stuck in `read()`.
        let _wedged = lock_stdin_owner();
        let started = Instant::now();
        let guard = acquire_foreground_stdin_with_timeout(Duration::from_millis(100));
        let elapsed = started.elapsed();
        assert!(
            guard.owner.is_none(),
            "expected a degraded guard without the lease"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "foreground acquire blocked too long: {:?}",
            elapsed
        );
        drop(guard);
        assert!(
            !foreground_stdin_requested(),
            "foreground request was not released"
        );
    }
}
