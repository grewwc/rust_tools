//! Global fork serialization lock (macOS ObjC fork safety).
//!
//! On macOS, `std::process::Command` spawn goes through fork/posix_spawn; if fork happens
//! while another thread is initializing an Objective-C class (for example, pdfw's Vision OCR initializes
//! `__NSCFBoolean`), the child process crashes in `objc_initializeAfterForkError`. This lock serializes
//! all child-process spawns and ObjC calls in the process to avoid concurrency between them.
//!
//! - Reentrant on the same thread (e.g. pdfw holds the lock while spawning tesseract); mutually exclusive across threads.
//! - Helper methods cover only the fork critical section: the lock is released as soon as spawn returns, not while waiting for the child,
//!   so long-running commands or editor sessions do not hold the lock for long.

use std::cell::Cell;
use std::io::{self, Write};
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::thread;

static FORK_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

thread_local! {
    static HELD: Cell<bool> = const { Cell::new(false) };
}

/// Acquires the fork serialization lock. Reentrant on the same thread; released when the returned guard is dropped.
pub fn lock() -> ForkGuard {
    if HELD.with(|h| h.get()) {
        return ForkGuard { guard: None };
    }
    HELD.with(|h| h.set(true));
    let guard = FORK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ForkGuard { guard: Some(guard) }
}

/// Fork serialization lock guard.
pub struct ForkGuard {
    guard: Option<MutexGuard<'static, ()>>,
}

impl Drop for ForkGuard {
    fn drop(&mut self) {
        if self.guard.is_some() {
            HELD.with(|h| h.set(false));
        }
    }
}

/// `spawn` under the fork lock, releasing it as soon as spawn returns (not while waiting for the child).
pub fn spawn(cmd: &mut Command) -> io::Result<Child> {
    let _guard = lock();
    cmd.spawn()
}

/// Spawns and waits under the fork lock, with the same semantics as [`Command::status`] (the lock is not held while waiting).
pub fn status(cmd: &mut Command) -> io::Result<ExitStatus> {
    spawn(cmd)?.wait()
}

/// Spawns and waits for output under the fork lock, with the same semantics as [`Command::output`] (the lock is not held while waiting).
pub fn output(cmd: &mut Command) -> io::Result<Output> {
    // `Command::output` semantics: stdout/stderr are piped by default, stdin is null (immediate EOF).
    // This implementation must reproduce that behavior exactly: set stdout/stderr to piped, otherwise `wait_with_output`
    // yields empty output; set stdin to null so the child does not inherit the parent's stdin and block in background/interactive paths.
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    spawn(cmd)?.wait_with_output()
}

/// Spawns and waits for output under the fork lock, optionally feeding stdin, with [`Command::output`] semantics but stdin piped.
///
/// To avoid swallowing input in background/interactive paths, `output` is fixed to `stdin(null)`; use this function when explicit stdin is needed,
/// rather than changing `output` semantics. This function sets `stdin` to `piped`, writes `input` on a background thread, then closes
/// it (sending EOF to the child), while the parent thread concurrently reads stdout/stderr to avoid pipe-buffer deadlocks.
/// `BrokenPipe` during writing (the child exited early) is ignored; the collected output is authoritative.
pub fn output_with_input(cmd: &mut Command, input: &[u8]) -> io::Result<Output> {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = spawn(cmd)?;
    // stdin is set to piped, so it must be Some after a successful `spawn`; after take, this function owns closing/writing.
    let Some(stdin) = child.stdin.take() else {
        return child.wait_with_output();
    };
    if input.is_empty() {
        // No input: close stdin directly (drop); the child reads immediate EOF, equivalent to null.
        drop(stdin);
        return child.wait_with_output();
    }
    let input = input.to_owned();
    // Write stdin concurrently to avoid blocking between stdin writes and stdout/stderr reads.
    // The child may read stdin while writing stdout; a single-threaded "write all, then read" deadlocks at the 64KB pipe buffer boundary.
    let handle = thread::spawn(move || {
        let mut stdin = stdin;
        let _ = stdin.write_all(&input);
        // Dropping `stdin` closes the write end and sends EOF to the child; flush is not required but is called explicitly for clarity.
        let _ = stdin.flush();
    });
    let output = child.wait_with_output();
    let _ = handle.join();
    output
}
