use std::io::Write;
#[cfg(not(unix))]
use std::io::{BufRead, BufReader};
use std::process::{ChildStdout, ExitStatus, Stdio};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

/// Ensure early errors or panics cannot leave the owned CLI running after its run guard ends.
pub(in crate::ai::tools::task_tools) struct ExecChildGuard {
    child: std::process::Child,
    own_process_group: bool,
    probe_reap_timeout: Option<Duration>,
}

impl ExecChildGuard {
    pub(in crate::ai::tools::task_tools) fn spawn(
        command: &mut std::process::Command,
        own_process_group: bool,
    ) -> std::io::Result<Self> {
        Self::spawn_with_stderr(command, own_process_group, Stdio::piped(), None)
    }

    pub(in crate::ai::tools::task_tools) fn spawn_probe(
        command: &mut std::process::Command,
        reap_timeout: Duration,
    ) -> std::io::Result<Self> {
        Self::spawn_with_stderr(command, true, Stdio::null(), Some(reap_timeout))
    }

    fn spawn_with_stderr(
        command: &mut std::process::Command,
        own_process_group: bool,
        stderr: Stdio,
        probe_reap_timeout: Option<Duration>,
    ) -> std::io::Result<Self> {
        #[cfg(unix)]
        if own_process_group {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let child = crate::fork_guard::spawn(
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(stderr),
        )?;
        Ok(Self {
            child,
            own_process_group,
            probe_reap_timeout,
        })
    }

    fn signal_process_group(&self) -> std::io::Result<bool> {
        #[cfg(unix)]
        if self.own_process_group {
            let result = unsafe { libc::kill(-(self.child.id() as libc::pid_t), libc::SIGKILL) };
            if result == 0 {
                return Ok(true);
            }
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ESRCH) {
                return Err(error);
            }
        }
        Ok(false)
    }

    pub(in crate::ai::tools::task_tools) fn stop(&mut self) -> std::io::Result<ExitStatus> {
        let _ = self.signal_process_group();
        let _ = self.child.kill();
        self.child.wait()
    }

    fn stop_probe(&mut self, timeout: Duration) -> std::io::Result<()> {
        // Signal the whole group while the unreaped leader still reserves its PID.
        let group_signal = self.signal_process_group();
        let child_signal = if matches!(group_signal, Ok(true)) {
            Ok(())
        } else {
            self.child.kill()
        };
        let deadline = Instant::now() + timeout;
        while self.child.try_wait()?.is_none() {
            if let Err(error) = child_signal {
                return Err(group_signal.err().unwrap_or(error));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "timed out waiting for the model probe to exit",
                ));
            }
            std::thread::sleep(remaining.min(Duration::from_millis(10)));
        }
        group_signal.map(|_| ())
    }
}

impl std::ops::Deref for ExecChildGuard {
    type Target = std::process::Child;
    fn deref(&self) -> &Self::Target {
        &self.child
    }
}

impl std::ops::DerefMut for ExecChildGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.child
    }
}

impl Drop for ExecChildGuard {
    fn drop(&mut self) {
        if let Some(timeout) = self.probe_reap_timeout {
            if let Err(error) = self.stop_probe(timeout) {
                let _ = writeln!(
                    std::io::stderr(),
                    "[subagent] model probe cleanup failed: {error}"
                );
            }
        } else if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.stop();
        }
    }
}

pub(in crate::ai::tools::task_tools) const EXEC_STDOUT_DRAIN_GRACE: Duration =
    Duration::from_millis(250);

/// Signals the stdout reader when the direct child has been reaped.
pub(in crate::ai::tools::task_tools) struct ExecStdoutDrain(Arc<AtomicBool>);

impl Drop for ExecStdoutDrain {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

pub(in crate::ai::tools::task_tools) fn spawn_exec_stdout(
    stdout: ChildStdout,
    backend: &'static str,
    mut consume: impl FnMut(String) + Send + 'static,
) -> ExecStdoutDrain {
    let child_done = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    let reader_done = Arc::clone(&child_done);
    std::thread::spawn(move || {
        #[cfg(unix)]
        {
            let mut pending = Vec::new();
            let mut emit = |line: &[u8]| {
                consume(
                    String::from_utf8_lossy(line)
                        .trim_end_matches(['\r', '\n'])
                        .to_owned(),
                );
            };
            let result = crate::ai::stream::child_pipe::drain_turn_pipe(
                stdout,
                &reader_done,
                EXEC_STDOUT_DRAIN_GRACE,
                false,
                |bytes| {
                    for part in bytes.split_inclusive(|byte| *byte == b'\n') {
                        pending.extend_from_slice(part);
                        if part.last() == Some(&b'\n') {
                            emit(&pending);
                            pending.clear();
                        }
                    }
                },
            );
            if !pending.is_empty() {
                emit(&pending);
            }
            if let Err(error) = result {
                eprintln!("[{backend}] could not read stdout: {error}");
            }
        }
        #[cfg(not(unix))]
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            consume(line);
        }
    });
    ExecStdoutDrain(child_done)
}

pub(in crate::ai::tools::task_tools) fn write_exec_prompt(
    child: &mut ExecChildGuard,
    prompt: String,
) -> Option<std::thread::JoinHandle<()>> {
    child.stdin.take().map(|mut stdin| {
        std::thread::spawn(move || {
            let _ = stdin.write_all(prompt.as_bytes());
            // Dropping stdin closes the pipe so the backend starts the turn.
        })
    })
}

/// Use a bounded grace period for the stderr collector because descendants may
/// keep the pipe open. Its buffer is published only after `read_to_string` returns.
pub(in crate::ai::tools::task_tools) fn take_stderr_snapshot(
    mut handle: Option<std::thread::JoinHandle<()>>,
    shared: &Arc<Mutex<String>>,
) -> String {
    let deadline = Instant::now() + Duration::from_millis(250);
    loop {
        if handle.as_ref().is_some_and(|h| h.is_finished()) {
            let _ = handle.take().expect("checked").join();
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    shared.lock().map(|text| text.clone()).unwrap_or_default()
}

/// Drain streamed lines after the child exits. The reader thread normally
/// finishes immediately, but a descendant can keep the pipe open; wait only a
/// bounded grace period so the task cannot hang on inherited stdio.
pub(in crate::ai::tools::task_tools) fn drain_stdout_events(
    receiver: &std::sync::mpsc::Receiver<String>,
    mut consume: impl FnMut(&str),
) {
    let deadline = Instant::now() + EXEC_STDOUT_DRAIN_GRACE;
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        let Ok(line) = receiver.recv_timeout(remaining) else {
            break;
        };
        if !line.trim().is_empty() {
            consume(&line);
        }
    }
}
