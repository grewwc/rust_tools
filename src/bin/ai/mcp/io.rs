use std::{
    io::{BufRead, ErrorKind},
    process::ChildStdout,
    time::{Duration, Instant},
};

#[cfg(unix)]
use std::os::unix::io::AsRawFd;

#[cfg(unix)]
use libc;

const MCP_POLL_SLICE_MS: u64 = 100;

/// Sets the file descriptor to non-blocking mode.
///
/// This way `BufReader::fill_buf()` returns `WouldBlock` when the pipe has no data
/// instead of blocking forever, letting `read_line_with_timeout_buf` first check whether the internal buffer
/// already holds a complete line (an earlier fill_buf may have read several lines into it),
/// and then decide whether `wait_fd_readable` needs to wait for new data.
#[cfg(unix)]
pub(in crate::ai) fn set_fd_nonblocking(fd: i32) -> std::io::Result<()> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
    if rc < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn tool_cancel_error() -> String {
    "MCP request canceled by user".to_string()
}

pub(super) fn tool_cancel_requested() -> bool {
    crate::ai::tools::registry::common::is_tool_cancel_requested()
}

#[cfg(unix)]
fn wait_fd_readable(fd: i32, timeout_ms: u64) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);

    loop {
        if tool_cancel_requested() {
            return Err(tool_cancel_error());
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(format!("MCP response timeout after {} ms", timeout_ms));
        }
        let mut remaining_ms = deadline.saturating_duration_since(now).as_millis();
        if remaining_ms == 0 {
            remaining_ms = 1;
        }
        if remaining_ms > MCP_POLL_SLICE_MS as u128 {
            remaining_ms = MCP_POLL_SLICE_MS as u128;
        }
        if remaining_ms > i32::MAX as u128 {
            remaining_ms = i32::MAX as u128;
        }
        let timeout = remaining_ms as i32;

        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout) };
        if rc > 0 {
            return Ok(());
        }
        if rc == 0 {
            continue;
        }

        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(format!("Failed waiting for MCP response: {}", err));
    }
}

#[cfg(not(unix))]
fn wait_fd_readable(_fd: i32, _timeout_ms: u64) -> Result<(), String> {
    if tool_cancel_requested() {
        return Err(tool_cancel_error());
    }
    Ok(())
}

pub(super) fn read_line_with_timeout_process(
    stdout: &mut std::io::BufReader<ChildStdout>,
    timeout_ms: u64,
    response_line: &mut String,
) -> Result<(), String> {
    let line = read_line_with_timeout_buf(stdout, stdout.get_ref().as_raw_fd(), timeout_ms)?;
    response_line.push_str(&line);
    Ok(())
}

pub(super) fn read_line_with_timeout_buf<R: std::io::Read>(
    stdout: &mut std::io::BufReader<R>,
    fd: i32,
    timeout_ms: u64,
) -> Result<String, String> {
    let timeout = Duration::from_millis(timeout_ms);
    let deadline = Instant::now() + timeout;
    let mut buf = Vec::<u8>::new();

    loop {
        if tool_cancel_requested() {
            return Err(tool_cancel_error());
        }
        // Enforce the deadline even while data keeps arriving. The WouldBlock
        // arm below checks it too, but a server that trickles a response line
        // out in many small writes (e.g. a very large single-line response)
        // would otherwise never reach that arm and could hold the caller past
        // the configured request timeout indefinitely.
        if Instant::now() >= deadline {
            return Err(format!("MCP response timeout after {} ms", timeout_ms));
        }

        // First try reading from BufReader's internal buffer.
        // When an earlier fill_buf read several lines into the internal buffer (e.g.
        // an id:null redundant acknowledgement and a tools/list response arriving together), the fd is no longer
        // readable, and wait_fd_readable would block/time out unnecessarily.
        // The fd is non-blocking, so fill_buf returns
        // WouldBlock instead of blocking forever when the pipe has no data.
        match stdout.fill_buf() {
            Ok(available) if available.is_empty() => {
                return Err("MCP server closed the stream unexpectedly".to_string());
            }
            Ok(available) => {
                if let Some(pos) = available.iter().position(|b| *b == b'\n') {
                    buf.extend_from_slice(&available[..=pos]);
                    stdout.consume(pos + 1);
                    let line = String::from_utf8(buf)
                        .map_err(|e| format!("MCP response is not valid UTF-8: {}", e))?;
                    return Ok(line);
                }
                buf.extend_from_slice(available);
                let consumed = available.len();
                stdout.consume(consumed);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(format!("MCP response timeout after {} ms", timeout_ms));
                }
                let remaining = deadline.saturating_duration_since(now).as_millis().max(1) as u64;
                wait_fd_readable(fd, remaining)?;
            }
            Err(e) => {
                return Err(format!("Failed to read response: {}", e));
            }
        }
    }
}
