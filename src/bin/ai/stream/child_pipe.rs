/// Pipe read ends are exclusively owned by their workers. Nonblocking reads
/// and bounded polls make the reap signal observable without EOF; a deadline
/// also bounds draining a descendant that continuously writes.
pub(in crate::ai) fn drain_turn_pipe(
    mut reader: impl std::io::Read + std::os::fd::AsRawFd,
    child_done: &std::sync::atomic::AtomicBool,
    grace: std::time::Duration,
    transient_eof: bool,
    mut consume: impl FnMut(&[u8]),
) -> std::io::Result<()> {
    let fd = reader.as_raw_fd();
    // SAFETY: the owned reader keeps fd valid for both fcntl calls. Only this
    // worker reads the descriptor; O_NONBLOCK does not affect its write end.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut deadline = None;
    let mut buf = [0u8; 8192];
    loop {
        let reaping = child_done.load(std::sync::atomic::Ordering::SeqCst);
        if reaping {
            let end = deadline.get_or_insert_with(|| std::time::Instant::now() + grace);
            if std::time::Instant::now() >= *end {
                return Ok(());
            }
        }
        match reader.read(&mut buf) {
            Ok(0) if !transient_eof || reaping => return Ok(()),
            Ok(0) => {
                // A FIFO writer opens lazily; a pipe EOF is never transient.
                std::thread::sleep(std::time::Duration::from_millis(100));
                continue;
            }
            Ok(n) => {
                consume(&buf[..n]);
                continue;
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                if reaping {
                    // All currently buffered bytes are drained. Do not wait
                    // for a descendant to close its retained write end.
                    return Ok(());
                }
            }
            Err(err) => return Err(err),
        }
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: polls one valid owned descriptor, with a bounded wait.
        let ready = unsafe { libc::poll(&mut pfd, 1, 200) };
        if ready < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }
}
