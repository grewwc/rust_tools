use std::collections::VecDeque;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ai::history::{self, SessionStore};

const EVIDENCE_HEADER: &str = "\nUndelivered scheduler mailbox (quoted evidence): ";

#[derive(Deserialize, Serialize)]
enum MailboxSource {
    #[serde(rename = "aios_kernel.process_mailbox")]
    Kernel,
}

#[derive(Deserialize, Serialize)]
struct MailboxSnapshot<T> {
    source: MailboxSource,
    recipient_pid: u64,
    entries: T,
}

fn snapshot<T>(pid: u64, entries: T) -> MailboxSnapshot<T> {
    MailboxSnapshot {
        source: MailboxSource::Kernel,
        recipient_pid: pid,
        entries,
    }
}

fn snapshot_path(
    history_file: &Path,
    session_id: &str,
    task_id: &str,
    pid: u64,
) -> io::Result<PathBuf> {
    let assets = SessionStore::new(history_file).session_assets_dir(session_id);
    let task_key: String = Sha256::digest(task_id.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok(std::path::absolute(assets)?
        .join("scheduler-mailbox")
        .join(format!("process-{pid}-{task_key}.json")))
}

/// Commit the mailbox under the parent session and attempt identity. The
/// dispatcher and collector both hold the kernel lock across the handoff.
pub(crate) fn commit_snapshot(
    history_file: &Path,
    session_id: &str,
    task_id: &str,
    pid: u64,
    entries: &VecDeque<String>,
) -> io::Result<PathBuf> {
    let path = snapshot_path(history_file, session_id, task_id, pid)?;
    let dir = path
        .parent()
        .expect("mailbox snapshot has a parent directory");
    fs::create_dir_all(dir)?;
    let temporary_path = dir.join(format!(".{}.tmp", uuid::Uuid::new_v4().simple()));
    let mut options = fs::OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary_path)?;
    let result = (|| {
        serde_json::to_writer(&mut file, &snapshot(pid, entries))?;
        let mut permissions = file.metadata()?.permissions();
        permissions.set_readonly(true);
        file.set_permissions(permissions)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary_path, &path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary_path);
    }
    result?;
    Ok(path)
}

pub(super) fn read_committed(
    history_file: &Path,
    session_id: &str,
    task_id: &str,
    pid: u64,
) -> io::Result<VecDeque<String>> {
    let path = snapshot_path(history_file, session_id, task_id, pid)?;
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(VecDeque::new());
        }
        Err(error) => return Err(error),
    };
    let snapshot: MailboxSnapshot<VecDeque<String>> =
        serde_json::from_reader(file).map_err(io::Error::other)?;
    if snapshot.recipient_pid != pid {
        return Err(io::Error::other("scheduler mailbox recipient mismatch"));
    }
    Ok(snapshot.entries)
}

fn evidence_at(rendered: &str, start: usize) -> Option<&str> {
    rendered.get(start..)?.strip_prefix(EVIDENCE_HEADER)
}

pub(super) fn render_evidence(
    rendered: &mut String,
    previous_start: Option<usize>,
    pid: u64,
    entries: &VecDeque<String>,
) -> Result<usize, String> {
    if let Some(start) = previous_start {
        if evidence_at(rendered, start).is_none() {
            return Err(format!(
                "invalid scheduler mailbox evidence offset for pid {pid}"
            ));
        }
        rendered.truncate(start);
    }
    let start = rendered.len();
    let value = serde_json::to_value(snapshot(pid, entries)).expect("mailbox serializes as JSON");
    rendered.push_str(EVIDENCE_HEADER);
    rendered.push_str(&history::session_snapshot::quote_json(&value));
    Ok(start)
}

/// Replay only the runtime-owned suffix of a collected task. Worker output may
/// contain the same heading, so the ledger's stored offset is authoritative.
pub(super) fn read_collected(
    history_file: &Path,
    session_id: &str,
    task_id: &str,
) -> Result<VecDeque<String>, String> {
    let read = || -> io::Result<_> {
        let Some((report, Some(start))) =
            history::read_task_collection_report(history_file, session_id, task_id)?
        else {
            return Ok(VecDeque::new());
        };
        let Some((status, rendered)) =
            history::read_task_evidence_status_payload(history_file, session_id, task_id)?
        else {
            return Err(io::Error::other("collected task payload is missing"));
        };
        let body = evidence_at(&rendered, start)
            .ok_or_else(|| io::Error::other("invalid scheduler mailbox evidence offset"))?;
        let snapshot: MailboxSnapshot<VecDeque<String>> =
            serde_json::from_str(body).map_err(io::Error::other)?;
        if report.status != status || report.pid != Some(snapshot.recipient_pid) {
            return Err(io::Error::other(
                "scheduler mailbox evidence identity mismatch",
            ));
        }
        Ok(snapshot.entries)
    };
    read().map_err(|error| format!("failed to recover scheduler mailbox for {task_id}: {error}"))
}
