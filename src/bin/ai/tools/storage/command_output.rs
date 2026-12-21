//! Durable archives for oversized one-shot command output.

use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::Path,
};

/// Write a complete command-output snapshot before its inline projection is
/// truncated. The returned alias is resolvable by `read_file` and searchable by
/// `search_overflow` within the current session.
pub(crate) fn write_command_output_archive(
    session_assets: &Path,
    body: &str,
) -> io::Result<String> {
    let directory = session_assets.join("tool-overflow");
    fs::create_dir_all(&directory)?;
    let filename = format!(
        "{}-execute_command-{}.txt",
        chrono::Utc::now().format("%Y%m%dT%H%M%SZ"),
        uuid::Uuid::new_v4().simple()
    );
    let path = directory.join(&filename);
    write_new_archive(&path, body.as_bytes())?;
    Ok(format!("session-asset:tool-overflow/{filename}"))
}

/// Publish a new archive with a synced temporary file and a same-directory hard
/// link. The final link never overwrites an existing path, and the temporary
/// file is removed on both success and failure.
fn write_new_archive(path: &Path, content: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "archive has no parent"))?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "archive name is not UTF-8"))?;
    let temporary = parent.join(format!(
        ".{file_name}.{}.tmp",
        uuid::Uuid::new_v4().simple()
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    let result = file.write_all(content).and_then(|()| file.sync_data());
    drop(file);
    let result = result.and_then(|()| fs::hard_link(&temporary, path));
    let _ = fs::remove_file(&temporary);
    result
}
