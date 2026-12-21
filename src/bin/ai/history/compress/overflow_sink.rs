//! Overflow archives and transactional plans for capped inline note windows.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use super::super::types::{Message, ROLE_INTERNAL_NOTE};
use super::{
    ARCHIVE_DIRECTORY_PATH_PREFIX, ARCHIVE_FILE_PATH_PREFIX, ARCHIVE_NOTE_PREFIX,
    ContextCompressionStatus, INTERNAL_NOTE_OVERFLOW_DIR,
    MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS, MutableMessageField, OVERFLOW_HISTORY_FILENAME,
    insert_archive_note_if_missing, is_compressed_tool_evidence_note, is_incremental_summary,
    message_billable_chars, value_to_string,
};

#[derive(Clone)]
pub(super) struct PlannedArchiveWrite {
    path: PathBuf,
    content: Arc<str>,
}

impl PlannedArchiveWrite {
    pub(super) fn new(path: PathBuf, content: String) -> Self {
        Self {
            path,
            content: content.into(),
        }
    }

    #[cfg(test)]
    pub(super) fn content(&self) -> &str {
        &self.content
    }

    #[cfg(test)]
    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// Publish the synced bytes or reuse an existing exact copy. Leave a
    /// conflicting target untouched, including when another writer publishes first.
    pub(super) fn commit(&self) -> bool {
        match self.matches_existing_archive() {
            Ok(matches) => return matches,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(_) => return false,
        }
        let Some(parent) = self.path.parent() else {
            return false;
        };
        if fs::create_dir_all(parent).is_err() {
            return false;
        }
        let Some(file_name) = self.path.file_name().and_then(|name| name.to_str()) else {
            return false;
        };
        let temporary = parent.join(format!(
            ".{file_name}.{}.tmp",
            uuid::Uuid::new_v4().simple()
        ));
        let Ok(mut file) = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
        else {
            return false;
        };
        let result = file
            .write_all(self.content.as_bytes())
            .and_then(|()| file.sync_data());
        drop(file);
        // Linking in the same directory publishes a complete file atomically
        // and fails if a different writer has already claimed the target.
        let result = result.and_then(|()| fs::hard_link(&temporary, &self.path));
        let _ = fs::remove_file(&temporary);
        match result {
            Ok(()) => true,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                self.matches_existing_archive().unwrap_or(false)
            }
            Err(_) => false,
        }
    }

    fn matches_existing_archive(&self) -> io::Result<bool> {
        let expected = self.content.as_bytes();
        let metadata = fs::symlink_metadata(&self.path)?;
        if !metadata.is_file() || metadata.len() != expected.len() as u64 {
            return Ok(false);
        }
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // Guard against the target being replaced between stat and open.
            options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        let mut file = options.open(&self.path)?;
        if !file.metadata()?.is_file() {
            return Ok(false);
        }
        let mut buffer = [0; 8 * 1024];
        for chunk in expected.chunks(buffer.len()) {
            let actual = &mut buffer[..chunk.len()];
            file.read_exact(actual)?;
            if &*actual != chunk {
                return Ok(false);
            }
        }
        Ok(file.read(&mut buffer[..1])? == 0)
    }
}

pub(super) fn content_sha256_hex(content: &[u8]) -> String {
    Sha256::digest(content)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

const BATCH_SEPARATOR: &str = "\n---\n\n";

pub(super) struct OverflowSink {
    path: PathBuf,
    buffer: String,
    /// Offset just past the leading file header / batch separator written by
    /// `start_batch`; everything from here on is the stable batch payload used
    /// for sha256 fingerprint dedup in `flush`.
    payload_offset: usize,
    /// The sidecar fingerprints select candidates for exact on-disk validation.
    seen_payloads: rustc_hash::FxHashSet<String>,
    seen_payloads_loaded: bool,
}

impl OverflowSink {
    pub(super) fn new(overflow_dir: &Path) -> Self {
        let path = overflow_dir.join(OVERFLOW_HISTORY_FILENAME);
        Self {
            path,
            buffer: String::new(),
            payload_offset: 0,
            seen_payloads: rustc_hash::FxHashSet::default(),
            seen_payloads_loaded: false,
        }
    }

    /// Sidecar next to the history file listing SHA-256 digests of known appended
    /// payloads, one per line.
    fn fingerprint_index_path(&self) -> PathBuf {
        PathBuf::from(format!("{}.fingerprints", self.path.to_string_lossy()))
    }

    fn start_batch(&mut self, title: &str) {
        if self.buffer.is_empty() {
            // Write the header only while the archive file does not exist yet;
            // later flushes run in append mode and add new batches only.
            // Each batch is preceded by a separator line so humans and tools can
            // read the file in blocks.
            if !self.path.exists() {
                self.buffer.push_str(
                    "# Overflow History Archive\n\nThe content below was moved out of the context window; use the read_file tool to read this file back when earlier context is needed.\n",
                );
            }
            self.buffer.push_str(BATCH_SEPARATOR);
            self.payload_offset = self.buffer.len();
        }
        if !title.trim().is_empty() {
            self.buffer.push_str("## ");
            self.buffer.push_str(title.trim());
            self.buffer.push_str("\n\n");
        }
    }

    pub(super) fn push_messages(&mut self, messages: &[Message]) {
        if messages.is_empty() {
            return;
        }
        self.start_batch("Removed messages (verbatim)");
        for msg in messages {
            let text = value_to_string(&msg.content);
            match msg.role.as_str() {
                "user" => {
                    self.buffer.push_str("## User\n\n");
                    self.buffer.push_str(&text);
                    self.buffer.push_str("\n\n");
                }
                "assistant" => {
                    self.buffer.push_str("## Assistant\n\n");
                    self.buffer.push_str(&text);
                    self.buffer.push_str("\n\n");
                }
                "tool" => {
                    self.buffer.push_str("### Tool result\n\n");
                    self.buffer.push_str(&text);
                    self.buffer.push_str("\n\n");
                }
                _ => {
                    self.buffer.push_str("### ");
                    self.buffer.push_str(&msg.role);
                    self.buffer.push_str("\n\n");
                    self.buffer.push_str(&text);
                    self.buffer.push_str("\n\n");
                }
            }
            self.push_raw_message_json(msg);
        }
    }

    fn push_raw_message_json(&mut self, msg: &Message) {
        let Ok(json) = serde_json::to_string_pretty(msg) else {
            return;
        };
        self.buffer.push_str("raw_message_json:\n```json\n");
        self.buffer.push_str(&json);
        self.buffer.push_str("\n```\n\n");
    }

    fn push_truncated_field(&mut self, message: &Message, field: MutableMessageField) -> bool {
        let Some(original) = field.original_text(message) else {
            return false;
        };
        self.start_batch("Truncated field original text");
        self.buffer.push_str("### Field original text\n\n");
        self.buffer.push_str("- role: ");
        self.buffer.push_str(&message.role);
        self.buffer.push('\n');
        if let Some(tool_call_id) = message.tool_call_id.as_deref() {
            self.buffer.push_str("- tool_call_id: ");
            self.buffer.push_str(tool_call_id);
            self.buffer.push('\n');
        }
        self.buffer.push_str("- field: ");
        self.buffer.push_str(&field.archive_label());
        self.buffer.push_str("\n\n");
        self.buffer.push_str("Begin original text\n");
        self.buffer.push_str(&original);
        self.buffer.push_str("\nEnd original text\n\n");
        self.push_raw_message_json(message);
        true
    }

    pub(super) fn flush(&mut self) -> bool {
        if self.buffer.is_empty() {
            return false;
        }
        let payload_start = self.payload_offset.min(self.buffer.len());
        let payload = &self.buffer.as_bytes()[payload_start..];
        if payload.is_empty() {
            // Only the reusable header/separator is pending.
            return true;
        }
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let Ok(mut archive) = open_append_archive(&self.path) else {
            return false;
        };
        // Hold the same archive lock across validation, append and indexing so
        // another sink cannot interleave batches or race the deduplication.
        if archive.lock().is_err() {
            return false;
        }
        if !self.seen_payloads_loaded {
            self.seen_payloads_loaded = true;
            let index = fs::read(self.fingerprint_index_path()).unwrap_or_default();
            self.seen_payloads.extend(
                index
                    .split(|byte| *byte == b'\n')
                    .filter_map(|line| std::str::from_utf8(line).ok())
                    .map(str::trim)
                    .filter(|line| {
                        line.len() == 64 && line.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
                    .map(str::to_owned),
            );
        }
        let digest = content_sha256_hex(payload);
        if self.seen_payloads.contains(&digest) {
            match contains_archived_batch(&mut archive, payload) {
                Ok(true) => return true,
                // The body may have been lost while the index survived. Append
                // the complete batch, retaining every byte already on disk.
                Ok(false) => {}
                Err(_) => return false,
            }
        }
        if archive
            .write_all(self.buffer.as_bytes())
            .and_then(|()| archive.sync_data())
            .is_err()
        {
            return false;
        }
        // An index failure only loses a deduplication hint.
        if self.seen_payloads.insert(digest.clone()) {
            let _ = append_fingerprint(&self.fingerprint_index_path(), &digest);
        }
        true
    }

    pub(super) fn file_path(&self) -> &Path {
        &self.path
    }
}

fn open_append_archive(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).append(true).read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::other("archive target must be a regular file"));
    }
    Ok(file)
}

fn append_fingerprint(path: &Path, digest: &str) -> io::Result<()> {
    let mut index = open_append_archive(path)?;
    let mut last = [b'\n'];
    if index.metadata()?.len() != 0 {
        index.seek(SeekFrom::End(-1))?;
        index.read_exact(&mut last)?;
    }
    // A torn or malformed final line must not absorb a valid new hint.
    let prefix = if last[0] == b'\n' { "" } else { "\n" };
    index.write_all(format!("{prefix}{digest}\n").as_bytes())?;
    index.sync_data()
}

/// Scan only after an index hit. Seek from a batch separator to compare the
/// complete payload without allocating a copy of the growing archive.
fn contains_archived_batch(archive: &mut File, payload: &[u8]) -> io::Result<bool> {
    let separator = BATCH_SEPARATOR.as_bytes();
    let archive_len = archive.metadata()?.len();
    archive.seek(SeekFrom::Start(0))?;
    let mut scanned = 0;
    let mut retained = 0;
    let mut scan = [0; 8 * 1024];
    let mut compare = [0; 8 * 1024];
    while scanned < archive_len {
        let limit = (archive_len - scanned).min((scan.len() - retained) as u64) as usize;
        let read = archive.read(&mut scan[retained..retained + limit])?;
        if read == 0 {
            return Ok(false);
        }
        let start = scanned - retained as u64;
        scanned += read as u64;
        let end = retained + read;
        for (i, window) in scan[..end].windows(separator.len()).enumerate() {
            if window != separator {
                continue;
            }
            let offset = start + (i + separator.len()) as u64;
            if archive_len - offset < payload.len() as u64 {
                return Ok(false);
            }
            archive.seek(SeekFrom::Start(offset))?;
            let mut matches = true;
            for expected in payload.chunks(compare.len()) {
                let actual = &mut compare[..expected.len()];
                archive.read_exact(actual)?;
                if &*actual != expected {
                    matches = false;
                    break;
                }
            }
            if matches {
                return Ok(true);
            }
            archive.seek(SeekFrom::Start(scanned))?;
        }
        retained = end.min(separator.len() - 1);
        scan.copy_within(end - retained..end, 0);
    }
    Ok(false)
}

pub(in crate::ai) fn archive_messages_to_overflow(
    messages: &[Message],
    overflow_dir: Option<&Path>,
) -> Option<String> {
    let dir = overflow_dir?;
    let mut sink = OverflowSink::new(dir);
    sink.push_messages(messages);
    sink.flush()
        .then(|| sink.file_path().to_string_lossy().to_string())
}

/// Internal notes may hold folded evidence, recovery instructions, or runtime
/// persisted state, so they must never be dropped silently. Each note is written
/// to its own content-addressed file, so repeated compression rounds reuse the
/// same path instead of appending the same body again.
pub(super) fn archive_internal_notes_deduplicated(
    messages: &[Message],
    overflow_dir: Option<&Path>,
) -> Result<Option<PathBuf>, ()> {
    let notes: Vec<&Message> = messages
        .iter()
        .filter(|message| message.role == ROLE_INTERNAL_NOTE)
        .collect();
    if notes.is_empty() {
        return Ok(None);
    }
    let Some(root) = overflow_dir else {
        return Err(());
    };
    let archive_dir = root.join(INTERNAL_NOTE_OVERFLOW_DIR);
    for message in notes {
        let raw_json = serde_json::to_string_pretty(message).map_err(|_| ())?;
        let body = format!(
            "# Internal context note (verbatim)\n\n{}\n\nraw_message_json:\n```json\n{}\n```\n",
            value_to_string(&message.content),
            raw_json
        );
        let digest = content_sha256_hex(body.as_bytes());
        // 24 hex chars (96 bits); readers locate these files by scanning the
        // directory, never by reconstructing the name from the digest.
        let write =
            PlannedArchiveWrite::new(archive_dir.join(format!("{}.md", &digest[..24])), body);
        if !write.commit() {
            return Err(());
        }
    }
    Ok(Some(archive_dir))
}

pub(super) fn insert_internal_note_archive_note_if_needed(
    messages: &mut Vec<Message>,
    archive_dir: Option<&Path>,
) {
    let Some(archive_dir) = archive_dir else {
        return;
    };
    let archive_note = format!(
        "{ARCHIVE_NOTE_PREFIX}\nEarlier internal context notes were archived verbatim.\n{ARCHIVE_DIRECTORY_PATH_PREFIX}{}\nUse search_overflow with scope=tool_outputs and file_pattern '*{}*' to locate relevant entries, then use read_file to inspect the source file.",
        archive_dir.to_string_lossy(),
        INTERNAL_NOTE_OVERFLOW_DIR
    );
    insert_archive_note_if_missing(messages, archive_note);
}

pub(super) fn archive_truncated_field_to_overflow(
    message: &Message,
    field: MutableMessageField,
    overflow_dir: Option<&Path>,
) -> Option<String> {
    let dir = overflow_dir?;
    let mut sink = OverflowSink::new(dir);
    if !sink.push_truncated_field(message, field) {
        return None;
    }
    sink.flush()
        .then(|| sink.file_path().to_string_lossy().to_string())
}

pub(super) fn insert_overflow_archive_note_if_exists(
    messages: &mut Vec<Message>,
    overflow_dir: Option<&Path>,
) {
    let Some(dir) = overflow_dir else {
        return;
    };
    let archive_path = dir.join(OVERFLOW_HISTORY_FILENAME);
    if archive_path.is_file() {
        let archive_note = build_overflow_placeholder(&archive_path.to_string_lossy());
        insert_archive_note_if_missing(messages, archive_note);
    }
}

pub(in crate::ai) fn compressed_tool_evidence_exceeds_inline_budget(messages: &[Message]) -> bool {
    messages
        .iter()
        .filter(|message| is_compressed_tool_evidence_note(message))
        .map(message_billable_chars)
        .sum::<usize>()
        > MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS
}

/// Folded tool-group notes are a short-term recall window for older evidence, not
/// a ledger that stays fully inlined forever. Keep the most recent contiguous
/// window within a fixed char budget, retaining the newest note even if it alone
/// exceeds the cap. Older notes are archived with zero compression first and
/// removed from messages only after the write succeeds.
/// This keeps long tool chains from crowding the context with hundreds of ~1 KiB
/// notes.
pub(super) fn trim_compressed_tool_evidence_to_inline_budget(
    messages: Vec<Message>,
    overflow_dir: Option<&Path>,
) -> Vec<Message> {
    trim_compressed_tool_evidence_with_status(messages, overflow_dir).0
}

pub(super) fn trim_compressed_tool_evidence_with_status(
    messages: Vec<Message>,
    overflow_dir: Option<&Path>,
) -> (Vec<Message>, Option<ContextCompressionStatus>) {
    trim_archived_note_window(
        messages,
        overflow_dir,
        MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS,
        is_compressed_tool_evidence_note,
    )
}

pub(super) struct ArchivedNoteWindowPlan {
    messages: Vec<Message>,
    dropped: Vec<Message>,
    overflow_dir: PathBuf,
}

impl ArchivedNoteWindowPlan {
    pub(super) fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub(super) fn commit(&self) -> bool {
        let mut sink = OverflowSink::new(&self.overflow_dir);
        sink.push_messages(&self.dropped);
        sink.flush()
    }

    pub(super) fn into_messages(self) -> Vec<Message> {
        self.messages
    }
}

/// Compose this pure plan with a tool-group fold before comparing budgets, so
/// transient folded notes do not force an unnecessarily small recent window.
pub(super) fn plan_compressed_tool_evidence_window(
    messages: &[Message],
    overflow_dir: Option<&Path>,
) -> Result<Option<ArchivedNoteWindowPlan>, ContextCompressionStatus> {
    plan_archived_note_window(
        messages,
        overflow_dir,
        MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS,
        is_compressed_tool_evidence_note,
    )
}

/// Keep the most recent contiguous window of source-bound memory increments that
/// fits `inline_char_cap`.
///
/// Increments are compaction products appended once per compression round, and
/// their prefix is registered as a summary prefix, so every record stays inside the
/// protected leading run: neither the shrinker nor tail truncation can reclaim one.
/// Without an independent cap the head therefore grows by one record per round
/// forever. Older records are written to the overflow archive verbatim first and
/// dropped from the projection only after that write succeeds, leaving one unified
/// back-reference; the newest record always stays inline, so a single oversized
/// record cannot leave the memory window empty.
pub(super) fn trim_incremental_summary_notes_to_inline_budget(
    messages: Vec<Message>,
    overflow_dir: Option<&Path>,
    inline_char_cap: usize,
) -> Vec<Message> {
    trim_incremental_summary_notes_with_status(messages, overflow_dir, inline_char_cap).0
}

pub(super) fn trim_incremental_summary_notes_with_status(
    messages: Vec<Message>,
    overflow_dir: Option<&Path>,
    inline_char_cap: usize,
) -> (Vec<Message>, Option<ContextCompressionStatus>) {
    trim_archived_note_window(
        messages,
        overflow_dir,
        inline_char_cap,
        is_incremental_summary,
    )
}

/// Both capped note windows retain their newest record and archive older records
/// before removal. Return archive failures separately so a later successful
/// global-budget pass cannot hide a failed prepass or cache it as complete.
fn trim_archived_note_window(
    messages: Vec<Message>,
    overflow_dir: Option<&Path>,
    inline_char_cap: usize,
    is_note: fn(&Message) -> bool,
) -> (Vec<Message>, Option<ContextCompressionStatus>) {
    let plan = match plan_archived_note_window(&messages, overflow_dir, inline_char_cap, is_note) {
        Ok(Some(plan)) => plan,
        Ok(None) => return (messages, None),
        Err(status) => return (messages, Some(status)),
    };
    if !plan.commit() {
        return (
            messages,
            Some(ContextCompressionStatus::ArchiveCommitFailed),
        );
    }
    (plan.into_messages(), None)
}

fn plan_archived_note_window(
    messages: &[Message],
    overflow_dir: Option<&Path>,
    inline_char_cap: usize,
    is_note: fn(&Message) -> bool,
) -> Result<Option<ArchivedNoteWindowPlan>, ContextCompressionStatus> {
    let sizes: Vec<usize> = messages
        .iter()
        .filter(|message| is_note(message))
        .map(message_billable_chars)
        .collect();
    if sizes.iter().sum::<usize>() <= inline_char_cap {
        return Ok(None);
    }
    let mut keep_from = sizes.len();
    let mut kept_chars = 0usize;
    for (index, chars) in sizes.iter().enumerate().rev() {
        if keep_from == sizes.len() || kept_chars.saturating_add(*chars) <= inline_char_cap {
            keep_from = index;
            kept_chars = kept_chars.saturating_add(*chars);
        } else {
            break;
        }
    }
    if keep_from == 0 {
        return Ok(None);
    }
    // Demoting without an archive sink would lose the records silently.
    let Some(overflow_dir) = overflow_dir else {
        return Err(ContextCompressionStatus::MissingArchiveSink);
    };

    let dropped: Vec<Message> = messages
        .iter()
        .filter(|message| is_note(message))
        .take(keep_from)
        .cloned()
        .collect();
    let mut messages = messages.to_vec();
    let mut ordinal = 0usize;
    messages.retain(|message| {
        if !is_note(message) {
            return true;
        }
        let keep = ordinal >= keep_from;
        ordinal += 1;
        keep
    });
    insert_archive_note_if_missing(
        &mut messages,
        build_overflow_placeholder(
            &overflow_dir
                .join(OVERFLOW_HISTORY_FILENAME)
                .to_string_lossy(),
        ),
    );
    Ok(Some(ArchivedNoteWindowPlan {
        messages,
        dropped,
        overflow_dir: overflow_dir.to_path_buf(),
    }))
}

pub(super) fn build_overflow_placeholder(file_path: &str) -> String {
    let mut out = String::new();
    out.push_str(ARCHIVE_NOTE_PREFIX);
    out.push_str(
        "\nEarlier raw conversation messages moved out of the context window and remain verbatim in the session archive.\n",
    );
    out.push_str(ARCHIVE_FILE_PATH_PREFIX);
    out.push_str(file_path);
    out.push('\n');
    out.push_str("Read this archive only when needed; start with read_file offset=1 limit=200.\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_notes_use_the_english_v2_protocol() {
        let placeholder = build_overflow_placeholder("/sessions/example/overflow-history.md");
        assert!(placeholder.starts_with("[archive-pointer-v2]\n"));
        assert!(placeholder.contains("archive_file_path: /sessions/example/overflow-history.md"));
        assert!(placeholder.is_ascii());
        assert!(placeholder.chars().count() <= 320, "{placeholder}");

        let mut messages = Vec::new();
        insert_internal_note_archive_note_if_needed(
            &mut messages,
            Some(Path::new("/sessions/example/internal-note-overflow")),
        );
        let note = messages[0].content.as_str().expect("archive note text");
        assert!(note.starts_with("[archive-pointer-v2]\n"));
        assert!(note.contains("archive_directory_path: /sessions/example/internal-note-overflow"));
        // Recovery guidance must stay narrow (tool_outputs + directory-level
        // file_pattern); widening it again also requires a PROJECTION_VERSION
        // bump so persisted projections cannot keep serving the old guidance.
        assert!(note.contains("scope=tool_outputs"));
        assert!(note.contains("file_pattern '*internal-note-overflow*'"));
        assert!(note.is_ascii());
    }

    #[test]
    fn archive_note_insertion_deduplicates_compact_and_full_forms_by_path() {
        let path = "/sessions/example/overflow-history.md";
        let compact = super::super::build_minimal_archive_file_pointer(path);
        let mut messages = Vec::new();
        insert_archive_note_if_missing(&mut messages, compact.clone());
        insert_archive_note_if_missing(&mut messages, build_overflow_placeholder(path));

        assert_eq!(messages.len(), 1);
        assert_eq!(value_to_string(&messages[0].content), compact);

        insert_archive_note_if_missing(
            &mut messages,
            build_overflow_placeholder("/sessions/example/other-overflow-history.md"),
        );
        assert_eq!(messages.len(), 2);
    }
}
