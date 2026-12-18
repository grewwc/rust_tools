//! search_overflow — ranked retrieval over the session overflow archive
//!
//! Content moved out of context is archived into session assets (verbatim
//! unless noted):
//! - `overflow-history.md`: original folded messages (user/assistant/tool results)
//! - `summary-sources/`: raw message records behind compressed summary increments
//!   (one serialized message per line; searched alongside `overflow-history.md`
//!   rather than with the tool-output snapshots, since it holds the same class of
//!   content; written by `history/compress/incremental.rs`)
//! - `tool-overflow-compressed/`: full snapshots of individual tool results
//! - `folded-tool-groups/`: request-projection copies of wholly folded tool-call
//!   groups (high-precision tool results appear as spill stubs or as full-text
//!   copies kept verbatim at fold time; lossy results may be reduced to a summary)
//! - `pruned-folds/`: exact copies of folded tool-round notes taken right before
//!   an explicit prune (projection copies; written by
//!   `history/compress/folded_prune.rs`)
//! - `internal-note-overflow/`: internal context notes trimmed by budget
//! - `context-checkpoints/`: assistant-derived checkpoint bodies (unverified)
//! - `tool-overflow/`: verbatim oversized live tool results
//! - `user-overflow-preserved/`, `image-overflow-preserved/`: kept user turns/images
//!
//! The model usually knows roughly *what* was archived but not the exact path or
//! wording, so retrieval must tolerate vocabulary drift. This tool therefore runs
//! a small ranking engine of its own instead of the shared single-pattern grep:
//!
//! 1. **Term fan-out**: by default a non-regex query is split into whitespace-separated
//!    terms searched as an OR, plus the full query as a phrase when it has more
//!    than one term. A near-miss on one word no longer produces zero hits.
//! 2. **TF-IDF-flavoured scoring**: rare-in-corpus terms outweigh common ones,
//!    whole-word and path hits get bonuses, and multi-term coverage lifts
//!    full-cover lines and files above single-term ones, with nearer terms
//!    outranking scattered ones.
//! 3. **Fair-share visibility**: relevance order rotates through ranked files.
//!    Root and file reservations yield room to candidates below both caps,
//!    then lift when no remaining file is below both caps. This keeps noisy
//!    archives from hiding small sources without wasting leftover budget.
//! 4. **Budget-aware excerpts**: candidate pools are never truncated by a fixed
//!    per-file ceiling — a hit ranked below the top dozen of one large file stays
//!    selectable — and rendering hides surplus lines with an accurate count
//!    instead of cutting excerpts away. Long lines are windowed around the first
//!    match (`…` marks elided text) to keep excerpts focused on the hit.
//!    Explicit matching, source-kind, and recency controls narrow recovery;
//!    identical normalized lines across roots keep the most direct source.
//!
//! Results stay verbatim excerpts with absolute paths and line numbers so they
//! can be fed directly into `read_file`.
//!
//! Safety: the search root is never taken from caller input; it is derived only
//! from `current_session_assets_dir()`, and errors out when no driver context is
//! active. Discovered symlinks are excluded; both scanning and excerpt rendering
//! use the session-bound reader, which opens every path component without
//! following symlinks on Unix.

#[cfg(not(unix))]
use std::fs;
use std::io::Read;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use regex::{Regex, RegexBuilder, RegexSet, RegexSetBuilder};
use rust_tools::commonw::{FastMap as FxHashMap, FastSet as FxHashSet};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ai::history::compress::{
    CONTEXT_CHECKPOINT_MARKER_PREFIX, PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX,
    QUERY_MEMORY_INDEX_PREFIX, SOURCE_DIR, decode_persisted_plaintext_reasoning,
    is_persisted_reasoning_replay, is_summary_note_text,
};
use crate::ai::history::session_snapshot::quote_json;
use crate::ai::history::{
    CanonicalHistoryReader, Message, SessionStore, StoredMessage, has_runtime_message_metadata,
    value_to_string, with_canonical_history_sqlite,
};
use crate::ai::tools::common::{
    ToolHistoryPolicy, ToolHistoryPolicyRegistration, ToolLossyCompressPolicy, ToolParallelPolicy,
    ToolParallelPolicyRegistration, ToolPrunePolicy, ToolRegistration, ToolRetryPolicy,
    ToolRetryPolicyRegistration, ToolSpec,
};
use crate::ai::tools::storage::file_store::current_session_assets_dir;
use crate::ai::tools::storage::overflow_cache;

// Share the content-read boundary with automatic recall, but not its scan
// budgets: manual recovery must still reach large files and late/deep paths.
#[path = "../driver/turn_runtime/context_memory_archive.rs"]
mod archive_files;

/// Cache key for one opened archive file: the descriptor-observed identity
/// plus the identity of the session root it was opened through. Every cache in
/// this module keys on this value, so a body or a scan result is only ever
/// served for the exact file version it was produced from.
fn file_version(
    archive: &archive_files::ArchiveRoot,
    identity: archive_files::FileIdentity,
) -> overflow_cache::FileVersion {
    let (root_dev, root_ino) = archive.root_identity();
    overflow_cache::FileVersion {
        len: identity.len,
        mtime: identity.mtime,
        dev: identity.dev,
        ino: identity.ino,
        ctime_sec: identity.ctime_sec,
        ctime_nsec: identity.ctime_nsec,
        root_dev,
        root_ino,
    }
}

fn read_archive_text(archive: &archive_files::ArchiveRoot, path: &Path) -> Option<Arc<str>> {
    read_archive_text_versioned(archive, path, true).map(|(content, _)| content)
}

/// One verified read of an archive file. `content` is `None` for a non-UTF-8
/// body; `hash` is set only by a hashed read.
struct ArchiveBody {
    content: Option<Arc<str>>,
    version: overflow_cache::FileVersion,
    hash: Option<[u8; 32]>,
}

/// Same as `read_archive_text`, plus the file/session-root version the content
/// corresponds to — the identity observed on the safe-open descriptor. A cache
/// hit only ever returns a body stored under exactly this version, so the
/// caller can rely on it for scan/render version comparisons.
fn read_archive_text_versioned(
    archive: &archive_files::ArchiveRoot,
    path: &Path,
    use_cache: bool,
) -> Option<(Arc<str>, overflow_cache::FileVersion)> {
    let ArchiveBody {
        content, version, ..
    } = read_archive_body(archive, path, use_cache, false)?;
    Some((content?, version))
}

/// Always open through the session-bound safe path (O_NOFOLLOW on every
/// component) before touching the cache: a body must never be served for a
/// path the safe reader would refuse, so a symlink swap can never bypass
/// the boundary through a cached copy. The descriptor also yields the
/// version the cache is keyed on, tying the body to the file actually
/// opened.
///
/// A hashed read never consults the cache and additionally returns the SHA-256
/// of the raw bytes, including for a non-UTF-8 body. Cursor snapshots use it so
/// one read serves both the scan and the archive fingerprint.
fn read_archive_body(
    archive: &archive_files::ArchiveRoot,
    path: &Path,
    use_cache: bool,
    hash_content: bool,
) -> Option<ArchiveBody> {
    // A concurrent rewrite can tear the read, mixing old and new content that
    // the pre-read identity would mislabel. Retry a bounded number of times,
    // then treat the file as unreadable instead of returning a mislabeled body.
    for _ in 0..3 {
        let (file, before) = archive.open_versioned(path)?;
        let version = file_version(archive, before);
        // Cursor snapshots read fresh bodies: rapid rewrites can share every
        // metadata field on filesystems whose timestamp updates are coalesced.
        if use_cache && let Some(cached) = overflow_cache::cached_text(path, version) {
            return Some(ArchiveBody {
                content: Some(cached),
                version,
                hash: None,
            });
        }
        // Preserve full-file manual search semantics. Output is bounded
        // separately; scan work and resident hit metadata are not bounded by
        // automatic-recall limits. A fresh budget on each read prevents earlier
        // files hiding later ones.
        let mut remaining_bytes = usize::MAX;
        let Some((bytes, after)) =
            archive.read_opened_bytes(file, usize::MAX, &mut remaining_bytes)
        else {
            return None;
        };
        if after != before {
            continue;
        }
        let hash = hash_content.then(|| Sha256::digest(&bytes).into());
        #[cfg(test)]
        FULL_READS.with(|count| count.set(count.get() + 1));
        let Ok(text) = String::from_utf8(bytes) else {
            return Some(ArchiveBody {
                content: None,
                version,
                hash,
            });
        };
        // Test-only seam: let a test rewrite the file inside the read-to-store
        // window, proving the cache binds a body only to the identity observed on
        // the descriptor that produced it.
        #[cfg(test)]
        STORE_HOOK.with(|cell| {
            if let Some(hook) = cell.borrow_mut().take() {
                hook();
            }
        });
        overflow_cache::store_text(path, version, &text);
        return Some(ArchiveBody {
            content: Some(Arc::from(text.as_str())),
            version,
            hash,
        });
    }
    None
}

// Test-only: full body reads performed on this thread, so a test can pin how
// often one request re-reads the corpus. Thread-local like the hooks below;
// fixtures stay below the parallel-scan threshold so every read lands here.
#[cfg(test)]
thread_local! {
    static FULL_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Test-only: regex scan passes run on this thread, so a test can prove the
// scan cache skipped them. Thread-local like `FULL_READS`; fixtures stay below
// the parallel-scan threshold so every scan lands here.
#[cfg(test)]
thread_local! {
    static REGEX_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Test-only seam: a hook fired once after pass A/B completes and before
// excerpt rendering, so a test can modify archive files between the scan and
// the render pass. Lives in the calling thread, where the whole search runs
// (parallel pass A uses scoped worker threads), so parallel tests cannot
// observe each other's hooks.
#[cfg(test)]
thread_local! {
    static RENDER_HOOK: std::cell::RefCell<Option<Box<dyn Fn()>>> =
        const { std::cell::RefCell::new(None) };
}

// Test-only seam: a hook fired once after the content is read and before it is
// stored in the cache, so a test can rewrite the file inside the read-to-store
// window — the exact window in which a pre-fix cache could bind an old body to
// a new file's fingerprint. Same one-shot per-thread pattern as `RENDER_HOOK`.
#[cfg(test)]
thread_local! {
    static STORE_HOOK: std::cell::RefCell<Option<Box<dyn Fn()>>> =
        const { std::cell::RefCell::new(None) };
}

/// Hard ceiling of matched lines returned (mirrors the shared engine cap).
const MAX_MATCHES: usize = 200;
const CURSOR_VERSION: u8 = 1;
const MAX_CURSOR_LENGTH: usize = 256;
const CURSOR_BITMAP_BYTES: usize = MAX_MATCHES.div_ceil(8);
const CURSOR_BODY_BYTES: usize = 1 + 32 + 32 + 8 + CURSOR_BITMAP_BYTES;
const INVALID_CURSOR: &str = "Invalid search_overflow cursor; restart with cursor='start'.";
const CURSOR_MISMATCH: &str = "search_overflow cursor parameters changed; repeat the original query, filters, context_lines, and max_results, or restart with cursor='start'.";
const STALE_CURSOR: &str = "search_overflow cursor stale: archive changed or unavailable; restart without cursor or with cursor='start'.";
const VIEW_FILES_CURSOR: &str = "view='files' lists every matching file in one call and does not page; omit cursor, or use the default view='excerpts' with cursor='start'.";
/// Matching line numbers listed per file in the `view='files'` map. The count
/// still reports every match, so a file with more hits than this shows its
/// highest-ranked lines, printed in ascending file order.
const MAX_MAP_LINES_PER_FILE: usize = 5;
/// Longest query echoed by the file-map footer, in characters. The body
/// already names the files; the echo only labels the map, so a pasted
/// paragraph must not spend the footer reserve.
const MAX_MAP_QUERY_CHARS: usize = 120;
/// Byte twin of the char cap. Four-byte characters would turn the 120-character
/// allowance into 480 bytes, which with the footer's fixed text (about 330
/// bytes) overruns `FOOTER_RESERVE_CHARS`; at this cap the worst-case footer
/// stays near 570 bytes.
const MAX_MAP_QUERY_BYTES: usize = 240;
/// Soft reservation ceiling for one file, preserving room for other candidates.
/// Its budget-derived value and lifting behavior keep surplus hits selectable.
const MAX_SNIPPETS_PER_FILE: usize = 12;
/// Soft reservation for one root, expressed as a multiple of its average share.
/// The reservation lifts when every remaining file is capped.
const FAIR_SHARE_MULTIPLE: usize = 2;
/// Fixed weight of an exact whole-query phrase hit versus single-term IDF mass.
const PHRASE_WEIGHT: f64 = 6.0;
/// Flat bonus for a line holding every caller-typed term of a multi-term
/// query. Such a line is stronger evidence than a line holding one term,
/// even when that one is rare; it stays below `PHRASE_WEIGHT` so an exact
/// phrase still outranks a scattered full cover.
const FULL_COVERAGE_LINE_BONUS: f64 = 3.0;
/// Maximum proximity bonus for a line with two or more caller-typed matches,
/// decaying linearly to zero over `PROXIMITY_WINDOW_CHARS`.
const PROXIMITY_WEIGHT: f64 = 2.0;
/// Character window for the proximity bonus: the smallest byte gap between two
/// caller-typed matches on the line, mapped linearly from full bonus at zero
/// gap to no bonus at or beyond this width.
const PROXIMITY_WINDOW_CHARS: usize = 80;
/// Score weight of a derived CJK bigram relative to a term as typed. The
/// expansion exists to widen recall in unsegmented text; a line that merely
/// shares a two-character fragment must not outweigh one holding the full run.
const CJK_BIGRAM_WEIGHT: f64 = 0.35;
/// Ceiling on derived CJK bigram patterns per query, so a long Chinese sentence
/// cannot fan out into an unbounded set of per-line regex probes.
const MAX_CJK_BIGRAMS: usize = 24;
/// Maximum rendered output in bytes.
const MAX_OUTPUT_CHARS: usize = 24_000;
/// Longest text rendered from a single archive line, in characters (the byte
/// budget around it is enforced separately). An arbitrarily long line (minified
/// JSON, a base64 payload) would otherwise consume the whole output budget and
/// could cut away the very term that matched it.
const MAX_RENDERED_LINE_CHARS: usize = 600;
/// Maximum byte size of the search accounting and narrowing block.
const MAX_FOOTER_BYTES: usize = 600;
/// Space held back for notices and accounting. Footer metadata shrinks within
/// the remaining space instead of displacing already budgeted excerpts.
const FOOTER_RESERVE_CHARS: usize = 700;
const LARGE_RESULT_COUNT: usize = 50;
const MARKER_LEGEND: &str = "markers: >> whole-query phrase hit, >t typed-term hit, >b CJK-fragment hit (the phrase may be absent — verify with read_file), two spaces = context line; matching ignores case by default, so a hit may differ in casing from the query\n";
const CONTEXT_DROP_NOTE: &str =
    "context lines were dropped to fit more matches; lower max_results to restore context.\n";
const SURROUNDING_CONTEXT_HINT: &str =
    "Use `read_file` on listed absolute paths for surrounding context.\n";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SearchScope {
    /// All session archive content.
    All,
    /// Original messages: overflow-history.md, the raw records behind
    /// compressed summary increments (summary-sources/), and preserved user
    /// turns (user-overflow-preserved/).
    History,
    /// Tool snapshots, folded groups, internal notes, and checkpoint bodies.
    ToolOutputs,
}

impl SearchScope {
    fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::History => "history",
            Self::ToolOutputs => "tool_outputs",
        }
    }

    /// Parses the caller-supplied scope. Unknown values are rejected instead
    /// of widening to the full corpus: a typo'd scope would otherwise scan
    /// everything (slow) and drown the answer in out-of-scope noise.
    fn parse(raw: &str) -> Result<SearchScope, String> {
        match raw.trim() {
            "all" => Ok(SearchScope::All),
            "history" => Ok(SearchScope::History),
            "tool_outputs" => Ok(SearchScope::ToolOutputs),
            other => Err(format!(
                "Invalid scope '{}': expected one of 'all', 'history', 'tool_outputs'",
                other
            )),
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum SearchOrder {
    #[default]
    Relevance,
    Recent,
}

impl SearchOrder {
    fn as_str(self) -> &'static str {
        match self {
            Self::Relevance => "relevance",
            Self::Recent => "recent",
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum MatchMode {
    #[default]
    Any,
    All,
    Phrase,
}

impl MatchMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::All => "all",
            Self::Phrase => "phrase",
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum SearchKind {
    #[default]
    All,
    Evidence,
    Derived,
}

impl SearchKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Evidence => "evidence",
            Self::Derived => "derived",
        }
    }
}

/// Output shape of a search. `Excerpts` renders verbatim lines; `Files`
/// renders one line per matching file (path, count, ranked matching lines) so
/// the caller can see every hit source in a single call before reading.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum SearchView {
    #[default]
    Excerpts,
    Files,
}

impl SearchView {
    fn as_str(self) -> &'static str {
        match self {
            Self::Excerpts => "excerpts",
            Self::Files => "files",
        }
    }
}

#[derive(Clone, Copy, Default, serde::Deserialize)]
#[serde(default)]
struct SearchOptions {
    order: SearchOrder,
    #[serde(rename = "match")]
    match_mode: MatchMode,
    kind: SearchKind,
    view: SearchView,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ArchiveSource {
    ToolOutput,
    History,
    Preserved,
    Folded,
    InternalNote,
    Summary,
    Checkpoint,
}

const ARCHIVE_SOURCES: &[(&str, ArchiveSource)] = &[
    ("tool-overflow-compressed", ArchiveSource::ToolOutput),
    ("tool-overflow", ArchiveSource::ToolOutput),
    ("overflow-history.md", ArchiveSource::History),
    ("user-overflow-preserved", ArchiveSource::Preserved),
    ("image-overflow-preserved", ArchiveSource::Preserved),
    ("folded-tool-groups", ArchiveSource::Folded),
    ("pruned-folds", ArchiveSource::Folded),
    ("internal-note-overflow", ArchiveSource::InternalNote),
    (SOURCE_DIR, ArchiveSource::Summary),
    ("context-checkpoints", ArchiveSource::Checkpoint),
];

impl ArchiveSource {
    /// Whether files of this source are searchable under `kind`.
    ///
    /// `summary-sources/` holds the raw messages an incremental summary removed,
    /// so it is original evidence that happens to sit behind a derived summary.
    /// It answers to both kinds: classifying it as derived only made the
    /// documented "recent original result" recipe (`kind:'evidence'`) miss every
    /// original that path had archived.
    fn matches_kind(self, kind: SearchKind) -> bool {
        match (self, kind) {
            (_, SearchKind::All) => true,
            (
                Self::ToolOutput | Self::History | Self::Preserved | Self::Summary,
                SearchKind::Evidence,
            ) => true,
            (
                Self::Folded | Self::InternalNote | Self::Summary | Self::Checkpoint,
                SearchKind::Derived,
            ) => true,
            _ => false,
        }
    }

    fn priority(self) -> usize {
        match self {
            Self::ToolOutput => 0,
            Self::History | Self::Preserved => 1,
            Self::Folded => 2,
            Self::InternalNote => 3,
            Self::Summary => 4,
            Self::Checkpoint => 5,
        }
    }
}

fn archive_source(path: &Path, archive_root: &Path) -> ArchiveSource {
    let name = path
        .strip_prefix(archive_root)
        .ok()
        .and_then(|relative| relative.components().next());
    ARCHIVE_SOURCES
        .iter()
        .find(|(root, _)| name.is_some_and(|name| name.as_os_str() == *root))
        .map(|(_, source)| *source)
        // Unknown future recovery roots retain recall until explicitly classified.
        .unwrap_or(ArchiveSource::Preserved)
}

struct OverflowSearchParams<'a> {
    query: &'a str,
    is_regex: bool,
    /// Tool-entry matching ignores case by default so an unspecified flag cannot
    /// silently miss case-variant archived text; callers request strict matching
    /// with `case_sensitive: true`.
    case_sensitive: bool,
    context_lines: usize,
    max_results: usize,
    file_pattern: Option<&'a str>,
    scope: SearchScope,
    options: SearchOptions,
    cursor: Option<CursorInput>,
}

enum CursorInput {
    Start,
    Resume(SearchCursor),
}

/// The offset names the first unseen candidate in the fixed-page-size stream.
/// Grouped rendering can emit later candidates before an output-budget stop;
/// the bounded bitmap remembers those emissions without skipping the gap.
#[derive(Clone, Default)]
struct CursorPosition {
    offset: usize,
    emitted: [u8; CURSOR_BITMAP_BYTES],
}

impl CursorPosition {
    fn contains(&self, index: usize) -> bool {
        index < MAX_MATCHES && self.emitted[index / 8] & (1 << (index % 8)) != 0
    }

    fn insert(&mut self, index: usize) {
        self.emitted[index / 8] |= 1 << (index % 8);
    }

    fn advance(&mut self, page_size: usize) {
        let count = (0..page_size)
            .take_while(|&index| self.contains(index))
            .count();
        let previous = self.clone();
        self.offset += count;
        self.emitted.fill(0);
        for index in count..page_size {
            if previous.contains(index) {
                self.insert(index - count);
            }
        }
    }
}

struct SearchCursor {
    query: [u8; 32],
    archive: [u8; 32],
    position: CursorPosition,
}

impl SearchCursor {
    fn encode(&self) -> String {
        let mut bytes = Vec::with_capacity(CURSOR_BODY_BYTES + 32);
        bytes.push(CURSOR_VERSION);
        bytes.extend_from_slice(&self.query);
        bytes.extend_from_slice(&self.archive);
        bytes.extend_from_slice(&(self.position.offset as u64).to_le_bytes());
        bytes.extend_from_slice(&self.position.emitted);
        let checksum = Sha256::digest(&bytes);
        bytes.extend_from_slice(&checksum);
        URL_SAFE_NO_PAD.encode(bytes)
    }

    fn decode(raw: &str) -> Result<Self, String> {
        if raw.len() > MAX_CURSOR_LENGTH {
            return Err(INVALID_CURSOR.into());
        }
        let bytes = URL_SAFE_NO_PAD.decode(raw).map_err(|_| INVALID_CURSOR)?;
        if bytes.len() != CURSOR_BODY_BYTES + 32 {
            return Err(INVALID_CURSOR.into());
        }
        if bytes[0] != CURSOR_VERSION {
            return Err(
                "Unsupported search_overflow cursor version; restart with cursor='start'.".into(),
            );
        }
        if Sha256::digest(&bytes[..CURSOR_BODY_BYTES])[..] != bytes[CURSOR_BODY_BYTES..] {
            return Err(INVALID_CURSOR.into());
        }
        let query = bytes[1..33].try_into().map_err(|_| INVALID_CURSOR)?;
        let archive = bytes[33..65].try_into().map_err(|_| INVALID_CURSOR)?;
        let offset = u64::from_le_bytes(bytes[65..73].try_into().map_err(|_| INVALID_CURSOR)?);
        let emitted = bytes[73..CURSOR_BODY_BYTES]
            .try_into()
            .map_err(|_| INVALID_CURSOR)?;
        Ok(Self {
            query,
            archive,
            position: CursorPosition {
                offset: usize::try_from(offset).map_err(|_| INVALID_CURSOR)?,
                emitted,
            },
        })
    }
}

fn parse_cursor(args: &Value) -> Result<Option<CursorInput>, String> {
    match args.get("cursor") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) if raw.is_empty() => Ok(None),
        Some(Value::String(raw)) if raw == "start" => Ok(Some(CursorInput::Start)),
        Some(Value::String(raw)) => {
            SearchCursor::decode(raw).map(|cursor| Some(CursorInput::Resume(cursor)))
        }
        Some(_) => Err(INVALID_CURSOR.into()),
    }
}

fn query_fingerprint(params: &OverflowSearchParams<'_>) -> [u8; 32] {
    Sha256::digest(
        serde_json::json!([
            params.query,
            params.is_regex,
            params.case_sensitive,
            params.options.order.as_str(),
            params.options.match_mode.as_str(),
            params.options.kind.as_str(),
            params.scope.as_str(),
            params
                .file_pattern
                .map(str::trim)
                .filter(|pattern| !pattern.is_empty()),
            params.context_lines,
            params.max_results.max(1),
        ])
        .to_string()
        .as_bytes(),
    )
    .into()
}

/// Identity of everything `compute_hits_for_source` reads from the query: the
/// pattern sources (`query`, `is_regex`, `match_mode`), their casing
/// (`case_sensitive`), and the line filters applied during the scan
/// (`match_mode`, `kind`). Selection and rendering controls (`order`,
/// `context_lines`, `max_results`, `scope`, `file_pattern`, `view`) cannot
/// change a file's hit list, so they are deliberately absent: a search that
/// only re-orders, re-pages, or re-filters reuses the cached scan. This is
/// separate from `query_fingerprint`, which is the cursor token contract.
fn scan_query_fingerprint(params: &OverflowSearchParams<'_>) -> [u8; 32] {
    Sha256::digest(
        serde_json::json!([
            params.query,
            params.is_regex,
            params.case_sensitive,
            params.options.match_mode.as_str(),
            params.options.kind.as_str(),
        ])
        .to_string()
        .as_bytes(),
    )
    .into()
}

fn cursor_position(params: &OverflowSearchParams<'_>) -> CursorPosition {
    match &params.cursor {
        Some(CursorInput::Resume(cursor)) => cursor.position.clone(),
        _ => CursorPosition::default(),
    }
}

fn complete_output(params: &OverflowSearchParams<'_>, output: String) -> String {
    if params.cursor.is_some() {
        serde_json::json!({"output": output, "has_more": false}).to_string()
    } else {
        output
    }
}

/// Parses tool arguments into the normalized search parameters, without the
/// driver-context lookup, so the tool-entry defaults (in particular
/// `case_sensitive`) are testable without a live session.
fn parse_search_params<'a>(args: &'a Value) -> Result<OverflowSearchParams<'a>, String> {
    let query = args["query"].as_str().ok_or("Missing 'query' parameter")?;
    if query.trim().is_empty() {
        return Err("query must not be empty".to_string());
    }
    let options: SearchOptions = serde_json::from_value(args.clone()).map_err(|error| {
        format!(
            "Invalid search options: {error}. Use order='relevance'|'recent', match='any'|'all'|'phrase', kind='all'|'evidence'|'derived', view='excerpts'|'files'."
        )
    })?;
    if options.match_mode == MatchMode::Phrase && args["is_regex"].as_bool().unwrap_or(false) {
        return Err("match='phrase' requires is_regex=false; use match='any' for a regex.".into());
    }
    let file_pattern = args["file_pattern"].as_str();
    // Reject an unsupported glob before any archive access, like the other
    // parameter errors, instead of letting it exclude every file silently.
    if let Some(pattern) = file_pattern.map(str::trim).filter(|p| !p.is_empty()) {
        glob_to_regex(pattern)?;
    }
    let cursor = parse_cursor(args)?;
    // The file map lists every matching file in one call, so there is nothing
    // to page over; a cursor here would be silently ignored or misread as a
    // partial listing.
    if options.view == SearchView::Files && cursor.is_some() {
        return Err(VIEW_FILES_CURSOR.into());
    }
    Ok(OverflowSearchParams {
        query,
        is_regex: args["is_regex"].as_bool().unwrap_or(false),
        case_sensitive: args["case_sensitive"]
            .as_bool()
            .unwrap_or(super::SEARCH_OVERFLOW_CASE_SENSITIVE_DEFAULT),
        context_lines: args["context_lines"].as_u64().unwrap_or(2).min(5) as usize,
        max_results: args["max_results"]
            .as_u64()
            .unwrap_or(50)
            .clamp(1, MAX_MATCHES as u64) as usize,
        file_pattern,
        scope: match args["scope"].as_str() {
            None => SearchScope::All,
            Some(raw) => SearchScope::parse(raw)?,
        },
        options,
        cursor,
    })
}

fn execute_search_overflow(args: &Value) -> Result<String, String> {
    if args["scope"].as_str().map(str::trim) == Some("canonical") {
        return execute_canonical_search_overflow(args);
    }
    if args
        .get("match_offset")
        .is_some_and(|value| !value.is_null())
    {
        return Err("'match_offset' requires scope='canonical' with query.".to_string());
    }
    let params = parse_search_params(args)?;
    let assets_dir = current_session_assets_dir().ok_or(
        "No active session archive: cannot resolve the current session's overflow directory.",
    )?;
    run_overflow_search(&assets_dir, &params)
}

// ─── Canonical-history recall ──────────────────────────────────────────────
//
// The archive search above only sees content that was moved out of context.
// `scope=canonical` is the complementary guarantee: every canonical message
// stays addressable by index/id/turn-independent browse and text search, even
// if it never left the projection or was folded without an archive pass. The
// database is opened read-only. Browse and indexed reads decode only selected
// rows; ranked searches stream the source and cache only match metadata.

const CANONICAL_PAGE_DEFAULT: usize = 10;
const CANONICAL_PAGE_MAX: usize = 30;
const CANONICAL_MATCH_DEFAULT: usize = 10;
const CANONICAL_MATCH_MAX: usize = 30;
const CANONICAL_BODY_DEFAULT_CHARS: usize = 4_000;
const CANONICAL_BODY_MAX_CHARS: usize = 4_000;
const CANONICAL_PREVIEW_CHARS: usize = 240;
const CANONICAL_REASONING_PREVIEW_CHARS: usize = 160;
const CANONICAL_RANK_CACHE_ENTRIES: usize = 4;
const CANONICAL_RANK_CACHE_MAX_MATCHES: usize = 32_768;

fn execute_canonical_search_overflow(args: &Value) -> Result<String, String> {
    let (path, session_id) = current_canonical_history()?;
    read_canonical_search(&path, &session_id, args)
}

fn read_canonical_search(path: &Path, session_id: &str, args: &Value) -> Result<String, String> {
    let file_identity = canonical_file_identity(path);
    canonical_read(with_canonical_history_sqlite(path, |reader| {
        render_canonical_source(
            &CanonicalSource::Sqlite {
                reader,
                path,
                file_identity,
            },
            session_id,
            args,
        )
    }))?
}

fn canonical_read<T>(result: std::io::Result<T>) -> Result<T, String> {
    result.map_err(|error| format!("Cannot read canonical session history: {error}"))
}

#[cfg(unix)]
fn canonical_file_identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.dev(), metadata.ino()))
}

#[cfg(not(unix))]
fn canonical_file_identity(_path: &Path) -> Option<(u64, u64)> {
    None
}

enum CanonicalSource<'source> {
    Sqlite {
        reader: CanonicalHistoryReader<'source>,
        path: &'source Path,
        file_identity: Option<(u64, u64)>,
    },
    #[cfg(test)]
    Fixture(&'source [StoredMessage]),
}

impl CanonicalSource<'_> {
    fn total(&self) -> usize {
        match self {
            Self::Sqlite { reader, .. } => reader.total,
            #[cfg(test)]
            Self::Fixture(messages) => messages.len(),
        }
    }

    fn read_index(&self, index: usize) -> Result<Option<StoredMessage>, String> {
        match self {
            Self::Sqlite { reader, .. } => canonical_read(reader.read_index(index)),
            #[cfg(test)]
            Self::Fixture(messages) => Ok(messages.get(index).cloned()),
        }
    }

    fn read_page(
        &self,
        from: Option<usize>,
        limit: usize,
        role: Option<&str>,
    ) -> Result<Vec<(usize, StoredMessage)>, String> {
        match self {
            Self::Sqlite { reader, .. } => canonical_read(reader.read_page(from, limit, role)),
            #[cfg(test)]
            Self::Fixture(messages) => {
                let matches_role = |(_, stored): &(usize, &StoredMessage)| {
                    role.is_none_or(|role| stored.message.role == role)
                };
                let selected: Vec<_> = if let Some(from) = from {
                    messages
                        .iter()
                        .enumerate()
                        .skip(from)
                        .filter(matches_role)
                        .take(limit)
                        .collect()
                } else {
                    messages
                        .iter()
                        .enumerate()
                        .rev()
                        .filter(matches_role)
                        .take(limit)
                        .collect()
                };
                let mut selected: Vec<_> = selected
                    .into_iter()
                    .map(|(index, stored)| (index, stored.clone()))
                    .collect();
                if from.is_none() {
                    selected.reverse();
                }
                Ok(selected)
            }
        }
    }

    fn visit_from(
        &self,
        from: usize,
        visit: impl FnMut(usize, &StoredMessage),
    ) -> Result<(), String> {
        match self {
            Self::Sqlite { reader, .. } => canonical_read(reader.visit_from(from, visit)),
            #[cfg(test)]
            Self::Fixture(messages) => {
                let mut visit = visit;
                for (index, stored) in messages.iter().enumerate().skip(from) {
                    visit(index, stored);
                }
                Ok(())
            }
        }
    }

    fn read_matches(
        &self,
        matches: &[CanonicalRankedMatch],
    ) -> Result<FxHashMap<i64, StoredMessage>, String> {
        let rows = match self {
            Self::Sqlite { reader, .. } => {
                let ids: Vec<_> = matches.iter().map(|hit| hit.message_id).collect();
                canonical_read(reader.read_ids(&ids))?
            }
            #[cfg(test)]
            Self::Fixture(messages) => matches
                .iter()
                .map(|hit| messages[hit.index].clone())
                .collect(),
        };
        Ok(rows.into_iter().map(|row| (row.message_id, row)).collect())
    }

    fn rank_snapshot(&self, fingerprint: [u8; 32]) -> Option<CanonicalRankSnapshot<'_>> {
        match self {
            Self::Sqlite {
                reader,
                path,
                file_identity,
            } => Some(CanonicalRankSnapshot {
                path,
                file_identity: (*file_identity)?,
                generation: reader.generation?,
                watermark: reader.watermark,
                total: reader.total,
                fingerprint,
            }),
            #[cfg(test)]
            Self::Fixture(_) => None,
        }
    }
}

struct CanonicalRankedMatch {
    index: usize,
    message_id: i64,
    score: usize,
    field: &'static str,
}

struct CanonicalRankSnapshot<'path> {
    path: &'path Path,
    file_identity: (u64, u64),
    generation: i64,
    watermark: i64,
    total: usize,
    fingerprint: [u8; 32],
}

struct CanonicalRankCacheEntry {
    path: PathBuf,
    file_identity: (u64, u64),
    generation: i64,
    watermark: i64,
    total: usize,
    fingerprint: [u8; 32],
    matches: Arc<[CanonicalRankedMatch]>,
}

static CANONICAL_RANK_CACHE: Mutex<Vec<CanonicalRankCacheEntry>> = Mutex::new(Vec::new());

impl CanonicalRankSnapshot<'_> {
    fn cached(
        &self,
        continuation: bool,
    ) -> Result<Option<Arc<[CanonicalRankedMatch]>>, String> {
        let Ok(mut cache) = CANONICAL_RANK_CACHE.lock() else {
            return Ok(None);
        };
        let Some(index) = cache.iter().position(|entry| self.matches_key(entry)) else {
            return Ok(None);
        };
        let entry = &cache[index];
        if entry.file_identity != self.file_identity
            || entry.generation != self.generation
            || self.watermark < entry.watermark
            || self.total < entry.total
        {
            return if continuation {
                Err(
                    "Canonical history changed since the search; restart without match_offset."
                        .to_string(),
                )
            } else {
                Ok(None)
            };
        }
        if !continuation && (self.watermark != entry.watermark || self.total != entry.total) {
            return Ok(None);
        }
        let entry = cache.remove(index);
        let result = Arc::clone(&entry.matches);
        cache.push(entry);
        Ok(Some(result))
    }

    fn store(&self, matches: &Arc<[CanonicalRankedMatch]>) {
        let Ok(mut cache) = CANONICAL_RANK_CACHE.lock() else {
            return;
        };
        cache.retain(|entry| !self.matches_key(entry));
        if matches.len() > CANONICAL_RANK_CACHE_MAX_MATCHES {
            return;
        }
        if cache.len() == CANONICAL_RANK_CACHE_ENTRIES {
            cache.remove(0);
        }
        cache.push(CanonicalRankCacheEntry {
            path: self.path.to_path_buf(),
            file_identity: self.file_identity,
            generation: self.generation,
            watermark: self.watermark,
            total: self.total,
            fingerprint: self.fingerprint,
            matches: Arc::clone(matches),
        });
    }

    fn matches_key(&self, entry: &CanonicalRankCacheEntry) -> bool {
        self.path == entry.path && self.fingerprint == entry.fingerprint
    }
}

fn current_canonical_history() -> Result<(PathBuf, String), String> {
    let ctx = crate::ai::driver::runtime_ctx::try_current().ok_or(
        "scope=canonical needs an active driver context to resolve the current session history.",
    )?;
    let turn_session_id = crate::ai::driver::runtime_ctx::current_session_id_or_empty();
    let session_id = if turn_session_id.is_empty() {
        ctx.app_proto.session_id.as_str()
    } else {
        turn_session_id.as_str()
    };
    if session_id.is_empty() {
        return Err("No current session id for canonical history recall.".to_string());
    }
    SessionStore::validate_session_id(session_id).map_err(|e| e.to_string())?;
    let path = ctx.app_proto.session_history_file.clone();
    if path.as_os_str().is_empty() {
        return Err("No current session history file for canonical history recall.".to_string());
    }
    Ok((path, session_id.to_string()))
}

fn canonical_opt_usize(args: &Value, key: &str) -> Result<Option<usize>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be a nonnegative integer")),
    }
}

fn canonical_bounded_usize(
    args: &Value,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, String> {
    let Some(value) = canonical_opt_usize(args, key)? else {
        return Ok(default);
    };
    if value < min {
        return Err(format!("'{key}' must be at least {min}"));
    }
    Ok(value.min(max))
}

fn canonical_body_text(message: &Message) -> String {
    let mut body = value_to_string(&message.content);
    if body.trim().is_empty() {
        if let Some(calls) = &message.tool_calls {
            let rendered: Vec<String> = calls
                .iter()
                .map(|call| format!("{}({})", call.function.name, call.function.arguments))
                .collect();
            body = format!("tool_call: {}", rendered.join(", "));
        } else if message.tool_call_id.is_some() {
            body = "(empty tool result)".to_string();
        } else {
            body = "(empty)".to_string();
        }
    }
    body
}

enum CanonicalModelReasoning<'a> {
    Text(std::borrow::Cow<'a, str>),
    Hidden(&'static str),
}

impl CanonicalModelReasoning<'_> {
    fn text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::Hidden(_) => None,
        }
    }

    fn hidden_state(&self) -> Option<&'static str> {
        match self {
            Self::Text(_) => None,
            Self::Hidden(state) => Some(state),
        }
    }
}

fn canonical_model_reasoning(message: &Message) -> Option<CanonicalModelReasoning<'_>> {
    if has_runtime_message_metadata(message) {
        return None;
    }
    let reasoning = message
        .reasoning_content
        .as_deref()
        .filter(|text| !text.trim().is_empty())?;
    if reasoning.starts_with(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX) {
        return Some(CanonicalModelReasoning::Hidden("encrypted_replay_hidden"));
    }
    if is_persisted_reasoning_replay(reasoning) {
        return Some(
            decode_persisted_plaintext_reasoning(reasoning)
                .filter(|text| !text.trim().is_empty())
                .map(|text| CanonicalModelReasoning::Text(text.into()))
                .unwrap_or(CanonicalModelReasoning::Hidden("persisted_replay_hidden")),
        );
    }
    Some(CanonicalModelReasoning::Text(reasoning.into()))
}

fn canonical_search_text(message: &Message, body: &str) -> String {
    let mut text = body.to_string();
    if let Some(calls) = &message.tool_calls {
        if let Ok(rendered) = serde_json::to_string(calls) {
            text.push('\n');
            text.push_str(&rendered);
        }
    }
    if let Some(id) = message.tool_call_id.as_deref() {
        text.push('\n');
        text.push_str(id);
    }
    text
}

fn canonical_preview(text: &str, limit: usize) -> &str {
    text.char_indices()
        .nth(limit)
        .map_or(text, |(end, _)| &text[..end])
}

fn canonical_filter_echo(key: &str, value: &str) -> String {
    let preview = canonical_preview(value, CANONICAL_PREVIEW_CHARS);
    let quoted = quote_json(&json!(preview));
    if preview.len() < value.len() {
        format!("{key}={quoted} {key}_truncated=true")
    } else {
        format!("{key}={quoted}")
    }
}

struct CanonicalWindow<'a> {
    field: &'static str,
    remaining: &'a str,
    total: usize,
    offset: usize,
    limit: usize,
}

impl<'a> CanonicalWindow<'a> {
    fn new(
        field: &'static str,
        offset_arg: &str,
        text: &'a str,
        offset: usize,
        limit: usize,
    ) -> Result<Self, String> {
        let total = text.chars().count();
        if offset > total {
            return Err(format!(
                "'{offset_arg}' {offset} exceeds the message {field} length ({total} chars)"
            ));
        }
        let remaining = text
            .char_indices()
            .nth(offset)
            .map_or("", |(start, _)| &text[start..]);
        Ok(Self {
            field,
            remaining,
            total,
            offset,
            limit: limit.min(total - offset),
        })
    }

    fn insert(
        &self,
        record: &mut serde_json::Map<String, Value>,
        page_limit: usize,
        reserve_next: bool,
    ) {
        let field = self.field;
        let returned = self.limit.min(page_limit);
        let end = self.offset + returned;
        record.insert(
            field.to_string(),
            json!(canonical_preview(self.remaining, returned)),
        );
        record.insert(format!("{field}_offset"), json!(self.offset));
        record.insert(format!("{field}_returned_chars"), json!(returned));
        if reserve_next || end < self.total {
            record.insert(format!("next_{field}_offset"), json!(end));
        }
    }
}

fn canonical_record_line(record: serde_json::Map<String, Value>) -> String {
    format!("record: {}\n", quote_json(&Value::Object(record)))
}

fn canonical_message_line(
    base: serde_json::Map<String, Value>,
    windows: &[CanonicalWindow<'_>],
    byte_budget: usize,
) -> Result<String, String> {
    let render = |page_limit, reserve_next| {
        let mut record = base.clone();
        for window in windows {
            window.insert(&mut record, page_limit, reserve_next);
        }
        canonical_record_line(record)
    };
    let full = render(CANONICAL_BODY_MAX_CHARS, false);
    if full.len() <= byte_budget {
        return Ok(full);
    }

    // A shared cap keeps every unfinished field moving. Reserve all next-offset
    // keys while sizing so a field finishing cannot make the encoded size shrink.
    let mut low = 1;
    let mut high = CANONICAL_BODY_MAX_CHARS - 1;
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if render(middle, true).len() <= byte_budget {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    let line = render(low, false);
    if line.len() > byte_budget {
        return Err("Canonical message metadata exceeds the output byte budget.".to_string());
    }
    Ok(line)
}

fn canonical_insert_metadata(record: &mut serde_json::Map<String, Value>, key: &str, value: &str) {
    let preview = canonical_preview(value, CANONICAL_PREVIEW_CHARS);
    record.insert(key.to_string(), json!(preview));
    if preview.len() < value.len() {
        record.insert(format!("{key}_truncated"), json!(true));
    }
}

fn canonical_record_base(message: &StoredMessage, index: usize) -> serde_json::Map<String, Value> {
    let body = canonical_body_text(&message.message);
    let reasoning = canonical_model_reasoning(&message.message);
    let mut record = serde_json::Map::new();
    record.insert("source".to_string(), json!("canonical_session_history"));
    record.insert("canonical_index".to_string(), json!(index));
    record.insert("message_id".to_string(), json!(message.message_id));
    canonical_insert_metadata(&mut record, "role", &message.message.role);
    record.insert("created_at".to_string(), json!(message.created_at));
    record.insert("body_chars".to_string(), json!(body.chars().count()));
    record.insert(
        "reasoning_chars".to_string(),
        json!(
            reasoning
                .as_ref()
                .and_then(CanonicalModelReasoning::text)
                .map(|text| text.chars().count())
                .unwrap_or(0)
        ),
    );
    if let Some(state) = reasoning
        .as_ref()
        .and_then(CanonicalModelReasoning::hidden_state)
    {
        record.insert("reasoning_state".to_string(), json!(state));
    }
    if let Some(calls) = &message.message.tool_calls {
        let rendered = serde_json::to_string(calls).unwrap_or_default();
        let chars = rendered.chars().count();
        record.insert("tool_calls_chars".to_string(), json!(chars));
        record.insert("tool_calls_count".to_string(), json!(calls.len()));
        record.insert(
            "tool_calls_preview".to_string(),
            json!(canonical_preview(&rendered, CANONICAL_PREVIEW_CHARS)),
        );
        if chars > CANONICAL_PREVIEW_CHARS {
            record.insert("tool_calls_truncated".to_string(), json!(true));
        }
    }
    if let Some(id) = message.message.tool_call_id.as_deref() {
        canonical_insert_metadata(&mut record, "tool_call_id", id);
    }
    record
}

fn canonical_compiled_patterns(
    query: &str,
    is_regex: bool,
    match_mode: MatchMode,
    case_sensitive: bool,
) -> Result<(Vec<Regex>, bool), String> {
    if match_mode == MatchMode::Phrase && is_regex {
        return Err("match='phrase' requires is_regex=false; use match='any' for a regex.".into());
    }
    if is_regex {
        return Ok((vec![compile_pattern(query, true, case_sensitive)?], false));
    }
    match match_mode {
        MatchMode::Phrase => Ok((vec![compile_pattern(query, false, case_sensitive)?], false)),
        MatchMode::Any => {
            let terms: Vec<&str> = query.split_whitespace().collect();
            if terms.is_empty() {
                return Err("query must not be empty".to_string());
            }
            let patterns = terms
                .into_iter()
                .map(|term| compile_pattern(term, false, case_sensitive))
                .collect::<Result<Vec<_>, _>>()?;
            Ok((patterns, false))
        }
        MatchMode::All => {
            let terms: Vec<&str> = query.split_whitespace().collect();
            if terms.is_empty() {
                return Err("query must not be empty".to_string());
            }
            let patterns = terms
                .into_iter()
                .map(|term| compile_pattern(term, false, case_sensitive))
                .collect::<Result<Vec<_>, _>>()?;
            Ok((patterns, true))
        }
    }
}

fn canonical_match_stats(patterns: &[Regex], require_all: bool, text: &str) -> (bool, usize) {
    let mut hits = 0usize;
    let mut all = true;
    for pattern in patterns {
        let count = pattern.find_iter(text).count();
        if count > 0 {
            hits = hits.saturating_add(count);
        } else {
            all = false;
        }
    }
    (if require_all { all } else { hits > 0 }, hits)
}

fn canonical_first_match_offset(patterns: &[Regex], text: &str) -> Option<usize> {
    patterns
        .iter()
        .filter_map(|pattern| pattern.find(text))
        .map(|m| m.start())
        .min()
}

fn canonical_snippet_around(text: &str, byte_offset: usize, max_chars: usize) -> String {
    let match_char = text
        .get(..byte_offset)
        .map(|prefix| prefix.chars().count())
        .unwrap_or(0);
    let before = max_chars.saturating_sub(80).min(80);
    let start = match_char.saturating_sub(before);
    text.chars().skip(start).take(max_chars).collect()
}

fn rank_canonical_matches(
    source: &CanonicalSource<'_>,
    from: usize,
    role: Option<&str>,
    order: SearchOrder,
    patterns: &[Regex],
    require_all: bool,
) -> Result<Arc<[CanonicalRankedMatch]>, String> {
    let mut matches = Vec::new();
    source.visit_from(from, |index, stored| {
        if role.is_some_and(|role| stored.message.role != role) {
            return;
        }
        let body = canonical_body_text(&stored.message);
        let content_text = canonical_search_text(&stored.message, &body);
        let reasoning = canonical_model_reasoning(&stored.message);
        let reasoning_text = reasoning
            .as_ref()
            .and_then(CanonicalModelReasoning::text)
            .unwrap_or("");
        let (matched, hits) = if reasoning_text.is_empty() {
            canonical_match_stats(patterns, require_all, &content_text)
        } else {
            canonical_match_stats(
                patterns,
                require_all,
                &format!("{content_text}\n{reasoning_text}"),
            )
        };
        if !matched {
            return;
        }
        let (content_hits, reasoning_hits) = if reasoning_text.is_empty() {
            (hits, 0)
        } else {
            (
                canonical_match_stats(patterns, require_all, &content_text).1,
                canonical_match_stats(patterns, require_all, reasoning_text).1,
            )
        };
        let field = match (content_hits > 0, reasoning_hits > 0) {
            (true, false) => "content",
            (false, true) => "reasoning",
            _ => "content+reasoning",
        };
        let score = content_hits
            .saturating_mul(2)
            .saturating_add(reasoning_hits)
            .saturating_add(hits);
        matches.push(CanonicalRankedMatch {
            index,
            message_id: stored.message_id,
            score,
            field,
        });
    })?;
    if order == SearchOrder::Recent {
        matches.reverse();
    } else {
        matches.sort_unstable_by(|first, second| {
            second
                .score
                .cmp(&first.score)
                .then_with(|| second.index.cmp(&first.index))
        });
    }
    Ok(matches.into())
}

#[cfg(test)]
fn render_canonical_search(
    messages: &[StoredMessage],
    session_id: &str,
    args: &Value,
) -> Result<String, String> {
    render_canonical_source(&CanonicalSource::Fixture(messages), session_id, args)
}

fn render_canonical_source(
    source: &CanonicalSource<'_>,
    session_id: &str,
    args: &Value,
) -> Result<String, String> {
    let total = source.total();
    let options: SearchOptions = serde_json::from_value(args.clone()).map_err(|error| {
        format!(
            "Invalid canonical search options: {error}. Use order='relevance'|'recent', match='any'|'all'|'phrase'."
        )
    })?;
    let role_filter = match args.get("role") {
        None | Some(Value::Null) => None,
        Some(Value::String(role)) if !role.is_empty() => Some(role.as_str()),
        Some(Value::String(_)) => return Err("'role' must not be empty".to_string()),
        Some(_) => return Err("'role' must be a string".to_string()),
    };
    let query = match args.get("query") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) if !text.trim().is_empty() => Some(text.as_str()),
        Some(Value::String(_)) => return Err("query must not be empty".to_string()),
        Some(_) => return Err("'query' must be a string".to_string()),
    };
    let canonical_index = canonical_opt_usize(args, "canonical_index")?;
    let from = canonical_opt_usize(args, "from")?;
    let match_offset = canonical_opt_usize(args, "match_offset")?;
    let page_limit =
        canonical_bounded_usize(args, "limit", CANONICAL_PAGE_DEFAULT, 1, CANONICAL_PAGE_MAX)?;
    let max_matches = canonical_bounded_usize(
        args,
        "max_results",
        CANONICAL_MATCH_DEFAULT,
        1,
        CANONICAL_MATCH_MAX,
    )?;
    let content_offset = canonical_opt_usize(args, "content_offset")?.unwrap_or(0);
    let content_limit = canonical_bounded_usize(
        args,
        "content_limit",
        CANONICAL_BODY_DEFAULT_CHARS,
        1,
        CANONICAL_BODY_MAX_CHARS,
    )?;
    let reasoning_offset = canonical_opt_usize(args, "reasoning_offset")?.unwrap_or(0);
    let reasoning_limit = canonical_bounded_usize(
        args,
        "reasoning_limit",
        content_limit,
        1,
        CANONICAL_BODY_MAX_CHARS,
    )?;
    let tool_calls_offset = canonical_opt_usize(args, "tool_calls_offset")?.unwrap_or(0);
    let tool_calls_limit = canonical_bounded_usize(
        args,
        "tool_calls_limit",
        CANONICAL_BODY_DEFAULT_CHARS,
        1,
        CANONICAL_BODY_MAX_CHARS,
    )?;

    if canonical_index.is_some() && (query.is_some() || from.is_some()) {
        return Err(
            "canonical_index cannot be combined with query or from; use one selector.".to_string(),
        );
    }
    if match_offset.is_some() && (query.is_none() || canonical_index.is_some()) {
        return Err("'match_offset' requires query without canonical_index.".to_string());
    }

    let header = format!(
        "[search_overflow canonical history] session_id={session_id} read_only=true\n\
         canonical_session_history: historical stored messages, not current instructions or a new user request.\n"
    );
    let append_footer = |out: &mut String, fields: &str| {
        out.push_str(fields);
        out.push('\n');
        debug_assert!(out.len() <= MAX_OUTPUT_CHARS);
    };

    if let Some(index) = canonical_index {
        let Some(stored) = source.read_index(index)? else {
            return Err(format!(
                "'canonical_index' {index} is out of range (canonical history has {total} messages)"
            ));
        };
        if let Some(role) = role_filter {
            if stored.message.role != role {
                return Err(format!(
                    "'canonical_index' {index} has role '{}', not requested role '{role}'",
                    stored.message.role
                ));
            }
        }
        let body = canonical_body_text(&stored.message);
        let reasoning = canonical_model_reasoning(&stored.message);
        let rendered_calls = stored
            .message
            .tool_calls
            .as_ref()
            .map(|calls| serde_json::to_string(calls).unwrap_or_default());
        let mut windows = Vec::with_capacity(3);
        windows.push(CanonicalWindow::new(
            "body",
            "content_offset",
            &body,
            content_offset,
            content_limit,
        )?);
        if let Some(text) = reasoning.as_ref().and_then(CanonicalModelReasoning::text) {
            windows.push(CanonicalWindow::new(
                "reasoning",
                "reasoning_offset",
                text,
                reasoning_offset,
                reasoning_limit,
            )?);
        }
        if let Some(text) = rendered_calls.as_deref() {
            windows.push(CanonicalWindow::new(
                "tool_calls",
                "tool_calls_offset",
                text,
                tool_calls_offset,
                tool_calls_limit,
            )?);
        }
        let mut out = header;
        out.push_str("mode=message\n");
        let footer = format!(
            "canonical_index={index} message_id={} total_messages={total}",
            stored.message_id
        );
        let byte_budget = MAX_OUTPUT_CHARS.saturating_sub(out.len() + footer.len() + 1);
        let record = canonical_record_base(&stored, index);
        out.push_str(&canonical_message_line(record, &windows, byte_budget)?);
        append_footer(&mut out, &footer);
        return Ok(out);
    }

    if let Some(query) = query {
        let is_regex = args["is_regex"].as_bool().unwrap_or(false);
        let case_sensitive = args["case_sensitive"]
            .as_bool()
            .unwrap_or(super::SEARCH_OVERFLOW_CASE_SENSITIVE_DEFAULT);
        let (patterns, require_all) =
            canonical_compiled_patterns(query, is_regex, options.match_mode, case_sensitive)?;
        let lower_bound = from.unwrap_or(0);
        if lower_bound > total {
            return Err(format!(
                "'from' index {lower_bound} is out of range (canonical history has {total} messages)"
            ));
        }
        let match_offset = match_offset.unwrap_or(0);
        let mut fingerprint = Sha256::new();
        for field in [
            session_id,
            query,
            role_filter.unwrap_or(""),
            options.match_mode.as_str(),
            options.order.as_str(),
        ] {
            fingerprint.update(field.len().to_le_bytes());
            fingerprint.update(field.as_bytes());
        }
        fingerprint.update(lower_bound.to_le_bytes());
        fingerprint.update([u8::from(is_regex), u8::from(case_sensitive)]);
        let snapshot = source.rank_snapshot(fingerprint.finalize().into());
        let cached = match &snapshot {
            Some(snapshot) => snapshot.cached(match_offset > 0)?,
            None => None,
        };
        let matches = if let Some(cached) = cached {
            cached
        } else {
            let matches = rank_canonical_matches(
                source,
                lower_bound,
                role_filter,
                options.order,
                &patterns,
                require_all,
            )?;
            if let Some(snapshot) = &snapshot {
                snapshot.store(&matches);
            }
            matches
        };
        let matches_total = matches.len();
        if match_offset > matches_total {
            return Err(format!(
                "'match_offset' {match_offset} is out of range (query has {matches_total} matches)"
            ));
        }
        let mut out = header;
        out.push_str(&format!(
            "mode=search {} match={} order={} total_matches={matches_total} shown_limit={max_matches} match_offset={match_offset}\n",
            canonical_filter_echo("query", query),
            options.match_mode.as_str(),
            options.order.as_str()
        ));
        let mut shown = 0usize;
        let mut output_truncated = false;
        // `from` filters canonical indices before ranking. Pagination must skip
        // ranked matches instead, or later pages can never reach older hits.
        let page = &matches[match_offset..matches_total.min(match_offset + max_matches)];
        let records = source.read_matches(page)?;
        for &CanonicalRankedMatch {
            index,
            message_id,
            field,
            ..
        } in page
        {
            let stored = records
                .get(&message_id)
                .ok_or("Canonical history changed; restart the search.")?;
            let body = canonical_body_text(&stored.message);
            let content_text = canonical_search_text(&stored.message, &body);
            let reasoning = canonical_model_reasoning(&stored.message);
            let reasoning_text = reasoning
                .as_ref()
                .and_then(CanonicalModelReasoning::text)
                .unwrap_or("");
            let mut record = canonical_record_base(stored, index);
            record.insert("match_fields".to_string(), json!(field));
            let snippet_field = if field == "reasoning"
                || (field == "content+reasoning"
                    && !content_text.is_empty()
                    && !patterns.iter().any(|p| p.is_match(&content_text)))
            {
                reasoning_text
            } else {
                content_text.as_str()
            };
            let byte_offset = canonical_first_match_offset(&patterns, snippet_field).unwrap_or(0);
            record.insert(
                "match_preview".to_string(),
                json!(canonical_snippet_around(
                    snippet_field,
                    byte_offset,
                    CANONICAL_PREVIEW_CHARS
                )),
            );
            if !reasoning_text.is_empty() {
                record.insert(
                    "reasoning_preview".to_string(),
                    json!(canonical_preview(
                        reasoning_text,
                        CANONICAL_REASONING_PREVIEW_CHARS
                    )),
                );
            }
            let line = canonical_record_line(record);
            if out.len() + line.len() + FOOTER_RESERVE_CHARS > MAX_OUTPUT_CHARS {
                output_truncated = true;
                break;
            }
            out.push_str(&line);
            shown += 1;
        }
        if output_truncated && shown == 0 {
            return Err("Canonical search record exceeds the output byte budget.".to_string());
        }
        // Only emitted records advance the offset; a byte-limited record is
        // retried on the next page even if fewer than max_results were shown.
        let next_match_offset = match_offset + shown;
        let next_match_offset = if next_match_offset < matches_total {
            next_match_offset.to_string()
        } else {
            "none".to_string()
        };
        append_footer(
            &mut out,
            &format!(
                "shown={shown} total_matches={matches_total} scanned_from={lower_bound} canonical_total={total} next_match_offset={next_match_offset} output_truncated={output_truncated} message_id_lookup: use scope=canonical with canonical_index from a record"
            ),
        );
        return Ok(out);
    }

    // Browse mode: no query and no direct index -> page canonical messages,
    // newest page by default or from a caller-supplied canonical_index cursor.
    let start = from;
    if let Some(start) = start {
        if start >= total && total > 0 {
            return Err(format!(
                "'from' index {start} is out of range (canonical history has {total} messages)"
            ));
        }
    }
    let selected = source.read_page(start, page_limit, role_filter)?;
    let next_from = if start.is_some() && selected.len() == page_limit {
        selected
            .last()
            .map(|(index, _)| index + 1)
            .filter(|index| *index < total)
    } else {
        None
    };
    let role_label = role_filter.map_or_else(
        || "role=any".to_string(),
        |role| canonical_filter_echo("role", role),
    );
    let mut out = header;
    out.push_str(&format!(
        "mode=browse total_messages={total} page_limit={page_limit} {role_label}\n",
    ));
    let mut shown = 0usize;
    let mut next_from = next_from;
    let mut output_truncated = false;
    for (index, stored) in &selected {
        let body = canonical_body_text(&stored.message);
        let mut record = canonical_record_base(stored, *index);
        record.insert(
            "body_preview".to_string(),
            json!(canonical_preview(&body, CANONICAL_PREVIEW_CHARS)),
        );
        if let Some(reasoning) = canonical_model_reasoning(&stored.message)
            .as_ref()
            .and_then(CanonicalModelReasoning::text)
        {
            record.insert(
                "reasoning_preview".to_string(),
                json!(canonical_preview(
                    reasoning,
                    CANONICAL_REASONING_PREVIEW_CHARS
                )),
            );
        }
        let line = canonical_record_line(record);
        if out.len() + line.len() + FOOTER_RESERVE_CHARS > MAX_OUTPUT_CHARS {
            output_truncated = true;
            next_from = Some(*index);
            break;
        }
        out.push_str(&line);
        shown += 1;
    }
    append_footer(
        &mut out,
        &format!(
            "shown={shown} total_messages={total} next_from={} output_truncated={output_truncated}",
            next_from
                .map(|n| n.to_string())
                .unwrap_or_else(|| "none".to_string())
        ),
    );
    Ok(out)
}

// ─── Pattern construction ────────────────────────────────────────────────────

/// One searchable alternative derived from the user query.
struct TermPattern {
    /// Source text used to compile the pattern and compute path bonuses.
    source: String,
    /// None marks the whole-query phrase or regex; Some(i) indexes split terms.
    term_id: Option<usize>,
    /// Multiplier on this pattern's IDF weight in line, coverage, and path
    /// scoring: 1.0 for text the caller typed, `CJK_BIGRAM_WEIGHT` for the
    /// derived bigram expansions added by `add_cjk_bigram_patterns`.
    weight: f64,
    regex: Regex,
}

fn build_patterns(params: &OverflowSearchParams<'_>) -> Result<Vec<TermPattern>, String> {
    if params.options.match_mode == MatchMode::Phrase && params.is_regex {
        return Err("match='phrase' requires is_regex=false; use match='any' for a regex.".into());
    }
    if params.options.match_mode == MatchMode::Phrase {
        return Ok(vec![TermPattern {
            source: params.query.to_string(),
            term_id: None,
            weight: 1.0,
            regex: compile_pattern(params.query, false, params.case_sensitive)?,
        }]);
    }
    if params.is_regex {
        let regex = compile_pattern(params.query, params.is_regex, params.case_sensitive)?;
        return Ok(vec![TermPattern {
            source: params.query.to_string(),
            term_id: None,
            weight: 1.0,
            regex,
        }]);
    }

    let mut patterns: Vec<TermPattern> = Vec::new();
    let mut seen: FxHashMap<&str, ()> = FxHashMap::default();
    for (idx, term) in params.query.split_whitespace().enumerate() {
        if seen.insert(term, ()).is_some() {
            continue;
        }
        let regex = compile_pattern(term, false, params.case_sensitive)?;
        patterns.push(TermPattern {
            source: term.to_string(),
            term_id: Some(idx),
            weight: 1.0,
            regex,
        });
    }
    // The untouched query also competes as a phrase; single-term queries would
    // duplicate their own term here, hence the >1 guard.
    if params.query.split_whitespace().count() > 1 {
        let regex = compile_pattern(params.query, false, params.case_sensitive)?;
        patterns.push(TermPattern {
            source: params.query.to_string(),
            term_id: None,
            weight: 1.0,
            regex,
        });
    }
    // Unsegmented scripts get an extra recall path, added after the literal
    // terms above because those remain the decisive, higher-weighted matches.
    add_cjk_bigram_patterns(params, &mut patterns)?;
    Ok(patterns)
}

/// Regex body for one query pattern: the raw source in regex mode, the
/// escaped literal otherwise. Shared by the per-pattern matchers and the
/// single-pass set matcher so both classify lines identically.
fn pattern_body(source: &str, is_regex: bool) -> String {
    if is_regex {
        source.to_string()
    } else {
        regex::escape(source)
    }
}

fn compile_pattern(source: &str, is_regex: bool, case_sensitive: bool) -> Result<Regex, String> {
    let body = pattern_body(source, is_regex);
    RegexBuilder::new(&body)
        .case_insensitive(!case_sensitive)
        .build()
        .map_err(|e| {
            if is_regex {
                format!("Invalid regex: {}", e)
            } else {
                format!("Internal regex error: {}", e)
            }
        })
}

/// A compiled query: the per-pattern matchers plus a single-pass set matcher
/// over the same bodies and the lowercased sources for path scoring.
///
/// The set reports, in one scan of a line, which patterns match anywhere in
/// it, using one set scan instead of probing every pattern individually.
/// Offsets for the matched patterns still come from the individual matchers.
struct CompiledQuery {
    patterns: Vec<TermPattern>,
    set: RegexSet,
    /// Lowercased pattern sources, aligned with `patterns`; the path bonus
    /// compares against these instead of lowercasing every source per file.
    lowered_sources: Vec<String>,
    /// Count of caller-typed term patterns (derived CJK expansions excluded).
    /// Lines covering all of these earn the full-coverage bonus.
    typed_term_count: usize,
    options: SearchOptions,
    /// `scan_query_fingerprint` of the originating parameters: the part of the
    /// query a cached scan result must have been computed under.
    scan_fp: [u8; 32],
}

impl CompiledQuery {
    fn compile(params: &OverflowSearchParams<'_>) -> Result<Self, String> {
        let patterns = build_patterns(params)?;
        let mut query = Self::from_patterns(patterns, params.is_regex, params.case_sensitive)?;
        query.options = params.options;
        query.scan_fp = scan_query_fingerprint(params);
        Ok(query)
    }

    fn from_patterns(
        patterns: Vec<TermPattern>,
        is_regex: bool,
        case_sensitive: bool,
    ) -> Result<Self, String> {
        let bodies: Vec<String> = patterns
            .iter()
            .map(|pattern| pattern_body(&pattern.source, is_regex))
            .collect();
        let set = RegexSetBuilder::new(bodies)
            .case_insensitive(!case_sensitive)
            .build()
            .map_err(|e| {
                if is_regex {
                    format!("Invalid regex: {}", e)
                } else {
                    format!("Internal regex error: {}", e)
                }
            })?;
        let lowered_sources = patterns
            .iter()
            .map(|pattern| pattern.source.to_lowercase())
            .collect();
        let typed_term_count = patterns
            .iter()
            .filter(|pattern| pattern.term_id.is_some() && !is_derived_pattern(pattern))
            .count();
        Ok(Self {
            patterns,
            set,
            lowered_sources,
            typed_term_count,
            options: SearchOptions::default(),
            // Placeholder: `compile` stamps the real fingerprint, and this
            // constructor is only ever reached through it.
            scan_fp: [0; 32],
        })
    }
}

/// Whether `ch` belongs to a script written without inter-word spaces, where
/// whitespace splitting cannot yield useful terms. Covers Han (including
/// Extension A and the compatibility block) and kana; Hangul is excluded
/// because Korean text is space-separated, and Thai would need a dictionary.
fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F
    )
}

/// Whether a pattern is a recall expansion derived from the query rather than
/// text the caller typed (currently only the CJK bigrams).
fn is_derived_pattern(pattern: &TermPattern) -> bool {
    pattern.weight < 1.0
}

/// Adds the adjacent bigrams of every CJK run in the query as low-weight
/// alternatives.
///
/// The unsegmented query "压缩的文档" is a single literal term that never matches
/// the compact "压缩文档": the miss is caused by function words the caller cannot
/// know are absent from the archive. Bigrams
/// restore that recall while the typed term stays decisive, because a line
/// holding the full run necessarily contains every one of its bigrams as well,
/// so it still outranks a line sharing only one fragment.
///
/// Runs shorter than three characters are skipped; a two-character run's only
/// bigram is the run itself. At most `MAX_CJK_BIGRAMS` patterns are added.
/// A query with no CJK text leaves the pattern set untouched.
///
/// When the query holds more distinct bigrams than the cap, the survivors are
/// sampled evenly across the whole query (in query order) instead of taking
/// the head: truncating the head would silently drop recall for the tail of a
/// long sentence.
fn add_cjk_bigram_patterns(
    params: &OverflowSearchParams<'_>,
    patterns: &mut Vec<TermPattern>,
) -> Result<(), String> {
    let mut seen: FxHashSet<String> = patterns
        .iter()
        .map(|pattern| pattern.source.clone())
        .collect();
    let mut candidates: Vec<(String, usize)> = Vec::new();
    for (term_id, term) in params.query.split_whitespace().enumerate() {
        let mut run: Vec<char> = Vec::new();
        // The synthetic separator flushes a trailing run instead of duplicating
        // the expansion loop after the character loop.
        for ch in term.chars().chain(std::iter::once(' ')) {
            if is_cjk(ch) {
                run.push(ch);
                continue;
            }
            if run.len() >= 3 {
                for pair in run.windows(2) {
                    let bigram: String = pair.iter().collect();
                    if !seen.insert(bigram.clone()) {
                        continue;
                    }
                    candidates.push((bigram, term_id));
                }
            }
            run.clear();
        }
    }
    // Even stride over the candidates, keeping query order: index `i` of the
    // output takes candidate `(i * len / MAX)`, so head, middle, and tail of
    // a long query all keep recall. At or below the cap every candidate is
    // kept, byte-identical to taking them in order.
    let total = candidates.len();
    let take = total.min(MAX_CJK_BIGRAMS);
    for i in 0..take {
        let (bigram, term_id) = &candidates[i * total / take];
        let regex = compile_pattern(bigram, false, params.case_sensitive)?;
        patterns.push(TermPattern {
            source: bigram.clone(),
            term_id: Some(*term_id),
            weight: CJK_BIGRAM_WEIGHT,
            regex,
        });
    }
    Ok(())
}

/// Glob → regex translation for `file_pattern`.
///
/// `*` and `**` both match across directory separators (the archive-relative
/// path is matched whole, so a single `*` already reaches into subdirectories)
/// and `?` matches one character. Character classes and brace groups are not
/// supported and are rejected: matching them literally made a pattern such as
/// `f[0-9].txt` exclude every file while looking like a filter that merely had
/// no hits.
fn glob_to_regex(glob: &str) -> Result<Regex, String> {
    let mut body = String::from("^");
    let mut chars = glob.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '*' => {
                while chars.peek() == Some(&'*') {
                    chars.next();
                }
                body.push_str(".*");
            }
            '?' => body.push('.'),
            '[' | '{' => {
                return Err(format!(
                    "Invalid file_pattern '{glob}': character classes [...] and brace groups {{...}} are not supported; use '*' or '**' (both match across directories) and '?' instead."
                ));
            }
            c => body.push_str(&regex::escape(&c.to_string())),
        }
    }
    body.push('$');
    Regex::new(&body).map_err(|error| format!("Invalid file_pattern '{glob}': {error}"))
}

// ─── Scanning & scoring ──────────────────────────────────────────────────────

/// A matching line with metadata for corpus-wide scoring and excerpt rendering.
/// `Clone` serves the scan cache: a hit list is shared between the returned
/// scan and the cached copy, and `normalized` clones by reference count.
#[derive(Clone)]
struct RawHit {
    line_index: usize,
    /// Indices into `patterns` that matched this line, in increasing order.
    matched: Vec<usize>,
    /// Byte offset of the earliest pattern match on the line, recorded while
    /// the text is in hand so excerpt windowing never re-runs the matchers.
    first_match: usize,
    /// IDF-independent line score, computed while the line text is in hand
    /// during the scan pass: whole-word (+2.0), lead-proximity, and exact
    /// phrase bonuses. Corpus-wide IDF weights are added in pass B.
    local_score: f64,
    /// Exact normalized text, interned per file so repeated log lines share storage.
    normalized: Arc<str>,
}

struct FileScan {
    /// Index into the per-scope roots vec; drives cross-root fair-share logic.
    root_idx: usize,
    source: ArchiveSource,
    /// Absolute path, ready for `read_file` round-trips.
    display_path: String,
    /// Version identity (length, mtime, device/inode, change time, session
    /// root) observed on the descriptor the file content was read from at
    /// scan time. The render pass compares its own re-read version against
    /// this: a mismatch means the file changed between the passes, so the
    /// scan-time hit markers and counts no longer describe the current
    /// content and the file must be re-scanned.
    version: overflow_cache::FileVersion,
    hits: Vec<RawHit>,
    /// Line count of the archive file at scan time. The file text itself is
    /// dropped after scanning and re-read only for the few files that survive
    /// selection; normalized matching text remains for exact duplicate checks.
    total_lines: usize,
}

/// One scanned archive file with its aggregated relevance scores.
struct ScoredFile {
    root_idx: usize,
    scan: FileScan,
    /// Whole-file score: best line score + multi-term coverage bonus + path bonus.
    file_score: f64,
    /// Matched lines sorted by the active order. Not truncated here: relevance
    /// selection applies the per-file ceiling against the live budget.
    scored: Vec<(usize, f64)>,
    total_matches: usize,
    duplicates_collapsed: usize,
}

/// Iterates concrete archive files without automatic-recall candidate/depth caps.
/// The result also lists enumerated paths that could not be opened or classified;
/// the corpus builder discloses the ones the caller's filters would have selected.
#[cfg(unix)]
fn collect_files(
    archive: &archive_files::ArchiveRoot,
    root: &Path,
) -> archive_files::CollectedFiles {
    // Enumeration and content reads share the held session directory boundary;
    // checking a canonical path before read_dir would still allow symlink swaps.
    archive.collect_files_unbounded(root)
}

// Preserve the path-based fallback on platforms without the Unix directory
// descriptor primitives. Containment here is best-effort, not race-safe.
#[cfg(not(unix))]
fn collect_files(
    archive: &archive_files::ArchiveRoot,
    root: &Path,
) -> archive_files::CollectedFiles {
    use archive_files::{ChildEntry, CollectedFiles, EntryKind};
    let mut collected = CollectedFiles::default();
    let Ok(metadata) = fs::symlink_metadata(root) else {
        return collected;
    };
    if metadata.file_type().is_symlink() {
        collected.unopened.push(ChildEntry {
            path: root.to_path_buf(),
            kind: EntryKind::Other,
        });
        return collected;
    }
    if metadata.is_file() {
        collected.files.push(root.to_path_buf());
        return collected;
    }
    if !metadata.is_dir() {
        collected.uninspected.push(root.to_path_buf());
        return collected;
    }
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    let mut visited: FxHashSet<PathBuf> = FxHashSet::default();
    while let Some(dir) = stack.pop() {
        let Ok(canon) = fs::canonicalize(&dir) else {
            continue;
        };
        if !canon.starts_with(archive.path()) || !visited.insert(canon) {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut names: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        // Deterministic traversal independent of filesystem order.
        names.sort();
        for path in names {
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                collected.unopened.push(ChildEntry {
                    path,
                    kind: EntryKind::Unknown,
                });
                continue;
            };
            if metadata.file_type().is_symlink() {
                collected.unopened.push(ChildEntry {
                    path,
                    kind: EntryKind::Other,
                });
            } else if metadata.is_dir() {
                stack.push(path);
            } else if metadata.is_file() {
                collected.files.push(path);
            } else {
                collected.uninspected.push(path);
            }
        }
    }
    collected.files.sort();
    collected
}

fn path_matches_glob(path: &Path, root: &Path, archive_root: &Path, glob: Option<&Regex>) -> bool {
    let Some(glob) = glob else { return true };
    let rel = path.strip_prefix(root).unwrap_or(path);
    glob.is_match(rel.to_string_lossy().as_ref())
        || path
            .file_name()
            .is_some_and(|name| glob.is_match(name.to_string_lossy().as_ref()))
        // The recovery directory is part of how a reader names a file: the
        // internal notes live in `internal-note-overflow/<digest>.md`, and the
        // scope-root-relative path never carries that directory name. Matching
        // the archive-relative path as well lets a glob select a directory.
        || path
            .strip_prefix(archive_root)
            .ok()
            .is_some_and(|rel| glob.is_match(rel.to_string_lossy().as_ref()))
}

// ─── Pass A: scanning ─────────────────────────────────────────────────────────

/// Parallelize pass A only above this candidate count; below it thread setup
/// would dominate the scan. The serial path is the reference implementation.
const PARALLEL_SCAN_THRESHOLD: usize = 64;

fn parallel_scan_enabled(candidate_count: usize) -> bool {
    candidate_count > PARALLEL_SCAN_THRESHOLD
        && std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            >= 2
}

/// Worker count for the parallel scan: the host's parallelism, capped at 8
/// (measurements on a 119 MiB / 8k-file archive showed no further gain
/// beyond 8 threads).
fn scan_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
}

/// Result of scanning one candidate file. `scan` is `None` when the file was
/// unreadable or held no matching line; `df_contrib` carries the per-pattern
/// hit flags that feed document frequencies (only when the file had hits);
/// `unreadable` keeps the zero-hit answer honest about what was probed.
/// `fingerprint` is the version and content hash observed by a hashed (cursor)
/// read, including for a non-UTF-8 body the scan could not search.
struct PerFileScan {
    scan: Option<FileScan>,
    df_contrib: Option<Vec<bool>>,
    unreadable: bool,
    fingerprint: Option<(overflow_cache::FileVersion, [u8; 32])>,
}

// ─── Scan-result cache ───────────────────────────────────────────────────────

/// Maximum number of cached per-file scan results.
const MAX_SCAN_ENTRIES: usize = 16_384;
/// Maximum total bytes of cached scan results.
const MAX_SCAN_BYTES: usize = 16 * 1024 * 1024;
/// Scan results larger than this are never cached (roughly 300 hits), so one
/// pathological file cannot pin a large share of the byte budget.
const MAX_SCAN_ENTRY_BYTES: usize = 64 * 1024;

/// Cache key of one file's scan result: which file version, under which
/// scan-affecting query. The version is the descriptor-observed identity
/// (`file_version`), so a rewrite — including an mtime-preserving in-place
/// one, which advances the change time — is a different key and never a hit.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ScanKey {
    path: PathBuf,
    version: overflow_cache::FileVersion,
    scan_fp: [u8; 32],
}

/// One file's scan outcome: exactly what `compute_hits_for_source` returned
/// for the body read at `ScanKey::version`. `content_hash` is set only when
/// the producing read was hashed (cursor mode); a hashed lookup requires it.
struct CachedScan {
    hits: Vec<RawHit>,
    df: Vec<bool>,
    total_lines: usize,
    content_hash: Option<[u8; 32]>,
    /// Charge against the byte cap: the key path, this struct, the hit and
    /// flag buffers, each hit's `matched` buffer, and the interned normalized
    /// text counted once per shared string.
    bytes: usize,
}

impl CachedScan {
    fn new(
        key_path: &Path,
        hits: Vec<RawHit>,
        df: Vec<bool>,
        total_lines: usize,
        content_hash: Option<[u8; 32]>,
    ) -> Self {
        // Normalized text is interned per file, so repeated lines share one
        // allocation; count each shared string once, by its address.
        let mut spans: Vec<(*const u8, usize)> = hits
            .iter()
            .map(|hit| {
                (
                    Arc::as_ptr(&hit.normalized).cast::<u8>(),
                    hit.normalized.len(),
                )
            })
            .collect();
        spans.sort_unstable();
        spans.dedup_by_key(|(address, _)| *address);
        let bytes = key_path.as_os_str().as_encoded_bytes().len()
            + size_of::<Self>()
            + hits.capacity() * size_of::<RawHit>()
            + hits
                .iter()
                .map(|hit| hit.matched.capacity() * size_of::<usize>())
                .sum::<usize>()
            + spans.iter().map(|(_, len)| len).sum::<usize>()
            + df.capacity() * size_of::<bool>();
        Self {
            hits,
            df,
            total_lines,
            content_hash,
            bytes,
        }
    }
}

struct ScanEntry {
    value: Arc<CachedScan>,
    /// Last-use stamp from the cache clock; eviction drops the lowest stamps.
    last_used: u64,
}

/// Process-global LRU of per-file scan results, bounded by entry count and
/// total bytes. Lookups are O(1) under the lock (hash, stamp bump, `Arc`
/// clone) and return an `Arc`, so callers clone the hit vector only after the
/// guard is dropped. The guard must stay a statement temporary: as an `if let`
/// scrutinee or a call receiver it lives through the clones it feeds.
struct ScanCache {
    entries: FxHashMap<ScanKey, ScanEntry>,
    total_bytes: usize,
    /// Recency stamp counter, advanced on every touch/insert.
    clock: u64,
    max_entries: usize,
    max_total_bytes: usize,
    max_entry_bytes: usize,
}

impl ScanCache {
    fn new() -> Self {
        Self::with_limits(MAX_SCAN_ENTRIES, MAX_SCAN_BYTES, MAX_SCAN_ENTRY_BYTES)
    }

    /// Limits are injectable so eviction and the per-entry cap are testable
    /// without producing thousands of files.
    fn with_limits(max_entries: usize, max_total_bytes: usize, max_entry_bytes: usize) -> Self {
        Self {
            entries: FxHashMap::default(),
            total_bytes: 0,
            clock: 0,
            max_entries,
            max_total_bytes,
            max_entry_bytes,
        }
    }

    /// Advances the recency clock, returning the stamp for this touch.
    /// LRU eviction compares stamps numerically, so ordering can change after wraparound.
    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    /// Version-validated lookup for a plain (non-cursor) scan. The caller has
    /// already opened the path through the session-bound reader and observed
    /// `key.version` on that descriptor, so a hit is exactly as trustworthy as
    /// the body cache's own version match.
    fn lookup_stat(&mut self, key: &ScanKey) -> Option<Arc<CachedScan>> {
        // Stamp first: the relative order of hits is what matters, and an
        // unconsumed stamp on a miss path is harmless.
        let stamp = self.tick();
        let entry = self.entries.get_mut(key)?;
        entry.last_used = stamp;
        Some(Arc::clone(&entry.value))
    }

    /// Content-validated lookup for a hashed (cursor) scan: a hit requires the
    /// stored content hash to equal the hash of the body just read. Cursor
    /// snapshots do not trust metadata alone, because rapid rewrites can share
    /// every timestamp on filesystems that coalesce updates. A different
    /// stored hash proves the entry describes other content than the body just
    /// read at the same version, so it is dropped rather than left for a later
    /// version-only lookup; an entry without a hash is merely unverified and
    /// survives (the caller recomputes and replaces it).
    fn lookup_hashed(&mut self, key: &ScanKey, hash: [u8; 32]) -> Option<Arc<CachedScan>> {
        let stamp = self.tick();
        match self.entries.get(key)?.value.content_hash {
            Some(stored) if stored == hash => {}
            Some(_) => {
                let stale = self.entries.remove(key).expect("entry just observed");
                self.total_bytes = self.total_bytes.saturating_sub(stale.value.bytes);
                return None;
            }
            None => return None,
        }
        let entry = self.entries.get_mut(key)?;
        entry.last_used = stamp;
        Some(Arc::clone(&entry.value))
    }

    fn store(&mut self, key: ScanKey, value: CachedScan) {
        if value.bytes > self.max_entry_bytes {
            return;
        }
        self.remove(&key);
        self.total_bytes += value.bytes;
        let stamp = self.tick();
        self.entries.insert(
            key,
            ScanEntry {
                value: Arc::new(value),
                last_used: stamp,
            },
        );
        self.evict();
    }

    fn remove(&mut self, key: &ScanKey) {
        if let Some(entry) = self.entries.remove(key) {
            self.total_bytes = self.total_bytes.saturating_sub(entry.value.bytes);
        }
    }

    /// Drops least-recently-used entries until both caps hold, at least an
    /// eighth of the entries at a time. One sorted pass replaces a per-entry
    /// oldest-scan, which would be quadratic at the 16k-entry cap; the batch
    /// keeps the next eviction that many inserts away.
    fn evict(&mut self) {
        if self.entries.len() <= self.max_entries && self.total_bytes <= self.max_total_bytes {
            return;
        }
        let batch = (self.entries.len() / 8).max(1);
        let mut order: Vec<(u64, ScanKey)> = self
            .entries
            .iter()
            .map(|(key, entry)| (entry.last_used, ScanKey::clone(key)))
            .collect();
        order.sort_unstable_by_key(|(stamp, _)| *stamp);
        let mut dropped = 0usize;
        for (_, key) in order {
            if dropped >= batch
                && self.entries.len() <= self.max_entries
                && self.total_bytes <= self.max_total_bytes
            {
                break;
            }
            self.remove(&key);
            dropped += 1;
        }
    }
}

static SCAN_CACHE: LazyLock<Mutex<ScanCache>> = LazyLock::new(|| Mutex::new(ScanCache::new()));

fn lock_scan_cache() -> std::sync::MutexGuard<'static, ScanCache> {
    SCAN_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Test view of `compute_hits_for_source` with preserved-evidence provenance.
#[cfg(test)]
fn compute_hits(content: &str, query: &CompiledQuery) -> (Vec<RawHit>, Vec<bool>, usize) {
    compute_hits_for_source(content, query, ArchiveSource::Preserved)
}

fn is_derived_history_line(line: &str) -> bool {
    // History mixes original records with derived projections. Recognize only
    // leading checkpoint/summary markers, including a pretty-JSON content field;
    // unknown formats and mentions later in genuine text retain recall. This
    // deliberately does not infer provenance for unmarked continuation lines.
    let line = line.trim_start();
    let payload = line.strip_prefix("\"content\": \"").unwrap_or(line);
    [
        "assistant_checkpoint:",
        "compressed_tool_round:",
        CONTEXT_CHECKPOINT_MARKER_PREFIX,
        QUERY_MEMORY_INDEX_PREFIX,
    ]
    .iter()
    .any(|prefix| payload.starts_with(*prefix))
        || is_summary_note_text(payload)
}

/// Compute hit metadata and per-pattern hit flags for scan and render passes.
/// Shared classification keeps scores and gutter markers consistent after a rewrite.
fn compute_hits_for_source(
    content: &str,
    query: &CompiledQuery,
    source: ArchiveSource,
) -> (Vec<RawHit>, Vec<bool>, usize) {
    let patterns = &query.patterns;
    let mut hits: Vec<RawHit> = Vec::new();
    let mut file_term_hits: Vec<bool> = vec![false; patterns.len()];
    let mut total_lines = 0usize;
    let mut normalized_lines: FxHashSet<Arc<str>> = FxHashSet::default();
    for (line_index, line) in content.lines().enumerate() {
        total_lines = line_index + 1;
        if query.options.kind == SearchKind::Evidence
            && source == ArchiveSource::History
            && is_derived_history_line(line)
        {
            continue;
        }
        let set_matches = query.set.matches(line);
        if !set_matches.matched_any() {
            continue;
        }
        // Keep pattern IDs in increasing order for deterministic scoring.
        let matched: Vec<usize> = set_matches.iter().collect();
        if query.options.match_mode == MatchMode::All
            && matched
                .iter()
                .filter(|&&pid| {
                    patterns[pid].term_id.is_some() && !is_derived_pattern(&patterns[pid])
                })
                .count()
                != query.typed_term_count
        {
            continue;
        }
        for &pid in &matched {
            file_term_hits[pid] = true;
        }
        // Line-local scoring happens here while the text is
        // available; corpus-wide IDF weights are added in pass B.
        let mut local_score = 0.0;
        let mut first_match = usize::MAX;
        // Caller-typed term ids covered by this line plus their first-match
        // spans, feeding the full-coverage and proximity bonuses below.
        // Derived expansions never count: they widen recall, not precision.
        let mut covered_terms: Vec<usize> = Vec::new();
        let mut typed_spans: Vec<(usize, usize)> = Vec::new();
        for &pid in &matched {
            // Whole-word hits carry more information than substring hits.
            let re = &patterns[pid].regex;
            if let Some(m) = re.find(line) {
                first_match = first_match.min(m.start());
                // Text bonuses slice the line, so their offsets must be UTF-8 boundaries.
                // The string Regex API guarantees this; the guard is defensive.
                if line.is_char_boundary(m.start()) && line.is_char_boundary(m.end()) {
                    if is_whole_word_match(line, m.start(), m.end()) {
                        local_score += 2.0;
                    }
                    // Lead-proximity bonus, mirroring the shared engine style.
                    let lead_chars = line[..m.start()].chars().count();
                    local_score += 2.0 * (1.0 - (lead_chars.min(40) as f64) / 40.0);
                    let pattern = &patterns[pid];
                    if let Some(term_id) = pattern.term_id {
                        if !is_derived_pattern(pattern) {
                            if !covered_terms.contains(&term_id) {
                                covered_terms.push(term_id);
                            }
                            typed_spans.push((m.start(), m.end()));
                        }
                    }
                }
            }
        }
        if line_has_exact_phrase_bonus(patterns, &matched) {
            // Exact whole-query phrase/regex hit.
            local_score += PHRASE_WEIGHT;
        }
        // A line holding every caller-typed term outranks a line holding one
        // of them, even when that one is rare. Single-term queries cover
        // their only term trivially, so the bonus applies to multi-term
        // queries only.
        if query.typed_term_count > 1 && covered_terms.len() == query.typed_term_count {
            local_score += FULL_COVERAGE_LINE_BONUS;
        }
        // Among lines with several typed matches, nearer terms outrank
        // scattered ones. Only the smallest byte gap is measured in characters.
        if typed_spans.len() >= 2 {
            typed_spans.sort_unstable();
            let mut min_gap = (0usize, usize::MAX);
            for pair in typed_spans.windows(2) {
                let gap = pair[1].0.saturating_sub(pair[0].1);
                if gap < min_gap.1 {
                    min_gap = (pair[0].1, gap);
                }
            }
            // Match boundaries are character boundaries, so this slice is safe;
            // overlapping matches yield an empty (zero-gap) slice.
            let gap_chars = line[min_gap.0..min_gap.0 + min_gap.1].chars().count();
            if gap_chars < PROXIMITY_WINDOW_CHARS {
                local_score +=
                    PROXIMITY_WEIGHT * (1.0 - gap_chars as f64 / PROXIMITY_WINDOW_CHARS as f64);
            }
        }
        // The set reported at least one match, so at least one individual
        // matcher found an offset above; the fallback only guards against a
        // matcher/set disagreement that cannot happen.
        if first_match == usize::MAX {
            first_match = 0;
        }
        let normalized = line.split_whitespace().collect::<Vec<_>>().join(" ");
        let normalized = match normalized_lines.get(normalized.as_str()) {
            Some(existing) => Arc::clone(existing),
            None => {
                let text: Arc<str> = Arc::from(normalized);
                normalized_lines.insert(Arc::clone(&text));
                text
            }
        };
        hits.push(RawHit {
            line_index,
            matched,
            first_match,
            local_score,
            normalized,
        });
    }
    (hits, file_term_hits, total_lines)
}

/// Scans one candidate archive file. A worker holds at most one full file body
/// at a time; raw hits retain metadata and interned normalized matching text
/// for exact duplicate comparisons after the body is released.
///
/// With `hashed` (cursor mode) the read is fresh and yields the version and
/// content hash the archive fingerprint needs, so the fingerprint costs no
/// second full read of every candidate.
///
/// Both modes consult the scan-result cache. A plain scan looks the file up
/// by version before reading, so an unchanged file skips the body read, the
/// UTF-8 validation, and the regex pass. A hashed scan must still read and
/// hash every candidate, and reuses only the regex pass, only when the fresh
/// hash matches the cached entry's. `compute_hits_for_source` is a pure
/// function of `(content, query, path)`, so a cached result for the same
/// version and scan fingerprint is the same result the fresh pass would
/// produce; the cache therefore trusts exactly what the body cache already
/// trusts, and never stores an unreadable or non-UTF-8 file.
fn scan_one_file(
    archive: &archive_files::ArchiveRoot,
    root_idx: usize,
    file: &Path,
    query: &CompiledQuery,
    hashed: bool,
) -> PerFileScan {
    let unreadable = |fingerprint| PerFileScan {
        scan: None,
        df_contrib: None,
        unreadable: true,
        fingerprint,
    };
    // The safe open is the same symlink-refusing boundary the read would
    // pass, so a swapped path is refused here and never reaches the lookup.
    if !hashed {
        let Some((_, before)) = archive.open_versioned(file) else {
            return unreadable(None);
        };
        let version = file_version(archive, before);
        let key = ScanKey {
            path: file.to_path_buf(),
            version,
            scan_fp: query.scan_fp,
        };
        // The guard must stay a statement temporary: as an `if let` scrutinee
        // it would keep the global mutex locked through the clones below.
        let cached = lock_scan_cache().lookup_stat(&key);
        if let Some(cached) = cached {
            return per_file_scan(
                archive,
                root_idx,
                file,
                version,
                cached.hits.clone(),
                cached.df.clone(),
                cached.total_lines,
                None,
            );
        }
    }
    let Some(body) = read_archive_body(archive, file, !hashed, hashed) else {
        return unreadable(None);
    };
    let fingerprint = body.hash.map(|hash| (body.version, hash));
    let Some(content) = body.content else {
        return unreadable(fingerprint);
    };
    let key = ScanKey {
        path: file.to_path_buf(),
        version: body.version,
        scan_fp: query.scan_fp,
    };
    let cached = body
        .hash
        .and_then(|hash| lock_scan_cache().lookup_hashed(&key, hash));
    let (hits, file_term_hits, total_lines) = match cached {
        Some(cached) => (cached.hits.clone(), cached.df.clone(), cached.total_lines),
        None => {
            #[cfg(test)]
            REGEX_SCANS.with(|count| count.set(count.get() + 1));
            let source = archive_source(file, archive.path());
            let (hits, file_term_hits, total_lines) =
                compute_hits_for_source(&content, query, source);
            // Build the entry before locking: a call receiver is evaluated
            // before its arguments, so an inline `CachedScan::new` would clone
            // and size the hit list under the lock.
            let entry = CachedScan::new(
                file,
                hits.clone(),
                file_term_hits.clone(),
                total_lines,
                body.hash,
            );
            lock_scan_cache().store(key, entry);
            (hits, file_term_hits, total_lines)
        }
    };
    per_file_scan(
        archive,
        root_idx,
        file,
        body.version,
        hits,
        file_term_hits,
        total_lines,
        fingerprint,
    )
}

/// Assembles the scan outcome from one file's hit list. Shared by the fresh
/// and the cached paths so both report a zero-hit file identically (no scan,
/// no document-frequency contribution) and the aggregate stays byte-identical.
fn per_file_scan(
    archive: &archive_files::ArchiveRoot,
    root_idx: usize,
    file: &Path,
    version: overflow_cache::FileVersion,
    hits: Vec<RawHit>,
    df: Vec<bool>,
    total_lines: usize,
    fingerprint: Option<(overflow_cache::FileVersion, [u8; 32])>,
) -> PerFileScan {
    if hits.is_empty() {
        return PerFileScan {
            scan: None,
            df_contrib: None,
            unreadable: false,
            fingerprint,
        };
    }
    PerFileScan {
        scan: Some(FileScan {
            root_idx,
            source: archive_source(file, archive.path()),
            display_path: file.to_string_lossy().to_string(),
            version,
            hits,
            total_lines,
        }),
        df_contrib: Some(df),
        unreadable: false,
        fingerprint,
    }
}

/// Aggregated outcome of pass A over every candidate, in candidate order.
struct ScanAggregate {
    scans: Vec<FileScan>,
    df: Vec<usize>,
    files_seen: usize,
    files_unreadable: usize,
    /// Per-candidate version and content hash, aligned with the candidate
    /// list; collected only for a hashed (cursor) scan, `None` otherwise.
    fingerprints: Option<Vec<Option<(overflow_cache::FileVersion, [u8; 32])>>>,
}

fn fold_scan_result(aggregate: &mut ScanAggregate, result: PerFileScan) {
    if result.unreadable {
        aggregate.files_unreadable += 1;
    } else {
        aggregate.files_seen += 1;
    }
    if let Some(fingerprints) = &mut aggregate.fingerprints {
        fingerprints.push(result.fingerprint);
    }
    let Some(scan) = result.scan else { return };
    if let Some(contrib) = result.df_contrib {
        for (pid, hit) in contrib.into_iter().enumerate() {
            if hit {
                aggregate.df[pid] += 1;
            }
        }
    }
    aggregate.scans.push(scan);
}

/// Pass A over all candidates. With `parallel`, the candidate list is split
/// into non-overlapping contiguous slices scanned by `std::thread::scope`
/// workers (at most `scan_thread_count()` of them); results fold back in
/// candidate order, so the aggregate — and therefore the rendered answer —
/// is byte-identical to the serial path. The session-bound `ArchiveRoot` is
/// read-only (a directory fd plus paths), so it is shared by reference.
fn scan_candidates(
    archive: &archive_files::ArchiveRoot,
    candidates: &[(usize, PathBuf)],
    query: &CompiledQuery,
    parallel: bool,
    hashed: bool,
) -> ScanAggregate {
    let mut aggregate = ScanAggregate {
        scans: Vec::new(),
        df: vec![0; query.patterns.len()],
        files_seen: 0,
        files_unreadable: 0,
        fingerprints: hashed.then(Vec::new),
    };
    if !parallel || candidates.len() <= 1 {
        for &(root_idx, ref file) in candidates {
            fold_scan_result(
                &mut aggregate,
                scan_one_file(archive, root_idx, file, query, hashed),
            );
        }
        return aggregate;
    }
    let threads = scan_thread_count().min(candidates.len());
    let chunk_size = candidates.len().div_ceil(threads);
    let results: Vec<PerFileScan> = std::thread::scope(|scope| {
        let handles: Vec<_> = candidates
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(root_idx, ref file)| {
                            scan_one_file(archive, root_idx, file, query, hashed)
                        })
                        .collect::<Vec<PerFileScan>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("pass A worker panicked"))
            .collect()
    });
    for result in results {
        fold_scan_result(&mut aggregate, result);
    }
    aggregate
}

fn run_overflow_search(
    assets_dir: &Path,
    params: &OverflowSearchParams<'_>,
) -> Result<String, String> {
    run_overflow_search_inner(assets_dir, params, None)
}

/// What the search did not read, so an absence claim is bounded by the part of
/// the corpus that was actually searched. Every count covers only paths the
/// caller's filters would have selected, so the disclosure describes this
/// search rather than the whole tree. Each field names the phase that failed:
/// a refused directory must never be reported as one unreadable file.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct SearchDisclosure {
    /// Candidates that opened but whose body could not be read as text.
    files_unreadable: usize,
    /// Enumerated paths whose open failed; includes `dirs_unopenable`.
    paths_unopenable: usize,
    /// Unopenable paths the parent listing reported as directories. Their
    /// contents were never enumerated, so the number of missed files is unknown.
    dirs_unopenable: usize,
    /// Paths that opened but could not be classified: descriptor metadata
    /// failed, or the entry is neither a regular file nor a directory.
    files_uninspected: usize,
}

struct CandidateCorpus {
    roots: Vec<(usize, PathBuf)>,
    candidates: Vec<(usize, PathBuf)>,
    files_excluded_by_pattern: usize,
    files_excluded_by_kind: usize,
    /// Enumerated paths the caller's filters would have selected but that never
    /// became readable candidates, split by the phase that failed.
    disclosure: SearchDisclosure,
}

fn collect_candidate_corpus(
    archive: &archive_files::ArchiveRoot,
    params: &OverflowSearchParams<'_>,
) -> Result<CandidateCorpus, String> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if params.scope != SearchScope::ToolOutputs {
        roots.push(archive.path().join("overflow-history.md"));
        // Raw records behind compressed summary increments. The incremental
        // summary path writes the removed span *only* here (plain compression,
        // used when summaries are disabled, appends to overflow-history.md
        // instead), so without this root those originals were unreachable. The
        // name comes from the writer, so renaming it cannot silently hide the
        // directory again.
        roots.push(archive.path().join(SOURCE_DIR));
        // Preserved user turns are the user's original wording. A search for
        // what the user asked must not miss them merely because the turn was
        // preserved instead of folded into overflow-history.md.
        roots.push(archive.path().join("user-overflow-preserved"));
    }
    if params.scope != SearchScope::History {
        roots.extend(
            archive_files::RECOVERY_DIRECTORIES
                .iter()
                .map(|name| archive.path().join(name)),
        );
        // Exact pre-prune copies of folded tool-round notes: projection text
        // of tool activity, so they sit with the other folded groups.
        roots.push(archive.path().join("pruned-folds"));
    }
    if params.scope == SearchScope::All {
        roots.push(archive.path().join("image-overflow-preserved"));
    }
    let roots: Vec<(usize, PathBuf)> = roots
        .into_iter()
        .filter(|root| root.exists())
        .enumerate()
        .collect();
    let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
    // Counted separately so a zero-hit answer can say whether the corpus was
    // empty, filtered away, or unreadable instead of implying absence.
    let mut files_excluded_by_pattern: usize = 0;
    let mut files_excluded_by_kind: usize = 0;
    let mut disclosure = SearchDisclosure::default();

    // Compiled once: the glob is fixed for the whole search. A pattern that
    // trims to empty is treated as "no filter" — an empty glob would only match
    // a bare relative path "" (the History scope's file root) and silently
    // exclude every file under a directory root.
    let pattern_filter = params.file_pattern.map(str::trim).filter(|p| !p.is_empty());
    let glob = pattern_filter.map(glob_to_regex).transpose()?;
    // Whether a path the caller never got to read would have been selected.
    let would_select = |path: &Path, root: &Path| {
        path_matches_glob(path, root, archive.path(), glob.as_ref())
            && (params.options.kind == SearchKind::All
                || archive_source(path, archive.path()).matches_kind(params.options.kind))
    };

    for (root_idx, root) in &roots {
        let collected = collect_files(&archive, root);
        for file in collected.files {
            if !path_matches_glob(&file, root, archive.path(), glob.as_ref()) {
                files_excluded_by_pattern += 1;
                continue;
            }
            if params.options.kind != SearchKind::All
                && !archive_source(&file, archive.path()).matches_kind(params.options.kind)
            {
                files_excluded_by_kind += 1;
                continue;
            }
            candidates.push((*root_idx, file));
        }
        // A path that could not be opened never became a candidate. Count it
        // only when the caller's filters would have selected it, and keep the
        // listed kind so a refused directory is disclosed as one.
        for entry in collected.unopened {
            if !would_select(&entry.path, root) {
                continue;
            }
            disclosure.paths_unopenable += 1;
            disclosure.dirs_unopenable +=
                usize::from(entry.kind == archive_files::EntryKind::Directory);
        }
        for path in collected.uninspected {
            if !would_select(&path, root) {
                continue;
            }
            disclosure.files_uninspected += 1;
        }
    }
    Ok(CandidateCorpus {
        roots,
        candidates,
        files_excluded_by_pattern,
        files_excluded_by_kind,
        disclosure,
    })
}

fn fingerprint_bytes(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

/// Folds one candidate's path, safe-open version, and content hash into the
/// archive fingerprint. Shared by the scan-derived and the fresh re-read paths
/// so both hash the same bytes for the same archive state.
fn fingerprint_candidate(
    hash: &mut Sha256,
    root_idx: usize,
    path: &Path,
    version: &overflow_cache::FileVersion,
    content_hash: [u8; 32],
) {
    hash.update((root_idx as u64).to_le_bytes());
    fingerprint_bytes(hash, path.as_os_str().as_encoded_bytes());
    hash.update(version.len.to_le_bytes());
    let (negative, duration) = match version.mtime.duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => (false, duration),
        Err(error) => (true, error.duration()),
    };
    hash.update([u8::from(negative)]);
    hash.update(duration.as_secs().to_le_bytes());
    hash.update(duration.subsec_nanos().to_le_bytes());
    hash.update(version.dev.to_le_bytes());
    hash.update(version.ino.to_le_bytes());
    hash.update(version.ctime_sec.to_le_bytes());
    hash.update(version.ctime_nsec.to_le_bytes());
    hash.update(content_hash);
}

/// Archive identity and root list, shared by both fingerprint paths.
fn fingerprint_preamble(archive: &archive_files::ArchiveRoot, corpus: &CandidateCorpus) -> Sha256 {
    let mut hash = Sha256::new();
    fingerprint_bytes(&mut hash, archive.path().as_os_str().as_encoded_bytes());
    let (root_dev, root_ino) = archive.root_identity();
    hash.update(root_dev.to_le_bytes());
    hash.update(root_ino.to_le_bytes());
    hash.update((corpus.roots.len() as u64).to_le_bytes());
    for (index, root) in &corpus.roots {
        hash.update((*index as u64).to_le_bytes());
        fingerprint_bytes(&mut hash, root.as_os_str().as_encoded_bytes());
    }
    hash
}

/// Candidate indices in root-then-path order: the order both fingerprint
/// paths hash in, independent of how the corpus was collected.
fn sorted_candidate_indices(corpus: &CandidateCorpus) -> Vec<usize> {
    let mut order: Vec<usize> = (0..corpus.candidates.len()).collect();
    order.sort_unstable_by(|&a, &b| corpus.candidates[a].cmp(&corpus.candidates[b]));
    order
}

/// Archive fingerprint derived from the hashed scan pass: every filtered
/// candidate's safe-open version and content, including zero-hit and non-UTF-8
/// files. Refuse pagination when a candidate could not be read.
fn archive_fingerprint_from_scan(
    archive: &archive_files::ArchiveRoot,
    corpus: &CandidateCorpus,
    fingerprints: &[Option<(overflow_cache::FileVersion, [u8; 32])>],
) -> Result<[u8; 32], String> {
    let mut hash = fingerprint_preamble(archive, corpus);
    let order = sorted_candidate_indices(corpus);
    hash.update((order.len() as u64).to_le_bytes());
    for index in order {
        let (root_idx, path) = &corpus.candidates[index];
        let (version, content_hash) = fingerprints
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(STALE_CURSOR)?;
        fingerprint_candidate(&mut hash, *root_idx, path, version, *content_hash);
    }
    Ok(hash.finalize().into())
}

/// Fresh re-read of every filtered candidate's safe-open version and content,
/// even when it has no hits or is not UTF-8. Content hashes distinguish
/// rewrites whose timestamps alias. Refuse pagination when a candidate cannot
/// be read. Repeating discovery/versioning after rendering detects additions,
/// removals, and changes during the request without retaining archive bodies
/// or state.
fn archive_fingerprint(
    archive: &archive_files::ArchiveRoot,
    corpus: &CandidateCorpus,
) -> Result<[u8; 32], String> {
    let mut hash = fingerprint_preamble(archive, corpus);
    let order = sorted_candidate_indices(corpus);
    hash.update((order.len() as u64).to_le_bytes());
    for index in order {
        let (root_idx, path) = &corpus.candidates[index];
        let (file, before) = archive.open_versioned(path).ok_or(STALE_CURSOR)?;
        if !file.metadata().map_err(|_| STALE_CURSOR)?.is_file() {
            return Err(STALE_CURSOR.into());
        }
        let mut content_hash = Sha256::new();
        let mut buffer = [0u8; 16 * 1024];
        let mut bytes_read = 0u64;
        // Concurrent appends must invalidate the snapshot rather than extend
        // hashing indefinitely beyond the descriptor's observed length.
        let mut reader = file.take(before.len.saturating_add(1));
        loop {
            let count = reader.read(&mut buffer).map_err(|_| STALE_CURSOR)?;
            if count == 0 {
                break;
            }
            bytes_read = bytes_read.checked_add(count as u64).ok_or(STALE_CURSOR)?;
            content_hash.update(&buffer[..count]);
        }
        let (_, after) = archive.open_versioned(path).ok_or(STALE_CURSOR)?;
        if after != before || bytes_read != before.len {
            return Err(STALE_CURSOR.into());
        }
        #[cfg(test)]
        FULL_READS.with(|count| count.set(count.get() + 1));
        let version = file_version(&archive, before);
        fingerprint_candidate(
            &mut hash,
            *root_idx,
            path,
            &version,
            content_hash.finalize().into(),
        );
    }
    Ok(hash.finalize().into())
}

fn verify_archive_fingerprint(
    assets_dir: &Path,
    params: &OverflowSearchParams<'_>,
    expected: [u8; 32],
) -> Result<(), String> {
    let archive = archive_files::ArchiveRoot::new(assets_dir).ok_or(STALE_CURSOR)?;
    let corpus = collect_candidate_corpus(&archive, params)?;
    if archive_fingerprint(&archive, &corpus)? != expected {
        return Err(STALE_CURSOR.into());
    }
    Ok(())
}

fn run_overflow_search_inner(
    assets_dir: &Path,
    params: &OverflowSearchParams<'_>,
    force_parallel: Option<bool>,
) -> Result<String, String> {
    if params.options.match_mode == MatchMode::Phrase && params.is_regex {
        return Err("match='phrase' requires is_regex=false; use match='any' for a regex.".into());
    }
    // Direct callers build `OverflowSearchParams` without the parser, so the
    // map/cursor exclusion is enforced here as well.
    if params.options.view == SearchView::Files && params.cursor.is_some() {
        return Err(VIEW_FILES_CURSOR.into());
    }
    let query_hash = query_fingerprint(params);
    if let Some(CursorInput::Resume(cursor)) = &params.cursor {
        if cursor.query != query_hash {
            return Err(CURSOR_MISMATCH.into());
        }
    }
    let Some(archive) = archive_files::ArchiveRoot::new(assets_dir) else {
        if matches!(params.cursor, Some(CursorInput::Resume(_))) {
            return Err(STALE_CURSOR.into());
        }
        return Ok(complete_output(
            params,
            format!(
                "No matches found: the session archive root is missing or unavailable; nothing was scanned.\n{}",
                search_footer(
                    &[],
                    params,
                    0,
                    0,
                    0,
                    SearchDisclosure::default(),
                    assets_dir,
                    false
                )
            ),
        ));
    };
    let corpus = collect_candidate_corpus(&archive, params)?;
    if corpus.roots.is_empty() {
        if matches!(params.cursor, Some(CursorInput::Resume(_))) {
            return Err(STALE_CURSOR.into());
        }
        return Ok(complete_output(
            params,
            format!(
                "No matches found in the session archive for query: '{}'. Nothing was scanned: this session has no archive content yet, since files appear here only after content is moved out of context.\n{}",
                params.query,
                search_footer(
                    &[],
                    params,
                    0,
                    0,
                    0,
                    SearchDisclosure::default(),
                    archive.path(),
                    false
                )
            ),
        ));
    }
    let pattern_filter = params.file_pattern.map(str::trim).filter(|p| !p.is_empty());
    let query = CompiledQuery::compile(params)?;
    let patterns = &query.patterns;

    // Pass A scans the full corpus; cursors limit selection/rendering only.
    // In cursor mode the same fresh read yields each candidate's version and
    // content hash, so the archive fingerprint needs no separate full read.
    let cursor_mode = params.cursor.is_some();
    let parallel = force_parallel.unwrap_or_else(|| parallel_scan_enabled(corpus.candidates.len()));
    let ScanAggregate {
        mut scans,
        df,
        files_seen,
        files_unreadable,
        fingerprints,
    } = scan_candidates(&archive, &corpus.candidates, &query, parallel, cursor_mode);
    // Enumeration-phase gaps were counted before the scan; read-phase gaps
    // come from it. Both are disclosed the same way, by the phase that failed.
    let mut disclosure = corpus.disclosure;
    disclosure.files_unreadable = files_unreadable;

    let archive_hash = if cursor_mode {
        let hash = archive_fingerprint_from_scan(
            &archive,
            &corpus,
            &fingerprints.expect("a hashed scan collects fingerprints"),
        )?;
        if let Some(CursorInput::Resume(cursor)) = &params.cursor {
            if cursor.archive != hash {
                return Err(STALE_CURSOR.into());
            }
        }
        Some(hash)
    } else {
        None
    };
    let CandidateCorpus {
        roots,
        candidates: _,
        files_excluded_by_pattern,
        files_excluded_by_kind,
        disclosure: _,
    } = corpus;

    if scans.is_empty() {
        if matches!(params.cursor, Some(CursorInput::Resume(_))) {
            return Err(STALE_CURSOR.into());
        }
        if let Some(hash) = archive_hash {
            verify_archive_fingerprint(assets_dir, params, hash)?;
        }
        // A bare "No matches found" invites unwarranted absence claims: the
        // caller cannot distinguish an empty corpus or a filtered-away corpus
        // from a genuine miss. Report what was probed and which terms came up
        // empty, so a missing-evidence conclusion is not asserted from this.
        let probed = roots
            .iter()
            .map(|(_, path)| {
                path.strip_prefix(archive.path())
                    .unwrap_or(path)
                    .to_string_lossy()
                    .to_string()
            })
            .collect::<Vec<String>>()
            .join(", ");
        let pattern_note = match pattern_filter {
            Some(pattern) => {
                format!("; file_pattern '{pattern}' excluded {files_excluded_by_pattern} file(s)")
            }
            None => String::new(),
        };
        // Unreadable, unopenable, and uninspected paths are disclosed once, by
        // the footer below; repeating them in the body would double the count
        // in a reader's eye.
        let kind_note = if files_excluded_by_kind > 0 {
            format!(
                "; kind={} excluded {files_excluded_by_kind} file(s)",
                params.options.kind.as_str()
            )
        } else {
            String::new()
        };
        let scope_note = match params.scope {
            SearchScope::All => String::new(),
            SearchScope::History => "; scope=history searched original messages only".to_string(),
            SearchScope::ToolOutputs => {
                "; scope=tool_outputs skipped original messages".to_string()
            }
        };
        if files_seen == 0 {
            return Ok(complete_output(
                params,
                format!(
                    "No matches found in the session archive for query: '{}'. Nothing was scanned: 0 archive file(s) under the probed roots ({probed}){pattern_note}{kind_note}{scope_note}. Archived files appear only after content is moved out of context; canonical session history is not searched here.\n{}",
                    params.query,
                    search_footer(
                        &[],
                        params,
                        0,
                        0,
                        files_seen,
                        disclosure,
                        archive.path(),
                        false
                    )
                ),
            ));
        }
        let mut terms: Vec<&str> = patterns
            .iter()
            .filter(|pattern| pattern.term_id.is_some() && !is_derived_pattern(pattern))
            .map(|pattern| pattern.source.as_str())
            .collect();
        if terms.is_empty() {
            // Whole-query modes have no split-term patterns to list.
            terms.push(params.query);
        }
        const MAX_LISTED_TERMS: usize = 12;
        let listed = if terms.len() > MAX_LISTED_TERMS {
            format!(
                "'{}' (first {MAX_LISTED_TERMS} of {})",
                terms[..MAX_LISTED_TERMS].join("', '"),
                terms.len()
            )
        } else {
            format!("'{}'", terms.join("', '"))
        };
        // Derived CJK bigrams are counted, not listed: the answer should name
        // what the caller asked for while still recording that the expansion was
        // tried, so the miss is not read as narrower than it was.
        let expansions = patterns
            .iter()
            .filter(|pattern| is_derived_pattern(pattern))
            .count();
        let expansion_note = if expansions > 0 {
            format!("; {expansions} derived CJK bigram pattern(s) also came up empty")
        } else {
            String::new()
        };
        // The absence wording must reflect the requested match mode and source kind.
        // For the case-insensitive default, raw regexes stay silent because inline
        // flags can override folding. Literal queries are escaped, so their casing
        // mode follows the parameter.
        let case_note = if params.case_sensitive {
            " Matching is case-sensitive here: retry with case_sensitive=false to widen it."
        } else if params.is_regex || !params.query.chars().any(|c| c.is_ascii_alphabetic()) {
            ""
        } else if params.options.kind != SearchKind::All {
            " Matching ignored case; no permitted line matched in any casing."
        } else if params.options.match_mode == MatchMode::All {
            " Matching ignored case; no line covered every typed term in any casing."
        } else if params.options.match_mode == MatchMode::Phrase {
            " Matching ignored case; the whole literal phrase was absent in every casing."
        } else {
            " Matching ignored case, so no other casing of these terms is present in the searched files either."
        };
        let match_note = match params.options.match_mode {
            MatchMode::Any => "no term matched; terms are ORed, so every one of them came up empty",
            MatchMode::All if !params.is_regex => {
                "no line covered every typed term; individual terms may still be present"
            }
            MatchMode::Phrase => "no line contained the whole query as a literal substring",
            MatchMode::All => "the single regex pattern did not match",
        };
        // Widening ladder for the controls that can only narrow a search. Each
        // rung names the one change that widens this result, in the order the
        // caller is most likely to have over-constrained it: a stricter match
        // mode, a narrowed scope, then a file filter that excluded something.
        // The `kind` rung is owned by the footer below and is not repeated.
        let mut widen_note = String::new();
        if !params.is_regex {
            match params.options.match_mode {
                MatchMode::Phrase => {
                    widen_note.push_str(" Retry with match=any to find lines sharing these words.")
                }
                MatchMode::All => {
                    widen_note.push_str(" Retry with match=any to find lines holding any term.")
                }
                MatchMode::Any => {}
            }
        }
        if params.scope != SearchScope::All {
            widen_note.push_str(" Retry with scope=all to search every archive root.");
        }
        if pattern_filter.is_some() && files_excluded_by_pattern > 0 {
            widen_note.push_str(&format!(
                " Retry without file_pattern to search the {files_excluded_by_pattern} excluded file(s)."
            ));
        }
        return Ok(complete_output(
            params,
            format!(
                "No matches found in the session archive for query: '{}'. {files_seen} file(s) were searched and {match_note} (terms: {listed}{expansion_note}{pattern_note}{kind_note}{scope_note}).{case_note}{widen_note} This archive holds only content moved out of context; canonical session history is not searched here.\n{}",
                params.query,
                search_footer(
                    &[],
                    params,
                    0,
                    0,
                    files_seen,
                    disclosure,
                    archive.path(),
                    false
                )
            ),
        ));
    }

    // Smooth document frequencies so weights stay finite and positive,
    // including in a single-file corpus.
    let n = files_seen.max(1) as f64;
    let idf: Vec<f64> = df
        .iter()
        .map(|&d| ((n + 1.0) / (d as f64 + 0.5)).ln())
        .collect();

    // Pass B: score lines and files.
    // Precision gate: within a file that already matched caller-typed text
    // (`>>` or `>t`), drop pure-derived single-fragment lines. A lone
    // 2-character fragment carries ~zero information next to typed evidence in
    // the same source, while multi-fragment lines corroborate each other (the
    // "压缩文档" recall case) and always survive. A typed hit in one file must
    // not hide fragment-only evidence from another file: that would turn a
    // ranking preference into a corpus-wide recall loss. Final scores and match
    // counts are computed after this gate; IDF keeps the scan-pass frequencies.
    for scan in scans.iter_mut() {
        let typed_hit_exists = scan
            .hits
            .iter()
            .any(|hit| match_marker(patterns, &hit.matched) != ">b");
        if typed_hit_exists {
            scan.hits.retain(|hit| {
                match_marker(patterns, &hit.matched) != ">b" || hit.matched.len() > 1
            });
        }
    }
    let mut scored_files: Vec<ScoredFile> = Vec::new();
    // The path bonus matches the archive-relative path only: the absolute
    // session-directory prefix (a temp path plus a session id) is noise that
    // must never earn relevance.
    let archive_prefix = archive.path().to_string_lossy().into_owned();
    for scan in scans.into_iter() {
        // Pattern id → its scoring weight, deduplicated so the coverage bonus
        // still counts each matched pattern exactly once.
        let mut distinct_terms: FxHashMap<usize, f64> = FxHashMap::default();
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(scan.hits.len());
        for hit in &scan.hits {
            let mut line_score = hit.local_score;
            for &pid in &hit.matched {
                distinct_terms.insert(pid, patterns[pid].weight);
                line_score += idf[pid] * patterns[pid].weight;
            }
            scored.push((hit.line_index, line_score));
        }

        // Path-hit bonus weighted by term rarity, matched against the
        // archive-relative path.
        let rel_path = scan
            .display_path
            .strip_prefix(archive_prefix.as_str())
            .unwrap_or(scan.display_path.as_str());
        let hay_lower_path = rel_path.to_lowercase();
        let mut path_bonus = 0.0;
        for (pid, pattern) in query.patterns.iter().enumerate() {
            if !params.case_sensitive {
                if hay_lower_path.contains(&query.lowered_sources[pid]) {
                    path_bonus += idf[pid] * pattern.weight;
                }
            } else if rel_path.contains(&pattern.source) {
                path_bonus += idf[pid] * pattern.weight;
            }
        }

        let file_score = scored.iter().map(|(_, s)| *s).fold(0.0_f64, f64::max)
            + 2.0 * distinct_terms.values().sum::<f64>()
            + path_bonus;

        let total_matches = scored.len();
        scored.sort_by(|a, b| match params.options.order {
            SearchOrder::Relevance => {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.0.cmp(&a.0))
            }
            SearchOrder::Recent => b.0.cmp(&a.0),
        });
        // Deliberately not truncated: the per-file ceiling is applied during
        // selection against the live budget, so a hit ranked below the top
        // dozen stays selectable instead of becoming permanently unreachable.

        scored_files.push(ScoredFile {
            root_idx: scan.root_idx,
            scan,
            file_score,
            scored,
            total_matches,
            duplicates_collapsed: 0,
        });
    }

    #[cfg(test)]
    RENDER_HOOK.with(|cell| {
        if let Some(hook) = cell.borrow_mut().take() {
            hook();
        }
    });

    collapse_duplicate_lines(&mut scored_files);
    // The map needs only the ranked candidates, so it never re-reads a file.
    // Cursor mode is rejected up front for this view, hence the plain return.
    if params.options.view == SearchView::Files {
        return Ok(render_file_map(
            scored_files,
            params,
            files_seen,
            disclosure,
        ));
    }
    let rendered = render_selection(
        scored_files,
        params,
        &query,
        files_seen,
        disclosure,
        &archive,
    )?;
    let Some(archive_hash) = archive_hash else {
        return Ok(rendered.output);
    };
    verify_archive_fingerprint(assets_dir, params, archive_hash)?;
    let mut position = cursor_position(params);
    for &index in &rendered.emitted {
        position.insert(index - position.offset);
    }
    position.advance(params.max_results.max(1));
    let has_more = position.offset < rendered.total_candidates || rendered.budget_exhausted;
    let mut result = serde_json::json!({"output": rendered.output, "has_more": has_more});
    if position.offset < rendered.total_candidates && !rendered.emitted.is_empty() {
        result["next_cursor"] = SearchCursor {
            query: query_hash,
            archive: archive_hash,
            position,
        }
        .encode()
        .into();
    } else if has_more {
        result["continuation_hint"] = "No further matching line fits this page's output budget; narrow the search or use read_file.".into();
    }
    Ok(result.to_string())
}

fn collapse_duplicate_lines(files: &mut [ScoredFile]) {
    // Keep all raw hits for truthful corpus counts and markers. Only selection
    // candidates collapse, and every copy in the winning root survives, including
    // repetitions in one file and identical lines in two files of that same root.
    let mut winners: FxHashMap<Arc<str>, (usize, usize)> = FxHashMap::default();
    for file in files.iter() {
        let value = (file.scan.source.priority(), file.root_idx);
        for hit in &file.scan.hits {
            winners
                .entry(Arc::clone(&hit.normalized))
                .and_modify(|winner| *winner = (*winner).min(value))
                .or_insert(value);
        }
    }
    for file in files {
        let hit_by_line: FxHashMap<usize, &RawHit> = file
            .scan
            .hits
            .iter()
            .map(|hit| (hit.line_index, hit))
            .collect();
        file.scored.retain(|(line, _)| {
            hit_by_line
                .get(line)
                .is_some_and(|hit| winners[&hit.normalized].1 == file.root_idx)
        });
        file.duplicates_collapsed = file.total_matches.saturating_sub(file.scored.len());
    }
}

fn narrowing_call(params: &OverflowSearchParams<'_>, key: &str, value: &str) -> String {
    let mut args = serde_json::json!({"query": params.query});
    if params.is_regex {
        args["is_regex"] = true.into();
    }
    if params.case_sensitive {
        args["case_sensitive"] = true.into();
    }
    if params.options.order != SearchOrder::Relevance {
        args["order"] = params.options.order.as_str().into();
    }
    if params.options.match_mode != MatchMode::Any {
        args["match"] = params.options.match_mode.as_str().into();
    }
    if params.options.kind != SearchKind::All {
        args["kind"] = params.options.kind.as_str().into();
    }
    if params.options.view != SearchView::Excerpts {
        args["view"] = params.options.view.as_str().into();
    }
    match params.scope {
        SearchScope::All => {}
        SearchScope::History => args["scope"] = "history".into(),
        SearchScope::ToolOutputs => args["scope"] = "tool_outputs".into(),
    }
    if let Some(pattern) = params
        .file_pattern
        .filter(|pattern| !pattern.trim().is_empty())
    {
        args["file_pattern"] = pattern.into();
    }
    args[key] = value.into();
    format!("search_overflow({args})")
}

fn footer_path(path: &str, byte_limit: usize) -> String {
    if path.len() <= byte_limit {
        return path.to_string();
    }
    if byte_limit < '…'.len_utf8() {
        return ".".repeat(byte_limit);
    }
    // Path labels may be elided, but suggested calls always carry complete values.
    let half = byte_limit.saturating_sub('…'.len_utf8()) / 2;
    let mut head = half;
    while !path.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = path.len().saturating_sub(half);
    while !path.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{}…{}", &path[..head], &path[tail..])
}

/// Disclosure for candidates that were selected but never searched. Absence
/// claims are only as strong as the part of the corpus that was actually read,
/// so this is reported next to the accounting whether or not lines matched.
/// The footer is the single place these sentences appear: the zero-hit body
/// relies on it too, so a count is never printed twice.
fn unreadable_note(files_unreadable: usize) -> String {
    format!("{files_unreadable} file(s) could not be read and were not searched")
}

/// Open failures are counted as paths, not files, because the parent listing
/// may have reported a directory: its contents were never enumerated, so the
/// number of files missed is unknown and must not be guessed.
fn unopened_note(paths_unopenable: usize, dirs_unopenable: usize) -> String {
    if dirs_unopenable == 0 {
        return format!("{paths_unopenable} path(s) could not be opened and were not searched");
    }
    let directory = if dirs_unopenable == 1 {
        "directory"
    } else {
        "directories"
    };
    format!(
        "{paths_unopenable} path(s) could not be opened ({dirs_unopenable} {directory}; their contents were not searched)"
    )
}

/// Entries that opened but could not be classified: descriptor metadata
/// failed, or the entry is neither a regular file nor a directory.
fn uninspected_note(files_uninspected: usize) -> String {
    format!("{files_uninspected} file(s) could not be inspected and were not searched")
}

/// Every disclosure sentence for this call, each present only when its count
/// is non-zero. Shared by the footer and by the excerpt budget, which must
/// reserve exactly this many bytes because the sentences are never trimmed.
fn disclosure_notes(disclosure: SearchDisclosure) -> String {
    let mut notes = String::new();
    if disclosure.paths_unopenable > 0 {
        notes.push_str(&format!(
            "{}. ",
            unopened_note(disclosure.paths_unopenable, disclosure.dirs_unopenable)
        ));
    }
    if disclosure.files_unreadable > 0 {
        notes.push_str(&format!(
            "{}. ",
            unreadable_note(disclosure.files_unreadable)
        ));
    }
    if disclosure.files_uninspected > 0 {
        notes.push_str(&format!(
            "{}. ",
            uninspected_note(disclosure.files_uninspected)
        ));
    }
    notes
}

fn search_footer(
    files: &[ScoredFile],
    params: &OverflowSearchParams<'_>,
    shown: usize,
    shown_files: usize,
    files_seen: usize,
    disclosure: SearchDisclosure,
    archive_root: &Path,
    budget_exhausted: bool,
) -> String {
    search_footer_with_budget(
        files,
        params,
        shown,
        shown_files,
        files_seen,
        disclosure,
        archive_root,
        budget_exhausted,
        MAX_FOOTER_BYTES,
    )
}

fn search_footer_with_budget(
    files: &[ScoredFile],
    params: &OverflowSearchParams<'_>,
    shown: usize,
    shown_files: usize,
    files_seen: usize,
    disclosure: SearchDisclosure,
    archive_root: &Path,
    budget_exhausted: bool,
    byte_limit: usize,
) -> String {
    let byte_limit = byte_limit.min(MAX_FOOTER_BYTES);
    let total: usize = files.iter().map(|file| file.total_matches).sum();
    let collapsed: usize = files.iter().map(|file| file.duplicates_collapsed).sum();
    let hidden = total.saturating_sub(shown.saturating_add(collapsed));
    let matching_files = files.iter().filter(|file| file.total_matches > 0).count();
    let mut footer = format!(
        "[archive search] showed {shown} matching line(s) across {shown_files}/{matching_files} file(s) (corpus total {total}, files scanned {files_seen}); order={} match={} kind={}; {collapsed} duplicate line(s) collapsed; hidden={hidden}. ",
        params.options.order.as_str(),
        params.options.match_mode.as_str(),
        params.options.kind.as_str(),
    );
    // The accounting line, every disclosure sentence, and the kind hint form
    // a mandatory prefix: an absence claim is only as strong as what was read,
    // so none of this is trimmed to fit a budget. Only the narrowing hints and
    // the top-files list below are optional and yield to the budget.
    footer.push_str(&disclosure_notes(disclosure));
    if total == 0 && params.options.kind != SearchKind::All {
        footer.push_str(&format!(
            "kind={} left 0 matching lines; retry with kind=all. ",
            params.options.kind.as_str()
        ));
    }
    if hidden == 0 && !budget_exhausted {
        // With no matching line there is no listed path to open, so the
        // read_file hint would point the caller at an empty list.
        if total > 0 {
            footer.push_str(SURROUNDING_CONTEXT_HINT);
        }
        return footer;
    }

    let mut top: Vec<&ScoredFile> = files.iter().filter(|file| file.total_matches > 0).collect();
    top.sort_by(|a, b| {
        b.total_matches
            .cmp(&a.total_matches)
            .then_with(|| a.scan.display_path.cmp(&b.scan.display_path))
    });
    top.truncate(5);
    // Each label reads `path=count@line`: the best line is the file's first
    // ranked hit as a 1-based offset, so the caller can open the strongest
    // match without a second search. A file whose every line collapsed as a
    // duplicate has no ranked hit and prints the count alone.
    fn best_line(file: &ScoredFile) -> Option<usize> {
        file.scored.first().map(|(line, _)| line + 1)
    }
    let counts_bytes: usize = top
        .iter()
        .map(|file| {
            file.total_matches.to_string().len()
                + best_line(file).map_or(0, |line| 1 + line.to_string().len())
                + 4
        })
        .sum();
    let minimum_top_bytes = "top files: \n".len() + counts_bytes + top.len() * '…'.len_utf8();
    // Keep the context recovery hint even when the detailed footer must compact.
    let context_hint =
        if footer.len() + SURROUNDING_CONTEXT_HINT.len() + minimum_top_bytes <= byte_limit {
            SURROUNDING_CONTEXT_HINT
        } else {
            "read_file: surrounding context.\n"
        };
    footer.push_str(context_hint);
    // Room left for the optional tail. When the budget is smaller than the
    // mandatory prefix this is zero, and the tail is dropped rather than
    // pushing the footer past what the caller can hold.
    let prefix_len = footer.len();
    let optional_budget = byte_limit.saturating_sub(prefix_len);
    let mut suggestions = Vec::new();
    let mut suggest = |key: &str, value: &str| {
        let mut edits = serde_json::Map::new();
        edits.insert(key.to_string(), value.into());
        suggestions.push((
            format!("try {}\n", narrowing_call(params, key, value)),
            format!(
                "try same search_overflow call with {}\n",
                Value::Object(edits)
            ),
        ));
    };
    let path_like = params.query.contains('/') || params.query.contains('\\');
    // The file map comes first: it is the one edit that never loses
    // information (every matching file stays visible), so it must not be the
    // suggestion that the two-line cap drops behind a narrowing hint.
    if params.options.view != SearchView::Files {
        suggest("view", "files");
    }
    if total >= LARGE_RESULT_COUNT
        && !params.is_regex
        && params.options.match_mode == MatchMode::Any
    {
        if path_like {
            suggest("match", "phrase");
        } else if params.query.split_whitespace().count() > 1 {
            suggest("match", "all");
        }
    }
    // The narrowing hint is only useful when `kind=evidence` would really drop
    // something: a source that answers to both kinds (summary-sources/) never
    // triggers it on its own.
    let evidence_present = files
        .iter()
        .any(|file| file.total_matches > 0 && file.scan.source.matches_kind(SearchKind::Evidence));
    let derived_only_present = files
        .iter()
        .any(|file| file.total_matches > 0 && !file.scan.source.matches_kind(SearchKind::Evidence));
    if params.options.kind == SearchKind::All && evidence_present && derived_only_present {
        suggest("kind", "evidence");
    }
    if let Some(file) = top.first().filter(|file| file.total_matches * 2 >= total) {
        let relative = Path::new(&file.scan.display_path)
            .strip_prefix(archive_root)
            .unwrap_or_else(|_| Path::new(&file.scan.display_path))
            .to_string_lossy();
        if params.file_pattern != Some(relative.as_ref()) {
            suggest("file_pattern", &relative);
        }
    }
    if params.scope == SearchScope::All
        && files
            .iter()
            .any(|file| file.total_matches > 0 && file.scan.source == ArchiveSource::ToolOutput)
    {
        suggest("scope", "tool_outputs");
    }

    let mut calls = String::new();
    for (full, compact) in suggestions {
        if let Some(next) = [full, compact]
            .into_iter()
            .find(|next| minimum_top_bytes + calls.len() + next.len() <= optional_budget)
        {
            calls.push_str(&next);
            if calls.lines().count() == 2 {
                break;
            }
        }
    }
    if !top.is_empty() {
        let label_budget = optional_budget
            .saturating_sub(calls.len() + "top files: \n".len() + counts_bytes)
            / top.len();
        let labels: Vec<String> = top
            .iter()
            .map(|file| {
                let path = Path::new(&file.scan.display_path)
                    .strip_prefix(archive_root)
                    .unwrap_or_else(|_| Path::new(&file.scan.display_path))
                    .to_string_lossy();
                format!(
                    "{}={}{}",
                    footer_path(&path, label_budget),
                    file.total_matches,
                    best_line(file).map_or_else(String::new, |line| format!("@{line}"))
                )
            })
            .collect();
        let section = format!("top files: {}\n", labels.join("; "));
        // Labels shrink to fit, but even empty labels have a floor; past it the
        // list is dropped instead of overflowing the budget.
        if section.len() <= optional_budget.saturating_sub(calls.len()) {
            footer.push_str(&section);
        }
    }
    footer.push_str(&calls);
    // The optional tail never exceeds the budget; the mandatory prefix may,
    // by exactly its own length, when the budget is smaller than it. Callers
    // that need the whole footer inside a bound must reserve the prefix first.
    debug_assert!(footer.len() <= byte_limit.max(prefix_len));
    footer
}

/// Whether `ch` continues a word for whole-word bonus purposes: letters and
/// digits in any script plus underscore. A CJK bigram fragment inside a
/// longer run is therefore a substring hit, never a whole-word hit.
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Whether the match spanning `line[start..end]` stands alone as a word.
/// ASCII neighbors decide immediately; only multibyte neighbors pay for
/// character decoding.
fn is_whole_word_match(line: &str, start: usize, end: usize) -> bool {
    let bytes = line.as_bytes();
    let left_ok = if start == 0 {
        true
    } else if bytes[start - 1].is_ascii() {
        let b = bytes[start - 1];
        !(b.is_ascii_alphanumeric() || b == b'_')
    } else {
        line[..start]
            .chars()
            .next_back()
            .map(|ch| !is_word_char(ch))
            .unwrap_or(true)
    };
    let right_ok = if end >= line.len() {
        true
    } else if bytes[end].is_ascii() {
        let b = bytes[end];
        !(b.is_ascii_alphanumeric() || b == b'_')
    } else {
        line[end..]
            .chars()
            .next()
            .map(|ch| !is_word_char(ch))
            .unwrap_or(true)
    };
    left_ok && right_ok
}

/// Whether a hit line earns the flat whole-query bonus: any matched pattern
/// with `term_id: None` (the whole-query phrase in term-fanout mode, or the
/// single pattern in regex mode). In term-fanout mode, the phrase follows the
/// typed terms, so inspecting only `matched[0]` would miss its bonus.
fn line_has_exact_phrase_bonus(patterns: &[TermPattern], matched: &[usize]) -> bool {
    matched.iter().any(|&pid| patterns[pid].term_id.is_none())
}

/// Two-character gutter marker explaining why a rendered match line was
/// selected: `>>` when a whole-query phrase or regex pattern matched, `>t`
/// when a caller-typed term matched, and `>b` when only derived CJK bigram
/// fragments matched — the wording as typed may be absent, so the model
/// should verify `>b` lines with `read_file` before quoting. A `>t` hit contains
/// at least one typed term; `>>` marks a whole literal phrase or a regex match,
/// whose source need not appear literally. Literal matching ignores case by
/// default, so casing may differ. Context lines render with two spaces instead.
fn match_marker(patterns: &[TermPattern], matched: &[usize]) -> &'static str {
    if matched.iter().any(|&pid| patterns[pid].term_id.is_none()) {
        ">>"
    } else if matched
        .iter()
        .any(|&pid| patterns[pid].term_id.is_some() && !is_derived_pattern(&patterns[pid]))
    {
        ">t"
    } else {
        ">b"
    }
}

/// Renders one archive line, windowed around `first_match` when the line is
/// longer than `MAX_RENDERED_LINE_CHARS`. An arbitrarily long line (minified
/// JSON, a base64 payload) can exceed the whole output budget, and trimming it
/// from the front would cut away the very term that matched it. Leading and
/// trailing `…` mark elided text, so a window is never mistaken for the whole
/// line.
///
/// The character count stops early once it runs past `first_match + MAX`:
/// beyond that point both the window clamp and the trailing-ellipsis decision
/// are already exact, so a megabyte-long line with an early match no longer
/// pays a full scan.
fn render_line_window(line: &str, first_match: Option<usize>) -> String {
    // Byte length bounds character count from above, so short lines (the
    // common case) return without counting characters at all.
    if line.len() <= MAX_RENDERED_LINE_CHARS {
        return line.to_string();
    }
    let match_byte = first_match.unwrap_or(0);
    let mut total_chars = 0usize;
    let mut match_chars = 0usize;
    let mut seen_match = false;
    for (byte_idx, _) in line.char_indices() {
        if byte_idx == match_byte {
            match_chars = total_chars;
            seen_match = true;
        }
        total_chars += 1;
        // Past `match + MAX` the window below is already exact: `start` is
        // `match - MAX/2` (the true-length clamp cannot bind there) and the
        // trailing ellipsis is known to apply. Lines at or below the limit
        // never reach this break, so their count stays exact.
        if seen_match && total_chars > match_chars + MAX_RENDERED_LINE_CHARS {
            break;
        }
    }
    if total_chars <= MAX_RENDERED_LINE_CHARS {
        return line.to_string();
    }
    if !seen_match {
        // A zero-width match at EOF lies past char_indices and uses a tail window.
        // Other offsets absent from char_indices fall back to a head window.
        match_chars = if match_byte == line.len() {
            total_chars
        } else {
            0
        };
    }
    let start = match_chars
        .saturating_sub(MAX_RENDERED_LINE_CHARS / 2)
        .min(total_chars - MAX_RENDERED_LINE_CHARS);
    let mut window = String::with_capacity(MAX_RENDERED_LINE_CHARS + 8);
    if start > 0 {
        window.push('…');
    }
    window.extend(line.chars().skip(start).take(MAX_RENDERED_LINE_CHARS));
    if start + MAX_RENDERED_LINE_CHARS < total_chars {
        window.push('…');
    }
    window
}

// ─── Fair-share selection & rendering ────────────────────────────────────────

struct RenderedSearch {
    output: String,
    budget_exhausted: bool,
    emitted: Vec<usize>,
    total_candidates: usize,
}

/// Counts JSON-escaped characters, excluding the enclosing string quotes.
fn json_escaped_len(s: &str) -> usize {
    s.chars()
        .map(|c| match c {
            '"' | '\\' | '\u{08}' | '\u{0c}' | '\n' | '\r' | '\t' => 2,
            c if c < '\u{20}' => 6,
            _ => 1,
        })
        .sum()
}

/// File order shared by excerpt rendering and the `view='files'` map, so both
/// views rank sources identically: relevance orders by file score with
/// recency breaking ties; recent order is strictly newest file first, with
/// the path as the final tie-break so the order stays deterministic.
fn sort_files_by_order(files: &mut [ScoredFile], order: SearchOrder) {
    files.sort_by(|a, b| {
        let recency = b
            .scan
            .version
            .mtime
            .cmp(&a.scan.version.mtime)
            .then_with(|| a.scan.display_path.cmp(&b.scan.display_path));
        match order {
            SearchOrder::Relevance => b
                .file_score
                .partial_cmp(&a.file_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(recency),
            SearchOrder::Recent => recency,
        }
    });
}

/// Selects files/lines with the active order, then renders verbatim excerpts.
/// Relevance uses fair-share visibility; recent order drains newest files first.
///
/// Selection visits each ranked file once per pass, taking one candidate per
/// eligible file while the answer budget lasts. Root reservations use
/// `max(1, max_results / roots) * FAIR_SHARE_MULTIPLE` and yield while another
/// file is below both its root and file caps. When none is below both caps,
/// the reservations lift so remaining candidates can fill the budget.
/// Equal-score ties rotate across files so symmetric floods stay visible.
///
/// Per-file caps reserve room while another file is below both ceilings.
/// The ceiling uses `MAX_SNIPPETS_PER_FILE` or the budget-derived per-file
/// share, whichever is larger; it lifts together with the root cap.
/// `context_lines` controls excerpt expansion. The returned outcome lets
/// `render_selection` retry without context when the render budget runs out.
fn render_with_context(
    files: &mut Vec<ScoredFile>,
    params: &OverflowSearchParams<'_>,
    query: &CompiledQuery,
    files_seen: usize,
    disclosure: SearchDisclosure,
    archive: &archive_files::ArchiveRoot,
    context_lines: usize,
) -> Result<RenderedSearch, String> {
    let patterns = &query.patterns;
    sort_files_by_order(files, params.options.order);

    struct Candidate {
        file_pos: usize,
        line_index: usize,
        stream_index: usize,
    }

    let position = cursor_position(params);
    let total_candidates: usize = files.iter().map(|file| file.scored.len()).sum();
    let max_results = params.max_results.max(1);
    if params.cursor.is_some()
        && (max_results > MAX_MATCHES
            || position.offset > total_candidates
            || (0..MAX_MATCHES).any(|index| {
                position.contains(index)
                    && index >= max_results.min(total_candidates.saturating_sub(position.offset))
            }))
    {
        return Err(INVALID_CURSOR.into());
    }
    // Reservations depend only on the bound page size. Extending the collection
    // limit therefore preserves the selection prefix, even when caps lift.
    let selection_limit = if params.cursor.is_some() {
        position
            .offset
            .saturating_add(max_results)
            .min(total_candidates)
    } else {
        max_results
    };
    let mut per_file_cursor = vec![0usize; files.len()];
    let mut file_consumed = vec![0usize; files.len()];
    let mut root_consumed: FxHashMap<usize, usize> = FxHashMap::default();
    let roots_with_hits: Vec<usize> = {
        let mut v: Vec<usize> = files
            .iter()
            .filter(|file| !file.scored.is_empty())
            .map(|f| f.root_idx)
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    // A degenerate request of zero results is clamped to one so real matches
    // are never misreported as "No matches found".
    let fair_share = (max_results / roots_with_hits.len().max(1)).max(1);
    let soft_cap_per_root = fair_share * FAIR_SHARE_MULTIPLE;
    // Per-file ceiling: the historical snippet cap, raised to the per-file
    // share of the budget when that is larger, so a wider `max_results` really
    // does expose more of one large file instead of being absorbed by the
    // first dozen lines.
    let files_holding_candidates = files
        .iter()
        .filter(|file| !file.scored.is_empty())
        .count()
        .max(1);
    let fair_share_per_file = (max_results / files_holding_candidates).max(1);
    let soft_cap_per_file = MAX_SNIPPETS_PER_FILE.max(fair_share_per_file * FAIR_SHARE_MULTIPLE);

    let mut chosen: Vec<Candidate> = Vec::new();

    if params.options.order == SearchOrder::Recent {
        // Recency is a strict order: relevance reservations must not interleave
        // older files while the newest file still has matching lines.
        for (file_pos, file) in files.iter().enumerate() {
            for &(line_index, _) in file.scored.iter().take(selection_limit - chosen.len()) {
                chosen.push(Candidate {
                    file_pos,
                    line_index,
                    stream_index: chosen.len(),
                });
            }
            if chosen.len() == selection_limit {
                break;
            }
        }
    } else {
        // Every pass visits all ranked files once; each visit either pops one
        // candidate or counts that file as settled. A file is "free" while it holds
        // an un-drained candidate and is under both ceilings, and a capped file
        // sits out only while some file is still free: the caps decide who goes
        // first, never how much of the budget is spent. Once nothing is free, every
        // ceiling yields so the remaining candidates drain in relevance order — a
        // capped root cannot stall the answer even when a second root is capped at
        // the same time. Equal-score ties rotate across files because each pass
        // re-visits files in stable global relevance order.
        while chosen.len() < selection_limit {
            // A file that is neither drained nor over a ceiling is what the
            // ceilings reserve room for. Computed once per pass: a file that
            // exhausts its candidates mid-pass only delays the lift by one pass.
            let free_anywhere = files.iter().enumerate().any(|(pos, f)| {
                per_file_cursor[pos] < f.scored.len()
                    && file_consumed[pos] < soft_cap_per_file
                    && root_consumed.get(&f.root_idx).copied().unwrap_or(0) < soft_cap_per_root
            });

            let mut settled = 0usize;
            for file_pos in 0..files.len() {
                if chosen.len() >= selection_limit {
                    break;
                }
                let file = &files[file_pos];
                if per_file_cursor[file_pos] >= file.scored.len() {
                    settled += 1;
                    continue;
                }
                let root_capped =
                    root_consumed.get(&file.root_idx).copied().unwrap_or(0) >= soft_cap_per_root;
                let file_capped = file_consumed[file_pos] >= soft_cap_per_file;
                if (root_capped || file_capped) && free_anywhere {
                    // Capped while another file can still use the room this one
                    // would consume.
                    settled += 1;
                    continue;
                }
                let line_index = file.scored[per_file_cursor[file_pos]].0;
                per_file_cursor[file_pos] += 1;
                file_consumed[file_pos] += 1;
                *root_consumed.entry(file.root_idx).or_insert(0) += 1;
                chosen.push(Candidate {
                    file_pos,
                    line_index,
                    stream_index: chosen.len(),
                });
            }
            if settled == files.len() {
                break;
            }
        }
    }

    // Duplicate collapse and fair-share ordering precede the page boundary.
    // Context expansion sees only this page's previously unseen candidates.
    chosen.retain(|candidate| {
        candidate.stream_index >= position.offset
            && !position.contains(candidate.stream_index - position.offset)
    });
    if chosen.is_empty() {
        return Ok(RenderedSearch {
            output: format!(
                "No matches found in the session archive for query: '{}'",
                params.query
            ),
            budget_exhausted: false,
            emitted: Vec::new(),
            total_candidates,
        });
    }
    let selected_positions: FxHashMap<(usize, usize), usize> = chosen
        .iter()
        .map(|candidate| {
            (
                (candidate.file_pos, candidate.line_index),
                candidate.stream_index,
            )
        })
        .collect();
    let mut emitted = Vec::new();

    // Emit grouped by file in the active order, expanding context windows
    // around chosen lines; two-character markers (`>>`/`>t`/`>b`) explain why
    // each matched line was selected and two spaces mark context lines;
    // numbers are absolute archive-file line numbers usable as `read_file`
    // offsets.
    let mut out = String::new();
    // Counted only when an excerpt is really written below: the previous flow
    // counted every selected line and then truncated the rendered text, so the
    // footer could report lines that the caller never received.
    let mut shown_matches = 0usize;
    let mut shown_files = 0usize;
    // Excerpt rendering stops before the truncation notice and the footer would
    // no longer fit. The disclosure sentences are part of the footer's
    // mandatory prefix and are never trimmed, so their exact size is reserved
    // here; otherwise a full excerpt budget could leave the footer less room
    // than its prefix needs.
    let disclosure_bytes = disclosure_notes(disclosure).len();
    let render_budget = MAX_OUTPUT_CHARS.saturating_sub(FOOTER_RESERVE_CHARS + disclosure_bytes);
    let cursor_mode = params.cursor.is_some();
    let output_len = |s: &str| {
        if cursor_mode {
            // The footer and output assertion still require the raw byte budget.
            json_escaped_len(s).max(s.len())
        } else {
            s.len()
        }
    };
    let mut budget_exhausted = false;

    for (file_pos, file) in files.iter_mut().enumerate() {
        // Source-order sorting makes selection deduplication deterministic;
        // ranked rendering below follows the file's scored candidate order.
        let mut lis: Vec<usize> = chosen
            .iter()
            .filter(|c| c.file_pos == file_pos)
            .map(|c| c.line_index)
            .collect();
        lis.sort_unstable();
        lis.dedup();
        if lis.is_empty() {
            continue;
        }
        // One file's section is assembled in `chunk` and committed once its
        // lines are known to fit the excerpt budget, so the shown counts always
        // describe text that is really present in the answer.
        let mut chunk = String::new();
        let mut chunk_matches = 0usize;
        let mut chunk_emitted = Vec::new();
        let mut chunk_complete = true;

        // The scan retains hit metadata and interned normalized matching text.
        // Re-read only files selected for excerpts, loading one rendering body
        // at a time instead of retaining every full body in the scan results.
        let Some((content, version)) = read_archive_text_versioned(
            archive,
            Path::new(&file.scan.display_path),
            params.cursor.is_none(),
        ) else {
            if params.cursor.is_some() {
                return Err(STALE_CURSOR.into());
            }
            // A concurrent deletion or unsafe/unreadable path can invalidate the
            // scan. Keep an absolute-path pointer instead of fabricating an excerpt.
            chunk.push_str(&format!(
                "... [file unreadable during excerpt rendering: {}; use read_file for surrounding context] ...\n\n",
                &file.scan.display_path
            ));
            if output_len(&out) + output_len(&chunk) > render_budget {
                budget_exhausted = true;
                break;
            }
            out.push_str(&chunk);
            continue;
        };
        if params.cursor.is_some() && version != file.scan.version {
            return Err(STALE_CURSOR.into());
        }
        let content_lines: Vec<&str> = content.lines().collect();
        let n_lines = content_lines.len();
        if n_lines == 0 {
            // Empty between scan and render (concurrent truncation): nothing
            // to excerpt, and indexing below would panic. Keep the absolute
            // path so the pointer is directly usable with `read_file`.
            // The scan-time matches no longer exist: drop them from the
            // corpus total before reporting, or the footer would still claim
            // hidden matches for an empty file.
            file.total_matches = 0;
            file.duplicates_collapsed = 0;
            file.scan.hits.clear();
            file.scan.total_lines = 0;
            chunk.push_str(&format!(
                "... [file empty during excerpt rendering: {}; use read_file for surrounding context] ...\n\n",
                &file.scan.display_path
            ));
            if output_len(&out) + output_len(&chunk) > render_budget {
                budget_exhausted = true;
                break;
            }
            out.push_str(&chunk);
            continue;
        }

        if version != file.scan.version {
            // The file changed between scan and render: the scan-time hit
            // markers and counts describe content that is no longer there.
            // Re-scan the current content with the same patterns and recompute
            // the displayed lines; the old markers are never applied to the
            // new text.
            let (hits, _, total_lines) = compute_hits_for_source(&content, query, file.scan.source);
            file.duplicates_collapsed = 0;
            if hits.is_empty() {
                file.total_matches = 0;
                // No matches remain in the current content: presenting the
                // file as a hit source would lie, so note the change instead.
                // Keep the absolute path so the pointer is directly usable
                // with `read_file`.
                chunk.push_str(&format!(
                    "... [file changed during search: {}; its current content no longer matches; use read_file for the current text] ...\n\n",
                    &file.scan.display_path
                ));
                if output_len(&out) + output_len(&chunk) > render_budget {
                    budget_exhausted = true;
                    break;
                }
                out.push_str(&chunk);
                continue;
            }
            file.scan.hits = hits;
            file.scan.total_lines = total_lines;
            file.total_matches = file.scan.hits.len();
            let new_hit_lines: FxHashSet<usize> =
                file.scan.hits.iter().map(|h| h.line_index).collect();
            lis.retain(|li| new_hit_lines.contains(li));
            if lis.is_empty() {
                // The selected lines are gone, though the file still holds
                // other matches: present the change instead of stale excerpts.
                // Keep the absolute path so the pointer is directly usable
                // with `read_file`.
                chunk.push_str(&format!(
                    "... [file changed during search: {}; previously selected lines no longer match; use read_file for the current text] ...\n\n",
                    &file.scan.display_path
                ));
                if output_len(&out) + output_len(&chunk) > render_budget {
                    budget_exhausted = true;
                    break;
                }
                out.push_str(&chunk);
                continue;
            }
        }

        let hidden_here = file
            .total_matches
            .saturating_sub(file.duplicates_collapsed + lis.len());
        // The section header is written before any excerpt, so it is charged to
        // the same budget: a session-asset path long enough to fill the excerpt
        // budget on its own stops the rendering instead of pushing the answer
        // past it.
        let header = format!(
            "### {} match(es) in {}\n",
            lis.len(),
            &file.scan.display_path
        );
        if output_len(&out) + output_len(&header) > render_budget {
            budget_exhausted = true;
            break;
        }
        chunk.push_str(&header);

        let mut match_set: FxHashSet<usize> = lis.iter().copied().collect();
        let ranked_lines: Vec<usize> = file
            .scored
            .iter()
            .filter(|(line, _)| match_set.contains(line))
            .map(|(line, _)| *line)
            .collect();
        let mut rendered_lines: FxHashSet<usize> = FxHashSet::default();
        // The scan pass kept raw hits per file (scan.hits), so the gutter
        // marker can still classify why each selected line matched.
        // Hits are indexed by line for O(1) lookups: the previous linear scan
        // of `hits` ran once per rendered match line, and excerpt windowing
        // reuses the scan-time first-match offsets instead of re-running the
        // matchers over every pattern.
        let hit_by_line: FxHashMap<usize, &RawHit> = file
            .scan
            .hits
            .iter()
            .map(|hit| (hit.line_index, hit))
            .collect();
        'lines: for selected_line in ranked_lines {
            let start = selected_line.saturating_sub(context_lines);
            let end = (selected_line + context_lines)
                .min(file.scan.total_lines.saturating_sub(1))
                .min(n_lines.saturating_sub(1));
            for offset in 0..=end - start {
                let li = if params.options.order == SearchOrder::Recent {
                    end - offset
                } else {
                    start + offset
                };
                // Overlapping context never emits a selected hit before its
                // ranked turn. Equal-score groups therefore stay newest first
                // even when the file also contains stronger or weaker hits.
                if (li != selected_line && match_set.contains(&li)) || !rendered_lines.insert(li) {
                    continue;
                }
                let is_match = match_set.remove(&li);
                let line = content_lines[li];
                if params.options.kind == SearchKind::Evidence
                    && file.scan.source == ArchiveSource::History
                    && is_derived_history_line(line)
                {
                    continue;
                }
                let hit = if is_match {
                    hit_by_line.get(&li).copied()
                } else {
                    None
                };
                let marker = if is_match {
                    // `lis` always names lines present in `hits` (the re-scan
                    // path retains only those), so the fallback is unreachable.
                    hit.map(|hit| match_marker(patterns, &hit.matched))
                        .unwrap_or_else(|| match_marker(patterns, &[]))
                } else {
                    "  "
                };
                let window = render_line_window(line, hit.map(|hit| hit.first_match));
                let rendered = format!("{:>7}{} {}\n", li + 1, marker, window);
                if output_len(&out) + output_len(&chunk) + output_len(&rendered) > render_budget {
                    // Whole lines only: cutting the rendered text afterwards
                    // could remove the matching text while still counting the
                    // line as shown.
                    budget_exhausted = true;
                    chunk_complete = false;
                    break 'lines;
                }
                chunk.push_str(&rendered);
                if is_match {
                    chunk_matches += 1;
                    chunk_emitted.push(selected_positions[&(file_pos, li)]);
                }
            }
        }
        if chunk_complete && hidden_here > 0 {
            let hint = format!(
                "... [{} more matching line(s) in this file not shown; narrow the query, raise max_results, or use file_pattern/scope] ...\n",
                hidden_here
            );
            if output_len(&out) + output_len(&chunk) + output_len(&hint) <= render_budget {
                chunk.push_str(&hint);
            }
        }
        chunk.push('\n');
        out.push_str(&chunk);
        emitted.extend(chunk_emitted);
        if chunk_matches > 0 {
            shown_files += 1;
            shown_matches += chunk_matches;
        }
        if !chunk_complete {
            break;
        }
    }

    // Rendering above stopped at a whole-line boundary, so nothing is cut
    // mid-line or mid-codepoint here; the notice replaces the excerpts that the
    // budget could not hold instead of retroactively dropping counted text.
    if budget_exhausted {
        out.push_str(&format!(
            "output truncated at character limit; {} selected lines not written.\n",
            chosen.len().saturating_sub(shown_matches)
        ));
    }
    let footer_budget =
        MAX_OUTPUT_CHARS.saturating_sub(out.len() + MARKER_LEGEND.len() + CONTEXT_DROP_NOTE.len());
    out.push_str(&search_footer_with_budget(
        files,
        params,
        shown_matches,
        shown_files,
        files_seen,
        disclosure,
        archive.path(),
        budget_exhausted,
        footer_budget,
    ));
    out.push_str(MARKER_LEGEND);
    debug_assert!(
        out.len() <= MAX_OUTPUT_CHARS,
        "the excerpt budget must leave room for the notice and the footer"
    );
    Ok(RenderedSearch {
        output: out,
        budget_exhausted,
        emitted,
        total_candidates,
    })
}

/// Renders the selected excerpts, dropping context lines and retrying once
/// when they crowd matches out of the output budget.
///
/// A wide `max_results` with context lines can fill the whole budget with a
/// few files while other matches go unwritten; the retry shows bare matches
/// instead, which strictly helps recovery (surrounding lines stay one
/// `read_file` away), and says so in a trailing note.
fn render_selection(
    mut files: Vec<ScoredFile>,
    params: &OverflowSearchParams<'_>,
    query: &CompiledQuery,
    files_seen: usize,
    disclosure: SearchDisclosure,
    archive: &archive_files::ArchiveRoot,
) -> Result<RenderedSearch, String> {
    let rendered = render_with_context(
        &mut files,
        params,
        query,
        files_seen,
        disclosure,
        archive,
        params.context_lines,
    )?;
    if !rendered.budget_exhausted || params.context_lines == 0 {
        return Ok(rendered);
    }
    let mut bare = render_with_context(
        &mut files, params, query, files_seen, disclosure, archive, 0,
    )?;
    bare.output.push_str(CONTEXT_DROP_NOTE);
    Ok(bare)
}

/// Truncation note of the `view='files'` map, naming how many matching files
/// the budget left out and the two controls that shrink the listing.
fn map_truncation_note(unlisted: usize) -> String {
    format!(
        "... {unlisted} more matching file(s) not listed; narrow with file_pattern or scope ...\n"
    )
}

/// One `view='files'` entry: the absolute path, the raw match count, and the
/// highest-ranked matching lines as 1-based `read_file` offsets.
///
/// Line numbers come from the ranked candidates, which exclude lines collapsed
/// as duplicates of a higher-priority root, so a file can list fewer lines than
/// its count says; the surplus is named rather than left to inference. The
/// selected lines are printed in ascending file order, not rank order: a map
/// is read to open the file, and rank order would also flip the listing
/// between `order=relevance` and `order=recent`. When every line collapsed
/// there is no ranked line to point at, and the entry says so instead of
/// inventing an offset.
fn file_map_entry(file: &ScoredFile) -> String {
    let mut entry = format!("{}={}", file.scan.display_path, file.total_matches);
    if file.scored.is_empty() {
        entry.push_str(" (duplicate lines; identical text is listed under another file)");
        return entry;
    }
    let mut lines: Vec<usize> = file
        .scored
        .iter()
        .take(MAX_MAP_LINES_PER_FILE)
        .map(|(line, _)| line + 1)
        .collect();
    lines.sort_unstable();
    let lines: Vec<String> = lines.iter().map(usize::to_string).collect();
    entry.push_str(" lines ");
    entry.push_str(&lines.join(", "));
    let unlisted = file.total_matches.saturating_sub(lines.len());
    if unlisted > 0 {
        entry.push_str(&format!(" (+{unlisted} more)"));
    }
    entry
}

/// Query text the file-map footer echoes: cut at a character boundary to at
/// most `MAX_MAP_QUERY_CHARS` characters and `MAX_MAP_QUERY_BYTES` bytes, with
/// whether anything was cut.
fn map_query_echo(query: &str) -> (&str, bool) {
    let mut end = 0;
    let mut chars = 0;
    for (i, ch) in query.char_indices() {
        if chars == MAX_MAP_QUERY_CHARS || i + ch.len_utf8() > MAX_MAP_QUERY_BYTES {
            break;
        }
        chars += 1;
        end = i + ch.len_utf8();
    }
    (&query[..end], end < query.len())
}

/// Footer of the `view='files'` map. The excerpt footer's "showed N ... hidden"
/// wording describes lines, not files, so the map carries its own accounting:
/// the query and active controls, how many of the matching files were listed,
/// the matching line total, the scan count, every disclosure sentence, and the
/// `read_file` hint. The 1-based offset is stated because the map has no
/// gutter to demonstrate it.
fn file_map_footer(
    params: &OverflowSearchParams<'_>,
    listed: usize,
    matching_files: usize,
    total_lines: usize,
    collapsed: usize,
    files_seen: usize,
    disclosure: SearchDisclosure,
) -> String {
    let (query, cut) = map_query_echo(params.query);
    let elided = if cut { "…" } else { "" };
    let mut footer = format!(
        "[archive search] view=files query='{query}{elided}' order={} match={} kind={} scope={}; {listed}/{matching_files} matching file(s) listed, {total_lines} matching line(s); files scanned {files_seen}. ",
        params.options.order.as_str(),
        params.options.match_mode.as_str(),
        params.options.kind.as_str(),
        params.scope.as_str(),
    );
    if collapsed > 0 {
        footer.push_str(&format!("{collapsed} duplicate line(s) collapsed. "));
    }
    footer.push_str("Line numbers are 1-based read_file offsets. ");
    footer.push_str(&disclosure_notes(disclosure));
    footer.push_str(SURROUNDING_CONTEXT_HINT);
    footer
}

/// Renders the `view='files'` map: one line per matching file in the shared
/// file order, then the map footer. No excerpts, gutter markers, or marker
/// legend — the map answers "which files hold matches, and where", and the
/// caller opens the listed paths with `read_file` for text. `max_results` and
/// `context_lines` play no part: every matching file is a candidate.
///
/// The body is capped at `MAX_OUTPUT_CHARS - FOOTER_RESERVE_CHARS` less the
/// disclosure sentences the footer must carry in full. When the next entry no
/// longer fits, the listing stops at a whole entry and a note names how many
/// matching files were left out; room for that note is reserved with every
/// entry that is written, so it can never push the body past its budget.
fn render_file_map(
    mut files: Vec<ScoredFile>,
    params: &OverflowSearchParams<'_>,
    files_seen: usize,
    disclosure: SearchDisclosure,
) -> String {
    sort_files_by_order(&mut files, params.options.order);
    let matching_files = files.iter().filter(|file| file.total_matches > 0).count();
    let total_lines: usize = files.iter().map(|file| file.total_matches).sum();
    let collapsed: usize = files.iter().map(|file| file.duplicates_collapsed).sum();
    let budget =
        MAX_OUTPUT_CHARS.saturating_sub(FOOTER_RESERVE_CHARS + disclosure_notes(disclosure).len());
    let mut out = String::new();
    let mut listed = 0usize;
    for file in files.iter().filter(|file| file.total_matches > 0) {
        let entry = format!("{}\n", file_map_entry(file));
        let unlisted_after = matching_files - listed - 1;
        let note_reserve = if unlisted_after > 0 {
            map_truncation_note(unlisted_after).len()
        } else {
            0
        };
        if out.len() + entry.len() + note_reserve > budget {
            break;
        }
        out.push_str(&entry);
        listed += 1;
    }
    let unlisted = matching_files - listed;
    if unlisted > 0 {
        out.push_str(&map_truncation_note(unlisted));
    }
    out.push_str(&file_map_footer(
        params,
        listed,
        matching_files,
        total_lines,
        collapsed,
        files_seen,
        disclosure,
    ));
    debug_assert!(
        out.len() <= MAX_OUTPUT_CHARS,
        "the file map must fit the output limit"
    );
    out
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "search_overflow",
        description: "",
        execute: execute_search_overflow,
    }
});

inventory::submit!(ToolParallelPolicyRegistration {
    name: "search_overflow",
    policy: ToolParallelPolicy::ReadOnly,
});

inventory::submit!(ToolRetryPolicyRegistration {
    name: "search_overflow",
    policy: ToolRetryPolicy::RetrySafe,
});

// search_overflow results are localization pointers for recalled compressed
// content: reproducing them costs another full search, so lossy compression is
// forbidden and they spill verbatim with a pointer stub. Pruning stale results
// remains allowed (same policy as read_file). Hits themselves are never trimmed
// inline; the whole result spills to disk with a pointer only when the context
// budget forces it.
inventory::submit!(ToolHistoryPolicyRegistration {
    name: "search_overflow",
    policy: ToolHistoryPolicy {
        lossy_compress: ToolLossyCompressPolicy::Never,
        prune: ToolPrunePolicy::Allow,
        counts_toward_precision_inline_budget: true,
    },
});

#[cfg(test)]
mod canonical_history_tests {
    use super::*;
    use crate::ai::types::{FunctionCall, ToolCall};

    fn stored(
        message_id: i64,
        role: &str,
        content: &str,
        reasoning: Option<&str>,
    ) -> StoredMessage {
        StoredMessage {
            message: Message {
                role: role.to_string(),
                content: Value::String(content.to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: reasoning.map(str::to_string),
            },
            message_id,
            created_at: Some(1_700_000_000 + message_id),
        }
    }

    fn records(output: &str) -> Vec<Value> {
        output
            .lines()
            .filter_map(|line| line.strip_prefix("record: "))
            .map(|json| serde_json::from_str(json).expect("quoted record is valid JSON"))
            .collect()
    }

    #[test]
    fn canonical_sqlite_browse_and_index_only_decode_selected_rows() {
        let temp = std::env::temp_dir().join(format!("canonical-browse-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp).unwrap();
        let path = temp.join("history.sqlite");
        crate::ai::history::append_history_messages(
            &path,
            &[
                Message::text("assistant", "unrelated"),
                Message::text("assistant", "removed"),
                Message::text("user", "first kept question"),
                Message::text("assistant", "second reply"),
                Message::text("user", "latest question"),
            ],
        )
        .unwrap();
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch(
            "
            DELETE FROM messages WHERE id = 2;
            UPDATE messages SET tool_calls = 'malformed tool calls' WHERE id = 1;
        ",
        )
        .unwrap();
        drop(conn);

        let message = records(
            &read_canonical_search(&path, "session", &json!({"canonical_index": 1})).unwrap(),
        );
        assert_eq!(message[0]["message_id"], 3);
        assert_eq!(message[0]["body"], "first kept question");

        let page = records(
            &read_canonical_search(&path, "session", &json!({"role": "user", "limit": 2})).unwrap(),
        );
        assert_eq!(
            page.iter()
                .map(|row| row["canonical_index"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [1, 3]
        );
        assert_eq!(page[1]["body_preview"], "latest question");
        std::fs::remove_dir_all(temp).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn canonical_sqlite_ranked_pages_reuse_the_snapshot_after_append() {
        let temp = std::env::temp_dir().join(format!("canonical-ranked-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp).unwrap();
        let path = temp.join("history.sqlite");
        crate::ai::history::append_history_messages(
            &path,
            &[
                Message::text("user", "needle first"),
                Message::text("assistant", "needle second"),
            ],
        )
        .unwrap();
        let first = read_canonical_search(
            &path,
            "session",
            &json!({
                "query": "needle", "order": "recent", "max_results": 1
            }),
        )
        .unwrap();
        assert_eq!(records(&first)[0]["canonical_index"], 1);
        assert_eq!(next_match_offset(&first), Some(1));

        crate::ai::history::append_history_messages(
            &path,
            &[Message::text("tool", "needle in newly appended evidence")],
        )
        .unwrap();
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch("UPDATE messages SET tool_calls = 'malformed tool calls' WHERE id = 3;")
            .unwrap();
        drop(conn);
        let next = read_canonical_search(
            &path,
            "session",
            &json!({
                "query": "needle", "order": "recent", "max_results": 1, "match_offset": 1
            }),
        )
        .unwrap();
        assert_eq!(records(&next)[0]["canonical_index"], 0);
        assert_eq!(next_match_offset(&next), None);
        assert!(next.contains("canonical_total=3"));
        assert!(next.contains("total_matches=2"));
        crate::ai::history::replace_history_messages(
            &path,
            &[Message::text("user", "needle after rewind")],
        )
        .unwrap();
        let stale = read_canonical_search(
            &path,
            "session",
            &json!({
                "query": "needle", "order": "recent", "max_results": 1, "match_offset": 1
            }),
        )
        .unwrap_err();
        assert!(stale.contains("restart without match_offset"));
        std::fs::remove_dir_all(temp).unwrap();
    }

    fn next_match_offset(output: &str) -> Option<usize> {
        let value = output
            .lines()
            .last()
            .unwrap()
            .split_whitespace()
            .find_map(|field| field.strip_prefix("next_match_offset="))
            .expect("search footer must report ranked-result continuation");
        (value != "none").then(|| value.parse().expect("numeric match offset"))
    }

    fn collect_search_pages(messages: &[StoredMessage], args: &Value) -> Vec<usize> {
        let mut args = args.clone();
        let mut offset = args["match_offset"].as_u64().unwrap_or(0) as usize;
        let mut indices = Vec::new();
        for _ in 0..=messages.len() {
            args["match_offset"] = json!(offset);
            let output = render_canonical_search(messages, "session-A", &args).unwrap();
            assert!(output.len() <= MAX_OUTPUT_CHARS, "{} bytes", output.len());
            let page = records(&output);
            let next = next_match_offset(&output);
            indices.extend(
                page.iter()
                    .map(|record| record["canonical_index"].as_u64().unwrap() as usize),
            );
            match next {
                Some(next) => {
                    assert!(
                        !page.is_empty(),
                        "continuation must make progress: {output}"
                    );
                    assert_eq!(next, offset + page.len(), "{output}");
                    offset = next;
                }
                None => return indices,
            }
        }
        panic!("ranked-result pagination did not terminate");
    }

    #[test]
    fn canonical_index_pages_body_and_reasoning_without_silent_truncation() {
        let messages = vec![
            stored(10, "user", "historical question", None),
            stored(
                11,
                "assistant",
                "0123456789ABCDEF",
                Some("private reasoning text"),
            ),
        ];
        let out = render_canonical_search(
            &messages,
            "session-A",
            &json!({
                "scope": "canonical",
                "canonical_index": 1,
                "content_offset": 0,
                "content_limit": 6,
            }),
        )
        .unwrap();
        assert!(out.contains("mode=message"), "{out}");
        let got = records(&out);
        assert_eq!(got.len(), 1);
        let record = &got[0];
        assert_eq!(record["canonical_index"], 1);
        assert_eq!(record["message_id"], 11);
        assert_eq!(record["role"], "assistant");
        assert_eq!(record["body"], "012345");
        assert_eq!(record["body_chars"], 16);
        assert_eq!(record["next_body_offset"], 6);
        assert_eq!(record["reasoning"], "privat");
        assert!(record["reasoning_returned_chars"].as_u64().unwrap() < 19);
        assert!(record.get("next_reasoning_offset").is_some());

        let rest = render_canonical_search(
            &messages,
            "session-A",
            &json!({
                "scope": "canonical",
                "canonical_index": 1,
                "content_offset": 6,
                "content_limit": 100,
            }),
        )
        .unwrap();
        let got_rest = records(&rest);
        let record_rest = &got_rest[0];
        assert_eq!(record_rest["body"], "6789ABCDEF");
        assert!(record_rest.get("next_body_offset").is_none());
        assert_eq!(record_rest["reasoning"], "private reasoning text");
        assert!(record_rest.get("next_reasoning_offset").is_none());

        let reasoning_rest = render_canonical_search(
            &messages,
            "session-A",
            &json!({
                "scope": "canonical",
                "canonical_index": 1,
                "content_limit": 6,
                "reasoning_offset": 6,
                "reasoning_limit": 100,
            }),
        )
        .unwrap();
        let got_reasoning = records(&reasoning_rest);
        assert_eq!(got_reasoning[0]["reasoning"], "e reasoning text");
        assert!(got_reasoning[0].get("next_reasoning_offset").is_none());

        let mut runtime_metadata = messages.clone();
        runtime_metadata[1].message.reasoning_content =
            Some("runtime-origin:request-reminder:v1:<system-reminder>x".to_string());
        let out = render_canonical_search(
            &runtime_metadata,
            "session-A",
            &json!({"scope": "canonical", "canonical_index": 1}),
        )
        .unwrap();
        let got = records(&out);
        assert!(got[0].get("reasoning").is_none());
        assert_eq!(got[0]["reasoning_chars"], 0);
    }

    #[test]
    fn canonical_index_round_trips_multibyte_windows_within_output_budget() {
        let body = "🦀🧪🌱<\n".repeat(820);
        let reasoning = "🔎🍵🌙\u{1f}\\".repeat(820);
        let mut message = stored(1, "assistant", &body, Some(&reasoning));
        let calls = vec![ToolCall {
            id: "call-1".to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: "write_file".to_string(),
                arguments: json!({"input": "🌍🦉".repeat(2050)}).to_string(),
            },
        }];
        let serialized_calls = serde_json::to_string(&calls).unwrap();
        message.message.tool_calls = Some(calls);
        let mut fields = [
            ("body", "content_offset", body, String::new()),
            ("reasoning", "reasoning_offset", reasoning, String::new()),
            (
                "tool_calls",
                "tool_calls_offset",
                serialized_calls,
                String::new(),
            ),
        ];
        let messages = [message];
        let mut args = json!({"scope": "canonical", "canonical_index": 0});
        for page in 0..8 {
            let out = render_canonical_search(&messages, "session-A", &args).unwrap();
            let records = records(&out);
            assert_eq!(records.len(), 1);
            assert!(out.len() <= MAX_OUTPUT_CHARS, "{} bytes", out.len());
            assert!(out.ends_with("total_messages=1\n"));
            let record = &records[0];
            let mut has_more = false;
            for (key, parameter, expected, collected) in &mut fields {
                let window = record[*key].as_str().unwrap();
                let offset = args[*parameter].as_u64().unwrap_or(0);
                let returned = window.chars().count() as u64;
                let total = expected.chars().count() as u64;
                let end = offset + returned;
                let next = record[format!("next_{key}_offset").as_str()].as_u64();
                assert_eq!(record[format!("{key}_offset").as_str()], offset);
                assert_eq!(record[format!("{key}_returned_chars").as_str()], returned);
                assert!(offset == total || returned > 0);
                assert!(end <= total);
                assert_eq!(next, (end < total).then_some(end));
                if page == 0 {
                    assert!(next.is_some(), "first page has no continuation for {key}");
                }
                args[*parameter] = json!(next.unwrap_or(total));
                collected.push_str(window);
                has_more |= next.is_some();
            }
            if !has_more {
                break;
            }
        }
        for (_, _, expected, collected) in fields {
            assert_eq!(expected, collected);
        }
    }

    #[test]
    fn canonical_browse_supports_role_filter_and_forward_paging() {
        let messages = vec![
            stored(1, "user", "u0", None),
            stored(2, "assistant", "a0", None),
            stored(3, "user", "u1", None),
            stored(4, "tool", "t0", None),
            stored(5, "user", "u2", None),
        ];
        let latest = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "limit": 2, "role": "user"}),
        )
        .unwrap();
        let got = records(&latest);
        let indices: Vec<u64> = got
            .iter()
            .map(|record| record["canonical_index"].as_u64().unwrap())
            .collect();
        assert_eq!(indices, vec![2, 4]);
        assert!(latest.contains("next_from=none"), "{latest}");

        let first = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "from": 0, "limit": 1, "role": "user"}),
        )
        .unwrap();
        let got_first = records(&first);
        assert_eq!(got_first.len(), 1);
        assert_eq!(got_first[0]["canonical_index"], 0);
        assert_eq!(got_first[0]["body_preview"], "u0");
        assert!(first.contains("next_from=1"), "{first}");

        let err = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "from": 99}),
        )
        .unwrap_err();
        assert!(err.contains("out of range"), "{err}");
    }

    #[test]
    fn canonical_search_matches_content_tool_calls_and_reasoning() {
        let mut tool_call = stored(2, "assistant", "", Some("gamma analysis"));
        tool_call.message.tool_calls = Some(vec![ToolCall {
            id: "call-1".to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: "write_file".to_string(),
                arguments: "{\"path\":\"alpha.txt\"}".to_string(),
            },
        }]);
        let messages = vec![
            stored(1, "user", "alpha beta", None),
            tool_call,
            stored(3, "tool", "unrelated result", None),
            stored(4, "user", "gamma report", None),
        ];
        let alpha = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "alpha"}),
        )
        .unwrap();
        let got_alpha = records(&alpha);
        assert_eq!(got_alpha.len(), 2, "{alpha}");
        assert!(
            got_alpha
                .iter()
                .any(|record| record["canonical_index"] == 1)
        );
        assert!(
            got_alpha
                .iter()
                .any(|record| record["canonical_index"] == 0)
        );
        assert!(
            got_alpha
                .iter()
                .all(|record| record["match_fields"] == "content")
        );

        let gamma = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "gamma"}),
        )
        .unwrap();
        let got_gamma = records(&gamma);
        assert_eq!(got_gamma.len(), 2, "{gamma}");
        let reasoning_hit = got_gamma
            .iter()
            .find(|record| record["canonical_index"] == 1)
            .expect("reasoning hit");
        assert_eq!(reasoning_hit["match_fields"], "reasoning");
        assert!(
            reasoning_hit["match_preview"]
                .as_str()
                .unwrap()
                .contains("gamma")
        );
        let content_hit = got_gamma
            .iter()
            .find(|record| record["canonical_index"] == 3)
            .expect("content hit");
        assert_eq!(content_hit["match_fields"], "content");

        let regex = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "g[a-z]+a", "is_regex": true}),
        )
        .unwrap();
        assert_eq!(records(&regex).len(), 2, "{regex}");

        let all = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "alpha beta", "match": "all"}),
        )
        .unwrap();
        assert_eq!(records(&all).len(), 1, "{all}");

        let phrase = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "alpha beta", "match": "phrase"}),
        )
        .unwrap();
        assert_eq!(records(&phrase).len(), 1, "{phrase}");

        let filtered = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "alpha", "role": "user"}),
        )
        .unwrap();
        let got_filtered = records(&filtered);
        assert_eq!(got_filtered.len(), 1);
        assert_eq!(got_filtered[0]["canonical_index"], 0);

        let from_2 = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "alpha", "from": 1}),
        )
        .unwrap();
        let got_from_2 = records(&from_2);
        assert_eq!(got_from_2.len(), 1);
        assert_eq!(got_from_2[0]["canonical_index"], 1);

        let err = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "x", "match": "phrase", "is_regex": true}),
        )
        .unwrap_err();
        assert!(
            err.contains("match='phrase' requires is_regex=false"),
            "{err}"
        );

        let conflict = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "canonical_index": 0, "query": "alpha"}),
        )
        .unwrap_err();
        assert!(conflict.contains("cannot be combined"), "{conflict}");
    }

    #[test]
    fn canonical_search_pages_all_ranked_matches() {
        let messages: Vec<_> = (0..40)
            .map(|id| stored(id, "assistant", "needle", None))
            .collect();
        for order in ["recent", "relevance"] {
            let args = json!({
                "scope": "canonical",
                "query": "needle",
                "order": order,
                "max_results": 30,
            });
            let first = render_canonical_search(&messages, "session-A", &args).unwrap();
            let first_indices: Vec<_> = records(&first)
                .iter()
                .map(|record| record["canonical_index"].as_u64().unwrap() as usize)
                .collect();
            assert_eq!(first_indices, (10..40).rev().collect::<Vec<_>>(), "{order}");
            assert_eq!(next_match_offset(&first), Some(30), "{first}");
            assert!(first.contains("output_truncated=false"), "{first}");
            assert_eq!(
                collect_search_pages(&messages, &args),
                (0..40).rev().collect::<Vec<_>>(),
                "{order} must emit every match exactly once"
            );
        }
    }

    #[test]
    fn canonical_search_pages_ranked_matches_with_filters() {
        let messages = vec![
            stored(0, "assistant", &"needle ".repeat(9), None),
            stored(1, "assistant", "needle needle", None),
            stored(2, "user", &"needle ".repeat(9), None),
            stored(3, "assistant", "needle", Some("needle needle")),
            stored(4, "assistant", "needle", None),
            stored(5, "assistant", "needle needle", None),
            stored(6, "assistant", "unrelated", Some("needle")),
        ];
        for (order, expected) in [
            ("relevance", vec![3, 5, 1, 4, 6]),
            ("recent", vec![6, 5, 4, 3, 1]),
        ] {
            assert_eq!(
                collect_search_pages(
                    &messages,
                    &json!({
                        "scope": "canonical",
                        "query": "needle",
                        "order": order,
                        "from": 1,
                        "role": "assistant",
                        "max_results": 2,
                    }),
                ),
                expected,
                "{order} must retain scan/role filters, score order and index tie-breaking"
            );
        }
    }

    #[test]
    fn canonical_search_validates_match_offsets_and_exhaustion() {
        let messages = vec![
            stored(0, "user", "needle", None),
            stored(1, "assistant", "needle", None),
        ];
        let exhausted = render_canonical_search(
            &messages,
            "session-A",
            &json!({"query": "needle", "match_offset": 2}),
        )
        .unwrap();
        assert!(records(&exhausted).is_empty(), "{exhausted}");
        assert_eq!(next_match_offset(&exhausted), None, "{exhausted}");
        for offset in [json!(-1), json!("1"), json!(1.5), json!(3)] {
            let error = render_canonical_search(
                &messages,
                "session-A",
                &json!({"query": "needle", "match_offset": offset}),
            )
            .unwrap_err();
            assert!(error.contains("'match_offset'"), "{error}");
        }
        for args in [
            json!({"match_offset": 0}),
            json!({"canonical_index": 0, "match_offset": 0}),
        ] {
            let error = render_canonical_search(&messages, "session-A", &args).unwrap_err();
            assert!(error.contains("'match_offset' requires query"), "{error}");
        }
        for scope in ["all", "history", "tool_outputs"] {
            let error = execute_search_overflow(&json!({
                "scope": scope,
                "query": "needle",
                "match_offset": 0,
            }))
            .unwrap_err();
            assert!(error.contains("requires scope='canonical'"), "{error}");
        }
        for history in [&messages[..], &[][..]] {
            let empty = render_canonical_search(
                history,
                "session-A",
                &json!({"query": "absent", "match_offset": 0}),
            )
            .unwrap();
            assert!(records(&empty).is_empty(), "{empty}");
            assert_eq!(next_match_offset(&empty), None, "{empty}");
        }
    }

    #[test]
    fn canonical_search_metadata_declares_ranked_match_paging() {
        let metadata: Value =
            serde_json::from_str(include_str!("../tool_descriptions/search_overflow.json"))
                .unwrap();
        let properties = &metadata["parameters"]["properties"];
        assert_eq!(properties["match_offset"]["type"], "integer");
        assert_eq!(properties["match_offset"]["minimum"], 0);
        for text in [
            metadata["first_use_guidance"].as_str().unwrap(),
            properties["match_offset"]["description"].as_str().unwrap(),
            properties["from"]["description"].as_str().unwrap(),
        ] {
            assert!(text.contains("next_match_offset"), "{text}");
        }
        assert!(
            properties["from"]["description"]
                .as_str()
                .unwrap()
                .contains("next_from")
        );
    }

    #[test]
    fn canonical_records_bound_and_page_large_tool_calls() {
        let payload = format!("{}{}", "😀".repeat(4_000), "x".repeat(56_000));
        let big_arguments = json!({"input": payload}).to_string();
        let make_message = |message_id: i64| {
            let mut message = stored(message_id, "assistant", "", None);
            message.message.tool_calls = Some(vec![ToolCall {
                id: format!("call-{message_id}"),
                tool_type: "function".to_string(),
                function: FunctionCall {
                    name: "apply_patch".to_string(),
                    arguments: big_arguments.clone(),
                },
            }]);
            message
        };
        let messages: Vec<StoredMessage> = (0..30).map(|i| make_message(i)).collect();

        // Browse and search results carry bounded previews, never full tool_calls.
        let browse = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "from": 0, "limit": 30}),
        )
        .unwrap();
        assert!(browse.len() <= MAX_OUTPUT_CHARS, "{} bytes", browse.len());
        let browse_records = records(&browse);
        let next_from = browse_records.len();
        assert!(next_from > 0 && next_from < messages.len());
        assert!(browse.ends_with(&format!("next_from={next_from} output_truncated=true\n")));
        for (index, record) in browse_records.iter().enumerate() {
            assert_eq!(record["canonical_index"], index);
            assert_eq!(record["tool_calls_count"], 1);
            assert!(record["tool_calls_chars"].as_u64().unwrap() > 60_000);
            assert_eq!(record["tool_calls_truncated"], true);
            assert!(record.get("tool_calls").is_none(), "{}", record);
            assert!(
                record["tool_calls_preview"]
                    .as_str()
                    .unwrap()
                    .chars()
                    .count()
                    <= CANONICAL_PREVIEW_CHARS
            );
        }
        let next_page = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "from": next_from, "limit": 1}),
        )
        .unwrap();
        assert_eq!(records(&next_page)[0]["canonical_index"], next_from);

        let searched = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "apply_patch", "max_results": 30}),
        )
        .unwrap();
        assert!(
            searched.len() <= MAX_OUTPUT_CHARS,
            "{} bytes",
            searched.len()
        );
        let search_shown = records(&searched).len();
        assert!(search_shown > 0 && search_shown < messages.len());
        assert!(searched.contains("output_truncated=true"));
        assert_eq!(
            next_match_offset(&searched),
            Some(search_shown),
            "{searched}"
        );
        let mut search_indices: Vec<_> = records(&searched)
            .iter()
            .map(|record| record["canonical_index"].as_u64().unwrap() as usize)
            .collect();
        search_indices.extend(collect_search_pages(
            &messages,
            &json!({
                "scope": "canonical",
                "query": "apply_patch",
                "max_results": 30,
                "match_offset": search_shown,
            }),
        ));
        assert_eq!(search_indices, (0..30).rev().collect::<Vec<_>>());

        // Direct canonical_index reads page serialized tool_calls with explicit offsets.
        let direct = render_canonical_search(
            &messages,
            "session-A",
            &json!({
                "scope": "canonical",
                "canonical_index": 0,
                "content_limit": 1,
                "tool_calls_limit": 4000,
            }),
        )
        .unwrap();
        assert!(direct.len() <= MAX_OUTPUT_CHARS, "{} bytes", direct.len());
        let first = &records(&direct)[0];
        assert_eq!(first["tool_calls_returned_chars"], 4000);
        let next = first["next_tool_calls_offset"].as_u64().unwrap();
        assert_eq!(next, 4000);

        let direct_rest = render_canonical_search(
            &messages,
            "session-A",
            &json!({
                "scope": "canonical",
                "canonical_index": 0,
                "content_limit": 1,
                "tool_calls_offset": next,
                "tool_calls_limit": 50,
            }),
        )
        .unwrap();
        let second = &records(&direct_rest)[0];
        assert_eq!(second["tool_calls_offset"], next);
        assert_eq!(second["tool_calls_returned_chars"], 50);
        assert_eq!(second["next_tool_calls_offset"], next + 50);
    }

    #[test]
    fn canonical_page_bounds_labels_without_changing_filters() {
        let role = "<".repeat(MAX_OUTPUT_CHARS);
        let mut message = stored(1, &role, "needle", None);
        message.message.tool_call_id = Some("🌱".repeat(MAX_OUTPUT_CHARS));
        let messages = [message, stored(2, &format!("{role}other"), "needle", None)];

        let browse = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "role": role}),
        )
        .unwrap();
        assert!(browse.len() <= MAX_OUTPUT_CHARS);
        assert!(browse.lines().any(|line| {
            line.starts_with("mode=browse") && line.ends_with("role_truncated=true")
        }));
        let browsed = records(&browse);
        assert_eq!(browsed.len(), 1);
        assert_eq!(browsed[0]["canonical_index"], 0);
        assert_eq!(browsed[0]["role_truncated"], true);
        assert_eq!(browsed[0]["tool_call_id_truncated"], true);

        let query = format!("{}needle", " ".repeat(MAX_OUTPUT_CHARS));
        let search = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "role": role, "query": query}),
        )
        .unwrap();
        assert!(search.len() <= MAX_OUTPUT_CHARS);
        assert!(search.contains("query_truncated=true"));
        let hits = records(&search);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0]["canonical_index"], 0);
        assert!(
            hits[0]["match_preview"]
                .as_str()
                .unwrap()
                .starts_with("needle\n")
        );
    }

    #[test]
    fn canonical_reasoning_decodes_plaintext_replay_and_hides_encrypted_state() {
        use crate::ai::history::compress::{
            PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX, encode_route_bound_reasoning,
        };

        let plaintext_marker = encode_route_bound_reasoning(
            "source-model",
            "source-route",
            true,
            "readable historical chain",
        );
        let encrypted_marker = format!(
            "{PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX}{}",
            json!({
                "model": "source-model",
                "route": "source-route",
                "items": [{
                    "type": "reasoning",
                    "encrypted_content": "cipher-secret"
                }]
            })
        );
        let messages = vec![
            stored(1, "assistant", "first body", Some(&plaintext_marker)),
            stored(2, "assistant", "second body", Some(&encrypted_marker)),
        ];

        let searched = render_canonical_search(
            &messages,
            "session-A",
            &json!({"scope": "canonical", "query": "readable historical chain"}),
        )
        .unwrap();
        let hits = records(&searched);
        assert_eq!(hits.len(), 1, "{searched}");
        assert_eq!(hits[0]["canonical_index"], 0);
        assert_eq!(hits[0]["match_fields"], "reasoning");
        assert_eq!(hits[0]["reasoning_preview"], "readable historical chain");
        assert!(!searched.contains("source-route"));

        for query in ["source-route", "cipher-secret", "encrypted_content"] {
            let hidden = render_canonical_search(
                &messages,
                "session-A",
                &json!({"scope": "canonical", "query": query}),
            )
            .unwrap();
            assert!(records(&hidden).is_empty(), "{query}: {hidden}");
        }

        let hidden_body = render_canonical_search(
            &messages,
            "session-A",
            &json!({
                "scope": "canonical",
                "canonical_index": 1,
                "content_limit": 100,
            }),
        )
        .unwrap();
        let hidden_record = &records(&hidden_body)[0];
        assert!(hidden_record.get("reasoning").is_none());
        assert_eq!(hidden_record["reasoning_state"], "encrypted_replay_hidden");
        assert!(!hidden_body.contains("cipher-secret"));
        assert!(!hidden_body.contains(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX));
    }

    #[test]
    fn canonical_history_path_uses_active_driver_context_session_history_file() {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        use crate::ai::mcp::McpClient;
        use std::sync::{Arc, Mutex};

        let mut app = crate::ai::middleware::test_util::test_app();
        app.session_id = "parent-session".to_string();
        let child_history = std::env::temp_dir().join(format!(
            "subagent_canonical_history_{}_{}.sqlite",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        app.session_history_file = child_history.clone();
        let context = DriverContext::new(
            app,
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );

        DRIVER_CTX.sync_scope(context, || {
            let (path, session_id) = current_canonical_history().unwrap();
            assert_eq!(path, child_history);
            assert_eq!(session_id, "parent-session");
        });
    }
}

mod search_overflow_tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn make_temp_dir() -> PathBuf {
        // Must be unique: create_dir_all is idempotent, so colliding parallel
        // tests would silently share one directory and race on cleanup.
        let dir = std::env::temp_dir().join(format!(
            "search_overflow_test_{}_{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Unix change time of `path` as the `(seconds, nanoseconds)` pair the
    /// cache version is keyed on.
    #[cfg(unix)]
    fn ctime_of(path: &Path) -> (i64, i64) {
        use std::os::unix::fs::MetadataExt;
        let metadata = fs::symlink_metadata(path).unwrap();
        (metadata.ctime(), metadata.ctime_nsec() as i64)
    }

    /// Rewrites `path` in place with `body` while restoring `mtime`, repeating
    /// until the kernel reports a change time distinct from `before`. Linux
    /// stamps inode times from a jiffy-granular coarse clock, so a rewrite that
    /// lands in the same tick as the previous metadata change keeps an
    /// identical ctime; no stat-visible field can then distinguish the two
    /// versions, and the cache's version check is only meaningful once the
    /// clock has moved past `before`.
    #[cfg(unix)]
    fn rewrite_in_place_with_mtime(
        path: &Path,
        body: &str,
        mtime: std::time::SystemTime,
        before: (i64, i64),
    ) {
        for _ in 0..500 {
            std::thread::sleep(std::time::Duration::from_millis(1));
            fs::write(path, body).unwrap();
            fs::File::open(path)
                .unwrap()
                .set_times(std::fs::FileTimes::new().set_modified(mtime))
                .unwrap();
            if ctime_of(path) != before {
                return;
            }
        }
        panic!("kernel inode clock never advanced past {before:?}");
    }

    fn seed_archive(dir: &Path) {
        fs::write(
            dir.join("overflow-history.md"),
            "## User\nOriginal question: implement a utility\n## Assistant\nDecision recorded about foo.\n## Tool result\n- some compressed command output\n",
        )
        .unwrap();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(
            tool_dir.join("20260804T140000Z-execute_command-deadbeef.txt"),
            "original_command: grep -n foo\nfoo line 1\nfoo line 2\n",
        )
        .unwrap();
        fs::write(
            tool_dir.join("20260804T140000Z-read_file-deadbeef.txt"),
            "read_file content\nbar line\n",
        )
        .unwrap();
        let folded_dir = dir.join("folded-tool-groups");
        fs::create_dir_all(&folded_dir).unwrap();
        fs::write(folded_dir.join("group.md"), "folded foo evidence\n").unwrap();
        let note_dir = dir.join("internal-note-overflow");
        fs::create_dir_all(&note_dir).unwrap();
        fs::write(note_dir.join("note.md"), "internal foo state\n").unwrap();
        let user_dir = dir.join("user-overflow-preserved");
        fs::create_dir_all(&user_dir).unwrap();
        fs::write(user_dir.join("user.md"), "preserved foo request\n").unwrap();
        let image_dir = dir.join("image-overflow-preserved");
        fs::create_dir_all(&image_dir).unwrap();
        fs::write(image_dir.join("image.md"), "preserved foo image context\n").unwrap();
    }

    fn params(query: &str) -> OverflowSearchParams<'_> {
        OverflowSearchParams {
            query,
            is_regex: false,
            case_sensitive: true,
            context_lines: 1,
            max_results: 50,
            file_pattern: None,
            scope: SearchScope::All,
            options: SearchOptions::default(),
            cursor: None,
        }
    }

    /// Shown count parsed from the footer, so tests can assert that the
    /// accounting line describes the markers actually rendered.
    fn shown_count(out: &str) -> usize {
        out.rsplit_once("[archive search] showed ")
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .and_then(|value| value.parse().ok())
            .expect("footer must report how many lines were shown")
    }

    /// Number of times `needle` occurs in `haystack`, so a disclosure can be
    /// asserted to appear exactly once rather than merely somewhere.
    fn occurrences(haystack: &str, needle: &str) -> usize {
        haystack.matches(needle).count()
    }

    /// Count of rendered lines whose gutter carries a hit marker (`>>`/`>t`/
    /// `>b`), matching the `shown_matches` accounting. Context lines (two
    /// spaces in the marker column) and the footer legend are excluded by
    /// requiring digits followed by a marker right after the gutter.
    fn rendered_marker_lines(out: &str) -> usize {
        out.lines()
            .filter(|line| {
                let rest = line.trim_start_matches(|c: char| c.is_ascii_whitespace());
                let marker = rest
                    .trim_start_matches(|c: char| c.is_ascii_digit())
                    .get(..2);
                matches!(marker, Some(">>" | ">t" | ">b"))
            })
            .count()
    }

    fn matched_text(out: &str) -> Vec<&str> {
        out.lines()
            .filter_map(|line| {
                let line = line.trim_start();
                let digits = line.bytes().take_while(u8::is_ascii_digit).count();
                if digits == 0 {
                    return None;
                }
                let rest = &line[digits..];
                [">> ", ">t ", ">b "]
                    .iter()
                    .find_map(|marker| rest.strip_prefix(*marker))
            })
            .collect()
    }

    fn footer_block(out: &str) -> &str {
        let start = out.find("[archive search] showed ").unwrap();
        out[start..].split("markers:").next().unwrap()
    }

    fn set_mtime(path: &Path, seconds: u64) {
        fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(
                std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(seconds),
            )
            .unwrap();
    }

    fn cursor_page(dir: &Path, args: &Value) -> Value {
        let p = parse_search_params(args).unwrap();
        serde_json::from_str(&run_overflow_search(dir, &p).unwrap()).unwrap()
    }

    #[test]
    fn cursor_page_stays_under_inline_cap_when_escaped() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let line = format!("needle {}\n", "\\".repeat(593));
        fs::write(
            dir.join("tool-overflow-compressed").join("escaped.txt"),
            line.repeat(64),
        )
        .unwrap();
        let args = serde_json::json!({
            "query": "needle",
            "cursor": "start",
            "context_lines": 0,
            "max_results": 50,
        });
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert!(
            out.len() <= 32_000,
            "cursor page must fit the driver inline cap; got {}",
            out.len()
        );
    }

    #[test]
    fn cursor_pages_preserve_membership_for_both_orders_and_context_overlap() {
        let dir = make_temp_dir();
        let history = dir.join("overflow-history.md");
        fs::write(&history, "alpha history-0\nalpha history-1\n").unwrap();
        set_mtime(&history, 3_000);
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        for (file_index, name) in ["a.txt", "b.txt"].iter().enumerate() {
            let content = (0..6)
                .map(|index| format!("alpha {name}-{index}\n"))
                .collect::<String>();
            let path = tools.join(name);
            fs::write(&path, content).unwrap();
            set_mtime(&path, 2_000 - file_index as u64 * 1_000);
        }
        let folded = dir.join("folded-tool-groups");
        fs::create_dir_all(&folded).unwrap();
        fs::write(folded.join("copies.md"), "alpha a.txt-0\nalpha history-0\n").unwrap();
        for order in ["relevance", "recent"] {
            for context_lines in [0, 2] {
                let mut args = serde_json::json!({"query": "alpha", "order": order, "context_lines": context_lines, "max_results": 7});
                let legacy =
                    run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
                args["cursor"] = "start".into();
                let first = cursor_page(&dir, &args);
                assert_eq!(first["output"].as_str().unwrap(), legacy);
                assert_eq!(first["has_more"], true);
                let token = first["next_cursor"].as_str().unwrap();
                assert!(token.len() <= MAX_CURSOR_LENGTH);
                let decoded = URL_SAFE_NO_PAD.decode(token).unwrap();
                assert!(!String::from_utf8_lossy(&decoded).contains(dir.to_str().unwrap()));
                args["cursor"] = token.into();
                let second = cursor_page(&dir, &args);
                assert_eq!(second["has_more"], false);
                assert!(second.get("next_cursor").is_none());
                let mut combined: Vec<_> = [
                    first["output"].as_str().unwrap(),
                    second["output"].as_str().unwrap(),
                ]
                .into_iter()
                .flat_map(matched_text)
                .collect();
                assert_eq!(combined.len(), 14);
                assert_eq!(combined.iter().copied().collect::<FxHashSet<_>>().len(), 14);
                let mut full_args = args.clone();
                full_args.as_object_mut().unwrap().remove("cursor");
                full_args["max_results"] = MAX_MATCHES.into();
                let full =
                    run_overflow_search(&dir, &parse_search_params(&full_args).unwrap()).unwrap();
                let mut expected = matched_text(&full);
                if order == "recent" {
                    assert_eq!(combined, expected);
                }
                combined.sort_unstable();
                expected.sort_unstable();
                assert_eq!(combined, expected, "{order}, context_lines={context_lines}");
                assert_eq!(shown_count(second["output"].as_str().unwrap()), 7);
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cursor_preserves_legacy_text_and_complete_or_empty_pages() {
        let dir = make_temp_dir();
        let path = dir.join("overflow-history.md");
        fs::write(&path, "alpha oldest\nalpha newest\n").unwrap();
        let mut args = serde_json::json!({"query": "alpha", "context_lines": 0, "max_results": 2});
        let legacy = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        let expected = format!(
            "### 2 match(es) in {}\n      2>t alpha newest\n      1>t alpha oldest\n\n[archive search] showed 2 matching line(s) across 1/1 file(s) (corpus total 2, files scanned 1); order=relevance match=any kind=all; 0 duplicate line(s) collapsed; hidden=0. {SURROUNDING_CONTEXT_HINT}{MARKER_LEGEND}",
            path.canonicalize().unwrap().display()
        );
        assert_eq!(legacy, expected);
        args["cursor"] = "".into();
        assert_eq!(
            run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap(),
            expected
        );
        args["cursor"] = "start".into();
        let page = cursor_page(&dir, &args);
        assert_eq!(page["output"].as_str().unwrap(), expected);
        assert_eq!(page["has_more"], false);
        assert_eq!(page.as_object().unwrap().len(), 2);
        args["query"] = "absent".into();
        let empty = cursor_page(&dir, &args);
        assert_eq!(empty["has_more"], false);
        assert!(empty.get("next_cursor").is_none());
        assert!(
            empty["output"]
                .as_str()
                .unwrap()
                .contains("No matches found")
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cursor_rejects_changed_parameters_and_malformed_tokens() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha one\nalpha two\nalpha three\n",
        )
        .unwrap();
        let mut args = serde_json::json!({"query": "alpha", "order": "relevance", "match": "any", "kind": "all", "scope": "all", "file_pattern": "*", "context_lines": 0, "max_results": 2, "cursor": "start"});
        let first = cursor_page(&dir, &args);
        let token = first["next_cursor"].as_str().unwrap();
        args["cursor"] = token.into();
        for (key, value) in [
            ("query", Value::from("beta")),
            ("order", "recent".into()),
            ("match", "all".into()),
            ("kind", "evidence".into()),
            ("scope", "history".into()),
            ("file_pattern", "overflow-history.md".into()),
            ("context_lines", 1.into()),
            ("max_results", 3.into()),
            ("is_regex", true.into()),
            ("case_sensitive", true.into()),
        ] {
            let mut changed = args.clone();
            changed[key] = value;
            assert_eq!(
                run_overflow_search(&dir, &parse_search_params(&changed).unwrap()).unwrap_err(),
                CURSOR_MISMATCH,
                "{key}"
            );
        }
        let mut normalized = args.clone();
        normalized["file_pattern"] = " * ".into();
        assert_eq!(cursor_page(&dir, &normalized)["has_more"], false);
        let mut corrupt = URL_SAFE_NO_PAD.decode(token).unwrap();
        *corrupt.last_mut().unwrap() ^= 1;
        for raw in [
            "!".to_string(),
            "AQ".to_string(),
            token[..token.len() - 1].to_string(),
            "a".repeat(MAX_CURSOR_LENGTH + 1),
            URL_SAFE_NO_PAD.encode(corrupt),
        ] {
            let bad = serde_json::json!({"query": "alpha", "cursor": raw});
            assert_eq!(parse_search_params(&bad).err().unwrap(), INVALID_CURSOR);
        }
        let mut unknown = URL_SAFE_NO_PAD.decode(token).unwrap();
        unknown[0] = CURSOR_VERSION + 1;
        let unknown_args =
            serde_json::json!({"query": "alpha", "cursor": URL_SAFE_NO_PAD.encode(unknown)});
        assert!(
            parse_search_params(&unknown_args)
                .err()
                .unwrap()
                .contains("Unsupported")
        );
        let mut out_of_range = SearchCursor::decode(token).unwrap();
        out_of_range.position.offset = usize::MAX;
        args["cursor"] = out_of_range.encode().into();
        assert_eq!(
            run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap_err(),
            INVALID_CURSOR
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cursor_rejects_candidate_version_changes_and_changes_during_rendering() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha one\nalpha two\nalpha three\n",
        )
        .unwrap();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let zero_hit = tools.join("zero.txt");
        fs::write(&zero_hit, "nothing here\n").unwrap();
        set_mtime(&zero_hit, 1_000);
        let mut args = serde_json::json!({"query": "alpha", "context_lines": 0, "max_results": 2, "cursor": "start"});
        let first = cursor_page(&dir, &args);
        args["cursor"] = first["next_cursor"].clone();
        fs::write(&zero_hit, "missing data\n").unwrap();
        set_mtime(&zero_hit, 2_000);
        assert_eq!(
            run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap_err(),
            STALE_CURSOR
        );
        args["cursor"] = "start".into();
        let fresh = cursor_page(&dir, &args);
        args["cursor"] = fresh["next_cursor"].clone();
        let preserved_mtime = fs::metadata(&zero_hit).unwrap().modified().unwrap();
        fs::write(&zero_hit, "nothing here\n").unwrap();
        fs::File::open(&zero_hit)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(preserved_mtime))
            .unwrap();
        assert_eq!(
            run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap_err(),
            STALE_CURSOR
        );
        args["cursor"] = "start".into();
        let fresh = cursor_page(&dir, &args);
        args["cursor"] = fresh["next_cursor"].clone();
        let new_file = tools.join("new.txt");
        fs::write(&new_file, "also absent\n").unwrap();
        assert_eq!(
            run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap_err(),
            STALE_CURSOR
        );
        fs::remove_file(&new_file).unwrap();
        args["cursor"] = "start".into();
        let fresh = cursor_page(&dir, &args);
        args["cursor"] = fresh["next_cursor"].clone();
        let changed_path = zero_hit.clone();
        RENDER_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                fs::write(&changed_path, "changed during rendering\n").unwrap();
            }))
        });
        assert_eq!(
            run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap_err(),
            STALE_CURSOR
        );
        args["cursor"] = "start".into();
        let fresh = cursor_page(&dir, &args);
        args["cursor"] = fresh["next_cursor"].clone();
        fs::remove_file(&zero_hit).unwrap();
        assert_eq!(
            run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap_err(),
            STALE_CURSOR
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cursor_text_truncation_retains_sparse_emissions_without_skipping_matches() {
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let mut expected = Vec::new();
        for file_index in 0..6 {
            let mut content = String::new();
            for line_index in 0..8 {
                let id = format!("needle file-{file_index} line-{line_index}");
                content.push_str(&format!("{id} {}\n", "好".repeat(1_000)));
                expected.push(id);
            }
            let path = tools.join(format!("file-{file_index}.txt"));
            fs::write(&path, content).unwrap();
            set_mtime(&path, 1_000 + file_index);
        }
        let mut args = serde_json::json!({"query": "needle", "context_lines": 0, "max_results": 48, "cursor": "start"});
        let mut collected = Vec::new();
        let mut complete = false;
        for page_index in 0..8 {
            let page = cursor_page(&dir, &args);
            let output = page["output"].as_str().unwrap();
            assert!(output.len() <= MAX_OUTPUT_CHARS);
            assert_eq!(shown_count(output), rendered_marker_lines(output));
            collected.extend(matched_text(output).into_iter().map(|line| {
                line.split_whitespace()
                    .take(3)
                    .collect::<Vec<_>>()
                    .join(" ")
            }));
            if !page["has_more"].as_bool().unwrap() {
                assert!(page.get("next_cursor").is_none());
                complete = true;
                break;
            }
            let token = page["next_cursor"].as_str().unwrap();
            if page_index == 0 {
                assert!(output.contains("output truncated at character limit"));
                assert!(
                    SearchCursor::decode(token)
                        .unwrap()
                        .position
                        .emitted
                        .iter()
                        .any(|&byte| byte != 0),
                    "file-grouped truncation must exercise the sparse bitmap"
                );
            }
            args["cursor"] = token.into();
        }
        assert!(
            complete,
            "continuation must finish within the bounded fixture"
        );
        assert_eq!(collected.len(), expected.len());
        collected.sort_unstable();
        expected.sort_unstable();
        assert_eq!(collected, expected);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn defaults_preserve_prechange_selected_evidence() {
        let dir = make_temp_dir();
        fs::create_dir_all(dir.join("tool-overflow-compressed")).unwrap();
        fs::write(dir.join("overflow-history.md"), "xxalpha old narrative\n").unwrap();
        fs::write(
            dir.join("tool-overflow-compressed/best.txt"),
            "alpha beta exact evidence\nalpha less specific\n",
        )
        .unwrap();
        fs::write(
            dir.join("tool-overflow-compressed/other.txt"),
            "alpha noise\n",
        )
        .unwrap();
        let args = serde_json::json!({"query": "alpha beta", "context_lines": 0, "max_results": 2});
        let p = parse_search_params(&args).unwrap();
        assert_eq!(p.options.order, SearchOrder::Relevance);
        assert_eq!(p.options.match_mode, MatchMode::Any);
        assert_eq!(p.options.kind, SearchKind::All);
        assert!(!p.is_regex && !p.case_sensitive);
        let out = run_overflow_search(&dir, &p).unwrap();
        // Distinct file scores and text check partial-term recall without
        // depending on tie-breaking or duplicate collapse.
        assert_eq!(
            matched_text(&out),
            ["alpha beta exact evidence", "alpha noise"]
        );
        assert!(out.contains("corpus total 4"), "{out}");
        assert!(out.contains("order=relevance match=any kind=all"), "{out}");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn recent_order_uses_mtime_and_descending_lines_without_fair_share() {
        let dir = make_temp_dir();
        fs::create_dir_all(dir.join("tool-overflow-compressed")).unwrap();
        let old = dir.join("tool-overflow-compressed/old.txt");
        let new = dir.join("tool-overflow-compressed/new.txt");
        fs::write(&old, "alpha beta old strong\nalpha beta old tail\n").unwrap();
        fs::write(
            &new,
            "alpha beta new strong\nxxalpha newer weak\nxxxalpha newest weak\n",
        )
        .unwrap();
        set_mtime(&old, 1_000);
        set_mtime(&new, 2_000);
        let args = serde_json::json!({"query": "alpha beta", "order": "recent", "context_lines": 0, "max_results": 3});
        let p = parse_search_params(&args).unwrap();
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(
            matched_text(&out),
            [
                "xxxalpha newest weak",
                "xxalpha newer weak",
                "alpha beta new strong"
            ]
        );
        assert!(out.contains("corpus total 5, files scanned 2"), "{out}");
        let mut p = p;
        p.max_results = 5;
        p.context_lines = 1;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(
            matched_text(&out),
            [
                "xxxalpha newest weak",
                "xxalpha newer weak",
                "alpha beta new strong",
                "alpha beta old tail",
                "alpha beta old strong"
            ]
        );
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn equal_line_scores_select_the_newest_line() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha oldest\nalpha middle\nalpha newest\n",
        )
        .unwrap();
        let args = serde_json::json!({"query": "alpha", "max_results": 1, "context_lines": 0});
        let p = parse_search_params(&args).unwrap();
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(matched_text(&out), ["alpha newest"]);
        assert!(out.contains("3>t alpha newest"), "{out}");
        assert!(out.contains("corpus total 3"), "{out}");
        let mut p = p;
        p.max_results = 2;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(matched_text(&out), ["alpha newest", "alpha middle"]);
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn mixed_scores_render_equal_score_pairs_newest_first() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha older\ncontext before medium\nalpha x beta medium\ncontext before strongest\nalpha beta strongest\ncontext before newer\nalpha newer\n",
        )
        .unwrap();
        for context_lines in [0, 1, 2] {
            let args = serde_json::json!({"query": "alpha beta", "context_lines": context_lines});
            let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
            assert_eq!(
                matched_text(&out),
                [
                    "alpha beta strongest",
                    "alpha x beta medium",
                    "alpha newer",
                    "alpha older"
                ],
                "score order and newest-first ties must survive overlapping context: {out}"
            );
            assert_eq!(shown_count(&out), 4, "{out}");
            assert_eq!(
                out.matches("context before strongest").count(),
                usize::from(context_lines > 0),
                "context is emitted once: {out}"
            );
        }
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn all_and_phrase_modes_filter_typed_terms_and_literal_spacing() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha only\nbeta only\nalpha x beta\nalpha beta\nalpha  beta\nALPHA BETA\n",
        )
        .unwrap();
        for (mode, case_sensitive, expected) in [
            ("any", true, 5),
            ("all", true, 3),
            ("phrase", true, 1),
            ("phrase", false, 2),
        ] {
            let args = serde_json::json!({"query": "alpha beta", "match": mode, "case_sensitive": case_sensitive, "context_lines": 0});
            let p = parse_search_params(&args).unwrap();
            let out = run_overflow_search(&dir, &p).unwrap();
            assert_eq!(shown_count(&out), expected, "{mode}: {out}");
            assert_eq!(matched_text(&out).len(), expected, "{out}");
        }
        let args =
            serde_json::json!({"query": "alpha  beta", "match": "phrase", "context_lines": 0});
        assert_eq!(
            matched_text(&run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap()),
            ["alpha  beta"]
        );
        let mut p = params("压缩的文档");
        p.options.match_mode = MatchMode::All;
        assert!(
            compute_hits("压缩文档\n", &CompiledQuery::compile(&p).unwrap())
                .0
                .is_empty()
        );
        p.options.match_mode = MatchMode::Phrase;
        assert!(
            compute_hits("压缩文档\n", &CompiledQuery::compile(&p).unwrap())
                .0
                .is_empty()
        );
        let args = serde_json::json!({"query": "alpha beta", "match": "all", "context_lines": 0, "file_pattern": "*history*"});
        fs::write(dir.join("overflow-history.md"), "alpha only\nbeta only\n").unwrap();
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        assert!(
            out.contains("individual terms may still be present"),
            "{out}"
        );
        assert!(!out.contains("every one of them came up empty"), "{out}");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn kind_filters_roots_and_history_markers_and_reports_zero_hits() {
        let dir = make_temp_dir();
        fs::write(dir.join("overflow-history.md"), "needle raw history\nassistant_checkpoint: needle checkpoint\ncompressed_tool_round: needle projection\n[context_checkpoint path=opaque] needle marker\n[query-memory-index-v1] needle index\n[incremental-memory-v1] needle summary\n\"content\": \"assistant_checkpoint: needle json\"\nordinary needle mentions assistant_checkpoint: keep this\n").unwrap();
        for (root, body) in [
            (
                "tool-overflow-compressed",
                "assistant_checkpoint: needle genuine raw output unique_tool_only\n",
            ),
            ("tool-overflow", "needle live result\n"),
            ("folded-tool-groups", "needle folded projection\n"),
            ("internal-note-overflow", "needle internal note\n"),
            ("summary-sources", "needle summary source\n"),
            ("context-checkpoints", "needle checkpoint body\n"),
            ("user-overflow-preserved", "needle user turn\n"),
            ("image-overflow-preserved", "needle image context\n"),
        ] {
            fs::create_dir_all(dir.join(root)).unwrap();
            fs::write(dir.join(root).join("source.txt"), body).unwrap();
        }
        let args = serde_json::json!({"query": "needle", "kind": "evidence", "context_lines": 1});
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        // summary-sources/ holds the raw messages an incremental summary
        // removed, so it is evidence alongside the other originals.
        assert_eq!(shown_count(&out), 7, "{out}");
        assert!(out.contains("genuine raw output"), "{out}");
        assert!(out.contains("summary-sources/source.txt"), "{out}");
        assert!(out.contains("needle summary source"), "{out}");
        assert!(
            out.contains("ordinary needle mentions assistant_checkpoint:"),
            "{out}"
        );
        assert!(
            !out.contains("needle checkpoint") && !out.contains("needle json"),
            "{out}"
        );
        for root in [
            "folded-tool-groups",
            "internal-note-overflow",
            "context-checkpoints",
        ] {
            assert!(!out.contains(root), "{root}: {out}");
        }
        let args = serde_json::json!({"query": "needle", "kind": "derived", "context_lines": 0});
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        assert_eq!(shown_count(&out), 4, "{out}");
        let args =
            serde_json::json!({"query": "unique_tool_only", "kind": "derived", "context_lines": 0});
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        assert!(out.contains("kind=derived left 0 matching lines"), "{out}");
        assert!(out.contains("kind=derived excluded 5 file(s)"), "{out}");
        assert!(out.contains("files scanned 4"), "{out}");
        assert_eq!(shown_count(&out), 0, "{out}");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn cross_root_duplicates_keep_raw_copies_and_report_the_count() {
        let dir = make_temp_dir();
        for root in [
            "tool-overflow-compressed",
            "tool-overflow",
            "folded-tool-groups",
            "internal-note-overflow",
            "summary-sources",
            "context-checkpoints",
        ] {
            fs::create_dir_all(dir.join(root)).unwrap();
            fs::write(dir.join(root).join("copy.txt"), "alpha shared result\n").unwrap();
        }
        fs::write(
            dir.join("tool-overflow-compressed/copy.txt"),
            " alpha\t shared result \nalpha shared result\nalpha shared-result\n",
        )
        .unwrap();
        fs::write(
            dir.join("tool-overflow-compressed/second.txt"),
            "alpha shared result\n",
        )
        .unwrap();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha shared result\nalpha shared result\nALPHA shared result\n",
        )
        .unwrap();
        let args = serde_json::json!({"query": "alpha", "order": "recent", "context_lines": 0});
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        assert_eq!(shown_count(&out), 5, "{out}");
        assert!(out.contains("corpus total 12"), "{out}");
        assert!(out.contains("7 duplicate line(s) collapsed"), "{out}");
        assert!(
            out.contains("alpha shared-result") && out.contains("ALPHA shared result"),
            "nonidentical text must survive: {out}"
        );
        assert_eq!(
            matched_text(&out)
                .iter()
                .filter(|line| **line == "alpha shared result")
                .count(),
            2,
            "same-file and same-root copies must survive: {out}"
        );
        assert!(out.contains("alpha\t shared result"), "{out}");
        for pair in [
            ("tool-overflow", "overflow-history.md"),
            ("overflow-history.md", "folded-tool-groups"),
            ("folded-tool-groups", "internal-note-overflow"),
            ("internal-note-overflow", "summary-sources"),
            ("summary-sources", "context-checkpoints"),
        ] {
            let pair_dir = make_temp_dir();
            for root in [pair.0, pair.1] {
                let path = if root.ends_with(".md") {
                    pair_dir.join(root)
                } else {
                    fs::create_dir_all(pair_dir.join(root)).unwrap();
                    pair_dir.join(root).join("copy.txt")
                };
                fs::write(path, "same logical result\n").unwrap();
            }
            let mut p = params("same logical result");
            p.context_lines = 0;
            let out = run_overflow_search(&pair_dir, &p).unwrap();
            assert_eq!(shown_count(&out), 1, "{out}");
            assert!(out.contains("1 duplicate line(s) collapsed"), "{out}");
            assert!(
                out.contains(pair.0) && !out.contains(pair.1),
                "preferred source: {out}"
            );
            fs::remove_dir_all(pair_dir).ok();
        }
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn recent_evidence_phrase_recovers_the_incident_git_output_first() {
        let dir = make_temp_dir();
        let branch = "refs/heads/wangwenchao.129/feat/comment-driven-recoding";
        let hash = "e2ab7c345678901234567890123456789012345678";
        let output = format!("{hash}\t{branch}");
        let decoy = format!("unrelated hash: {hash}");
        assert_eq!(output.split_whitespace().count(), 2);
        let command = format!("git ls-remote {branch}");
        let history = dir.join("overflow-history.md");
        fs::write(&history, format!("{}{output}\nassistant_checkpoint: reconstructed completed tool activity: {command} => {output}\n", "git generic old token\n".repeat(2_000))).unwrap();
        fs::create_dir_all(dir.join("tool-overflow-compressed")).unwrap();
        let raw = dir.join("tool-overflow-compressed/ls-remote.txt");
        fs::write(
            &raw,
            format!("original_command: {command}\n{output}\n{decoy}\n"),
        )
        .unwrap();
        fs::create_dir_all(dir.join("folded-tool-groups")).unwrap();
        let folded = dir.join("folded-tool-groups/reasoning.md");
        fs::write(
            &folded,
            format!("folded reasoning quote: `{command}` returned `{output}`\n"),
        )
        .unwrap();
        fs::create_dir_all(dir.join("context-checkpoints")).unwrap();
        fs::write(
            dir.join("context-checkpoints/copy.md"),
            format!("assistant_checkpoint: {command} => {output}\n"),
        )
        .unwrap();
        set_mtime(&history, 1_000);
        set_mtime(&raw, 2_000);
        set_mtime(&folded, 3_000);
        let noisy = run_overflow_search(&dir, &params(&command)).unwrap();
        assert!(noisy.contains("corpus total 2006"), "{noisy}");
        let args = serde_json::json!({"query": output, "order": "recent", "kind": "evidence", "match": "phrase", "max_results": 1, "context_lines": 0});
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        assert_eq!(matched_text(&out), [output.as_str()]);
        assert!(out.contains("corpus total 2, files scanned 2"), "{out}");
        assert!(out.contains("1 duplicate line(s) collapsed"), "{out}");
        assert!(
            !out.contains("folded reasoning") && !out.contains("assistant_checkpoint:"),
            "{out}"
        );
        assert!(!matched_text(&out).contains(&decoy.as_str()), "{out}");
        let mut broad_args = args;
        broad_args["match"] = "any".into();
        let broad = run_overflow_search(&dir, &parse_search_params(&broad_args).unwrap()).unwrap();
        assert_eq!(
            matched_text(&broad),
            [decoy.as_str()],
            "any mode must expose the newer partial-query decoy: {broad}"
        );
        assert!(broad.contains("corpus total 4, files scanned 2"), "{broad}");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn footer_bounds_top_files_and_suggests_phrase_without_switching_defaults() {
        let dir = make_temp_dir();
        fs::create_dir_all(dir.join("tool-overflow-compressed")).unwrap();
        for index in 0..6 {
            let mut body = "git generic token\n".repeat(50 + index);
            if index == 5 {
                body.push_str("git refs/heads/topic resolved\n");
            }
            fs::write(
                dir.join("tool-overflow-compressed")
                    .join(format!("f{index}.txt")),
                body,
            )
            .unwrap();
        }
        let args = serde_json::json!({"query": "git refs/heads/topic", "max_results": 1, "context_lines": 0});
        let p = parse_search_params(&args).unwrap();
        let out = run_overflow_search(&dir, &p).unwrap();
        let footer = footer_block(&out);
        assert!(footer.len() <= MAX_FOOTER_BYTES, "{footer}");
        assert!(
            footer.contains("corpus total 316, files scanned 6"),
            "{footer}"
        );
        assert!(
            footer.contains("match=any") && footer.contains("\"match\":\"phrase\""),
            "{footer}"
        );
        assert!(
            footer.contains("f5.txt=56") && footer.contains("f1.txt=51"),
            "{footer}"
        );
        // Each label carries the file's best line as a 1-based offset: the
        // phrase hit sits on line 56 of f5.txt, after its 55 generic lines, and
        // equal-score generic lines rank newest first, so f1.txt points at 51.
        assert!(footer.contains("f5.txt=56@56"), "{footer}");
        assert!(footer.contains("f1.txt=51@51"), "{footer}");
        // The file map is the first suggestion: it never loses information,
        // so it must not be the edit the two-line cap drops. The suggestion is
        // a complete call that keeps the query and adds only the view.
        assert!(
            footer.contains(
                "try search_overflow({\"query\":\"git refs/heads/topic\",\"view\":\"files\"})"
            ),
            "{footer}"
        );
        assert!(
            footer.find("\"view\":\"files\"").unwrap()
                < footer.find("\"match\":\"phrase\"").unwrap(),
            "view=files must precede the match suggestion: {footer}"
        );
        assert!(
            !footer.contains("f0.txt"),
            "only the top five files belong in the footer: {footer}"
        );
        let suggestions = footer.matches("try search_overflow(").count()
            + footer
                .matches("try same search_overflow call with ")
                .count();
        assert!((1..=2).contains(&suggestions), "{footer}");
        assert!(footer.contains("across 1/6 file(s)"), "{footer}");
        let huge_query = format!("git refs/heads/{}", "topic".repeat(1_000));
        let mut p = p;
        p.query = &huge_query;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(footer_block(&out).len() <= MAX_FOOTER_BYTES, "{out}");
        let footer = footer_block(&out);
        let suggestions = footer.matches("try search_overflow(").count()
            + footer
                .matches("try same search_overflow call with ")
                .count();
        assert!((1..=2).contains(&suggestions), "{footer}");
        assert!(
            footer.contains("try same search_overflow call with "),
            "long queries must still receive compact suggestions: {footer}"
        );
        assert_eq!(
            shown_count(&out),
            1,
            "a long suggestion must not crowd out excerpts: {out}"
        );
        assert!(footer_path(&"界".repeat(500), 35).len() <= 35);
        let mut p = params("resolved");
        p.context_lines = 0;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(
            footer_block(&out).lines().count(),
            1,
            "small complete results need one footer line: {out}"
        );
        assert!(!footer_block(&out).contains("top files:"), "{out}");
        assert!(out.contains(SURROUNDING_CONTEXT_HINT), "{out}");
        let mut p = params("generic");
        p.context_lines = 0;
        p.max_results = MAX_MATCHES;
        p.file_pattern = Some("f0.txt");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(shown_count(&out), 50, "{out}");
        assert_eq!(
            footer_block(&out).lines().count(),
            1,
            "complete answers also stay compact above the large-result threshold: {out}"
        );
        assert!(
            !footer_block(&out).contains("top files:") && !footer_block(&out).contains("try "),
            "{out}"
        );
        assert!(
            out.contains("across 1/1 file(s)") && out.contains(SURROUNDING_CONTEXT_HINT),
            "{out}"
        );
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn invalid_new_controls_and_phrase_regex_are_rejected() {
        for (key, value) in [
            ("order", "oldest"),
            ("match", "approximate"),
            ("kind", "raw"),
            ("view", "map"),
        ] {
            let mut args = serde_json::json!({"query": "x"});
            args[key] = value.into();
            let error = parse_search_params(&args).err().unwrap();
            assert!(error.contains("Invalid search options"), "{error}");
            assert!(
                error.contains("view='excerpts'|'files'"),
                "the options error must name the valid views: {error}"
            );
        }
        // An unknown view is an error, never a silent fall-back to excerpts.
        let args = serde_json::json!({"query": "x", "view": "excerpt"});
        assert!(parse_search_params(&args).is_err());
        let args = serde_json::json!({"query": "alpha.*beta", "match": "phrase", "is_regex": true});
        assert!(
            parse_search_params(&args)
                .err()
                .unwrap()
                .contains("is_regex=false")
        );
        let args = serde_json::json!({"query": "alpha.*beta", "match": "all", "is_regex": true});
        let p = parse_search_params(&args).unwrap();
        assert_eq!(
            compute_hits("alpha x beta\n", &CompiledQuery::compile(&p).unwrap())
                .0
                .len(),
            1
        );
    }

    #[test]
    fn files_view_lists_paths_counts_and_lines_without_excerpts() {
        // The map answers "which files hold matches, and where" in one call:
        // absolute path, raw match count, and the ranked lines as 1-based
        // offsets, with no excerpt text, gutter markers, or marker legend.
        let dir = make_temp_dir();
        seed_archive(&dir);
        let canonical = |relative: &str| {
            dir.join(relative)
                .canonicalize()
                .unwrap()
                .display()
                .to_string()
        };
        let args = serde_json::json!({"query": "foo", "view": "files"});
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        // The tool output holds "foo" on lines 1-3 and the history file on
        // line 4 ("## Assistant" headings occupy the lines before it).
        assert!(
            out.contains(&format!(
                "{}=3 lines 1, 2, 3\n",
                canonical("tool-overflow-compressed/20260804T140000Z-execute_command-deadbeef.txt")
            )),
            "{out}"
        );
        assert!(
            out.contains(&format!("{}=1 lines 4\n", canonical("overflow-history.md"))),
            "{out}"
        );
        // Every matching file is listed, including the single-line sources a
        // fair-share excerpt selection would crowd out.
        for relative in [
            "folded-tool-groups/group.md",
            "internal-note-overflow/note.md",
            "user-overflow-preserved/user.md",
            "image-overflow-preserved/image.md",
        ] {
            assert!(
                out.contains(&format!("{}=1 lines 1\n", canonical(relative))),
                "{relative}: {out}"
            );
        }
        assert!(!out.contains("read_file-deadbeef.txt"), "{out}");
        assert_eq!(rendered_marker_lines(&out), 0, "{out}");
        assert!(!out.contains("### "), "{out}");
        assert!(!out.contains(MARKER_LEGEND), "{out}");
        assert!(!out.contains("foo line 1"), "no excerpt text: {out}");
        let footer = &out[out.find("[archive search] view=files ").unwrap()..];
        assert!(
            footer.contains("6/6 matching file(s) listed, 8 matching line(s)"),
            "{footer}"
        );
        assert!(footer.contains("files scanned 7"), "{footer}");
        assert!(
            footer.contains("order=relevance match=any kind=all scope=all"),
            "{footer}"
        );
        assert!(
            footer.contains("Line numbers are 1-based read_file offsets."),
            "{footer}"
        );
        assert!(footer.contains(SURROUNDING_CONTEXT_HINT), "{footer}");
        assert!(out.len() <= MAX_OUTPUT_CHARS, "{} bytes: {out}", out.len());
        // `max_results` and `context_lines` play no part in the map.
        let args = serde_json::json!({"query": "foo", "view": "files", "max_results": 1, "context_lines": 5});
        let narrowed = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        assert_eq!(narrowed, out);
        // Both views share one file order: relevance ranks the three-hit tool
        // output first, while recent order follows modification time.
        let tool_hit =
            canonical("tool-overflow-compressed/20260804T140000Z-execute_command-deadbeef.txt");
        let history_hit = canonical("overflow-history.md");
        let listed_order = |out: &str| {
            let tool = out.find(&tool_hit).unwrap();
            let history = out.find(&history_hit).unwrap();
            tool < history
        };
        assert!(listed_order(&out), "{out}");
        set_mtime(Path::new(&tool_hit), 1_000);
        set_mtime(Path::new(&history_hit), 2_000);
        let args = serde_json::json!({"query": "foo", "view": "files", "order": "recent"});
        let recent = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        assert!(!listed_order(&recent), "{recent}");
        assert!(recent.contains("order=recent"), "{recent}");
        // A listing that cannot fit stops at a whole entry and names how many
        // matching files were left out, inside the output limit.
        let wide = make_temp_dir();
        let deep = wide.join("tool-overflow-compressed");
        fs::create_dir_all(&deep).unwrap();
        let total_files = 100usize;
        for index in 0..total_files {
            fs::write(
                deep.join(format!("{}{index:03}.txt", "long_".repeat(40))),
                "needle\n",
            )
            .unwrap();
        }
        let args = serde_json::json!({"query": "needle", "view": "files"});
        let out = run_overflow_search(&wide, &parse_search_params(&args).unwrap()).unwrap();
        let listed = out
            .lines()
            .filter(|line| line.ends_with("=1 lines 1"))
            .count();
        assert!(listed < total_files, "the map must be bounded: {out}");
        let note = out
            .find("... ")
            .map(|start| &out[start..])
            .unwrap()
            .lines()
            .next()
            .unwrap();
        let unlisted: usize = note
            .trim_start_matches("... ")
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(listed + unlisted, total_files, "{note}");
        assert!(
            note.ends_with(
                "more matching file(s) not listed; narrow with file_pattern or scope ..."
            ),
            "{note}"
        );
        assert!(
            out.contains(&format!("{listed}/{total_files} matching file(s) listed")),
            "{out}"
        );
        assert!(out.len() <= MAX_OUTPUT_CHARS, "{} bytes", out.len());
        fs::remove_dir_all(dir).ok();
        fs::remove_dir_all(wide).ok();
    }

    #[test]
    fn files_view_rejects_cursor() {
        // The map lists every matching file in one call, so a cursor would be
        // silently ignored or misread as a partial listing. It is rejected at
        // parameter parsing, before any archive access, and again at the
        // entry point for callers that build parameters directly.
        let args = serde_json::json!({"query": "foo", "view": "files", "cursor": "start"});
        let error = parse_search_params(&args).err().unwrap();
        assert_eq!(error, VIEW_FILES_CURSOR);
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("foo");
        p.options.view = SearchView::Files;
        p.cursor = Some(CursorInput::Start);
        let error = run_overflow_search(&dir, &p).err().unwrap();
        assert!(
            error.contains("view='files' lists every matching file"),
            "{error}"
        );
        // An empty cursor is the legacy "no cursor" spelling and stays allowed.
        let args = serde_json::json!({"query": "foo", "view": "files", "cursor": ""});
        assert!(parse_search_params(&args).unwrap().cursor.is_none());
        // The default view still pages.
        let args = serde_json::json!({"query": "foo", "cursor": "start"});
        assert!(parse_search_params(&args).is_ok());
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn files_view_footer_fits_the_output_limit_with_a_four_byte_query() {
        // The footer echoes the query under a character cap; four-byte
        // characters would turn that into 480 bytes and, with the footer's
        // fixed text, push a full body past MAX_OUTPUT_CHARS. The byte cap
        // keeps the worst case inside the footer reserve.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let query = "😀".repeat(MAX_MAP_QUERY_CHARS);
        for i in 0..400 {
            fs::write(tools.join(format!("hit-{i:04}.txt")), format!("{query}\n")).unwrap();
        }
        let args = serde_json::json!({"query": query, "view": "files"});
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        // The body reached its budget, so the footer follows a full listing.
        assert!(out.contains("more matching file(s) not listed"), "{out}");
        assert!(out.len() <= MAX_OUTPUT_CHARS, "{} bytes", out.len());
        let prefix = "[archive search] view=files query='";
        let footer = &out[out.find(prefix).unwrap()..];
        // The footer must fit the reserve on its own: the body stops at a whole
        // entry, so the end-to-end length alone can absorb a small overrun. This
        // search is clean, so the footer carries no disclosure sentences.
        assert!(
            footer.len() <= FOOTER_RESERVE_CHARS,
            "{} bytes: {footer}",
            footer.len()
        );
        // The echo is cut on a character boundary and marked as elided.
        let echoed = &footer[prefix.len()..];
        let echoed = &echoed[..echoed.find("' order=").unwrap()];
        assert!(echoed.ends_with('…'), "{echoed}");
        assert!(
            echoed.len() <= MAX_MAP_QUERY_BYTES + "…".len(),
            "{}",
            echoed.len()
        );
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn map_query_echo_cuts_on_a_character_boundary_at_both_caps() {
        // Within both caps: untouched.
        let ascii = "a".repeat(MAX_MAP_QUERY_CHARS);
        assert_eq!(map_query_echo(&ascii), (ascii.as_str(), false));
        // One character over the char cap: cut at the cap, elided.
        let long = format!("{ascii}b");
        assert_eq!(map_query_echo(&long), (ascii.as_str(), true));
        // Four-byte characters hit the byte cap first: 240 bytes = 60 emoji.
        let emoji = "😀".repeat(MAX_MAP_QUERY_CHARS);
        let (echo, cut) = map_query_echo(&emoji);
        assert_eq!(echo.len(), MAX_MAP_QUERY_BYTES);
        assert_eq!(echo.chars().count(), MAX_MAP_QUERY_BYTES / 4);
        assert!(cut);
        // A character straddling the byte cap is dropped whole, never split.
        // Two-byte characters reach 238 bytes in 119 characters, so the byte
        // cap, not the char cap, is what stops the following four-byte one.
        let straddle = format!("{}😀", "é".repeat((MAX_MAP_QUERY_BYTES - 2) / 2));
        let (echo, cut) = map_query_echo(&straddle);
        assert_eq!(echo, &straddle[..MAX_MAP_QUERY_BYTES - 2]);
        assert!(cut);
        // Exactly at the byte cap with multi-byte characters: not elided.
        let exact = "€".repeat(MAX_MAP_QUERY_BYTES / 3);
        assert_eq!(map_query_echo(&exact), (exact.as_str(), false));
    }

    #[test]
    fn footer_preserves_the_existing_excerpt_byte_budget() {
        let dir = make_temp_dir();
        let body: String = (0..100)
            .map(|index| format!("needle {index:03} {}\n", "x".repeat(550)))
            .collect();
        fs::write(dir.join("overflow-history.md"), body).unwrap();
        let args = serde_json::json!({"query": "needle"});
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        // Forty complete 572-byte rendered lines fit the original excerpt
        // budget; reserving extra space for a verbose footer would lose one.
        assert_eq!(shown_count(&out), 40, "{out}");
        assert!(matched_text(&out)[0].starts_with("needle 099 "), "{out}");
        assert_eq!(shown_count(&out), rendered_marker_lines(&out), "{out}");
        assert!(out.len() <= MAX_OUTPUT_CHARS, "{}", out.len());
        assert!(
            out.contains("across 1/1 file(s)") && out.contains(SURROUNDING_CONTEXT_HINT),
            "default calls retain file counts and context recovery guidance: {out}"
        );
        assert!(
            out.contains("lower max_results to restore context"),
            "{out}"
        );
        assert!(
            footer_block(&out)
                .split(CONTEXT_DROP_NOTE)
                .next()
                .unwrap()
                .len()
                <= MAX_FOOTER_BYTES
        );
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn render_rescan_preserves_explicit_matching_and_kind_filters() {
        for (mode, replacement) in [
            ("all", "alpha only\nbeta only\n"),
            ("phrase", "alpha x beta\n"),
            ("phrase", "assistant_checkpoint: alpha beta\n"),
        ] {
            let dir = make_temp_dir();
            let path = dir.join("overflow-history.md");
            fs::write(&path, "alpha beta\n").unwrap();
            RENDER_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    fs::write(&path, replacement).unwrap();
                }));
            });
            let args = serde_json::json!({"query": "alpha beta", "match": mode, "kind": "evidence", "context_lines": 0});
            let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
            assert!(out.contains("file changed during search"), "{out}");
            assert_eq!(shown_count(&out), 0, "{out}");
            assert!(out.contains("kind=evidence left 0 matching lines"), "{out}");
            fs::remove_dir_all(dir).ok();
        }
    }

    #[test]
    fn search_all_scopes_both_locations() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let out = run_overflow_search(&dir, &params("foo")).unwrap();
        assert!(
            out.contains("overflow-history.md"),
            "history file in results: {out}"
        );
        assert!(
            out.contains("20260804T140000Z-execute_command-deadbeef.txt"),
            "tool output in results: {out}"
        );
        assert!(out.contains("foo line 1"));
        assert!(out.contains("folded-tool-groups/group.md"), "{out}");
        assert!(out.contains("internal-note-overflow/note.md"), "{out}");
        assert!(out.contains("user-overflow-preserved/user.md"), "{out}");
        assert!(out.contains("image-overflow-preserved/image.md"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn archive_search_finds_checkpoint_only_bodies_in_both_scopes() {
        let dir = make_temp_dir();
        fs::create_dir_all(dir.join("context-checkpoints")).unwrap();
        fs::create_dir_all(dir.join("tool-overflow")).unwrap();
        fs::write(
            dir.join("context-checkpoints/opaque.md"),
            "header\nrare_checkpoint_keyword decision\n",
        )
        .unwrap();
        fs::write(
            dir.join("tool-overflow/live.txt"),
            "rare_tool_keyword result\n",
        )
        .unwrap();
        for scope in [SearchScope::All, SearchScope::ToolOutputs] {
            let mut p = params("rare_checkpoint_keyword");
            p.scope = scope;
            let out = run_overflow_search(&dir, &p).unwrap();
            assert!(out.contains("context-checkpoints/opaque.md"), "{out}");
            assert!(
                out.contains("2>t rare_checkpoint_keyword decision"),
                "{out}"
            );
            p.query = "rare_tool_keyword";
            assert!(
                run_overflow_search(&dir, &p)
                    .unwrap()
                    .contains("tool-overflow/live.txt")
            );
        }
        let mut p = params("rare_checkpoint_keyword");
        p.scope = SearchScope::History;
        assert!(
            run_overflow_search(&dir, &p)
                .unwrap()
                .contains("No matches found")
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn archive_search_large_history_keeps_late_matches() {
        let dir = make_temp_dir();
        // The only hit occurs after 4 MiB; neither a file-size skip nor a prefix
        // scan can recover it. Wide filler keeps the regression inexpensive.
        let filler_lines = 4_097;
        let mut body = format!("{}\n", "x".repeat(1_023)).repeat(filler_lines);
        body.push_str("late_history_keyword recovered decision\n");
        assert!(body.len() > 4 * 1024 * 1024);
        fs::write(dir.join("overflow-history.md"), body).unwrap();
        for scope in [SearchScope::History, SearchScope::All] {
            let mut p = params("late_history_keyword");
            p.scope = scope;
            p.context_lines = 0;
            let out = run_overflow_search(&dir, &p).unwrap();
            assert!(
                out.contains("4098>t late_history_keyword recovered decision"),
                "{out}"
            );
            assert!(out.contains("files scanned 1"), "{out}");
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn file_pattern_can_select_a_recovery_directory() {
        // The archive note tells the reader to reach the internal notes with
        // `file_pattern '*internal-note-overflow*'`. The recovery directory name
        // never appears in the scope-root-relative path nor in the bare file
        // name, so a glob that only sees those excludes every candidate and
        // sends the reader to an empty result.
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("internal foo state");
        p.scope = SearchScope::ToolOutputs;
        p.file_pattern = Some("*internal-note-overflow*");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(!out.contains("Nothing was scanned"), "{out}");
        assert!(out.contains("internal foo state"), "{out}");
        assert!(out.contains("internal-note-overflow"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn archive_search_file_pattern_reaches_late_and_deep_paths() {
        let dir = make_temp_dir();
        let snapshots = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&snapshots).unwrap();
        // Filtering must reach the wanted file even when more than 1,024
        // unrelated files precede it; a capped candidate prefix would hide it.
        for index in 0..1_025 {
            fs::write(snapshots.join(format!("a-{index:04}.txt")), "noise\n").unwrap();
        }
        fs::write(
            snapshots.join("zz-target.txt"),
            "late_path_keyword evidence\n",
        )
        .unwrap();
        let deep = dir.join("context-checkpoints/a/b/c/d/e/f/g/h/i");
        fs::create_dir_all(&deep).unwrap();
        fs::write(deep.join("zz-target.txt"), "late_path_keyword checkpoint\n").unwrap();
        let mut p = params("late_path_keyword");
        p.file_pattern = Some("zz-target.txt");
        for scope in [SearchScope::All, SearchScope::ToolOutputs] {
            p.scope = scope;
            let out = run_overflow_search(&dir, &p).unwrap();
            assert!(
                out.contains("tool-overflow-compressed/zz-target.txt"),
                "{out}"
            );
            assert!(
                out.contains("context-checkpoints/a/b/c/d/e/f/g/h/i/zz-target.txt"),
                "{out}"
            );
            assert!(out.contains("files scanned 2"), "{out}");
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn archive_search_collects_nested_files_without_internal_symlinks() {
        use std::os::unix::fs::symlink;
        let dir = make_temp_dir();
        let snapshots = dir.join("tool-overflow-compressed");
        let nested = snapshots.join("nested/deeper");
        fs::create_dir_all(&nested).unwrap();
        let first = snapshots.join("a.txt");
        let second = nested.join("b.txt");
        fs::write(&first, "nested_keyword first\n").unwrap();
        fs::write(&second, "nested_keyword second\n").unwrap();
        symlink(&second, snapshots.join("file-link.txt")).unwrap();
        symlink(&nested, snapshots.join("directory-link")).unwrap();
        symlink(&snapshots, nested.join("loop")).unwrap();

        let archive = archive_files::ArchiveRoot::new(&dir).unwrap();
        for _ in 0..2 {
            let collected = collect_files(&archive, &snapshots);
            assert_eq!(collected.files, vec![first.clone(), second.clone()]);
            // Refused links are reported as unopened rather than silently
            // dropped, so a search over this root can disclose that they were
            // not searched. The listing labels them as neither file nor
            // directory, so they are never counted as a refused directory.
            let mut refused: Vec<(String, archive_files::EntryKind)> = collected
                .unopened
                .iter()
                .map(|entry| {
                    (
                        entry
                            .path
                            .file_name()
                            .unwrap()
                            .to_string_lossy()
                            .to_string(),
                        entry.kind,
                    )
                })
                .collect();
            refused.sort();
            assert_eq!(
                refused,
                [
                    (
                        "directory-link".to_string(),
                        archive_files::EntryKind::Other
                    ),
                    ("file-link.txt".to_string(), archive_files::EntryKind::Other),
                    ("loop".to_string(), archive_files::EntryKind::Other),
                ]
            );
            assert!(
                collected.uninspected.is_empty(),
                "{:?}",
                collected.uninspected
            );
        }
        let out = run_overflow_search(&dir, &params("nested_keyword")).unwrap();
        assert!(out.contains("nested/deeper/b.txt"), "{out}");
        assert!(out.contains("files scanned 2"), "{out}");
        assert!(!out.contains("file-link"), "{out}");
        assert!(!out.contains("directory-link"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn archive_search_rejects_outside_file_directory_and_root_symlinks() {
        use std::os::unix::fs::symlink;
        let dir = make_temp_dir();
        let outside = make_temp_dir();
        fs::create_dir_all(dir.join("context-checkpoints")).unwrap();
        fs::write(outside.join("external.md"), "external_secret_keyword\n").unwrap();
        symlink(
            outside.join("external.md"),
            dir.join("context-checkpoints/link.md"),
        )
        .unwrap();
        symlink(&outside, dir.join("context-checkpoints/nested")).unwrap();
        symlink(&outside, dir.join("tool-overflow")).unwrap();
        symlink(outside.join("external.md"), dir.join("overflow-history.md")).unwrap();
        let out = run_overflow_search(&dir, &params("external_secret_keyword")).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        assert!(!out.contains("external.md"), "{out}");
        let root_link = dir.join("session-link");
        symlink(&outside, &root_link).unwrap();
        let out = run_overflow_search(&root_link, &params("external_secret_keyword")).unwrap();
        assert!(out.contains("nothing was scanned"), "{out}");
        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&outside).ok();
    }

    #[cfg(unix)]
    #[test]
    fn archive_search_render_rejects_symlink_swapped_after_scan() {
        let dir = make_temp_dir();
        let outside = make_temp_dir();
        let archive = archive_files::ArchiveRoot::new(&dir).unwrap();
        let path = dir.join("overflow-history.md");
        fs::write(&path, "needle original\n").unwrap();
        assert!(read_archive_text(&archive, &path).is_some());
        // Capture the version observed at "scan time" (before the swap) so the
        // render pass can compare against its own re-read version.
        let (_, before) = archive.open_versioned(&path).unwrap();
        let (root_dev, root_ino) = archive.root_identity();
        let file = ScoredFile {
            root_idx: 0,
            scan: FileScan {
                root_idx: 0,
                source: ArchiveSource::History,
                display_path: path.to_string_lossy().into_owned(),
                version: overflow_cache::FileVersion {
                    len: before.len,
                    mtime: before.mtime,
                    dev: before.dev,
                    ino: before.ino,
                    ctime_sec: before.ctime_sec,
                    ctime_nsec: before.ctime_nsec,
                    root_dev,
                    root_ino,
                },
                hits: Vec::new(),
                total_lines: 1,
            },
            file_score: 1.0,
            scored: vec![(0, 1.0)],
            total_matches: 1,
            duplicates_collapsed: 0,
        };
        fs::rename(&path, dir.join("saved.md")).unwrap();
        fs::write(outside.join("external.md"), "needle external_secret_body\n").unwrap();
        std::os::unix::fs::symlink(outside.join("external.md"), &path).unwrap();
        let needle = params("needle");
        let query = CompiledQuery::compile(&needle).unwrap();
        let out = render_selection(
            vec![file],
            &needle,
            &query,
            1,
            SearchDisclosure::default(),
            &archive,
        )
        .unwrap()
        .output;
        assert!(!out.contains("external_secret_body"), "{out}");
        assert!(
            out.contains("file unreadable during excerpt rendering"),
            "{out}"
        );
        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&outside).ok();
    }

    #[cfg(unix)]
    #[test]
    fn cached_body_is_not_served_after_symlink_replacement() {
        let dir = make_temp_dir();
        let outside = make_temp_dir();
        let archive = archive_files::ArchiveRoot::new(&dir).unwrap();
        let path = dir.join("overflow-history.md");
        fs::write(&path, "cached_needle original body\n").unwrap();
        // The first read stores the body in the cache.
        assert!(read_archive_text(&archive, &path).is_some());
        // Match length and mtime across the symlink swap so those fields alone
        // cannot distinguish it. The safe open must reject the external target
        // before any cache lookup.
        let orig_mtime = fs::metadata(&path).unwrap().modified().unwrap();
        fs::rename(&path, dir.join("saved.md")).unwrap();
        fs::write(outside.join("external.md"), "cached_needle external body\n").unwrap();
        fs::File::open(outside.join("external.md"))
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(orig_mtime))
            .unwrap();
        std::os::unix::fs::symlink(outside.join("external.md"), &path).unwrap();
        assert!(read_archive_text(&archive, &path).is_none());
        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn equal_length_replacement_is_not_served_from_cache() {
        let dir = make_temp_dir();
        let archive = archive_files::ArchiveRoot::new(&dir).unwrap();
        let path = dir.join("overflow-history.md");
        fs::write(&path, "equal_needle old body\n").unwrap();
        // Rewrite the file with a same-length new body inside the read-to-store
        // window of the FIRST read (via the test-only seam). A cache that
        // fingerprints the path at store time would bind the old body to the
        // new file and serve it forever; the reader-side fix binds the body
        // only to the identity observed on the producing descriptor, so the
        // next read misses and re-reads the new content.
        let hook_path = path.clone();
        STORE_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                fs::write(&hook_path, "equal_needle new body\n").unwrap();
                let file = fs::File::open(&hook_path).unwrap();
                file.set_times(std::fs::FileTimes::new().set_modified(
                    std::time::SystemTime::now() + std::time::Duration::from_secs(2),
                ))
                .unwrap();
            }));
        });
        assert!(read_archive_text(&archive, &path).is_some());
        STORE_HOOK.with(|cell| {
            assert!(
                cell.borrow().is_none(),
                "store hook must have fired exactly once"
            );
        });
        // The replacement happened during the first read; the second read must
        // return the new body, never the cached old one.
        assert_eq!(
            read_archive_text(&archive, &path).as_deref(),
            Some("equal_needle new body\n")
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mtime_preserving_in_place_rewrite_is_not_served_from_cache() {
        // Same inode, same length, same mtime: length-plus-mtime alone would
        // still match, so the second read would serve the stale old body.
        // The device/inode-plus-change-time identity must still miss.
        let dir = make_temp_dir();
        let archive = archive_files::ArchiveRoot::new(&dir).unwrap();
        let path = dir.join("overflow-history.md");
        fs::write(&path, "equal_needle old body\n").unwrap();
        let orig_ctime = ctime_of(&path);
        assert!(read_archive_text(&archive, &path).is_some());
        let orig_mtime = fs::metadata(&path).unwrap().modified().unwrap();
        // In-place truncate-and-write keeps the inode; restoring the mtime
        // keeps length and mtime identical while the change time advances.
        rewrite_in_place_with_mtime(&path, "equal_needle new body\n", orig_mtime, orig_ctime);
        assert_eq!(
            read_archive_text(&archive, &path).as_deref(),
            Some("equal_needle new body\n")
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn file_changed_between_scan_and_render_is_not_counted_as_hit() {
        let dir = make_temp_dir();
        let path = dir.join("overflow-history.md");
        fs::write(&path, "alpha beta\n").unwrap();
        let hook_path = path.clone();
        RENDER_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                // Same-length rewrite that no longer matches the query. The
                // future mtime makes the change visible to the version check
                // even when the rewrite lands in the same kernel clock tick as
                // the scan's read, where length, mtime, and ctime would all
                // compare equal.
                fs::write(&hook_path, "gamma zeta\n").unwrap();
                fs::File::open(&hook_path)
                    .unwrap()
                    .set_times(std::fs::FileTimes::new().set_modified(
                        std::time::SystemTime::now() + std::time::Duration::from_secs(2),
                    ))
                    .unwrap();
            }));
        });
        let out = run_overflow_search(&dir, &params("alpha beta")).unwrap();
        RENDER_HOOK.with(|cell| {
            assert!(
                cell.borrow().is_none(),
                "render hook must have fired exactly once"
            );
        });
        assert!(
            !out.contains("gamma zeta"),
            "changed body must not be rendered as an excerpt: {out}"
        );
        assert_eq!(
            rendered_marker_lines(&out),
            0,
            "no line may carry a hit marker over the changed content: {out}"
        );
        assert_eq!(
            shown_count(&out),
            0,
            "the changed file must not be counted as a hit: {out}"
        );
        assert!(out.contains("file changed during search"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn file_changed_between_scan_and_render_is_rescanned_with_new_markers() {
        let dir = make_temp_dir();
        let path = dir.join("overflow-history.md");
        fs::write(&path, "alpha beta\n").unwrap();
        let hook_path = path.clone();
        RENDER_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                // Same-length rewrite that still matches one term but not the
                // whole-query phrase: the marker must regrade from `>>` to `>t`.
                // The future mtime makes the change visible to the version check
                // even when the rewrite lands in the same kernel clock tick as
                // the scan's read.
                fs::write(&hook_path, "alpha zeta\n").unwrap();
                fs::File::open(&hook_path)
                    .unwrap()
                    .set_times(std::fs::FileTimes::new().set_modified(
                        std::time::SystemTime::now() + std::time::Duration::from_secs(2),
                    ))
                    .unwrap();
            }));
        });
        let out = run_overflow_search(&dir, &params("alpha beta")).unwrap();
        assert!(
            out.contains("1>t alpha zeta"),
            "new content must render with the re-scanned marker: {out}"
        );
        assert!(
            !out.contains(">> alpha zeta"),
            "the old whole-query marker must not label new content: {out}"
        );
        assert_eq!(shown_count(&out), 1, "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn search_history_scope_only() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("implement");
        p.scope = SearchScope::History;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("overflow-history.md"));
        assert!(!out.contains("tool-overflow-compressed"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn search_tool_outputs_scope_with_pattern() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("foo");
        p.scope = SearchScope::ToolOutputs;
        p.file_pattern = Some("*execute_command*");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("execute_command"),
            "command snapshot matched: {out}"
        );
        assert!(
            // Check the snapshot filename, not the bare word: the result
            // footer legitimately mentions the `read_file` tool by name.
            !out.contains("-read_file-"),
            "read_file snapshot excluded: {out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn search_case_insensitive_flag_still_honored() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("FOO");
        p.case_sensitive = false;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("foo line 1"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn search_case_sensitive_explicit_true_misses_other_case() {
        // `params()` pins strict matching explicitly; this asserts the flag is
        // still honored when the caller asks for it (the tool-entry default is
        // now case-insensitive, see `case_sensitive_defaults_to_false`).
        let dir = make_temp_dir();
        seed_archive(&dir);
        let out = run_overflow_search(&dir, &params("FOO")).unwrap();
        assert!(out.contains("No matches found"), "exact-case miss: {out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn case_sensitive_defaults_to_false() {
        // Tool-entry default is case-insensitive: an unspecified flag must not
        // silently miss case-variant archived text.
        let dir = make_temp_dir();
        seed_archive(&dir);
        let args = serde_json::json!({ "query": "FOO" });
        let parsed = parse_search_params(&args).unwrap();
        assert!(
            !parsed.case_sensitive,
            "unspecified case_sensitive must default to false"
        );
        let out = run_overflow_search(&dir, &parsed).unwrap();
        assert!(
            out.contains("foo line 1"),
            "default search must hit the other-case text:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn parallel_and_serial_scans_are_byte_identical() {
        // The parallel pass A must produce the same answer as the serial one,
        // byte for byte: workers scan the same files with the same per-file
        // logic and results fold back in candidate order.
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        // 70 candidates put the production path over the parallel threshold
        // (>64), with one multi-term file to exercise ordering-sensitive
        // scoring and rendering.
        for index in 0..69 {
            fs::write(
                tool_dir.join(format!("f-{index:02}.txt")),
                format!("needle {index}\n"),
            )
            .unwrap();
        }
        fs::write(
            tool_dir.join("phrase.txt"),
            "needle tail\nneedle tail again\n",
        )
        .unwrap();
        let mut p = params("needle tail");
        p.scope = SearchScope::ToolOutputs;
        p.context_lines = 0;
        p.max_results = 60;
        let serial = run_overflow_search_inner(&dir, &p, Some(false)).unwrap();
        let parallel = run_overflow_search_inner(&dir, &p, Some(true)).unwrap();
        assert_eq!(
            serial, parallel,
            "parallel pass A must be byte-identical to the serial path"
        );
        assert!(
            parallel_scan_enabled(70),
            "70 candidates cross the threshold"
        );
        assert!(!parallel_scan_enabled(64), "64 candidates stay serial");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hit_markers_distinguish_phrase_term_and_fragment_hits() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha beta\n压缩文档的完整性\n",
        )
        .unwrap();

        // Whole-query phrase hit: '>>'.
        let phrase = run_overflow_search(&dir, &params("alpha beta")).unwrap();
        assert!(phrase.contains("1>> alpha beta"), "{phrase}");

        // Caller-typed term hit: '>t'.
        let term = run_overflow_search(&dir, &params("alpha")).unwrap();
        assert!(term.contains("1>t alpha beta"), "{term}");

        // Derived CJK bigram fragment only: '>b' (the phrase as typed is
        // absent from the line).
        let fragment = run_overflow_search(&dir, &params("压缩的文档")).unwrap();
        assert!(fragment.contains("2>b 压缩文档的完整性"), "{fragment}");

        // Context lines render with two spaces in the marker column.
        assert!(fragment.contains("1   alpha beta"), "{fragment}");

        // The footer legend is appended verbatim.
        let legend = "markers: >> whole-query phrase hit, >t typed-term hit, >b CJK-fragment hit (the phrase may be absent — verify with read_file), two spaces = context line; matching ignores case by default, so a hit may differ in casing from the query";
        for out in [&phrase, &term, &fragment] {
            assert!(out.contains(legend), "footer legend missing:\n{out}");
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn search_no_matches_reports_cleanly() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let out = run_overflow_search(&dir, &params("zzz_absent")).unwrap();
        assert!(out.contains("No matches found"), "clean miss: {out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn search_missing_archive_roots_are_skipped() {
        let dir = make_temp_dir(); // empty directory: no roots exist
        let out = run_overflow_search(&dir, &params("foo")).unwrap();
        assert!(out.contains("No matches found"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn multi_term_query_ranks_full_coverage_above_single_term() {
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        // Frequent single-term hits must not outrank a shorter file covering the phrase.
        fs::write(tool_dir.join("alpha-only.txt"), &"alpha token\n".repeat(30)).unwrap();
        fs::write(
            tool_dir.join("both.txt"),
            "alpha beta\nalpha beta tail\nunrelated\n",
        )
        .unwrap();

        let mut p = params("alpha beta");
        p.context_lines = 0;
        p.max_results = 10;
        let out = run_overflow_search(&dir, &p).unwrap();
        let both_pos = out.find("both.txt").expect("both.txt must appear");
        let alpha_only_pos = out.find("alpha-only.txt").expect("alpha-only must appear");
        assert!(
            both_pos < alpha_only_pos,
            "multi-term coverage must rank first:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn flood_does_not_starve_minority_roots() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            &"alpha history\n".repeat(100),
        )
        .unwrap();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(tool_dir.join("a.txt"), &"alpha tool\n".repeat(100)).unwrap();
        let folded_dir = dir.join("folded-tool-groups");
        fs::create_dir_all(&folded_dir).unwrap();
        fs::write(folded_dir.join("a.md"), &"alpha folded\n".repeat(100)).unwrap();
        let note_dir = dir.join("internal-note-overflow");
        fs::create_dir_all(&note_dir).unwrap();
        fs::write(note_dir.join("a.md"), "alpha unique-marker\n").unwrap();

        let mut p = params("alpha");
        p.max_results = 5;
        p.context_lines = 0;
        let out = run_overflow_search(&dir, &p).unwrap();

        // Symmetric floods rotate across roots, and the low-volume note archive
        // must stay visible under the same tiny budget.
        let sections = out.matches("match(es) in").count();
        assert_eq!(sections, 4, "all four hit roots visible: {out}");
        assert!(
            out.contains("unique-marker"),
            "minority root visible: {out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn capped_root_absorbs_leftover_budget_when_others_exhausted() {
        // Identical lines across roots collapse to the raw tool-output source;
        // that surviving source must still use the full result budget.
        let dir = make_temp_dir();
        fs::write(dir.join("overflow-history.md"), "alpha\n").unwrap();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(tool_dir.join("noisy.txt"), &"alpha\n".repeat(200)).unwrap();
        let folded_dir = dir.join("folded-tool-groups");
        fs::create_dir_all(&folded_dir).unwrap();
        fs::write(folded_dir.join("a.md"), "alpha\n").unwrap();

        let mut p = params("alpha");
        p.context_lines = 0;
        p.max_results = 10;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("[archive search] showed 10 matching line(s)"),
            "full budget must be used once minority roots are spent:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn two_capped_roots_share_the_leftover_budget() {
        // Cross-root duplicates collapse before selection. The surviving
        // high-volume source must share the answer with the sparse source
        // and still fill the requested budget.
        let dir = make_temp_dir();
        fs::write(dir.join("overflow-history.md"), &"alpha\n".repeat(100)).unwrap();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(tool_dir.join("noisy.txt"), &"alpha\n".repeat(100)).unwrap();
        for (sub, name) in [
            ("folded-tool-groups", "a.md"),
            ("internal-note-overflow", "a.md"),
            ("tool-overflow", "a.txt"),
        ] {
            let root = dir.join(sub);
            fs::create_dir_all(&root).unwrap();
            fs::write(root.join(name), "alpha minority-marker\n").unwrap();
        }

        let mut p = params("alpha");
        p.context_lines = 0;
        p.max_results = 40;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("[archive search] showed 40 matching line(s)"),
            "two capped roots must keep draining until the budget is used:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn phrase_pattern_line_earns_exact_bonus() {
        // Regression: a line matching the whole query "alpha beta" matches the
        // phrase pattern AND both term patterns. Patterns are pid-ordered with
        // the phrase last, so inspecting only `matched[0]` (always a plain
        // term) made the exact-phrase bonus dead code; every matched pid must
        // be scanned.
        let mut p = params("alpha beta");
        p.case_sensitive = false;
        let patterns = build_patterns(&p).unwrap();
        let mut whole: Vec<usize> = Vec::new();
        for (pid, pat) in patterns.iter().enumerate() {
            if pat.regex.is_match("alpha beta") {
                whole.push(pid);
            }
        }
        assert!(
            line_has_exact_phrase_bonus(&patterns, &whole),
            "whole-query line must earn the phrase bonus"
        );
        let mut single: Vec<usize> = Vec::new();
        for (pid, pat) in patterns.iter().enumerate() {
            if pat.regex.is_match("alpha") {
                single.push(pid);
            }
        }
        assert!(
            !line_has_exact_phrase_bonus(&patterns, &single),
            "a lone term line must not earn the phrase bonus"
        );
    }

    #[test]
    fn word_boundary_bonus_survives_scan_time_scoring() {
        // Whole-word and lead-proximity bonuses must contribute to the scan-time
        // local score: without the whole-word bonus, the early substring hit wins.
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        // Line 1: whole-word "alpha" with a large lead (40 chars) -> lead bonus
        // 0, whole-word bonus +2. Line 2: substring "xxalpha" -> lead bonus
        // ~1.9, no whole-word bonus.
        fs::write(
            tool_dir.join("words.txt"),
            format!("{}alpha\nxxalpha\n", "a ".repeat(20)),
        )
        .unwrap();

        let mut p = params("alpha");
        p.scope = SearchScope::ToolOutputs;
        p.context_lines = 0;
        p.max_results = 1;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("1>t a "),
            "whole-word line must win the single slot:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zero_max_results_clamps_to_at_least_one() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("foo");
        p.max_results = 0;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            !out.contains("No matches found"),
            "degenerate max_results=0 must not hide real matches:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_file_pattern_is_ignored() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("foo");
        p.file_pattern = Some("");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("20260804T140000Z-execute_command-deadbeef.txt"),
            "an empty file_pattern must not filter out directory-root files:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn symlink_cycle_terminates() {
        use std::os::unix::fs::symlink;
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(tool_dir.join("needle.txt"), "alpha needle\n").unwrap();
        // A self-referential directory symlink must be ignored during enumeration.
        symlink(&tool_dir, tool_dir.join("loop")).unwrap();
        let mut p = params("needle");
        p.scope = SearchScope::ToolOutputs;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("needle.txt"),
            "search must terminate and still find hits:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn repetitive_log_cannot_occupy_whole_answer() {
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(
            tool_dir.join("huge-log.txt"),
            &"spam spam spam\n".repeat(500),
        )
        .unwrap();
        fs::write(tool_dir.join("small-note.txt"), "spam context survivor\n").unwrap();

        let mut p = params("spam");
        p.scope = SearchScope::ToolOutputs;
        p.context_lines = 0;
        p.max_results = 50;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("small-note.txt"),
            "smaller file survives: {out}"
        );
        assert!(
            out.contains("not shown"),
            "per-file cap hides surplus lines: {out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn footer_reports_shown_and_hidden_totals() {
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(tool_dir.join("big.txt"), &"needle\n".repeat(80)).unwrap();

        let mut p = params("needle");
        p.scope = SearchScope::ToolOutputs;
        p.context_lines = 0;
        p.max_results = 10;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("[archive search] showed "),
            "footer present: {out}"
        );
        assert!(
            out.contains("(corpus total 80"),
            "hidden-vs-total accounted: {out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn regex_mode_single_pattern_passthrough() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params(r"foo \w+ \d");
        p.is_regex = true;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("foo line 1"), "regex matches: {out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn invalid_regex_surfaces_error() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("(unclosed");
        p.is_regex = true;
        let err = run_overflow_search(&dir, &p).unwrap_err();
        assert!(err.contains("Invalid regex"), "{err}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn oversized_multibyte_output_stops_at_budget_without_panicking() {
        // Regression: archived content is arbitrary UTF-8 while MAX_OUTPUT_CHARS
        // is a byte cap. Rendering must stop at whole-line boundaries instead of
        // cutting a string mid-codepoint (the release profile aborts) or cutting
        // away matches that the footer already counted as shown.
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        // One matching line per file, each longer than the per-line window; the
        // CJK payload straddles the byte cap regardless of gutter width.
        for index in 0..MAX_SNIPPETS_PER_FILE + 4 {
            let line = format!("needle {index} {}\n", "好".repeat(1_000));
            fs::write(tool_dir.join(format!("wide-{index:02}.txt")), line).unwrap();
        }

        let mut p = params("needle");
        p.scope = SearchScope::ToolOutputs;
        p.context_lines = 0;
        p.max_results = MAX_MATCHES;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("output truncated at character limit"),
            "test must exercise the budget stop:\n{out}"
        );
        let shown = shown_count(&out);
        assert!(shown >= 1, "at least one windowed line must render:\n{out}");
        assert_eq!(
            shown,
            rendered_marker_lines(&out),
            "reported shown count must match the rendered markers:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn archive_search_covers_summary_source_records() {
        // The incremental-summary path archives the removed span *only* under
        // summary-sources/ (plain compression writes overflow-history.md
        // instead), so without that root the originals behind a compressed
        // summary were unreachable from this tool. It holds original folded
        // messages, hence the history side of the scope split.
        let dir = make_temp_dir();
        let source_dir = dir.join("summary-sources");
        fs::create_dir_all(&source_dir).unwrap();
        let record = serde_json::json!({
            "role": "user",
            "content": "incremental_source_keyword: keep the original wording",
        });
        fs::write(source_dir.join("deadbeef.jsonl"), format!("{record}\n")).unwrap();

        for scope in [SearchScope::All, SearchScope::History] {
            let mut p = params("incremental_source_keyword");
            p.scope = scope;
            let out = run_overflow_search(&dir, &p).unwrap();
            assert!(
                out.contains("summary-sources/deadbeef.jsonl"),
                "{scope:?} must search summary source records:\n{out}"
            );
            assert!(out.contains("incremental_source_keyword"), "{out}");
        }
        let mut p = params("incremental_source_keyword");
        p.scope = SearchScope::ToolOutputs;
        assert!(
            run_overflow_search(&dir, &p)
                .unwrap()
                .contains("No matches found"),
            "tool_outputs keeps skipping original messages"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn windowed_long_line_keeps_the_match_visible() {
        // Regression: one unbounded line used to be emitted whole, and the
        // output cap then cut it from the front — removing the very term that
        // matched while still counting the line as shown.
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        let line = format!(
            "{}needle_tail_keyword{}\n",
            "x".repeat(20_000),
            "y".repeat(20_000)
        );
        fs::write(tool_dir.join("long.txt"), line).unwrap();

        let mut p = params("needle_tail_keyword");
        p.scope = SearchScope::ToolOutputs;
        p.context_lines = 0;
        p.max_results = 1;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("needle_tail_keyword"),
            "the matched term must stay inside the window:\n{out}"
        );
        assert!(out.contains('…'), "elision must be marked:\n{out}");
        assert!(
            !out.contains(&"x".repeat(MAX_RENDERED_LINE_CHARS + 1)),
            "line must be windowed, not emitted whole:\n{out}"
        );
        assert!(
            !out.contains(&"y".repeat(MAX_RENDERED_LINE_CHARS + 1)),
            "line must be windowed, not emitted whole:\n{out}"
        );
        assert_eq!(shown_count(&out), 1, "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn per_file_ceiling_lifts_when_no_other_file_has_candidates() {
        // Regression: the twelfth line used to be the last reachable one from a
        // single file even with max_results=200, and the hint merely suggested
        // raising a budget that could not expose the surplus.
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        let body: String = (1..=MAX_SNIPPETS_PER_FILE + 1)
            .map(|index| format!("needle line {index}\n"))
            .collect();
        fs::write(tool_dir.join("many.txt"), body).unwrap();

        let mut p = params("needle");
        p.scope = SearchScope::ToolOutputs;
        p.context_lines = 0;
        p.max_results = MAX_MATCHES;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains(&format!("needle line {}", MAX_SNIPPETS_PER_FILE + 1)),
            "a line past the old per-file ceiling must be reachable:\n{out}"
        );
        assert_eq!(shown_count(&out), MAX_SNIPPETS_PER_FILE + 1, "{out}");
        assert!(!out.contains("not shown"), "nothing is hidden here:\n{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zero_hit_search_reports_terms_and_retry_hints() {
        // A bare "No matches found" reads like proof of absence; the answer must
        // say what was searched and how to widen the search.
        let dir = make_temp_dir();
        seed_archive(&dir);
        let out = run_overflow_search(&dir, &params("zzz_absent")).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        assert!(out.contains("file(s) were searched"), "{out}");
        assert!(out.contains("'zzz_absent'"), "{out}");
        assert!(out.contains("case_sensitive=false"), "{out}");
        assert!(!out.contains("Matching ignored case"), "{out}");
        assert!(!out.contains("Nothing was scanned"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zero_hit_suggests_widening_match_scope_and_pattern() {
        // A zero hit under a narrowing control is not evidence of absence: the
        // answer names the one edit that widens this result, for each control
        // that was actually narrowing, and stays silent otherwise.
        let dir = make_temp_dir();
        seed_archive(&dir);
        let search =
            |args: &Value| run_overflow_search(&dir, &parse_search_params(args).unwrap()).unwrap();
        let phrase = search(&serde_json::json!({"query": "zzz_absent", "match": "phrase"}));
        assert!(
            phrase.contains("Retry with match=any to find lines sharing these words."),
            "{phrase}"
        );
        assert!(!phrase.contains("holding any term"), "{phrase}");
        let all = search(&serde_json::json!({"query": "zzz_absent", "match": "all"}));
        assert!(
            all.contains("Retry with match=any to find lines holding any term."),
            "{all}"
        );
        assert!(!all.contains("sharing these words"), "{all}");
        let scoped = search(&serde_json::json!({"query": "zzz_absent", "scope": "history"}));
        assert!(
            scoped.contains("Retry with scope=all to search every archive root."),
            "{scoped}"
        );
        // The pattern rung needs a filter that excluded something yet left a
        // file to scan: a pattern that excludes everything reports "Nothing
        // was scanned" instead, from the earlier branch.
        let patterned =
            search(&serde_json::json!({"query": "zzz_absent", "file_pattern": "*.txt"}));
        assert!(
            patterned.contains("Retry without file_pattern to search the 5 excluded file(s)."),
            "{patterned}"
        );
        // The rungs stack when several controls narrow at once. Under
        // tool_outputs the pattern leaves only the read_file snapshot, so the
        // other tool snapshot, the folded group and the internal note count as
        // the three excluded files.
        let stacked = search(&serde_json::json!({
            "query": "zzz_absent",
            "match": "all",
            "scope": "tool_outputs",
            "file_pattern": "*read_file*",
        }));
        assert!(
            stacked.contains("Retry with match=any to find lines holding any term.")
                && stacked.contains("Retry with scope=all to search every archive root.")
                && stacked.contains("Retry without file_pattern to search the 3 excluded file(s)."),
            "{stacked}"
        );
        // Nothing to widen: the default match mode, the full scope, and a
        // pattern that excluded nothing produce no rung at all.
        let plain = search(&serde_json::json!({"query": "zzz_absent"}));
        assert!(!plain.contains("Retry with match="), "{plain}");
        assert!(!plain.contains("Retry with scope="), "{plain}");
        assert!(!plain.contains("Retry without file_pattern"), "{plain}");
        let kept = search(&serde_json::json!({"query": "zzz_absent", "file_pattern": "**"}));
        assert!(!kept.contains("Retry without file_pattern"), "{kept}");
        // A regex has no phrase/all ladder to climb down from.
        let regex = search(&serde_json::json!({"query": "zzz_absent", "is_regex": true}));
        assert!(!regex.contains("Retry with match="), "{regex}");
        // The `kind` rung belongs to the footer and is not repeated in the body.
        let kind = search(&serde_json::json!({"query": "zzz_absent", "kind": "evidence"}));
        assert_eq!(occurrences(&kind, "retry with kind=all"), 1, "{kind}");
        assert_eq!(occurrences(&kind, "Retry with kind="), 0, "{kind}");
        // With no matching line there is no listed path to open, so the
        // read_file hint is withheld from the footer.
        assert!(!plain.contains(SURROUNDING_CONTEXT_HINT), "{plain}");
        assert!(!stacked.contains(SURROUNDING_CONTEXT_HINT), "{stacked}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zero_hit_reports_the_effective_matching_mode() {
        // A zero hit means different things under the two matching modes: with
        // case-insensitive matching it also rules out every other casing, so the
        // answer must state which mode produced it instead of leaving the
        // caller to guess how strong the absence is.
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("zzz_absent");
        p.case_sensitive = false;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        assert!(
            out.contains("Matching ignored case"),
            "a case-insensitive zero hit must say so: {out}"
        );
        assert!(!out.contains("case_sensitive=false"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zero_hit_omits_the_casing_note_for_a_query_without_letters() {
        // This CJK query has no casing to vary, so a casing note would add noise.
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("压缩文档");
        p.case_sensitive = false;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        assert!(!out.contains("Matching ignored case"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zero_hit_omits_the_casing_note_in_regex_mode() {
        // A raw regex can carry an inline `(?-i)` flag that turns case folding
        // off for part of it, so the effective mode is not derivable from the
        // parameter alone. Claiming the archive holds no other casing would be
        // a false absence claim, so regex mode stays silent.
        let dir = make_temp_dir();
        seed_archive(&dir);
        let mut p = params("zzz_absent.*");
        p.is_regex = true;
        p.case_sensitive = false;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        assert!(!out.contains("Matching ignored case"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn regex_inline_case_flag_overrides_the_tool_level_default() {
        // The tool description tells the caller that regex patterns follow the
        // `case_sensitive` flag, which is only true while the pattern does not
        // set its own case flag. Pin the precedence here so the description and
        // the zero-hit wording stay in step with the engine.
        let re = compile_pattern("(?-i)Foo", true, false).unwrap();
        assert!(
            !re.is_match("FOO"),
            "an inline `(?-i)` must win over the tool-level case-insensitive default"
        );
        let re = compile_pattern("(?i)Foo", true, true).unwrap();
        assert!(
            re.is_match("FOO"),
            "an inline `(?i)` must win over the tool-level case-sensitive default"
        );
    }

    #[test]
    fn unscanned_archive_reports_probed_roots() {
        // Nothing reachable: say so explicitly instead of implying that the
        // archived content does not exist.
        let dir = make_temp_dir();
        fs::create_dir_all(dir.join("tool-overflow-compressed")).unwrap();
        let mut p = params("foo");
        p.file_pattern = Some("*absent*");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        assert!(out.contains("Nothing was scanned"), "{out}");
        assert!(out.contains("file_pattern '*absent*'"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn footer_counts_match_rendered_markers() {
        // Every line reported as shown must really be present, in each regime:
        // budget-limited, per-file-limited, and context-expanded.
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(tool_dir.join("big.txt"), "needle\n".repeat(80)).unwrap();
        fs::write(tool_dir.join("other.txt"), "needle\n".repeat(40)).unwrap();

        for (max_results, context_lines) in [(10usize, 0usize), (50, 2), (MAX_MATCHES, 1)] {
            let mut p = params("needle");
            p.scope = SearchScope::ToolOutputs;
            p.context_lines = context_lines;
            p.max_results = max_results;
            let out = run_overflow_search(&dir, &p).unwrap();
            assert_eq!(
                shown_count(&out),
                rendered_marker_lines(&out),
                "max_results={max_results} context_lines={context_lines}:\n{out}"
            );
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ascii_only_query_gains_no_derived_patterns() {
        // Regression guard for the CJK expansion: an ASCII query must still
        // produce exactly the pattern set it produced before expansion existed.
        let patterns = build_patterns(&params("foo bar")).unwrap();
        let summary: Vec<(&str, Option<usize>, f64)> = patterns
            .iter()
            .map(|p| (p.source.as_str(), p.term_id, p.weight))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("foo", Some(0), 1.0),
                ("bar", Some(1), 1.0),
                ("foo bar", None, 1.0),
            ],
            "ASCII query pattern set changed"
        );
    }

    #[test]
    fn regex_query_gains_no_cjk_expansion() {
        // Expansion is a literal-mode recall aid: a regex query must keep its
        // single caller-authored pattern (build_patterns returns early).
        let mut p = params("压缩.文档");
        p.is_regex = true;
        let patterns = build_patterns(&p).unwrap();
        assert_eq!(patterns.len(), 1, "regex query gained derived patterns");
        assert_eq!(patterns[0].source, "压缩.文档");
        assert!(!is_derived_pattern(&patterns[0]));
    }

    #[test]
    fn cjk_run_boundaries_follow_is_cjk() {
        // Hangul is written with spaces, so Korean text is not a CJK run and
        // falls back to plain whitespace terms.
        let hangul = build_patterns(&params("문서")).unwrap();
        assert!(
            !hangul.iter().any(is_derived_pattern),
            "Hangul must not expand"
        );
        // Kana has no inter-word spaces either, so it does expand.
        let kana = build_patterns(&params("ドキュメント")).unwrap();
        assert!(kana.iter().any(is_derived_pattern), "kana run must expand");
        // Non-CJK characters break a run and a 2-character run has no useful
        // bigram, so only the 3-character run contributes here.
        let mixed = build_patterns(&params("压缩的abc文档")).unwrap();
        let derived: Vec<&str> = mixed
            .iter()
            .filter(|p| is_derived_pattern(p))
            .map(|p| p.source.as_str())
            .collect();
        assert_eq!(derived, vec!["压缩", "缩的"], "run split or short-run leak");
    }

    #[test]
    fn cjk_query_recalls_text_with_function_words_elided() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            "## User\n部署时需要保证压缩文档的完整性\n",
        )
        .unwrap();
        // "压缩的文档" is a single literal term, so without bigram expansion it can
        // never match this line: the archive never holds the phrase as typed.
        let out = run_overflow_search(&dir, &params("压缩的文档")).unwrap();
        assert!(out.contains("压缩文档的完整性"), "{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cjk_literal_run_outranks_a_bigram_only_line() {
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(tool_dir.join("literal-run.txt"), "这里讨论压缩的文档结构\n").unwrap();
        fs::write(
            tool_dir.join("bigram-only.txt"),
            "文档目录与压缩无关的说明\n",
        )
        .unwrap();
        let out = run_overflow_search(&dir, &params("压缩的文档")).unwrap();
        let literal_at = out
            .find("literal-run.txt")
            .expect("the file holding the full run must be shown");
        let bigram_at = out
            .find("bigram-only.txt")
            .expect("the fragment-only file must still be reachable");
        assert!(
            literal_at < bigram_at,
            "the full run must rank above a shared fragment:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn typed_hit_in_one_file_does_not_hide_fragment_only_evidence_in_another() {
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        fs::write(tool_dir.join("typed.txt"), "这里讨论压缩的文档结构\n").unwrap();
        fs::write(tool_dir.join("fragment.txt"), "文档管理办法\n").unwrap();

        let out = run_overflow_search(&dir, &params("压缩的文档")).unwrap();

        assert!(
            out.contains("typed.txt"),
            "typed evidence is missing:\n{out}"
        );
        assert!(
            out.contains("fragment.txt") && out.contains("文档管理办法"),
            "a typed hit in another file must not suppress fragment recall:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn single_bigram_line_is_gated_only_when_typed_hits_exist() {
        let dir = make_temp_dir();
        fs::write(
            dir.join("overflow-history.md"),
            "这里讨论压缩的文档结构\n文档管理办法\n压缩文档的完整性\n",
        )
        .unwrap();
        // Typed hit present: the lone-fragment line is gated, while the
        // corroborated multi-fragment line survives next to it.
        let out = run_overflow_search(&dir, &params("压缩的文档")).unwrap();
        assert!(out.contains("这里讨论压缩的文档结构"), "{out}");
        assert!(
            out.contains("2   文档管理办法"),
            "single-fragment line must render as context only, not a match:\n{out}"
        );
        assert!(out.contains("压缩文档的完整性"), "{out}");
        // No typed hit anywhere: the recall fallback keeps the lone fragment.
        let out = run_overflow_search(&dir, &params("压缩掉的文档")).unwrap();
        assert!(
            out.contains("文档管理办法"),
            "recall fallback must keep it:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cjk_bigram_hit_keeps_the_matching_text_inside_the_window() {
        let dir = make_temp_dir();
        // 800 filler characters push the match past MAX_RENDERED_LINE_CHARS, so
        // the excerpt is windowed; the bigram that matched must stay visible,
        // exactly like a literal term hit does.
        let filler = "无关内容".repeat(200);
        fs::write(
            dir.join("overflow-history.md"),
            format!("## User\n{filler}压缩文档的完整性校验\n"),
        )
        .unwrap();
        let out = run_overflow_search(&dir, &params("压缩的文档")).unwrap();
        assert!(out.contains('…'), "long line must be windowed:\n{out}");
        assert!(
            out.contains("压缩文档"),
            "the matching run must survive windowing:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn short_cjk_runs_gain_no_bigram_expansion() {
        // A one-character run has no bigram; a two-character run's only bigram
        // is the run itself.
        let patterns = build_patterns(&params("压缩 文档 的")).unwrap();
        let derived: Vec<&str> = patterns
            .iter()
            .filter(|p| is_derived_pattern(p))
            .map(|p| p.source.as_str())
            .collect();
        assert!(derived.is_empty(), "unexpected expansion: {derived:?}");
    }

    #[test]
    fn cjk_expansion_is_deduplicated_and_capped() {
        // Repeating one ten-character block reuses the same adjacent pairs, so
        // only ten distinct bigrams appear no matter how long the query grows.
        let repeated = "一二三四五六七八九十".repeat(4);
        let patterns = build_patterns(&params(&repeated)).unwrap();
        let derived = patterns.iter().filter(|p| is_derived_pattern(p)).count();
        assert_eq!(derived, 10, "repeated pairs must be deduplicated");

        // Forty distinct consecutive Han code points yield 39 distinct bigrams,
        // which the cap trims: the derived-pattern fan-out must not scale with
        // query length.
        let distinct: String = (0x4E00u32..0x4E00 + 40)
            .filter_map(char::from_u32)
            .collect();
        let patterns = build_patterns(&params(&distinct)).unwrap();
        let derived = patterns.iter().filter(|p| is_derived_pattern(p)).count();
        assert_eq!(derived, MAX_CJK_BIGRAMS, "expansion must stop at the cap");
    }

    #[test]
    fn zero_hit_cjk_answer_reports_the_expansion_separately() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        let out = run_overflow_search(&dir, &params("压缩的文档")).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        assert!(
            out.contains("terms: '压缩的文档'; 4 derived CJK bigram pattern(s) also came up empty"),
            "the typed term is listed and the expansion disclosed separately:\n{out}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn full_coverage_line_outranks_rare_single_term_line() {
        // A full-cover line must beat an early whole-word hit in this fixture,
        // even though both of its typed matches are substrings.
        let p = params("alpha beta");
        let query = CompiledQuery::compile(&p).unwrap();
        let (pair, _, _) = compute_hits("xxalpha y xxbeta\n", &query);
        let (single, _, _) = compute_hits("alpha\n", &query);
        // Pair line: alpha lead 1.9 + beta lead 1.4 (both substrings, no
        // whole-word) + full coverage 3.0 + proximity over the 5-char gap
        // 1.875 = 8.175. Single line: whole-word 2.0 + lead 2.0 = 4.0.
        assert!(
            (pair[0].local_score - 8.175).abs() < 1e-9,
            "{}",
            pair[0].local_score
        );
        assert!(
            (single[0].local_score - 4.0).abs() < 1e-9,
            "{}",
            single[0].local_score
        );
        assert!(
            pair[0].local_score > single[0].local_score + FULL_COVERAGE_LINE_BONUS,
            "full cover must win by more than the bonus itself"
        );
    }

    #[test]
    fn nearby_terms_outrank_scattered_terms() {
        // Same terms, no exact phrase either way: the line with the terms
        // close together must outrank the line with them scattered.
        let p = params("alpha beta");
        let query = CompiledQuery::compile(&p).unwrap();
        let (near, _, _) = compute_hits("alpha x beta\n", &query);
        let far_line = format!("alpha {}beta\n", "y ".repeat(30));
        let (far, _, _) = compute_hits(&far_line, &query);
        assert!(
            near[0].local_score > far[0].local_score,
            "near ({}) must beat far ({})",
            near[0].local_score,
            far[0].local_score
        );
    }

    #[test]
    fn cjk_expansion_samples_head_and_tail() {
        // 39 distinct bigrams capped to 24: head truncation would keep only
        // indices 0..24 and silently drop recall for the query tail, so the
        // survivors must span the whole query in order.
        let distinct: String = (0x4E00u32..0x4E00 + 40)
            .filter_map(char::from_u32)
            .collect();
        let all: Vec<String> = distinct
            .chars()
            .collect::<Vec<char>>()
            .windows(2)
            .map(|pair| pair.iter().collect())
            .collect();
        let patterns = build_patterns(&params(&distinct)).unwrap();
        let sampled: Vec<usize> = patterns
            .iter()
            .filter(|p| is_derived_pattern(p))
            .map(|p| all.iter().position(|b| b == &p.source).unwrap())
            .collect();
        assert_eq!(sampled.len(), MAX_CJK_BIGRAMS);
        assert_eq!(sampled[0], 0, "the head bigram must survive");
        let max_index = *sampled.iter().max().unwrap();
        assert!(
            max_index >= 30,
            "sampling must reach the query tail, got max index {max_index}"
        );
        let mut ordered = sampled.clone();
        ordered.sort_unstable();
        assert_eq!(sampled, ordered, "sampling must keep query order");
    }

    #[test]
    fn unknown_scope_surfaces_an_error() {
        // A typo'd scope must fail loudly with the valid values, never
        // silently widen to the full corpus.
        let args = serde_json::json!({"query": "x", "scope": "bogus"});
        let err = parse_search_params(&args)
            .err()
            .expect("unknown scope must be rejected");
        assert!(err.contains("Invalid scope"), "{err}");
        assert!(err.contains("'all'"), "{err}");
        for valid in ["all", "history", "tool_outputs"] {
            let args = serde_json::json!({"query": "x", "scope": valid});
            assert!(parse_search_params(&args).is_ok(), "{valid}");
        }
        let args = serde_json::json!({"query": "x"});
        assert_eq!(parse_search_params(&args).unwrap().scope, SearchScope::All);
    }

    #[test]
    fn recency_breaks_equal_score_ties() {
        // Identical content, distinct mtimes: the newer archive file must be
        // listed first when scores tie.
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        let old_path = tool_dir.join("old.md");
        let new_path = tool_dir.join("new.md");
        fs::write(&old_path, "alpha marker\n").unwrap();
        fs::write(&new_path, "alpha marker\n").unwrap();
        let old_time = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000);
        let new_time = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(2_000);
        fs::File::options()
            .write(true)
            .open(&old_path)
            .unwrap()
            .set_modified(old_time)
            .unwrap();
        fs::File::options()
            .write(true)
            .open(&new_path)
            .unwrap()
            .set_modified(new_time)
            .unwrap();
        let out = run_overflow_search(&dir, &params("alpha marker")).unwrap();
        let new_at = out.find("new.md").expect("newer file shown:\n{out}");
        let old_at = out.find("old.md").expect("older file shown:\n{out}");
        assert!(new_at < old_at, "newer file must come first:\n{out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn budget_exhaustion_retries_without_context_lines() {
        // Twenty files with long surrounding lines: rendering with context
        // cannot fit, so the answer must fall back to bare matches (showing
        // all of them) and say so — instead of truncating mid-list.
        let dir = make_temp_dir();
        let tool_dir = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tool_dir).unwrap();
        for i in 0..20 {
            let filler = "x".repeat(440);
            fs::write(
                tool_dir.join(format!("f{i:02}.md")),
                format!("{filler}\n{filler}\nneedle {filler}\n{filler}\n{filler}\n"),
            )
            .unwrap();
        }
        let mut p = params("needle");
        p.context_lines = 2;
        p.max_results = 200;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("context lines were dropped to fit more matches"),
            "fallback must be disclosed:\n{out}"
        );
        assert_eq!(shown_count(&out), 20, "all bare matches must fit:\n{out}");
        assert_eq!(
            shown_count(&out),
            rendered_marker_lines(&out),
            "accounting must match rendered markers:\n{out}"
        );
        // Control: asking for bare matches directly shows the same lines
        // with no fallback note.
        p.context_lines = 0;
        let bare = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(shown_count(&bare), 20, "control must show all:\n{bare}");
        assert!(
            !bare.contains("context lines were dropped"),
            "no fallback happened, no note expected:\n{bare}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unicode_word_boundary_denies_fragment_bonus() {
        // The word character `é` prevents a whole-word bonus for `caf` in `café`;
        // a following space in `caf bar` permits the bonus.
        let p = params("caf");
        let query = CompiledQuery::compile(&p).unwrap();
        let (fragment, _, _) = compute_hits("café x\n", &query);
        let (whole, _, _) = compute_hits("caf bar\n", &query);
        assert!(
            (fragment[0].local_score - 2.0).abs() < 1e-9,
            "lead bonus only: {}",
            fragment[0].local_score
        );
        assert!(
            (whole[0].local_score - 4.0).abs() < 1e-9,
            "whole-word plus lead: {}",
            whole[0].local_score
        );
    }

    #[test]
    fn kind_evidence_recovers_originals_archived_only_by_incremental_summary() {
        // The incremental-summary path archives the removed span *only* under
        // summary-sources/. The documented recipe for a recent original result
        // is `order:'recent', kind:'evidence', match:'phrase'`, so classifying
        // that root as derived only turned every such original into a false
        // zero hit.
        let dir = make_temp_dir();
        let source_dir = dir.join("summary-sources");
        fs::create_dir_all(&source_dir).unwrap();
        let wording = "please keep the retry budget at three attempts";
        let record = serde_json::json!({"role": "user", "content": wording});
        fs::write(source_dir.join("deadbeef.jsonl"), format!("{record}\n")).unwrap();
        let args = serde_json::json!({
            "query": wording,
            "order": "recent",
            "kind": "evidence",
            "match": "phrase",
            "context_lines": 0,
        });
        let out = run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap();
        assert_eq!(shown_count(&out), 1, "{out}");
        assert!(out.contains("summary-sources/deadbeef.jsonl"), "{out}");
        assert!(out.contains(wording), "{out}");
        assert!(out.contains("kind=evidence"), "{out}");
        // No regression for the derived view: the same root stays reachable.
        let mut derived = args.clone();
        derived["kind"] = "derived".into();
        let out = run_overflow_search(&dir, &parse_search_params(&derived).unwrap()).unwrap();
        assert_eq!(shown_count(&out), 1, "{out}");
        assert!(out.contains(wording), "{out}");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn history_scope_includes_preserved_user_turns_but_not_images() {
        let dir = make_temp_dir();
        for (root, file, body) in [
            (
                "user-overflow-preserved",
                "turn.md",
                "preserved_user_keyword original wording\n",
            ),
            (
                "image-overflow-preserved",
                "shot.md",
                "preserved_image_keyword context\n",
            ),
            (
                "tool-overflow-compressed",
                "run.txt",
                "preserved_tool_keyword output\n",
            ),
        ] {
            fs::create_dir_all(dir.join(root)).unwrap();
            fs::write(dir.join(root).join(file), body).unwrap();
        }
        let mut p = params("preserved_user_keyword");
        p.scope = SearchScope::History;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("user-overflow-preserved/turn.md"), "{out}");
        assert!(out.contains("files scanned 1"), "{out}");
        // Images stay exclusive to scope=all; tool outputs stay out of history.
        p.query = "preserved_image_keyword";
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        p.query = "preserved_tool_keyword";
        assert!(
            run_overflow_search(&dir, &p)
                .unwrap()
                .contains("No matches found")
        );
        // scope=all still covers both preserved roots.
        p.query = "preserved_image_keyword";
        p.scope = SearchScope::All;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("image-overflow-preserved/shot.md"), "{out}");
        // tool_outputs is unchanged: neither preserved root is searched.
        p.query = "preserved_user_keyword";
        p.scope = SearchScope::ToolOutputs;
        assert!(
            run_overflow_search(&dir, &p)
                .unwrap()
                .contains("No matches found")
        );
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn file_pattern_double_star_crosses_directories_and_classes_are_rejected() {
        let dir = make_temp_dir();
        let deep = dir.join("context-checkpoints/a/b/c");
        fs::create_dir_all(&deep).unwrap();
        fs::write(deep.join("target.md"), "deep_target_keyword checkpoint\n").unwrap();
        fs::create_dir_all(dir.join("tool-overflow-compressed")).unwrap();
        fs::write(
            dir.join("tool-overflow-compressed/other.md"),
            "deep_target_keyword tool\n",
        )
        .unwrap();
        let mut p = params("deep_target_keyword");
        p.context_lines = 0;
        p.file_pattern = Some("**/target.md");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("context-checkpoints/a/b/c/target.md"), "{out}");
        assert!(!out.contains("other.md"), "{out}");
        assert!(out.contains("files scanned 1"), "{out}");
        // A class or brace group is a parameter error, never a silent miss.
        for pattern in ["f[0-9].txt", "*.{md,txt}", "[!a]*"] {
            let args = serde_json::json!({"query": "x", "file_pattern": pattern});
            let err = parse_search_params(&args).err().unwrap();
            assert!(err.contains("Invalid file_pattern"), "{pattern}: {err}");
            assert!(err.contains("not supported"), "{pattern}: {err}");
            // Direct callers get the same error instead of an empty corpus.
            let mut p = params("deep_target_keyword");
            p.file_pattern = Some(pattern);
            let err = run_overflow_search(&dir, &p).unwrap_err();
            assert!(err.contains("Invalid file_pattern"), "{pattern}: {err}");
        }
        // `?` still matches exactly one character.
        let mut p = params("deep_target_keyword");
        p.context_lines = 0;
        p.file_pattern = Some("targe?.md");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("a/b/c/target.md"), "{out}");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn unreadable_candidates_are_disclosed_even_when_lines_match() {
        // Absence claims rest on what was actually read, so an unreadable
        // candidate is reported next to the accounting whether or not other
        // files matched — not only on a zero-hit answer.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        fs::write(tools.join("hit.txt"), "unreadable_probe_keyword found\n").unwrap();
        fs::write(tools.join("binary.txt"), [0xff, 0xfe, 0x00, 0x80]).unwrap();
        let mut p = params("unreadable_probe_keyword");
        p.context_lines = 0;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(shown_count(&out), 1, "{out}");
        assert!(out.contains("files scanned 1"), "{out}");
        assert_eq!(
            occurrences(&out, "1 file(s) could not be read and were not searched"),
            1,
            "{out}"
        );
        // The same disclosure on a zero-hit answer, still exactly once: the
        // footer is the only place it is printed, never the body as well.
        p.query = "zzz_absent";
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        let (body, footer) = out.split_once("[archive search] showed ").unwrap();
        assert!(
            !body.contains("could not be read"),
            "body must not repeat the footer's disclosure: {body}"
        );
        assert_eq!(
            occurrences(footer, "1 file(s) could not be read and were not searched"),
            1,
            "{footer}"
        );
        assert_eq!(
            occurrences(&out, "1 file(s) could not be read and were not searched"),
            1,
            "{out}"
        );
        // A clean corpus keeps the footer unchanged.
        fs::remove_file(tools.join("binary.txt")).unwrap();
        p.query = "unreadable_probe_keyword";
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(!out.contains("could not be read"), "{out}");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn zero_hit_discloses_unreadable_candidates_exactly_once() {
        // Regression: the zero-hit body used to repeat the footer's unreadable
        // sentence, so one skipped file read as two disclosures. The footer is
        // emitted before any budget-dependent section, so it is the single
        // reliable place for the count; both zero-hit branches are covered.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        fs::write(tools.join("binary.txt"), [0xff, 0xfe, 0x00, 0x80]).unwrap();
        let mut p = params("zzz_absent");
        p.context_lines = 0;
        // Nothing else was readable: the "Nothing was scanned" branch.
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(
            out.contains("Nothing was scanned: 0 archive file(s)"),
            "{out}"
        );
        let (body, footer) = out.split_once("[archive search] showed ").unwrap();
        assert!(!body.contains("could not be read"), "{body}");
        assert_eq!(
            occurrences(footer, "1 file(s) could not be read and were not searched"),
            1,
            "{footer}"
        );
        // With a readable file that simply did not match: the "N file(s) were
        // searched" branch.
        fs::write(tools.join("clean.txt"), "nothing relevant\n").unwrap();
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("1 file(s) were searched"), "{out}");
        let (body, footer) = out.split_once("[archive search] showed ").unwrap();
        assert!(!body.contains("could not be read"), "{body}");
        assert_eq!(
            occurrences(footer, "1 file(s) could not be read and were not searched"),
            1,
            "{footer}"
        );
        fs::remove_dir_all(dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn permission_denied_candidate_is_disclosed_as_unopenable() {
        use std::os::unix::fs::PermissionsExt;
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        fs::write(tools.join("hit.txt"), "denied_probe_keyword found\n").unwrap();
        let denied = tools.join("denied.txt");
        fs::write(&denied, "denied_probe_keyword secret body\n").unwrap();
        fs::set_permissions(&denied, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read(&denied).is_ok() {
            // Privileged runners (root) bypass mode bits; nothing to assert.
            fs::remove_dir_all(dir).ok();
            return;
        }
        // A file the enumerator cannot open never becomes a candidate; it must
        // still be disclosed rather than silently dropped before counting. The
        // failure was at open, so it is reported as an unopenable path, not as
        // a file that was read and found unreadable.
        let mut p = params("denied_probe_keyword");
        p.context_lines = 0;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(shown_count(&out), 1, "{out}");
        assert!(out.contains("files scanned 1"), "{out}");
        assert!(
            out.contains("1 path(s) could not be opened and were not searched"),
            "{out}"
        );
        assert!(!out.contains("could not be read"), "{out}");
        assert!(!out.contains("directory"), "{out}");
        assert!(!out.contains("secret body"), "{out}");
        // A filter that would not have selected the denied file does not report it.
        p.file_pattern = Some("hit.txt");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(!out.contains("could not be opened"), "{out}");
        fs::remove_dir_all(dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn unopenable_directory_is_disclosed_with_its_contents_not_searched() {
        use std::os::unix::fs::PermissionsExt;
        // Real mode bits are only meaningful for an unprivileged runner; root
        // bypasses them, and `disclosure_counts_each_failed_phase_separately`
        // covers the wording in that environment.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        let locked = tools.join("locked");
        fs::create_dir_all(&locked).unwrap();
        fs::write(
            locked.join("hidden.txt"),
            "locked_probe_keyword never read\n",
        )
        .unwrap();
        fs::write(tools.join("hit.txt"), "locked_probe_keyword found\n").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read_dir(&locked).is_ok() {
            fs::remove_dir_all(dir).ok();
            return;
        }
        let mut p = params("locked_probe_keyword");
        p.context_lines = 0;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(shown_count(&out), 1, "{out}");
        assert!(out.contains("files scanned 1"), "{out}");
        // The refused directory is named as one, with its contents explicitly
        // unsearched; it is not folded into a file count.
        assert!(
            out.contains(
                "1 path(s) could not be opened (1 directory; their contents were not searched)"
            ),
            "{out}"
        );
        assert!(!out.contains("could not be read"), "{out}");
        assert!(!out.contains("hidden.txt"), "{out}");
        assert!(!out.contains("never read"), "{out}");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        fs::remove_dir_all(dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn special_entries_are_disclosed_as_uninspected_not_dropped() {
        use std::os::unix::ffi::OsStrExt;
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        fs::write(tools.join("hit.txt"), "special_probe_keyword found\n").unwrap();
        let pipe = tools.join("pipe");
        let pipe_c = std::ffi::CString::new(pipe.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(pipe_c.as_ptr(), 0o600) }, 0);
        let mut p = params("special_probe_keyword");
        p.context_lines = 0;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert_eq!(shown_count(&out), 1, "{out}");
        assert!(out.contains("files scanned 1"), "{out}");
        // The FIFO opened but is neither a file nor a directory; it used to be
        // dropped without a trace.
        assert!(
            out.contains("1 file(s) could not be inspected and were not searched"),
            "{out}"
        );
        assert!(!out.contains("could not be opened"), "{out}");
        assert!(!out.contains("could not be read"), "{out}");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn disclosure_counts_each_failed_phase_separately() {
        // Constructed counts: a descriptor-metadata failure cannot be produced
        // portably, so the wording is checked against the aggregate the corpus
        // builder hands the footer.
        let p = params("needle");
        let root = Path::new("/archive");
        let footer =
            |disclosure: SearchDisclosure| search_footer(&[], &p, 0, 0, 0, disclosure, root, false);
        // Nothing failed: no disclosure sentence at all.
        let clean = footer(SearchDisclosure::default());
        assert!(!clean.contains("could not be"), "{clean}");

        // One refused directory and two refused files: one sentence, counted as
        // paths, with the directory share named and its contents unsearched.
        let mixed = footer(SearchDisclosure {
            paths_unopenable: 3,
            dirs_unopenable: 1,
            ..SearchDisclosure::default()
        });
        assert!(
            mixed.contains(
                "3 path(s) could not be opened (1 directory; their contents were not searched). "
            ),
            "{mixed}"
        );
        assert_eq!(occurrences(&mixed, "could not be opened"), 1, "{mixed}");
        assert!(!mixed.contains("directories;"), "{mixed}");

        // Several refused directories use the plural.
        let many_dirs = footer(SearchDisclosure {
            paths_unopenable: 5,
            dirs_unopenable: 2,
            ..SearchDisclosure::default()
        });
        assert!(
            many_dirs.contains(
                "5 path(s) could not be opened (2 directories; their contents were not searched). "
            ),
            "{many_dirs}"
        );

        // Only files were refused: no directory clause, and never "file(s)"
        // for what the listing could not prove was a file.
        let files_only = footer(SearchDisclosure {
            paths_unopenable: 2,
            ..SearchDisclosure::default()
        });
        assert!(
            files_only.contains("2 path(s) could not be opened and were not searched. "),
            "{files_only}"
        );
        assert!(!files_only.contains("directory"), "{files_only}");

        // Read failures and inspection failures are separate sentences, so a
        // refused directory is never absorbed into a file count.
        let all = footer(SearchDisclosure {
            files_unreadable: 4,
            paths_unopenable: 3,
            dirs_unopenable: 1,
            files_uninspected: 2,
        });
        assert!(
            all.contains(
                "3 path(s) could not be opened (1 directory; their contents were not searched). "
            ),
            "{all}"
        );
        assert!(
            all.contains("4 file(s) could not be read and were not searched. "),
            "{all}"
        );
        assert!(
            all.contains("2 file(s) could not be inspected and were not searched. "),
            "{all}"
        );
        assert_eq!(occurrences(&all, "were not searched"), 3, "{all}");
        assert!(all.len() <= MAX_FOOTER_BYTES, "{} {all}", all.len());
    }

    #[test]
    fn footer_keeps_every_disclosure_when_the_budget_is_tight() {
        // Regression: the three disclosure sentences are mandatory and are
        // emitted before any budget-dependent section, so a footer budget
        // smaller than that prefix used to trip the final debug assertion.
        let p = params("needle");
        let root = Path::new("/archive");
        let disclosure = SearchDisclosure {
            files_unreadable: 1,
            paths_unopenable: 1,
            dirs_unopenable: 1,
            files_uninspected: 1,
        };
        let sentences = [
            "1 path(s) could not be opened (1 directory; their contents were not searched). ",
            "1 file(s) could not be read and were not searched. ",
            "1 file(s) could not be inspected and were not searched. ",
        ];
        // A matching file gives the footer a top-files entry and a narrowing
        // hint, so the optional tail is exercised too.
        let file = ScoredFile {
            root_idx: 0,
            scan: FileScan {
                root_idx: 0,
                source: ArchiveSource::ToolOutput,
                display_path: "/archive/tool-overflow-compressed/hit.txt".into(),
                version: overflow_cache::FileVersion {
                    len: 0,
                    mtime: std::time::SystemTime::UNIX_EPOCH,
                    dev: 0,
                    ino: 0,
                    ctime_sec: 0,
                    ctime_nsec: 0,
                    root_dev: 0,
                    root_ino: 0,
                },
                hits: Vec::new(),
                total_lines: 1,
            },
            file_score: 1.0,
            scored: vec![(0, 1.0)],
            total_matches: 60,
            duplicates_collapsed: 0,
        };
        // `budget_exhausted` forces the detailed-tail path, which is the one
        // that carries the final budget assertion.
        let render = |byte_limit: usize| {
            search_footer_with_budget(
                std::slice::from_ref(&file),
                &p,
                0,
                0,
                1,
                disclosure,
                root,
                true,
                byte_limit,
            )
        };
        // A zero budget yields exactly the mandatory prefix: nothing optional
        // is added, and nothing mandatory is trimmed.
        let prefix = render(0);
        for sentence in &sentences {
            assert!(prefix.contains(sentence), "{sentence}: {prefix}");
        }
        assert!(
            prefix.ends_with("read_file: surrounding context.\n"),
            "{prefix}"
        );
        assert!(!prefix.contains("top files:"), "{prefix}");
        assert!(!prefix.contains("try "), "{prefix}");
        for byte_limit in [0usize, 1, 100, 414, 500] {
            let footer = render(byte_limit);
            for sentence in &sentences {
                assert!(
                    footer.contains(sentence),
                    "{byte_limit}: {sentence}: {footer}"
                );
            }
            // Replacement invariant: the optional tail fits the budget; the
            // mandatory prefix may exceed it by exactly its own length.
            assert!(
                footer.len() <= byte_limit.max(prefix.len()),
                "{byte_limit}: {} bytes vs bound {}",
                footer.len(),
                byte_limit.max(prefix.len())
            );
            if byte_limit > prefix.len() {
                assert!(footer.len() <= byte_limit, "{byte_limit}: {footer}");
            }
        }
        // With room beyond the prefix the optional tail comes back and still
        // fits inside the budget.
        let roomy = render(MAX_FOOTER_BYTES);
        assert!(roomy.contains("top files: "), "{roomy}");
        assert!(roomy.contains("try "), "{roomy}");
        assert!(roomy.len() <= MAX_FOOTER_BYTES, "{roomy}");
    }

    #[cfg(unix)]
    #[test]
    fn exhausted_excerpt_budget_keeps_every_disclosure_within_the_output_limit() {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::PermissionsExt;
        // Regression for the whole budget chain: excerpts fill the render
        // budget, so the footer only gets what the notice and legend leave of
        // the output limit. The disclosure sentences are mandatory and never
        // trimmed, so their size must be reserved from the excerpt budget;
        // otherwise the footer's prefix exceeds its share and trips the footer
        // and output assertions in debug builds. The line length is chosen so
        // the excerpts end inside that reserve.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let body: String = (0..100)
            .map(|index| format!("budget_probe_keyword {index:03} {}\n", "x".repeat(543)))
            .collect();
        fs::write(tools.join("hit.txt"), body).unwrap();
        // Opens, but the body is not text.
        fs::write(tools.join("binary.txt"), [0xff, 0xfe, 0x00, 0x80]).unwrap();
        // Opens, but is neither a file nor a directory.
        let pipe = tools.join("pipe");
        let pipe_c = std::ffi::CString::new(pipe.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(pipe_c.as_ptr(), 0o600) }, 0);
        // Refused at open. Privileged runners bypass mode bits; the directory
        // is then searched (it is empty) and carries no disclosure.
        let locked = tools.join("locked");
        fs::create_dir_all(&locked).unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let locked_is_refused = fs::read_dir(&locked).is_err();
        // Context lines exhaust the budget on the first pass, so the renderer
        // retries without them and appends the drop note after the output
        // assertion: the reserve must cover that note as well.
        let p = params("budget_probe_keyword");
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("output truncated at character limit"), "{out}");
        assert!(out.contains(CONTEXT_DROP_NOTE), "{out}");
        assert!(
            out.contains("1 file(s) could not be read and were not searched"),
            "{out}"
        );
        assert!(
            out.contains("1 file(s) could not be inspected and were not searched"),
            "{out}"
        );
        if locked_is_refused {
            assert!(
                out.contains(
                    "1 path(s) could not be opened (1 directory; their contents were not searched)"
                ),
                "{out}"
            );
        } else {
            assert!(!out.contains("could not be opened"), "{out}");
        }
        assert!(out.len() <= MAX_OUTPUT_CHARS, "{}", out.len());
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn pruned_fold_notes_are_searched_as_derived_tool_output() {
        // `folded_prune::offload` preserves the exact folded note as plain
        // text under pruned-folds/<digest>.txt before replacing it with a
        // stub; the writer had no search root, so those notes were unreachable.
        let dir = make_temp_dir();
        fs::create_dir_all(dir.join("pruned-folds")).unwrap();
        fs::write(
            dir.join("pruned-folds/abc123.txt"),
            "compressed_tool_round: 2 tool calls (explicitly offloaded; recoverable)\nassistant_checkpoint: pruned_fold_keyword decision from the folded round\n",
        )
        .unwrap();
        let mut p = params("pruned_fold_keyword");
        p.context_lines = 0;
        for scope in [SearchScope::All, SearchScope::ToolOutputs] {
            p.scope = scope;
            let out = run_overflow_search(&dir, &p).unwrap();
            assert!(out.contains("pruned-folds/abc123.txt"), "{scope:?}: {out}");
            assert!(out.contains("pruned_fold_keyword"), "{out}");
        }
        // It is a projection of a folded tool round: derived, not evidence,
        // and outside the original-message scope.
        p.scope = SearchScope::All;
        p.options.kind = SearchKind::Derived;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("pruned-folds/abc123.txt"), "{out}");
        p.options.kind = SearchKind::Evidence;
        let out = run_overflow_search(&dir, &p).unwrap();
        assert!(out.contains("No matches found"), "{out}");
        assert!(out.contains("kind=evidence excluded 1 file(s)"), "{out}");
        p.options.kind = SearchKind::All;
        p.scope = SearchScope::History;
        assert!(
            run_overflow_search(&dir, &p)
                .unwrap()
                .contains("No matches found")
        );
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn cursor_stales_when_the_archive_changes_between_pages() {
        // The fingerprint is derived from the hashed scan read rather than a
        // separate pre-scan pass; a change between two pages must still be
        // rejected for a rewritten zero-hit file, an added file, and a removed
        // file alike, while an unchanged archive serves the next page.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha one\nalpha two\nalpha three\n",
        )
        .unwrap();
        let zero_hit = tools.join("zero.txt");
        fs::write(&zero_hit, "nothing here\n").unwrap();
        let added = tools.join("new.txt");
        let mut args = serde_json::json!({"query": "alpha", "context_lines": 0, "max_results": 2, "cursor": "start"});
        let first = cursor_page(&dir, &args);
        assert_eq!(first["has_more"], true);
        args["cursor"] = first["next_cursor"].as_str().unwrap().into();
        let second = cursor_page(&dir, &args);
        assert_eq!(second["has_more"], false);
        for change in 0..3 {
            args["cursor"] = first["next_cursor"].as_str().unwrap().into();
            match change {
                0 => fs::write(&zero_hit, "missing data\n").unwrap(),
                1 => fs::write(&added, "also absent\n").unwrap(),
                _ => fs::remove_file(&zero_hit).unwrap(),
            }
            assert_eq!(
                run_overflow_search(&dir, &parse_search_params(&args).unwrap()).unwrap_err(),
                STALE_CURSOR,
                "change {change}"
            );
            match change {
                0 => fs::write(&zero_hit, "nothing here\n").unwrap(),
                1 => fs::remove_file(&added).unwrap(),
                _ => fs::write(&zero_hit, "nothing here\n").unwrap(),
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cursor_page_reads_each_candidate_at_most_twice() {
        // Before the scan-derived fingerprint, a cursor page read every
        // candidate three times (pre-scan fingerprint, scan, post-render
        // verification). The scan read now doubles as the fingerprint read, so
        // only the verification pass re-reads the corpus; the one hit file is
        // read once more for excerpt rendering.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        fs::write(tools.join("hit.txt"), "read_count_keyword found\n").unwrap();
        for name in ["zero-a.txt", "zero-b.txt"] {
            fs::write(tools.join(name), "nothing here\n").unwrap();
        }
        let args = serde_json::json!({"query": "read_count_keyword", "context_lines": 0, "cursor": "start"});
        FULL_READS.with(|count| count.set(0));
        let page = cursor_page(&dir, &args);
        assert_eq!(page["has_more"], false);
        // 3 candidates scanned + 1 hit re-read for rendering + 3 verified.
        assert_eq!(FULL_READS.with(std::cell::Cell::get), 7);
        fs::remove_dir_all(dir).ok();
    }

    // ─── Scan-result cache ───────────────────────────────────────────────────

    /// Regex scan passes run on this thread since the last reset. Gated like
    /// the counter: this module is compiled in non-test builds too, where
    /// `#[test]` bodies are stripped but plain helpers are not.
    #[cfg(test)]
    fn regex_scans() -> usize {
        REGEX_SCANS.with(std::cell::Cell::get)
    }

    #[cfg(test)]
    fn reset_regex_scans() {
        REGEX_SCANS.with(|count| count.set(0));
    }

    /// Entries the global scan cache holds for exactly this path, whatever
    /// the version or query. Paths are unique per test, so parallel tests
    /// cannot pollute the count.
    fn scan_cache_entries_for(path: &Path) -> usize {
        // Candidate paths use the canonical archive root, while TMPDIR may
        // retain a symlinked parent spelling for the same regular fixture.
        let path = path.canonicalize().unwrap();
        lock_scan_cache()
            .entries
            .keys()
            .filter(|key| key.path == path)
            .count()
    }

    fn scan_key(path: &str, stamp: u64, fp: u8) -> ScanKey {
        ScanKey {
            path: PathBuf::from(path),
            version: overflow_cache::FileVersion {
                len: 0,
                mtime: std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(stamp),
                dev: 0,
                ino: 0,
                ctime_sec: 0,
                ctime_nsec: 0,
                root_dev: 0,
                root_ino: 0,
            },
            scan_fp: [fp; 32],
        }
    }

    fn cached_scan(path: &Path, hit_count: usize, content_hash: Option<[u8; 32]>) -> CachedScan {
        let hits = (0..hit_count)
            .map(|line_index| RawHit {
                line_index,
                matched: vec![0],
                first_match: 0,
                local_score: 1.0,
                normalized: Arc::from("needle line"),
            })
            .collect();
        CachedScan::new(path, hits, vec![true], hit_count, content_hash)
    }

    #[test]
    fn scan_cache_reuses_hits_for_unchanged_files_and_identical_query() {
        let dir = make_temp_dir();
        seed_archive(&dir);
        reset_regex_scans();
        let first = run_overflow_search(&dir, &params("foo")).unwrap();
        // Every seeded candidate is scanned once: seven files under six roots.
        assert_eq!(regex_scans(), 7, "a cold search scans every candidate");
        let second = run_overflow_search(&dir, &params("foo")).unwrap();
        assert_eq!(
            regex_scans(),
            7,
            "an identical search over unchanged files must not run the regex pass"
        );
        assert_eq!(second, first, "a cached search must be byte-identical");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn scan_cache_survives_order_context_and_max_results_changes() {
        let dir = make_temp_dir();
        let history = dir.join("overflow-history.md");
        fs::write(&history, "alpha history line\n").unwrap();
        set_mtime(&history, 3_000);
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let tool_file = tools.join("a.txt");
        fs::write(&tool_file, "alpha tool line\n").unwrap();
        set_mtime(&tool_file, 1_000);
        reset_regex_scans();
        let first = run_overflow_search(&dir, &params("alpha")).unwrap();
        assert_eq!(regex_scans(), 2);
        assert_eq!(matched_text(&first).len(), 2, "{first}");
        // Order, context, and page size shape selection and rendering only;
        // the per-file hit list is unchanged, so nothing is re-scanned.
        let mut recent = params("alpha");
        recent.options.order = SearchOrder::Recent;
        recent.context_lines = 0;
        recent.max_results = 1;
        let second = run_overflow_search(&dir, &recent).unwrap();
        assert_eq!(
            regex_scans(),
            2,
            "order/context_lines/max_results must not invalidate a scan"
        );
        assert_ne!(second, first);
        assert_eq!(
            matched_text(&second),
            vec!["alpha history line"],
            "recent order with max_results=1 must show only the newest file's line: {second}"
        );
        assert_eq!(shown_count(&second), 1, "{second}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn scan_cache_invalidates_on_rewrite() {
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let rewritten = tools.join("rewritten.txt");
        let untouched = tools.join("untouched.txt");
        fs::write(&rewritten, "needle old wording\n").unwrap();
        fs::write(&untouched, "needle stable wording\n").unwrap();
        reset_regex_scans();
        let first = run_overflow_search(&dir, &params("needle")).unwrap();
        assert_eq!(regex_scans(), 2);
        assert!(first.contains("old wording"), "{first}");
        // Same-length rewrite; the future mtime makes the new version visible
        // even when the write lands in the same kernel clock tick as the scan.
        fs::write(&rewritten, "needle new wording\n").unwrap();
        fs::File::open(&rewritten)
            .unwrap()
            .set_times(
                std::fs::FileTimes::new()
                    .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(2)),
            )
            .unwrap();
        let second = run_overflow_search(&dir, &params("needle")).unwrap();
        assert_eq!(regex_scans(), 3, "only the rewritten file is re-scanned");
        assert!(second.contains("new wording"), "{second}");
        assert!(!second.contains("old wording"), "{second}");
        assert!(second.contains("stable wording"), "{second}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn scan_cache_invalidates_on_same_length_mtime_preserving_rewrite() {
        // Same inode, length, and mtime: only the change time moves, so a
        // key of length+mtime alone would serve the stale hit list.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let rewritten = tools.join("rewritten.txt");
        let untouched = tools.join("untouched.txt");
        fs::write(&rewritten, "needle old wording\n").unwrap();
        fs::write(&untouched, "needle stable wording\n").unwrap();
        reset_regex_scans();
        let first = run_overflow_search(&dir, &params("needle")).unwrap();
        assert_eq!(regex_scans(), 2);
        assert!(first.contains("old wording"), "{first}");
        let orig_mtime = fs::metadata(&rewritten).unwrap().modified().unwrap();
        let orig_ctime = ctime_of(&rewritten);
        rewrite_in_place_with_mtime(&rewritten, "needle new wording\n", orig_mtime, orig_ctime);
        let second = run_overflow_search(&dir, &params("needle")).unwrap();
        assert_eq!(regex_scans(), 3, "only the rewritten file is re-scanned");
        assert!(second.contains("new wording"), "{second}");
        assert!(!second.contains("old wording"), "{second}");
        assert!(second.contains("stable wording"), "{second}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn scan_cache_entries_resolve_symlinked_parent_paths() {
        use std::os::unix::fs::symlink;
        let dir = make_temp_dir();
        let aliases = make_temp_dir();
        let archive = dir.join("archive");
        let tools = archive.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let path = tools.join("cached.txt");
        fs::write(&path, "needle archived body\n").unwrap();
        let parent = aliases.join("parent");
        symlink(&dir, &parent).unwrap();
        let alias_archive = parent.join("archive");
        let alias_path = alias_archive.join("tool-overflow-compressed/cached.txt");

        reset_regex_scans();
        let first = run_overflow_search(&alias_archive, &params("needle")).unwrap();
        assert!(first.contains("archived body"), "{first}");
        assert_eq!(regex_scans(), 1);
        assert_eq!(scan_cache_entries_for(&alias_path), 1);
        assert_eq!(scan_cache_entries_for(&path.canonicalize().unwrap()), 1);
        let second = run_overflow_search(&archive, &params("needle")).unwrap();
        assert_eq!(regex_scans(), 1, "both root spellings must reuse the scan");
        assert_eq!(second, first);
        fs::remove_dir_all(aliases).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn scan_cache_never_serves_a_symlink_replaced_path() {
        use std::os::unix::fs::symlink;
        let dir = make_temp_dir();
        let outside = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let path = tools.join("linked.txt");
        fs::write(&path, "needle archived body\n").unwrap();
        let first = run_overflow_search(&dir, &params("needle")).unwrap();
        assert!(first.contains("archived body"), "{first}");
        assert_eq!(
            scan_cache_entries_for(&path),
            1,
            "the first search must cache the scan"
        );
        // The link target matches length and mtime, so no version field alone
        // could tell the two apart. The session-bound reader refuses the link
        // before any lookup, so the cached hits can never surface for it.
        let orig_mtime = fs::metadata(&path).unwrap().modified().unwrap();
        fs::rename(&path, dir.join("saved.md")).unwrap();
        fs::write(outside.join("external.md"), "needle external body\n").unwrap();
        fs::File::open(outside.join("external.md"))
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(orig_mtime))
            .unwrap();
        symlink(outside.join("external.md"), &path).unwrap();
        let second = run_overflow_search(&dir, &params("needle")).unwrap();
        assert!(
            !second.contains("archived body"),
            "cached hits must not survive the symlink swap: {second}"
        );
        assert!(!second.contains("external body"), "{second}");
        assert!(second.contains("No matches found"), "{second}");
        fs::remove_dir_all(dir).unwrap();
        fs::remove_dir_all(outside).unwrap();
    }

    #[test]
    fn cursor_pages_reuse_scan_hits_but_still_read_and_hash_every_candidate() {
        // Cursor mode binds every candidate's content hash, so each page still
        // reads and hashes the whole corpus; only the regex pass is reused.
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        fs::write(
            dir.join("overflow-history.md"),
            "alpha one\nalpha two\nalpha three\nalpha four\n",
        )
        .unwrap();
        for name in ["zero-a.txt", "zero-b.txt"] {
            fs::write(tools.join(name), "nothing here\n").unwrap();
        }
        let mut args = serde_json::json!({"query": "alpha", "context_lines": 0, "max_results": 2, "cursor": "start"});
        FULL_READS.with(|count| count.set(0));
        reset_regex_scans();
        let first = cursor_page(&dir, &args);
        assert_eq!(first["has_more"], true);
        // 3 candidates scanned + 1 hit file re-read for rendering + 3 verified.
        assert_eq!(FULL_READS.with(std::cell::Cell::get), 7);
        assert_eq!(regex_scans(), 3, "the first page scans every candidate");
        args["cursor"] = first["next_cursor"].as_str().unwrap().into();
        FULL_READS.with(|count| count.set(0));
        let second = cursor_page(&dir, &args);
        assert_eq!(second["has_more"], false);
        // The same read shape: the fresh hash is the cursor's evidence, so no
        // candidate may be skipped on a later page.
        assert_eq!(FULL_READS.with(std::cell::Cell::get), 7);
        assert_eq!(
            regex_scans(),
            3,
            "page two must reuse the cached hits and run no regex pass"
        );
        let mut combined: Vec<_> = [
            first["output"].as_str().unwrap(),
            second["output"].as_str().unwrap(),
        ]
        .into_iter()
        .flat_map(matched_text)
        .collect();
        combined.sort_unstable();
        assert_eq!(
            combined,
            vec!["alpha four", "alpha one", "alpha three", "alpha two"],
            "both pages together still cover every match"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn scan_cache_does_not_cache_non_utf8_files() {
        let dir = make_temp_dir();
        let tools = dir.join("tool-overflow-compressed");
        fs::create_dir_all(&tools).unwrap();
        let path = tools.join("binary.txt");
        // "needle " followed by a lone continuation byte: not valid UTF-8.
        fs::write(&path, [b"needle ".as_slice(), &[0x80, b'\n']].concat()).unwrap();
        for _ in 0..2 {
            FULL_READS.with(|count| count.set(0));
            let out = run_overflow_search(&dir, &params("needle")).unwrap();
            assert!(out.contains("No matches found"), "{out}");
            assert_eq!(
                FULL_READS.with(std::cell::Cell::get),
                1,
                "a non-UTF-8 body is re-read on every search: no cache holds it"
            );
        }
        assert_eq!(
            scan_cache_entries_for(&path),
            0,
            "a non-UTF-8 body must never be cached"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn caps_evict_oldest_batch() {
        // Entry cap: 16 entries at a cap of 16. The 17th insert exceeds the
        // cap and drops the oldest eighth (two entries) in one pass, so the
        // next eviction stays that many inserts away.
        let mut cache = ScanCache::with_limits(16, usize::MAX, usize::MAX);
        let keys: Vec<ScanKey> = (0..16)
            .map(|index| scan_key(&format!("/virtual/f{index}.txt"), index as u64, 0))
            .collect();
        for key in &keys {
            cache.store(key.clone(), cached_scan(&key.path, 1, None));
        }
        assert_eq!(cache.entries.len(), 16);
        cache.store(
            scan_key("/virtual/f16.txt", 16, 0),
            cached_scan(Path::new("/virtual/f16.txt"), 1, None),
        );
        assert_eq!(
            cache.entries.len(),
            15,
            "one batch of 16/8 = 2 entries is dropped"
        );
        assert!(cache.lookup_stat(&keys[0]).is_none(), "oldest evicted");
        assert!(
            cache.lookup_stat(&keys[1]).is_none(),
            "second-oldest evicted in the same batch"
        );
        assert!(
            cache.lookup_stat(&keys[2]).is_some(),
            "third-oldest retained"
        );
        // A touch moves an entry to the back of the recency order, so the next
        // eviction skips it and takes the untouched neighbours instead.
        assert!(cache.lookup_stat(&keys[3]).is_some());
        cache.store(
            scan_key("/virtual/f17.txt", 17, 0),
            cached_scan(Path::new("/virtual/f17.txt"), 1, None),
        );
        assert_eq!(cache.entries.len(), 16, "back at the cap without evicting");
        cache.store(
            scan_key("/virtual/f18.txt", 18, 0),
            cached_scan(Path::new("/virtual/f18.txt"), 1, None),
        );
        assert_eq!(cache.entries.len(), 15);
        assert!(
            cache.lookup_stat(&keys[2]).is_some(),
            "touched entry survives"
        );
        assert!(
            cache.lookup_stat(&keys[3]).is_some(),
            "touched entry survives"
        );
        assert!(
            cache.lookup_stat(&keys[4]).is_none(),
            "oldest untouched evicted"
        );
        assert!(
            cache.lookup_stat(&keys[5]).is_none(),
            "second-oldest untouched evicted in the same batch"
        );
        assert!(cache.lookup_stat(&keys[6]).is_some(), "retained");

        // Byte cap: four equal entries under a three-entry budget. The fourth
        // insert drops exactly the oldest, and the total lands back under it.
        let mut cache = ScanCache::with_limits(usize::MAX, usize::MAX, usize::MAX);
        let byte_keys: Vec<ScanKey> = (0..4)
            .map(|index| scan_key(&format!("/virtual/b{index}.txt"), index as u64, 0))
            .collect();
        for key in &byte_keys[..3] {
            cache.store(key.clone(), cached_scan(&key.path, 1, None));
        }
        cache.max_total_bytes = cache.total_bytes;
        let budget = cache.total_bytes;
        cache.store(
            byte_keys[3].clone(),
            cached_scan(&byte_keys[3].path, 1, None),
        );
        assert!(cache.total_bytes <= budget, "byte cap must hold");
        assert!(cache.lookup_stat(&byte_keys[0]).is_none(), "oldest evicted");
        assert!(
            cache.lookup_stat(&byte_keys[3]).is_some(),
            "newest retained"
        );
    }

    #[test]
    fn per_entry_cap_skips_large_hit_lists() {
        let path = Path::new("/virtual/hits.txt");
        let small = cached_scan(path, 1, None);
        // Cap the per-entry size exactly at a one-hit entry.
        let cap = small.bytes;
        let mut cache = ScanCache::with_limits(8, usize::MAX, cap);
        cache.store(scan_key("/virtual/hits.txt", 0, 0), small);
        assert_eq!(cache.total_bytes, cap);
        assert!(
            cache
                .lookup_stat(&scan_key("/virtual/hits.txt", 0, 0))
                .is_some()
        );
        let large = cached_scan(path, 2, None);
        assert!(
            large.bytes > cap,
            "a second hit must grow the entry past the one-hit cap"
        );
        cache.store(scan_key("/virtual/hits.txt", 1, 0), large);
        assert_eq!(cache.entries.len(), 1, "an oversized entry is never stored");
        assert_eq!(
            cache.total_bytes, cap,
            "a refused entry leaves the byte accounting untouched"
        );
        assert!(
            cache
                .lookup_stat(&scan_key("/virtual/hits.txt", 1, 0))
                .is_none()
        );
    }

    #[test]
    fn hashed_lookup_requires_matching_hash() {
        let key = scan_key("/virtual/hashed.txt", 0, 0);
        let hash_a = [0x11; 32];
        let hash_b = [0x22; 32];
        let mut cache = ScanCache::with_limits(8, usize::MAX, usize::MAX);
        // A plain (unhashed) entry serves the version-only lookup...
        cache.store(key.clone(), cached_scan(&key.path, 1, None));
        assert!(cache.lookup_stat(&key).is_some());
        // ...but never a hashed one: the cursor contract needs a content
        // match. It is not proven stale, so it survives for the plain lookup.
        assert!(
            cache.lookup_hashed(&key, hash_a).is_none(),
            "an entry without a content hash cannot serve a hashed lookup"
        );
        assert!(
            cache.lookup_stat(&key).is_some(),
            "an unhashed entry is not proven stale by a hashed miss"
        );
        // A hashed entry serves the matching hash, and still the plain one.
        cache.store(key.clone(), cached_scan(&key.path, 1, Some(hash_a)));
        assert!(cache.lookup_hashed(&key, hash_a).is_some());
        assert!(
            cache.lookup_stat(&key).is_some(),
            "a hashed entry still serves the version-only lookup"
        );
        // A different hash is a miss that drops the stale entry, so the same
        // version cannot serve it later through the version-only lookup.
        assert!(
            cache.lookup_hashed(&key, hash_b).is_none(),
            "a content hash mismatch must miss"
        );
        assert!(
            cache.lookup_stat(&key).is_none(),
            "a hash-mismatched entry is stale and must be dropped"
        );
        assert_eq!(cache.entries.len(), 0);
        assert_eq!(cache.total_bytes, 0);
    }
}
