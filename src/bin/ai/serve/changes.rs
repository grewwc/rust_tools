//! Git changes, index updates, commits, and plain file inventories in eligible serve scopes.

use std::{
    collections::BinaryHeap,
    ffi::{CStr, CString, OsStr},
    fs::{self, DirBuilder, File, Metadata, OpenOptions},
    io::{self, Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd, IntoRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, symlink},
            process::CommandExt,
        },
    },
    path::{Component, Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, LazyLock},
    time::{Duration, Instant, SystemTime},
};

use axum::{
    Json, Router,
    extract::{
        Path as RoutePath, Query, State,
        rejection::{JsonRejection, QueryRejection},
    },
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use rust_tools::commonw::{FastMap, FastSet};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::{ServeState, SessionStore, check_auth};

const FILE_LIMIT: usize = 200;
const LIST_LIMIT: usize = 64 * 1024;
const DIRECTORY_LIMIT: usize = 200;
const DIRECTORY_LIST_LIMIT: usize = 16 * 1024;
const DIRECTORY_SCAN_LIMIT: usize = 16 * 1024;
const DIFF_LINES: usize = 1000;
const DETAIL_LIMIT: usize = 128 * 1024;
const DIFF_INPUT_LIMIT: usize = 2 * 1024 * 1024;
const STATUS_LIMIT: usize = 4 * 1024 * 1024;
const COMMIT_INVENTORY_LIMIT: usize = 4 * 1024 * 1024;
const COMMIT_SCAN_LIMIT: usize = 4 * 1024 * 1024;
const COMMIT_PAGE_DEFAULT: usize = 25;
const COMMIT_PAGE_LIMIT: usize = 100;
const COMMIT_SUBJECT_LIMIT: usize = 512;
const ALTERNATE_LIMIT: usize = 32;
const ALTERNATES_FILE_LIMIT: usize = 64 * 1024;
const INDEX_LIMIT: u64 = 32 * 1024 * 1024;
const PROBE_LIMIT: usize = 8192;
const UNTRACKED_STAT_LIMIT: usize = 4 * 1024 * 1024;
const TIME_LIMIT: Duration = Duration::from_secs(5);
const WRITE_TIME_LIMIT: Duration = Duration::from_secs(120);
const SYNC_TIME_LIMIT: Duration = Duration::from_secs(180);
const SYNC_FETCH_TIME_LIMIT: Duration = Duration::from_secs(60);
const SYNC_PUSH_TIME_LIMIT: Duration = Duration::from_secs(45);
const COMMIT_STDERR_LIMIT: usize = 4096;
const SYNC_STDERR_LIMIT: usize = 4096;
const WORKTREE_LIMIT: usize = 32;
const WORKTREE_LIST_LIMIT: usize = 1024 * 1024;
const WORKTREE_TIME_LIMIT: Duration = Duration::from_millis(500);
const WORKTREE_RECENCY_TIME_LIMIT: Duration = Duration::from_millis(50);
const RENAME_SCAN_TIME_LIMIT: Duration = Duration::from_millis(250);
const SCAN_RESPONSE_MARGIN: Duration = Duration::from_millis(250);
const CURRENT_SCOPE: &str = "current";
const PLAIN_REVISION_PREFIX: &str = "plain:";
const SCRATCH_PREFIX: &str = ".a-serve-changes-";
const LIST_TRUNCATED: &str = "file list limit reached";
const PLAIN_INCOMPLETE: &str = "file inventory could not be read completely";
const DIFF_TRUNCATED: &str = "diff limit reached";
const SCOPES_TRUNCATED: &str = "worktree scope limit reached";
const SCOPES_TIMEOUT: &str = "worktree scan timed out";
const SCOPES_FAILED: &str = "worktree discovery failed";
static CAPACITY: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);
static INDEX_WRITE_CAPACITY: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
static REVISION_KEY: LazyLock<Uuid> = LazyLock::new(Uuid::new_v4);

pub(super) fn routes(app: Router<ServeState>) -> Router<ServeState> {
    app.route("/sessions/{id}/changes", get(list_changes))
        .route("/sessions/{id}/changes/scopes", get(changes_scopes))
        .route("/sessions/{id}/changes/stage", post(stage_changes))
        .route("/sessions/{id}/changes/unstage", post(unstage_changes))
        .route("/sessions/{id}/changes/revert", post(revert_changes))
        .route("/sessions/{id}/changes/sync", post(sync_changes))
        .route("/sessions/{id}/changes/branch", post(switch_branch))
        .route("/sessions/{id}/changes/{file_id}", get(file_change))
        .route("/sessions/{id}/changes/commits", get(list_commits))
        .route(
            "/sessions/{id}/changes/commits/{commit_id}",
            get(commit_change),
        )
        .route(
            "/sessions/{id}/changes/commits/{commit_id}/files",
            get(commit_files),
        )
        .route(
            "/sessions/{id}/changes/commits/{commit_id}/files/{file_id}",
            get(commit_file),
        )
        .route("/sessions/{id}/commit", post(create_commit))
}

type ParsedQuery<T> = std::result::Result<Query<T>, QueryRejection>;
type ParsedJson<T> = std::result::Result<Json<T>, JsonRejection>;

#[derive(Deserialize)]
struct ScopeQuery {
    scope: Option<String>,
}

#[derive(Deserialize)]
struct DirectoryQuery {
    dir: Option<String>,
}

#[derive(Deserialize)]
struct CompareQuery {
    compare: Option<String>,
}

#[derive(Deserialize)]
struct RevisionQuery {
    revision: Option<String>,
}

#[derive(Deserialize)]
struct SideQuery {
    side: Option<DiffSide>,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DiffSide {
    Worktree,
    Staged,
    Compare,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
struct Comparison {
    name: String,
    oid: String,
}

struct DetailRequest {
    file_id: String,
    revision: Option<String>,
    side: Result<Option<DiffSide>>,
}

#[derive(Deserialize)]
struct CreateCommit {
    message: String,
    scope: Option<String>,
    dir: Option<String>,
}

#[derive(Deserialize)]
struct SyncChanges {
    scope: Option<String>,
    dir: Option<String>,
    revision: String,
}

#[derive(Deserialize)]
struct SwitchBranch {
    scope: Option<String>,
    revision: String,
    branch: String,
}

#[derive(Serialize)]
struct SyncReport {
    status: &'static str,
    branch: String,
    upstream: String,
    ahead: usize,
    behind: usize,
    detail: String,
}

#[derive(Serialize)]
struct SwitchReply {
    branch: String,
}

#[derive(Deserialize)]
struct IndexUpdate {
    scope: Option<String>,
    dir: Option<String>,
    revision: String,
    ids: Option<Vec<String>>,
    paths: Option<Vec<String>>,
}

#[derive(Clone, Copy)]
enum IndexKey {
    Id,
    Path,
}

#[derive(Clone, Copy)]
enum IndexOperation {
    Stage,
    Unstage,
    Revert,
}

enum ChangesRequest {
    Read(ReadChanges),
    CreateCommit(Result<CreateCommit>),
    UpdateIndex(IndexOperation, Result<IndexUpdate>),
    Sync(Result<SyncChanges>),
    Switch(Result<SwitchBranch>),
}

enum ReadChanges {
    Scopes,
    Snapshot {
        selection: Result<Selection>,
        compare: Result<Option<String>>,
        detail: Option<DetailRequest>,
    },
    Commits(Result<(Selection, CommitRequest)>),
}

struct Selection {
    scope_id: Option<String>,
    dir: String,
}

impl Selection {
    fn new(scope: Option<String>, dir: Option<String>) -> Result<Self> {
        let scope_id = parse_scope(scope)?;
        let dir = dir.unwrap_or_default();
        if !dir.is_empty() {
            if scope_id.is_some() {
                return Err(Failure::DirectoryUnsupported(
                    "directory navigation is not supported for linked worktree scopes",
                ));
            }
            if !valid_relative_path(dir.as_bytes()) {
                return Err(Failure::InvalidDirectory);
            }
        }
        Ok(Self { scope_id, dir })
    }
}

enum CommitRequest {
    History {
        limit: usize,
        before: Option<String>,
    },
    Detail {
        commit_id: String,
    },
    Files {
        commit_id: String,
        limit: usize,
        after: Option<String>,
    },
    File {
        commit_id: String,
        file_id: String,
    },
}

type CommitQuery = ParsedQuery<Vec<(String, String)>>;

fn commit_selection(
    query: CommitQuery,
    commit_id: Option<String>,
) -> Result<(Selection, CommitRequest)> {
    let Query(query) = query.map_err(|_| Failure::CommitQuery)?;
    let mut scope = None;
    let mut dir = None;
    let mut limit = None;
    let mut before = None;
    for (key, value) in query {
        match key.as_str() {
            "scope" if scope.is_none() => scope = Some(value),
            "scope" => return Err(Failure::UnknownScope),
            "dir" if dir.is_none() => dir = Some(value),
            "dir" => return Err(Failure::InvalidDirectory),
            "before" if commit_id.is_none() && before.is_none() => before = Some(value),
            "limit" if commit_id.is_none() && limit.is_none() => {
                limit = value
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=COMMIT_PAGE_LIMIT).contains(n))
                    .filter(|_| value.bytes().all(|b| b.is_ascii_digit()));
                if limit.is_none() {
                    return Err(Failure::CommitQuery);
                }
            }
            _ => return Err(Failure::CommitQuery),
        }
    }
    let request = match commit_id {
        Some(commit_id) => CommitRequest::Detail { commit_id },
        None => CommitRequest::History {
            limit: limit.unwrap_or(COMMIT_PAGE_DEFAULT),
            before,
        },
    };
    Ok((Selection::new(scope, dir)?, request))
}

fn commit_files_selection(
    query: CommitQuery,
    commit_id: String,
    file_id: Option<String>,
) -> Result<(Selection, CommitRequest)> {
    let Query(query) = query.map_err(|_| Failure::CommitQuery)?;
    let mut scope = None;
    let mut dir = None;
    let mut limit = None;
    let mut after = None;
    for (key, value) in query {
        match key.as_str() {
            "scope" if scope.is_none() => scope = Some(value),
            "scope" => return Err(Failure::UnknownScope),
            "dir" if dir.is_none() => dir = Some(value),
            "dir" => return Err(Failure::InvalidDirectory),
            "after" if file_id.is_none() && after.is_none() => after = Some(value),
            "limit" if file_id.is_none() && limit.is_none() => {
                limit = value
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=FILE_LIMIT).contains(n))
                    .filter(|_| value.bytes().all(|b| b.is_ascii_digit()));
                if limit.is_none() {
                    return Err(Failure::CommitQuery);
                }
            }
            _ => return Err(Failure::CommitQuery),
        }
    }
    let request = match file_id {
        Some(file_id) => CommitRequest::File { commit_id, file_id },
        None => CommitRequest::Files {
            commit_id,
            limit: limit.unwrap_or(FILE_LIMIT),
            after,
        },
    };
    Ok((Selection::new(scope, dir)?, request))
}

fn scope_selection(
    scope: ParsedQuery<ScopeQuery>,
    dir: ParsedQuery<DirectoryQuery>,
) -> Result<Selection> {
    let Query(scope) = scope.map_err(|_| Failure::UnknownScope)?;
    let Query(dir) = dir.map_err(|_| Failure::InvalidDirectory)?;
    Selection::new(scope.scope, dir.dir)
}

fn compare_selection(query: ParsedQuery<CompareQuery>) -> Result<Option<String>> {
    let Query(query) = query.map_err(|_| Failure::CompareInput)?;
    let Some(name) = query.compare.filter(|name| !name.is_empty()) else {
        return Ok(None);
    };
    if name.starts_with('-')
        || name.starts_with("refs/heads/")
        || name.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(Failure::CompareInput);
    }
    Ok(Some(name))
}

fn parse_scope(scope: Option<String>) -> Result<Option<String>> {
    match scope {
        None => Ok(None),
        Some(id) if id == CURRENT_SCOPE => Ok(None),
        Some(id)
            if id.strip_prefix("wt-").is_some_and(|hash| {
                hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            }) =>
        {
            Ok(Some(id))
        }
        Some(_) => Err(Failure::UnknownScope),
    }
}

async fn list_changes(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    scope: ParsedQuery<ScopeQuery>,
    dir: ParsedQuery<DirectoryQuery>,
    compare: ParsedQuery<CompareQuery>,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Read(ReadChanges::Snapshot {
            selection: scope_selection(scope, dir),
            compare: compare_selection(compare),
            detail: None,
        }),
    )
    .await
}

async fn changes_scopes(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Read(ReadChanges::Scopes),
    )
    .await
}

async fn file_change(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath((id, file_id)): RoutePath<(String, String)>,
    scope: ParsedQuery<ScopeQuery>,
    dir: ParsedQuery<DirectoryQuery>,
    revision: ParsedQuery<RevisionQuery>,
    side: ParsedQuery<SideQuery>,
    compare: ParsedQuery<CompareQuery>,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Read(ReadChanges::Snapshot {
            selection: scope_selection(scope, dir),
            compare: compare_selection(compare),
            detail: Some(DetailRequest {
                file_id,
                revision: revision.ok().and_then(|Query(query)| query.revision),
                side: side
                    .map(|Query(query)| query.side)
                    .map_err(|_| Failure::UnknownSide),
            }),
        }),
    )
    .await
}

async fn list_commits(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    query: CommitQuery,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Read(ReadChanges::Commits(commit_selection(query, None))),
    )
    .await
}

async fn commit_change(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath((id, commit_id)): RoutePath<(String, String)>,
    query: CommitQuery,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Read(ReadChanges::Commits(commit_selection(
            query,
            Some(commit_id),
        ))),
    )
    .await
}

async fn commit_files(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath((id, commit_id)): RoutePath<(String, String)>,
    query: CommitQuery,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Read(ReadChanges::Commits(commit_files_selection(
            query, commit_id, None,
        ))),
    )
    .await
}

async fn commit_file(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath((id, commit_id, file_id)): RoutePath<(String, String, String)>,
    query: CommitQuery,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Read(ReadChanges::Commits(commit_files_selection(
            query,
            commit_id,
            Some(file_id),
        ))),
    )
    .await
}

async fn stage_changes(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    body: ParsedJson<IndexUpdate>,
) -> Response {
    changes(state, headers, id, IndexOperation::Stage.request(body)).await
}

async fn unstage_changes(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    body: ParsedJson<IndexUpdate>,
) -> Response {
    changes(state, headers, id, IndexOperation::Unstage.request(body)).await
}

async fn revert_changes(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    body: ParsedJson<IndexUpdate>,
) -> Response {
    changes(state, headers, id, IndexOperation::Revert.request(body)).await
}

async fn sync_changes(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    body: ParsedJson<SyncChanges>,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Sync(body.map(|Json(body)| body).map_err(|_| Failure::SyncInput)),
    )
    .await
}

async fn switch_branch(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    body: ParsedJson<SwitchBranch>,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::Switch(
            body.map(|Json(body)| body)
                .map_err(|_| Failure::BranchInput),
        ),
    )
    .await
}

impl IndexOperation {
    fn request(self, body: ParsedJson<IndexUpdate>) -> ChangesRequest {
        ChangesRequest::UpdateIndex(
            self,
            body.map(|Json(input)| input)
                .map_err(|_| Failure::IndexInput),
        )
    }
}

async fn create_commit(
    State(state): State<ServeState>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    body: ParsedJson<CreateCommit>,
) -> Response {
    changes(
        state,
        headers,
        id,
        ChangesRequest::CreateCommit(
            body.map(|Json(body)| body)
                .map_err(|_| Failure::CommitInput),
        ),
    )
    .await
}

async fn changes(
    state: ServeState,
    headers: HeaderMap,
    id: String,
    request: ChangesRequest,
) -> Response {
    let committing = matches!(request, ChangesRequest::CreateCommit(_));
    let syncing = matches!(request, ChangesRequest::Sync(_));
    let writing = !matches!(request, ChangesRequest::Read(_));
    if let Err((status, Json(body))) = check_auth(&state, &headers) {
        return if writing {
            error_response(
                status,
                Some("unauthorized"),
                body["error"].as_str().unwrap_or("authentication failed"),
                None,
                true,
            )
        } else {
            (status, Json(body)).into_response()
        };
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return Failure::InvalidSessionId.response(writing);
    }
    let Ok(permit) = CAPACITY.try_acquire() else {
        return Failure::Busy.response(writing);
    };
    let deadline = Instant::now()
        + if syncing {
            SYNC_TIME_LIMIT
        } else if writing {
            WRITE_TIME_LIMIT
        } else {
            TIME_LIMIT
        };
    let job = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let store = SessionStore::new(&state.history_file);
        require_session(&store, &id)?;
        let git = Git { deadline };
        match request {
            ChangesRequest::Read(request) => request.respond(git, &state, &store, &id),
            ChangesRequest::CreateCommit(input) => write_commit(git, &state, &store, &id, input?),
            ChangesRequest::Sync(input) => write_sync(git, &state, &store, &id, input?),
            ChangesRequest::Switch(input) => write_switch(git, &state, &store, &id, input?),
            ChangesRequest::UpdateIndex(operation, input) => {
                update_index(git, &state, &store, &id, operation, input?)
            }
        }
    });
    // Let the bounded Git runner reap the write before reporting a timeout.
    let response_deadline = if writing {
        deadline + SCAN_RESPONSE_MARGIN
    } else {
        deadline
    };
    let mut response = match tokio::time::timeout_at(response_deadline.into(), job).await {
        Ok(Ok(Ok(response))) => response,
        Ok(Ok(Err(Failure::Timeout))) if syncing => Failure::SyncOutcomeUnknown.response(writing),
        Ok(Ok(Err(error))) => error.response(writing),
        Ok(Err(_)) | Err(_) if committing => Failure::CommitOutcomeUnknown.response(writing),
        Ok(Err(_)) | Err(_) if syncing => Failure::SyncOutcomeUnknown.response(writing),
        Ok(Err(_)) | Err(_) if writing => Failure::ChangesUpdateOutcomeUnknown.response(writing),
        Ok(Err(_)) => Failure::Git.response(writing),
        Err(_) => Failure::Timeout.response(writing),
    };
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-store"),
    );
    response
}

impl ReadChanges {
    fn respond(
        self,
        git: Git,
        state: &ServeState,
        store: &SessionStore,
        id: &str,
    ) -> Result<Response> {
        let mut current = Scope::new(state, store, id, CwdPolicy::Effective)?;
        let response = match self {
            Self::Scopes => list_scopes(git, &mut current, id),
            Self::Snapshot {
                selection,
                compare,
                detail,
            } => {
                let Selection { scope_id, dir } = selection?;
                current.navigate(dir)?;
                read_changes(git, &mut current, id, scope_id, compare?, detail)
            }
            Self::Commits(request) => {
                let (Selection { scope_id, dir }, request) = request?;
                current.navigate(dir)?;
                read_commit_browser(git, &mut current, scope_id.as_deref(), request)
            }
        }?;
        current.verify(state, store, id)?;
        Ok(response)
    }
}

const REPOSITORY_UNAVAILABLE: &str = "Git repository object store is unavailable";

#[derive(Debug)]
enum Unavailable {
    Git,
    Worktree,
}

impl Unavailable {
    fn reason(&self) -> &'static str {
        match self {
            Self::Git => "git_unavailable",
            Self::Worktree => "not_a_repository",
        }
    }
}

#[derive(Debug)]
enum Failure {
    InvalidSessionId,
    Session,
    SessionMetadata,
    File,
    Cwd,
    UnknownScope,
    InvalidDirectory,
    DirectoryUnsupported(&'static str),
    NotGitRepository,
    Stale,
    UnknownSide,
    DiffSideUnavailable,
    IndexInput,
    EmptyChangesPaths,
    TooManyChangesPaths,
    UnknownChangesPath,
    ChangesPathConflict,
    ChangesUpdateFailed(String),
    ChangesUpdateOutcomeUnknown,
    ChangesRefreshUnavailable,
    CommitInput,
    CommitMessage,
    NothingStaged,
    UnmergedConflicts,
    CommitBusy,
    CommitFailed(String),
    CommitOutcomeUnknown,
    CommitSummaryUnavailable,
    SyncInput,
    NoUpstream,
    DetachedHead,
    Diverged,
    DirtyWorktree,
    SyncFailed(String),
    SyncOutcomeUnknown,
    BranchChanged,
    UnsafeGitConfig(String),
    BranchInput,
    BranchNotFound,
    BranchSwitchFailed(String),
    CompareInput,
    CompareBranchNotFound,
    CommitQuery,
    CommitId,
    CommitNotFound,
    CommitFileNotFound,
    CommitFilesCursor,
    Unavailable(Unavailable),
    RepositoryUnavailable,
    Git,
    Busy,
    Timeout,
    InventoryLimit,
}

type Result<T> = std::result::Result<T, Failure>;

fn require_session(store: &SessionStore, id: &str) -> Result<()> {
    match store.session_exists(id) {
        Ok(true) => Ok(()),
        Ok(false) => Err(Failure::Session),
        Err(_) => Err(Failure::SessionMetadata),
    }
}

impl From<io::Error> for Failure {
    fn from(_: io::Error) -> Self {
        Self::Git
    }
}

impl Failure {
    fn response(self, writing: bool) -> Response {
        let coded = |status, code, message: &str| {
            error_response(status, Some(code), message, None, writing)
        };
        let (status, code, message) = match self {
            Self::InvalidSessionId => (
                StatusCode::BAD_REQUEST,
                "invalid_session_id",
                "invalid session id",
            ),
            Self::Session => {
                return coded(
                    StatusCode::NOT_FOUND,
                    "session_not_found",
                    "session not found",
                );
            }
            Self::SessionMetadata => {
                return coded(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "session_metadata_unavailable",
                    "session metadata could not be read",
                );
            }
            Self::File => (
                StatusCode::NOT_FOUND,
                "change_not_found",
                "change not found",
            ),
            Self::Cwd => (
                StatusCode::CONFLICT,
                "cwd_unresolved",
                if writing {
                    "session working directory could not be resolved; use /cd to set it"
                } else {
                    "session cwd is unavailable or not a Git working tree"
                },
            ),
            Self::UnknownScope => {
                return coded(
                    StatusCode::BAD_REQUEST,
                    "unknown_scope",
                    "unknown changes scope",
                );
            }
            Self::InvalidDirectory => {
                return coded(
                    StatusCode::BAD_REQUEST,
                    "invalid_changes_directory",
                    "changes directory is invalid or unavailable",
                );
            }
            Self::DirectoryUnsupported(message) => {
                return coded(
                    StatusCode::BAD_REQUEST,
                    "unsupported_changes_directory",
                    message,
                );
            }
            Self::NotGitRepository => {
                return coded(
                    StatusCode::CONFLICT,
                    "not_a_git_repository",
                    "not a Git repository",
                );
            }
            Self::Stale => {
                return coded(
                    StatusCode::CONFLICT,
                    "changes_stale",
                    "changes revision is missing or stale",
                );
            }
            Self::UnknownSide => {
                return coded(StatusCode::BAD_REQUEST, "unknown_side", "unknown diff side");
            }
            Self::DiffSideUnavailable => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    Some("diff_side_unavailable"),
                    "no changes on the requested diff side",
                    None,
                    true,
                );
            }
            Self::IndexInput => (
                StatusCode::BAD_REQUEST,
                "invalid_changes_request",
                "expected a JSON changes revision, an ids or paths array, and optional scope and directory",
            ),
            Self::EmptyChangesPaths => (
                StatusCode::BAD_REQUEST,
                "empty_changes_paths",
                "at least one change is required",
            ),
            Self::TooManyChangesPaths => (
                StatusCode::BAD_REQUEST,
                "too_many_changes_paths",
                "change batch exceeds the file list limit",
            ),
            Self::UnknownChangesPath => (
                StatusCode::BAD_REQUEST,
                "unknown_changes_path",
                "a requested ID or path does not identify one file in the current changes inventory",
            ),
            Self::ChangesPathConflict => (
                StatusCode::CONFLICT,
                "changes_path_conflict",
                "Git cannot update these paths without changing another index entry",
            ),
            Self::ChangesUpdateFailed(stderr) => {
                return coded(StatusCode::CONFLICT, "changes_update_failed", &stderr);
            }
            Self::ChangesUpdateOutcomeUnknown => (
                StatusCode::CONFLICT,
                "changes_update_outcome_unknown",
                "Git did not report an index update result; refresh Changes before retrying",
            ),
            Self::ChangesRefreshUnavailable => (
                StatusCode::SERVICE_UNAVAILABLE,
                "changes_refresh_unavailable",
                "Git updated the index, but Changes could not be refreshed; refresh before retrying",
            ),
            Self::CommitInput => (
                StatusCode::BAD_REQUEST,
                "invalid_commit_request",
                "expected a JSON commit message and optional scope",
            ),
            Self::CommitMessage => (
                StatusCode::BAD_REQUEST,
                "invalid_commit_message",
                "commit message must not be empty or contain NUL",
            ),
            Self::NothingStaged => (
                StatusCode::CONFLICT,
                "nothing_staged",
                "there are no staged changes",
            ),
            Self::UnmergedConflicts => (
                StatusCode::CONFLICT,
                "unmerged_conflicts",
                "resolve merge conflicts before committing",
            ),
            Self::CommitBusy => (
                StatusCode::CONFLICT,
                "commit_busy",
                "a Git index write is already in progress",
            ),
            Self::CommitFailed(stderr) => {
                return coded(StatusCode::CONFLICT, "commit_failed", &stderr);
            }
            Self::CommitOutcomeUnknown => (
                StatusCode::CONFLICT,
                "commit_outcome_unknown",
                "Git did not report a commit result; check HEAD before retrying",
            ),
            Self::CommitSummaryUnavailable => (
                StatusCode::CONFLICT,
                "commit_summary_unavailable",
                "Git committed successfully but the summary could not be read; check HEAD before retrying",
            ),
            Self::SyncInput => (
                StatusCode::BAD_REQUEST,
                "invalid_sync_request",
                "expected a JSON revision and optional scope",
            ),
            Self::NoUpstream => (
                StatusCode::CONFLICT,
                "no_upstream",
                "current branch has no upstream; set one with git branch --set-upstream-to",
            ),
            Self::DetachedHead => (
                StatusCode::CONFLICT,
                "detached_head",
                "cannot sync a detached HEAD",
            ),
            Self::Diverged => (
                StatusCode::CONFLICT,
                "diverged",
                "local and upstream branches have diverged; merge or rebase manually",
            ),
            Self::DirtyWorktree => (
                StatusCode::CONFLICT,
                "dirty_worktree",
                "commit or stash local changes before pulling",
            ),
            Self::SyncFailed(stderr) => {
                return coded(StatusCode::CONFLICT, "sync_failed", &stderr);
            }
            Self::SyncOutcomeUnknown => (
                StatusCode::CONFLICT,
                "sync_outcome_unknown",
                "sync did not finish; check the branch state before retrying",
            ),
            Self::BranchChanged => (
                StatusCode::CONFLICT,
                "branch_changed",
                "the checked-out branch changed during sync; review the branch before retrying",
            ),
            Self::UnsafeGitConfig(key) => {
                return coded(StatusCode::CONFLICT, "unsafe_git_config", &key);
            }
            Self::BranchInput => (
                StatusCode::BAD_REQUEST,
                "branch_input",
                "invalid branch switch request",
            ),
            Self::BranchNotFound => (StatusCode::CONFLICT, "branch_not_found", "branch not found"),
            Self::BranchSwitchFailed(message) => {
                return coded(StatusCode::CONFLICT, "branch_switch_failed", &message);
            }
            Self::CompareInput => {
                return coded(
                    StatusCode::BAD_REQUEST,
                    "invalid_compare_branch",
                    "comparison requires an exact local branch name without refs/heads/",
                );
            }
            Self::CompareBranchNotFound => {
                return coded(
                    StatusCode::NOT_FOUND,
                    "compare_branch_not_found",
                    "comparison branch was not found; select an existing local branch",
                );
            }
            Self::CommitQuery => (
                StatusCode::BAD_REQUEST,
                "invalid_commit_query",
                "invalid commit query",
            ),
            Self::CommitId => (
                StatusCode::BAD_REQUEST,
                "invalid_commit_id",
                "invalid commit object ID",
            ),
            Self::CommitNotFound => (
                StatusCode::NOT_FOUND,
                "commit_not_found",
                "commit not found",
            ),
            Self::CommitFileNotFound => {
                return coded(
                    StatusCode::NOT_FOUND,
                    "commit_file_not_found",
                    "file ID is not in this commit's authorized file manifest",
                );
            }
            Self::CommitFilesCursor => {
                return coded(
                    StatusCode::BAD_REQUEST,
                    "invalid_commit_files_cursor",
                    "file cursor is not in this commit's authorized file manifest",
                );
            }
            Self::Unavailable(unavailable) => {
                let message = match unavailable {
                    Unavailable::Git => "Git is unavailable",
                    Unavailable::Worktree => "session cwd is unavailable or not a Git working tree",
                };
                return error_response(
                    StatusCode::CONFLICT,
                    Some("git_unavailable"),
                    message,
                    Some(unavailable.reason()),
                    writing,
                );
            }
            Self::RepositoryUnavailable => {
                return coded(
                    StatusCode::CONFLICT,
                    "repository_unavailable",
                    REPOSITORY_UNAVAILABLE,
                );
            }
            Self::Git => (
                StatusCode::SERVICE_UNAVAILABLE,
                "changes_unavailable",
                "Git changes could not be read",
            ),
            Self::Busy => (
                StatusCode::SERVICE_UNAVAILABLE,
                "changes_busy",
                "changes service is busy",
            ),
            Self::Timeout => (
                StatusCode::SERVICE_UNAVAILABLE,
                "changes_timeout",
                "changes request timed out",
            ),
            Self::InventoryLimit => (
                StatusCode::SERVICE_UNAVAILABLE,
                "changes_inventory_limit",
                "Git inventory exceeds the collection limit",
            ),
        };
        error_response(status, writing.then_some(code), message, None, writing)
    }
}

fn error_response(
    status: StatusCode,
    code: Option<&str>,
    message: &str,
    reason: Option<&str>,
    include_message: bool,
) -> Response {
    let mut body = serde_json::json!({"error": message});
    if let Some(code) = code {
        body["code"] = code.into();
    }
    if let Some(reason) = reason {
        body["reason"] = reason.into();
    }
    if include_message {
        body["message"] = message.into();
    }
    (status, Json(body)).into_response()
}

#[derive(Clone, Copy)]
enum CwdPolicy {
    Effective,
    Recorded,
    RecordedOrDefault,
}

struct Scope {
    id: String,
    resolved_cwd: PathBuf,
    cwd: PathBuf,
    cwd_policy: CwdPolicy,
    session_root: PathBuf,
    directory: Arc<File>,
    navigation: Option<Navigation>,
    private: Vec<PathBuf>,
    sidecar_dir: PathBuf,
}

struct Navigation {
    dir: String,
    base_directory: Arc<File>,
}

#[derive(Serialize)]
struct ScopeInfo {
    id: String,
    label: String,
    path: String,
    current: bool,
}

impl Scope {
    fn cwd(state: &ServeState, id: &str, policy: CwdPolicy) -> Result<(PathBuf, PathBuf)> {
        // Reads follow `/pwd`. A write must never fall back from a broken
        // recorded path or resolve a relative path against the daemon's cwd.
        let resolved = match policy {
            CwdPolicy::Effective => super::session_cwd(state, id),
            CwdPolicy::Recorded | CwdPolicy::RecordedOrDefault => {
                let recorded = state
                    .cwds
                    .lock()
                    .map_err(|_| Failure::Cwd)?
                    .get(id)
                    .map(|entry| entry.current.clone());
                match recorded {
                    Some(path) if path.is_absolute() => path,
                    None if matches!(policy, CwdPolicy::RecordedOrDefault) => {
                        std::env::current_dir().map_err(|_| Failure::Cwd)?
                    }
                    _ => return Err(Failure::Cwd),
                }
            }
        };
        let canonical = resolved.canonicalize().map_err(|_| Failure::Cwd)?;
        Ok((resolved, canonical))
    }

    fn new(
        state: &ServeState,
        store: &SessionStore,
        id: &str,
        cwd_policy: CwdPolicy,
    ) -> Result<Self> {
        let (resolved_cwd, cwd) = Self::cwd(state, id, cwd_policy)?;
        let directory = open_directory(&cwd).map_err(|_| Failure::Cwd)?;
        let history = std::path::absolute(&state.history_file)?;
        let sidecar_dir = history.parent().ok_or(Failure::Cwd)?.to_path_buf();
        let mut scope = Self {
            id: CURRENT_SCOPE.to_string(),
            resolved_cwd,
            session_root: cwd.clone(),
            cwd,
            cwd_policy,
            directory: Arc::new(directory),
            navigation: None,
            private: Vec::new(),
            sidecar_dir: sidecar_dir.canonicalize().unwrap_or(sidecar_dir),
        };
        scope.protect(store.sessions_root())?;
        scope.protect(&history)?;
        for suffix in ["-journal", "-shm", "-wal"] {
            let mut sibling = history.as_os_str().to_os_string();
            sibling.push(suffix);
            scope.protect(Path::new(&sibling))?;
        }
        scope.protect(&std::env::temp_dir().join(".agent_tmp"))?;
        if let Ok(dir) = super::ctl::state_dir() {
            scope.protect(&dir)?;
        }
        if !scope.allows(&scope.cwd) {
            return Err(Failure::Cwd);
        }
        Ok(scope)
    }

    fn navigate(&mut self, dir: String) -> Result<()> {
        if dir.is_empty() {
            return Ok(());
        }
        let path = self
            .relative(&self.cwd, dir.as_bytes())
            .ok_or(Failure::InvalidDirectory)?;
        let cwd = self.cwd.join(path);
        if cwd.as_os_str().len() >= libc::PATH_MAX as usize {
            return Err(Failure::InvalidDirectory);
        }
        let directory =
            open_descendant(&self.directory, &dir).map_err(|_| Failure::InvalidDirectory)?;
        self.navigation = Some(Navigation {
            dir,
            base_directory: std::mem::replace(&mut self.directory, Arc::new(directory)),
        });
        self.cwd = cwd;
        Ok(())
    }

    fn current_path(&self) -> &str {
        self.navigation.as_ref().map_or("", |nav| nav.dir.as_str())
    }

    fn hash_directory(&self, digest: &mut Sha256) -> Result<()> {
        hash_piece(digest, self.cwd.as_os_str().as_bytes());
        hash_piece(digest, self.current_path().as_bytes());
        for directory in self
            .navigation
            .iter()
            .map(|nav| &nav.base_directory)
            .chain(std::iter::once(&self.directory))
        {
            let meta = directory.metadata()?;
            digest.update(meta.dev().to_le_bytes());
            digest.update(meta.ino().to_le_bytes());
        }
        Ok(())
    }

    fn worktree(&self, cwd: PathBuf) -> Result<Self> {
        let directory = open_directory(&cwd).map_err(|_| Failure::UnknownScope)?;
        Ok(Self {
            id: worktree_scope_id(&cwd),
            resolved_cwd: cwd.clone(),
            cwd,
            session_root: self.session_root.clone(),
            cwd_policy: self.cwd_policy,
            directory: Arc::new(directory),
            navigation: None,
            private: self.private.clone(),
            sidecar_dir: self.sidecar_dir.clone(),
        })
    }

    fn allows(&self, path: &Path) -> bool {
        !self.private.iter().any(|p| path.starts_with(p))
            && !path
                .components()
                .any(|part| reserved(part.as_os_str().as_bytes()))
    }

    fn info(&self) -> ScopeInfo {
        ScopeInfo {
            id: self.id.clone(),
            label: self
                .cwd
                .file_name()
                .unwrap_or(OsStr::new("/"))
                .to_string_lossy()
                .into_owned(),
            path: if let Some(nav) = &self.navigation {
                self.resolved_cwd.join(&nav.dir).display().to_string()
            } else {
                self.resolved_cwd.display().to_string()
            },
            current: self.id == CURRENT_SCOPE,
        }
    }

    fn protect(&mut self, path: &Path) -> Result<()> {
        let absolute = std::path::absolute(path)?;
        if let Ok(canonical) = absolute.canonicalize()
            && canonical != absolute
        {
            self.private.push(canonical);
        }
        self.private.push(absolute);
        Ok(())
    }

    fn verify(&self, state: &ServeState, store: &SessionStore, id: &str) -> Result<()> {
        require_session(store, id)?;
        let (resolved_cwd, cwd) = Self::cwd(state, id, self.cwd_policy)?;
        if cwd != self.session_root || resolved_cwd.as_os_str() != self.resolved_cwd.as_os_str() {
            return Err(Failure::Stale);
        }
        self.verify_directory()
    }

    fn worktree_candidate(&self, git: Git) -> Result<(File, usize)> {
        let mut dir = self.directory.try_clone()?;
        let mut identity = dir.metadata()?;
        let mut depth = 0;
        loop {
            git.remaining()?;
            match stat_at(&dir, c".git") {
                Ok(stat) => match stat.st_mode & libc::S_IFMT {
                    libc::S_IFDIR => {
                        let marker =
                            open_at(&dir, c".git", libc::O_DIRECTORY).map_err(|_| Failure::Cwd)?;
                        match stat_at(&marker, c"HEAD") {
                            Ok(_) => return Ok((dir, depth)),
                            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                            Err(_) => return Err(Failure::Cwd),
                        }
                    }
                    libc::S_IFREG => {
                        let mut marker = open_at(&dir, c".git", 0).map_err(|_| Failure::Cwd)?;
                        if !marker.metadata()?.is_file() {
                            return Err(Failure::Cwd);
                        }
                        let mut prefix = [0; b"gitdir: ".len()];
                        match marker.read_exact(&mut prefix) {
                            Ok(()) if &prefix == b"gitdir: " => return Ok((dir, depth)),
                            Ok(()) => return Err(Failure::Unavailable(Unavailable::Worktree)),
                            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                                return Err(Failure::Unavailable(Unavailable::Worktree));
                            }
                            Err(_) => return Err(Failure::Cwd),
                        }
                    }
                    _ => return Err(Failure::Cwd),
                },
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(_) => return Err(Failure::Cwd),
            }
            // Match Git's default discovery boundary after inherited GIT_*
            // overrides are removed. A nested cwd can still use its own repo.
            let parent = open_at(&dir, c"..", libc::O_DIRECTORY).map_err(|_| Failure::Cwd)?;
            let parent_identity = parent.metadata()?;
            if parent_identity.dev() != identity.dev() || parent_identity.ino() == identity.ino() {
                return Err(Failure::Unavailable(Unavailable::Worktree));
            }
            dir = parent;
            identity = parent_identity;
            depth += 1;
        }
    }

    fn verify_directory(&self) -> Result<()> {
        let current = if let Some(nav) = &self.navigation {
            let base = open_directory(&self.session_root).map_err(|_| Failure::Stale)?;
            verify_inode(&nav.base_directory, &base)?;
            open_descendant(&base, &nav.dir).map_err(|_| Failure::Stale)?
        } else {
            open_directory(&self.cwd).map_err(|_| Failure::Cwd)?
        };
        verify_inode(&self.directory, &current)
    }

    fn relative(&self, root: &Path, git_path: &[u8]) -> Option<PathBuf> {
        if !valid_relative_path(git_path) {
            return None;
        }
        let absolute = root.join(OsStr::from_bytes(git_path));
        let relative = absolute.strip_prefix(&self.cwd).ok()?;
        if relative.as_os_str().is_empty() || self.private.iter().any(|p| absolute.starts_with(p)) {
            return None;
        }
        if absolute.parent() == Some(&self.sidecar_dir)
            && absolute.file_name().is_some_and(|name| {
                let name = name.as_bytes();
                [b"serve-cwds.json".as_slice(), b"serve-groups.json"]
                    .iter()
                    .any(|sidecar| {
                        name.strip_prefix(*sidecar)
                            .is_some_and(|tail| tail.is_empty() || tail.starts_with(b".tmp"))
                    })
            })
        {
            return None;
        }
        Some(relative.to_path_buf())
    }

    fn inspect(&self, path: &Path) -> Result<Current> {
        Self::inspect_at(&self.directory, path)
    }

    fn inspect_at(base: &File, path: &Path) -> Result<Current> {
        let mut dir = base.try_clone()?;
        let mut parts = path.components().peekable();
        while let Some(part) = parts.next() {
            let name = CString::new(part.as_os_str().as_bytes()).map_err(|_| Failure::Git)?;
            if parts.peek().is_some() {
                match open_at(&dir, &name, libc::O_DIRECTORY) {
                    Ok(next) => dir = next,
                    Err(error) => return classify_open_error(&error),
                }
                continue;
            }
            // Check types without opening devices, sockets or FIFOs. The
            // subsequent open still refuses symlinks and checks the inode.
            let stat = match stat_at(&dir, &name) {
                Ok(stat) => stat,
                Err(error) => return classify_open_error(&error),
            };
            return match stat.st_mode & libc::S_IFMT {
                libc::S_IFLNK => Ok(Current::Symlink),
                libc::S_IFREG if stat.st_nlink == 1 => {
                    let file = open_at(&dir, &name, 0).map_err(|_| Failure::Stale)?;
                    let meta = file.metadata()?;
                    #[allow(clippy::unnecessary_cast)]
                    if !meta.is_file()
                        || meta.nlink() != 1
                        || meta.dev() != stat.st_dev as u64
                        || meta.ino() != stat.st_ino as u64
                    {
                        return Err(Failure::Stale);
                    }
                    Ok(Current::Regular(Stamp::from(&meta), file))
                }
                _ => Ok(Current::Other),
            };
        }
        Ok(Current::Outside)
    }

    fn untracked_stats(&self, entry: &Entry, git: Git) -> Result<LineStats> {
        git.remaining()?;
        let Current::Regular(stamp, file) = self.inspect(&entry.path)? else {
            return Err(Failure::Stale);
        };
        if entry.kind != Kind::Regular(stamp) {
            return Err(Failure::Stale);
        }
        untracked_line_stats(file, stamp, git)
    }

    fn contents(&self, entry: &Entry, limit: usize) -> Result<Option<Bounded>> {
        let current = self.inspect(&entry.path)?;
        if current.kind() != entry.kind {
            return Err(Failure::Stale);
        }
        if let Current::Regular(stamp, file) = current {
            return Ok(Some(Bounded::read_file(file, stamp, limit)?));
        }
        Ok(None)
    }
}

fn reserved(part: &[u8]) -> bool {
    part.eq_ignore_ascii_case(b".git")
        || part.eq_ignore_ascii_case(b".agent_tmp")
        || part.starts_with(SCRATCH_PREFIX.as_bytes())
}

fn valid_relative_path(path: &[u8]) -> bool {
    !path.contains(&0)
        && path
            .split(|byte| *byte == b'/')
            .all(|part| !part.is_empty() && !matches!(part, b"." | b"..") && !reserved(part))
}

fn open_descendant(base: &File, path: &str) -> io::Result<File> {
    let mut dir = base.try_clone()?;
    for part in path.split('/') {
        dir = open_at(&dir, &CString::new(part)?, libc::O_DIRECTORY)?;
    }
    Ok(dir)
}

fn verify_inode(pinned: &File, current: &File) -> Result<()> {
    let pinned = pinned.metadata()?;
    let current = current.metadata()?;
    if pinned.dev() != current.dev() || pinned.ino() != current.ino() {
        return Err(Failure::Stale);
    }
    Ok(())
}

fn open_directory(path: &Path) -> io::Result<File> {
    let mut dir = File::open("/")?;
    for part in path.components().skip(1) {
        let name = CString::new(part.as_os_str().as_bytes())?;
        dir = open_at(&dir, &name, libc::O_DIRECTORY)?;
    }
    Ok(dir)
}

fn open_at(dir: &File, name: &CStr, flags: libc::c_int) -> io::Result<File> {
    // SAFETY: the borrowed fd and NUL-terminated name stay live for openat.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK | flags,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the successful openat transferred sole ownership of fd.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn stat_at(dir: &File, name: &CStr) -> io::Result<libc::stat> {
    let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: the directory and name stay live and stat is writable.
    if unsafe {
        libc::fstatat(
            dir.as_raw_fd(),
            name.as_ptr(),
            stat.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fstatat succeeded and initialized stat.
    Ok(unsafe { stat.assume_init() })
}

struct DirStream(*mut libc::DIR);

impl DirStream {
    fn open(dir: &File) -> io::Result<Self> {
        // A duplicate would share the directory offset with subsequent scans.
        let fd = open_at(dir, c".", libc::O_DIRECTORY)?.into_raw_fd();
        // SAFETY: fd is an open directory and ownership transfers on success.
        let stream = unsafe { libc::fdopendir(fd) };
        if stream.is_null() {
            let error = io::Error::last_os_error();
            // SAFETY: on failure the fd is still owned here.
            unsafe { libc::close(fd) };
            return Err(error);
        }
        Ok(Self(stream))
    }

    fn next(&mut self) -> io::Result<Option<&CStr>> {
        // SAFETY: the stream is owned by self. A returned name is valid
        // until the next call, which needs an exclusive borrow of self.
        unsafe {
            #[cfg(target_os = "linux")]
            let errno = libc::__errno_location();
            #[cfg(target_vendor = "apple")]
            let errno = libc::__error();
            #[cfg(any(target_os = "linux", target_vendor = "apple"))]
            {
                *errno = 0;
            }
            let entry = libc::readdir(self.0);
            if entry.is_null() {
                #[cfg(any(target_os = "linux", target_vendor = "apple"))]
                if *errno != 0 {
                    return Err(io::Error::from_raw_os_error(*errno));
                }
                return Ok(None);
            }
            Ok(Some(CStr::from_ptr(
                std::ptr::addr_of!((*entry).d_name).cast(),
            )))
        }
    }
}

impl Drop for DirStream {
    fn drop(&mut self) {
        // SAFETY: this closes the owned stream and its descriptor once.
        unsafe { libc::closedir(self.0) };
    }
}

fn classify_open_error(error: &io::Error) -> Result<Current> {
    match error.raw_os_error() {
        Some(libc::ENOENT) => Ok(Current::Missing),
        Some(libc::ELOOP | libc::ENOTDIR | libc::EACCES) => Ok(Current::Outside),
        _ => Err(Failure::Git),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp([u64; 8]);

impl From<&Metadata> for Stamp {
    fn from(meta: &Metadata) -> Self {
        Self([
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.mode().into(),
            meta.mtime() as u64,
            meta.mtime_nsec() as u64,
            meta.ctime() as u64,
            meta.ctime_nsec() as u64,
        ])
    }
}

enum Current {
    Regular(Stamp, File),
    Missing,
    Symlink,
    Other,
    Outside,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Regular(Stamp),
    Missing,
    Symlink,
    Other,
    Outside,
}

impl Current {
    fn kind(&self) -> Kind {
        match self {
            Self::Regular(stamp, _) => Kind::Regular(*stamp),
            Self::Missing => Kind::Missing,
            Self::Symlink => Kind::Symlink,
            Self::Other => Kind::Other,
            Self::Outside => Kind::Outside,
        }
    }
}

impl Kind {
    fn mode(self) -> Option<&'static str> {
        match self {
            Self::Regular(Stamp(values)) if values[3] & 0o111 != 0 => Some("100755"),
            Self::Regular(_) => Some("100644"),
            Self::Symlink => Some("120000"),
            _ => None,
        }
    }

    fn hash(self, digest: &mut Sha256) {
        let tag = match self {
            Self::Regular(_) => 0,
            Self::Missing => 1,
            Self::Symlink => 2,
            Self::Other => 3,
            Self::Outside => 4,
        };
        digest.update([tag]);
        if let Self::Regular(Stamp(values)) = self {
            for value in values {
                digest.update(value.to_le_bytes());
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Git {
    deadline: Instant,
}

struct GitOutput {
    status: Option<ExitStatus>,
    data: Bounded,
}

impl GitOutput {
    fn code(&self) -> Option<i32> {
        self.status.and_then(|s| s.code())
    }
}

impl Git {
    fn limited(self, limit: Duration) -> Self {
        Self {
            deadline: self.deadline.min(Instant::now() + limit),
        }
    }

    fn command(&self, cwd: &Path) -> Command {
        let mut command = Command::new("git");
        command
            .args(["--no-pager", "--literal-pathspecs", "-C"])
            .arg(cwd);
        // Snapshot the non-Git environment. Inherited overrides must never
        // affect repository, worktree, index, or object-store selection.
        command
            .env_clear()
            .envs(std::env::vars_os().filter(|(key, _)| !key.as_bytes().starts_with(b"GIT_")));
        command.envs([
            ("GIT_OPTIONAL_LOCKS", "0"),
            ("GIT_PAGER", "cat"),
            ("LC_ALL", "C"),
            ("GIT_CONFIG_NOSYSTEM", "1"),
            ("GIT_CONFIG_GLOBAL", "/dev/null"),
            ("GIT_ATTR_NOSYSTEM", "1"),
            ("GIT_TERMINAL_PROMPT", "0"),
            ("GIT_NO_LAZY_FETCH", "1"),
            ("GIT_ALLOW_PROTOCOL", ""),
        ]);
        command
    }

    fn in_directory(&self, directory: &Arc<File>) -> Command {
        let mut command = self.command(Path::new("."));
        // exec searches PATH after fchdir. Never resolve Git relative to a
        // directory selected by a request.
        let path = std::env::var_os("PATH").map_or_else(
            || "/usr/bin:/bin".into(),
            |path| {
                std::env::join_paths(std::env::split_paths(&path).filter(|dir| dir.is_absolute()))
                    .ok()
                    .filter(|path| !path.is_empty())
                    .unwrap_or_else(|| "/dev/null".into())
            },
        );
        command.env("PATH", path);
        let directory = Arc::clone(directory);
        // SAFETY: the descriptor lives through spawn and fchdir is
        // async-signal-safe. Only the child's cwd changes.
        unsafe {
            command.pre_exec(move || {
                if libc::fchdir(directory.as_raw_fd()) == 0 {
                    Ok(())
                } else {
                    Err(io::Error::last_os_error())
                }
            });
        }
        command
    }

    fn network_command_in(&self, directory: &Arc<File>) -> Command {
        let mut command = self.in_directory(directory);
        // Fetch and push read repository configuration. Keep the transport
        // surface small: no hooks, no repository-selected SSH command, no
        // credential helpers, no checkout filters, and no ext:: transport.
        command
            .args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.sshCommand=ssh",
                "-c",
                "credential.helper=",
                "-c",
                "protocol.ext.allow=never",
                "-c",
                "fetch.pruneTags=false",
                "-c",
                "push.followTags=false",
                "-c",
                "merge.ff=only",
                "-c",
                "pull.ff=only",
                "-c",
                "core.askPass=",
                "-c",
                "core.fsmonitor=",
                "-c",
                "submodule.recurse=false",
            ])
            .env("GIT_ALLOW_PROTOCOL", "https:ssh:file")
            .env("GIT_MERGE_AUTOEDIT", "no")
            .env("GIT_EDITOR", "true");
        command
    }

    fn run_sync(&self, command: &mut Command) -> Result<GitOutput> {
        self.run_write(command, |error| {
            Failure::SyncFailed(format!("could not start Git: {error}"))
        })
    }

    fn remaining(&self) -> Result<Duration> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            Err(Failure::Timeout)
        } else {
            Ok(remaining)
        }
    }

    fn run(&self, command: &mut Command, limit: usize) -> Result<GitOutput> {
        self.run_with(command, limit, Stdio::null(), |_| false)
    }

    fn run_with(
        &self,
        command: &mut Command,
        limit: usize,
        stdin: Stdio,
        stop: impl FnMut(&[u8]) -> bool,
    ) -> Result<GitOutput> {
        self.remaining()?;
        command
            .stdin(stdin)
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = Self::spawn(command)?;
        let output = (|| {
            let (data, stopped) =
                self.read_pipe(child.stdout.take().ok_or(Failure::Git)?, limit, false, stop)?;
            let status = if data.capped || stopped {
                None
            } else {
                Some(self.wait(&mut child)?)
            };
            Ok(GitOutput { status, data })
        })();
        if !matches!(
            &output,
            Ok(GitOutput {
                status: Some(_),
                ..
            })
        ) {
            let _ = child.kill();
            let _ = child.wait();
        }
        output
    }

    fn spawn(command: &mut Command) -> Result<Child> {
        crate::fork_guard::spawn(command).map_err(|error| match error.kind() {
            io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied => {
                Failure::Unavailable(Unavailable::Git)
            }
            _ => Failure::Git,
        })
    }

    fn run_with_stderr(&self, command: &mut Command) -> Result<GitOutput> {
        self.run_write(command, |error| {
            Failure::CommitFailed(format!("could not start Git: {error}"))
        })
    }

    fn run_write(
        &self,
        command: &mut Command,
        start_failure: impl FnOnce(io::Error) -> Failure,
    ) -> Result<GitOutput> {
        self.remaining()?;
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .process_group(0);
        let mut child = crate::fork_guard::spawn(command).map_err(start_failure)?;
        let output = (|| {
            let (data, _) = self.read_pipe(
                child.stderr.take().ok_or(Failure::Git)?,
                COMMIT_STDERR_LIMIT,
                true,
                |_| false,
            )?;
            let status = Some(self.wait(&mut child)?);
            Ok(GitOutput { status, data })
        })();
        if output.is_err() {
            // SAFETY: Git was started as its own process group. Kill any
            // helpers as well so they cannot keep the command alive after timeout.
            unsafe { libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL) };
            let _ = child.wait();
        }
        output
    }

    fn read_pipe(
        &self,
        mut pipe: impl Read + AsRawFd,
        limit: usize,
        drain: bool,
        mut stop: impl FnMut(&[u8]) -> bool,
    ) -> Result<(Bounded, bool)> {
        let mut bytes = Vec::new();
        let mut stopped = false;
        let mut buffer = [0; 8192];
        let mut descriptor = libc::pollfd {
            fd: pipe.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        while drain || bytes.len() <= limit {
            let timeout = self.remaining()?.as_millis().max(1) as libc::c_int;
            // SAFETY: descriptor is a valid writable array of one pollfd.
            let ready = unsafe { libc::poll(&mut descriptor, 1, timeout) };
            if ready == 0 {
                continue;
            }
            if ready < 0 {
                if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(Failure::Git);
            }
            let available = limit + 1 - bytes.len();
            let room = if drain {
                buffer.len()
            } else {
                buffer.len().min(available)
            };
            match pipe.read(&mut buffer[..room]) {
                Ok(0) => break,
                Ok(read) => bytes.extend_from_slice(&buffer[..read.min(available)]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.into()),
            }
            stopped = stop(&bytes[..bytes.len().min(limit)]);
            if stopped {
                break;
            }
        }
        Ok((Bounded::new(bytes, limit), stopped))
    }

    fn wait(&self, child: &mut Child) -> Result<ExitStatus> {
        loop {
            if let Some(status) = child.try_wait()? {
                return Ok(status);
            }
            std::thread::sleep(self.remaining()?.min(Duration::from_millis(2)));
        }
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(prefix: &str) -> io::Result<Self> {
        let path = std::env::temp_dir()
            .canonicalize()?
            .join(format!("{prefix}{}", Uuid::new_v4()));
        DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }

    fn file(&self, name: &str) -> io::Result<File> {
        OpenOptions::new()
            .write(true)
            .mode(0o600)
            .create_new(true)
            .open(self.0.join(name))
    }

    fn object_command(&self, mut command: Command, worktree: &Path) -> Command {
        command
            .env("GIT_DIR", &self.0)
            .env("GIT_WORK_TREE", worktree)
            .env("GIT_NO_REPLACE_OBJECTS", "1");
        command
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ObjectStores(Vec<PathBuf>);

impl ObjectStores {
    fn read(git: Git, primary: PathBuf, session_root: &Path) -> Result<Self> {
        let mut seen = FastSet::default();
        seen.insert(primary.clone());
        let mut stores = vec![primary];
        let mut index = 0;
        while let Some(store) = stores.get(index).cloned() {
            git.remaining()?;
            let data = read_alternates(&store)?;
            for line in data
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty() && !line.starts_with(b"#"))
            {
                git.remaining()?;
                // Git resolves relative entries against the object store, not
                // its info directory or the checkout.
                let path = store
                    .join(alternate_path(line)?)
                    .canonicalize()
                    .map_err(|_| Failure::RepositoryUnavailable)?;
                if !path.starts_with(session_root) {
                    return Err(Failure::RepositoryUnavailable);
                }
                if seen.insert(path.clone()) {
                    if stores.len() == ALTERNATE_LIMIT + 1 {
                        return Err(Failure::RepositoryUnavailable);
                    }
                    stores.push(path);
                }
            }
            index += 1;
        }
        Ok(Self(stores))
    }

    fn install(&self, git: Git, scratch: &Scratch) -> Result<()> {
        let mut alternates = String::new();
        for (index, store) in self.0.iter().enumerate() {
            let name = if index == 0 {
                "objects".to_string()
            } else {
                format!("alternate-{index}")
            };
            let dest = scratch.0.join(&name);
            fs::create_dir(&dest)?;
            // Only packs and loose object prefixes are linked. Giving Git the
            // live object directories would let it reread the untrusted
            // alternates files after validation, including transitive entries.
            for entry in fs::read_dir(store).map_err(|_| Failure::RepositoryUnavailable)? {
                git.remaining()?;
                let entry = entry.map_err(|_| Failure::RepositoryUnavailable)?;
                let name = entry.file_name();
                let bytes = name.as_bytes();
                if bytes == b"pack"
                    || bytes.len() == 2
                        && bytes
                            .iter()
                            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
                {
                    if !entry
                        .file_type()
                        .map_err(|_| Failure::RepositoryUnavailable)?
                        .is_dir()
                    {
                        return Err(Failure::RepositoryUnavailable);
                    }
                    symlink(entry.path(), dest.join(name))?;
                }
            }
            if index > 0 {
                alternates.push_str(&format!("../{name}\n"));
            }
        }
        if !alternates.is_empty() {
            fs::create_dir(scratch.0.join("objects/info"))?;
            scratch
                .file("objects/info/alternates")?
                .write_all(alternates.as_bytes())?;
        }
        Ok(())
    }
}

fn read_alternates(store: &Path) -> Result<Vec<u8>> {
    let directory = open_directory(store).map_err(|_| Failure::RepositoryUnavailable)?;
    let info = match open_at(&directory, c"info", libc::O_DIRECTORY) {
        Ok(info) => info,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err(Failure::RepositoryUnavailable),
    };
    match stat_at(&info, c"alternates") {
        Ok(stat) if stat.st_mode & libc::S_IFMT == libc::S_IFREG => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        _ => return Err(Failure::RepositoryUnavailable),
    }
    let file = open_at(&info, c"alternates", 0).map_err(|_| Failure::RepositoryUnavailable)?;
    if !file
        .metadata()
        .map_err(|_| Failure::RepositoryUnavailable)?
        .is_file()
    {
        return Err(Failure::RepositoryUnavailable);
    }
    let mut data = Vec::new();
    file.take((ALTERNATES_FILE_LIMIT + 1) as u64)
        .read_to_end(&mut data)
        .map_err(|_| Failure::RepositoryUnavailable)?;
    if data.len() > ALTERNATES_FILE_LIMIT {
        return Err(Failure::RepositoryUnavailable);
    }
    Ok(data)
}

fn alternate_path(line: &[u8]) -> Result<PathBuf> {
    // Git accepts C-style quoted paths as well as literal path bytes.
    let mut decoded = Vec::new();
    let bytes = if let Some(quoted) = line.strip_prefix(b"\"") {
        let mut quoted = quoted.iter().copied();
        loop {
            match quoted.next() {
                Some(b'"') if quoted.len() == 0 => break,
                Some(b'"') | None => return Err(Failure::RepositoryUnavailable),
                Some(b'\\') => decoded.push(match quoted.next() {
                    Some(b'a') => 7,
                    Some(b'b') => 8,
                    Some(b't') => b'\t',
                    Some(b'n') => b'\n',
                    Some(b'v') => 11,
                    Some(b'f') => 12,
                    Some(b'r') => b'\r',
                    Some(byte @ (b'\\' | b'"')) => byte,
                    Some(first @ b'0'..=b'3') => {
                        let Some(second @ b'0'..=b'7') = quoted.next() else {
                            return Err(Failure::RepositoryUnavailable);
                        };
                        let Some(third @ b'0'..=b'7') = quoted.next() else {
                            return Err(Failure::RepositoryUnavailable);
                        };
                        (first - b'0') * 64 + (second - b'0') * 8 + (third - b'0')
                    }
                    _ => return Err(Failure::RepositoryUnavailable),
                }),
                Some(byte) => decoded.push(byte),
            }
        }
        decoded.as_slice()
    } else {
        line
    };
    if bytes.is_empty() || bytes.contains(&0) {
        return Err(Failure::RepositoryUnavailable);
    }
    Ok(PathBuf::from(OsStr::from_bytes(bytes)))
}

struct RepoLayout {
    root: PathBuf,
    root_directory: Arc<File>,
    worktree: PathBuf,
    git_dir: PathBuf,
    common: PathBuf,
    index: PathBuf,
    objects: ObjectStores,
    config: &'static [u8],
    oid_width: usize,
}

impl RepoLayout {
    fn read(git: Git, scope: &mut Scope) -> Result<Self> {
        // Only ask Git to validate a checkout candidate, not a plain cwd.
        scope.verify_directory()?;
        let (root_directory, depth) = scope.worktree_candidate(git)?;
        let layout = git.run(
            git.in_directory(&scope.directory).args([
                "rev-parse",
                "--path-format=absolute",
                "--show-toplevel",
                "--absolute-git-dir",
                "--git-common-dir",
                "--git-path",
                "index",
                "--git-path",
                "objects",
                "--show-object-format",
            ]),
            32 * 1024,
        )?;
        match layout.code() {
            Some(0) => {}
            Some(128) if layout.data.bytes.is_empty() => return Err(Failure::Cwd),
            _ => return Err(Failure::Git),
        }
        let fields: Vec<_> = trimmed_line(&layout.data.bytes)
            .split(|b| *b == b'\n')
            .collect();
        let [root, git_dir, common, index, objects, object_format] = fields.as_slice() else {
            return Err(Failure::Cwd);
        };
        let root = absolute_git_path(root)?;
        if scope.cwd.ancestors().nth(depth) != Some(&root) {
            return Err(Failure::Cwd);
        }
        let worktree = if depth == 0 {
            PathBuf::from(".")
        } else {
            std::iter::repeat_n("..", depth).collect()
        };
        // Git recognizes a symlinked .git directory as another repository.
        // Allow a real directory or a normal worktree gitfile, not that alias.
        let root_dir = open_directory(&root).map_err(|_| Failure::Cwd)?;
        verify_inode(&root_directory, &root_dir)?;
        let git_entry = stat_at(&root_dir, c".git").map_err(|_| Failure::Cwd)?;
        if !matches!(
            git_entry.st_mode & libc::S_IFMT,
            libc::S_IFDIR | libc::S_IFREG
        ) {
            return Err(Failure::Cwd);
        }
        let (git_dir, common, index, objects) = (
            absolute_git_path(git_dir)?,
            absolute_git_path(common)?,
            absolute_git_path(index)?,
            absolute_git_path(objects)?,
        );
        let alternate_root = if scope.navigation.is_some() {
            &scope.cwd
        } else {
            &scope.session_root
        };
        let objects = ObjectStores::read(git, objects, alternate_root)?;
        for private in [&git_dir, &common].into_iter().chain(&objects.0) {
            scope.protect(private)?;
        }
        if !scope.allows(&scope.cwd) {
            return Err(Failure::Cwd);
        }
        let (oid_width, config) = match *object_format {
            b"sha1" => (40, b"[core]\nrepositoryformatversion = 0\n".as_slice()),
            b"sha256" => (
                64,
                b"[core]\nrepositoryformatversion = 1\n[extensions]\nobjectformat = sha256\n"
                    .as_slice(),
            ),
            _ => return Err(Failure::Cwd),
        };
        Ok(Self {
            root,
            root_directory: Arc::new(root_directory),
            worktree,
            git_dir,
            common,
            index,
            objects,
            config,
            oid_width,
        })
    }

    fn verify_root(&self) -> Result<()> {
        let current = open_directory(&self.root).map_err(|_| Failure::Stale)?;
        verify_inode(&self.root_directory, &current)
    }

    fn live_command(&self, git: Git, scope: &Scope) -> Command {
        self.command_in(git, &scope.directory, &self.worktree)
    }

    fn live_root_command(&self, git: Git) -> Command {
        self.command_in(git, &self.root_directory, Path::new("."))
    }

    fn command_in(&self, git: Git, directory: &Arc<File>, worktree: &Path) -> Command {
        let mut command = git.in_directory(directory);
        // Use the discovered metadata rather than rediscovering a repository
        // from an independently reopened cwd.
        command
            .env("GIT_DIR", &self.git_dir)
            .env("GIT_COMMON_DIR", &self.common)
            .env("GIT_INDEX_FILE", &self.index)
            .env("GIT_WORK_TREE", worktree);
        command
    }

    fn scratch(&self, git: Git, head: &[u8]) -> Result<Scratch> {
        let scratch = Scratch::new(SCRATCH_PREFIX)?;
        for dir in ["refs", "info"] {
            fs::create_dir(scratch.0.join(dir))?;
        }
        self.objects.install(git, &scratch)?;
        scratch.file("config")?.write_all(self.config)?;
        let mut head_file = scratch.file("HEAD")?;
        head_file.write_all(if head.is_empty() {
            b"ref: refs/heads/unborn"
        } else {
            head
        })?;
        head_file.write_all(b"\n")?;
        Ok(scratch)
    }

    fn valid_commit_id(&self, oid: &[u8]) -> bool {
        oid.len() == self.oid_width && oid.iter().all(|b| matches!(*b, b'0'..=b'9' | b'a'..=b'f'))
    }
}

/// `git status` can run repository-configured clean filters. Run it against a
/// private Git directory with a copied index and only non-executable settings.
/// The source repository supplies objects and ignore rules, never commands.
struct Repo {
    git: Git,
    root: PathBuf,
    root_directory: Arc<File>,
    worktree: PathBuf,
    scratch: Scratch,
    head: Vec<u8>,
    settings: Vec<Vec<u8>>,
}

impl Repo {
    fn new(git: Git, scope: &Scope, layout: &RepoLayout) -> Result<Self> {
        let RepoLayout {
            root,
            git_dir,
            common,
            index,
            ..
        } = layout;
        let head = git.run(
            layout
                .live_command(git, scope)
                .args(["rev-parse", "--verify", "--quiet", "HEAD"]),
            256,
        )?;
        let head = match head.code() {
            Some(0) if valid_oid(trimmed_line(&head.data.bytes)) => {
                trimmed_line(&head.data.bytes).to_vec()
            }
            Some(1) if head.data.bytes.is_empty() => Vec::new(),
            _ => return Err(Failure::Git),
        };
        const SAFE_SETTINGS: &str = "^core\\.(filemode|ignorecase|symlinks|autocrlf|eol|checkstat|trustctime|sparsecheckout|sparsecheckoutcone|excludesfile|attributesfile)$";
        let mut query = layout.live_command(git, scope);
        query
            .env_remove("GIT_CONFIG_NOSYSTEM")
            .env_remove("GIT_CONFIG_GLOBAL");
        let settings = git.run(
            query.args(["config", "--null", "--get-regexp", SAFE_SETTINGS]),
            32 * 1024,
        )?;
        if !matches!(settings.code(), Some(0 | 1)) {
            return Err(Failure::Git);
        }
        let settings = settings
            .data
            .bytes
            .split(|b| *b == 0)
            .filter(|line| !line.is_empty())
            .map(|line| {
                let mut line = line.to_vec();
                if let Some(separator) = line.iter().position(|b| *b == b'\n') {
                    line[separator] = b'=';
                } else {
                    line.extend_from_slice(b"=true");
                }
                Ok(line)
            })
            .collect::<Result<Vec<_>>>()?;

        let scratch = layout.scratch(git, &head)?;
        let mut index_budget = INDEX_LIMIT;
        copy_index(index, &scratch, "index", true, &mut index_budget)?;
        // Even rev-parse --shared-index-path freshens the original shared
        // index's timestamp. Locate candidates without letting Git open it.
        for candidate in fs::read_dir(index.parent().ok_or(Failure::Git)?)? {
            git.remaining()?;
            let candidate = candidate?;
            let name = candidate.file_name();
            if let Some(name) = name.to_str()
                && name
                    .strip_prefix("sharedindex.")
                    .is_some_and(|oid| valid_oid(oid.as_bytes()))
            {
                copy_index(&candidate.path(), &scratch, name, false, &mut index_budget)?;
            }
        }
        for (base, info) in [
            (common, "info/exclude"),
            (common, "info/attributes"),
            (git_dir, "info/sparse-checkout"),
        ] {
            symlink(base.join(info), scratch.0.join(info))?;
        }
        Ok(Self {
            git,
            root: root.clone(),
            root_directory: Arc::clone(&layout.root_directory),
            worktree: layout.worktree.clone(),
            scratch,
            head,
            settings,
        })
    }

    fn command(&self, directory: &Arc<File>, worktree: &Path) -> Command {
        let mut command = self
            .scratch
            .object_command(self.git.in_directory(directory), worktree);
        for setting in &self.settings {
            command.arg("-c").arg(OsStr::from_bytes(setting));
        }
        command
    }

    fn root_command(&self) -> Command {
        self.command(&self.root_directory, Path::new("."))
    }

    fn scoped_command(&self, scope: &Scope) -> Command {
        self.command(&scope.directory, &self.worktree)
    }

    fn head_commit_time(&self) -> Option<SystemTime> {
        // Read the inventory's pinned HEAD without loading worktree log settings.
        let output = self
            .git
            .limited(WORKTREE_RECENCY_TIME_LIMIT)
            .run(
                self.root_command()
                    .args(["log", "-1", "--no-walk", "--format=%ct", "HEAD", "--"]),
                32,
            )
            .ok()?;
        if output.code() != Some(0) {
            return None;
        }
        let seconds = std::str::from_utf8(trimmed_line(&output.data.bytes))
            .ok()?
            .parse()
            .ok()?;
        SystemTime::UNIX_EPOCH.checked_add(Duration::from_secs(seconds))
    }

    fn status(&self, scope: &Scope) -> Result<Bounded> {
        let output = self.git.run(
            self.scoped_command(scope).args([
                "status",
                "--porcelain=v2",
                "-z",
                "--untracked-files=all",
                "--renames",
                "--ignore-submodules=dirty",
                "--",
                ".",
            ]),
            STATUS_LIMIT,
        )?;
        if output.data.capped {
            return Err(Failure::InventoryLimit);
        }
        if output.code() != Some(0) {
            return Err(Failure::Git);
        }
        Ok(output.data)
    }

    fn comparison_inventory(&self, scope: &Scope, comparison: &Comparison) -> Result<Bounded> {
        let output = self.git.run(
            self.scoped_command(scope).args([
                "diff",
                "--raw",
                "--no-abbrev",
                "-z",
                "--no-relative",
                "--find-renames",
                "--no-ext-diff",
                "--no-textconv",
                "--ignore-submodules=dirty",
                &comparison.oid,
                "--",
                ".",
            ]),
            STATUS_LIMIT,
        )?;
        if output.data.capped {
            return Err(Failure::InventoryLimit);
        }
        if output.code() != Some(0) {
            return Err(Failure::Git);
        }
        Ok(output.data)
    }

    fn comparison_tree(
        &self,
        scope: &Scope,
        comparison: &Comparison,
        paths: &[&Path],
    ) -> Result<FastMap<PathBuf, FileBlob>> {
        let mut tree = FastMap::default();
        if paths.is_empty() {
            return Ok(tree);
        }
        let prefix = scope
            .cwd
            .strip_prefix(&self.root)
            .map_err(|_| Failure::Cwd)?;
        let requested: FastSet<_> = paths.iter().copied().collect();
        let mut remaining = paths.iter().map(|path| prefix.join(path)).peekable();
        while remaining.peek().is_some() {
            self.git.remaining()?;
            let mut batch = Vec::new();
            let mut budget = LIST_LIMIT;
            while let Some(path) = remaining.peek() {
                let size = path.as_os_str().len() + 1 + std::mem::size_of::<usize>();
                if size > LIST_LIMIT {
                    return Err(Failure::InventoryLimit);
                }
                let Some(next) = budget.checked_sub(size) else {
                    break;
                };
                budget = next;
                batch.push(remaining.next().ok_or(Failure::Git)?);
            }
            // Git::command already makes pathspecs literal. Nonrecursive
            // lookup also avoids scanning a branch directory at a file path.
            let output = self.git.run(
                self.root_command()
                    .args(["ls-tree", "-z", "--full-tree", &comparison.oid, "--"])
                    .args(batch),
                STATUS_LIMIT,
            )?;
            if output.data.capped {
                return Err(Failure::InventoryLimit);
            }
            if output.code() != Some(0) {
                return Err(Failure::Git);
            }
            for record in output.data.bytes.split_inclusive(|byte| *byte == 0) {
                self.git.remaining()?;
                let record = record.strip_suffix(b"\0").ok_or(Failure::Git)?;
                let separator = record
                    .iter()
                    .position(|byte| *byte == b'\t')
                    .ok_or(Failure::Git)?;
                let parts: Vec<_> = record[..separator].split(|byte| *byte == b' ').collect();
                let [mode, kind, oid] = parts.as_slice() else {
                    return Err(Failure::Git);
                };
                if *mode == b"040000" && *kind == b"tree" {
                    continue;
                }
                let blob = FileBlob::parse(mode, oid).ok_or(Failure::Git)?;
                if let Some(path) = scope.relative(&self.root, &record[separator + 1..])
                    && requested.contains(path.as_path())
                {
                    tree.insert(path, blob);
                }
            }
        }
        Ok(tree)
    }

    fn worktree_oid(&self, scope: &Scope, path: &Path, kind: Kind) -> Result<Vec<u8>> {
        let Current::Regular(stamp, file) = scope.inspect(path)? else {
            return Err(Failure::Stale);
        };
        if kind != Kind::Regular(stamp) {
            return Err(Failure::Stale);
        }
        let output = self.git.run_with(
            self.root_command()
                .args(["hash-object", "--no-filters", "--stdin"]),
            256,
            Stdio::from(file.try_clone()?),
            |_| false,
        )?;
        if output.code() != Some(0) || !valid_oid(trimmed_line(&output.data.bytes)) {
            return Err(Failure::Git);
        }
        if Stamp::from(&file.metadata()?) != stamp {
            return Err(Failure::Stale);
        }
        Ok(trimmed_line(&output.data.bytes).to_vec())
    }

    fn incoming_staged_renames(&self, scope: &Scope) -> Result<FastSet<Vec<u8>>> {
        // A scoped status can report an inbound rename as an addition. Check
        // the pinned HEAD and copied index, without scanning worktree files
        // outside the selected directory, before using those index blobs.
        let output = self.git.limited(RENAME_SCAN_TIME_LIMIT).run(
            self.root_command().args([
                "diff",
                "--cached",
                "--name-status",
                "-z",
                "--find-renames",
                "--diff-filter=RC",
                "--no-ext-diff",
                "--no-textconv",
                "--ignore-submodules=all",
                "--",
            ]),
            STATUS_LIMIT,
        )?;
        if output.code() != Some(0) {
            return Err(Failure::Git);
        }
        let mut incoming = FastSet::default();
        let mut parts = output
            .data
            .bytes
            .split_inclusive(|b| *b == 0)
            .map(|part| part.strip_suffix(b"\0").ok_or(Failure::Git));
        while let Some(status) = parts.next().transpose()? {
            if !status.starts_with(b"R") && !status.starts_with(b"C") {
                return Err(Failure::Git);
            }
            let old = parts.next().ok_or(Failure::Git)??;
            let new = parts.next().ok_or(Failure::Git)??;
            if scope.relative(&self.root, old).is_none()
                && scope.relative(&self.root, new).is_some()
            {
                incoming.insert(new.to_vec());
            }
        }
        Ok(incoming)
    }

    fn numstats<'a>(
        &self,
        git: Git,
        scope: &Scope,
        entries: &[&'a Entry],
        side: DiffSide,
        blobs: &FastSet<&[u8]>,
        comparison: Option<&Comparison>,
    ) -> Result<FastMap<&'a Path, LineStats>> {
        let mut command = self.scoped_command(scope);
        command.args([
            "diff",
            "--numstat",
            "-z",
            "--relative",
            "--find-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=all",
        ]);
        if side == DiffSide::Staged {
            command.arg("--cached");
        } else if side == DiffSide::Compare {
            command.arg(comparison.ok_or(Failure::Git)?.oid.as_str());
        }
        command.arg("--");
        // Only include displayed candidates and their authorized rename sources.
        // A visible row's JSON uses more bytes than its literal path arguments.
        let mut path_budget = LIST_LIMIT;
        let mut rows = Vec::new();
        for entry in entries {
            if !entry.numstat_eligible(side)
                || entry
                    .blobs(side)
                    .any(|blob| !blobs.contains(blob.oid.as_slice()))
            {
                continue;
            }
            let paths = [Some(entry.path.as_path()), entry.rename_source(side)];
            let bytes = paths
                .iter()
                .flatten()
                .map(|path| path.as_os_str().len() + 1)
                .sum();
            let Some(remaining) = path_budget.checked_sub(bytes) else {
                break;
            };
            path_budget = remaining;
            command.args(paths.into_iter().flatten());
            rows.push(entry);
        }
        if rows.is_empty() {
            return Ok(FastMap::default());
        }
        let output = git.run(&mut command, STATUS_LIMIT)?;
        if output.code() != Some(0) {
            return Err(Failure::Git);
        }
        let stats = parse_numstats(&output.data.bytes)?;
        Ok(rows
            .into_iter()
            .filter_map(|entry| {
                let row = stats
                    .get(entry.path.as_os_str().as_bytes())
                    .copied()
                    .flatten()?;
                let old = entry
                    .rename_source(side)
                    .map(|path| path.as_os_str().as_bytes());
                if row.old_path != old
                    || git.remaining().is_err()
                    || side != DiffSide::Staged
                        && scope.inspect(&entry.path).ok()?.kind() != entry.kind
                {
                    return None;
                }
                Some((
                    entry.path.as_path(),
                    if side == DiffSide::Compare {
                        row.stats
                    } else {
                        row.line_stats()?
                    },
                ))
            })
            .collect())
    }

    fn available_blobs<'a>(
        &self,
        git: Git,
        oids: impl Iterator<Item = &'a [u8]>,
    ) -> Result<FastSet<&'a [u8]>> {
        // One missing baseline would make Git discard the whole numstat batch.
        // Check object types in one pass without reading blob contents into Rust.
        let mut seen = FastSet::default();
        let oids: Vec<_> = oids.filter(|oid| seen.insert(*oid)).collect();
        let mut available = FastSet::default();
        if oids.is_empty() {
            return Ok(available);
        }
        let mut input = self.scratch.file("numstat-blobs")?;
        for oid in &oids {
            input.write_all(oid)?;
            input.write_all(b"\n")?;
        }
        let output = git.run_with(
            self.root_command()
                .args(["cat-file", "--batch-check=%(objecttype)"]),
            oids.len() * (64 + b" missing\n".len()),
            Stdio::from(File::open(self.scratch.0.join("numstat-blobs"))?),
            |_| false,
        )?;
        if output.code() != Some(0) {
            return Err(Failure::Git);
        }
        let mut lines = output.data.bytes.split_inclusive(|byte| *byte == b'\n');
        for oid in oids {
            match lines.next() {
                Some(b"blob\n") => {
                    available.insert(oid);
                }
                Some(_) => {}
                None => return Err(Failure::Git),
            }
        }
        if lines.next().is_some() {
            return Err(Failure::Git);
        }
        Ok(available)
    }

    fn blob(&self, oid: &[u8], limit: usize) -> Result<Bounded> {
        read_blob(self.git, &mut self.root_command(), oid, limit)
    }

    fn hunks(&self, old: Option<&[u8]>, new: Option<&[u8]>) -> Result<Bounded> {
        diff_hunks(self.git, &self.scratch, old, new)
    }
}

fn read_blob(git: Git, command: &mut Command, oid: &[u8], limit: usize) -> Result<Bounded> {
    if !valid_oid(oid) {
        return Err(Failure::Git);
    }
    let output = git.run(
        command
            .args(["cat-file", "blob", "--end-of-options"])
            .arg(OsStr::from_bytes(oid)),
        limit,
    )?;
    if !output.data.capped && output.code() != Some(0) {
        return Err(Failure::Git);
    }
    Ok(output.data)
}

fn diff_hunks(
    git: Git,
    scratch: &Scratch,
    old: Option<&[u8]>,
    new: Option<&[u8]>,
) -> Result<Bounded> {
    let write = |name: &'static str, data: Option<&[u8]>| -> Result<&str> {
        if let Some(data) = data {
            scratch.file(name)?.write_all(data)?;
            Ok(name)
        } else {
            Ok("/dev/null")
        }
    };
    let before = write("before", old)?;
    let after = write("after", new)?;
    // Even a parent worktree of TMPDIR must not supply diff settings.
    let mut command = git.command(&scratch.0);
    command.env("GIT_DIR", scratch.0.join("no-git"));
    let output = git.run(
        command.args([
            "diff",
            "--no-index",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--",
            before,
            after,
        ]),
        DETAIL_LIMIT,
    )?;
    if !output.data.capped && !matches!(output.code(), Some(0 | 1)) {
        return Err(Failure::Git);
    }
    Ok(output.data)
}

struct WorktreeList {
    main: Option<PathBuf>,
    common: PathBuf,
    data: Bounded,
}

impl WorktreeList {
    fn read(git: Git, current: &Scope, layout: &RepoLayout) -> Result<Self> {
        let output = git.run(
            layout
                .live_command(git, current)
                .args(["worktree", "list", "--porcelain", "-z"]),
            WORKTREE_LIST_LIMIT,
        )?;
        if !output.data.capped && output.code() != Some(0) {
            return Err(Failure::Git);
        }
        let (main, _) = worktree_records(&output.data.bytes)
            .next()
            .ok_or(Failure::Git)?;
        Ok(Self {
            main: absolute_git_path(main)?.canonicalize().ok(),
            common: layout.common.canonicalize()?,
            data: output.data,
        })
    }

    fn paths<'a>(
        &'a self,
        git: Git,
        current: &'a Scope,
        layout: &'a RepoLayout,
    ) -> impl Iterator<Item = Result<PathBuf>> + 'a {
        let mut seen = FastSet::default();
        worktree_records(&self.data.bytes).filter_map(move |(path, available)| {
            if let Err(error) = git.remaining() {
                return Some(Err(error));
            }
            if !available {
                return None;
            }
            let main = self.main.as_ref()?;
            let path = absolute_git_path(path).ok()?.canonicalize().ok()?;
            // The main checkout bounds discovery but is not a linked scope.
            // The current scope represents its own worktree, even for a session
            // cwd below that worktree's root. Do not widen it to that root.
            (path != *main
                && path.starts_with(main)
                && path != layout.root
                && current.allows(&path)
                && seen.insert(path.clone()))
            .then_some(Ok(path))
        })
    }

    fn open(&self, git: Git, current: &Scope, path: PathBuf) -> Result<(Scope, RepoLayout)> {
        let mut scope = current.worktree(path)?;
        let layout = RepoLayout::read(git, &mut scope).map_err(|error| match error {
            Failure::Cwd | Failure::Unavailable(Unavailable::Worktree) => Failure::UnknownScope,
            _ => error,
        })?;
        // A stale registration can now point at a different checkout, or at a
        // directory where Git would fall back to an enclosing worktree.
        if layout.root != scope.cwd
            || layout.common.canonicalize().ok().as_deref() != Some(self.common.as_path())
        {
            return Err(Failure::UnknownScope);
        }
        Ok((scope, layout))
    }

    fn resolve(
        &self,
        git: Git,
        current: &Scope,
        layout: &RepoLayout,
        id: &str,
    ) -> Result<(Scope, RepoLayout)> {
        for path in self.paths(git, current, layout) {
            let path = path?;
            if worktree_scope_id(&path) == id {
                return self.open(git, current, path);
            }
        }
        Err(Failure::UnknownScope)
    }
}

fn worktree_records(bytes: &[u8]) -> impl Iterator<Item = (&[u8], bool)> {
    let mut fields = bytes.split_inclusive(|byte| *byte == 0);
    std::iter::from_fn(move || {
        let path = fields
            .next()?
            .strip_suffix(&[0])?
            .strip_prefix(b"worktree ")?;
        let mut available = true;
        loop {
            let field = fields.next()?.strip_suffix(&[0])?;
            if field.is_empty() {
                return Some((path, available));
            }
            if matches!(field, b"bare" | b"prunable") || field.starts_with(b"prunable ") {
                available = false;
            }
        }
    })
}

fn worktree_scope_id(path: &Path) -> String {
    let hash = Sha256::digest(path.as_os_str().as_bytes());
    let prefix = u64::from_be_bytes(std::array::from_fn(|index| hash[index]));
    format!("wt-{prefix:016x}")
}

fn absolute_git_path(bytes: &[u8]) -> Result<PathBuf> {
    let path = Path::new(OsStr::from_bytes(bytes));
    if !path.is_absolute() {
        return Err(Failure::Cwd);
    }
    Ok(path.to_path_buf())
}

fn trimmed_line(bytes: &[u8]) -> &[u8] {
    bytes.strip_suffix(b"\n").unwrap_or(bytes)
}

fn valid_oid(bytes: &[u8]) -> bool {
    matches!(bytes.len(), 40 | 64) && bytes.iter().all(u8::is_ascii_hexdigit)
}

fn copy_index(
    source: &Path,
    scratch: &Scratch,
    name: &str,
    optional: bool,
    budget: &mut u64,
) -> Result<()> {
    let source = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(source)
    {
        Ok(file) => file,
        Err(error) if optional && error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let meta = source.metadata()?;
    if !meta.is_file() || meta.len() > *budget {
        return Err(Failure::InventoryLimit);
    }
    let mut copy = scratch.file(name)?;
    let copied = io::copy(&mut source.take(*budget + 1), &mut copy)?;
    *budget = budget.checked_sub(copied).ok_or(Failure::InventoryLimit)?;
    // Git rechecks cached entries whose mtime is as new as the index.
    copy.set_modified(meta.modified()?)?;
    Ok(())
}

struct Bounded {
    bytes: Vec<u8>,
    capped: bool,
}

impl Bounded {
    fn new(mut bytes: Vec<u8>, limit: usize) -> Self {
        let capped = bytes.len() > limit;
        bytes.truncate(limit);
        Self { bytes, capped }
    }

    fn read_file(mut file: File, stamp: Stamp, limit: usize) -> Result<Self> {
        let mut bytes = Vec::new();
        Read::by_ref(&mut file)
            .take((limit + 1) as u64)
            .read_to_end(&mut bytes)?;
        if Stamp::from(&file.metadata()?) != stamp {
            return Err(Failure::Stale);
        }
        Ok(Self::new(bytes, limit))
    }

    fn text(&self) -> Option<&str> {
        if self.bytes.contains(&0) {
            return None;
        }
        match std::str::from_utf8(&self.bytes) {
            Ok(text) => Some(text),
            Err(error) if self.capped && error.error_len().is_none() => {
                std::str::from_utf8(&self.bytes[..error.valid_up_to()]).ok()
            }
            Err(_) => None,
        }
    }
}

struct RenameSource {
    path: PathBuf,
    kind: Kind,
}

struct Entry {
    path: PathBuf,
    source: Option<RenameSource>,
    display: String,
    head: Option<FileBlob>,
    index: Option<FileBlob>,
    worktree_mode: Option<&'static str>,
    kind: Kind,
    redacted_source: bool,
    unmerged: bool,
    untracked: bool,
    status: &'static str,
    staged_status: Option<&'static str>,
    worktree_status: Option<&'static str>,
}

struct FileBlob {
    mode: &'static str,
    oid: Vec<u8>,
}

impl FileBlob {
    fn parse(mode: &[u8], oid: &[u8]) -> Option<Self> {
        let mode = file_mode(mode)?;
        (valid_oid(oid) && oid.iter().any(|b| *b != b'0')).then(|| Self {
            mode,
            oid: oid.to_vec(),
        })
    }
}

fn file_mode(mode: &[u8]) -> Option<&'static str> {
    Some(match mode {
        b"100644" => "100644",
        b"100755" => "100755",
        b"120000" => "120000",
        b"160000" => "160000",
        _ => return None,
    })
}

fn file_status(code: u8) -> Result<Option<&'static str>> {
    Ok(Some(match code {
        b'M' => "M",
        b'A' => "A",
        b'D' => "D",
        b'R' => "R",
        b'C' => "C",
        b'T' => "T",
        b'U' => "U",
        b'.' => return Ok(None),
        _ => return Err(Failure::Git),
    }))
}

impl Entry {
    fn status(&self, side: DiffSide) -> Option<&'static str> {
        match side {
            DiffSide::Staged => self.staged_status,
            DiffSide::Worktree | DiffSide::Compare => self.worktree_status,
        }
    }

    fn rename_source(&self, side: DiffSide) -> Option<&Path> {
        if matches!(self.status(side), Some("R" | "C")) {
            self.source.as_ref().map(|source| source.path.as_path())
        } else {
            None
        }
    }

    fn before(&self, side: DiffSide) -> Option<&FileBlob> {
        if self.redacted_source {
            return None;
        }
        match side {
            DiffSide::Staged => self.head.as_ref(),
            DiffSide::Worktree | DiffSide::Compare => self.index.as_ref(),
        }
    }

    fn blobs(&self, side: DiffSide) -> impl Iterator<Item = &FileBlob> {
        let after = (side == DiffSide::Staged)
            .then_some(self.index.as_ref())
            .flatten();
        self.before(side).into_iter().chain(after)
    }

    fn numstat_eligible(&self, side: DiffSide) -> bool {
        self.status(side).is_some()
            && !self.redacted_source
            && !(side != DiffSide::Staged && self.untracked)
            && self.unavailable(side).is_none()
    }

    fn unavailable(&self, side: DiffSide) -> Option<&'static str> {
        let worktree = side != DiffSide::Staged;
        if worktree && self.kind == Kind::Symlink
            || self.blobs(side).any(|file| file.mode == "120000")
        {
            Some("symlink")
        } else if worktree && self.kind == Kind::Other
            || self.blobs(side).any(|file| file.mode == "160000")
        {
            Some("not a regular file")
        } else {
            None
        }
    }
}

#[derive(Serialize)]
struct FileRow {
    id: String,
    path: String,
    old_path: Option<String>,
    status: &'static str,
    staged_status: Option<&'static str>,
    worktree_status: Option<&'static str>,
    additions: Option<usize>,
    deletions: Option<usize>,
    staged_additions: Option<usize>,
    staged_deletions: Option<usize>,
    binary: bool,
    untracked: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    unmerged: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<u64>,
}

#[derive(Serialize)]
struct ScopeRow {
    #[serde(flatten)]
    scope: ScopeInfo,
    changed: bool,
    files: usize,
    branch: Option<String>,
    #[serde(skip)]
    updated_at: Option<SystemTime>,
    #[serde(rename = "updated_at")]
    updated_epoch: Option<u64>,
}

impl ScopeRow {
    fn read(git: Git, scope: &Scope, layout: &RepoLayout, session_id: &str) -> Result<Self> {
        // Count the eligible inventory, before the list's display limits or
        // blob reads. In particular, status-only nested directories do not count.
        let snapshot = Snapshot::read(scope, layout, session_id, git)?;
        let files = snapshot.entries.len();
        git.remaining()?;
        let branch = scope_branch(git, scope);
        // A missing date does not invalidate a successfully read inventory.
        let updated_at = if snapshot.repo.head.is_empty() {
            scope
                .directory
                .metadata()
                .ok()
                .and_then(|meta| meta.modified().ok())
        } else {
            snapshot.repo.head_commit_time()
        };
        let updated_epoch = updated_at
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|elapsed| elapsed.as_secs());
        Ok(Self {
            scope: scope.info(),
            changed: files != 0,
            files,
            branch,
            updated_at,
            updated_epoch,
        })
    }

    fn sort_by_recency(scopes: &mut [Self]) {
        scopes.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.scope.label.cmp(&b.scope.label))
                .then_with(|| a.scope.id.cmp(&b.scope.id))
        });
    }
}

fn scope_branch(git: Git, scope: &Scope) -> Option<String> {
    let output = git
        .run(
            git.in_directory(&scope.directory)
                .args(["symbolic-ref", "--short", "HEAD"]),
            4 * 1024,
        )
        .ok()?;
    if output.code() != Some(0) {
        return None;
    }
    let branch = trimmed_line(&output.data.bytes);
    (!branch.is_empty()).then(|| String::from_utf8_lossy(branch).into_owned())
}

#[derive(Serialize)]
struct PlainScopeRow {
    id: String,
    label: String,
    path: String,
    branch: Option<String>,
    is_current: bool,
    dirty: bool,
    file_count: usize,
}

#[derive(Serialize)]
struct BranchRow {
    name: String,
    worktree: Option<String>,
    current: bool,
    updated_at: u64,
}

#[derive(Serialize)]
struct ScopesReply<Row> {
    source: &'static str,
    git_available: bool,
    current_path: String,
    scopes: Vec<Row>,
    branches: Vec<BranchRow>,
    truncated: bool,
    reason: Option<&'static str>,
}

impl<Row> ScopesReply<Row> {
    fn truncate(&mut self, reason: &'static str) {
        self.truncated = true;
        self.reason.get_or_insert(reason);
    }
}

fn list_scopes(git: Git, current: &mut Scope, session_id: &str) -> Result<Response> {
    // Leave time to verify the session and return partial results before the
    // outer request deadline fires.
    let git = Git {
        deadline: git.deadline - SCAN_RESPONSE_MARGIN,
    };
    let layout = match RepoLayout::read(git, current) {
        Ok(layout) => layout,
        Err(Failure::Unavailable(unavailable)) => {
            let list = ListReply::plain(current, unavailable, git.deadline)?;
            let ScopeInfo {
                id,
                label,
                path,
                current,
            } = list.scope;
            return Ok(Json(ScopesReply {
                source: list.source,
                git_available: list.git_available,
                current_path: path.clone(),
                scopes: vec![PlainScopeRow {
                    id,
                    label,
                    path,
                    branch: None,
                    is_current: current,
                    dirty: false,
                    file_count: list.files.len(),
                }],
                branches: Vec::new(),
                truncated: list.truncated,
                reason: list.reason,
            })
            .into_response());
        }
        Err(error) => return Err(error),
    };
    let row = ScopeRow::read(git, current, &layout, session_id)?;
    let mut reply = ScopesReply {
        source: "git",
        git_available: true,
        current_path: row.scope.path.clone(),
        scopes: vec![row],
        branches: Vec::new(),
        truncated: false,
        reason: None,
    };
    let worktrees = match WorktreeList::read(git.limited(WORKTREE_TIME_LIMIT), current, &layout) {
        Ok(worktrees) => worktrees,
        Err(error) => {
            reply.truncate(match error {
                Failure::Timeout => SCOPES_TIMEOUT,
                _ => SCOPES_FAILED,
            });
            return Ok(Json(reply).into_response());
        }
    };
    if worktrees.data.capped {
        reply.truncate(SCOPES_TRUNCATED);
    }
    for path in worktrees.paths(git, current, &layout) {
        let Ok(path) = path else {
            reply.truncate(SCOPES_TIMEOUT);
            break;
        };
        let per_tree = git.limited(WORKTREE_TIME_LIMIT);
        let row = (|| {
            let (scope, layout) = worktrees.open(per_tree, current, path)?;
            let row = ScopeRow::read(per_tree, &scope, &layout, session_id)?;
            scope.verify_directory()?;
            Ok(row)
        })();
        match row {
            Ok(_) if reply.scopes.len() == WORKTREE_LIMIT => {
                reply.truncate(SCOPES_TRUNCATED);
                break;
            }
            Ok(row) => reply.scopes.push(row),
            Err(Failure::Timeout) => reply.truncate(SCOPES_TIMEOUT),
            Err(Failure::InventoryLimit) => {
                reply.truncate("worktree inventory exceeds the collection limit");
            }
            Err(_) => continue,
        }
    }
    ScopeRow::sort_by_recency(&mut reply.scopes[1..]);
    match read_branches(git, &layout, &reply.scopes) {
        Ok((branches, truncated)) => {
            reply.branches = branches;
            if truncated {
                reply.truncate("branch list truncated");
            }
        }
        Err(Failure::Timeout) => reply.truncate(SCOPES_TIMEOUT),
        Err(_) => reply.truncate(SCOPES_FAILED),
    }
    Ok(Json(reply).into_response())
}

fn read_branches(
    git: Git,
    layout: &RepoLayout,
    scopes: &[ScopeRow],
) -> Result<(Vec<BranchRow>, bool)> {
    const BRANCH_LIMIT: usize = 500;
    let output = git.run(
        git.in_directory(&layout.root_directory).args([
            "for-each-ref",
            "--format=%(refname:short)%00%(committerdate:unix)",
            "refs/heads",
        ]),
        LIST_LIMIT,
    )?;
    if output.code() != Some(0) {
        return Err(Failure::Git);
    }
    let mut branches = Vec::new();
    let mut truncated = output.data.capped;
    for line in output.data.bytes.split(|byte| *byte == b'\n') {
        let Some(separator) = line.iter().rposition(|byte| *byte == 0) else {
            continue;
        };
        let name = String::from_utf8_lossy(&line[..separator]);
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        if branches.len() == BRANCH_LIMIT {
            truncated = true;
            break;
        }
        let checked_out = scopes
            .iter()
            .find(|row| row.branch.as_deref() == Some(name));
        branches.push(BranchRow {
            name: name.to_string(),
            worktree: checked_out.map(|row| row.scope.path.clone()),
            current: checked_out.is_some_and(|row| row.scope.current),
            updated_at: std::str::from_utf8(&line[separator + 1..])
                .ok()
                .and_then(|timestamp| timestamp.trim().parse().ok())
                .unwrap_or(0),
        });
    }
    branches.sort_by(|a, b| {
        b.updated_at
            .cmp(&a.updated_at)
            .then_with(|| a.name.cmp(&b.name))
    });
    Ok((branches, truncated))
}

fn read_changes(
    git: Git,
    current: &mut Scope,
    session_id: &str,
    scope_id: Option<String>,
    compare: Option<String>,
    detail: Option<DetailRequest>,
) -> Result<Response> {
    if detail.as_ref().is_some_and(|request| {
        request.side.is_err()
            || compare.is_none() && matches!(request.side, Ok(Some(DiffSide::Compare)))
    }) {
        return Err(Failure::UnknownSide);
    }
    with_scope(
        git,
        current,
        scope_id.as_deref(),
        |scope, source| match source {
            ScopeSource::Git(layout) => {
                if detail
                    .as_ref()
                    .is_some_and(|request| request.revision.is_none())
                {
                    return Err(Failure::Stale);
                }
                let comparison = compare
                    .as_deref()
                    .map(|name| Comparison::read(git, layout, name))
                    .transpose()
                    .map_err(|error| match error {
                        Failure::CompareBranchNotFound if detail.is_some() => Failure::Stale,
                        error => error,
                    })?;
                let mut snapshot = Snapshot::read(scope, layout, session_id, git)?;
                if let Some(comparison) = comparison {
                    snapshot.compare(comparison, layout)?;
                }
                let response = snapshot.respond(detail)?;
                if let Some(comparison) = &snapshot.comparison {
                    match Comparison::read(git, layout, &comparison.name) {
                        Ok(current) if &current == comparison => {}
                        Ok(_) | Err(Failure::CompareBranchNotFound) => return Err(Failure::Stale),
                        Err(error) => return Err(error),
                    }
                }
                Ok(response)
            }
            ScopeSource::Plain(unavailable) if detail.is_none() && compare.is_none() => Ok(Json(
                ListReply::plain(scope, unavailable, git.deadline - SCAN_RESPONSE_MARGIN)?,
            )
            .into_response()),
            ScopeSource::Plain(Unavailable::Worktree)
                if detail
                    .as_ref()
                    .and_then(|request| request.revision.as_deref())
                    .is_some_and(is_git_revision) =>
            {
                Err(Failure::Stale)
            }
            ScopeSource::Plain(_) => Err(Failure::NotGitRepository),
        },
    )
}

impl Comparison {
    fn read(git: Git, layout: &RepoLayout, name: &str) -> Result<Self> {
        let refname = format!("refs/heads/{name}");
        // Validate the full ref rather than --branch, which expands @{-n}.
        let checked = git.run(
            layout
                .live_root_command(git)
                .args(["check-ref-format", &refname]),
            PROBE_LIMIT,
        )?;
        if checked.code() != Some(0) {
            return Err(Failure::CompareInput);
        }
        let refs = git.run(
            layout
                .live_root_command(git)
                .args(["for-each-ref", "--format=%(refname)", &refname]),
            STATUS_LIMIT,
        )?;
        if refs.data.capped {
            return Err(Failure::InventoryLimit);
        }
        if refs.code() != Some(0) {
            return Err(Failure::Git);
        }
        if !refs
            .data
            .bytes
            .split(|byte| *byte == b'\n')
            .any(|line| line == refname.as_bytes())
        {
            return Err(Failure::CompareBranchNotFound);
        }
        let commit = format!("{refname}^{{commit}}");
        let resolved = git.run(
            layout.live_root_command(git).args([
                "rev-parse",
                "--verify",
                "--quiet",
                "--end-of-options",
                &commit,
            ]),
            256,
        )?;
        match resolved.code() {
            Some(0)
                if !resolved.data.capped
                    && layout.valid_commit_id(trimmed_line(&resolved.data.bytes)) =>
            {
                Ok(Self {
                    name: name.to_owned(),
                    oid: as_git_str(trimmed_line(&resolved.data.bytes))?.to_owned(),
                })
            }
            Some(1) => Err(Failure::CompareBranchNotFound),
            _ => Err(Failure::Git),
        }
    }
}

enum ScopeSource<'a> {
    Git(&'a RepoLayout),
    Plain(Unavailable),
}

fn repo_scope(
    git: Git,
    current: &Scope,
    layout: RepoLayout,
    scope_id: Option<&str>,
) -> Result<(Option<Scope>, RepoLayout)> {
    if let Some(id) = scope_id {
        let worktrees = WorktreeList::read(git, current, &layout)?;
        let (scope, layout) = worktrees.resolve(git, current, &layout, id)?;
        Ok((Some(scope), layout))
    } else {
        Ok((None, layout))
    }
}

fn with_scope<T>(
    git: Git,
    current: &mut Scope,
    scope_id: Option<&str>,
    read: impl FnOnce(&Scope, ScopeSource<'_>) -> Result<T>,
) -> Result<T> {
    let resolved = RepoLayout::read(git, current)
        .map_err(|error| match error {
            Failure::Unavailable(_) if scope_id.is_some() => Failure::UnknownScope,
            error => error,
        })
        .and_then(|layout| repo_scope(git, current, layout, scope_id));
    let (scope, layout) = match resolved {
        Ok(resolved) => resolved,
        Err(Failure::Unavailable(unavailable)) => {
            return read(current, ScopeSource::Plain(unavailable));
        }
        Err(error) => return Err(error),
    };
    let result = read(scope.as_ref().unwrap_or(current), ScopeSource::Git(&layout))?;
    layout.verify_root()?;
    if let Some(scope) = scope {
        scope.verify_directory()?;
    }
    Ok(result)
}

fn update_index(
    git: Git,
    state: &ServeState,
    store: &SessionStore,
    session_id: &str,
    operation: IndexOperation,
    input: IndexUpdate,
) -> Result<Response> {
    let (key, requested) = match (input.ids.as_deref(), input.paths.as_deref()) {
        (Some(ids), _) => (IndexKey::Id, ids),
        (None, Some(paths)) => (IndexKey::Path, paths),
        (None, None) => return Err(Failure::IndexInput),
    };
    if requested.is_empty() {
        return Err(Failure::EmptyChangesPaths);
    }
    if requested.len() > FILE_LIMIT {
        return Err(Failure::TooManyChangesPaths);
    }
    let Selection { scope_id, dir } = Selection::new(input.scope, input.dir)?;
    // Only a matching Git revision can bind an index write to the default cwd.
    let policy = if input.revision.starts_with(PLAIN_REVISION_PREFIX) {
        CwdPolicy::Recorded
    } else {
        CwdPolicy::RecordedOrDefault
    };
    let mut current = Scope::new(state, store, session_id, policy)?;
    current.navigate(dir)?;
    let _permit = INDEX_WRITE_CAPACITY
        .try_acquire()
        .map_err(|_| Failure::Busy)?;
    let probe = git.limited(TIME_LIMIT);
    let layout = RepoLayout::read(probe, &mut current).map_err(|error| match error {
        Failure::Unavailable(Unavailable::Worktree) if is_git_revision(&input.revision) => {
            Failure::Stale
        }
        error => error,
    })?;
    let (selected, layout) = repo_scope(probe, &current, layout, scope_id.as_deref())?;
    let scope = selected.as_ref().unwrap_or(&current);
    let verify_scope = || -> Result<()> {
        current.verify(state, store, session_id)?;
        if let Some(scope) = &selected {
            scope.verify_directory()?;
        }
        layout.verify_root()
    };
    let snapshot = Snapshot::read(scope, &layout, session_id, probe)?;
    snapshot.require_revision(Some(&input.revision))?;
    let (list, visible) = snapshot.list(true);
    // Bind every path to the pinned checkout, not the browsed directory's
    // name when Git eventually starts resolving pathspecs.
    let prefix = scope
        .cwd
        .strip_prefix(&layout.root)
        .map_err(|_| Failure::Cwd)?;
    let (paths, revert) = match operation {
        IndexOperation::Revert => {
            let plan = revert_targets(&list.files, &visible, requested, key, prefix)?;
            (plan.paths, Some((plan.restore, plan.delete)))
        }
        IndexOperation::Stage | IndexOperation::Unstage => {
            let side = match operation {
                IndexOperation::Stage => DiffSide::Worktree,
                IndexOperation::Unstage => DiffSide::Staged,
                IndexOperation::Revert => unreachable!(),
            };
            let targets = index_targets(&list.files, &visible, requested, key, side)?;
            if targets.is_empty() {
                verify_scope()?;
                return Ok(Json(list).into_response());
            }
            let paths: FastMap<_, _> = targets
                .into_iter()
                .map(|(path, kind)| (prefix.join(path), kind))
                .collect();
            snapshot.verify_index_targets(&paths)?;
            (paths, None)
        }
    };
    let has_head = !snapshot.repo.head.is_empty();
    let pathspecs: Vec<_> = match &revert {
        Some((restore, _)) => restore
            .iter()
            .map(|path| exact_index_pathspec(path))
            .collect(),
        None => paths
            .keys()
            .map(|path| exact_index_pathspec(path))
            .collect(),
    };
    drop(snapshot);

    if let Some((restore, delete)) = revert {
        revert_worktree(git, &layout, &paths, &restore, &delete, &verify_scope)?;
    } else {
        let verify_write = || {
            // Inspect exact paths from the same root Git will use. A missing
            // path is valid only if it was already missing in the snapshot.
            for (path, expected) in &paths {
                if Scope::inspect_at(&layout.root_directory, path)?.kind() != *expected {
                    return Err(Failure::Stale);
                }
            }
            verify_scope()
        };
        operation.run(git, &layout, has_head, &pathspecs, verify_write)?;
    }
    let refresh = || -> Result<Response> {
        let snapshot = Snapshot::read(scope, &layout, session_id, git.limited(TIME_LIMIT))?;
        let response = snapshot.respond(None)?;
        verify_scope()?;
        Ok(response)
    };
    refresh().map_err(|_| Failure::ChangesRefreshUnavailable)
}

fn index_targets<'a>(
    rows: &[FileRow],
    visible: &[(&'a Entry, SideStats)],
    requested: &[String],
    key: IndexKey,
    side: DiffSide,
) -> Result<FastMap<&'a Path, Kind>> {
    let mut targets = FastMap::default();
    for value in requested {
        let entry = matching_entry(rows, visible, value, key)?;
        let status = entry.status(side);
        let destination =
            (status.is_some() || entry.unmerged).then_some((entry.path.as_path(), entry.kind));
        let source = entry
            .source
            .as_ref()
            .filter(|_| status == Some("R"))
            .map(|source| (source.path.as_path(), source.kind));
        for (path, kind) in destination.into_iter().chain(source) {
            if targets
                .insert(path, kind)
                .is_some_and(|prior| prior != kind)
            {
                return Err(Failure::Stale);
            }
        }
    }
    Ok(targets)
}

fn matching_entry<'a>(
    rows: &[FileRow],
    visible: &[(&'a Entry, SideStats)],
    value: &str,
    key: IndexKey,
) -> Result<&'a Entry> {
    // Legacy paths must be exact UTF-8 names, not aliases for raw paths.
    // Reject even an exact match when the display name is ambiguous.
    if matches!(key, IndexKey::Path)
        && rows
            .iter()
            .filter(|row| row.path == *value)
            .nth(1)
            .is_some()
    {
        return Err(Failure::UnknownChangesPath);
    }
    let mut matching = visible.iter().zip(rows).filter_map(|((entry, _), row)| {
        let matches = match key {
            IndexKey::Id => row.id == *value,
            IndexKey::Path => entry.path.as_os_str() == OsStr::new(value),
        };
        matches.then_some(*entry)
    });
    let entry = matching.next().ok_or(Failure::UnknownChangesPath)?;
    if matching.next().is_some() {
        return Err(Failure::UnknownChangesPath);
    }
    Ok(entry)
}

struct RevertPlan {
    /// Expected pre-write kind for every path the operation touches.
    paths: FastMap<PathBuf, Kind>,
    restore: Vec<PathBuf>,
    delete: Vec<PathBuf>,
}

impl RevertPlan {
    fn add(&mut self, path: PathBuf, kind: Kind, delete: bool) -> Result<()> {
        if let Some(prior) = self.paths.insert(path.clone(), kind) {
            return if prior == kind {
                Ok(())
            } else {
                Err(Failure::Stale)
            };
        }
        if delete {
            self.delete.push(path);
        } else {
            self.restore.push(path);
        }
        Ok(())
    }
}

fn revert_targets(
    rows: &[FileRow],
    visible: &[(&Entry, SideStats)],
    requested: &[String],
    key: IndexKey,
    prefix: &Path,
) -> Result<RevertPlan> {
    let mut plan = RevertPlan {
        paths: FastMap::default(),
        restore: Vec::new(),
        delete: Vec::new(),
    };
    for value in requested {
        let entry = matching_entry(rows, visible, value, key)?;
        let status = entry
            .status(DiffSide::Worktree)
            .filter(|_| !entry.unmerged)
            .ok_or(Failure::UnknownChangesPath)?;
        let source = (status == "R")
            .then(|| entry.source.as_ref().ok_or(Failure::UnknownChangesPath))
            .transpose()?;
        // An untracked path has no index entry to restore, so discard it by
        // deleting the file. A worktree rename also moves the index path, so
        // the new name is untracked while the old name needs restoring.
        let delete = entry.untracked || (entry.index.is_none() && source.is_some());
        if delete {
            plan.add(prefix.join(&entry.path), entry.kind, true)?;
        }
        if let Some(source) = source.filter(|_| entry.index.is_none()) {
            plan.add(prefix.join(&source.path), source.kind, false)?;
        }
        if !delete {
            if entry.index.is_some() {
                plan.add(prefix.join(&entry.path), entry.kind, false)?;
            } else {
                return Err(Failure::UnknownChangesPath);
            }
        }
    }
    Ok(plan)
}

fn revert_worktree(
    git: Git,
    layout: &RepoLayout,
    expected: &FastMap<PathBuf, Kind>,
    restore: &[PathBuf],
    delete: &[PathBuf],
    verify_scope: impl Fn() -> Result<()>,
) -> Result<()> {
    if !restore.is_empty() {
        let pathspecs: Vec<_> = restore
            .iter()
            .map(|path| exact_index_pathspec(path))
            .collect();
        let verify_write = || {
            for (path, expected) in expected {
                if Scope::inspect_at(&layout.root_directory, path)?.kind() != *expected {
                    return Err(Failure::Stale);
                }
            }
            verify_scope()
        };
        let output = run_git_paths(
            git,
            layout,
            &["restore", "--worktree"],
            &pathspecs,
            &verify_write,
        )?;
        let output = if output.code() == Some(1)
            && output
                .data
                .bytes
                .starts_with(b"git: 'restore' is not a git command.")
        {
            run_git_paths(git, layout, &["checkout"], &pathspecs, &verify_write)?
        } else {
            output
        };
        match output.code() {
            Some(0) => {}
            Some(_) => return Err(Failure::ChangesUpdateFailed(git_failure_message(output))),
            None => return Err(Failure::ChangesUpdateOutcomeUnknown),
        }
    }
    for path in delete {
        let expected = expected.get(path).copied().ok_or(Failure::Stale)?;
        if Scope::inspect_at(&layout.root_directory, path)?.kind() != expected {
            return Err(Failure::Stale);
        }
        verify_scope()?;
        unlink_at(&layout.root_directory, path).map_err(|error| {
            Failure::ChangesUpdateFailed(format!("could not delete {}: {error}", path.display()))
        })?;
    }
    Ok(())
}

fn unlink_at(root: &File, path: &Path) -> io::Result<()> {
    let mut directory = root.try_clone()?;
    let mut parts = path.components().peekable();
    while let Some(part) = parts.next() {
        let Component::Normal(name) = part else {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        };
        let name = CString::new(name.as_bytes())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        if parts.peek().is_some() {
            directory = open_at(&directory, &name, libc::O_DIRECTORY)?;
        } else {
            // SAFETY: the pinned directory stays live for the call and the
            // NUL-terminated name refers to the final path component.
            let result = unsafe { libc::unlinkat(directory.as_raw_fd(), name.as_ptr(), 0) };
            return if result == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            };
        }
    }
    Err(io::Error::from(io::ErrorKind::InvalidInput))
}

fn exact_index_pathspec(path: &Path) -> Vec<u8> {
    // Even a literal pathspec can match descendants. Escape the last byte to
    // force Git's glob matcher, then quote all actual wildcard bytes.
    let path = path.as_os_str().as_bytes();
    let mut pattern = b":(glob)".to_vec();
    for (i, byte) in path.iter().copied().enumerate() {
        if i + 1 == path.len() || matches!(byte, b'*' | b'?' | b'[' | b'\\') {
            pattern.push(b'\\');
        }
        pattern.push(byte);
    }
    pattern
}

impl IndexOperation {
    fn run(
        self,
        git: Git,
        layout: &RepoLayout,
        has_head: bool,
        pathspecs: &[Vec<u8>],
        verify_write: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let run = |args: &[&str]| run_git_paths(git, layout, args, pathspecs, &verify_write);
        let output = match self {
            Self::Stage => run(&["add", "-A", "--no-ignore-errors"])?,
            // Without an explicit HEAD, path-limited reset uses the empty tree
            // on an unborn branch and leaves the working files alone.
            Self::Unstage if !has_head => run(&["reset", "-q"])?,
            Self::Unstage => {
                let output = run(&["restore", "--staged"])?;
                if output.code() == Some(1)
                    && output
                        .data
                        .bytes
                        .starts_with(b"git: 'restore' is not a git command.")
                {
                    run(&["reset", "-q", "HEAD"])?
                } else {
                    output
                }
            }
            Self::Revert => unreachable!(),
        };
        match output.code() {
            Some(0) => Ok(()),
            Some(_) => Err(Failure::ChangesUpdateFailed(git_failure_message(output))),
            None => Err(Failure::ChangesUpdateOutcomeUnknown),
        }
    }
}

fn run_git_paths(
    git: Git,
    layout: &RepoLayout,
    args: &[&str],
    pathspecs: &[Vec<u8>],
    verify_write: impl Fn() -> Result<()>,
) -> Result<GitOutput> {
    let mut command = layout.live_root_command(git);
    command
        .arg("--no-literal-pathspecs")
        .args(args)
        .arg("--")
        .args(pathspecs.iter().map(|path| OsStr::from_bytes(path)));
    verify_write()?;
    git.run_write(&mut command, |error| match error.kind() {
        io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied => {
            Failure::Unavailable(Unavailable::Git)
        }
        _ => Failure::ChangesUpdateFailed(format!("could not start Git: {error}")),
    })
    .map_err(|error| match error {
        Failure::Unavailable(_) | Failure::ChangesUpdateFailed(_) => error,
        _ => Failure::ChangesUpdateOutcomeUnknown,
    })
}

struct SyncTarget {
    branch: String,
    remote: String,
    merge_ref: String,
    upstream_ref: String,
    upstream_label: String,
    new_upstream: bool,
}

fn sync_target(git: Git, directory: &Arc<File>) -> Result<SyncTarget> {
    let branch = git.run(
        git.in_directory(directory)
            .args(["symbolic-ref", "--quiet", "--short", "HEAD"]),
        PROBE_LIMIT,
    )?;
    match branch.code() {
        Some(0) => {}
        Some(1) => return Err(Failure::DetachedHead),
        _ => return Err(Failure::Git),
    }
    let branch = branch
        .data
        .text()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .ok_or(Failure::Git)?
        .to_string();
    let remote_key = format!("branch.{branch}.remote");
    let remote_output = git.run(
        git.in_directory(directory)
            .args(["config", "--get", remote_key.as_str()]),
        PROBE_LIMIT,
    )?;
    let merge_key = format!("branch.{branch}.merge");
    let merge_output = git.run(
        git.in_directory(directory)
            .args(["config", "--get-all", merge_key.as_str()]),
        PROBE_LIMIT,
    )?;
    let new_upstream = match (remote_output.code(), merge_output.code()) {
        (Some(1), Some(1)) => true,
        (Some(0), Some(0)) => false,
        _ => return Err(Failure::NoUpstream),
    };
    let (remote, merge_ref) = if new_upstream {
        (
            sync_publish_remote(git, directory, &branch)?,
            format!("refs/heads/{branch}"),
        )
    } else {
        let remote = remote_output
            .data
            .text()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or(Failure::NoUpstream)?
            .to_string();
        let merge_ref = merge_output
            .data
            .text()
            .and_then(|text| text.lines().map(str::trim).find(|line| !line.is_empty()))
            .filter(|name| name.starts_with("refs/heads/"))
            .ok_or(Failure::NoUpstream)?
            .to_string();
        (remote, merge_ref)
    };
    if remote.starts_with('-')
        || remote
            .chars()
            .any(|value| value.is_control() || value.is_whitespace())
        || merge_ref
            .chars()
            .any(|value| value.is_control() || value.is_whitespace())
    {
        return Err(Failure::NoUpstream);
    }
    let short = merge_ref
        .strip_prefix("refs/heads/")
        .ok_or(Failure::NoUpstream)?;
    let (upstream_ref, upstream_label) = if remote == "." {
        (merge_ref.clone(), merge_ref.clone())
    } else {
        (
            format!("refs/remotes/{remote}/{short}"),
            format!("{remote}/{short}"),
        )
    };
    Ok(SyncTarget {
        branch,
        remote,
        merge_ref,
        upstream_ref,
        upstream_label,
        new_upstream,
    })
}

fn sync_publish_remote(git: Git, directory: &Arc<File>, branch: &str) -> Result<String> {
    let remotes = git.run(git.in_directory(directory).args(["remote"]), PROBE_LIMIT)?;
    if remotes.code() != Some(0) {
        return Err(Failure::NoUpstream);
    }
    let names: Vec<String> = remotes
        .data
        .text()
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect();
    for key in [
        format!("branch.{branch}.pushRemote"),
        "remote.pushDefault".to_string(),
    ] {
        let value = git.run(
            git.in_directory(directory)
                .args(["config", "--get", key.as_str()]),
            PROBE_LIMIT,
        )?;
        match value.code() {
            Some(0) => {
                let remote = value.data.text().map(str::trim).unwrap_or_default();
                if remote.is_empty() || !names.iter().any(|name| name == remote) {
                    return Err(Failure::NoUpstream);
                }
                return Ok(remote.to_string());
            }
            Some(1) => {}
            _ => return Err(Failure::NoUpstream),
        }
    }
    if names.iter().any(|name| name == "origin") {
        return Ok("origin".to_string());
    }
    match names.as_slice() {
        [only] => Ok(only.clone()),
        _ => Err(Failure::NoUpstream),
    }
}

fn sync_fetch_refspec_coverage(
    git: Git,
    directory: &Arc<File>,
    target: &SyncTarget,
) -> Result<(bool, bool)> {
    if target.remote == "." {
        return Ok((true, false));
    }
    let key = format!("remote.{}.fetch", target.remote);
    let existing = git.run(
        git.in_directory(directory)
            .args(["config", "--get-all", key.as_str()]),
        PROBE_LIMIT,
    )?;
    let refspecs = match existing.code() {
        Some(0) => existing.data.text().unwrap_or_default(),
        Some(1) => "",
        _ => return Err(Failure::Git),
    };
    let mut covered = false;
    let mut excluded = false;
    for line in refspecs.lines() {
        let spec = line.trim();
        if spec.is_empty() {
            continue;
        }
        if let Some(pattern) = spec.strip_prefix('^') {
            if sync_ref_pattern_matches(pattern, &target.merge_ref) {
                excluded = true;
            }
            continue;
        }
        let spec = spec.strip_prefix('+').unwrap_or(spec);
        let Some((from, to)) = spec.split_once(':') else {
            continue;
        };
        if sync_refspec_maps(from, to, &target.merge_ref, &target.upstream_ref) {
            covered = true;
        }
    }
    Ok((covered && !excluded, excluded))
}

fn sync_ensure_fetch_refspec(git: Git, directory: &Arc<File>, target: &SyncTarget) -> Result<()> {
    let (covered, excluded) = sync_fetch_refspec_coverage(git, directory, target)?;
    if covered {
        return Ok(());
    }
    if excluded {
        return Err(Failure::SyncFailed(format!(
            "remote {} fetch refspec excludes {}",
            target.remote, target.branch
        )));
    }
    if target.remote == "." {
        return Ok(());
    }
    let key = format!("remote.{}.fetch", target.remote);
    for reference in [&target.merge_ref, &target.upstream_ref] {
        let check = git.run(
            git.in_directory(directory)
                .args(["check-ref-format", reference.as_str()]),
            PROBE_LIMIT,
        )?;
        if check.code() != Some(0) {
            return Err(Failure::SyncFailed(
                "cannot establish upstream tracking for this branch".to_string(),
            ));
        }
    }
    let refspec = format!("+{}:{}", target.merge_ref, target.upstream_ref);
    let added = git.run(
        git.in_directory(directory).args([
            "config",
            "--local",
            "--add",
            key.as_str(),
            refspec.as_str(),
        ]),
        PROBE_LIMIT,
    )?;
    if added.code() != Some(0) {
        return Err(Failure::SyncFailed(
            "could not configure upstream fetch tracking".to_string(),
        ));
    }
    Ok(())
}

fn sync_remote_branch_exists(git: Git, directory: &Arc<File>, target: &SyncTarget) -> bool {
    if target.remote == "." {
        return false;
    }
    let probe = git.limited(SYNC_FETCH_TIME_LIMIT);
    let mut command = probe.network_command_in(directory);
    let uploadpack = format!("remote.{}.uploadpack=git-upload-pack", target.remote);
    command.args(["-c", uploadpack.as_str()]);
    command.args([
        "ls-remote",
        "--exit-code",
        "--heads",
        target.remote.as_str(),
        target.merge_ref.as_str(),
    ]);
    matches!(probe.run_sync(&mut command), Ok(output) if output.code() == Some(0))
}

fn sync_ref_pattern_matches(pattern: &str, value: &str) -> bool {
    match pattern.split_once('*') {
        Some((prefix, suffix)) if !suffix.contains('*') => {
            value.len() >= prefix.len() + suffix.len()
                && value.starts_with(prefix)
                && value.ends_with(suffix)
        }
        Some(_) => false,
        None => pattern == value,
    }
}

fn sync_refspec_maps(from: &str, to: &str, source: &str, destination: &str) -> bool {
    match (from.split_once('*'), to.split_once('*')) {
        (None, None) => from == source && to == destination,
        (Some((from_prefix, from_suffix)), Some((to_prefix, to_suffix)))
            if !from_suffix.contains('*') && !to_suffix.contains('*') =>
        {
            if source.len() < from_prefix.len() + from_suffix.len()
                || !source.starts_with(from_prefix)
                || !source.ends_with(from_suffix)
            {
                return false;
            }
            let middle = &source[from_prefix.len()..source.len() - from_suffix.len()];
            !middle.is_empty() && destination == format!("{to_prefix}{middle}{to_suffix}")
        }
        _ => false,
    }
}

fn sync_head(git: Git, directory: &Arc<File>) -> Result<String> {
    let head = git.run(
        git.in_directory(directory)
            .args(["rev-parse", "--verify", "HEAD"]),
        PROBE_LIMIT,
    )?;
    if head.code() != Some(0) {
        return Err(Failure::SyncFailed(
            "current branch has no commits".to_string(),
        ));
    }
    let head = head
        .data
        .text()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or(Failure::Git)?;
    if !head.bytes().all(|value| value.is_ascii_hexdigit()) {
        return Err(Failure::Git);
    }
    Ok(head.to_string())
}

fn sync_counts(git: Git, directory: &Arc<File>, upstream_ref: &str) -> Result<(usize, usize)> {
    let range = format!("HEAD...{upstream_ref}");
    let output = git.run(
        git.in_directory(directory)
            .args(["rev-list", "--left-right", "--count", range.as_str()]),
        PROBE_LIMIT,
    )?;
    if output.code() != Some(0) {
        return Err(Failure::SyncFailed(
            "upstream ref is unavailable".to_string(),
        ));
    }
    let text = output.data.text().ok_or(Failure::Git)?;
    let mut fields = text.split_whitespace();
    let ahead = fields
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or(Failure::Git)?;
    let behind = fields
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or(Failure::Git)?;
    Ok((ahead, behind))
}

fn sync_upstream_exists(git: Git, directory: &Arc<File>, upstream_ref: &str) -> Result<bool> {
    let spec = format!("{upstream_ref}^{{commit}}");
    let output = git.run(
        git.in_directory(directory)
            .args(["rev-parse", "--verify", "--quiet", spec.as_str()]),
        PROBE_LIMIT,
    )?;
    match output.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => Err(Failure::Git),
    }
}

fn sync_set_upstream(git: Git, directory: &Arc<File>, target: &SyncTarget) -> Result<()> {
    let remote_key = format!("branch.{}.remote", target.branch);
    let merge_key = format!("branch.{}.merge", target.branch);
    for (key, value) in [
        (remote_key.as_str(), target.remote.as_str()),
        (merge_key.as_str(), target.merge_ref.as_str()),
    ] {
        let output = git.run(
            git.in_directory(directory)
                .args(["config", "--local", "--replace-all", key, value]),
            PROBE_LIMIT,
        )?;
        if output.code() != Some(0) {
            return Err(Failure::SyncFailed(
                "could not configure branch upstream".to_string(),
            ));
        }
    }
    Ok(())
}

fn sync_worktree_clean(git: Git, directory: &Arc<File>, upstream_ref: &str) -> Result<bool> {
    let tracked = git.run(
        git.in_directory(directory).args([
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=no",
        ]),
        PROBE_LIMIT,
    )?;
    if tracked.code() != Some(0) {
        return Err(Failure::Git);
    }
    if !tracked.data.bytes.is_empty() {
        return Ok(false);
    }
    let untracked = git.run(
        git.in_directory(directory)
            .args(["ls-files", "--others", "--exclude-standard", "-z"]),
        PROBE_LIMIT,
    )?;
    if untracked.code() != Some(0) {
        return Err(Failure::Git);
    }
    if untracked.data.bytes.is_empty() {
        return Ok(true);
    }
    let range = format!("HEAD..{upstream_ref}");
    let incoming = git.run(
        git.in_directory(directory).args([
            "diff",
            "--name-only",
            "-z",
            "--no-relative",
            range.as_str(),
        ]),
        PROBE_LIMIT,
    )?;
    if incoming.code() != Some(0) {
        return Err(Failure::Git);
    }
    if incoming.data.capped {
        return Ok(false);
    }
    let mut untracked_paths: Vec<&[u8]> = untracked
        .data
        .bytes
        .split(|value| *value == 0)
        .filter(|path| !path.is_empty())
        .collect();
    untracked_paths.sort_unstable();
    let blocked = incoming
        .data
        .bytes
        .split(|value| *value == 0)
        .filter(|path| !path.is_empty())
        .any(|path| untracked_paths.binary_search(&path).is_ok());
    Ok(!blocked)
}

fn sync_repo_config_safe(git: Git, directory: &Arc<File>, target: &SyncTarget) -> Result<()> {
    let filters = git.run(
        git.in_directory(directory)
            .args(["config", "--get-regexp", "^filter\\."]),
        PROBE_LIMIT,
    )?;
    match filters.code() {
        Some(0) => {
            let text = filters.data.text().unwrap_or_default();
            if text.lines().any(|line| {
                let key = line.split_whitespace().next().unwrap_or_default();
                key.ends_with(".clean")
                    || key.ends_with(".smudge")
                    || key.ends_with(".process")
                    || key.ends_with(".required")
            }) {
                return Err(Failure::UnsafeGitConfig("filter.*".to_string()));
            }
        }
        Some(1) => {}
        _ => return Err(Failure::Git),
    }
    let uploadpack_key = format!("remote.{}.uploadpack", target.remote);
    let receivepack_key = format!("remote.{}.receivepack", target.remote);
    let checks: [(&str, Option<&str>); 4] = [
        ("core.askPass", None),
        ("core.fsmonitor", Some("false")),
        (uploadpack_key.as_str(), Some("git-upload-pack")),
        (receivepack_key.as_str(), Some("git-receive-pack")),
    ];
    for (key, allowed) in checks {
        let value = git.run(
            git.in_directory(directory).args(["config", "--get", key]),
            PROBE_LIMIT,
        )?;
        if value.code() == Some(0) {
            let value = value.data.text().unwrap_or_default().trim();
            if !value.is_empty() && Some(value) != allowed {
                return Err(Failure::UnsafeGitConfig(key.to_string()));
            }
        }
    }
    Ok(())
}

fn sync_fetch(git: Git, directory: &Arc<File>, target: &SyncTarget) -> Result<GitOutput> {
    let fetch = git.limited(SYNC_FETCH_TIME_LIMIT);
    let mut command = fetch.network_command_in(directory);
    let uploadpack = format!("remote.{}.uploadpack=git-upload-pack", target.remote);
    command.args(["-c", uploadpack.as_str()]);
    command.args([
        "fetch",
        "--prune",
        "--no-recurse-submodules",
        target.remote.as_str(),
    ]);
    fetch.run_sync(&mut command).map_err(|error| match error {
        Failure::Timeout => Failure::SyncFailed(
            "fetch timed out; upstream did not respond and the local branch was not changed"
                .to_string(),
        ),
        error => error,
    })
}

fn sync_merge(git: Git, directory: &Arc<File>, upstream_ref: &str) -> Result<GitOutput> {
    let merge = git.limited(SYNC_FETCH_TIME_LIMIT);
    let mut command = merge.network_command_in(directory);
    command.args(["merge", "--ff-only", upstream_ref]);
    merge.run_sync(&mut command)
}

fn sync_merge_diverged(git: Git, directory: &Arc<File>, upstream_ref: &str) -> Result<GitOutput> {
    let merge = git.limited(SYNC_FETCH_TIME_LIMIT);
    let mut command = merge.network_command_in(directory);
    for key in ["user.name", "user.email"] {
        let mut query = merge.in_directory(directory);
        query
            .env_remove("GIT_CONFIG_NOSYSTEM")
            .env_remove("GIT_CONFIG_GLOBAL");
        let Ok(output) = merge.run(query.args(["config", "--get", key]), PROBE_LIMIT) else {
            continue;
        };
        if output.code() == Some(0)
            && let Some(value) = output.data.text().map(str::trim).filter(|value| !value.is_empty())
        {
            let setting = format!("{key}={value}");
            command.args(["-c", setting.as_str()]);
        }
    }
    // The shared sync configuration forces fast-forward-only merges. This
    // invocation explicitly permits a merge commit for diverged branches.
    command.args(["-c", "merge.ff=false", "merge", "--no-ff", upstream_ref]);
    merge.run_sync(&mut command)
}

fn sync_abort_merge(
    git: Git,
    directory: &Arc<File>,
    upstream_ref: &str,
    head: &str,
) -> Result<()> {
    let abort = git.limited(SYNC_FETCH_TIME_LIMIT);
    let mut command = abort.network_command_in(directory);
    command.args(["merge", "--abort"]);
    let aborted = abort.run_sync(&mut command).map_err(|error| {
        Failure::SyncFailed(format!("merge abort could not run: {error:?}"))
    })?;
    if aborted.code() != Some(0) {
        return Err(Failure::SyncFailed(sync_error("merge abort", &aborted)));
    }
    let restored = sync_head(git, directory).map_err(|_| {
        Failure::SyncFailed("could not verify HEAD after merge abort".to_string())
    })?;
    if restored != head {
        return Err(Failure::SyncFailed(
            "merge abort did not restore the original HEAD".to_string(),
        ));
    }
    let clean = sync_worktree_clean(git, directory, upstream_ref).map_err(|_| {
        Failure::SyncFailed("could not verify the worktree after merge abort".to_string())
    })?;
    if !clean {
        return Err(Failure::SyncFailed(
            "merge abort left the worktree dirty".to_string(),
        ));
    }
    let merge_head = git
        .run(
            git.in_directory(directory)
                .args(["rev-parse", "--verify", "--quiet", "MERGE_HEAD"]),
            PROBE_LIMIT,
        )
        .map_err(|_| {
            Failure::SyncFailed("could not verify merge state after merge abort".to_string())
        })?;
    match merge_head.code() {
        Some(1) => Ok(()),
        Some(0) => Err(Failure::SyncFailed(
            "merge abort left MERGE_HEAD behind".to_string(),
        )),
        _ => Err(Failure::SyncFailed(
            "could not verify merge state after merge abort".to_string(),
        )),
    }
}

fn sync_push(git: Git, directory: &Arc<File>, target: &SyncTarget, oid: &str) -> Result<GitOutput> {
    let push = git.limited(SYNC_PUSH_TIME_LIMIT);
    let mut command = push.network_command_in(directory);
    let receivepack = format!("remote.{}.receivepack=git-receive-pack", target.remote);
    command.args(["-c", receivepack.as_str()]);
    let refspec = format!("{oid}:{}", target.merge_ref);
    command.args([
        "push",
        "--no-verify",
        "--",
        target.remote.as_str(),
        refspec.as_str(),
    ]);
    push.run_sync(&mut command)
}

fn sync_error(operation: &str, output: &GitOutput) -> String {
    let raw = output
        .data
        .text()
        .map(str::to_owned)
        .unwrap_or_else(|| String::from_utf8_lossy(&output.data.bytes).into_owned());
    let redacted = redact_credentials(&raw);
    let text: String = redacted
        .trim()
        .chars()
        .filter(|value| *value == '\n' || !value.is_control())
        .take(SYNC_STDERR_LIMIT)
        .collect();
    let mut message = format!("{operation} failed");
    if let Some(code) = output.code() {
        message.push_str(&format!(" (Git exit {code})"));
    }
    if !text.is_empty() {
        message.push_str(": ");
        message.push_str(&text);
    }
    message
}

fn redact_credentials(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(position) = rest.find("://") {
        let (prefix, after) = rest.split_at(position + 3);
        output.push_str(prefix);
        rest = after;
        let end = rest
            .find(|value: char| value == '/' || value.is_whitespace())
            .unwrap_or(rest.len());
        let authority = &rest[..end];
        if let Some(at) = authority.find('@') {
            output.push_str("***@");
            rest = &rest[at + 1..];
        } else if end == rest.len() {
            // The captured message ended inside the authority. A userinfo
            // segment may have been truncated before its '@', so mask it.
            output.push_str("***");
            rest = "";
        }
    }
    output.push_str(rest);
    output
}

fn write_sync(
    git: Git,
    state: &ServeState,
    store: &SessionStore,
    session_id: &str,
    input: SyncChanges,
) -> Result<Response> {
    if input.dir.as_deref().is_some_and(|dir| !dir.is_empty()) {
        return Err(Failure::DirectoryUnsupported(
            "sync is only available at the repository root",
        ));
    }
    let scope_id = Selection::new(input.scope, None)?.scope_id;
    let mut current = Scope::new(state, store, session_id, CwdPolicy::RecordedOrDefault)?;
    let _permit = INDEX_WRITE_CAPACITY
        .try_acquire()
        .map_err(|_| Failure::Busy)?;
    let probe = git.limited(TIME_LIMIT);
    let layout = RepoLayout::read(probe, &mut current).map_err(|error| match error {
        Failure::Unavailable(Unavailable::Worktree) => Failure::NotGitRepository,
        error => error,
    })?;
    let (selected, layout) = repo_scope(probe, &current, layout, scope_id.as_deref())?;
    let scope = selected.as_ref().unwrap_or(&current);
    let snapshot = Snapshot::read(scope, &layout, session_id, probe)?;
    snapshot.require_revision(Some(&input.revision))?;
    let verify_scope = || -> Result<()> {
        current.verify(state, store, session_id)?;
        if let Some(scope) = &selected {
            scope.verify_directory()?;
        }
        layout.verify_root()
    };
    verify_scope()?;
    let sync = git.limited(SYNC_TIME_LIMIT);
    let target = sync_target(sync, &layout.root_directory)?;
    sync_repo_config_safe(sync, &layout.root_directory, &target)?;
    let head = sync_head(sync, &layout.root_directory)?;
    let fetched = sync_fetch(sync, &layout.root_directory, &target)?;
    if fetched.code() != Some(0) {
        return Err(Failure::SyncFailed(sync_error("fetch", &fetched)));
    }
    verify_scope()?;
    let after_fetch = sync_target(sync, &layout.root_directory)?;
    if after_fetch.branch != target.branch || after_fetch.upstream_ref != target.upstream_ref {
        return Err(Failure::BranchChanged);
    }
    if sync_head(sync, &layout.root_directory)? != head {
        return Err(Failure::BranchChanged);
    }
    let mut upstream_exists =
        sync_upstream_exists(sync, &layout.root_directory, &target.upstream_ref)?;
    if !upstream_exists && !target.new_upstream {
        let (covered, _) = sync_fetch_refspec_coverage(sync, &layout.root_directory, &target)?;
        if !covered && sync_remote_branch_exists(sync, &layout.root_directory, &target) {
            sync_ensure_fetch_refspec(sync, &layout.root_directory, &target)?;
            let refetched = sync_fetch(sync, &layout.root_directory, &target)?;
            if refetched.code() != Some(0) {
                return Err(Failure::SyncFailed(sync_error("fetch", &refetched)));
            }
            verify_scope()?;
            let after_refetch = sync_target(sync, &layout.root_directory)?;
            if after_refetch.branch != target.branch
                || after_refetch.upstream_ref != target.upstream_ref
            {
                return Err(Failure::BranchChanged);
            }
            if sync_head(sync, &layout.root_directory)? != head {
                return Err(Failure::BranchChanged);
            }
            upstream_exists =
                sync_upstream_exists(sync, &layout.root_directory, &target.upstream_ref)?;
        }
    }
    let (ahead, behind) = if !upstream_exists && target.new_upstream {
        sync_ensure_fetch_refspec(sync, &layout.root_directory, &target)?;
        (1, 0)
    } else {
        sync_counts(sync, &layout.root_directory, &target.upstream_ref)?
    };
    let diverged = ahead > 0 && behind > 0;
    let mut status = "up_to_date";
    let mut head_after = head.clone();
    if behind > 0 {
        if !sync_worktree_clean(sync, &layout.root_directory, &target.upstream_ref)? {
            return Err(Failure::DirtyWorktree);
        }
        verify_scope()?;
        if diverged {
            match sync_merge_diverged(sync, &layout.root_directory, &target.upstream_ref) {
                Ok(merged) if merged.code() == Some(0) => {}
                Ok(_) => {
                    sync_abort_merge(sync, &layout.root_directory, &target.upstream_ref, &head)?;
                    return Err(Failure::Diverged);
                }
                Err(error) => {
                    sync_abort_merge(sync, &layout.root_directory, &target.upstream_ref, &head)?;
                    return Err(error);
                }
            }
        } else {
            let merged = sync_merge(sync, &layout.root_directory, &target.upstream_ref)?;
            if merged.code() != Some(0) {
                return Err(Failure::SyncFailed(sync_error("fast-forward", &merged)));
            }
        }
        verify_scope()?;
        let after_merge = sync_target(sync, &layout.root_directory)?;
        if after_merge.branch != target.branch || after_merge.upstream_ref != target.upstream_ref {
            return Err(Failure::BranchChanged);
        }
        let (ahead_after, behind_after) =
            sync_counts(sync, &layout.root_directory, &target.upstream_ref)?;
        if diverged {
            if ahead_after == 0 || behind_after != 0 {
                return Err(Failure::SyncFailed(
                    "merge did not integrate upstream".to_string(),
                ));
            }
        } else if ahead_after != 0 || behind_after != 0 {
            return Err(Failure::SyncFailed(
                "fast-forward did not reach upstream".to_string(),
            ));
        }
        head_after = sync_head(sync, &layout.root_directory)?;
        status = "pulled";
    }
    if ahead > 0 {
        verify_scope()?;
        let after_push = sync_target(sync, &layout.root_directory)?;
        if after_push.branch != target.branch || after_push.upstream_ref != target.upstream_ref {
            return Err(Failure::BranchChanged);
        }
        if sync_head(sync, &layout.root_directory)? != head_after {
            return Err(Failure::BranchChanged);
        }
        let pushed = sync_push(sync, &layout.root_directory, &target, &head_after)?;
        if pushed.code() != Some(0) {
            return Err(Failure::SyncFailed(sync_error("push", &pushed)));
        }
        status = "pushed";
    }
    if target.new_upstream {
        sync_ensure_fetch_refspec(sync, &layout.root_directory, &target)?;
        if !sync_upstream_exists(sync, &layout.root_directory, &target.upstream_ref)? {
            let refetched = sync_fetch(sync, &layout.root_directory, &target)?;
            if refetched.code() != Some(0) {
                return Err(Failure::SyncFailed(sync_error("fetch", &refetched)));
            }
        }
        if !sync_upstream_exists(sync, &layout.root_directory, &target.upstream_ref)? {
            return Err(Failure::SyncFailed(
                "upstream tracking ref could not be established".to_string(),
            ));
        }
        sync_set_upstream(sync, &layout.root_directory, &target)?;
        let configured = sync_target(sync, &layout.root_directory)?;
        if configured.branch != target.branch
            || configured.remote != target.remote
            || configured.upstream_ref != target.upstream_ref
            || configured.new_upstream
        {
            return Err(Failure::SyncFailed(
                "upstream configuration could not be verified".to_string(),
            ));
        }
    }
    let (ahead, behind) = sync_counts(sync, &layout.root_directory, &target.upstream_ref)?;
    if ahead != 0 || behind != 0 {
        return Err(Failure::SyncFailed(
            "sync completed but upstream is not synchronized".to_string(),
        ));
    }
    let detail = match status {
        "pulled" => format!(
            "Fast-forwarded {} to {}.",
            target.branch, target.upstream_label
        ),
        "pushed" => format!("Pushed {} to {}.", target.branch, target.upstream_label),
        _ => format!("Already up to date with {}.", target.upstream_label),
    };
    Ok(Json(SyncReport {
        status,
        branch: target.branch,
        upstream: target.upstream_label,
        ahead,
        behind,
        detail,
    })
    .into_response())
}

fn write_switch(
    git: Git,
    state: &ServeState,
    store: &SessionStore,
    session_id: &str,
    input: SwitchBranch,
) -> Result<Response> {
    let branch = input.branch;
    if branch.is_empty()
        || branch.starts_with('-')
        || branch.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(Failure::BranchNotFound);
    }
    let scope_id = Selection::new(input.scope, None)?.scope_id;
    let mut current = Scope::new(state, store, session_id, CwdPolicy::RecordedOrDefault)?;
    let _permit = INDEX_WRITE_CAPACITY
        .try_acquire()
        .map_err(|_| Failure::Busy)?;
    let probe = git.limited(TIME_LIMIT);
    let layout = RepoLayout::read(probe, &mut current).map_err(|error| match error {
        Failure::Unavailable(Unavailable::Worktree) => Failure::NotGitRepository,
        error => error,
    })?;
    let (selected, layout) = repo_scope(probe, &current, layout, scope_id.as_deref())?;
    let scope = selected.as_ref().unwrap_or(&current);
    let snapshot = Snapshot::read(scope, &layout, session_id, probe)?;
    snapshot.require_revision(Some(&input.revision))?;
    let verify_scope = || -> Result<()> {
        current.verify(state, store, session_id)?;
        if let Some(scope) = &selected {
            scope.verify_directory()?;
        }
        layout.verify_root()
    };
    verify_scope()?;
    let mut check = git.in_directory(&layout.root_directory);
    check.args(["check-ref-format", "--branch", branch.as_str()]);
    let checked = git.run(&mut check, PROBE_LIMIT)?;
    if checked.code() != Some(0) {
        return Err(Failure::BranchNotFound);
    }
    let refname = format!("refs/heads/{branch}");
    let mut exists = git.in_directory(&layout.root_directory);
    exists.args(["show-ref", "--verify", refname.as_str()]);
    let exists = git.run(&mut exists, PROBE_LIMIT)?;
    if exists.code() != Some(0) {
        return Err(Failure::BranchNotFound);
    }
    verify_scope()?;
    let mut switch = git.in_directory(&layout.root_directory);
    switch.args([
        "-c",
        "core.hooksPath=/dev/null",
        "switch",
        "--no-guess",
        branch.as_str(),
    ]);
    let switched = git.run(&mut switch, LIST_LIMIT)?;
    if switched.code() != Some(0) {
        return Err(Failure::BranchSwitchFailed(sync_error("switch", &switched)));
    }
    verify_scope()?;
    let mut head = git.in_directory(&layout.root_directory);
    head.args(["symbolic-ref", "--quiet", "--short", "HEAD"]);
    let head = git.run(&mut head, PROBE_LIMIT)?;
    if head.code() != Some(0) || head.data.text().map(str::trim) != Some(branch.as_str()) {
        return Err(Failure::BranchSwitchFailed(
            "branch did not change after switch".into(),
        ));
    }
    Ok(Json(SwitchReply { branch }).into_response())
}

fn write_commit(
    git: Git,
    state: &ServeState,
    store: &SessionStore,
    session_id: &str,
    input: CreateCommit,
) -> Result<Response> {
    if input.dir.is_some_and(|dir| !dir.is_empty()) {
        return Err(Failure::DirectoryUnsupported(
            "committing is not supported in a navigated directory",
        ));
    }
    if input.message.trim().is_empty() || input.message.contains('\0') {
        return Err(Failure::CommitMessage);
    }
    let scope_id = parse_scope(input.scope)?;
    // Match the inventory and stage handlers: a session that never ran /cd
    // commits in the daemon cwd, while a recorded but invalid path still
    // fails in Scope::cwd instead of silently falling back.
    let mut current = Scope::new(state, store, session_id, CwdPolicy::RecordedOrDefault)?;
    // Keep this service's writes from racing each other's HEAD readback.
    let _permit = INDEX_WRITE_CAPACITY
        .try_acquire()
        .map_err(|_| Failure::CommitBusy)?;
    let probe = git.limited(TIME_LIMIT);
    let layout = RepoLayout::read(probe, &mut current).map_err(|error| match error {
        Failure::Unavailable(Unavailable::Worktree) => Failure::NotGitRepository,
        error => error,
    })?;
    let (selected, layout) = repo_scope(probe, &current, layout, scope_id.as_deref())?;
    let scope = selected.as_ref().unwrap_or(&current);
    // The commit covers the entire selected index, even when the Changes
    // list is rooted in a subdirectory. Only a single output byte is needed.
    let unmerged = probe.run(
        probe
            .in_directory(&layout.root_directory)
            .args(["ls-files", "--unmerged", "-z", "--"]),
        1,
    )?;
    if !unmerged.data.bytes.is_empty() {
        return Err(Failure::UnmergedConflicts);
    }
    if unmerged.code() != Some(0) {
        return Err(Failure::Git);
    }
    let staged = probe.run_with_stderr(layout.live_command(git, scope).args([
        "diff",
        "--cached",
        "--quiet",
        "--no-relative",
        "--no-ext-diff",
        "--no-textconv",
        "--ignore-submodules=none",
        "--",
    ]))?;
    match staged.code() {
        Some(0) => return Err(Failure::NothingStaged),
        Some(1) => {}
        _ => return Err(commit_failure(staged)),
    }
    current.verify(state, store, session_id)?;
    if let Some(scope) = &selected {
        scope.verify_directory()?;
    }
    layout.verify_root()?;
    let output = git
        .run_with_stderr(
            layout
                .live_command(git, scope)
                .args(["commit", "-m", &input.message]),
        )
        .map_err(|error| match error {
            Failure::CommitFailed(_) => error,
            _ => Failure::CommitOutcomeUnknown,
        })?;
    if output.code() != Some(0) {
        return Err(commit_failure(output));
    }
    let reply = read_new_commit(git.limited(TIME_LIMIT), scope, &layout)
        .map_err(|_| Failure::CommitSummaryUnavailable)?;
    Ok(Json(reply).into_response())
}

fn commit_failure(output: GitOutput) -> Failure {
    Failure::CommitFailed(git_failure_message(output))
}

fn git_failure_message(output: GitOutput) -> String {
    let stderr = String::from_utf8_lossy(&output.data.bytes);
    let stderr = stderr.trim();
    if stderr.is_empty() {
        match output.status {
            Some(status) => format!("Git failed: {status}"),
            None => "Git failed".to_string(),
        }
    } else {
        stderr[..stderr.floor_char_boundary(COMMIT_STDERR_LIMIT)].to_string()
    }
}

#[derive(Serialize)]
struct NewCommit {
    id: String,
    short_id: String,
    branch: Option<String>,
}

#[derive(Serialize)]
struct NewCommitReply {
    commit: NewCommit,
    message: String,
    files: usize,
    additions: Option<usize>,
    deletions: Option<usize>,
}

fn read_new_commit(git: Git, scope: &Scope, layout: &RepoLayout) -> Result<NewCommitReply> {
    let show = || {
        let mut command = layout.live_command(git, scope);
        command.env("GIT_NO_REPLACE_OBJECTS", "1").args([
            "show",
            "--no-notes",
            "--no-decorate",
            "--no-show-signature",
            "--no-color",
        ]);
        command
    };
    let output = git.run(
        show().args([
            "--no-patch",
            "--encoding=UTF-8",
            "--format=format:%H%x00%h%x00%B",
            "--end-of-options",
            "HEAD",
            "--",
        ]),
        COMMIT_INVENTORY_LIMIT,
    )?;
    if output.code() != Some(0) {
        return Err(Failure::Git);
    }
    let mut fields = output.data.bytes.splitn(3, |b| *b == 0);
    let (Some(id), Some(short), Some(message)) = (fields.next(), fields.next(), fields.next())
    else {
        return Err(Failure::Git);
    };
    if !layout.valid_commit_id(id) || short.is_empty() || !id.starts_with(short) {
        return Err(Failure::Git);
    }
    let id = as_git_str(id)?;
    let branch = git.run(
        layout
            .live_command(git, scope)
            .args(["symbolic-ref", "--quiet", "HEAD"]),
        8192,
    )?;
    let branch = match branch.code() {
        Some(0) => trimmed_line(&branch.data.bytes)
            .strip_prefix(b"refs/heads/")
            .map(|name| String::from_utf8_lossy(name).into_owned()),
        Some(1) if branch.data.bytes.is_empty() => None,
        _ => return Err(Failure::Git),
    };
    let output = git.run(
        show().args([
            "--format=format:",
            "--diff-merges=first-parent",
            "--raw",
            "--numstat",
            "-z",
            "--find-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=none",
            "--submodule=short",
            "--no-relative",
            "--end-of-options",
            id,
            "--",
        ]),
        COMMIT_INVENTORY_LIMIT,
    )?;
    if output.code() != Some(0) {
        return Err(Failure::Git);
    }
    let (files, totals) = committed_totals(&output.data.bytes)?;
    Ok(NewCommitReply {
        commit: NewCommit {
            id: id.to_owned(),
            short_id: as_git_str(short)?.to_owned(),
            branch,
        },
        message: String::from_utf8_lossy(message)
            .trim_end_matches('\n')
            .to_owned(),
        files,
        additions: totals.map(|(additions, _)| additions),
        deletions: totals.map(|(_, deletions)| deletions),
    })
}

fn committed_totals(bytes: &[u8]) -> Result<(usize, Option<(usize, usize)>)> {
    // Raw records precede numstat and identify gitlinks, whose numeric
    // representation is a synthetic change to "Subproject commit" lines.
    let mut raw = bytes.split_inclusive(|b| *b == 0).peekable();
    let mut size = 0;
    let mut files = 0;
    let mut gitlinks = false;
    while let Some(meta) = raw.next_if(|record| record.starts_with(b":")) {
        let mut fields = meta.strip_suffix(b"\0").ok_or(Failure::Git)?[1..].split(|b| *b == b' ');
        let (Some(before), Some(after), Some(status)) =
            (fields.next(), fields.next(), fields.nth(2))
        else {
            return Err(Failure::Git);
        };
        let paths = if status.starts_with(b"R") || status.starts_with(b"C") {
            2
        } else {
            1
        };
        size += meta.len();
        for _ in 0..paths {
            size += raw
                .next()
                .filter(|path| path.ends_with(b"\0"))
                .ok_or(Failure::Git)?
                .len();
        }
        gitlinks |= before == b"160000" || after == b"160000";
        files += 1;
    }
    let stats = parse_numstats(&bytes[size..])?;
    if stats.len() != files {
        return Err(Failure::Git);
    }
    let totals = (!gitlinks).then_some((0usize, 0usize)).and_then(|initial| {
        stats.values().try_fold(initial, |(added, deleted), row| {
            let (additions, deletions) = row.as_ref()?.text_counts()?;
            Some((
                added.checked_add(additions)?,
                deleted.checked_add(deletions)?,
            ))
        })
    });
    Ok((files, totals))
}

fn read_commit_browser(
    git: Git,
    current: &mut Scope,
    scope_id: Option<&str>,
    request: CommitRequest,
) -> Result<Response> {
    let history = matches!(request, CommitRequest::History { .. });
    let result = with_scope(git, current, scope_id, |scope, source| match source {
        ScopeSource::Git(layout) => read_commits(git, scope, layout, request),
        ScopeSource::Plain(unavailable) => Err(Failure::Unavailable(unavailable)),
    });
    if !history {
        return result;
    }
    let (code, reason) = match result {
        Err(Failure::Unavailable(unavailable)) => ("git_unavailable", unavailable.reason()),
        Err(Failure::RepositoryUnavailable) => ("repository_unavailable", REPOSITORY_UNAVAILABLE),
        result => return result,
    };
    Ok(CommitHistoryReply::empty(current)
        .conflict(code, reason)
        .into_response())
}

fn read_commits(
    git: Git,
    scope: &Scope,
    layout: &RepoLayout,
    request: CommitRequest,
) -> Result<Response> {
    let requested_id = match &request {
        CommitRequest::History { before, .. } => before.as_deref(),
        CommitRequest::Detail { commit_id }
        | CommitRequest::Files { commit_id, .. }
        | CommitRequest::File { commit_id, .. } => Some(commit_id.as_str()),
    };
    if requested_id.is_some_and(|id| !layout.valid_commit_id(id.as_bytes())) {
        return Err(Failure::CommitId);
    }
    let repo = CommitRepo::open(git, scope, layout)?;
    match request {
        CommitRequest::History { limit, before } => Ok(repo
            .history(scope, limit, before.as_deref())?
            .into_response()),
        CommitRequest::Detail { commit_id } => {
            Ok(Json(repo.detail(scope, &commit_id)?).into_response())
        }
        CommitRequest::Files {
            commit_id,
            limit,
            after,
        } => Ok(Json(repo.files(scope, &commit_id, limit, after.as_deref())?).into_response()),
        CommitRequest::File { commit_id, file_id } => {
            Ok(Json(repo.file(scope, &commit_id, &file_id)?).into_response())
        }
    }
}

/// Commit operations need the selected checkout's HEAD and object store, but
/// never the live index, working files, config, refs, or grafts.
struct CommitRepo<'a> {
    git: Git,
    layout: &'a RepoLayout,
    scratch: Scratch,
    branch: Option<String>,
    head: Option<String>,
    shallow: Vec<u8>,
}

impl<'a> CommitRepo<'a> {
    fn open(git: Git, scope: &Scope, layout: &'a RepoLayout) -> Result<Self> {
        let head_ref = || -> Result<Option<Vec<u8>>> {
            let output = git.run(
                layout
                    .live_command(git, scope)
                    .args(["symbolic-ref", "--quiet", "HEAD"]),
                8192,
            )?;
            match output.code() {
                Some(0) => Ok(Some(trimmed_line(&output.data.bytes).to_vec())),
                Some(1) if output.data.bytes.is_empty() => Ok(None),
                _ => Err(Failure::Git),
            }
        };
        let reference = head_ref()?;
        let branch = reference
            .as_deref()
            .and_then(|name| name.strip_prefix(b"refs/heads/"))
            .map(|name| String::from_utf8_lossy(name).into_owned());
        let output = git.run(
            layout.live_command(git, scope).args([
                "rev-parse",
                "--verify",
                "--quiet",
                "--end-of-options",
                "HEAD",
            ]),
            256,
        )?;
        let oid = trimmed_line(&output.data.bytes);
        let head = match output.code() {
            Some(0) if layout.valid_commit_id(oid) => Some(as_git_str(oid)?.to_owned()),
            Some(1) if oid.is_empty() && branch.is_some() => None,
            _ => return Err(Failure::Git),
        };
        // Keep the symbolic name paired with the captured HEAD if a checkout
        // changes while the two fields are being read.
        if reference != head_ref()? {
            return Err(Failure::Git);
        }
        let scratch = layout.scratch(git, head.as_deref().unwrap_or_default().as_bytes())?;
        let shallow = read_shallow(layout)?;
        if !shallow.is_empty() {
            scratch.file("shallow")?.write_all(&shallow)?;
        }
        Ok(Self {
            git,
            layout,
            scratch,
            branch,
            head,
            shallow,
        })
    }

    fn command(&self) -> Command {
        let mut command = self
            .scratch
            .object_command(self.git.command(&self.scratch.0), &self.scratch.0);
        // Prove ancestry from commit objects, not the source's cached graph.
        command.args(["-c", "core.commitGraph=false"]);
        command
    }

    fn verify_commit(&self, id: &str) -> Result<bool> {
        let output = self.git.run(
            self.command()
                .args(["rev-parse", "--verify", "--quiet", "--end-of-options"])
                .arg(format!("{id}^{{commit}}")),
            256,
        )?;
        match output.code() {
            Some(0) => Ok(trimmed_line(&output.data.bytes) == id.as_bytes()),
            Some(1) if output.data.bytes.is_empty() => Ok(false),
            _ => Err(Failure::Git),
        }
    }

    fn on_first_parent_chain(&self, head: &str, id: &str) -> Result<bool> {
        if head == id {
            return Ok(true);
        }
        let mut scanned = 0;
        let mut found = false;
        let output = self.git.run_with(
            self.command()
                .args(["rev-list", "--first-parent", "--end-of-options", head, "--"]),
            COMMIT_SCAN_LIMIT,
            Stdio::null(),
            |bytes| {
                let tail = &bytes[scanned..];
                if let Some(last) = tail.iter().rposition(|b| *b == b'\n') {
                    found = tail[..last]
                        .split(|b| *b == b'\n')
                        .any(|oid| oid == id.as_bytes());
                    scanned += last + 1;
                }
                found
            },
        )?;
        if found {
            Ok(true)
        } else if output.code() == Some(0) && scanned == output.data.bytes.len() {
            Ok(false)
        } else {
            // A bounded or failed walk cannot establish a negative result.
            Err(Failure::Git)
        }
    }

    fn history(
        &self,
        scope: &Scope,
        limit: usize,
        before: Option<&str>,
    ) -> Result<CommitHistoryReply> {
        const CLIPPED: &str = "commit history limit reached";
        const STALE_CURSOR: &str = "commit cursor is not on the selected HEAD's first-parent chain";
        let mut reply = CommitHistoryReply::empty(scope);
        reply.branch = self.branch.clone();
        reply.head = self.head.clone();
        let Some(head) = self.head.as_deref() else {
            return Ok(if before.is_some() {
                reply.conflict("stale_cursor", STALE_CURSOR)
            } else {
                reply
            });
        };
        if let Some(cursor) = before {
            let valid = self.verify_commit(cursor)?;
            if !self.on_first_parent_chain(head, cursor)? {
                return Ok(reply.conflict("stale_cursor", STALE_CURSOR));
            }
            if !valid {
                return Err(Failure::Git);
            }
        }
        // Read one extra ID independently of subjects so even byte clipping
        // can return a cursor iff there are more local rows.
        let count = limit + 1 + usize::from(before.is_some());
        let start = before.unwrap_or(head);
        let mut command = self.command();
        command
            .args(["rev-list", "--first-parent"])
            .arg(format!("--max-count={count}"))
            .args(["--end-of-options", start, "--"]);
        if scope.navigation.is_some() {
            let relative = scope
                .cwd
                .strip_prefix(&self.layout.root)
                .map_err(|_| Failure::Cwd)?;
            if !relative.as_os_str().is_empty() {
                // Match descendants, not an older file with the same name
                // as the selected directory.
                let mut path = relative.as_os_str().to_os_string();
                path.push("/");
                command.arg(path);
            }
        }
        let ids = self
            .git
            .run(&mut command, (self.layout.oid_width + 1) * count)?;
        if ids.code() != Some(0) {
            return Err(Failure::Git);
        }
        let mut ids: Vec<_> = as_git_str(&ids.data.bytes)?
            .split_terminator('\n')
            .collect();
        if ids
            .iter()
            .any(|id| !self.layout.valid_commit_id(id.as_bytes()))
            || ids.len() > count
        {
            return Err(Failure::Git);
        }
        if let Some(cursor) = before {
            if ids.first() != Some(&cursor) {
                return Ok(reply.conflict(
                    "stale_cursor",
                    "commit cursor has no changes in the selected directory",
                ));
            }
            ids.remove(0);
        }
        if ids.is_empty() {
            return Ok(reply);
        }
        let page = &ids[..ids.len().min(limit)];
        let output = self.git.run(
            self.command()
                .args([
                    "log",
                    "--no-walk=unsorted",
                    "--no-patch",
                    "--no-notes",
                    "--no-decorate",
                    "--no-show-signature",
                    "--encoding=UTF-8",
                    "-z",
                    "--format=%H%x00%ct%x00%s",
                    "--end-of-options",
                ])
                .args(page)
                .arg("--"),
            LIST_LIMIT,
        )?;
        if !output.data.capped && output.code() != Some(0) {
            return Err(Failure::Git);
        }
        reply.next_cursor = Some(start.to_owned());
        reply.reason = Some(CLIPPED);
        let mut wire = wire_size(&reply);
        let mut fields = output.data.bytes.split_inclusive(|b| *b == 0);
        for expected in page {
            let id = fields.next().and_then(|field| field.strip_suffix(&[0]));
            let timestamp = fields.next().and_then(|field| field.strip_suffix(&[0]));
            let (Some(id), Some(timestamp), Some(subject)) = (id, timestamp, fields.next()) else {
                if output.data.capped {
                    break;
                }
                return Err(Failure::Git);
            };
            if id != expected.as_bytes() {
                return Err(Failure::Git);
            }
            let committed_at = as_git_str(timestamp)?.parse().map_err(|_| Failure::Git)?;
            let subject = String::from_utf8_lossy(match subject.strip_suffix(&[0]) {
                Some(subject) => subject,
                None if output.data.capped => subject,
                None => return Err(Failure::Git),
            });
            let row = CommitRow {
                id: (*expected).to_owned(),
                committed_at,
                subject: subject[..subject.floor_char_boundary(COMMIT_SUBJECT_LIMIT)].to_owned(),
            };
            wire += wire_size(&row) + usize::from(!reply.rows.is_empty());
            if wire > LIST_LIMIT {
                break;
            }
            reply.rows.push(row);
        }
        if reply.rows.is_empty() {
            return Err(Failure::InventoryLimit);
        }
        reply.truncated = output.data.capped || reply.rows.len() < page.len();
        reply.reason = reply.truncated.then_some(CLIPPED);
        reply.next_cursor = reply
            .rows
            .last()
            .filter(|_| reply.rows.len() < ids.len())
            .map(|row| row.id.clone());
        Ok(reply)
    }

    fn detail_base(&self, id: &str) -> Result<CommitBase> {
        let head = self.head.as_deref().ok_or(Failure::CommitNotFound)?;
        if !self.verify_commit(id)? || !self.on_first_parent_chain(head, id)? {
            return Err(Failure::CommitNotFound);
        }
        let parent = self.first_parent(id)?;
        let mut base = CommitBase {
            label: "root",
            id: None,
            reason: None,
        };
        if let Some(parent) = parent.as_deref() {
            match self.object_info(&[parent], "parent-input")?.as_slice() {
                [CommitObject::Commit] => {
                    base.label = "first_parent";
                    base.id = Some(parent.to_owned());
                }
                [CommitObject::Missing]
                    if self
                        .shallow
                        .split(|b| *b == b'\n')
                        .any(|oid| oid == id.as_bytes()) =>
                {
                    base.label = "shallow_boundary";
                    base.reason = Some("parent unavailable in shallow clone");
                }
                _ => return Err(Failure::Git),
            }
        }
        Ok(base)
    }

    fn detail(&self, scope: &Scope, id: &str) -> Result<CommitDiffReply> {
        let base = self.detail_base(id)?;
        let mut reply = CommitDiffReply {
            source: "commit",
            scope: scope.info(),
            commit_id: id.to_owned(),
            base: base.label,
            base_id: base.id,
            format: "none",
            diff: String::new(),
            truncated: false,
            reason: base.reason.map(str::to_owned),
        };
        if reply.reason.is_some() {
            return Ok(reply);
        }
        let inventory = self.inventory(id, reply.base_id.as_deref())?;
        let changes = self.authorized_changes(scope, &inventory.bytes)?;
        if changes.is_empty() {
            reply.reason = Some("no changes in this scope".to_string());
            return Ok(reply);
        }
        let blobs = self.blob_sizes(&changes)?;
        reply.collect(self, changes, &blobs)?;
        Ok(reply)
    }

    fn files(
        &self,
        scope: &Scope,
        id: &str,
        limit: usize,
        after: Option<&str>,
    ) -> Result<CommitFilesReply> {
        let base = self.detail_base(id)?;
        let mut reply = CommitFilesReply {
            source: "commit_files",
            scope: scope.info(),
            commit_id: id.to_owned(),
            base: base.label,
            base_id: base.id,
            files: Vec::new(),
            total_files: 0,
            next_cursor: None,
            truncated: false,
            reason: base.reason.map(str::to_owned),
        };
        if reply.reason.is_some() {
            return if after.is_some() {
                Err(Failure::CommitFilesCursor)
            } else {
                Ok(reply)
            };
        }
        let inventory = self.inventory(id, reply.base_id.as_deref())?;
        let mut changes = self.authorized_changes(scope, &inventory.bytes)?;
        // Sort raw authorized paths, not their potentially lossy display strings.
        changes.sort_by(|a, b| {
            a.path()
                .as_os_str()
                .as_bytes()
                .cmp(b.path().as_os_str().as_bytes())
                .then_with(|| {
                    a.before
                        .as_ref()
                        .map(|side| &side.path)
                        .cmp(&b.before.as_ref().map(|side| &side.path))
                })
        });
        reply.total_files = changes.len();
        let start = match after {
            Some(cursor) => changes
                .iter()
                .position(|change| change.id(scope, id) == cursor)
                .map(|index| index + 1)
                .ok_or(Failure::CommitFilesCursor)?,
            None => 0,
        };
        if changes.is_empty() {
            reply.reason = Some("no changes in this scope".to_owned());
            return Ok(reply);
        }
        // Reserve the cursor and reason before admitting rows so byte clipping
        // can always resume after the last complete file.
        reply.next_cursor = changes.last().map(|change| change.id(scope, id));
        reply.reason = Some(LIST_TRUNCATED.to_owned());
        let mut wire = wire_size(&reply);
        for change in changes.iter().skip(start).take(limit) {
            self.git.remaining()?;
            let file = change.file(scope, id);
            let size = wire_size(&file) + usize::from(!reply.files.is_empty());
            if wire + size > LIST_LIMIT {
                break;
            }
            wire += size;
            reply.files.push(file);
        }
        if reply.files.is_empty() && start < changes.len() {
            return Err(Failure::InventoryLimit);
        }
        reply.truncated = start + reply.files.len() < changes.len();
        reply.next_cursor = reply
            .files
            .last()
            .filter(|_| reply.truncated)
            .map(|file| file.id.clone());
        reply.reason = reply.truncated.then(|| LIST_TRUNCATED.to_owned());
        Ok(reply)
    }

    fn file(&self, scope: &Scope, id: &str, file_id: &str) -> Result<CommitFileReply> {
        let base = self.detail_base(id)?;
        if base.reason.is_some() {
            return Err(Failure::CommitFileNotFound);
        }
        let inventory = self.inventory(id, base.id.as_deref())?;
        let changes = self.authorized_changes(scope, &inventory.bytes)?;
        let change = changes
            .iter()
            .find(|change| change.id(scope, id) == file_id)
            .ok_or(Failure::CommitFileNotFound)?;
        let blobs = self.blob_sizes(std::slice::from_ref(change))?;
        let mut reply = CommitFileReply {
            source: "commit_file",
            scope: scope.info(),
            commit_id: id.to_owned(),
            base: base.label,
            base_id: base.id,
            file: change.file(scope, id),
            format: "none",
            diff: None,
            truncated: false,
            reason: None,
        };
        reply.collect(change.patch(self, &blobs)?)?;
        Ok(reply)
    }

    fn blob_sizes<'b>(&self, changes: &[CommitDelta<'b>]) -> Result<FastMap<&'b str, u64>> {
        let oids: FastSet<_> = changes
            .iter()
            .flat_map(CommitDelta::sides)
            .filter(|side| side.mode != "160000")
            .map(|side| side.oid)
            .collect();
        let oids: Vec<_> = oids.into_iter().collect();
        self.object_info(&oids, "blob-input")?
            .into_iter()
            .zip(oids)
            .map(|(info, oid)| match info {
                CommitObject::Blob(size) => Ok((oid, size)),
                _ => Err(Failure::Git),
            })
            .collect()
    }

    fn first_parent(&self, id: &str) -> Result<Option<String>> {
        // Pretty-printed parents and revision expressions hide shallow parents.
        let output = self.git.run(
            self.command()
                .args(["cat-file", "commit", "--end-of-options", id]),
            PROBE_LIMIT,
        )?;
        if !output.data.capped && output.code() != Some(0) {
            return Err(Failure::Git);
        }
        let mut lines = output.data.bytes.split_inclusive(|b| *b == b'\n');
        let tree = lines
            .next()
            .and_then(|line| line.strip_suffix(b"\n"))
            .and_then(|line| line.strip_prefix(b"tree "))
            .ok_or(Failure::Git)?;
        if !self.layout.valid_commit_id(tree) {
            return Err(Failure::Git);
        }
        let line = lines.next().ok_or(Failure::Git)?;
        if let Some(parent) = line.strip_prefix(b"parent ") {
            let parent = parent.strip_suffix(b"\n").ok_or(Failure::Git)?;
            if !self.layout.valid_commit_id(parent) {
                return Err(Failure::Git);
            }
            return Ok(Some(as_git_str(parent)?.to_owned()));
        }
        Ok(None)
    }

    fn object_info(&self, ids: &[&str], filename: &str) -> Result<Vec<CommitObject>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut input = Vec::with_capacity(ids.len() * (self.layout.oid_width + 1));
        for id in ids {
            if !self.layout.valid_commit_id(id.as_bytes()) {
                return Err(Failure::Git);
            }
            input.extend_from_slice(id.as_bytes());
            input.push(b'\n');
        }
        self.scratch.file(filename)?.write_all(&input)?;
        let output = self.git.run_with(
            self.command().args([
                "cat-file",
                "--batch-check=%(objectname) %(objecttype) %(objectsize)",
            ]),
            ids.len() * (self.layout.oid_width + 32),
            Stdio::from(File::open(self.scratch.0.join(filename))?),
            |_| false,
        )?;
        if output.code() != Some(0) {
            return Err(Failure::Git);
        }
        let mut lines = as_git_str(&output.data.bytes)?.split_terminator('\n');
        let info = ids
            .iter()
            .map(|id| {
                let data = lines
                    .next()
                    .and_then(|line| line.strip_prefix(id))
                    .and_then(|line| line.strip_prefix(' '))
                    .ok_or(Failure::Git)?;
                match data {
                    "missing" => Ok(CommitObject::Missing),
                    data => match data.split_once(' ') {
                        Some(("commit", _)) => Ok(CommitObject::Commit),
                        Some(("blob", size)) => {
                            Ok(CommitObject::Blob(size.parse().map_err(|_| Failure::Git)?))
                        }
                        Some(("tree" | "tag", _)) => Ok(CommitObject::Other),
                        _ => Err(Failure::Git),
                    },
                }
            })
            .collect::<Result<_>>()?;
        if lines.next().is_some() {
            return Err(Failure::Git);
        }
        Ok(info)
    }

    fn inventory(&self, id: &str, parent: Option<&str>) -> Result<Bounded> {
        let mut command = self.command();
        command.args([
            "diff-tree",
            "-r",
            "--root",
            "--no-commit-id",
            "--raw",
            "--no-abbrev",
            "-z",
            "--find-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=none",
            "--end-of-options",
        ]);
        command.args(parent).args([id, "--"]);
        let output = self.git.run(&mut command, COMMIT_INVENTORY_LIMIT)?;
        if output.data.capped {
            return Err(Failure::InventoryLimit);
        }
        if output.code() != Some(0) {
            return Err(Failure::Git);
        }
        Ok(output.data)
    }

    fn authorized_changes<'b>(&self, scope: &Scope, raw: &'b [u8]) -> Result<Vec<CommitDelta<'b>>> {
        let mut changes = Vec::new();
        let mut records = raw.split_inclusive(|b| *b == 0);
        while let Some(meta) = records.next() {
            self.git.remaining()?;
            let mut fields = as_git_str(
                meta.strip_suffix(&[0])
                    .and_then(|meta| meta.strip_prefix(b":"))
                    .ok_or(Failure::Git)?,
            )?
            .split(' ');
            let (Some(old_mode), Some(new_mode), Some(old_id), Some(new_id), Some(status), None) = (
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
            ) else {
                return Err(Failure::Git);
            };
            let old_path = records
                .next()
                .and_then(|path| path.strip_suffix(&[0]))
                .ok_or(Failure::Git)?;
            let new_path = match status {
                "A" | "D" | "M" | "T" => old_path,
                status if status.starts_with('R') => records
                    .next()
                    .and_then(|path| path.strip_suffix(&[0]))
                    .ok_or(Failure::Git)?,
                _ => return Err(Failure::Git),
            };
            let side = |path, mode: &'b str, oid: &'b str| -> Result<Option<CommitSide<'b>>> {
                if !self.layout.valid_commit_id(oid.as_bytes()) {
                    return Err(Failure::Git);
                }
                match mode {
                    "000000" if oid.bytes().all(|b| b == b'0') => Ok(None),
                    "100644" | "100755" | "120000" | "160000" => Ok(scope
                        .relative(&self.layout.root, path)
                        .map(|path| CommitSide { path, mode, oid })),
                    _ => Err(Failure::Git),
                }
            };
            let before = side(old_path, old_mode, old_id)?;
            let after = side(new_path, new_mode, new_id)?;
            // An ineligible rename side contributes neither a name nor a blob.
            if before.is_some() || after.is_some() {
                changes.push(CommitDelta { before, after });
            }
        }
        Ok(changes)
    }
}

fn read_shallow(layout: &RepoLayout) -> Result<Vec<u8>> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(layout.common.join("shallow"))
    {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    if !file.metadata()?.is_file() {
        return Err(Failure::Git);
    }
    let mut data = Vec::new();
    file.take((COMMIT_SCAN_LIMIT + 1) as u64)
        .read_to_end(&mut data)?;
    if data.len() > COMMIT_SCAN_LIMIT {
        return Err(Failure::InventoryLimit);
    }
    if data.split_inclusive(|b| *b == b'\n').any(|line| {
        line.strip_suffix(b"\n")
            .is_none_or(|id| !layout.valid_commit_id(id))
    }) {
        return Err(Failure::Git);
    }
    Ok(data)
}

fn as_git_str(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes).map_err(|_| Failure::Git)
}

enum CommitObject {
    Commit,
    Blob(u64),
    Missing,
    Other,
}

struct CommitSide<'a> {
    path: PathBuf,
    mode: &'a str,
    oid: &'a str,
}

struct CommitDelta<'a> {
    before: Option<CommitSide<'a>>,
    after: Option<CommitSide<'a>>,
}

struct CommitBase {
    label: &'static str,
    id: Option<String>,
    reason: Option<&'static str>,
}

#[derive(Serialize)]
struct CommitFile {
    id: String,
    path: String,
    old_path: Option<String>,
    status: &'static str,
    old_mode: Option<String>,
    new_mode: Option<String>,
    binary: Option<bool>,
    additions: Option<u32>,
    deletions: Option<u32>,
}

#[derive(Serialize)]
struct CommitFilesReply {
    source: &'static str,
    scope: ScopeInfo,
    commit_id: String,
    base: &'static str,
    base_id: Option<String>,
    files: Vec<CommitFile>,
    total_files: usize,
    next_cursor: Option<String>,
    truncated: bool,
    reason: Option<String>,
}

#[derive(Serialize)]
struct CommitFileReply {
    source: &'static str,
    scope: ScopeInfo,
    commit_id: String,
    base: &'static str,
    base_id: Option<String>,
    file: CommitFile,
    format: &'static str,
    diff: Option<String>,
    truncated: bool,
    reason: Option<String>,
}

#[derive(Serialize)]
struct CommitHistoryReply {
    source: &'static str,
    scope: ScopeInfo,
    branch: Option<String>,
    head: Option<String>,
    rows: Vec<CommitRow>,
    next_cursor: Option<String>,
    truncated: bool,
    reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<&'static str>,
}

impl CommitHistoryReply {
    fn empty(scope: &Scope) -> Self {
        Self {
            source: "commit_history",
            scope: scope.info(),
            branch: None,
            head: None,
            rows: Vec::new(),
            next_cursor: None,
            truncated: false,
            reason: None,
            code: None,
        }
    }

    fn conflict(mut self, code: &'static str, reason: &'static str) -> Self {
        self.code = Some(code);
        self.reason = Some(reason);
        self
    }

    fn into_response(self) -> Response {
        let status = if self.code.is_some() {
            StatusCode::CONFLICT
        } else {
            StatusCode::OK
        };
        (status, Json(self)).into_response()
    }
}

#[derive(Serialize)]
struct CommitRow {
    id: String,
    subject: String,
    committed_at: i64,
}

#[derive(Serialize)]
struct CommitDiffReply {
    source: &'static str,
    scope: ScopeInfo,
    commit_id: String,
    base: &'static str,
    base_id: Option<String>,
    format: &'static str,
    diff: String,
    truncated: bool,
    reason: Option<String>,
}

impl<'a> CommitDelta<'a> {
    fn path(&self) -> &Path {
        &self
            .after
            .as_ref()
            .or(self.before.as_ref())
            .expect("authorized commit delta has at least one side")
            .path
    }

    fn id(&self, scope: &Scope, commit_id: &str) -> String {
        let mut hash = Sha256::new();
        hash_piece(&mut hash, b"commit-file-v1");
        hash_piece(&mut hash, commit_id.as_bytes());
        hash_piece(&mut hash, scope.id.as_bytes());
        hash_piece(&mut hash, scope.cwd.as_os_str().as_bytes());
        for side in [self.before.as_ref(), self.after.as_ref()] {
            hash_piece(
                &mut hash,
                side.map_or(b"".as_slice(), |side| side.path.as_os_str().as_bytes()),
            );
        }
        format!("cf-{}", URL_SAFE_NO_PAD.encode(hash.finalize()))
    }

    fn file(&self, scope: &Scope, commit_id: &str) -> CommitFile {
        let path = self.path();
        let status = match (self.before.as_ref(), self.after.as_ref()) {
            (None, Some(_)) => "added",
            (Some(_), None) => "deleted",
            (Some(old), Some(new)) if old.path != new.path => "renamed",
            (Some(old), Some(new)) if old.mode[..3] != new.mode[..3] => "type_changed",
            _ => "modified",
        };
        CommitFile {
            id: self.id(scope, commit_id),
            path: path.to_string_lossy().into_owned(),
            old_path: self
                .before
                .as_ref()
                .filter(|side| side.path != path)
                .map(|side| side.path.to_string_lossy().into_owned()),
            status,
            old_mode: self.before.as_ref().map(|side| side.mode.to_owned()),
            new_mode: self.after.as_ref().map(|side| side.mode.to_owned()),
            // Raw tree metadata does not establish text counts or binary status.
            binary: None,
            additions: None,
            deletions: None,
        }
    }

    fn sides(&self) -> impl Iterator<Item = &CommitSide<'a>> {
        self.before.iter().chain(&self.after)
    }

    fn notice(&self, reason: &str) -> String {
        let paths: Vec<_> = self.sides().map(|side| &side.path).collect();
        let first = quote_path("", paths[0]);
        if let [old, new] = paths.as_slice()
            && old != new
        {
            format!("{reason}: {first} -> {}\n", quote_path("", new))
        } else {
            format!("{reason}: {first}\n")
        }
    }

    fn patch(&self, repo: &CommitRepo<'_>, blobs: &FastMap<&str, u64>) -> Result<CommitPatch> {
        if let Some(kind) = self.sides().find_map(|side| match side.mode {
            "120000" => Some("symlink"),
            "160000" => Some("gitlink"),
            _ => None,
        }) {
            return Ok(CommitPatch::Notice(kind, false));
        }
        if self
            .sides()
            .any(|side| blobs[side.oid] > DIFF_INPUT_LIMIT as u64)
        {
            return Ok(CommitPatch::Notice("file exceeds diff input limit", true));
        }
        let load = |side: Option<&CommitSide<'_>>| -> Result<Option<Bounded>> {
            side.map(|side| {
                let blob = read_blob(
                    repo.git,
                    &mut repo.command(),
                    side.oid.as_bytes(),
                    DIFF_INPUT_LIMIT,
                )?;
                if blob.capped {
                    return Err(Failure::Git);
                }
                Ok(blob)
            })
            .transpose()
        };
        let same_blob = self
            .before
            .as_ref()
            .zip(self.after.as_ref())
            .is_some_and(|(a, b)| a.oid == b.oid);
        let before = load(self.before.as_ref())?;
        let after_blob = if same_blob {
            None
        } else {
            load(self.after.as_ref())?
        };
        let after = if same_blob {
            before.as_ref()
        } else {
            after_blob.as_ref()
        };
        if before.iter().chain(after).any(|blob| blob.text().is_none()) {
            return Ok(CommitPatch::Notice("binary", false));
        }
        let before_path = self.before.as_ref().map(|side| side.path.as_path());
        let after_path = self.after.as_ref().map(|side| side.path.as_path());
        let path = after_path.or(before_path).ok_or(Failure::Git)?;
        let renamed_from = before_path.filter(|old| *old != path);
        let (mut patch, a, b) = patch_preamble(path, renamed_from);
        match (self.before.as_ref(), self.after.as_ref()) {
            (None, Some(new)) => patch.push_str(&format!("new file mode {}\n", new.mode)),
            (Some(old), None) => patch.push_str(&format!("deleted file mode {}\n", old.mode)),
            (Some(old), Some(new)) if old.mode != new.mode => {
                patch.push_str(&format!("old mode {}\nnew mode {}\n", old.mode, new.mode));
            }
            _ => {}
        }
        let mut clipped = false;
        if !same_blob {
            let scratch = Scratch::new(SCRATCH_PREFIX)?;
            let input = diff_hunks(
                repo.git,
                &scratch,
                before.as_ref().map(|blob| blob.bytes.as_slice()),
                after.map(|blob| blob.bytes.as_slice()),
            )?;
            clipped = input.capped;
            if let Some(hunks) = hunk_text(&input)? {
                append_file_headers(
                    &mut patch,
                    before_path.map(|_| a.as_str()),
                    after_path.map(|_| b.as_str()),
                );
                patch.push_str(hunks);
            }
        }
        Ok(CommitPatch::Unified(patch, clipped))
    }
}

enum CommitPatch {
    Unified(String, bool),
    Notice(&'static str, bool),
}

impl CommitFileReply {
    fn collect(&mut self, patch: CommitPatch) -> Result<()> {
        match patch {
            CommitPatch::Notice(reason, oversized) => {
                self.file.binary = (reason == "binary").then_some(true);
                self.reason = Some(reason.to_owned());
                self.truncated = oversized;
                if wire_size(self) > DETAIL_LIMIT {
                    return Err(Failure::InventoryLimit);
                }
            }
            CommitPatch::Unified(patch, clipped) => {
                self.file.binary = Some(false);
                self.format = "unified";
                self.diff = Some(String::new());
                self.reason = Some(DIFF_TRUNCATED.to_owned());
                let mut budget = DETAIL_LIMIT
                    .checked_sub(wire_size(self))
                    .ok_or(Failure::InventoryLimit)?;
                let diff = self.diff.as_mut().expect("unified diff initialized");
                for (index, line) in patch.split_inclusive('\n').enumerate() {
                    if index == DIFF_LINES || !append_within(diff, line, &mut budget) {
                        self.truncated = true;
                        break;
                    }
                }
                self.truncated |= clipped;
                if diff.is_empty() {
                    self.format = "none";
                    self.diff = None;
                }
                self.reason = self.truncated.then(|| DIFF_TRUNCATED.to_owned());
            }
        }
        Ok(())
    }
}

impl CommitDiffReply {
    fn collect(
        &mut self,
        repo: &CommitRepo<'_>,
        changes: Vec<CommitDelta<'_>>,
        blobs: &FastMap<&str, u64>,
    ) -> Result<()> {
        // Allow escaped JSON strings, the final notice separator, and the
        // largest fixed fields when calculating space for complete lines.
        self.format = "unified";
        self.reason = Some(format!("{DIFF_TRUNCATED}\n"));
        let mut budget = DETAIL_LIMIT
            .checked_sub(wire_size(self))
            .ok_or(Failure::InventoryLimit)?;
        let mut lines = 0;
        let mut notices = String::new();
        'changes: for change in changes {
            repo.git.remaining()?;
            match change.patch(repo, blobs)? {
                CommitPatch::Notice(reason, oversized) => {
                    self.truncated |= oversized;
                    if !append_within(&mut notices, &change.notice(reason), &mut budget) {
                        self.truncated = true;
                        break;
                    }
                }
                CommitPatch::Unified(patch, clipped) => {
                    for line in patch.split_inclusive('\n') {
                        if lines == DIFF_LINES || !append_within(&mut self.diff, line, &mut budget)
                        {
                            self.truncated = true;
                            break 'changes;
                        }
                        lines += 1;
                    }
                    if clipped {
                        self.truncated = true;
                        break;
                    }
                }
            }
        }
        if self.diff.is_empty() {
            self.format = "none";
        }
        let notices = notices.trim_end_matches('\n');
        self.reason = match (self.truncated, notices.is_empty()) {
            (true, true) => Some(DIFF_TRUNCATED.to_string()),
            (true, false) => Some(format!("{DIFF_TRUNCATED}\n{notices}")),
            (false, false) => Some(notices.to_owned()),
            (false, true) => None,
        };
        Ok(())
    }
}

fn append_within(output: &mut String, line: &str, budget: &mut usize) -> bool {
    let size = wire_size(&line) - 2;
    if size > *budget {
        return false;
    }
    output.push_str(line);
    *budget -= size;
    true
}

#[derive(Serialize)]
struct ListReply {
    source: &'static str,
    root_label: String,
    scope: ScopeInfo,
    git_available: bool,
    revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    compare: Option<Comparison>,
    files: Vec<FileRow>,
    /// Entries with staged changes, counted over the whole snapshot so a
    /// truncated `files` page cannot hide staged work.
    staged_files: usize,
    /// Entries with worktree changes, counted over the whole snapshot.
    worktree_files: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    conflict_count: Option<usize>,
    truncated: bool,
    reason: Option<&'static str>,
    #[serde(flatten)]
    navigation: NavigationReply,
}

impl ListReply {
    fn plain(scope: &Scope, unavailable: Unavailable, deadline: Instant) -> Result<Self> {
        let info = scope.info();
        let mut reply = Self {
            source: "plain",
            root_label: info.label.clone(),
            scope: info,
            git_available: false,
            // Reserve the maximum response overhead before adding rows.
            revision: format!("{PLAIN_REVISION_PREFIX}{:064x}", 0),
            compare: None,
            files: Vec::new(),
            staged_files: 0,
            worktree_files: 0,
            conflict_count: None,
            truncated: true,
            reason: Some(PLAIN_INCOMPLETE),
            navigation: NavigationReply::empty(scope),
        };
        let scan = DirectoryScan::read(scope, deadline - SCAN_RESPONSE_MARGIN, true);
        let mut incomplete = scan.incomplete;
        let scope_key = scope.cwd.as_os_str().as_bytes();
        let mut digest = Sha256::new();
        scope.hash_directory(&mut digest)?;
        let mut size = wire_size(&reply);
        let mut clipped = false;
        for name in scan.files.into_sorted_vec() {
            if reply.files.len() == FILE_LIMIT {
                clipped = true;
                break;
            }
            if Instant::now() >= deadline {
                incomplete = true;
                break;
            }
            let path = Path::new(&name);
            let Ok(Current::Regular(stamp, file)) = scope.inspect(path) else {
                incomplete = true;
                continue;
            };
            let Ok(probe) = Bounded::read_file(file, stamp, PROBE_LIMIT) else {
                incomplete = true;
                continue;
            };
            let binary = probe.text().is_none();
            let row = FileRow {
                id: file_id(scope_key, path),
                path: name,
                old_path: None,
                status: "file",
                staged_status: None,
                worktree_status: None,
                additions: None,
                deletions: None,
                staged_additions: None,
                staged_deletions: None,
                binary,
                untracked: false,
                unmerged: false,
                size: Some(stamp.0[2]),
            };
            size += wire_size(&row) + usize::from(!reply.files.is_empty());
            if size > LIST_LIMIT {
                clipped = true;
                break;
            }
            hash_piece(&mut digest, row.path.as_bytes());
            Kind::Regular(stamp).hash(&mut digest);
            digest.update([u8::from(binary)]);
            reply.files.push(row);
        }
        reply.truncated = incomplete || clipped;
        let reason = if incomplete {
            PLAIN_INCOMPLETE
        } else if clipped {
            LIST_TRUNCATED
        } else {
            unavailable.reason()
        };
        reply.reason = Some(reason);
        hash_piece(&mut digest, reason.as_bytes());
        reply.revision.truncate(PLAIN_REVISION_PREFIX.len());
        use std::fmt::Write as _;
        for byte in digest.finalize() {
            write!(reply.revision, "{byte:02x}").expect("writing to a String cannot fail");
        }
        reply.navigation.populate(scan.directories, scan.incomplete);
        Ok(reply)
    }
}

#[derive(Serialize)]
struct NavigationReply {
    current_path: String,
    directories: Vec<DirectoryRow>,
    directories_truncated: bool,
    can_go_up: bool,
}

#[derive(Serialize)]
struct DirectoryRow {
    name: String,
    dir: String,
}

impl NavigationReply {
    fn empty(scope: &Scope) -> Self {
        Self {
            current_path: scope.current_path().to_owned(),
            directories: Vec::new(),
            directories_truncated: false,
            can_go_up: !scope.current_path().is_empty(),
        }
    }

    fn populate(&mut self, directories: BinaryHeap<String>, incomplete: bool) {
        self.directories_truncated = incomplete;
        let mut size = 0;
        for name in directories.into_sorted_vec() {
            let dir = if self.can_go_up {
                format!("{}/{name}", self.current_path)
            } else {
                name.clone()
            };
            let row = DirectoryRow { name, dir };
            size += wire_size(&row) + usize::from(!self.directories.is_empty());
            if self.directories.len() == DIRECTORY_LIMIT || size > DIRECTORY_LIST_LIMIT {
                self.directories_truncated = true;
                break;
            }
            self.directories.push(row);
        }
    }
}

#[derive(Default)]
struct DirectoryScan {
    files: BinaryHeap<String>,
    directories: BinaryHeap<String>,
    incomplete: bool,
}

impl DirectoryScan {
    fn read(scope: &Scope, deadline: Instant, include_files: bool) -> Self {
        let mut scan = Self::default();
        let Ok(mut entries) = DirStream::open(&scope.directory) else {
            scan.incomplete = true;
            return scan;
        };
        for _ in 0..DIRECTORY_SCAN_LIMIT {
            if Instant::now() >= deadline {
                break;
            }
            let name = match entries.next() {
                Ok(Some(name)) => name,
                Ok(None) => return scan,
                Err(_) => break,
            };
            let Ok(display) = name.to_str() else {
                continue;
            };
            if scope.relative(&scope.cwd, name.to_bytes()).is_none() {
                continue;
            }
            match stat_at(&scope.directory, name) {
                Ok(stat) => match stat.st_mode & libc::S_IFMT {
                    libc::S_IFDIR => Self::add(&mut scan.directories, DIRECTORY_LIMIT, display),
                    libc::S_IFREG if include_files && stat.st_nlink == 1 => {
                        Self::add(&mut scan.files, FILE_LIMIT, display);
                    }
                    _ => {}
                },
                Err(_) => scan.incomplete = true,
            }
        }
        scan.incomplete = true;
        scan
    }

    fn add(paths: &mut BinaryHeap<String>, limit: usize, name: &str) {
        // Keep one extra entry to detect clipping, regardless of scan order.
        if paths.len() <= limit {
            paths.push(name.to_owned());
        } else if let Some(mut largest) = paths.peek_mut()
            && name < largest.as_str()
        {
            *largest = name.to_owned();
        }
    }
}

#[derive(Serialize)]
struct DetailReply {
    revision: String,
    file_id: String,
    path: String,
    status: &'static str,
    side: DiffSide,
    #[serde(skip_serializing_if = "Option::is_none")]
    compare: Option<Comparison>,
    format: &'static str,
    diff: String,
    truncated: bool,
    reason: Option<&'static str>,
}

struct Snapshot<'a> {
    scope: &'a Scope,
    repo: Repo,
    revision: String,
    entries: Vec<Entry>,
    comparison: Option<Comparison>,
}

impl<'a> Snapshot<'a> {
    fn read(scope: &'a Scope, layout: &RepoLayout, session_id: &str, git: Git) -> Result<Self> {
        let repo = Repo::new(git, scope, layout)?;
        let status = repo.status(scope)?;
        let mut digest = Sha256::new();
        digest.update(REVISION_KEY.as_bytes());
        hash_piece(&mut digest, session_id.as_bytes());
        hash_piece(&mut digest, scope.id.as_bytes());
        scope.hash_directory(&mut digest)?;
        hash_piece(&mut digest, &repo.head);
        let mut entries = Vec::new();
        let mut incoming = None;
        let mut records = status.bytes.split_inclusive(|b| *b == 0);
        while let Some(record) = records.next() {
            let record = record.strip_suffix(&[0]).ok_or(Failure::Git)?;
            repo.git.remaining()?;
            let (git_path, old, xy, modes, oids) = match record.first() {
                Some(b'1') => {
                    let parts: Vec<_> = record.splitn(9, |b| *b == b' ').collect();
                    let [_, xy, _, head, index, worktree, head_id, index_id, path] =
                        parts.as_slice()
                    else {
                        return Err(Failure::Git);
                    };
                    (
                        *path,
                        None,
                        *xy,
                        [*head, *index, *worktree],
                        [*head_id, *index_id],
                    )
                }
                Some(b'2') => {
                    let parts: Vec<_> = record.splitn(10, |b| *b == b' ').collect();
                    let [_, xy, _, head, index, worktree, head_id, index_id, _, path] =
                        parts.as_slice()
                    else {
                        return Err(Failure::Git);
                    };
                    let old = records
                        .next()
                        .and_then(|old| old.strip_suffix(&[0]))
                        .ok_or(Failure::Git)?;
                    (
                        *path,
                        Some(old),
                        *xy,
                        [*head, *index, *worktree],
                        [*head_id, *index_id],
                    )
                }
                Some(b'u') => {
                    let parts: Vec<_> = record.splitn(11, |b| *b == b' ').collect();
                    let [_, xy, _, _, _, _, worktree, _, _, _, path] = parts.as_slice() else {
                        return Err(Failure::Git);
                    };
                    (*path, None, *xy, [b"", b"", *worktree], [b"".as_slice(); 2])
                }
                Some(b'?') if record.starts_with(b"? ") => (
                    &record[2..],
                    None,
                    b".A".as_slice(),
                    [b"".as_slice(); 3],
                    [b"".as_slice(); 2],
                ),
                Some(b'!') => continue,
                _ => return Err(Failure::Git),
            };
            let [staged, worktree] = xy else {
                return Err(Failure::Git);
            };
            let unmerged = record[0] == b'u';
            // The XY pair on an unmerged record describes a conflict, not diffs against the index.
            let (staged_status, worktree_status) = if unmerged {
                (None, None)
            } else {
                (file_status(*staged)?, file_status(*worktree)?)
            };
            let untracked = record[0] == b'?';
            let Some(path) = scope.relative(&repo.root, git_path) else {
                continue;
            };
            let kind = scope.inspect(&path)?.kind();
            if kind == Kind::Outside || untracked && kind == Kind::Missing {
                continue;
            }
            let source = if let Some(path) = old.and_then(|path| scope.relative(&repo.root, path)) {
                let kind = scope.inspect(&path)?.kind();
                matches!(kind, Kind::Regular(_) | Kind::Missing)
                    .then_some(RenameSource { path, kind })
            } else {
                None
            };
            let redacted_source = if old.is_some() {
                source.is_none()
            } else if staged_status == Some("A")
                && worktree_status.is_some()
                && scope.cwd != repo.root
            {
                // If rename detection cannot settle an inbound source, don't
                // expose the potentially out-of-scope index blob in this diff.
                incoming
                    .get_or_insert_with(|| repo.incoming_staged_renames(scope))
                    .as_ref()
                    .map_or(true, |paths| paths.contains(git_path))
            } else {
                false
            };
            let status = if unmerged {
                "unknown"
            } else if old.is_some() && xy.contains(&b'R') {
                "renamed"
            } else if kind == Kind::Missing && xy.contains(&b'D') {
                "deleted"
            } else if xy.contains(&b'A') || xy.contains(&b'C') {
                "added"
            } else {
                "modified"
            };
            hash_piece(&mut digest, record);
            hash_piece(
                &mut digest,
                source
                    .as_ref()
                    .map_or(b"".as_slice(), |source| source.path.as_os_str().as_bytes()),
            );
            if let Some(source) = &source {
                source.kind.hash(&mut digest);
            }
            digest.update([u8::from(redacted_source)]);
            kind.hash(&mut digest);
            entries.push(Entry {
                display: path.to_string_lossy().into_owned(),
                path,
                redacted_source,
                source,
                head: FileBlob::parse(modes[0], oids[0]),
                index: FileBlob::parse(modes[1], oids[1]),
                worktree_mode: file_mode(modes[2]),
                kind,
                unmerged,
                untracked,
                status,
                staged_status,
                worktree_status,
            });
        }
        entries.sort_by(|a, b| {
            a.display
                .cmp(&b.display)
                .then_with(|| a.path.cmp(&b.path))
                .then_with(|| a.untracked.cmp(&b.untracked))
        });
        entries.dedup_by(|later, first| {
            if later.path != first.path {
                return false;
            }
            // A path deleted from the index can be recreated as untracked.
            if later.untracked && !first.unmerged {
                first.untracked = true;
                first.worktree_status = later.worktree_status;
            }
            true
        });
        // Keep conflicting paths visible even when the regular file list is clipped.
        if entries.iter().any(|entry| entry.unmerged) {
            entries.sort_by_key(|entry| !entry.unmerged);
        }
        Ok(Self {
            scope,
            repo,
            revision: URL_SAFE_NO_PAD.encode(digest.finalize()),
            entries,
            comparison: None,
        })
    }

    fn compare(&mut self, comparison: Comparison, layout: &RepoLayout) -> Result<()> {
        let raw = self.repo.comparison_inventory(self.scope, &comparison)?;
        let previous = std::mem::take(&mut self.entries);
        let conflicts: FastSet<_> = previous
            .iter()
            .filter(|entry| entry.unmerged)
            .map(|entry| entry.path.clone())
            .collect();
        let untracked_paths: Vec<_> = previous
            .iter()
            .filter(|entry| entry.untracked)
            .map(|entry| entry.path.as_path())
            .collect();
        let mut tree = self
            .repo
            .comparison_tree(self.scope, &comparison, &untracked_paths)?;
        let mut entries = FastMap::default();
        let mut records = raw.bytes.split_inclusive(|byte| *byte == 0);
        while let Some(meta) = records.next() {
            self.repo.git.remaining()?;
            let fields: Vec<_> = meta
                .strip_suffix(b"\0")
                .and_then(|meta| meta.strip_prefix(b":"))
                .ok_or(Failure::Git)?
                .split(|byte| *byte == b' ')
                .collect();
            let [old_mode, new_mode, old_id, new_id, status] = fields.as_slice() else {
                return Err(Failure::Git);
            };
            if !layout.valid_commit_id(old_id) || !layout.valid_commit_id(new_id) {
                return Err(Failure::Git);
            }
            let code = *status.first().ok_or(Failure::Git)?;
            let worktree_status = file_status(code)?.ok_or(Failure::Git)?;
            let mut path = records
                .next()
                .and_then(|path| path.strip_suffix(b"\0"))
                .ok_or(Failure::Git)?;
            let old = matches!(code, b'R' | b'C').then_some(path);
            if old.is_some() {
                path = records
                    .next()
                    .and_then(|path| path.strip_suffix(b"\0"))
                    .ok_or(Failure::Git)?;
            }
            let Some(path) = self.scope.relative(&self.repo.root, path) else {
                continue;
            };
            let kind = self.scope.inspect(&path)?.kind();
            if kind == Kind::Outside {
                continue;
            }
            let source = old
                .and_then(|old| self.scope.relative(&self.repo.root, old))
                .map(|path| -> Result<Option<RenameSource>> {
                    let kind = self.scope.inspect(&path)?.kind();
                    Ok(matches!(kind, Kind::Regular(_) | Kind::Missing)
                        .then_some(RenameSource { path, kind }))
                })
                .transpose()?
                .flatten();
            let redacted_source = old.is_some() && source.is_none();
            // Raw branch-to-disk diffs can report M for an unmerged index path.
            let unmerged = code == b'U' || conflicts.contains(&path);
            let status = match code {
                b'R' => "renamed",
                b'A' | b'C' => "added",
                b'D' => "deleted",
                b'U' => "unknown",
                _ => "modified",
            };
            entries.insert(
                path.clone(),
                Entry {
                    display: path.to_string_lossy().into_owned(),
                    path,
                    source,
                    head: None,
                    index: FileBlob::parse(old_mode, old_id),
                    worktree_mode: file_mode(new_mode),
                    kind,
                    redacted_source,
                    unmerged,
                    untracked: false,
                    status,
                    // Compare mode has one branch-to-disk side. Keep the staged
                    // fields empty and use worktree fields for its aggregate.
                    staged_status: None,
                    worktree_status: Some(worktree_status),
                },
            );
        }
        let mut untracked = FastSet::default();
        for entry in previous.into_iter().filter(|entry| entry.untracked) {
            let before = tree.remove(&entry.path);
            let mode = entry.kind.mode();
            untracked.insert(entry.path.clone());
            // An index deletion followed by an untracked recreation is still
            // a comparison against the branch blob at that exact path.
            if let Some(blob) = &before
                && matches!(entry.kind, Kind::Regular(_))
                && matches!(blob.mode, "100644" | "100755")
                && mode == Some(blob.mode)
                && self
                    .repo
                    .worktree_oid(self.scope, &entry.path, entry.kind)?
                    == blob.oid
            {
                entries.remove(&entry.path);
                continue;
            }
            let worktree_status = if before.is_none() {
                "A"
            } else if before
                .as_ref()
                .is_some_and(|blob| blob.mode == "120000" || blob.mode == "160000")
            {
                "T"
            } else {
                "M"
            };
            entries.insert(
                entry.path.clone(),
                Entry {
                    path: entry.path,
                    display: entry.display,
                    source: None,
                    head: None,
                    index: before,
                    worktree_mode: mode,
                    kind: entry.kind,
                    redacted_source: false,
                    unmerged: false,
                    untracked: true,
                    status: if worktree_status == "A" {
                        "added"
                    } else {
                        "modified"
                    },
                    staged_status: None,
                    worktree_status: Some(worktree_status),
                },
            );
        }
        for entry in entries.values_mut() {
            // A recreated rename source still exists on disk. Its new
            // destination is an addition rather than consuming that baseline.
            if entry
                .source
                .as_ref()
                .is_some_and(|source| untracked.contains(&source.path))
            {
                entry.source = None;
                entry.index = None;
                entry.status = "added";
                entry.worktree_status = Some("A");
            }
        }
        self.entries = entries.into_values().collect();
        self.entries
            .sort_by(|a, b| a.display.cmp(&b.display).then_with(|| a.path.cmp(&b.path)));
        if self.entries.iter().any(|entry| entry.unmerged) {
            self.entries.sort_by_key(|entry| !entry.unmerged);
        }
        let mut digest = Sha256::new();
        hash_piece(&mut digest, self.revision.as_bytes());
        hash_piece(&mut digest, comparison.name.as_bytes());
        hash_piece(&mut digest, comparison.oid.as_bytes());
        for entry in &self.entries {
            hash_piece(&mut digest, entry.path.as_os_str().as_bytes());
            hash_piece(&mut digest, entry.status.as_bytes());
            hash_piece(&mut digest, entry.worktree_mode.unwrap_or("").as_bytes());
            if let Some(blob) = &entry.index {
                hash_piece(&mut digest, blob.mode.as_bytes());
                hash_piece(&mut digest, &blob.oid);
            }
            digest.update([u8::from(entry.untracked), u8::from(entry.redacted_source)]);
            entry.kind.hash(&mut digest);
            if let Some(source) = &entry.source {
                hash_piece(&mut digest, source.path.as_os_str().as_bytes());
                source.kind.hash(&mut digest);
            }
        }
        self.revision = URL_SAFE_NO_PAD.encode(digest.finalize());
        self.comparison = Some(comparison);
        Ok(())
    }

    fn comparison_stats(&self, entry: &Entry, git: Git) -> Result<LineStats> {
        if entry.redacted_source || entry.unavailable(DiffSide::Compare).is_some() {
            return Err(Failure::Git);
        }
        let Some(before) = entry.index.as_ref() else {
            return self.scope.untracked_stats(entry, git);
        };
        let before = read_blob(
            git,
            &mut self.repo.root_command(),
            &before.oid,
            UNTRACKED_STAT_LIMIT,
        )?;
        let after = self.scope.contents(entry, UNTRACKED_STAT_LIMIT)?;
        if before.capped || after.as_ref().is_some_and(|file| file.capped) {
            return Err(Failure::Git);
        }
        if before.text().is_none() || after.as_ref().is_some_and(|file| file.text().is_none()) {
            return Ok(LineStats::Binary);
        }
        let scratch = Scratch::new(SCRATCH_PREFIX)?;
        scratch.file("before")?.write_all(&before.bytes)?;
        let after_path = if let Some(after) = after {
            scratch.file("after")?.write_all(&after.bytes)?;
            "after"
        } else {
            "/dev/null"
        };
        let output = git.run(
            git.command(&scratch.0)
                .env("GIT_DIR", scratch.0.join("no-git"))
                .args([
                    "diff",
                    "--no-index",
                    "--numstat",
                    "-z",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--",
                    "before",
                    after_path,
                ]),
            PROBE_LIMIT,
        )?;
        if output.data.capped || !matches!(output.code(), Some(0 | 1)) {
            return Err(Failure::Git);
        }
        let stats = parse_numstats(&output.data.bytes)?;
        Ok(stats
            .values()
            .next()
            .and_then(|row| row.as_ref())
            .map_or(LineStats::Text(0, 0), |row| row.stats))
    }

    fn row(&self, entry: &Entry, stats: SideStats) -> FileRow {
        let (additions, deletions) = LineStats::counts(stats.worktree);
        let (staged_additions, staged_deletions) = LineStats::counts(stats.staged);
        FileRow {
            id: file_id(self.revision.as_bytes(), &entry.path),
            path: entry.display.clone(),
            old_path: entry
                .source
                .as_ref()
                .map(|source| source.path.to_string_lossy().into_owned()),
            status: entry.status,
            staged_status: entry.status(DiffSide::Staged),
            worktree_status: entry.status(DiffSide::Worktree),
            additions,
            deletions,
            staged_additions,
            staged_deletions,
            binary: matches!(stats.worktree, Some(LineStats::Binary))
                || matches!(stats.staged, Some(LineStats::Binary)),
            untracked: entry.untracked,
            unmerged: entry.unmerged,
            size: None,
        }
    }

    fn respond(&self, detail: Option<DetailRequest>) -> Result<Response> {
        match detail {
            Some(request) => Ok(self.detail(request)?.into_response()),
            None => Ok(Json(self.list(true).0).into_response()),
        }
    }

    fn list(&self, include_directories: bool) -> (ListReply, Vec<(&Entry, SideStats)>) {
        let scope = self.scope.info();
        let conflict_count = self
            .entries
            .iter()
            .take_while(|entry| entry.unmerged)
            .count();
        let staged_files = self
            .entries
            .iter()
            .filter(|entry| entry.staged_status.is_some())
            .count();
        let worktree_files = self
            .entries
            .iter()
            .filter(|entry| entry.worktree_status.is_some())
            .count();
        let mut list = ListReply {
            source: if self.scope.navigation.is_some() {
                "git"
            } else {
                "working_tree"
            },
            root_label: scope.label.clone(),
            scope,
            git_available: true,
            revision: self.revision.clone(),
            compare: self.comparison.clone(),
            files: Vec::new(),
            staged_files,
            worktree_files,
            conflict_count: (conflict_count > 0).then_some(conflict_count),
            truncated: true,
            reason: Some(LIST_TRUNCATED),
            navigation: NavigationReply::empty(self.scope),
        };
        // Stats are optional; reserve a margin to return the inventory if Git times out.
        let git = Git {
            deadline: self.repo.git.deadline - SCAN_RESPONSE_MARGIN,
        };
        let scan =
            include_directories.then(|| DirectoryScan::read(self.scope, git.deadline, false));
        // A bounded page must still show every non-empty side: hundreds of
        // staged files must not hide the only unstaged entry.
        let mut guaranteed = FastSet::default();
        if self.comparison.is_none() {
            for index in [
                self.entries.iter().position(|entry| entry.unmerged),
                self.entries
                    .iter()
                    .position(|entry| entry.staged_status.is_some()),
                self.entries
                    .iter()
                    .position(|entry| entry.worktree_status.is_some()),
            ]
            .into_iter()
            .flatten()
            {
                guaranteed.insert(index);
            }
        }
        let mut page: Vec<usize> = guaranteed.iter().copied().collect();
        page.sort_unstable();
        for index in 0..self.entries.len() {
            if page.len() >= FILE_LIMIT {
                break;
            }
            if !guaranteed.contains(&index) {
                page.push(index);
            }
        }
        let candidates: Vec<&Entry> = page.iter().map(|&index| &self.entries[index]).collect();
        let sides: &[DiffSide] = if self.comparison.is_some() {
            &[DiffSide::Compare]
        } else {
            &[DiffSide::Staged, DiffSide::Worktree]
        };
        let blobs = self
            .repo
            .available_blobs(
                git,
                candidates.iter().copied().flat_map(|entry| {
                    sides
                        .iter()
                        .copied()
                        .filter(|side| entry.numstat_eligible(*side))
                        .flat_map(|side| entry.blobs(side).map(|blob| blob.oid.as_slice()))
                }),
            )
            .unwrap_or_default();
        let stats_for = |side| {
            self.repo
                .numstats(
                    git,
                    self.scope,
                    &candidates,
                    side,
                    &blobs,
                    self.comparison.as_ref(),
                )
                .unwrap_or_default()
        };
        let staged = if self.comparison.is_some() {
            FastMap::default()
        } else {
            stats_for(DiffSide::Staged)
        };
        let worktree = stats_for(if self.comparison.is_some() {
            DiffSide::Compare
        } else {
            DiffSide::Worktree
        });
        let side_stats = |entry: &Entry| SideStats {
            staged: staged.get(entry.path.as_path()).copied(),
            worktree: if self.comparison.is_some() {
                worktree
                    .get(entry.path.as_path())
                    .copied()
                    .or_else(|| self.comparison_stats(entry, git).ok())
            } else if entry.untracked && entry.unavailable(DiffSide::Worktree).is_none() {
                // An untracked file is a diff from /dev/null, not an index entry.
                self.scope.untracked_stats(entry, git).ok()
            } else {
                worktree.get(entry.path.as_path()).copied()
            },
        };
        let mut size = wire_size(&list);
        let mut rows: Vec<(usize, &Entry, SideStats, FileRow)> = Vec::new();
        // Guaranteed rows come first so the byte budget cannot drop them.
        let mut order: Vec<usize> = guaranteed.iter().copied().collect();
        order.sort_unstable();
        order.extend(
            page.iter()
                .copied()
                .filter(|index| !guaranteed.contains(index)),
        );
        for index in order {
            if rows.len() == FILE_LIMIT {
                break;
            }
            let entry = &self.entries[index];
            let stats = side_stats(entry);
            let row = self.row(entry, stats);
            let row_size = wire_size(&row) + usize::from(!rows.is_empty());
            if size + row_size > LIST_LIMIT {
                break;
            }
            size += row_size;
            rows.push((index, entry, stats, row));
        }
        rows.sort_by_key(|(index, ..)| *index);
        let mut entries = Vec::with_capacity(rows.len());
        for (_, entry, stats, row) in rows {
            entries.push((entry, stats));
            list.files.push(row);
        }
        list.truncated = entries.len() < self.entries.len();
        list.reason = list.truncated.then_some(LIST_TRUNCATED);
        if let Some(scan) = scan {
            list.navigation.populate(scan.directories, scan.incomplete);
        }
        (list, entries)
    }

    fn require_revision(&self, revision: Option<&str>) -> Result<()> {
        if revision != Some(self.revision.as_str()) {
            return Err(Failure::Stale);
        }
        Ok(())
    }

    fn verify_index_targets(&self, paths: &FastMap<PathBuf, Kind>) -> Result<()> {
        // Git will evict index entries involved in a file/directory conflict,
        // even with exact pathspecs. Check the pinned index, including parents
        // above a nested session cwd, for implicit changes to unselected paths.
        let ancestors: FastSet<_> = paths
            .keys()
            .flat_map(|path| path.ancestors().skip(1))
            .collect();
        let prefixes: FastSet<_> = paths.keys().filter_map(|path| path.iter().next()).collect();
        let tracked = self.repo.git.run(
            self.repo
                .root_command()
                .args(["ls-files", "--cached", "-z", "--"])
                .args(prefixes),
            STATUS_LIMIT,
        )?;
        if tracked.data.capped {
            return Err(Failure::InventoryLimit);
        }
        if tracked.code() != Some(0) {
            return Err(Failure::Git);
        }
        for record in tracked.data.bytes.split_inclusive(|byte| *byte == 0) {
            let path = Path::new(OsStr::from_bytes(
                record.strip_suffix(b"\0").ok_or(Failure::Git)?,
            ));
            if !paths.contains_key(path)
                && (ancestors.contains(path)
                    || path
                        .ancestors()
                        .skip(1)
                        .any(|parent| paths.contains_key(parent)))
            {
                return Err(Failure::ChangesPathConflict);
            }
        }
        Ok(())
    }

    fn detail(&self, request: DetailRequest) -> Result<Json<DetailReply>> {
        self.require_revision(request.revision.as_deref())?;
        let (list, entries) = self.list(false);
        let Some((row, (entry, stats))) = list
            .files
            .into_iter()
            .zip(entries)
            .find(|(row, _)| row.id == request.file_id)
        else {
            return Err(Failure::File);
        };
        let side = match request.side? {
            _ if self.comparison.is_some() => DiffSide::Compare,
            Some(side) if entry.unmerged || entry.status(side).is_some() => side,
            Some(_) => return Err(Failure::DiffSideUnavailable),
            None if entry.worktree_status.is_none() && entry.staged_status.is_some() => {
                DiffSide::Staged
            }
            None => DiffSide::Worktree,
        };
        let mut reply = DetailReply {
            revision: self.revision.clone(),
            file_id: row.id,
            path: row.path,
            status: row.status,
            side,
            compare: self.comparison.clone(),
            format: "none",
            diff: String::new(),
            truncated: false,
            reason: None,
        };
        let untracked = side != DiffSide::Staged && entry.untracked && entry.before(side).is_none();
        if entry.unmerged {
            reply.reason = Some("file has unresolved merge conflicts");
        } else if entry.status(side).is_none() {
            reply.reason = Some("no content changes");
        } else if let Some(reason) = entry.unavailable(side) {
            reply.reason = Some(reason);
        } else if !untracked && matches!(stats.get(side), Some(LineStats::Binary)) {
            reply.reason = Some("binary");
        } else {
            let read_blob = |file: Option<&FileBlob>| {
                file.map(|file| self.repo.blob(&file.oid, DIFF_INPUT_LIMIT))
                    .transpose()
            };
            let before_file = entry.before(side);
            let before = read_blob(before_file)?;
            let (after, after_mode) = match side {
                DiffSide::Staged => (
                    read_blob(entry.index.as_ref())?,
                    entry.index.as_ref().map(|file| file.mode),
                ),
                DiffSide::Worktree | DiffSide::Compare => (
                    self.scope.contents(entry, DIFF_INPUT_LIMIT)?,
                    entry.worktree_mode,
                ),
            };
            let inputs = || before.iter().chain(&after);
            if inputs().any(|file| file.text().is_none()) {
                reply.reason = Some("binary");
            } else if inputs().any(|file| file.capped) {
                reply.truncated = true;
                reply.reason = Some("file exceeds diff input limit");
            } else if untracked {
                let after = after.ok_or(Failure::Stale)?;
                let text = after.text().ok_or(Failure::Git)?;
                let mut patch = patch_header(entry, side, false, true);
                let lines = text.lines().count();
                if lines > 0 {
                    patch.push_str(&format!("@@ -0,0 +1,{lines} @@\n"));
                    for line in text.split_inclusive('\n').take(DIFF_LINES) {
                        patch.push('+');
                        patch.push_str(line);
                    }
                    if !text.ends_with('\n') {
                        patch.push_str("\n\\ No newline at end of file\n");
                    }
                }
                reply.set_patch(&patch, false);
            } else {
                let before = before.as_ref().map(|b| b.bytes.as_slice());
                let after = after.as_ref().map(|b| b.bytes.as_slice());
                let modes = before_file
                    .map(|file| file.mode)
                    .zip(after_mode)
                    .filter(|(old, new)| old != new);
                if before != after || entry.rename_source(side).is_some() || modes.is_some() {
                    let mut patch = patch_header(entry, side, before.is_some(), after.is_some());
                    if let Some((old, new)) = modes {
                        patch.push_str(&format!("old mode {old}\nnew mode {new}\n"));
                    }
                    let mut clipped = false;
                    if before != after {
                        let input = self.repo.hunks(before, after)?;
                        clipped = input.capped;
                        if let Some(hunks) = hunk_text(&input)? {
                            patch.push_str(hunks);
                        }
                    }
                    reply.set_patch(&patch, clipped);
                } else {
                    reply.reason = Some("no content changes");
                }
            }
        }
        Ok(Json(reply))
    }
}

#[derive(Clone, Copy)]
enum LineStats {
    Text(usize, usize),
    Binary,
}

impl LineStats {
    fn counts(stats: Option<Self>) -> (Option<usize>, Option<usize>) {
        match stats {
            Some(Self::Text(additions, deletions)) => (Some(additions), Some(deletions)),
            _ => (None, None),
        }
    }
}

#[derive(Clone, Copy)]
struct SideStats {
    staged: Option<LineStats>,
    worktree: Option<LineStats>,
}

impl SideStats {
    fn get(self, side: DiffSide) -> Option<LineStats> {
        match side {
            DiffSide::Staged => self.staged,
            DiffSide::Worktree | DiffSide::Compare => self.worktree,
        }
    }
}

#[derive(Clone, Copy)]
struct Numstat<'a> {
    old_path: Option<&'a [u8]>,
    stats: LineStats,
}

impl Numstat<'_> {
    fn line_stats(self) -> Option<LineStats> {
        if self.old_path.is_some() && matches!(self.stats, LineStats::Text(0, 0)) {
            None
        } else {
            Some(self.stats)
        }
    }

    fn text_counts(self) -> Option<(usize, usize)> {
        if let LineStats::Text(additions, deletions) = self.line_stats()? {
            Some((additions, deletions))
        } else {
            None
        }
    }
}

fn parse_numstats(bytes: &[u8]) -> Result<FastMap<&[u8], Option<Numstat<'_>>>> {
    let mut records = bytes
        .split_inclusive(|byte| *byte == 0)
        .map(|record| record.strip_suffix(b"\0").ok_or(Failure::Git));
    let mut rows = FastMap::default();
    while let Some(record) = records.next() {
        let mut fields = record?.splitn(3, |byte| *byte == b'\t');
        let (Some(added), Some(deleted), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            return Err(Failure::Git);
        };
        let stats = match (added, deleted) {
            (b"-", b"-") => LineStats::Binary,
            (added, deleted) => LineStats::Text(
                as_git_str(added)?.parse().map_err(|_| Failure::Git)?,
                as_git_str(deleted)?.parse().map_err(|_| Failure::Git)?,
            ),
        };
        // With -z the empty path is a marker; the next two fields are raw paths.
        let (old_path, path) = if path.is_empty() {
            let mut next_path = || {
                records
                    .next()
                    .transpose()?
                    .filter(|path| !path.is_empty())
                    .ok_or(Failure::Git)
            };
            (Some(next_path()?), next_path()?)
        } else {
            (None, path)
        };
        // Multiple records for one destination are ambiguous.
        rows.entry(path)
            .and_modify(|row| *row = None)
            .or_insert(Some(Numstat { old_path, stats }));
    }
    Ok(rows)
}

fn untracked_line_stats(mut file: File, stamp: Stamp, git: Git) -> Result<LineStats> {
    if stamp.0[2] > UNTRACKED_STAT_LIMIT as u64 {
        return Ok(LineStats::Binary);
    }
    let mut buffer = [0; 8192];
    let mut pending = 0;
    let mut bytes = 0;
    let mut lines = 0;
    let mut last = b'\n';
    let stats = loop {
        git.remaining()?;
        let room = (UNTRACKED_STAT_LIMIT + 1 - bytes).min(buffer.len() - pending);
        let read = match file.read(&mut buffer[pending..pending + room]) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if read == 0 {
            break if pending == 0 {
                LineStats::Text(lines + usize::from(last != b'\n'), 0)
            } else {
                LineStats::Binary
            };
        }
        bytes += read;
        let len = pending + read;
        let chunk = &buffer[pending..len];
        if bytes > UNTRACKED_STAT_LIMIT || chunk.contains(&0) {
            break LineStats::Binary;
        }
        lines += chunk.iter().filter(|&&byte| byte == b'\n').count();
        last = buffer[len - 1];
        pending = match std::str::from_utf8(&buffer[..len]) {
            Ok(_) => 0,
            Err(error) if error.error_len().is_none() => {
                // An incomplete UTF-8 sequence may continue in the next chunk.
                let tail = error.valid_up_to();
                buffer.copy_within(tail..len, 0);
                len - tail
            }
            Err(_) => break LineStats::Binary,
        };
    };
    if Stamp::from(&file.metadata()?) != stamp {
        return Err(Failure::Stale);
    }
    Ok(stats)
}

fn is_git_revision(revision: &str) -> bool {
    base64::encoded_len(32, false) == Some(revision.len())
        && URL_SAFE_NO_PAD.decode(revision).is_ok()
}

fn file_id(scope_key: &[u8], path: &Path) -> String {
    let mut hash = Sha256::new();
    hash_piece(&mut hash, scope_key);
    hash_piece(&mut hash, path.as_os_str().as_bytes());
    URL_SAFE_NO_PAD.encode(hash.finalize())
}

fn hash_piece(hash: &mut Sha256, piece: &[u8]) {
    hash.update((piece.len() as u64).to_le_bytes());
    hash.update(piece);
}

fn wire_size(value: &impl Serialize) -> usize {
    serde_json::to_vec(value)
        .expect("changes wire fields always serialize")
        .len()
}

fn complete_lines(text: &str, capped: bool) -> &str {
    if capped {
        &text[..text.rfind('\n').map_or(0, |i| i + 1)]
    } else {
        text
    }
}

fn hunk_text(input: &Bounded) -> Result<Option<&str>> {
    let text = complete_lines(input.text().ok_or(Failure::Git)?, input.capped);
    Ok(text
        .split_inclusive('\n')
        .scan(0, |offset, line| {
            let start = *offset;
            *offset += line.len();
            Some((start, line))
        })
        .find_map(|(start, line)| line.starts_with("@@ ").then(|| &text[start..])))
}

fn quote_path(prefix: &str, path: &Path) -> String {
    let bytes = path.as_os_str().as_bytes();
    if bytes
        .iter()
        .all(|b| matches!(*b, b' '..=b'~') && !matches!(*b, b'"' | b'\\'))
    {
        return format!("{prefix}{}", path.display());
    }
    let mut quoted = format!("\"{prefix}");
    for byte in bytes {
        match *byte {
            b'"' | b'\\' => {
                quoted.push('\\');
                quoted.push(*byte as char);
            }
            b' '..=b'~' => quoted.push(*byte as char),
            _ => quoted.push_str(&format!("\\{byte:03o}")),
        }
    }
    quoted.push('"');
    quoted
}

fn patch_preamble(path: &Path, old_path: Option<&Path>) -> (String, String, String) {
    let a = quote_path("a/", old_path.unwrap_or(path));
    let b = quote_path("b/", path);
    let mut patch = format!("diff --git {a} {b}\n");
    if let Some(old_path) = old_path {
        patch.push_str(&format!(
            "rename from {}\nrename to {}\n",
            quote_path("", old_path),
            quote_path("", path)
        ));
    }
    (patch, a, b)
}

fn append_file_headers(patch: &mut String, old: Option<&str>, new: Option<&str>) {
    let old = old.unwrap_or("/dev/null");
    let new = new.unwrap_or("/dev/null");
    patch.push_str(&format!("--- {old}\n+++ {new}\n"));
}

fn patch_header(entry: &Entry, side: DiffSide, before: bool, after: bool) -> String {
    let (mut patch, a, b) = patch_preamble(&entry.path, entry.rename_source(side));
    append_file_headers(
        &mut patch,
        before.then_some(a.as_str()),
        after.then_some(b.as_str()),
    );
    patch
}

impl DetailReply {
    fn set_patch(&mut self, patch: &str, clipped: bool) {
        self.format = "unified";
        self.truncated = true;
        self.reason = Some(DIFF_TRUNCATED);
        let mut size = wire_size(self);
        let mut truncated = clipped;
        for (index, line) in patch.split_inclusive('\n').enumerate() {
            size += wire_size(&line) - 2;
            if index >= DIFF_LINES || size > DETAIL_LIMIT {
                truncated = true;
                break;
            }
            self.diff.push_str(line);
        }
        self.truncated = truncated;
        self.reason = truncated.then_some(DIFF_TRUNCATED);
    }
}

#[cfg(test)]
#[path = "changes_tests.rs"]
mod tests;
