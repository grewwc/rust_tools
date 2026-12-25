//! Public liveness/UI (`GET /healthz`, `GET /app`) and runtime info
//! (`GET /info`).

use super::*;
use crate::ai::tools::task_tools::{backend_model_names, backends::backend_registry};
use axum::response::Redirect;
use sha2::{Digest, Sha256};

pub(crate) async fn healthz() -> Json<Healthz> {
    Json(Healthz {
        ok: true,
        version: env!("CARGO_PKG_VERSION").to_string(),
    })
}
/// Android shell version published by the download route. `versionName` in
/// `android/a-serve/app/build.gradle` is its build-side twin; a test keeps the
/// two equal so bumping one cannot leave the download advertising the other.
pub(crate) const ANDROID_APK_VERSION: &str = "1.16.9";

/// Download filename derived from [`ANDROID_APK_VERSION`]. The route, the
/// `Content-Disposition` header, and the page's download link all use it.
pub(crate) fn android_apk_filename() -> String {
    format!("a-serve-v{ANDROID_APK_VERSION}.apk")
}

/// Page body with `__ASERVE_PAGE_ID__` stamped to a short hash of the source
/// bytes and `__ASERVE_APK_FILENAME__` stamped to the current download name.
/// The page displays the id, so a screenshot identifies which page build a
/// phone actually runs.
fn stamp_page(raw: &str) -> String {
    let digest = Sha256::digest(raw.as_bytes());
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    raw.replace("__ASERVE_PAGE_ID__", &hex[..8])
        .replace("__ASERVE_APK_FILENAME__", &android_apk_filename())
}

/// Identity of the bytes a stamped page was built from: the resolved page
/// path with the file's modification time and length. An edit changes at least
/// one of the two, so the next request re-reads and re-stamps the page.
#[derive(Debug, PartialEq, Eq)]
struct PageKey {
    path: std::path::PathBuf,
    modified: Option<std::time::SystemTime>,
    len: Option<u64>,
}

impl PageKey {
    fn of(path: std::path::PathBuf) -> Self {
        let meta = std::fs::metadata(&path).ok();
        Self {
            path,
            modified: meta.as_ref().and_then(|meta| meta.modified().ok()),
            len: meta.as_ref().map(|meta| meta.len()),
        }
    }
}

/// Stamped page bytes plus the derived representation used on the wire. The
/// gzip copy is built once per page change so weak-link reloads neither
/// download the uncompressed page nor recompress it on every request.
#[derive(Clone)]
struct ServedPage {
    html: std::sync::Arc<str>,
    gzip: axum::body::Bytes,
    etag: std::sync::Arc<str>,
}

impl ServedPage {
    fn new(html: std::sync::Arc<str>) -> Self {
        let digest = Sha256::digest(html.as_bytes());
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        let etag: std::sync::Arc<str> = format!("W/\"{}\"", &hex[..16]).into();
        let mut encoder =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, html.as_bytes())
            .expect("gzip into an in-memory buffer cannot fail");
        let gzip = axum::body::Bytes::from(
            encoder.finish().expect("finish in-memory gzip"),
        );
        Self { html, gzip, etag }
    }
}

/// The latest stamped page. The daemon serves one page, so a single slot keyed
/// by [`PageKey`] covers it. The lock guards only the key comparison and the
/// slot swap, never file I/O.
#[derive(Default)]
struct StampedPageCache(std::sync::Mutex<Option<(PageKey, ServedPage)>>);

impl StampedPageCache {
    fn get(&self, key: &PageKey) -> Option<ServedPage> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .filter(|(cached, _)| cached == key)
            .map(|(_, page)| page.clone())
    }

    fn store(&self, key: PageKey, page: ServedPage) {
        *self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some((key, page));
    }
}

static STAMPED_PAGE: StampedPageCache = StampedPageCache(std::sync::Mutex::new(None));

/// Stamped embedded copy. It is a compile-time constant, so an installed binary
/// next to no sources stamps it once per process.
static EMBEDDED_PAGE: std::sync::LazyLock<ServedPage> =
    std::sync::LazyLock::new(|| ServedPage::new(stamp_page(include_str!("app.html")).into()));

/// Page path to serve: `A_SERVE_APP_HTML` points the lookup at another file.
fn page_path() -> std::path::PathBuf {
    std::env::var_os("A_SERVE_APP_HTML")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/bin/ai/serve/app.html"
            ))
            .to_path_buf()
        })
}

/// Stamped page for `path`: the checkout's own `app.html` when it is readable,
/// so a front-end edit shows up on the next page load without rebuilding the
/// binary, and the embedded copy otherwise (an installed binary next to no
/// sources). The file is stat'ed on every request and re-read only when its
/// modification time or length changed, which is why the stamped page id
/// still tracks the served bytes.
fn stamped_page(cache: &StampedPageCache, path: &std::path::Path) -> ServedPage {
    let key = PageKey::of(path.to_path_buf());
    if let Some(page) = cache.get(&key) {
        return page;
    }
    match std::fs::read_to_string(path) {
        Ok(raw) => {
            let page = ServedPage::new(stamp_page(&raw).into());
            cache.store(key, page.clone());
            page
        }
        // Not cached: making an unreadable file readable (a permission fix)
        // does not change its modification time, and the next request must
        // serve it.
        Err(_) => EMBEDDED_PAGE.clone(),
    }
}

/// Mobile web client (`GET /app`, public like `/healthz`): a single-file chat
/// UI served from the checkout's `app.html` when present and from the
/// `include_str!` copy otherwise, available both in a browser and as an
/// installed PWA. The page itself carries no session data; the bearer token
/// lives in the phone's `localStorage` and every API call reuses the existing
/// authed routes.
///
/// Reloads revalidate through the page's ETag instead of downloading the whole
/// body: `no-cache` lets a browser keep the bytes but requires a conditional
/// request, and an unchanged page answers 304. A page edit changes the ETag at
/// once, so phones never keep a stale copy after an upgrade. The gzip copy is
/// cached with the page and handed to clients that accept it.
pub(crate) async fn serve_app(headers: HeaderMap) -> Response {
    let page = stamped_page(&STAMPED_PAGE, &page_path());
    let mut response = if if_none_match(&headers, &page.etag) {
        StatusCode::NOT_MODIFIED.into_response()
    } else if super::compression::accepts_gzip(&headers) {
        let mut response = Response::new(axum::body::Body::from(page.gzip.clone()));
        response.headers_mut().insert(
            axum::http::header::CONTENT_ENCODING,
            HeaderValue::from_static("gzip"),
        );
        response
    } else {
        Response::new(axum::body::Body::from(page.html.to_string()))
    };
    let headers = response.headers_mut();
    headers.insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    headers.insert(
        axum::http::header::ETAG,
        HeaderValue::from_str(&page.etag).expect("hex etag is a valid header"),
    );
    headers.insert(
        axum::http::header::VARY,
        HeaderValue::from_static("Accept-Encoding"),
    );
    response
}

fn opaque_etag(value: &str) -> &str {
    let value = value.trim();
    value.strip_prefix("W/").unwrap_or(value)
}

fn if_none_match(headers: &HeaderMap, etag: &str) -> bool {
    let target = opaque_etag(etag);
    headers
        .get_all(axum::http::header::IF_NONE_MATCH)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .any(|candidate| {
            let candidate = candidate.trim();
            // RFC 9110 weak comparison: W/"x" and "x" name the same tag.
            candidate == "*" || opaque_etag(candidate) == target
        })
}

/// Redirect API requests made by an already-open client that retained `/app`
/// as its server base. A temporary redirect preserves the method and body, so
/// stale POST/SSE callers recover as well as the initial health check.
pub(crate) async fn redirect_legacy_app_api(uri: axum::http::Uri) -> Redirect {
    let suffix = uri.path().strip_prefix("/app/").unwrap_or_default();
    let mut target = format!("/{}", suffix.trim_start_matches('/'));
    if let Some(query) = uri.query() {
        target.push('?');
        target.push_str(query);
    }
    Redirect::temporary(&target)
}

const APP_MANIFEST: &str = r##"{
  "id": "/app",
  "name": "a serve",
  "short_name": "a",
  "description": "Mobile client for a serve",
  "start_url": "/app",
  "scope": "/",
  "display": "standalone",
  "background_color": "#0d1117",
  "theme_color": "#0d1117",
  "launch_handler": { "client_mode": "navigate-existing" },
  "icons": [
    { "src": "/app-icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any" },
    { "src": "/app-icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any" },
    { "src": "/app-icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable" }
  ]
}"##;

const APP_ICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><rect width="512" height="512" rx="112" fill="#0d1117"/><circle cx="256" cy="256" r="160" fill="#2f81f7"/><text x="256" y="270" fill="white" font-family="-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif" font-size="300" font-weight="700" text-anchor="middle" dominant-baseline="central">a</text></svg>"##;

const APP_SERVICE_WORKER: &str = r##"self.addEventListener("install", (event) => {
  event.waitUntil(self.skipWaiting());
});
self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});
self.addEventListener("fetch", (event) => {
  if (event.request.method === "GET") event.respondWith(fetch(event.request));
});
"##;

const APP_ANDROID_APK: &[u8] = include_bytes!("../../../../android/a-serve/dist/a-serve.apk");

/// Public manifest: browsers cannot attach the API bearer token while
/// installing a web app, and this static identity contains no session data.
pub(crate) async fn serve_app_manifest() -> Response {
    public_app_asset(
        APP_MANIFEST,
        "application/manifest+json; charset=utf-8",
        "no-cache",
    )
}

/// Public SVG app icon.
pub(crate) async fn serve_app_icon() -> Response {
    public_app_asset(APP_ICON_SVG, "image/svg+xml", "public, max-age=86400")
}

pub(crate) async fn serve_app_icon_192() -> Response {
    public_app_png_icon(192)
}

pub(crate) async fn serve_app_icon_512() -> Response {
    public_app_png_icon(512)
}

fn public_app_png_icon(size: u32) -> Response {
    let mut image = image::RgbaImage::from_pixel(size, size, image::Rgba([13, 17, 23, 255]));
    let scale = size as f32;
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        let px = x as f32 + 0.5;
        let py = y as f32 + 0.5;
        let circle =
            (px - scale * 0.5).powi(2) + (py - scale * 0.5).powi(2) <= (scale * 0.36).powi(2);
        if circle {
            *pixel = image::Rgba([47, 129, 247, 255]);
        }
        let outer = ((px - scale * 0.46) / (scale * 0.14)).powi(2)
            + ((py - scale * 0.55) / (scale * 0.13)).powi(2)
            <= 1.0;
        let inner = ((px - scale * 0.46) / (scale * 0.075)).powi(2)
            + ((py - scale * 0.55) / (scale * 0.065)).powi(2)
            <= 1.0;
        let stem =
            px >= scale * 0.55 && px <= scale * 0.62 && py >= scale * 0.40 && py <= scale * 0.68;
        if (outer && !inner) || stem {
            *pixel = image::Rgba([255, 255, 255, 255]);
        }
    }
    let mut body = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(image)
        .write_to(&mut body, image::ImageFormat::Png)
        .expect("encoding the built-in PWA icon cannot fail");
    let mut response = body.into_inner().into_response();
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("image/png"),
    );
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    response
}

/// Network-only worker: it establishes installability without persisting
/// authenticated API responses, conversation data, or a stale application shell.
pub(crate) async fn serve_app_service_worker() -> Response {
    let mut response = public_app_asset(
        APP_SERVICE_WORKER,
        "application/javascript; charset=utf-8",
        "no-cache",
    );
    response.headers_mut().insert(
        axum::http::header::HeaderName::from_static("service-worker-allowed"),
        HeaderValue::from_static("/"),
    );
    response
}

/// Public Android shell download. The small APK is compiled into the server so
/// an installed `a` binary does not depend on the source tree at runtime.
pub(crate) async fn serve_android_apk() -> Response {
    let mut response = Response::new(axum::body::Body::from(APP_ANDROID_APK));
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/vnd.android.package-archive"),
    );
    response.headers_mut().insert(
        axum::http::header::CONTENT_DISPOSITION,
        apk_content_disposition(),
    );
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("no-store"),
    );
    response.headers_mut().insert(
        axum::http::header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    response
}

/// `Content-Disposition` naming the served package. Built once from the shared
/// filename so the header cannot drift from the route or the page link.
fn apk_content_disposition() -> HeaderValue {
    static VALUE: std::sync::LazyLock<HeaderValue> = std::sync::LazyLock::new(|| {
        HeaderValue::from_str(&format!(
            "attachment; filename=\"{}\"",
            android_apk_filename()
        ))
        .expect("apk filename is header-safe")
    });
    VALUE.clone()
}

fn public_app_asset(
    body: &'static str,
    content_type: &'static str,
    cache: &'static str,
) -> Response {
    let mut response = body.into_response();
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static(content_type),
    );
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static(cache),
    );
    response.headers_mut().insert(
        axum::http::header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    response
}
// Note: /healthz is intentionally public (liveness only, no session data).
// All session/skill/agent routes enforce check_auth.

/// A selectable model registry entry for remote clients.
#[derive(Debug, Serialize)]
pub(crate) struct ServerModelOption {
    /// Value to send back as the per-turn override (registry handle).
    id: String,
    /// Human-readable label for the dropdown row.
    label: String,
}
/// Server defaults and selectable options returned by `GET /info`.
/// Session picks are reported by `GET /sessions/{id}/config` and override
/// these defaults when preparing a turn.
#[derive(Debug, Serialize)]
pub(crate) struct ServerInfo {
    model: String,
    model_label: String,
    agent: String,
    reasoning_effort: String,
    version: String,
    models: Vec<ServerModelOption>,
    subagent_backends: Vec<SubagentBackendOption>,
    agents: Vec<String>,
    efforts: Vec<&'static str>,
    reply_reference_version: u8,
    features: ServerFeatures,
}

#[derive(Debug, Serialize)]
pub(super) struct SubagentBackendOption {
    id: &'static str,
    label: &'static str,
    supports_model_pick: bool,
    supports_worker_model: bool,
    supports_proxy: bool,
    model_discovery: bool,
}

pub(super) fn subagent_backend_options() -> Vec<SubagentBackendOption> {
    backend_registry()
        .descriptors()
        .map(|descriptor| SubagentBackendOption {
            id: descriptor.id.as_str(),
            label: descriptor.text.display_name,
            supports_model_pick: descriptor.supports_model_pick,
            supports_worker_model: descriptor.supports_worker_model,
            supports_proxy: descriptor.supports_proxy,
            model_discovery: descriptor.model_discovery.is_some(),
        })
        .collect()
}

#[derive(Debug, Serialize)]
struct ServerFeatures {
    changes: bool,
    changes_commits: bool,
    changes_commit: bool,
    changes_sync: bool,
}

pub(crate) async fn server_info(
    State(state): State<ServeState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    let model = default_turn_model();
    let agent = "build".to_string();
    let reasoning_effort = super::models::default_reasoning_effort(&model)
        .map(|e| e.as_str().to_string())
        .unwrap_or_else(|| "server default".to_string());
    let models = model_names::all()
        .into_iter()
        .map(|def| {
            let id = model_names::model_handle(def);
            let label = models::model_display_label(&id);
            ServerModelOption { id, label }
        })
        .collect();
    // Same switchable set as serve-chat `/agent list` (primary, enabled).
    let agents = agents::get_primary_agents(&agents::load_all_agents())
        .iter()
        .map(|manifest| manifest.name.clone())
        .collect();
    (
        StatusCode::OK,
        Json(ServerInfo {
            model_label: super::models::model_display_label(&model),
            model,
            agent,
            reasoning_effort,
            version: env!("CARGO_PKG_VERSION").to_string(),
            models,
            subagent_backends: subagent_backend_options(),
            agents,
            efforts: SERVE_EFFORT_LEVELS.to_vec(),
            reply_reference_version: 1,
            features: ServerFeatures {
                changes: cfg!(unix),
                changes_commits: cfg!(unix),
                changes_commit: cfg!(unix),
                changes_sync: cfg!(unix),
            },
        }),
    )
        .into_response()
}

/// `GET /subagent-models`: selectable names from the requested backend.
#[derive(Debug, Serialize)]
pub(crate) struct SubagentModels {
    models: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SubagentModelsQuery {
    pub(crate) backend: Option<String>,
}

pub(crate) async fn subagent_models(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Query(query): Query<SubagentModelsQuery>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    let backend = match query.backend.as_deref() {
        None => BackendId::TRAECLI,
        Some(name) => match backend_registry().canonical_id(name) {
            Some(id) => id,
            None => {
                return bad_request(format!("Unknown subagent backend '{name}'.")).into_response();
            }
        },
    };
    // The registry owns discovery and caches each backend's result independently.
    let models = tokio::task::spawn_blocking(move || backend_model_names(backend))
        .await
        .unwrap_or_default();
    (StatusCode::OK, Json(SubagentModels { models })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    // The cache under test is local and its page lives in a private temporary
    // directory, so this needs neither `ENV_LOCK` nor the daemon's cache slot.
    #[test]
    fn stamped_page_cache_reloads_only_a_changed_file() {
        let dir = std::env::temp_dir().join(format!("aserve-page-{}", uuid::Uuid::new_v4()));
        let path = dir.join("app.html");
        std::fs::create_dir_all(&dir).unwrap();
        let cache = StampedPageCache::default();
        let modified =
            std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let write = |text: &str, modified: std::time::SystemTime| {
            std::fs::write(&path, text).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(modified)
                .unwrap();
        };
        let first = "page __ASERVE_PAGE_ID__ one";
        write(first, modified);
        let page = stamped_page(&cache, &path);
        assert_eq!(&*page.html, stamp_page(first).as_str());
        // An unchanged file answers with the same bytes.
        assert_eq!(&*stamped_page(&cache, &path).html, &*page.html);
        // Same length and modification time: the file changed, its key did not.
        write("page __ASERVE_PAGE_ID__ two", modified);
        assert_eq!(&*stamped_page(&cache, &path).html, &*page.html);
        // A changed modification time reloads the file.
        let edited = modified + std::time::Duration::from_secs(1);
        write("page __ASERVE_PAGE_ID__ two", edited);
        assert_eq!(
            &*stamped_page(&cache, &path).html,
            stamp_page("page __ASERVE_PAGE_ID__ two").as_str()
        );
        // A changed length reloads it as well.
        write("page __ASERVE_PAGE_ID__ three", edited);
        assert_eq!(
            &*stamped_page(&cache, &path).html,
            stamp_page("page __ASERVE_PAGE_ID__ three").as_str()
        );
        // A missing file falls back to the embedded copy.
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            &*stamped_page(&cache, &path).html,
            stamp_page(include_str!("app.html")).as_str()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
