//! Bounded model discovery is invoked only when a consumer requests a catalog.

use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use rust_tools::commonw::{FastMap, FastSet};

use super::{BackendId, registry::lock_unpoisoned};

pub(super) const CACHE_TTL: Duration = Duration::from_secs(60);
pub(super) const FAILURE_CACHE_TTL: Duration = Duration::from_millis(500);

#[derive(Default)]
struct Source {
    names: Vec<String>,
    refreshed_at: Option<Instant>,
    last_attempt_failed: bool,
    refreshing: bool,
}

#[derive(Default)]
pub(super) struct ModelCache {
    sources: FastMap<String, Source>,
}

impl ModelCache {
    pub(super) fn needs_refresh(&self, binary: &str, now: Instant) -> bool {
        let Some(source) = self.sources.get(binary) else {
            return true;
        };
        !source.refreshing
            && source.refreshed_at.is_none_or(|at| {
                let ttl = if source.last_attempt_failed {
                    FAILURE_CACHE_TTL
                } else {
                    CACHE_TTL
                };
                now.saturating_duration_since(at) >= ttl
            })
    }

    pub(super) fn apply_refresh(
        &mut self,
        binary: &str,
        now: Instant,
        names: Vec<String>,
    ) -> Vec<String> {
        let source = self.sources.entry(binary.to_owned()).or_default();
        source.last_attempt_failed = names.is_empty();
        if !source.last_attempt_failed {
            source.names = names;
        }
        source.refreshed_at = Some(now);
        source.refreshing = false;
        source.names.clone()
    }

    fn names(&self, binary: &str) -> Vec<String> {
        self.sources
            .get(binary)
            .map(|source| source.names.clone())
            .unwrap_or_default()
    }

    #[cfg(test)]
    pub(super) fn get_or_refresh(
        &mut self,
        binary: &str,
        now: Instant,
        discover: impl FnOnce() -> Vec<String>,
    ) -> Vec<String> {
        if self.needs_refresh(binary, now) {
            return self.apply_refresh(binary, now, discover());
        }
        self.names(binary)
    }
}

static CACHES: LazyLock<Mutex<FastMap<BackendId, ModelCache>>> =
    LazyLock::new(|| Mutex::new(FastMap::default()));

pub(super) fn cached_model_names(
    backend: BackendId,
    binary: &str,
    discover: impl FnOnce() -> Vec<String>,
) -> Vec<String> {
    {
        let mut caches = lock_unpoisoned(&CACHES);
        let cache = caches.entry(backend).or_default();
        if !cache.needs_refresh(binary, Instant::now()) {
            return cache.names(binary);
        }
        cache
            .sources
            .entry(binary.to_owned())
            .or_default()
            .refreshing = true;
    }
    let names = discover();
    lock_unpoisoned(&CACHES)
        .entry(backend)
        .or_default()
        .apply_refresh(binary, Instant::now(), names)
}

/// Preserve the order and spelling printed by the backend. Shell completion
/// receives one selector per line, so only single model identifiers are usable.
pub(super) fn filter_model_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut seen = FastSet::default();
    names
        .into_iter()
        .map(str::trim)
        .filter(|name| {
            name.as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_.:/".contains(&byte))
                && seen.insert(*name)
        })
        .map(str::to_owned)
        .collect()
}
