// =============================================================================
// StreamFilter - pluggable filter for streaming chunks
// =============================================================================
use std::sync::Arc;

/// A pluggable filter for a single stream chunk: it transforms or drops text.
/// Returning `Some(text)` keeps the chunk (possibly rewritten); `None` drops it.
pub(crate) trait StreamFilter: Send + Sync {
    fn filter(&self, chunk: &str) -> Option<String>;
    fn name(&self) -> &str;
}

/// Pass-through filter: keeps text as-is; used for the default chain and as a test placeholder.
pub(crate) struct PassthroughFilter;
impl StreamFilter for PassthroughFilter {
    fn filter(&self, chunk: &str) -> Option<String> {
        Some(chunk.to_string())
    }
    fn name(&self) -> &str {
        "passthrough"
    }
}

/// Filter chain: applied in registration order; any filter returning None drops the chunk.
#[derive(Clone)]
pub(crate) struct FilterChain {
    filters: Vec<Arc<dyn StreamFilter>>,
}
impl FilterChain {
    pub(crate) fn new() -> Self {
        Self {
            filters: Vec::new(),
        }
    }
    pub(crate) fn push<F: StreamFilter + 'static>(mut self, f: F) -> Self {
        self.filters.push(Arc::new(f));
        self
    }
    pub(crate) fn register<F: StreamFilter + 'static>(&mut self, filter: F) {
        self.filters.push(Arc::new(filter));
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.filters.is_empty()
    }
    pub(crate) fn len(&self) -> usize {
        self.filters.len()
    }
    pub(crate) fn apply(&self, mut chunk: String) -> Option<String> {
        for f in &self.filters {
            match f.filter(&chunk) {
                Some(next) => chunk = next,
                None => return None,
            }
        }
        Some(chunk)
    }
    pub(crate) fn names(&self) -> Vec<&str> {
        self.filters.iter().map(|f| f.name()).collect()
    }
}
impl Default for FilterChain {
    fn default() -> Self {
        Self::new()
    }
}
