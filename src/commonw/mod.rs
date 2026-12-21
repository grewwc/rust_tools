//! # Common utilities
//!
//! This module provides common types and utility functions shared by several modules in the project.
//!
//! ## Submodule overview
//!
//! - [`configw`] - configuration utilities
//! - [`editor`] - editor integration utilities
//! - [`filename`] - filename handling utilities
//! - [`prompt`] - prompting and interaction utilities
//! - [`types`] - common type definitions
//! - [`utils`] - common utility functions
//!
//! ## Core types
//!
//! The most important types in this module are the high-performance collections defined in [`types`]:
//!
//! - [`FastMap<K, V>`](types::FastMap) - high-performance HashMap based on FxHasher
//! - [`FastSet<T>`](types::FastSet) - high-performance HashSet based on FxHasher
//!
//! These types use the FxHasher provided by the `rustc-hash` crate and are faster than
//! the standard HashMap/HashSet in most scenarios.
//!
//! ## Usage examples
//!
//! ### Using the high-performance collections
//!
//! ```rust
//! use rust_tools::commonw::{FastMap, FastSet};
//!
//! // fast HashMap
//! let mut map: FastMap<&str, i32> = FastMap::default();
//! map.insert("a", 1);
//! map.insert("b", 2);
//!
//! // fast HashSet
//! let mut set: FastSet<i32> = FastSet::default();
//! set.insert(1);
//! set.insert(2);
//! set.insert(3);
//! ```

pub mod configw;
pub mod editor;
pub mod filename;
pub mod prompt;
pub mod secret;
pub mod types;
pub mod utils;

// Re-export commonly used types

/// Measures and prints function execution time (output via `eprintln!`).
///
/// On each call it computes the elapsed time and prints something like `[timing] my_function took 1.23 ms`.
/// An optional string argument can be used as a label, for example: `#[measure_time("custom_label")]`.
///
/// # Example
/// ```rust
/// use rust_tools::commonw::measure_time;
///
/// #[measure_time]
/// fn compute() {
///     // ... expensive operation
/// }
/// ```
pub use rust_tools_macros::measure_time;

/// Similar to `measure_time`, but only active in Debug mode (`cfg!(debug_assertions)`).
/// In Release mode it produces no overhead or output.
pub use rust_tools_macros::debug_measure_time;

/// Adds an LRU (least recently used) cache to a function, automatically caching return values for given arguments.
///
/// Requires `cap` (capacity) and optionally `ttl_ms` (cache expiration in milliseconds).
/// Function arguments must implement `Clone`, `Hash`, and `Eq`; the return value must implement `Clone`.
///
/// # Example
/// ```rust
/// use rust_tools::commonw::lru_cache;
///
/// // capacity 100, cache expiration 5000 ms
/// #[lru_cache(cap = 100, ttl_ms = 5000)]
/// fn heavy_computation(a: i32, b: i32) -> i32 {
///     // ... expensive computation
///     a + b
/// }
/// ```
pub use rust_tools_macros::lru_cache;

pub use types::{FastMap, FastSet};

/// Returns `available_parallelism / 2`, at least 1.
///
/// Several places in the project follow this pattern to configure parallelism (avoiding 100% CPU usage). Now that it is encapsulated,
/// it no longer depends on the `num_cpus` crate; if `available_parallelism` fails it falls back to 1.
#[inline]
pub fn half_parallelism() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get() / 2)
        .unwrap_or(1)
        .max(1)
}

/// Directory names that file walkers should skip entirely (build output,
/// dependency caches, VCS metadata).
///
/// These directories are usually huge and hold no user source code, so
/// scanning into them makes search/glob tools burn a full core (typically
/// `target/`, `node_modules/`). Every walker and glob post-filter should
/// route through [`is_skip_dir`] so the list stays in one place.
pub const SKIP_DIRS: &[&str] = &[
    ".git",
    ".svn",
    ".hg",
    "CVS",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    "venv",
    ".tox",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "vendor",
    ".mypy_cache",
    ".pytest_cache",
    ".cargo",
];

/// Whether a directory name is on the [`SKIP_DIRS`] list.
#[inline]
pub fn is_skip_dir(name: &str) -> bool {
    SKIP_DIRS.iter().any(|d| *d == name)
}

/// Whether any segment of `path` is on [`SKIP_DIRS`]; used to post-filter glob results.
pub fn path_contains_skip_dir(path: &std::path::Path) -> bool {
    use std::path::Component;
    path.components().any(|c| match c {
        Component::Normal(s) => s.to_str().map(is_skip_dir).unwrap_or(false),
        _ => false,
    })
}
