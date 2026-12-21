//! # Rust Tools
//!
//! A versatile Rust utility library providing common data structures, algorithms, and utilities.
//!
//! ## Module overview
//!
//! - [`algow`] - algorithm utilities (binary search, etc.)
//! - [`clipboardw`] - clipboard operations (text, images, binary data)
//! - [`cmd`] - command execution utilities
//! - [`commonw`] - common types and utility functions
//! - [`cw`] - containers and data structures (collections, trees, graphs, etc.)
//! - [`fork_guard`] - global fork serialization lock (macOS ObjC fork safety)
//! - [`jsonw`] - JSON utilities (parsing, formatting, diffing)
//! - [`pdfw`] - PDF file processing
//! - [`sortw`] - sorting utilities
//! - [`strw`] - string processing utilities
//! - [`terminalw`] - terminal-related utilities (file lookup, path handling, etc.)
//!
//! ## Quick start
//!
//! ```rust
//! use rust_tools::strw::trim_cutset;
//! use rust_tools::cw::Queue;
//! use rust_tools::algow::bisect_left;
//!
//! // string processing
//! let trimmed = trim_cutset("  hello  ", " ");
//! assert_eq!(trimmed, "hello");
//!
//! // using a queue
//! let mut queue: Queue<i32> = Queue::new();
//! queue.enqueue(1);
//! queue.enqueue(2);
//!
//! // binary search
//! let arr = [1, 3, 5, 7, 9];
//! let pos = bisect_left(&arr, &5);
//! assert_eq!(pos, 2);
//! ```
//!
//! ## Features
//!
//! - 🚀 High performance: fast hash maps via `rustc-hash`
//! - 📦 Modular: use each module as needed
//! - 🔧 Practical: utility functions commonly needed in day-to-day development
//! - 📚 Well documented: every module has detailed usage examples

pub mod algow;
pub mod clipboardw;
pub mod cmd;
pub mod commonw;
pub mod cw;
pub mod fork_guard;
pub mod jsonw;
pub mod pdfw;
pub mod sortw;
pub mod strw;
pub mod terminalw;

/// Install the ring TLS crypto provider for rustls.
///
/// The root package builds reqwest with the `rustls-no-provider` feature so
/// the large aws-lc-rs C code stays out of release binaries. rustls then has
/// no default provider, and reqwest 0.13 panics when building a `Client`
/// (or failing a TLS handshake) if none is installed. Call this once at every
/// process entry point that may construct a reqwest client: each binary's
/// `main()` and test fixtures. It is idempotent: `install_default()` returns
/// `Err` only when a provider is already installed, which is ignored.
pub fn ensure_rustls_provider() {
    // rustls deprecates the ring provider (since 0.23.48) because ring has no
    // post-quantum key exchange. The aws-lc-rs provider would pull large C code
    // into release binaries, so ring remains the deliberate choice here.
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
}

/// The rustls crypto provider for this process.
///
/// Returns the provider installed by [`ensure_rustls_provider`], falling back
/// to the ring provider when nothing has been installed yet (for example in
/// tests that build TLS configs without a process entry point).
pub fn rustls_crypto_provider() -> std::sync::Arc<rustls::crypto::CryptoProvider> {
    if let Some(provider) = rustls::crypto::CryptoProvider::get_default() {
        return provider.clone();
    }
    // See `ensure_rustls_provider` for why the deprecated ring provider is kept.
    #[allow(deprecated)]
    let provider = std::sync::Arc::new(rustls::crypto::ring::default_provider());
    provider
}
