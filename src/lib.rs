//! # Rust Tools
//!
//! 一个多功能的 Rust 工具库，提供常用的数据结构、算法和实用工具。
//!
//! ## 模块概览
//!
//! - [`algow`] - 算法工具（二分查找等）
//! - [`clipboardw`] - 剪贴板操作（文本、图片、二进制数据）
//! - [`cmd`] - 命令执行工具
//! - [`commonw`] - 通用类型和工具函数
//! - [`cw`] - 容器和数据结构（各种集合、树、图等）
//! - [`jsonw`] - JSON 处理工具（解析、格式化、差异比较）
//! - [`pdfw`] - PDF 文件处理
//! - [`sortw`] - 排序工具
//! - [`strw`] - 字符串处理工具
//! - [`terminalw`] - 终端相关工具（文件查找、路径处理等）
//!
//! ## 快速开始
//!
//! ```rust
//! use rust_tools::strw::trim_cutset;
//! use rust_tools::cw::Queue;
//! use rust_tools::algow::bisect_left;
//!
//! // 字符串处理
//! let trimmed = trim_cutset("  hello  ", " ");
//! assert_eq!(trimmed, "hello");
//!
//! // 使用队列
//! let mut queue: Queue<i32> = Queue::new();
//! queue.enqueue(1);
//! queue.enqueue(2);
//!
//! // 二分查找
//! let arr = [1, 3, 5, 7, 9];
//! let pos = bisect_left(&arr, &5);
//! assert_eq!(pos, 2);
//! ```
//!
//! ## 特性
//!
//! - 🚀 高性能：使用 `rustc-hash` 提供快速的哈希表实现
//! - 📦 模块化：按需使用各个模块
//! - 🔧 实用：提供日常开发中常用的工具函数
//! - 📚 文档完善：每个模块都有详细的使用示例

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
