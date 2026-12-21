//! # Clipboard utilities
//!
//! This module provides cross-platform clipboard operations, supporting reading and writing text, images, and binary data.
//!
//! ## Submodule overview
//!
//! - [`binary_content`] - binary clipboard content handling
//! - [`image_content`] - image clipboard content handling
//! - [`paste`] - unified paste: reads the clipboard once and saves by content type
//! - [`string_content`] - text clipboard content handling
//!
//! ## Features
//!
//! ### Local clipboard
//!
//! Uses the `arboard` crate for cross-platform local clipboard access:
//!
//! - text read/write
//! - image read/write
//! - binary data read/write
//!
//! ### Remote session support (OSC52)
//!
//! In SSH sessions, clipboard operations use OSC52 escape sequences:
//!
//! - automatically detects SSH sessions
//! - supports terminal clipboard queries
//! - Base64-encoded transfer
//!
//! ## Usage examples
//!
//! ### Text clipboard operations
//!
//! ```rust,no_run
//! use rust_tools::clipboardw::{get_clipboard_content, set_clipboard_content};
//!
//! // read clipboard text
//! let text = get_clipboard_content();
//! println!("剪贴板内容：{}", text);
//!
//! // write clipboard text
//! set_clipboard_content("Hello, World!").expect("设置剪贴板失败");
//! ```
//!
//! ### File operations
//!
//! ```rust,no_run
//! use rust_tools::clipboardw::{save_to_file, copy_from_file};
//!
//! // save clipboard content to a file
//! save_to_file("output.txt").expect("保存失败");
//!
//! // copy file content to the clipboard
//! copy_from_file("input.txt").expect("复制失败");
//! ```
//!
//! ## Notes
//!
//! - automatically switches to OSC52 mode in SSH sessions
//! - OSC52 requires terminal support
//! - some terminals may need configuration to enable OSC52

pub mod binary_content;
pub mod image_content;
pub mod paste;
pub mod string_content;

// Re-export commonly used functions
pub use paste::paste_to_file;
pub use string_content::{
    copy_from_file, get_clipboard_content, get_clipboard_raw_bytes_via_osc52, save_to_file,
    set_clipboard_content,
};

/// Base64-decode a terminal/clipboard payload leniently.
///
/// Terminals are not guaranteed to emit canonical base64 in OSC52 responses:
/// some wrap the payload with line breaks, and some omit the `=` padding.
/// `base64::general_purpose::STANDARD` rejects both (it requires canonical
/// padding), so strip whitespace and decode with a padding-indifferent engine.
pub(crate) fn decode_base64_lenient(input: &str) -> Option<Vec<u8>> {
    use base64::Engine as _;
    use base64::engine::general_purpose;
    let cleaned: String = input.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    general_purpose::STANDARD_PAD_INDIFFERENT
        .decode(&cleaned)
        .ok()
}
