//! Type definitions for the JSON utilities

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// JSON value wrapper
///
/// Wraps `serde_json::Value` to make JSON operations convenient.
///
/// # Examples
///
/// ```rust
/// use rust_tools::jsonw::Json;
///
/// let json = Json::default();
/// // functionality can be extended further
/// ```
#[derive(Debug, Clone)]
pub struct Json {
    pub(crate) value: Value,
}

impl Default for Json {
    /// Creates a default empty JSON object
    fn default() -> Self {
        Self {
            value: Value::Object(serde_json::Map::new()),
        }
    }
}

/// JSON parsing options
///
/// Controls the behavior when parsing JSON.
///
/// # Examples
///
/// ```rust
/// use rust_tools::jsonw::ParseOptions;
///
/// // use the default options
/// let options = ParseOptions::default();
/// assert!(options.allow_comment);
/// assert!(options.remove_special_chars);
///
/// // custom options
/// let options = ParseOptions {
///     allow_comment: false,
///     remove_special_chars: false,
/// };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ParseOptions {
    /// Whether comments are allowed
    ///
    /// If `true`, the parser tries to handle comments in JSON (a non-standard JSON feature)
    pub allow_comment: bool,
    /// Whether to remove special characters
    ///
    /// If `true`, the parser tries to sanitize special characters in the input
    pub remove_special_chars: bool,
}

impl Default for ParseOptions {
    /// Creates default parsing options
    ///
    /// Defaults:
    /// - `allow_comment`: true
    /// - `remove_special_chars`: true
    fn default() -> Self {
        Self {
            allow_comment: true,
            remove_special_chars: true,
        }
    }
}

/// JSON diff entry
///
/// Represents one difference between two JSON values.
///
/// # Examples
///
/// ```rust
/// use rust_tools::jsonw::DiffEntry;
/// use serde_json::json;
///
/// let entry = DiffEntry {
///     key: "name".to_string(),
///     old: json!(null),
///     new: json!("Alice"),
/// };
///
/// assert_eq!(entry.key, "name");
/// ```
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiffEntry {
    /// Path/key where the difference occurred
    pub key: String,
    /// Old value
    pub old: Value,
    /// New value
    pub new: Value,
}
