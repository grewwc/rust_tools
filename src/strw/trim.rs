//! # String Trimming Tools
//!
//! Provides removal of an arbitrary character set ([`trim_cutset`]) and of
//! whitespace ([`trim_all_whitespace`], [`collapse_whitespace`]).

use std::borrow::Cow;

use crate::commonw::types::FastSet;

/// Removes all characters belonging to the given cutset from a string
///
/// Unlike the standard `trim` method, this removes **all** matching characters from the string,
/// not just those at the beginning and end.
///
/// # Arguments
///
/// * `text` - the original string to process
/// * `cutset` - the set of characters to remove
///
/// # Returns
///
/// Returns `Cow::Borrowed` or `Cow::Owned`:
/// - if `cutset` is empty, returns `Cow::Borrowed(text)` (zero-copy)
/// - otherwise returns `Cow::Owned` with the processed string
///
/// # Examples
///
/// ```rust
/// use rust_tools::strw::trim_cutset;
///
/// // remove all 'x' characters
/// let result = trim_cutset("xxxhello worldxxx", "x");
/// assert_eq!(result, "hello world");
///
/// // remove several characters
/// let result = trim_cutset("abc123cab", "ac");
/// assert_eq!(result, "b123b");
///
/// // supports Unicode
/// let result = trim_cutset("你好 rust 世界好", "好世");
/// assert_eq!(result, "你 rust 界");
///
/// // an empty cutset returns a borrow of the original string
/// let result = trim_cutset("hello", "");
/// assert_eq!(result, "hello");
/// ```
///
/// # Performance characteristics
///
/// - Time complexity: O(n), where n is the string length
/// - Space complexity: O(n), a new string is created
///
/// # Notes
///
/// - Removes **all** matching characters, not just at both ends
/// - To trim only both ends, use the standard library's `trim_matches`
/// - Uses `FastSet` for character lookup, giving O(1) average lookup time
///
/// # See also
///
/// - [`str::trim_matches`] - the standard library trim method, which only handles both ends
pub fn trim_cutset<'a>(text: &'a str, cutset: &'a str) -> Cow<'a, str> {
    if cutset.is_empty() {
        return Cow::Borrowed(text);
    }

    // Store the cutset in a FastSet for O(1) lookup
    let char_set = FastSet::from_iter(cutset.chars());

    // Filter out all characters in the cutset
    let x: Vec<char> = text.chars().filter(|ch| !char_set.contains(ch)).collect();

    Cow::Owned(x.into_iter().collect())
}

/// Remove every whitespace character from the text.
///
/// Unlike [`str::trim`], which only strips whitespace at both ends, this
/// removes whitespace anywhere in the text, including the middle.
///
/// Whitespace follows the Unicode `White_Space` property (spaces, tabs, line
/// breaks and the Unicode space separators). Zero-width characters such as
/// `U+200B` are not whitespace and are kept.
///
/// # Arguments
///
/// * `text` - The text to process
///
/// # Returns
///
/// Returns `Cow::Borrowed(text)` when the text holds no whitespace (zero-copy),
/// otherwise `Cow::Owned` with the whitespace removed.
///
/// # Examples
///
/// ```rust
/// use rust_tools::strw::trim_all_whitespace;
///
/// // Whitespace is removed everywhere, not just at the ends
/// let result = trim_all_whitespace("  a b\tc\n");
/// assert_eq!(result, "abc");
///
/// // Text without whitespace is returned unchanged
/// let result = trim_all_whitespace("abc");
/// assert_eq!(result, "abc");
/// ```
///
/// # Performance
///
/// - Time complexity: O(n), n being the text length
/// - Space complexity: O(n) when whitespace is present
pub fn trim_all_whitespace(text: &str) -> Cow<'_, str> {
    if !text.chars().any(char::is_whitespace) {
        return Cow::Borrowed(text);
    }

    Cow::Owned(text.chars().filter(|ch| !ch.is_whitespace()).collect())
}

/// Collapse every run of whitespace into a single space and drop the ends.
///
/// Whitespace at the very beginning and at the very end is removed entirely,
/// whitespace runs in the middle become one space each.
///
/// # Arguments
///
/// * `text` - The text to process
///
/// # Returns
///
/// Returns `Cow::Borrowed(text)` when the text holds no whitespace (zero-copy),
/// otherwise `Cow::Owned` with the collapsed text.
///
/// # Examples
///
/// ```rust
/// use rust_tools::strw::collapse_whitespace;
///
/// let result = collapse_whitespace("  hello \t\n  world  ");
/// assert_eq!(result, "hello world");
/// ```
///
/// # Performance
///
/// - Time complexity: O(n), n being the text length
/// - Space complexity: O(n) when whitespace is present
pub fn collapse_whitespace(text: &str) -> Cow<'_, str> {
    if !text.chars().any(char::is_whitespace) {
        return Cow::Borrowed(text);
    }

    let mut collapsed = String::with_capacity(text.len());
    let mut pending_space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            // A separator is only needed between two non-whitespace characters.
            pending_space = !collapsed.is_empty();
            continue;
        }
        if pending_space {
            collapsed.push(' ');
            pending_space = false;
        }
        collapsed.push(ch);
    }

    Cow::Owned(collapsed)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::{collapse_whitespace, trim_all_whitespace, trim_cutset};

    #[test]
    fn trim_set_returns_borrowed_when_set_is_empty() {
        let result = trim_cutset("hello", "");

        assert!(matches!(result, Cow::Borrowed(_)));
        assert_eq!(result, "hello");
    }

    #[test]
    fn trim_set_removes_matching_characters() {
        assert_eq!(trim_cutset("abc123cab", "ac"), "b123b");
    }

    #[test]
    fn trim_set_preserves_order_and_duplicates_of_remaining_characters() {
        assert_eq!(trim_cutset("balloon", "bn"), "alloo");
    }

    #[test]
    fn trim_set_returns_original_when_nothing_matches() {
        assert_eq!(trim_cutset("rust", "xyz"), "rust");
    }

    #[test]
    fn trim_set_supports_unicode_characters() {
        assert_eq!(trim_cutset("你好 rust 世界好", "好世"), "你 rust 界");
    }

    #[test]
    fn trim_set_returns_empty_when_everything_matches() {
        assert_eq!(trim_cutset("rust", "rust"), "");
    }

    #[test]
    fn trim_set_with_whitespace() {
        assert_eq!(trim_cutset("  hello  world  ", " "), "helloworld");
    }

    #[test]
    fn trim_set_with_special_chars() {
        assert_eq!(trim_cutset("a-b_c.d", "-_."), "abcd");
    }

    #[test]
    fn trim_all_whitespace_removes_whitespace_everywhere() {
        assert_eq!(trim_all_whitespace("  a b\tc\n"), "abc");
    }

    #[test]
    fn trim_all_whitespace_returns_borrowed_when_no_whitespace() {
        let result = trim_all_whitespace("hello");

        assert!(matches!(result, Cow::Borrowed(_)));
        assert_eq!(result, "hello");
    }

    #[test]
    fn trim_all_whitespace_handles_unicode_spaces() {
        assert_eq!(trim_all_whitespace("a\u{3000}b\u{00a0}c"), "abc");
    }

    #[test]
    fn trim_all_whitespace_keeps_zero_width_characters() {
        assert_eq!(trim_all_whitespace("a\u{200b}b"), "a\u{200b}b");
    }

    #[test]
    fn trim_all_whitespace_returns_empty_for_blank_text() {
        assert_eq!(trim_all_whitespace(" \t\n "), "");
    }

    #[test]
    fn collapse_whitespace_collapses_runs_and_trims_ends() {
        assert_eq!(collapse_whitespace("  hello \t\n  world  "), "hello world");
    }

    #[test]
    fn collapse_whitespace_returns_borrowed_when_no_whitespace() {
        let result = collapse_whitespace("hello");

        assert!(matches!(result, Cow::Borrowed(_)));
        assert_eq!(result, "hello");
    }

    #[test]
    fn collapse_whitespace_keeps_single_spaces() {
        assert_eq!(collapse_whitespace("a b c"), "a b c");
    }

    #[test]
    fn collapse_whitespace_returns_empty_for_blank_text() {
        assert_eq!(collapse_whitespace(" \t\n "), "");
    }
}
