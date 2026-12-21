use std::borrow::Cow;
use std::{
    fs::File,
    io,
    path::{Path, PathBuf},
};

pub fn get_home_dir() -> Option<String> {
    if let Ok(home) = std::env::var("HOME") {
        return Some(home);
    }
    None
}

/// Returns the configuration directory (cross-platform)
///
/// - macOS/Linux: `$HOME/.config`
/// - Windows: `%APPDATA%`
pub fn get_config_dir() -> Option<PathBuf> {
    if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        // macOS, Linux, and other Unix systems
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config"))
    }
}

/// Returns the cache directory (cross-platform)
///
/// - macOS: `$HOME/Library/Caches`
/// - Linux: `$HOME/.cache`
/// - Windows: `%LOCALAPPDATA%`
pub fn get_cache_dir() -> Option<PathBuf> {
    if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library").join("Caches"))
    } else if cfg!(target_os = "windows") {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else {
        // Linux and other Unix systems
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache"))
    }
}

/// Expands a leading `~` in a path, following shell semantics:
/// - `~` or `~/rest` → `$HOME`[`/rest`]
/// - `~` in the middle/end is preserved to avoid breaking legitimate filenames (e.g. `backup~`)
/// - `~user` (another user) requires a passwd lookup and is out of scope, returned as-is
pub fn expanduser(path_str: &str) -> Cow<'_, str> {
    if path_str == "~" || path_str.starts_with("~/") {
        if let Some(home) = get_home_dir() {
            // A leading `~` is always the first character; replacen replaces only it.
            return Cow::Owned(path_str.replacen('~', &home, 1));
        }
    }
    Cow::Borrowed(path_str)
}

pub fn open_file_for_write_truncate(path: &Path, mode: u32) -> io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(mode);
    }
    options.open(path)
}

pub fn open_file_for_append(path: &Path, mode: u32) -> io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(mode);
    }
    options.open(path)
}

#[cfg(test)]
mod tests {
    use super::{expanduser, get_home_dir};

    #[test]
    fn expanduser_expands_leading_tilde_slash() {
        let Some(home) = get_home_dir() else {
            return;
        };
        let expanded = expanduser("~/.config/rust_tools/skills");
        assert_eq!(expanded, format!("{home}/.config/rust_tools/skills"));
    }

    #[test]
    fn expanduser_expands_bare_tilde() {
        let Some(home) = get_home_dir() else {
            return;
        };
        assert_eq!(expanduser("~"), home);
    }

    #[test]
    fn expanduser_leaves_non_leading_tilde_untouched() {
        // Absolute paths are unchanged
        assert_eq!(expanduser("/etc/hosts"), "/etc/hosts");
        // Relative paths are unchanged
        assert_eq!(expanduser("src/main.rs"), "src/main.rs");
        // Only expand a leading `~`: middle/end `~` is unaffected (the old full replace broke such names)
        assert_eq!(expanduser("a/b~c/backup~"), "a/b~c/backup~");
        // `~user` (a different user) is left alone
        assert_eq!(expanduser("~other/file"), "~other/file");
    }
}
