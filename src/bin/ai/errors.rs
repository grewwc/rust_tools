use std::fmt;

/// Error types for the `a` binary.
///
/// This enum provides structured errors that callers can match on
/// programmatically.
#[derive(Debug)]
pub enum AiError {
    /// File operation failed
    FileError { path: String, message: String },
    /// Unexpected internal error
    InternalError { message: String },
}

impl AiError {
    pub fn file(path: impl Into<String>, message: impl Into<String>) -> Self {
        AiError::FileError {
            path: path.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for AiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AiError::FileError { path, message } => {
                write!(f, "File error ({path}): {message}")
            }
            AiError::InternalError { message } => {
                write!(f, "Internal error: {message}")
            }
        }
    }
}

impl std::error::Error for AiError {}

impl From<Box<dyn std::error::Error>> for AiError {
    fn from(err: Box<dyn std::error::Error>) -> Self {
        AiError::InternalError {
            message: err.to_string(),
        }
    }
}
