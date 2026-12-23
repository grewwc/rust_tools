//! Dependency-free JSON parser and serializer.
//!
//! Implement the contract in `task.md`. The public shapes below are frozen.

use std::fmt;

pub const DEFAULT_MAX_DEPTH: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    UnexpectedEnd,
    UnexpectedCharacter,
    InvalidEscape,
    InvalidUnicode,
    InvalidNumber,
    TrailingCharacters,
    DepthLimitExceeded,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub kind: ErrorKind,
    pub offset: usize,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self.kind {
            ErrorKind::UnexpectedEnd => "unexpected end of JSON input",
            ErrorKind::UnexpectedCharacter => "unexpected character in JSON input",
            ErrorKind::InvalidEscape => "invalid JSON string escape",
            ErrorKind::InvalidUnicode => "invalid JSON Unicode escape",
            ErrorKind::InvalidNumber => "invalid JSON number",
            ErrorKind::TrailingCharacters => "trailing characters after JSON value",
            ErrorKind::DepthLimitExceeded => "maximum JSON nesting depth exceeded",
        };
        write!(f, "{message} at byte {}", self.offset)
    }
}

impl std::error::Error for ParseError {}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&stringify(self))
    }
}

pub fn parse(input: &str) -> Result<Value, ParseError> {
    let _ = input;
    unimplemented!("implement parse")
}

pub fn parse_with_depth(input: &str, max_depth: usize) -> Result<Value, ParseError> {
    let _ = (input, max_depth);
    unimplemented!("implement parse_with_depth")
}

pub fn stringify(value: &Value) -> String {
    let _ = value;
    unimplemented!("implement stringify")
}

pub fn stringify_pretty(value: &Value) -> String {
    let _ = value;
    unimplemented!("implement stringify_pretty")
}
