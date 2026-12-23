//! Dependency-free JSON parser and serializer.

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
    parse_with_depth(input, DEFAULT_MAX_DEPTH)
}

pub fn parse_with_depth(input: &str, max_depth: usize) -> Result<Value, ParseError> {
    let mut parser = Parser { input, pos: 0 };
    parser.skip_whitespace();
    let value = parser.parse_value(0, max_depth)?;
    parser.skip_whitespace();
    if parser.pos != input.len() {
        return Err(parser.error(ErrorKind::TrailingCharacters, parser.pos));
    }
    Ok(value)
}

pub fn stringify(value: &Value) -> String {
    let mut output = String::new();
    write_compact(value, &mut output);
    output
}

pub fn stringify_pretty(value: &Value) -> String {
    let mut output = String::new();
    write_pretty(value, 0, &mut output);
    output
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn error(&self, kind: ErrorKind, offset: usize) -> ParseError {
        ParseError { kind, offset }
    }

    fn unexpected_end(&self) -> ParseError {
        self.error(ErrorKind::UnexpectedEnd, self.input.len())
    }

    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.pos).copied()
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: usize, max_depth: usize) -> Result<Value, ParseError> {
        match self.peek() {
            None => Err(self.unexpected_end()),
            Some(b'n') => {
                self.parse_literal("null")?;
                Ok(Value::Null)
            }
            Some(b't') => {
                self.parse_literal("true")?;
                Ok(Value::Bool(true))
            }
            Some(b'f') => {
                self.parse_literal("false")?;
                Ok(Value::Bool(false))
            }
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b'[') => self.parse_array(depth, max_depth),
            Some(b'{') => self.parse_object(depth, max_depth),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(Value::Number),
            Some(_) => Err(self.error(ErrorKind::UnexpectedCharacter, self.pos)),
        }
    }

    fn parse_literal(&mut self, literal: &str) -> Result<(), ParseError> {
        let start = self.pos;
        for (index, expected) in literal.bytes().enumerate() {
            let offset = start + index;
            let Some(&actual) = self.input.as_bytes().get(offset) else {
                return Err(self.unexpected_end());
            };
            if actual != expected {
                return Err(self.error(ErrorKind::UnexpectedCharacter, offset));
            }
        }
        self.pos += literal.len();
        Ok(())
    }

    fn parse_array(&mut self, depth: usize, max_depth: usize) -> Result<Value, ParseError> {
        let opening = self.pos;
        if depth >= max_depth {
            return Err(self.error(ErrorKind::DepthLimitExceeded, opening));
        }
        self.pos += 1;
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(Vec::new()));
        }

        let mut values = Vec::new();
        loop {
            values.push(self.parse_value(depth + 1, max_depth)?);
            self.skip_whitespace();
            match self.peek() {
                None => return Err(self.unexpected_end()),
                Some(b',') => {
                    self.pos += 1;
                    self.skip_whitespace();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(values));
                }
                Some(_) => {
                    return Err(self.error(ErrorKind::UnexpectedCharacter, self.pos));
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize, max_depth: usize) -> Result<Value, ParseError> {
        let opening = self.pos;
        if depth >= max_depth {
            return Err(self.error(ErrorKind::DepthLimitExceeded, opening));
        }
        self.pos += 1;
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(Vec::new()));
        }

        let mut members = Vec::new();
        loop {
            match self.peek() {
                None => return Err(self.unexpected_end()),
                Some(b'"') => {}
                Some(_) => {
                    return Err(self.error(ErrorKind::UnexpectedCharacter, self.pos));
                }
            }
            let key = self.parse_string()?;
            self.skip_whitespace();
            if self.peek() != Some(b':') {
                return match self.peek() {
                    None => Err(self.unexpected_end()),
                    Some(_) => Err(self.error(ErrorKind::UnexpectedCharacter, self.pos)),
                };
            }
            self.pos += 1;
            self.skip_whitespace();
            let value = self.parse_value(depth + 1, max_depth)?;
            members.push((key, value));
            self.skip_whitespace();
            match self.peek() {
                None => return Err(self.unexpected_end()),
                Some(b',') => {
                    self.pos += 1;
                    self.skip_whitespace();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(members));
                }
                Some(_) => {
                    return Err(self.error(ErrorKind::UnexpectedCharacter, self.pos));
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<String, ParseError> {
        let start = self.pos;
        while let Some(byte) = self.peek() {
            if is_number_token_delimiter(byte) {
                break;
            }
            self.pos += 1;
        }
        let token = &self.input[start..self.pos];
        if is_valid_number(token) {
            Ok(token.to_owned())
        } else {
            Err(self.error(ErrorKind::InvalidNumber, start))
        }
    }

    fn parse_string(&mut self) -> Result<String, ParseError> {
        self.pos += 1;
        let mut output = String::new();
        loop {
            let Some(byte) = self.peek() else {
                return Err(self.unexpected_end());
            };
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok(output);
                }
                b'\\' => self.parse_escape(&mut output)?,
                0x00..=0x1f => {
                    return Err(self.error(ErrorKind::UnexpectedCharacter, self.pos));
                }
                0x20..=0x7f => {
                    output.push(byte as char);
                    self.pos += 1;
                }
                _ => {
                    let ch = self.input[self.pos..]
                        .chars()
                        .next()
                        .expect("position is on a UTF-8 character boundary");
                    output.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
    }

    fn parse_escape(&mut self, output: &mut String) -> Result<(), ParseError> {
        let escape_start = self.pos;
        let Some(escape) = self.input.as_bytes().get(self.pos + 1).copied() else {
            return Err(self.unexpected_end());
        };
        match escape {
            b'"' => {
                output.push('"');
                self.pos += 2;
            }
            b'\\' => {
                output.push('\\');
                self.pos += 2;
            }
            b'/' => {
                output.push('/');
                self.pos += 2;
            }
            b'b' => {
                output.push('\u{0008}');
                self.pos += 2;
            }
            b'f' => {
                output.push('\u{000c}');
                self.pos += 2;
            }
            b'n' => {
                output.push('\n');
                self.pos += 2;
            }
            b'r' => {
                output.push('\r');
                self.pos += 2;
            }
            b't' => {
                output.push('\t');
                self.pos += 2;
            }
            b'u' => {
                let Some(first) = self.hex_quad(escape_start) else {
                    return Err(self.error(ErrorKind::InvalidUnicode, escape_start));
                };
                self.pos += 6;
                let scalar = match first {
                    0xd800..=0xdbff => {
                        let low_start = self.pos;
                        let low = if self.input.as_bytes().get(low_start) == Some(&b'\\')
                            && self.input.as_bytes().get(low_start + 1) == Some(&b'u')
                        {
                            self.hex_quad(low_start)
                        } else {
                            None
                        };
                        let Some(0xdc00..=0xdfff) = low else {
                            return Err(self.error(ErrorKind::InvalidUnicode, escape_start));
                        };
                        self.pos += 6;
                        0x10000 + (((first as u32) - 0xd800) << 10)
                            + ((low.unwrap() as u32) - 0xdc00)
                    }
                    0xdc00..=0xdfff => {
                        return Err(self.error(ErrorKind::InvalidUnicode, escape_start));
                    }
                    _ => first as u32,
                };
                let Some(ch) = char::from_u32(scalar) else {
                    return Err(self.error(ErrorKind::InvalidUnicode, escape_start));
                };
                output.push(ch);
            }
            _ => return Err(self.error(ErrorKind::InvalidEscape, escape_start)),
        }
        Ok(())
    }

    fn hex_quad(&self, escape_start: usize) -> Option<u16> {
        let mut value = 0u16;
        for index in 0..4 {
            let byte = *self.input.as_bytes().get(escape_start + 2 + index)?;
            let digit = (byte as char).to_digit(16)?;
            value = value * 16 + digit as u16;
        }
        Some(value)
    }
}

fn is_number_token_delimiter(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | b',' | b']' | b'}')
}

fn is_valid_number(token: &str) -> bool {
    let bytes = token.as_bytes();
    let len = bytes.len();
    let mut pos = 0;

    if bytes.get(pos) == Some(&b'-') {
        pos += 1;
    }
    let Some(&first) = bytes.get(pos) else {
        return false;
    };

    if first == b'0' {
        pos += 1;
        if bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            return false;
        }
    } else if (b'1'..=b'9').contains(&first) {
        pos += 1;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
    } else {
        return false;
    }

    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let fraction_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        if pos == fraction_start {
            return false;
        }
    }

    if matches!(bytes.get(pos), Some(b'e' | b'E')) {
        pos += 1;
        if matches!(bytes.get(pos), Some(b'+' | b'-')) {
            pos += 1;
        }
        let exponent_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        if pos == exponent_start {
            return false;
        }
    }

    pos == len
}

fn write_compact(value: &Value, output: &mut String) {
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(true) => output.push_str("true"),
        Value::Bool(false) => output.push_str("false"),
        Value::Number(number) => output.push_str(number),
        Value::String(string) => write_json_string(string, output),
        Value::Array(values) => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                write_compact(value, output);
            }
            output.push(']');
        }
        Value::Object(members) => {
            output.push('{');
            for (index, (key, value)) in members.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                write_json_string(key, output);
                output.push(':');
                write_compact(value, output);
            }
            output.push('}');
        }
    }
}

fn write_pretty(value: &Value, level: usize, output: &mut String) {
    match value {
        Value::Array(values) if !values.is_empty() => {
            output.push_str("[\n");
            for (index, value) in values.iter().enumerate() {
                write_indent(level + 1, output);
                write_pretty(value, level + 1, output);
                if index + 1 != values.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            write_indent(level, output);
            output.push(']');
        }
        Value::Object(members) if !members.is_empty() => {
            output.push_str("{\n");
            for (index, (key, value)) in members.iter().enumerate() {
                write_indent(level + 1, output);
                write_json_string(key, output);
                output.push_str(": ");
                write_pretty(value, level + 1, output);
                if index + 1 != members.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            write_indent(level, output);
            output.push('}');
        }
        Value::Array(_) => output.push_str("[]"),
        Value::Object(_) => output.push_str("{}"),
        _ => write_compact(value, output),
    }
}

fn write_indent(level: usize, output: &mut String) {
    for _ in 0..level {
        output.push_str("  ");
    }
}

fn write_json_string(string: &str, output: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    output.push('"');
    for ch in string.chars() {
        match ch {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{0000}'..='\u{001f}' => {
                let code = ch as usize;
                output.push_str("\\u00");
                output.push(HEX[(code >> 4) & 0x0f] as char);
                output.push(HEX[code & 0x0f] as char);
            }
            _ => output.push(ch),
        }
    }
    output.push('"');
}
