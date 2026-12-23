use rust_json_parser::{
    parse, parse_with_depth, stringify, stringify_pretty, ErrorKind, ParseError, Value,
    DEFAULT_MAX_DEPTH,
};

fn number(token: &str) -> Value {
    Value::Number(token.to_owned())
}

fn string(text: &str) -> Value {
    Value::String(text.to_owned())
}

fn array(values: Vec<Value>) -> Value {
    Value::Array(values)
}

fn object(members: Vec<(&str, Value)>) -> Value {
    Value::Object(
        members
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    )
}

fn error(input: &str, kind: ErrorKind, offset: usize) {
    assert_eq!(
        parse(input),
        Err(ParseError { kind, offset }),
        "input {input:?}"
    );
}

#[test]
fn public_constant_and_primitive_values() {
    assert_eq!(DEFAULT_MAX_DEPTH, 128);
    assert_eq!(parse("null"), Ok(Value::Null));
    assert_eq!(parse("true"), Ok(Value::Bool(true)));
    assert_eq!(parse("false"), Ok(Value::Bool(false)));
    assert_eq!(
        parse(" \t\r\n null \n\t"),
        Ok(Value::Null),
        "all JSON whitespace is accepted around the root"
    );
    assert_eq!(parse("0"), Ok(number("0")));
    assert_eq!(parse("-0"), Ok(number("-0")));
    assert_eq!(parse(r#""""#), Ok(string("")));

    let parse_fn: fn(&str) -> Result<Value, ParseError> = parse;
    let depth_fn: fn(&str, usize) -> Result<Value, ParseError> = parse_with_depth;
    let compact_fn: fn(&Value) -> String = stringify;
    let pretty_fn: fn(&Value) -> String = stringify_pretty;
    assert_eq!(parse_fn("true"), Ok(Value::Bool(true)));
    assert!(depth_fn("0", 0).is_ok());
    assert_eq!(compact_fn(&Value::Null), "null");
    assert_eq!(pretty_fn(&Value::Null), "null");
}

#[test]
fn numbers_preserve_exact_tokens() {
    let valid = [
        "0",
        "-0",
        "0.0",
        "-0.0100e+020",
        "10E-0",
        "1234567890123456789012345678901234567890",
        "1.0000000000000000000000000000000000001",
        "1e999999999999999999999999999999999999",
        "1E-999999999999999999999999999999999999",
    ];
    for token in valid {
        let parsed = parse(token).unwrap_or_else(|panic| panic!("{token}: {panic}"));
        assert_eq!(parsed, number(token));
        assert_eq!(stringify(&parsed), token);
        assert_eq!(stringify_pretty(&parsed), token);
    }

    let parsed = parse(r#"[1.2300E+004,-0,999999999999999999999]"#).unwrap();
    assert_eq!(
        parsed,
        array(vec![
            number("1.2300E+004"),
            number("-0"),
            number("999999999999999999999"),
        ])
    );
}

#[test]
fn malformed_numbers_have_initial_token_offsets() {
    for token in [
        "-", "-x", "00", "01", "-01", "1.", "1.e2", "1e", "1e+", "1E-", "1x", "0x10",
        "1true", "1 2",
    ] {
        if token == "1 2" {
            error(token, ErrorKind::TrailingCharacters, 2);
        } else {
            error(token, ErrorKind::InvalidNumber, 0);
        }
    }

    error("+1", ErrorKind::UnexpectedCharacter, 0);
    error(".5", ErrorKind::UnexpectedCharacter, 0);
    error("NaN", ErrorKind::UnexpectedCharacter, 0);
    error("Infinity", ErrorKind::UnexpectedCharacter, 0);
    error(r#"[ 01]"#, ErrorKind::InvalidNumber, 2);
    error("[\n  -1e]", ErrorKind::InvalidNumber, 4);
    error("1}", ErrorKind::TrailingCharacters, 1);
}

#[test]
fn objects_arrays_duplicates_and_order_are_preserved() {
    let input = r#"{"z":1,"a":2,"z":3,"nested":[true,null,{"b":4,"a":5}]}"#;
    let expected = object(vec![
        ("z", number("1")),
        ("a", number("2")),
        ("z", number("3")),
        (
            "nested",
            array(vec![
                Value::Bool(true),
                Value::Null,
                object(vec![("b", number("4")), ("a", number("5"))]),
            ]),
        ),
    ]);
    let parsed = parse(input).unwrap();
    assert_eq!(parsed, expected);
    assert_eq!(
        stringify(&parsed),
        r#"{"z":1,"a":2,"z":3,"nested":[true,null,{"b":4,"a":5}]}"#
    );
    assert_eq!(parse(&stringify(&parsed)).unwrap(), expected);

    let empty = parse(r#"{"a":[],"b":{},"c":[{},[]]}"#).unwrap();
    assert_eq!(
        empty,
        object(vec![
            ("a", array(vec![])),
            ("b", object(vec![])),
            ("c", array(vec![object(vec![]), array(vec![])])),
        ])
    );
    assert_eq!(stringify(&empty), r#"{"a":[],"b":{},"c":[{},[]]}"#);
}

#[test]
fn ascii_escapes_and_literal_unicode_decode() {
    assert_eq!(
        parse(r#""\"\\\/\b\f\n\r\t""#).unwrap(),
        string("\"\\/\u{0008}\u{000c}\n\r\t")
    );
    assert_eq!(
        parse(r#""héllo 世界 😀 \u2028""#).unwrap(),
        string("héllo 世界 😀 \u{2028}")
    );
    assert_eq!(
        parse(r#""\u00e9\u20ac\uD83D\uDE00""#).unwrap(),
        string("é€😀")
    );
    assert_eq!(parse(r#""\u0000""#).unwrap(), string("\0"));
    assert_eq!(parse(r#""\u001f""#).unwrap(), string("\u{1f}"));
}

#[test]
fn serializer_escapes_controls_but_not_slash_or_unicode() {
    let value = string(
        "\0\u{1}\u{1f}\u{8}\t\n\u{c}\r\"\\/é世界😀\u{2028}",
    );
    assert_eq!(
        stringify(&value),
        r#""\u0000\u0001\u001f\b\t\n\f\r\"\\/é世界😀"#.to_owned() + "\u{2028}\""
    );
    assert_eq!(stringify(&string("/")), "\"/\"");
    assert_eq!(stringify(&string("\u{7f}")), "\"\u{7f}\"");
}

#[test]
fn invalid_escapes_surrogates_and_raw_controls_have_exact_offsets() {
    error(r#""\q""#, ErrorKind::InvalidEscape, 1);
    error(r#""abc\q""#, ErrorKind::InvalidEscape, 4);
    error(r#""\x20""#, ErrorKind::InvalidEscape, 1);
    error(r#""\u12G4""#, ErrorKind::InvalidUnicode, 1);
    error(r#""\u123""#, ErrorKind::InvalidUnicode, 1);
    error(r#""\u""#, ErrorKind::InvalidUnicode, 1);
    error(r#""\uD800""#, ErrorKind::InvalidUnicode, 1);
    error(r#""\uDC00""#, ErrorKind::InvalidUnicode, 1);
    error(r#""\uD800\u0041""#, ErrorKind::InvalidUnicode, 1);
    error(r#""\uD800\uZZZZ""#, ErrorKind::InvalidUnicode, 1);

    let valid_pair = r#""x\uD800\uDC00""#;
    assert_eq!(parse(valid_pair).unwrap(), string("x\u{10000}"));
    error("\"line\nnext\"", ErrorKind::UnexpectedCharacter, 5);
    error("\"é\n\"", ErrorKind::UnexpectedCharacter, 3);
    error("\"abc", ErrorKind::UnexpectedEnd, 4);
    error("\"abc\\", ErrorKind::UnexpectedEnd, 5);
}

#[test]
fn literals_eof_mismatch_and_trailing_data_are_distinct() {
    error("", ErrorKind::UnexpectedEnd, 0);
    error("   \n", ErrorKind::UnexpectedEnd, 4);
    error("nul", ErrorKind::UnexpectedEnd, 3);
    error("nux", ErrorKind::UnexpectedCharacter, 2);
    error("truX", ErrorKind::UnexpectedCharacter, 3);
    error("fals", ErrorKind::UnexpectedEnd, 4);
    error("falsex", ErrorKind::TrailingCharacters, 5);
    error("true false", ErrorKind::TrailingCharacters, 5);
    error("{}x", ErrorKind::TrailingCharacters, 2);
    error("\"é\" x", ErrorKind::TrailingCharacters, 5);
    error("\u{feff}null", ErrorKind::UnexpectedCharacter, 0);
    error("\u{000b}null", ErrorKind::UnexpectedCharacter, 0);
}

#[test]
fn invalid_containers_and_punctuation_have_exact_offsets() {
    error("[", ErrorKind::UnexpectedEnd, 1);
    error("[1", ErrorKind::UnexpectedEnd, 2);
    error("[1,", ErrorKind::UnexpectedEnd, 3);
    error("[1,]", ErrorKind::UnexpectedCharacter, 3);
    error("[1 2]", ErrorKind::UnexpectedCharacter, 3);
    error("[1}", ErrorKind::UnexpectedCharacter, 2);
    error("[}", ErrorKind::UnexpectedCharacter, 1);

    error("{", ErrorKind::UnexpectedEnd, 1);
    error("{\"a\"", ErrorKind::UnexpectedEnd, 4);
    error("{\"a\":", ErrorKind::UnexpectedEnd, 5);
    error("{\"a\":1", ErrorKind::UnexpectedEnd, 6);
    error("{\"a\":1,", ErrorKind::UnexpectedEnd, 7);
    error("{a:1}", ErrorKind::UnexpectedCharacter, 1);
    error("{\"a\" 1}", ErrorKind::UnexpectedCharacter, 5);
    error("{\"a\":1,}", ErrorKind::UnexpectedCharacter, 7);
    error("{\"a\":1 \"b\":2}", ErrorKind::UnexpectedCharacter, 7);
    error("{\"a\":1]", ErrorKind::UnexpectedCharacter, 6);
    error("{\"a\":1,\"b\"}", ErrorKind::UnexpectedCharacter, 10);
}

#[test]
fn depth_counts_only_arrays_and_objects() {
    assert_eq!(parse_with_depth("0", 0), Ok(number("0")));
    assert_eq!(parse_with_depth(r#""[]{}""#, 0), Ok(string("[]{}")));
    error_with_depth("[]", 0, ErrorKind::DepthLimitExceeded, 0);
    error_with_depth("[0]", 0, ErrorKind::DepthLimitExceeded, 0);
    error_with_depth("[[]]", 1, ErrorKind::DepthLimitExceeded, 1);
    error_with_depth("{\"a\":[]}", 1, ErrorKind::DepthLimitExceeded, 5);
    assert!(parse_with_depth("[[]]", 2).is_ok());
    assert!(parse_with_depth("{\"a\":[]}", 2).is_ok());

    let deepest_ok = format!("{}{}", "[".repeat(128), "]".repeat(128));
    assert!(parse(&deepest_ok).is_ok());
    let too_deep = format!("{}{}", "[".repeat(129), "]".repeat(129));
    assert_eq!(
        parse(&too_deep),
        Err(ParseError {
            kind: ErrorKind::DepthLimitExceeded,
            offset: 128,
        })
    );
}

fn error_with_depth(input: &str, max_depth: usize, kind: ErrorKind, offset: usize) {
    assert_eq!(
        parse_with_depth(input, max_depth),
        Err(ParseError { kind, offset }),
        "input {input:?}, max_depth {max_depth}"
    );
}

#[test]
fn pretty_formatting_matches_two_space_contract() {
    let value = object(vec![
        (
            "a",
            array(vec![number("1"), Value::Bool(true)]),
        ),
        ("b", object(vec![])),
    ]);
    let expected = "{\n  \"a\": [\n    1,\n    true\n  ],\n  \"b\": {}\n}";
    assert_eq!(stringify_pretty(&value), expected);
    assert_eq!(parse(expected).unwrap(), value);
    assert!(!stringify_pretty(&value).ends_with('\n'));

    assert_eq!(stringify_pretty(&array(vec![])), "[]");
    assert_eq!(stringify_pretty(&object(vec![])), "{}");
    assert_eq!(
        stringify_pretty(&array(vec![array(vec![]), object(vec![]), string("x")])),
        "[\n  [],\n  {},\n  \"x\"\n]"
    );
}

#[test]
fn compact_and_pretty_roundtrips_cover_every_variant() {
    let value = object(vec![
        ("null", Value::Null),
        ("false", Value::Bool(false)),
        ("exact", number("-0.0100e+020")),
        ("text", string("quote:\" slash:/ control:\u{1f} emoji:😀")),
        ("array", array(vec![Value::Null, number("0"), number("1E+2")])),
        ("duplicate", number("1")),
        ("duplicate", number("2")),
        (
            "object",
            object(vec![("z", Value::Bool(true)), ("a", Value::Bool(false))]),
        ),
    ]);

    let compact = stringify(&value);
    assert_eq!(
        parse(&compact).unwrap_or_else(|error| panic!("{error:?}\nJSON: {compact}")),
        value
    );
    let pretty = stringify_pretty(&value);
    assert_eq!(parse(&pretty).unwrap(), value);
    assert_eq!(stringify(&parse(&pretty).unwrap()), compact);
    assert_eq!(value.to_string(), compact);
    assert_eq!(format!("{value}"), compact);
}

#[test]
fn parse_error_display_and_error_trait_use_exact_messages() {
    let cases = [
        (ErrorKind::UnexpectedEnd, 4, "unexpected end of JSON input at byte 4"),
        (
            ErrorKind::UnexpectedCharacter,
            7,
            "unexpected character in JSON input at byte 7",
        ),
        (ErrorKind::InvalidEscape, 1, "invalid JSON string escape at byte 1"),
        (ErrorKind::InvalidUnicode, 2, "invalid JSON Unicode escape at byte 2"),
        (ErrorKind::InvalidNumber, 0, "invalid JSON number at byte 0"),
        (
            ErrorKind::TrailingCharacters,
            9,
            "trailing characters after JSON value at byte 9",
        ),
        (
            ErrorKind::DepthLimitExceeded,
            128,
            "maximum JSON nesting depth exceeded at byte 128",
        ),
    ];
    for (kind, offset, message) in cases {
        let error = ParseError { kind, offset };
        assert_eq!(error.to_string(), message);
        let as_error: &dyn std::error::Error = &error;
        assert!(as_error.source().is_none());
        let cloned = error.clone();
        assert_eq!(cloned, error);
    }
}

#[test]
fn deterministic_generated_nested_documents_roundtrip() {
    fn make_value(seed: usize, depth: usize) -> Value {
        if depth == 0 {
            return match seed % 6 {
                0 => Value::Null,
                1 => Value::Bool(seed % 2 == 0),
                2 => number(match seed % 4 {
                    0 => "-0",
                    1 => "12345678901234567890",
                    2 => "1.00E-0003",
                    _ => "42",
                }),
                3 => string(&format!("text {seed} \n 😀")),
                4 => array(vec![]),
                _ => object(vec![]),
            };
        }
        match seed % 3 {
            0 => array(
                (0..(seed % 4))
                    .map(|index| make_value(seed * 7 + index + 1, depth - 1))
                    .collect(),
            ),
            1 => Value::Object(
                (0..(seed % 4))
                    .map(|index| {
                        (
                            format!("k{index}"),
                            make_value(seed * 11 + index + 1, depth - 1),
                        )
                    })
                    .collect(),
            ),
            _ => make_value(seed + 1, depth - 1),
        }
    }

    for seed in 0..80 {
        let value = make_value(seed, 5);
        let compact = stringify(&value);
        assert_eq!(parse(&compact).unwrap(), value, "seed {seed}: {compact}");
        let pretty = stringify_pretty(&value);
        assert_eq!(parse(&pretty).unwrap(), value, "seed {seed}: {pretty}");
        assert_eq!(stringify(&parse(&pretty).unwrap()), compact);
    }
}
