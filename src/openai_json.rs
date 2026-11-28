//! Zero-dependency RFC-8259 JSON parser and lossless serializer.
//!
//! Designed for large multi-megabyte OpenAI chat-completion payloads (250K+ token
//! agentic prompts) with exact object key-order preservation for deterministic
//! prompt rendering and KV prefix caching.

use std::fmt;

const MAX_JSON_DEPTH: usize = 256;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub offset: usize,
    pub message: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON parse error at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for JsonError {}

impl From<JsonError> for String {
    fn from(e: JsonError) -> Self {
        e.to_string()
    }
}

impl JsonValue {
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(i) => Some(i),
            Self::Number(f) => {
                if f.is_finite()
                    && f.fract() == 0.0
                    && f >= (i64::MIN as f64)
                    && f < 9223372036854775808.0
                {
                    Some(f as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Int(i) if i >= 0 => Some(i as u64),
            Self::Number(f) => {
                if f.is_finite() && f.fract() == 0.0 && f >= 0.0 && f < 18446744073709551616.0 {
                    Some(f as u64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Int(i) => Some(i as f64),
            Self::Number(f) => Some(f),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|f| f as f32)
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    /// Looks up a key on a JSON object (last-key-wins if duplicates exist).
    #[inline]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(entries) => entries
                .iter()
                .rev()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v),
            _ => None,
        }
    }

    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    /// Serializes using Python/Jinja `tojson` default separators (`", "` and `": "`),
    /// matching HuggingFace `apply_chat_template` and `llama.cpp` `jinja::tojson` byte-for-byte.
    pub fn to_json_string_spaced(&self) -> String {
        let mut out = String::new();
        self.write_json_spaced(&mut out);
        out
    }

    pub fn write_json(&self, out: &mut String) {
        self.write_json_with_sep(out, ",", ":");
    }

    pub fn write_json_spaced(&self, out: &mut String) {
        self.write_json_with_sep(out, ", ", ": ");
    }

    fn write_json_with_sep(&self, out: &mut String, item_sep: &str, key_sep: &str) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(i) => {
                use std::fmt::Write as _;
                let _ = write!(out, "{}", i);
            }
            Self::Number(f) => {
                if !f.is_finite() {
                    out.push_str("null");
                } else if *f == 0.0 {
                    out.push_str("0.0");
                } else {
                    let s = f.to_string();
                    out.push_str(&s);
                    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                        out.push_str(".0");
                    }
                }
            }
            Self::String(s) => {
                out.push('"');
                write_json_escaped(s, out);
                out.push('"');
            }
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    item.write_json_with_sep(out, item_sep, key_sep);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    out.push('"');
                    write_json_escaped(k, out);
                    out.push('"');
                    out.push_str(key_sep);
                    v.write_json_with_sep(out, item_sep, key_sep);
                }
                out.push('}');
            }
        }
    }
}

/// Escapes a string's contents for embedding inside JSON quotes (without surrounding quotes).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    write_json_escaped(s, &mut out);
    out
}

/// Appends JSON-escaped contents of `s` (without surrounding quotes) into `out`.
pub fn write_json_escaped(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let esc: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0C => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1F => None, // handled below
            _ => {
                i += 1;
                continue;
            }
        };
        if i > start {
            out.push_str(&s[start..i]);
        }
        if let Some(seq) = esc {
            out.push_str(seq);
        } else {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            out.push_str("\\u00");
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        i += 1;
        start = i;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Parses a complete RFC-8259 JSON document.
pub fn parse_json(input: &str) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        src: input,
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("trailing characters after JSON value"));
    }
    Ok(val)
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn err(&self, msg: impl Into<String>) -> JsonError {
        JsonError {
            offset: self.pos,
            message: msg.into(),
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err("maximum JSON nesting depth exceeded"));
        }
        self.skip_ws();
        let b = self.peek().ok_or_else(|| self.err("unexpected end of input"))?;
        match b {
            b'n' => self.parse_null(),
            b't' => self.parse_true(),
            b'f' => self.parse_false(),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err(format!("unexpected byte 0x{:02x}", b))),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue, JsonError> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(self.err("expected 'null'"))
        }
    }

    fn parse_true(&mut self) -> Result<JsonValue, JsonError> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else {
            Err(self.err("expected 'true'"))
        }
    }

    fn parse_false(&mut self) -> Result<JsonValue, JsonError> {
        if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(self.err("expected 'false'"))
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        if self.peek() != Some(b'"') {
            return Err(self.err("expected '\"'"));
        }
        self.pos += 1;

        // Fast path: scan until '"' or '\' or control byte.
        let fast_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = self.src[fast_start..self.pos].to_string();
                self.pos += 1;
                return Ok(s);
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            self.pos += 1;
        }

        let mut out = String::from(&self.src[fast_start..self.pos]);
        loop {
            if self.pos >= self.bytes.len() {
                return Err(self.err("unterminated JSON string"));
            }
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.err(format!("unescaped control character 0x{:02x} in string", b)));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| self.err("unterminated escape sequence"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate: check if immediately followed by \uDC00..\uDFFF.
                            if self.pos + 6 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                let saved = self.pos;
                                self.pos += 2;
                                match self.parse_hex4() {
                                    Ok(low) if (0xDC00..=0xDFFF).contains(&low) => {
                                        let combined = 0x10000u32
                                            + (((code as u32 - 0xD800) << 10)
                                                | (low as u32 - 0xDC00));
                                        out.push(
                                            char::from_u32(combined).unwrap_or(char::REPLACEMENT_CHARACTER),
                                        );
                                    }
                                    _ => {
                                        // Not a valid low surrogate pair; rewind so the next escape is parsed normally.
                                        self.pos = saved;
                                        out.push(char::REPLACEMENT_CHARACTER);
                                    }
                                }
                            } else {
                                out.push(char::REPLACEMENT_CHARACTER);
                            }
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            // Lone low surrogate.
                            out.push(char::REPLACEMENT_CHARACTER);
                        } else {
                            out.push(char::from_u32(code as u32).unwrap_or(char::REPLACEMENT_CHARACTER));
                        }
                    }
                    _ => return Err(self.err(format!("invalid escape '\\{}'", esc as char))),
                }
            } else {
                let chunk_start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                out.push_str(&self.src[chunk_start..self.pos]);
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("incomplete \\uXXXX escape"));
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("invalid hex digit in \\uXXXX escape")),
            };
            val = (val << 4) | digit;
            self.pos += 1;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zeros are not allowed in JSON numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("expected digit in JSON number")),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in number exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let slice = &self.src[start..self.pos];
        if !is_float {
            if let Ok(i) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(i));
            }
        }
        let f = slice
            .parse::<f64>()
            .map_err(|_| self.err("invalid floating-point number"))?;
        if !f.is_finite() {
            return Err(self.err("number out of f64 range"));
        }
        Ok(JsonValue::Number(f))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_escapes_and_surrogate_pairs() {
        let raw = r#"{"esc":"\"\\\/\b\f\n\r\t","bmp":"\u0041\u03B1\u4e2d","emoji":"\uD83D\uDE00\uD83C\uDF89","crlf":"line1\r\n\r\nline2"}"#;
        let val = parse_json(raw).unwrap();
        assert_eq!(
            val.get("esc").and_then(|v| v.as_str()),
            Some("\"\\/\u{0008}\u{000C}\n\r\t")
        );
        assert_eq!(val.get("bmp").and_then(|v| v.as_str()), Some("Aα中"));
        assert_eq!(val.get("emoji").and_then(|v| v.as_str()), Some("😀🎉"));
        assert_eq!(
            val.get("crlf").and_then(|v| v.as_str()),
            Some("line1\r\n\r\nline2")
        );

        // Lossless round-trip serialization.
        let ser = val.to_json_string();
        let val2 = parse_json(&ser).unwrap();
        assert_eq!(val, val2);
    }

    #[test]
    fn test_lone_surrogates_do_not_panic() {
        let val = parse_json(r#"{"a":"\uD83Dabc","b":"\uD83D\u0041","c":"\uDE00"}"#).unwrap();
        assert_eq!(val.get("a").and_then(|v| v.as_str()), Some("\u{FFFD}abc"));
        assert_eq!(val.get("b").and_then(|v| v.as_str()), Some("\u{FFFD}A"));
        assert_eq!(val.get("c").and_then(|v| v.as_str()), Some("\u{FFFD}"));
    }

    #[test]
    fn test_nested_tool_arguments_and_embedded_code() {
        let code = "def merge(a, b):\r\n\r\n    return {\"k\": \"v\\n\\\"quoted\\\"\"}\n";
        let args_obj = JsonValue::Object(vec![
            ("path".to_string(), JsonValue::String("/workspace/app.py".to_string())),
            ("content".to_string(), JsonValue::String(code.to_string())),
            ("replace_all".to_string(), JsonValue::Bool(false)),
            ("offset".to_string(), JsonValue::Int(42)),
            ("ratio".to_string(), JsonValue::Number(0.75)),
        ]);
        let args_json_str = args_obj.to_json_string();
        let outer = JsonValue::Object(vec![(
            "function".to_string(),
            JsonValue::Object(vec![
                ("name".to_string(), JsonValue::String("write_file".to_string())),
                ("arguments".to_string(), JsonValue::String(args_json_str.clone())),
            ]),
        )]);
        let wire = outer.to_json_string();
        let decoded_outer = parse_json(&wire).unwrap();
        let decoded_args_str = decoded_outer
            .get("function")
            .unwrap()
            .get("arguments")
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(decoded_args_str, args_json_str);
        let decoded_args = parse_json(decoded_args_str).unwrap();
        assert_eq!(decoded_args, args_obj);
        assert_eq!(decoded_args.get("content").unwrap().as_str().unwrap(), code);
    }

    #[test]
    fn test_key_order_preserved_and_numbers() {
        let raw = r#"{"z":1,"a":-42,"m":0,"f":1.5e-2,"big":9223372036854775807,"huge":99999999999999999999999,"b":true,"n":null}"#;
        let val = parse_json(raw).unwrap();
        let keys: Vec<&str> = val
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(keys, vec!["z", "a", "m", "f", "big", "huge", "b", "n"]);
        assert_eq!(val.get("z"), Some(&JsonValue::Int(1)));
        assert_eq!(val.get("a"), Some(&JsonValue::Int(-42)));
        assert_eq!(val.get("m"), Some(&JsonValue::Int(0)));
        assert!((val.get("f").unwrap().as_f64().unwrap() - 0.015).abs() < 1e-12);
        assert_eq!(val.get("big"), Some(&JsonValue::Int(i64::MAX)));
        assert!(matches!(val.get("huge"), Some(JsonValue::Number(_))));
        assert_eq!(val.get("b"), Some(&JsonValue::Bool(true)));
        assert_eq!(val.get("n"), Some(&JsonValue::Null));

        // Deterministic serialization preserves exact key order.
        let ser = val.to_json_string();
        assert!(ser.starts_with(r#"{"z":1,"a":-42,"m":0,"f":"#));
    }

    #[test]
    fn test_large_multimegabyte_payload_and_large_array() {
        // Simulate a ~2 MiB prompt with 2,000 array elements and tricky embedded quotes/newlines.
        let chunk = "line 1: \"hello\" \\ path/to/file\r\n\r\n\tindented\n";
        let mut big_text = String::with_capacity(2 * 1024 * 1024);
        for _ in 0..40_000 {
            big_text.push_str(chunk);
        }
        let mut arr = Vec::with_capacity(2000);
        for i in 0..2000 {
            arr.push(JsonValue::Int(i));
        }
        let doc = JsonValue::Object(vec![
            ("prompt".to_string(), JsonValue::String(big_text.clone())),
            ("ids".to_string(), JsonValue::Array(arr)),
        ]);
        let wire = doc.to_json_string();
        assert!(wire.len() > 2_000_000);
        let parsed = parse_json(&wire).unwrap();
        assert_eq!(parsed.get("prompt").unwrap().as_str().unwrap(), big_text);
        assert_eq!(parsed.get("ids").unwrap().as_array().unwrap().len(), 2000);
        assert_eq!(
            parsed.get("ids").unwrap().as_array().unwrap()[1999],
            JsonValue::Int(1999)
        );
    }

    #[test]
    fn test_invalid_json_rejected() {
        assert!(parse_json("").is_err());
        assert!(parse_json("01").is_err());
        assert!(parse_json("[1, 2,]").is_err());
        assert!(parse_json("{\"a\":1,}").is_err());
        assert!(parse_json("\"raw\nnewline\"").is_err());
        assert!(parse_json("\"bad\\u123Z\"").is_err());
        assert!(parse_json("{\"a\":1} extra").is_err());
        assert!(parse_json("1.").is_err());
        assert!(parse_json("1e+").is_err());
        let deep = "[".repeat(300) + &"]".repeat(300);
        assert!(parse_json(&deep).is_err());
    }
}
