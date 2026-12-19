//! Regex parser for the subset supported by Pregex.
//!
//! The parser converts a regex pattern string into an [`Node`] AST. The AST is
//! then used by [`crate::model::ProbabilisticRegex`] as a structural template.
//!
//! # Supported syntax
//!
//! - Literals and escaped literals (`\(`, `\.`, `\\`, ...)
//! - Wildcard: `.` (matches any char except `\n`)
//! - Character classes: `[abc]`, `[a-z]`, `[^abc]`, with escapes inside
//! - Shorthand classes: `\d \w \s \D \W \S`
//! - Escapes: `\n \t \r`
//! - Grouping: `(...)`, non-capturing `(?:...)`, named `(?P<name>...)`
//! - Alternation: `a|b`
//! - Quantifiers: `?`, `*`, `+`, `{m}`, `{m,}`, `{m,n}`
//! - Anchors: `^`, `$` (accepted as boundaries; structural matching is anchored)
//!
//! # Not supported (MVP)
//!
//! Backreferences, lookaround, inline flags, Unicode properties (`\p{...}`),
//! lazy/possessive quantifiers, and other full-PCRE features.

use crate::ast::Node;
use std::fmt;

/// Error returned when a regex pattern cannot be parsed by the MVP parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// Human-readable error message.
    pub message: String,
    /// Byte/char index (in chars) near where the error was detected.
    pub pos: usize,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "parse error at {}: {}", self.pos, self.message)
    }
}
impl std::error::Error for ParseError {}

type PResult<T> = Result<T, ParseError>;

fn err(msg: impl Into<String>, pos: usize) -> ParseError {
    ParseError { message: msg.into(), pos }
}

/// Returns ASCII digits `0-9`.
pub fn digits() -> Vec<char> { ('0'..='9').collect() }
/// Returns ASCII lowercase letters `a-z`.
pub fn lower() -> Vec<char> { ('a'..='z').collect() }
/// Returns ASCII uppercase letters `A-Z`.
pub fn upper() -> Vec<char> { ('A'..='Z').collect() }
/// Returns word characters `[A-Za-z0-9_]`.
pub fn word_chars() -> Vec<char> {
    let mut v: Vec<char> = lower().into_iter().chain(upper()).chain(digits()).chain(['_']).collect();
    v.sort();
    v.dedup();
    v
}
/// Returns common whitespace characters.
pub fn space_chars() -> Vec<char> { vec![' ', '\t', '\n', '\r', '\x0c', '\x0b'] }
/// Returns printable ASCII chars (space through `~`).
pub fn printable_ascii() -> Vec<char> { (32u8..127u8).map(|c| c as char).collect() }
/// Default domain for `.` (printable ASCII except newline).
pub fn any_default() -> Vec<char> { printable_ascii().into_iter().filter(|&c| c != '\n').collect() }

fn complement(base: &[char]) -> Vec<char> {
    let mut universe = printable_ascii();
    for c in space_chars() { if !universe.contains(&c) { universe.push(c); } }
    universe.sort();
    universe.dedup();
    universe.into_iter().filter(|c| !base.contains(c)).collect()
}

struct Parser {
    src: Vec<char>,
    i: usize,
}

impl Parser {
    fn new(s: &str) -> Self { Self { src: s.chars().collect(), i: 0 } }
    fn eof(&self) -> bool { self.i >= self.src.len() }
    fn peek(&self) -> Option<char> { self.src.get(self.i).copied() }
    fn peek_at(&self, off: usize) -> Option<char> { self.src.get(self.i + off).copied() }
    fn take(&mut self) -> PResult<char> {
        let c = self.peek().ok_or_else(|| err("unexpected end of regex", self.i))?;
        self.i += 1;
        Ok(c)
    }

    fn parse(&mut self) -> PResult<Node> {
        let node = self.parse_alternation()?;
        if !self.eof() {
            return Err(err(format!("unexpected character {:?}", self.peek().unwrap()), self.i));
        }
        Ok(node)
    }

    fn parse_alternation(&mut self) -> PResult<Node> {
        let mut opts = vec![self.parse_sequence()?];
        while self.peek() == Some('|') {
            self.take()?;
            opts.push(self.parse_sequence()?);
        }
        if opts.len() == 1 { Ok(opts.remove(0)) } else { Ok(Node::Alternation(opts)) }
    }

    fn parse_sequence(&mut self) -> PResult<Node> {
        let mut parts: Vec<Node> = Vec::new();
        while !self.eof() && self.peek() != Some(')') && self.peek() != Some('|') {
            if matches!(self.peek(), Some('^') | Some('$')) {
                self.take()?; // anchors: boundary markers, ignored in structure
                continue;
            }
            let atom = self.parse_atom()?;
            let atom = self.parse_quantifier(atom)?;
            parts.push(atom);
        }
        Ok(match parts.len() {
            0 => Node::Empty,
            1 => parts.remove(0),
            _ => Node::Sequence(parts),
        })
    }

    fn parse_atom(&mut self) -> PResult<Node> {
        let ch = self.peek().ok_or_else(|| err("unexpected end of regex", self.i))?;
        match ch {
            '.' => { self.take()?; Ok(Node::AnyChar) }
            '(' => self.parse_group(),
            '[' => self.parse_char_class(),
            '\\' => self.parse_escape_atom(),
            '*' | '+' | '?' | '{' => Err(err(format!("unexpected quantifier {ch:?}"), self.i)),
            ')' | '|' => Err(err(format!("unexpected {ch:?}"), self.i)),
            _ => { self.take()?; Ok(Node::Literal(ch.to_string())) }
        }
    }

    fn parse_group(&mut self) -> PResult<Node> {
        self.take()?; // (
        let mut name: Option<String> = None;
        if self.peek() == Some('?') {
            if self.peek_at(1) == Some(':') { self.i += 2; }
            else if self.peek_at(1) == Some('P') && self.peek_at(2) == Some('<') {
                self.i += 3;
                let start = self.i;
                while self.peek().map(|c| c != '>').unwrap_or(false) { self.i += 1; }
                if self.peek() != Some('>') { return Err(err("unterminated group name", start)); }
                name = Some(self.src[start..self.i].iter().collect());
                self.i += 1; // >
            } else {
                return Err(err("unsupported group syntax", self.i));
            }
        }
        let child = self.parse_alternation()?;
        if self.peek() != Some(')') { return Err(err("unterminated group", self.i)); }
        self.take()?;
        Ok(Node::Group { child: Box::new(child), name })
    }

    fn parse_escape_atom(&mut self) -> PResult<Node> {
        self.take()?; // \
        let ch = self.take()?;
        Ok(match ch {
            'd' => Node::CharClass { chars: digits(), negated: false, label: "\\d".into() },
            'w' => Node::CharClass { chars: word_chars(), negated: false, label: "\\w".into() },
            's' => Node::CharClass { chars: space_chars(), negated: false, label: "\\s".into() },
            'D' => { let b = digits(); Node::CharClass { chars: complement(&b), negated: true, label: "\\D".into() } }
            'W' => { let b = word_chars(); Node::CharClass { chars: complement(&b), negated: true, label: "\\W".into() } }
            'S' => { let b = space_chars(); Node::CharClass { chars: complement(&b), negated: true, label: "\\S".into() } }
            'n' => Node::Literal("\n".into()),
            't' => Node::Literal("\t".into()),
            'r' => Node::Literal("\r".into()),
            other => Node::Literal(other.to_string()),
        })
    }

    fn parse_char_class(&mut self) -> PResult<Node> {
        self.take()?; // [
        let mut negated = false;
        if self.peek() == Some('^') { negated = true; self.take()?; }
        let mut chars: Vec<char> = Vec::new();
        let mut first = true;
        loop {
            if self.eof() { return Err(err("unterminated character class", self.i)); }
            let ch = self.peek().unwrap();
            if ch == ']' && !first { self.take()?; break; }
            if ch == '\\' {
                self.take()?;
                let esc = self.take()?;
                match esc {
                    'd' => chars.extend(digits()),
                    'w' => chars.extend(word_chars()),
                    's' => chars.extend(space_chars()),
                    'D' => chars.extend(complement(&digits())),
                    'W' => chars.extend(complement(&word_chars())),
                    'S' => chars.extend(complement(&space_chars())),
                    'n' => chars.push('\n'),
                    't' => chars.push('\t'),
                    'r' => chars.push('\r'),
                    other => chars.push(other),
                }
                first = false;
                continue;
            }
            self.take()?; // ch
            if self.peek() == Some('-') && self.peek_at(1).map(|c| c != ']').unwrap_or(false) {
                self.take()?; // -
                let end = self.take()?;
                if (end as u32) < (ch as u32) {
                    return Err(err(format!("invalid character range {ch:?}-{end:?}"), self.i));
                }
                let mut c = ch as u32;
                let end_u = end as u32;
                while c <= end_u { if let Some(cc) = char::from_u32(c) { chars.push(cc); } c += 1; }
            } else {
                chars.push(ch);
            }
            first = false;
        }
        // dedupe preserve order
        let mut seen = std::collections::HashSet::new();
        let mut uniq: Vec<char> = Vec::new();
        for c in &chars { if seen.insert(*c) { uniq.push(*c); } }
        if negated {
            let mut universe = printable_ascii();
            for c in space_chars() { if !universe.contains(&c) { universe.push(c); } }
            universe.sort(); universe.dedup();
            uniq = universe.into_iter().filter(|c| !seen.contains(c)).collect();
        }
        let label = if negated { "[^...]".to_string() } else { "[...]".to_string() };
        Ok(Node::CharClass { chars: uniq, negated, label })
    }

    fn parse_quantifier(&mut self, node: Node) -> PResult<Node> {
        let ch = match self.peek() { Some(c) => c, None => return Ok(node) };
        match ch {
            '?' => { self.take()?; Ok(Node::Repeat { child: Box::new(node), min: 0, max: Some(1) }) }
            '*' => { self.take()?; Ok(Node::Repeat { child: Box::new(node), min: 0, max: None }) }
            '+' => { self.take()?; Ok(Node::Repeat { child: Box::new(node), min: 1, max: None }) }
            '{' => {
                self.take()?; // {
                let start = self.i;
                while self.peek().map(|c| c.is_ascii_digit()).unwrap_or(false) { self.i += 1; }
                if self.i == start { return Err(err("invalid quantifier", self.i)); }
                let m: usize = self.src[start..self.i].iter().collect::<String>().parse().map_err(|_| err("invalid quantifier", start))?;
                let mut n: Option<usize> = Some(m);
                if self.peek() == Some(',') {
                    self.take()?;
                    let s2 = self.i;
                    while self.peek().map(|c| c.is_ascii_digit()).unwrap_or(false) { self.i += 1; }
                    if self.i == s2 { n = None; } else {
                        n = Some(self.src[s2..self.i].iter().collect::<String>().parse().map_err(|_| err("invalid quantifier", s2))?);
                    }
                }
                if self.peek() != Some('}') { return Err(err("unterminated quantifier", self.i)); }
                self.take()?;
                if let Some(nv) = n { if nv < m { return Err(err("quantifier max < min", self.i)); } }
                Ok(Node::Repeat { child: Box::new(node), min: m, max: n })
            }
            _ => Ok(node),
        }
    }
}

/// Parse a regex pattern into an AST.
///
/// # Errors
///
/// Returns [`ParseError`] if the pattern uses unsupported syntax or is malformed.
///
/// # Examples
///
/// ```
/// use pregex::parser::parse;
///
/// let ast = parse("[A-Z]{2}-[0-9]{2}").unwrap();
/// assert!(format!("{ast:?}").contains("Sequence"));
/// ```
pub fn parse(pattern: &str) -> PResult<Node> {
    Parser::new(pattern).parse()
}
