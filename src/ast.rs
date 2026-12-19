//! Abstract syntax tree (AST) for the supported regex subset.
//!
//! The parser ([`crate::parser::parse`]) produces this AST, and the probabilistic
//! model ([`crate::model::ProbabilisticRegex`]) learns parameters over its
//! choice points (alternations, repetitions, character classes).

/// A node in a parsed regex template.
///
/// This enum intentionally represents only the regex subset supported by Probre.
/// Unsupported constructs (backreferences, lookaround, etc.) are rejected by the
/// parser.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Node {
    /// A literal sequence of characters that must match exactly.
    Literal(String),
    /// A character class such as `[A-Z]`, `\d`, or `[^abc]`.
    ///
    /// `chars` contains the concrete set of characters that may be emitted.
    /// For negated classes, the parser expands the class against a printable
    /// ASCII/whitespace universe so the model has an explicit emission domain.
    CharClass {
        /// Characters allowed by this class.
        chars: Vec<char>,
        /// Whether the original class was negated (`[^...]` / `\D` / `\W` / `\S`).
        negated: bool,
        /// Human-readable label (e.g. `[...]`, `[^...]`).
        label: String,
    },
    /// The wildcard `.` (matches any single char except newline in this model).
    AnyChar,
    /// An empty node (used for empty alternatives/sequences).
    Empty,
    /// Concatenation of nodes.
    Sequence(Vec<Node>),
    /// Alternation (`a|b|c`).
    Alternation(Vec<Node>),
    /// Repetition (`?`, `*`, `+`, `{m}`, `{m,n}`, `{m,}`).
    Repeat {
        /// The node being repeated.
        child: Box<Node>,
        /// Minimum repetitions.
        min: usize,
        /// Maximum repetitions (`None` means unbounded in the regex).
        max: Option<usize>,
    },
    /// A grouped subexpression.
    Group {
        /// The grouped node.
        child: Box<Node>,
        /// Optional capture name (for `(?P<name>...)`).
        name: Option<String>,
    },
}
