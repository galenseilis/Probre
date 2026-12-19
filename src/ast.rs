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

impl Node {
    /// Render the AST as a Graphviz DOT graph.
    ///
    /// The output can be piped to `dot -Tsvg` or `dot -Tpng`.
    pub fn to_dot(&self) -> String {
        let mut out = String::from("digraph probre_ast {\n  rankdir=TB;\n  node [shape=box, style=rounded, fontname=\"Helvetica\"];\n");
        let mut next = 0usize;
        self.dot_walk(&mut out, &mut next, None);
        out.push_str("}\n");
        out
    }

    fn dot_walk(&self, out: &mut String, next: &mut usize, parent: Option<usize>) -> usize {
        let id = *next;
        *next += 1;
        let label = self.dot_label();
        out.push_str(&format!("  n{id} [label=\"{}\"];\n", escape_dot(&label)));
        if let Some(p) = parent {
            out.push_str(&format!("  n{p} -> n{id};\n"));
        }
        match self {
            Node::Sequence(parts) | Node::Alternation(parts) => {
                for p in parts { p.dot_walk(out, next, Some(id)); }
            }
            Node::Repeat { child, .. } | Node::Group { child, .. } => {
                child.dot_walk(out, next, Some(id));
            }
            Node::Literal(_) | Node::CharClass { .. } | Node::AnyChar | Node::Empty => {}
        }
        id
    }

    fn dot_label(&self) -> String {
        match self {
            Node::Literal(s) => format!("Literal({s:?})"),
            Node::CharClass { label, negated, chars } => {
                if *negated { format!("CharClass(negated {}, {} chars)", label, chars.len()) }
                else { format!("CharClass({}, {} chars)", label, chars.len()) }
            }
            Node::AnyChar => "AnyChar(.)".to_string(),
            Node::Empty => "Empty".to_string(),
            Node::Sequence(parts) => format!("Seq({})", parts.len()),
            Node::Alternation(parts) => format!("Alt({})", parts.len()),
            Node::Repeat { min, max, .. } => {
                let m = max.map(|v| v.to_string()).unwrap_or_else(|| "*".to_string());
                format!("Repeat({min},{m})")
            }
            Node::Group { name: Some(n), .. } => format!("Group(?P<{n}>)"),
            Node::Group { name: None, .. } => "Group".to_string(),
        }
    }

    /// Render the AST as a Mermaid flowchart.
    pub fn to_mermaid(&self) -> String {
        let mut out = String::from("flowchart TD\n");
        let mut next = 0usize;
        self.mermaid_walk(&mut out, &mut next, None);
        out
    }

    fn mermaid_walk(&self, out: &mut String, next: &mut usize, parent: Option<usize>) -> usize {
        let id = *next;
        *next += 1;
        let label = escape_mermaid(&self.dot_label());
        out.push_str(&format!("  n{id}[\"{label}\"]\n"));
        if let Some(p) = parent {
            out.push_str(&format!("  n{p} --> n{id}\n"));
        }
        match self {
            Node::Sequence(parts) | Node::Alternation(parts) => {
                for p in parts { p.mermaid_walk(out, next, Some(id)); }
            }
            Node::Repeat { child, .. } | Node::Group { child, .. } => {
                child.mermaid_walk(out, next, Some(id));
            }
            Node::Literal(_) | Node::CharClass { .. } | Node::AnyChar | Node::Empty => {}
        }
        id
    }
}

fn escape_dot(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn escape_mermaid(s: &str) -> String {
    s.replace('"', "'").replace('<', "&lt;").replace('>', "&gt;").replace('|', "/")
}
