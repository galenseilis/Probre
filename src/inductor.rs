//! Regex inductor integration (cross-cutting roadmap item).
//!
//! An *inductor* generates a regex from example strings. Probre can then use
//! that regex as the structural template for a probabilistic model. This module
//! provides:
//!
//! - [`Inductor`]: a pluggable trait for inductors.
//! - [`GrexInductor`]: adapter for the [`grex`](https://github.com/pemistahl/grex) CLI.
//! - [`RexpyInductor`]: adapter for the [`rexpy`](https://tdda.readthedocs.io/en/latest/rexpy-regex.html) Python package.
//! - [`normalize`]: map common dialect constructs into Probre's supported subset.
//! - [`induce_pattern`]: convenience function that induces and normalizes in one call.
//!
//! # Important
//!
//! The external tools are **optional**. Probre does not bundle them. The
//! adapters shell out to `grex` / `python3 -m rexpy` and return a descriptive
//! [`InductorError`] if the tool is not installed. You can always supply a
//! regex directly instead (bring-your-own-regex).
//!
//! # Example
//!
//! ```no_run
//! use probre::inductor::{GrexInductor, Inductor, induce_pattern, normalize};
//!
//! let examples = ["AB-12", "CD-34"];
//! // Requires the `grex` executable on PATH:
//! // let pattern = induce_pattern(&examples, &GrexInductor::default())?;
//! // For demonstration, normalize a hand-written inductor output:
//! let pattern = normalize(r"^(?i)^[a-z]{2}-\d{2}$").unwrap();
//! assert_eq!(pattern, "[a-zA-Z]{2}-\\d{2}");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::fmt;
use std::io::Write;
use std::process::{Command, Stdio};

/// Errors produced by inductor adapters and pattern normalization.
#[derive(Debug)]
pub enum InductorError {
    /// The external inductor executable could not be started.
    Spawn {
        /// Tool name (e.g. `grex` or `python3`).
        tool: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// The inductor exited with a non-zero status.
    Failed {
        /// Tool name.
        tool: String,
        /// Process exit status, if available.
        status: Option<i32>,
        /// Captured standard error.
        stderr: String,
    },
    /// The inductor produced an empty pattern.
    EmptyOutput,
    /// The produced pattern could not be normalized into the supported subset.
    Unsupported(String),
}

impl fmt::Display for InductorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InductorError::Spawn { tool, source } => {
                write!(f, "could not start {tool}: {source}")
            }
            InductorError::Failed { tool, status, stderr } => {
                write!(f, "{tool} failed (status {status:?}): {}", stderr.trim())
            }
            InductorError::EmptyOutput => write!(f, "inductor produced no pattern"),
            InductorError::Unsupported(msg) => write!(f, "unsupported regex construct: {msg}"),
        }
    }
}

impl std::error::Error for InductorError {}

/// A pluggable regex inductor.
pub trait Inductor {
    /// Human-readable name of the inductor.
    fn name(&self) -> &str;

    /// Generate a regex pattern from example strings.
    ///
    /// The returned string may use dialect-specific syntax; callers should run
    /// it through [`normalize`] before handing it to a Probre model.
    fn induce(&self, strings: &[&str]) -> Result<String, InductorError>;
}

/// Adapter for the `grex` CLI.
///
/// `grex` reads one example per line from stdin and prints a regex. This
/// adapter passes `--verbose` off and uses a single-line regex by default.
#[derive(Debug, Clone)]
pub struct GrexInductor {
    /// Path/name of the `grex` executable.
    pub executable: String,
    /// Extra command-line arguments (e.g. `vec!["--digits"]`).
    pub extra_args: Vec<String>,
}

impl Default for GrexInductor {
    fn default() -> Self {
        Self {
            executable: "grex".to_string(),
            extra_args: Vec::new(),
        }
    }
}

impl GrexInductor {
    /// Create an adapter using a specific executable path.
    pub fn new(executable: impl Into<String>) -> Self {
        Self {
            executable: executable.into(),
            extra_args: Vec::new(),
        }
    }
}

impl Inductor for GrexInductor {
    fn name(&self) -> &str { "grex" }

    fn induce(&self, strings: &[&str]) -> Result<String, InductorError> {
        let mut child = Command::new(&self.executable)
            .args(&self.extra_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| InductorError::Spawn {
                tool: self.executable.clone(),
                source,
            })?;

        {
            let stdin = child.stdin.as_mut().expect("stdin was piped");
            let mut writer = std::io::BufWriter::new(stdin);
            for s in strings {
                writeln!(writer, "{s}").map_err(|source| InductorError::Spawn {
                    tool: self.executable.clone(),
                    source,
                })?;
            }
        }

        let output = child.wait_with_output().map_err(|source| InductorError::Spawn {
            tool: self.executable.clone(),
            source,
        })?;
        if !output.status.success() {
            return Err(InductorError::Failed {
                tool: self.executable.clone(),
                status: output.status.code(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }
        let pattern = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if pattern.is_empty() {
            return Err(InductorError::EmptyOutput);
        }
        Ok(pattern)
    }
}

/// Adapter for the Python `rexpy` package.
///
/// `rexpy` is invoked as `python3 -m rexpy` with one example per line on stdin.
#[derive(Debug, Clone)]
pub struct RexpyInductor {
    /// Python executable (default `python3`).
    pub executable: String,
}

impl Default for RexpyInductor {
    fn default() -> Self {
        Self { executable: "python3".to_string() }
    }
}

impl RexpyInductor {
    /// Create an adapter using a specific Python executable.
    pub fn new(executable: impl Into<String>) -> Self {
        Self { executable: executable.into() }
    }
}

impl Inductor for RexpyInductor {
    fn name(&self) -> &str { "rexpy" }

    fn induce(&self, strings: &[&str]) -> Result<String, InductorError> {
        let mut child = Command::new(&self.executable)
            .args(["-c", REXPY_SNIPPET])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| InductorError::Spawn {
                tool: self.executable.clone(),
                source,
            })?;

        {
            let stdin = child.stdin.as_mut().expect("stdin was piped");
            let mut writer = std::io::BufWriter::new(stdin);
            for s in strings {
                writeln!(writer, "{s}").map_err(|source| InductorError::Spawn {
                    tool: self.executable.clone(),
                    source,
                })?;
            }
        }

        let output = child.wait_with_output().map_err(|source| InductorError::Spawn {
            tool: self.executable.clone(),
            source,
        })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            if stderr.contains("No module named rexpy") || stderr.contains("ModuleNotFoundError") {
                return Err(InductorError::Unsupported(
                    "rexpy is not installed (pip install rexpy)".to_string(),
                ));
            }
            return Err(InductorError::Failed {
                tool: "rexpy".to_string(),
                status: output.status.code(),
                stderr,
            });
        }
        let pattern = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if pattern.is_empty() {
            return Err(InductorError::EmptyOutput);
        }
        Ok(pattern)
    }
}

const REXPY_SNIPPET: &str = "\
import sys, rexpy
lines = [line.rstrip('\\n') for line in sys.stdin if line.strip()]
print(rexpy.extract(lines).to_regex())
";

/// Induce a pattern with the given inductor and normalize it.
pub fn induce_pattern<I: Inductor + ?Sized>(
    strings: &[&str],
    inductor: &I,
) -> Result<String, InductorError> {
    let raw = inductor.induce(strings)?;
    normalize(&raw)
}

/// Induce a template from examples and fit an AST model in one call.
///
/// This is the "induce then model" convenience from the roadmap. It shells out
/// to the given inductor, normalizes the generated regex, and fits a
/// [`ProbabilisticRegex`](crate::ProbabilisticRegex) on the same examples.
pub fn from_examples_ast<I: Inductor + ?Sized>(
    strings: &[&str],
    inductor: &I,
) -> Result<crate::ProbabilisticRegex, InductorError> {
    let pattern = induce_pattern(strings, inductor)?;
    let mut model = crate::ProbabilisticRegex::new(&pattern)
        .map_err(|e| InductorError::Unsupported(e.to_string()))?;
    model.fit_strs(strings);
    Ok(model)
}

/// Induce a template from examples and fit a PFA model in one call.
pub fn from_examples_pfa<I: Inductor + ?Sized>(
    strings: &[&str],
    inductor: &I,
) -> Result<crate::Pfa, InductorError> {
    let pattern = induce_pattern(strings, inductor)?;
    let mut pfa = crate::Pfa::new(&pattern)
        .map_err(|e| InductorError::Unsupported(e.to_string()))?;
    pfa.fit(strings);
    Ok(pfa)
}

/// Induce a template from examples and fit a hybrid model in one call.
pub fn from_examples_hybrid<I: Inductor + ?Sized>(
    strings: &[&str],
    inductor: &I,
) -> Result<crate::HybridModel, InductorError> {
    let pattern = induce_pattern(strings, inductor)?;
    crate::HybridModel::new(&pattern, strings)
        .map_err(|e| InductorError::Unsupported(e.to_string()))
}

/// Normalize common regex dialect constructs into Probre's supported subset.
///
/// Currently handles:
/// - leading `^` / trailing `$` anchors (stripped; Probre matches full strings)
/// - inline `(?i)` case-insensitive flag (expanded into `[a-zA-Z]`-style classes)
/// - `\A` / `\z` anchors (mapped to `^` / `$`, then stripped)
/// - POSIX character classes `[[:alpha:]]`, `[[:digit:]]`, `[[:alnum:]]`
/// - `(?<name>...)` named groups (rewritten to `(?P<name>...)`)
/// - `(?P=name)` backreferences (rejected with a clear error)
///
/// Unsupported constructs (lookaround, backreferences, Unicode properties,
/// lazy quantifiers) produce an [`InductorError::Unsupported`] error rather
/// than silently changing meaning.
pub fn normalize(pattern: &str) -> Result<String, InductorError> {
    let mut p = pattern.trim().to_string();

    // Reject constructs we cannot faithfully represent.
    for marker in ["(?=", "(?!", "(?<=", "(?<!", "\\1", "\\2", "\\p{", "\\P{"] {
        if p.contains(marker) {
            return Err(InductorError::Unsupported(format!(
                "construct {marker:?} is not supported"
            )));
        }
    }
    if p.contains("(?P=") {
        return Err(InductorError::Unsupported("backreferences are not supported".into()));
    }

    // Expand inline case-insensitive flag. This is a pragmatic expansion for
    // ASCII letters; full Unicode case folding is out of scope.
    if p.contains("(?i)") {
        p = p.replace("(?i)", "");
        p = expand_case_insensitive(&p);
    }

    // POSIX classes.
    p = p
        .replace("[[:alpha:]]", "[a-zA-Z]")
        .replace("[[:digit:]]", "[0-9]")
        .replace("[[:alnum:]]", "[a-zA-Z0-9]")
        .replace("[[:space:]]", "[ \\t\\r\\n]")
        .replace("[[:upper:]]", "[A-Z]")
        .replace("[[:lower:]]", "[a-z]");

    // Python-style named groups: (?<name>...) -> (?P<name>...).
    p = rewrite_angle_named_groups(&p);

    // Alternate anchors.
    p = p.replace("\\A", "^").replace("\\z", "$").replace("\\Z", "$");

    // Strip full-string anchors. Probre always matches the whole string.
    // Inductors sometimes emit more than one (e.g. `^(?i)^abc$`).
    while p.starts_with('^') {
        p = p[1..].to_string();
    }
    while p.ends_with('$') && !p.ends_with("\\$") {
        p.pop();
    }

    // Validate that Probre can parse the result.
    crate::parser::parse(&p)
        .map_err(|e| InductorError::Unsupported(e.to_string()))?;
    Ok(p)
}

fn expand_case_insensitive(pattern: &str) -> String {
    // Expand ASCII ranges/classes inside brackets and bare letter runs.
    let mut out = String::new();
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            // Find closing bracket (no nested brackets in our supported subset).
            let start = i;
            i += 1;
            while i < chars.len() && chars[i] != ']' {
                i += 1;
            }
            if i < chars.len() {
                let class: String = chars[start..=i].iter().collect();
                out.push_str(&expand_class_case(&class));
                i += 1;
            } else {
                out.push('[');
            }
        } else if chars[i] == '\\' && i + 1 < chars.len() {
            // Preserve escape sequences (\d, \w, \., etc.) verbatim.
            out.push(chars[i]);
            out.push(chars[i + 1]);
            i += 2;
        } else if chars[i].is_ascii_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            out.push('[');
            for c in word.chars() {
                out.push(c);
                out.push(c.to_ascii_uppercase());
            }
            out.push(']');
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn expand_class_case(class: &str) -> String {
    // For a class like [a-z] or [abc], add uppercase counterparts.
    let inner = &class[1..class.len().saturating_sub(1)];
    if inner.contains("A-Z") || inner.contains("a-zA-Z") {
        return class.to_string();
    }
    let mut expanded = String::from("[");
    if inner.starts_with('^') {
        expanded.push('^');
    }
    let body = inner.strip_prefix('^').unwrap_or(inner);
    // Ranges: add the uppercase range too.
    let bytes: Vec<char> = body.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        if i + 2 < bytes.len() && bytes[i + 1] == '-' {
            let lo = bytes[i];
            let hi = bytes[i + 2];
            expanded.push(lo);
            expanded.push('-');
            expanded.push(hi);
            if lo.is_ascii_lowercase() && hi.is_ascii_lowercase() {
                expanded.push(lo.to_ascii_uppercase());
                expanded.push('-');
                expanded.push(hi.to_ascii_uppercase());
            }
            i += 3;
        } else {
            let c = bytes[i];
            expanded.push(c);
            if c.is_ascii_lowercase() {
                expanded.push(c.to_ascii_uppercase());
            } else if c.is_ascii_uppercase() {
                expanded.push(c.to_ascii_lowercase());
            }
            i += 1;
        }
    }
    expanded.push(']');
    expanded
}

fn rewrite_angle_named_groups(pattern: &str) -> String {
    let mut out = String::new();
    let mut rest = pattern;
    while let Some(pos) = rest.find("(?<") {
        out.push_str(&rest[..pos]);
        rest = &rest[pos + 3..];
        if let Some(end) = rest.find('>') {
            out.push_str("(?P<");
            out.push_str(&rest[..=end]);
            rest = &rest[end + 1..];
        } else {
            out.push_str("(?<");
            break;
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_strips_anchors() {
        assert_eq!(normalize("^abc$").unwrap(), "abc");
    }

    #[test]
    fn normalize_expands_inline_case_flag() {
        assert_eq!(normalize("(?i)^abc$").unwrap(), "[aAbBcC]");
    }

    #[test]
    fn normalize_maps_posix_classes() {
        assert_eq!(normalize("^[[:alpha:]]+[[:digit:]]$").unwrap(), "[a-zA-Z]+[0-9]");
    }

    #[test]
    fn normalize_rewrites_named_groups() {
        assert_eq!(normalize("(?<year>[0-9]{4})").unwrap(), "(?P<year>[0-9]{4})");
    }

    #[test]
    fn normalize_rejects_lookahead() {
        assert!(matches!(
            normalize("a(?=b)"),
            Err(InductorError::Unsupported(_))
        ));
    }

    #[test]
    fn normalize_accepts_supported_syntax() {
        // Already-supported patterns pass through unchanged.
        assert_eq!(normalize("[A-Z]{2}-\\d{3}").unwrap(), "[A-Z]{2}-\\d{3}");
    }
}
