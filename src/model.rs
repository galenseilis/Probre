//! Probabilistic regex model.
//!
//! This module implements the MVP model: a regex AST is used as a template, and
//! probabilities are learned for choice points in that template.
//!
//! ## Model semantics
//!
//! - **Alternation** (`a|b`): categorical distribution over branches.
//! - **Repetition** (`x{m,n}`, `*`, `+`, `?`): categorical distribution over
//!   repetition counts in the represented range.
//! - **Char class / `.`**: categorical distribution over allowed characters.
//! - **Literals / sequence / group**: structural; no learned choice.
//!
//! ## Training
//!
//! [`ProbabilisticRegex::fit_strs`] counts choices from a full parse derivation
//! for each matching example string. For ambiguous strings, it selects the
//! max-likelihood derivation under current parameters (MVP behavior). Counts are
//! smoothed with `alpha`.
//!
//! ## Scoring
//!
//! [`ProbabilisticRegex::log_prob`] sums probabilities over all full derivations
//! (log-sum-exp). Unmatched strings have probability 0 / log-prob `-inf`.
//!
//! ## Limits (MVP)
//!
//! - Unbounded repeats are capped by [`DEFAULT_UNBOUNDED_CAP`] for parameterization.
//! - Training uses max-likelihood derivation, not full EM/forward-backward.
//! - The supported regex subset is defined by [`crate::parser`].

use crate::ast::Node;
use crate::parser::{any_default, parse, ParseError};
use rand::distributions::WeightedIndex;
use rand::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;

/// Default cap used when parameterizing unbounded quantifiers (`*`, `+`, `{m,}`).
///
/// The regex language itself may be unbounded, but the MVP model needs a finite
/// parameter domain for repeat counts. Counts above the cap are not represented.
pub const DEFAULT_UNBOUNDED_CAP: usize = 32;
const TINY: f64 = 1e-12;

/// Summary statistics from the last [`ProbabilisticRegex::fit_strs`] call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitStats {
    /// Number of input strings provided to fitting.
    pub n_strings: usize,
    /// Number of strings that matched the regex template and contributed counts.
    pub n_matched: usize,
    /// Number of strings that did not match the regex template.
    pub n_unmatched: usize,
}

/// One explained choice in the most probable derivation of a string.
#[derive(Debug, Clone, PartialEq)]
pub struct ExplainEvent {
    /// AST node type that made the choice (e.g. `Alternation`, `Repeat`, `CharClass`).
    pub node: String,
    /// Kind of choice: `alt`, `repeat`, or `char`.
    pub kind: String,
    /// The chosen value (alternative index, repetition count, or emitted char).
    pub value: String,
    /// Probability of this choice under the fitted model.
    pub prob: f64,
    /// Natural log of `prob`.
    pub log_prob: f64,
}

/// Explanation of how a string is scored by the model.
#[derive(Debug, Clone, PartialEq)]
pub struct Explanation {
    /// The input string.
    pub string: String,
    /// Whether the string matched the regex template.
    pub matched: bool,
    /// Total log-probability (sum over all derivations).
    pub log_prob: f64,
    /// Total probability (0.0 if unmatched).
    pub prob: f64,
    /// Events from the most probable derivation (empty if unmatched).
    pub events: Vec<ExplainEvent>,
}

/// The kind of choice made at a single AST node during a derivation.
///
/// These events form the full derivation tree/trace for a matched string. Group
/// markers (`GroupStart`/`GroupEnd`) carry no probability mass but make named
/// field spans visible in the derivation.
#[derive(Debug, Clone, PartialEq)]
pub enum DerivationEventKind {
    /// An alternation chose branch `index` (0-based).
    Alt(usize),
    /// A repetition chose to repeat `count` times.
    Repeat(usize),
    /// A character class or wildcard emitted `char`.
    Char(char),
    /// A named group started at byte/char offset `start` (in chars).
    GroupStart(String, usize),
    /// A named group ended at char offset `end` (exclusive, in chars).
    GroupEnd(String, usize),
}

/// A single event in a derivation of a string through the regex template.
///
/// `node_id` is the index of the AST node (preorder) that produced the event.
/// It is stable for a given compiled pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivationEvent {
    /// Preorder index of the AST node that made this choice.
    pub node_id: usize,
    /// The choice made at this node.
    pub kind: DerivationEventKind,
}

/// A complete derivation of a string under the model.
///
/// A single string can have multiple derivations when the regex is ambiguous
/// (for example `(a|aa)+` can derive `"aaa"` in more than one way). Each
/// derivation has its own probability; the total string probability is the sum
/// over all derivations.
#[derive(Debug, Clone)]
pub struct Derivation {
    /// Natural log-probability of this derivation.
    pub log_prob: f64,
    /// Probability of this derivation (`exp(log_prob)`).
    pub prob: f64,
    /// The sequence of choice events in this derivation, in traversal order.
    /// Includes group markers.
    pub events: Vec<DerivationEvent>,
}

/// Errors produced by Probre.
#[derive(Debug)]
pub enum ProbreError {
    /// The regex pattern could not be parsed.
    Parse(ParseError),
}

/// Errors produced while serializing or deserializing a model.
#[derive(Debug)]
pub enum ModelFileError {
    /// JSON serialization/deserialization failed.
    Json(serde_json::Error),
    /// The serialized model was structurally invalid.
    Invalid(String),
}

impl fmt::Display for ModelFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelFileError::Json(e) => write!(f, "serialization error: {e}"),
            ModelFileError::Invalid(msg) => write!(f, "invalid model file: {msg}"),
        }
    }
}
impl std::error::Error for ModelFileError {}
impl From<serde_json::Error> for ModelFileError {
    fn from(e: serde_json::Error) -> Self { ModelFileError::Json(e) }
}

impl fmt::Display for ProbreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self { ProbreError::Parse(e) => write!(f, "{e}") }
    }
}
impl std::error::Error for ProbreError {}
impl From<ParseError> for ProbreError {
    fn from(e: ParseError) -> Self { ProbreError::Parse(e) }
}

#[derive(Debug, Clone, Default)]
struct NodeParams {
    alt: BTreeMap<usize, f64>,
    repeat: BTreeMap<usize, f64>,
    chars: BTreeMap<char, f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct NodeCounts {
    alt: BTreeMap<usize, f64>,
    repeat: BTreeMap<usize, f64>,
    chars: BTreeMap<char, f64>,
}

// Internal derivation events use the public types directly (one source of truth).
type Event = DerivationEvent;
type EventKind = DerivationEventKind;

/// A probabilistic model built from a regex template.
///
/// The regex is parsed into an AST. The model assigns learnable probabilities to
/// template choice points:
///
/// - [`Node::Alternation`]: categorical distribution over alternatives
/// - [`Node::Repeat`]: categorical distribution over repetition counts
/// - [`Node::CharClass`] / [`Node::AnyChar`]: categorical distribution over chars
///
/// After [`fit_strs`](Self::fit_strs), probabilities are smoothed with `alpha`
/// (Laplace/additive smoothing), so valid choices remain non-zero.
#[derive(Debug, Clone)]
pub struct ProbabilisticRegex {
    /// Original regex pattern.
    pub pattern: String,
    nodes: Vec<Node>, // indexed by node_id (preorder)
    params: Vec<NodeParams>,
    counts: Vec<NodeCounts>,
    alpha: f64,
    unbounded_cap: usize,
    /// Statistics from the most recent fit.
    pub stats: FitStats,
}

fn smooth_probs_usize(counts: &BTreeMap<usize, f64>, keys: &[usize], alpha: f64) -> BTreeMap<usize, f64> {
    let total: f64 = keys.iter().map(|k| counts.get(k).copied().unwrap_or(0.0)).sum::<f64>() + alpha * keys.len() as f64;
    let mut out = BTreeMap::new();
    if total <= 0.0 {
        let p = 1.0 / (keys.len().max(1) as f64);
        for &k in keys { out.insert(k, p); }
        return out;
    }
    for &k in keys { out.insert(k, (counts.get(&k).copied().unwrap_or(0.0) + alpha) / total); }
    out
}
fn bar(p: f64) -> String {
    let width = (p.clamp(0.0, 1.0) * 30.0).round() as usize;
    "#".repeat(width)
}

fn smooth_probs_char(counts: &BTreeMap<char, f64>, keys: &[char], alpha: f64) -> BTreeMap<char, f64> {
    let total: f64 = keys.iter().map(|k| counts.get(k).copied().unwrap_or(0.0)).sum::<f64>() + alpha * keys.len() as f64;
    let mut out = BTreeMap::new();
    if total <= 0.0 {
        let p = 1.0 / (keys.len().max(1) as f64);
        for &k in keys { out.insert(k, p); }
        return out;
    }
    for &k in keys { out.insert(k, (counts.get(&k).copied().unwrap_or(0.0) + alpha) / total); }
    out
}

fn flatten_nodes(node: &Node, out: &mut Vec<Node>) -> usize {
    let id = out.len();
    out.push(node.clone());
    match node {
        Node::Sequence(parts) => { for p in parts { flatten_nodes(p, out); } }
        Node::Alternation(opts) => { for o in opts { flatten_nodes(o, out); } }
        Node::Repeat { child, .. } => { flatten_nodes(child, out); }
        Node::Group { child, .. } => { flatten_nodes(child, out); }
        _ => {}
    }
    id
}


#[derive(Serialize, Deserialize)]
struct AstModelSnapshot {
    version: u32,
    backend: String,
    pattern: String,
    alpha: f64,
    unbounded_cap: usize,
    counts: Vec<NodeCounts>,
    stats: FitStats,
}

impl ProbabilisticRegex {
    /// Build a model from a regex pattern using default settings.
    ///
    /// Defaults: `alpha = 1.0` (Laplace smoothing), `unbounded_cap = 32`.
    ///
    /// # Errors
    ///
    /// Returns [`ProbreError::Parse`] if the pattern is invalid/unsupported.
    pub fn new(pattern: &str) -> Result<Self, ProbreError> {
        Self::with_config(pattern, 1.0, DEFAULT_UNBOUNDED_CAP)
    }

    /// Build a model with explicit smoothing and unbounded-repeat cap.
    ///
    /// - `alpha`: additive smoothing amount (must be >= 0; `1.0` is a good default)
    /// - `unbounded_cap`: maximum repeat count represented for `*`, `+`, `{m,}`
    ///
    /// # Errors
    ///
    /// Returns [`ProbreError::Parse`] if the pattern is invalid/unsupported.
    pub fn with_config(pattern: &str, alpha: f64, unbounded_cap: usize) -> Result<Self, ProbreError> {
        let ast = parse(pattern)?;
        let mut nodes = Vec::new();
        flatten_nodes(&ast, &mut nodes);
        let n = nodes.len();
        let mut m = Self {
            pattern: pattern.to_string(),
            nodes,
            params: vec![NodeParams::default(); n],
            counts: vec![NodeCounts::default(); n],
            alpha,
            unbounded_cap,
            stats: FitStats { n_strings: 0, n_matched: 0, n_unmatched: 0 },
        };
        m.init_uniform();
        Ok(m)
    }

    /// Serialize the fitted model to pretty-printed JSON.
    ///
    /// The snapshot contains the regex pattern, smoothing configuration, learned
    /// counts, and fit statistics. Use [`from_json`](Self::from_json) to restore.
    pub fn to_json(&self) -> Result<String, ModelFileError> {
        let snapshot = AstModelSnapshot {
            version: 1,
            backend: "ast".to_string(),
            pattern: self.pattern.clone(),
            alpha: self.alpha,
            unbounded_cap: self.unbounded_cap,
            counts: self.counts.clone(),
            stats: self.stats.clone(),
        };
        Ok(serde_json::to_string_pretty(&snapshot)?)
    }

    /// Restore a model from JSON produced by [`to_json`](Self::to_json).
    pub fn from_json(json: &str) -> Result<Self, ModelFileError> {
        let header: Value = serde_json::from_str(json)?;
        if header.get("version").and_then(|v| v.as_u64()) != Some(1) {
            return Err(ModelFileError::Invalid(format!(
                "unsupported version {:?}", header.get("version")
            )));
        }
        if header.get("backend").and_then(|v| v.as_str()) != Some("ast") {
            return Err(ModelFileError::Invalid(format!(
                "expected ast backend, got {:?}", header.get("backend")
            )));
        }
        let snapshot: AstModelSnapshot = serde_json::from_str(json)?;
        if snapshot.version != 1 {
            return Err(ModelFileError::Invalid(format!(
                "unsupported version {}", snapshot.version
            )));
        }
        if snapshot.backend != "ast" {
            return Err(ModelFileError::Invalid(format!(
                "expected ast backend, got {}", snapshot.backend
            )));
        }
        let ast = parse(&snapshot.pattern)
            .map_err(|e| ModelFileError::Invalid(e.to_string()))?;
        let mut nodes = Vec::new();
        flatten_nodes(&ast, &mut nodes);
        if nodes.len() != snapshot.counts.len() {
            return Err(ModelFileError::Invalid(format!(
                "node count mismatch: expected {}, got {}",
                nodes.len(),
                snapshot.counts.len()
            )));
        }
        let mut model = Self {
            pattern: snapshot.pattern,
            nodes,
            params: Vec::new(),
            counts: snapshot.counts,
            alpha: snapshot.alpha.max(0.0),
            unbounded_cap: snapshot.unbounded_cap,
            stats: snapshot.stats,
        };
        model.init_uniform();
        Ok(model)
    }

    fn init_uniform(&mut self) {
        // rebuild params from counts
        let n = self.nodes.len();
        self.params = vec![NodeParams::default(); n];
        for id in 0..n {
            let node = self.nodes[id].clone();
            let counts = self.counts.get(id).cloned().unwrap_or_default();
            let p = &mut self.params[id];
            match node {
                Node::Alternation(opts) => {
                    let keys: Vec<usize> = (0..opts.len()).collect();
                    p.alt = smooth_probs_usize(&counts.alt, &keys, self.alpha);
                }
                Node::Repeat { min, max, .. } => {
                    let hi = max.unwrap_or(min.max(self.unbounded_cap));
                    let hi = hi.max(min);
                    let keys: Vec<usize> = (min..=hi).collect();
                    p.repeat = smooth_probs_usize(&counts.repeat, &keys, self.alpha);
                }
                Node::CharClass { chars, .. } => {
                    p.chars = smooth_probs_char(&counts.chars, &chars, self.alpha);
                }
                Node::AnyChar => {
                    let chars = any_default();
                    p.chars = smooth_probs_char(&counts.chars, &chars, self.alpha);
                }
                _ => {}
            }
        }
    }

    /// Fit model parameters from owned strings.
    ///
    /// This is a convenience wrapper around [`fit_strs`](Self::fit_strs).
    pub fn fit(&mut self, strings: &[String]) -> &mut Self {
        self.fit_strs(&strings.iter().map(|s| s.as_str()).collect::<Vec<_>>())
    }

    /// Fit model parameters from example strings.
    ///
    /// For each string that fully matches the template, Probre finds a
    /// derivation (parse) and counts the choices made (which alternation branch,
    /// which repeat count, which char). Counts are then converted to smoothed
    /// probabilities.
    ///
    /// Non-matching strings are ignored for parameter estimation but counted in
    /// [`Self::stats`].
    pub fn fit_strs(&mut self, strings: &[&str]) -> &mut Self {
        // reset counts
        for c in &mut self.counts { *c = NodeCounts::default(); }
        if self.counts.len() != self.nodes.len() { self.counts = vec![NodeCounts::default(); self.nodes.len()]; }
        self.stats = FitStats { n_strings: strings.len(), n_matched: 0, n_unmatched: 0 };
        for &s in strings {
            let derivs = self.all_derivations_full(s);
            if derivs.is_empty() {
                self.stats.n_unmatched += 1;
                continue;
            }
            self.stats.n_matched += 1;
            // pick most probable derivation under current params
            let best = derivs.into_iter().max_by(|a, b| {
                self.log_prob_events(&a.1).partial_cmp(&self.log_prob_events(&b.1)).unwrap_or(std::cmp::Ordering::Equal)
            }).unwrap();
            for ev in best.1 {
                if ev.node_id >= self.counts.len() { continue; }
                let c = &mut self.counts[ev.node_id];
                match ev.kind {
                    EventKind::Alt(i) => { *c.alt.entry(i).or_insert(0.0) += 1.0; }
                    EventKind::Repeat(n) => { *c.repeat.entry(n).or_insert(0.0) += 1.0; }
                    EventKind::Char(ch) => { *c.chars.entry(ch).or_insert(0.0) += 1.0; }
                    EventKind::GroupStart(_, _) | EventKind::GroupEnd(_, _) => {}
                }
            }
        }
        self.init_uniform();
        self
    }


    /// Compute the natural log-probability of a string under the model.
    ///
    /// Returns `-inf` if the string does not match the regex template.
    /// For ambiguous parses, probabilities of all full derivations are summed.
    pub fn log_prob(&self, s: &str) -> f64 {
        let derivs = self.all_derivations_full(s);
        if derivs.is_empty() { return f64::NEG_INFINITY; }
        // sum probabilities (log-sum-exp)
        let lps: Vec<f64> = derivs.iter().map(|d| self.log_prob_events(&d.1)).collect();
        let max_lp = lps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if max_lp.is_infinite() { return f64::NEG_INFINITY; }
        let sum: f64 = lps.iter().map(|lp| (lp - max_lp).exp()).sum();
        max_lp + sum.ln()
    }

    /// Compute the probability of a string under the model.
    ///
    /// Returns `0.0` if the string does not match the regex template.
    pub fn prob(&self, s: &str) -> f64 {
        let lp = self.log_prob(s);
        if lp.is_infinite() { 0.0 } else { lp.exp() }
    }

    /// Return all derivations of `s` under this model, best-first.
    ///
    /// Each derivation contains its own [`Derivation::log_prob`]/[`Derivation::prob`]
    /// (computed with the same choice-probability semantics as [`Self::log_prob`])
    /// and the full event trace, including named-group markers. The total string
    /// probability [`Self::prob`] is the sum of the per-derivation probabilities.
    ///
    /// Returns an empty vector when `s` does not match the template. Results are
    /// sorted by descending `log_prob` (stable for ties).
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit;
    ///
    /// let model = fit("(a|aa)+", &["a", "aa", "aaa"]).unwrap();
    /// let derivs = model.derivations("aaa");
    /// assert!(derivs.len() > 1, "ambiguous template should yield multiple derivations");
    /// let total: f64 = derivs.iter().map(|d| d.prob).sum();
    /// assert!((total - model.prob("aaa")).abs() < 1e-9);
    /// ```
    pub fn derivations(&self, s: &str) -> Vec<Derivation> {
        let mut derivs: Vec<Derivation> = self
            .all_derivations_full(s)
            .into_iter()
            .map(|(_pos, events)| {
                let lp = self.log_prob_events(&events);
                Derivation {
                    log_prob: lp,
                    prob: if lp.is_infinite() { 0.0 } else { lp.exp() },
                    events,
                }
            })
            .collect();
        derivs.sort_by(|a, b| b.log_prob.partial_cmp(&a.log_prob).unwrap_or(std::cmp::Ordering::Equal));
        derivs
    }

    /// Return the most probable derivation of `s`, if any.
    ///
    /// This is a convenience wrapper over the same derivation logic used by
    /// [`Self::derivations`]. When the string is unambiguous, the returned
    /// derivation's `log_prob` equals [`Self::log_prob`].
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit;
    ///
    /// let model = fit("(?P<cc>[A-Z]{2})-(?P<num>[0-9]{2})", &["US-42", "DE-99"]).unwrap();
    /// let d = model.best_derivation("US-42").unwrap();
    /// assert!((d.log_prob - model.log_prob("US-42")).abs() < 1e-12);
    /// assert!(d.events.iter().any(|e| matches!(&e.kind, probre::DerivationEventKind::GroupStart(name, _) if name == "cc")));
    /// ```
    pub fn best_derivation(&self, s: &str) -> Option<Derivation> {
        let mut best: Option<Derivation> = None;
        for (_pos, events) in self.all_derivations_full(s) {
            let lp = self.log_prob_events(&events);
            let replace = match &best {
                None => true,
                Some(b) => lp > b.log_prob,
            };
            if replace {
                best = Some(Derivation {
                    log_prob: lp,
                    prob: if lp.is_infinite() { 0.0 } else { lp.exp() },
                    events,
                });
            }
        }
        best
    }

    /// Return the number of distinct derivations of `s` under the template.
    ///
    /// This counts structural parses (including ambiguous ones), not probability
    /// mass. Returns 0 for strings that do not match.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit;
    ///
    /// let model = fit("(a|aa)+", &["a", "aa", "aaa"]).unwrap();
    /// assert_eq!(model.derivation_count("aaa"), model.derivations("aaa").len());
    /// assert_eq!(model.derivation_count("bbb"), 0);
    /// ```
    pub fn derivation_count(&self, s: &str) -> usize {
        self.all_derivations_full(s).len()
    }

    /// Render the parsed regex AST as a Graphviz DOT graph.
    pub fn ast_dot(&self) -> String {
        self.nodes.first().map(|n| n.to_dot()).unwrap_or_else(|| "digraph probre_ast {}".to_string())
    }

    /// Render the parsed regex AST as a Mermaid flowchart.
    pub fn ast_mermaid(&self) -> String {
        self.nodes.first().map(|n| n.to_mermaid()).unwrap_or_else(|| "flowchart TD\n".to_string())
    }

    /// Render learned distributions as a simple text bar chart.
    pub fn distribution_chart(&self) -> String {
        let mut out = String::new();
        for (id, n) in self.nodes.iter().enumerate() {
            let p = &self.params[id];
            match n {
                Node::Alternation(opts) => {
                    out.push_str(&format!("node {id} alternation ({} options)\n", opts.len()));
                    for i in 0..opts.len() {
                        let prob = p.alt.get(&i).copied().unwrap_or(0.0);
                        out.push_str(&format!("  alt[{i}] {prob:>6.3} {}\n", bar(prob)));
                    }
                }
                Node::Repeat { min, max, .. } => {
                    let hi = max.unwrap_or(self.unbounded_cap).min(self.unbounded_cap);
                    out.push_str(&format!("node {id} repeat [{min}, {}]\n", max.map(|v| v.to_string()).unwrap_or_else(|| "*".into())));
                    for i in *min..=hi {
                        let prob = p.repeat.get(&i).copied().unwrap_or(0.0);
                        out.push_str(&format!("  {i:>3} {prob:>6.3} {}\n", bar(prob)));
                    }
                }
                Node::CharClass { .. } | Node::AnyChar => {
                    let name = match n { Node::AnyChar => ".".to_string(), Node::CharClass { label, .. } => label.clone(), _ => String::new() };
                    out.push_str(&format!("node {id} class {name}\n"));
                    let mut items: Vec<_> = p.chars.iter().collect();
                    items.sort_by(|a,b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(b.0)));
                    for (ch, prob) in items.into_iter().take(20) {
                        let shown = if ch.is_whitespace() { format!("{ch:?}") } else { ch.to_string() };
                        out.push_str(&format!("  {shown:>4} {prob:>6.3} {}\n", bar(*prob)));
                    }
                    if p.chars.len() > 20 { out.push_str(&format!("  ... ({} more)\n", p.chars.len() - 20)); }
                }
                _ => {}
            }
        }
        out
    }

    /// Extract named-group fields from a matching string.
    ///
    /// Returns a map from group name to the substring it matched, using the
    /// most probable derivation. Returns an empty map if the string does not
    /// match the template or has no named groups.
    pub fn extract_fields(&self, s: &str) -> std::collections::BTreeMap<String, String> {
        let mut result = std::collections::BTreeMap::new();
        let derivs = self.all_derivations_full(s);
        if derivs.is_empty() { return result; }
        let best = derivs.iter().max_by(|a, b| {
            self.log_prob_events(&a.1).partial_cmp(&self.log_prob_events(&b.1)).unwrap_or(std::cmp::Ordering::Equal)
        }).unwrap();
        let chars: Vec<char> = s.chars().collect();
        let mut starts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for ev in &best.1 {
            match &ev.kind {
                EventKind::GroupStart(name, p) => { starts.insert(name.clone(), *p); }
                EventKind::GroupEnd(name, end) => {
                    if let Some(&start) = starts.get(name) {
                        let value: String = chars[start..*end].iter().collect();
                        result.insert(name.clone(), value);
                    }
                }
                _ => {}
            }
        }
        result
    }

    /// Explain how a string is scored.
    ///
    /// The explanation includes total probability and the most probable
    /// derivation's choice events.
    pub fn explain(&self, s: &str) -> Explanation {
        let derivs = self.all_derivations_full(s);
        if derivs.is_empty() {
            return Explanation { string: s.to_string(), matched: false, log_prob: f64::NEG_INFINITY, prob: 0.0, events: vec![] };
        }
        let best = derivs.iter().max_by(|a, b| {
            self.log_prob_events(&a.1).partial_cmp(&self.log_prob_events(&b.1)).unwrap_or(std::cmp::Ordering::Equal)
        }).unwrap();
        let lp = self.log_prob(s);
        let mut events = Vec::new();
        for ev in &best.1 {
            if matches!(ev.kind, EventKind::GroupStart(_, _) | EventKind::GroupEnd(_, _)) {
                continue;
            }
            let (prob, value_str, kind_str, node_name) = self.event_detail(ev);
            events.push(ExplainEvent { node: node_name, kind: kind_str, value: value_str, prob, log_prob: prob.ln() });
        }
        Explanation { string: s.to_string(), matched: true, log_prob: lp, prob: if lp.is_infinite() { 0.0 } else { lp.exp() }, events }
    }

    fn event_detail(&self, ev: &Event) -> (f64, String, String, String) {
        let p = self.params.get(ev.node_id);
        let node_name = self.nodes.get(ev.node_id).map(|n| node_type_name(n).to_string()).unwrap_or_else(|| "Unknown".into());
        match &ev.kind {
            EventKind::Alt(i) => {
                let prob = p.and_then(|pp| pp.alt.get(i).copied()).unwrap_or(TINY);
                (prob, i.to_string(), "alt".into(), node_name)
            }
            EventKind::Repeat(n) => {
                let prob = p.and_then(|pp| pp.repeat.get(n).copied()).unwrap_or(TINY);
                (prob, n.to_string(), "repeat".into(), node_name)
            }
            EventKind::Char(c) => {
                let prob = p.and_then(|pp| pp.chars.get(c).copied()).unwrap_or(TINY);
                (prob, c.to_string(), "char".into(), node_name)
            }
            EventKind::GroupStart(name, _) => (1.0, name.clone(), "group_start".into(), node_name),
            EventKind::GroupEnd(name, _) => (1.0, name.clone(), "group_end".into(), node_name),
        }
    }

    fn log_prob_events(&self, events: &[Event]) -> f64 {
        let mut lp = 0.0;
        for ev in events {
            let p = self.params.get(ev.node_id);
            let prob = match &ev.kind {
                EventKind::Alt(i) => p.and_then(|pp| pp.alt.get(i).copied()).unwrap_or(TINY),
                EventKind::Repeat(n) => p.and_then(|pp| pp.repeat.get(n).copied()).unwrap_or(TINY),
                EventKind::Char(c) => p.and_then(|pp| pp.chars.get(c).copied()).unwrap_or(TINY),
                EventKind::GroupStart(_, _) | EventKind::GroupEnd(_, _) => 1.0,
            };
            lp += prob.max(TINY).ln();
        }
        lp
    }

    // ---- matching with node ids ----
    fn all_derivations_full(&self, s: &str) -> Vec<(usize, Vec<Event>)> {
        let chars: Vec<char> = s.chars().collect();
        let mut out = Vec::new();
        self.all_matches(0, &chars, 0, &mut out);
        out.into_iter().filter(|(pos, _)| *pos == chars.len()).collect()
    }

    fn all_matches(&self, node_id: usize, s: &[char], pos: usize, out: &mut Vec<(usize, Vec<Event>)>) {
        // push results into out
        let mut res = Vec::new();
        self.match_node(node_id, s, pos, &mut res);
        out.extend(res);
    }

    fn match_node(&self, node_id: usize, s: &[char], pos: usize, out: &mut Vec<(usize, Vec<Event>)>) {
        let node = match self.nodes.get(node_id) { Some(n) => n.clone(), None => return };
        match node {
            Node::Empty => out.push((pos, vec![])),
            Node::Literal(lit) => {
                let lits: Vec<char> = lit.chars().collect();
                if pos + lits.len() <= s.len() && &s[pos..pos + lits.len()] == lits.as_slice() {
                    out.push((pos + lits.len(), vec![]));
                }
            }
            Node::AnyChar => {
                if pos < s.len() && s[pos] != '\n' {
                    out.push((pos + 1, vec![Event { node_id, kind: EventKind::Char(s[pos]) }]));
                }
            }
            Node::CharClass { chars, .. } => {
                if pos < s.len() && chars.contains(&s[pos]) {
                    out.push((pos + 1, vec![Event { node_id, kind: EventKind::Char(s[pos]) }]));
                }
            }
            Node::Group { name: group_name, .. } => {
                // child is next in preorder.
                let child_id = node_id + 1;
                let mut sub = Vec::new();
                self.match_node(child_id, s, pos, &mut sub);
                for (end_pos, evs) in sub {
                    let mut merged = vec![Event {
                        node_id,
                        kind: EventKind::GroupStart(group_name.clone().unwrap_or_default(), pos),
                    }];
                    merged.extend(evs);
                    if let Some(ref name) = group_name {
                        merged.push(Event {
                            node_id,
                            kind: EventKind::GroupEnd(name.clone(), end_pos),
                        });
                    }
                    out.push((end_pos, merged));
                }
            }
            Node::Sequence(parts) => {
                // parts ids are sequential in preorder starting at node_id+1
                let mut part_ids: Vec<usize> = Vec::new();
                let mut cursor = node_id + 1;
                for _ in &parts {
                    part_ids.push(cursor);
                    cursor = self.skip_subtree(cursor);
                }
                let mut results: Vec<(usize, Vec<Event>)> = vec![(pos, vec![])];
                for pid in part_ids {
                    let mut next: Vec<(usize, Vec<Event>)> = Vec::new();
                    for (p, evs) in &results {
                        let mut sub = Vec::new();
                        self.match_node(pid, s, *p, &mut sub);
                        for (p2, ev2) in sub {
                            let mut merged = evs.clone();
                            merged.extend(ev2);
                            next.push((p2, merged));
                        }
                    }
                    results = next;
                    if results.is_empty() { break; }
                }
                out.extend(results);
            }
            Node::Alternation(opts) => {
                let mut cursor = node_id + 1;
                for (i, _opt) in opts.iter().enumerate() {
                    let opt_id = cursor;
                    let mut sub = Vec::new();
                    self.match_node(opt_id, s, pos, &mut sub);
                    for (p2, ev2) in sub {
                        let mut evs = vec![Event { node_id, kind: EventKind::Alt(i) }];
                        evs.extend(ev2);
                        out.push((p2, evs));
                    }
                    cursor = self.skip_subtree(opt_id);
                }
            }
            Node::Repeat { child: _, min, max } => {
                let child_id = node_id + 1;
                let max_n = max.unwrap_or(min.max(self.unbounded_cap));
                let max_n = max_n.min(s.len().saturating_sub(pos) + min).max(min);
                // states at k repetitions
                let mut states: Vec<(usize, Vec<Event>)> = vec![(pos, vec![])];
                if min == 0 {
                    out.push((pos, vec![Event { node_id, kind: EventKind::Repeat(0) }]));
                }
                let mut k = 0usize;
                while k < max_n && !states.is_empty() {
                    let mut next_states: Vec<(usize, Vec<Event>)> = Vec::new();
                    for (sp, sevs) in &states {
                        let mut sub = Vec::new();
                        self.match_node(child_id, s, *sp, &mut sub);
                        for (p2, ev2) in sub {
                            if p2 == *sp { continue; } // avoid empty match loop
                            let mut merged = sevs.clone();
                            merged.extend(ev2);
                            next_states.push((p2, merged));
                        }
                    }
                    states = next_states;
                    k += 1;
                    if states.is_empty() { break; }
                    if k >= min {
                        for (sp, sevs) in &states {
                            let mut evs = sevs.clone();
                            evs.push(Event { node_id, kind: EventKind::Repeat(k) });
                            out.push((*sp, evs));
                        }
                    }
                }
            }
        }
    }

    fn skip_subtree(&self, node_id: usize) -> usize {
        // return index after this node's subtree in preorder flattening
        let node = match self.nodes.get(node_id) { Some(n) => n, None => return node_id + 1 };
        match node {
            Node::Sequence(parts) => {
                let mut cursor = node_id + 1;
                for _ in parts { cursor = self.skip_subtree(cursor); }
                cursor
            }
            Node::Alternation(opts) => {
                let mut cursor = node_id + 1;
                for _ in opts { cursor = self.skip_subtree(cursor); }
                cursor
            }
            Node::Repeat { .. } => {
                let child_id = node_id + 1;
                self.skip_subtree(child_id)
            }
            Node::Group { .. } => {
                let child_id = node_id + 1;
                self.skip_subtree(child_id)
            }
            _ => node_id + 1,
        }
    }

    // ---- sampling ----
    /// Sample a string from the model.
    ///
    /// Sampling draws choices according to learned probabilities and therefore
    /// produces strings that match the regex template (within the supported
    /// subset semantics).
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> String {
        let mut out = String::new();
        self.sample_node(0, rng, &mut out);
        out
    }

    fn sample_node<R: Rng + ?Sized>(&self, node_id: usize, rng: &mut R, out: &mut String) {
        let node = match self.nodes.get(node_id) { Some(n) => n.clone(), None => return };
        match node {
            Node::Empty => {}
            Node::Literal(s) => out.push_str(&s),
            Node::AnyChar => {
                let chars = any_default();
                let p = &self.params[node_id];
                let weights: Vec<f64> = chars.iter().map(|c| p.chars.get(c).copied().unwrap_or(1.0)).collect();
                if let Some(ch) = weighted_choice_char(&chars, &weights, rng) { out.push(ch); }
            }
            Node::CharClass { chars, .. } => {
                let p = &self.params[node_id];
                let weights: Vec<f64> = chars.iter().map(|c| p.chars.get(c).copied().unwrap_or(1.0)).collect();
                if let Some(ch) = weighted_choice_char(&chars, &weights, rng) { out.push(ch); }
            }
            Node::Group { .. } => { self.sample_node(node_id + 1, rng, out); }
            Node::Sequence(parts) => {
                let mut cursor = node_id + 1;
                for _ in &parts {
                    let pid = cursor;
                    self.sample_node(pid, rng, out);
                    cursor = self.skip_subtree(cursor);
                }
            }
            Node::Alternation(opts) => {
                let p = &self.params[node_id];
                let keys: Vec<usize> = (0..opts.len()).collect();
                let weights: Vec<f64> = keys.iter().map(|k| p.alt.get(k).copied().unwrap_or(1.0)).collect();
                let idx = weighted_choice_usize(&keys, &weights, rng).unwrap_or(0);
                let mut cursor = node_id + 1;
                let mut chosen_id = cursor;
                for (i, _) in opts.iter().enumerate() {
                    if i == idx { chosen_id = cursor; }
                    cursor = self.skip_subtree(cursor);
                }
                self.sample_node(chosen_id, rng, out);
            }
            Node::Repeat { min, max, .. } => {
                let p = &self.params[node_id];
                let hi = max.unwrap_or(min.max(self.unbounded_cap)).max(min);
                let keys: Vec<usize> = (min..=hi).collect();
                let weights: Vec<f64> = keys.iter().map(|k| p.repeat.get(k).copied().unwrap_or(1.0)).collect();
                let n = weighted_choice_usize(&keys, &weights, rng).unwrap_or(min);
                let child_id = node_id + 1;
                for _ in 0..n { self.sample_node(child_id, rng, out); }
            }
        }
    }
}

fn weighted_choice_usize(keys: &[usize], weights: &[f64], rng: &mut (impl Rng + ?Sized)) -> Option<usize> {
    if keys.is_empty() { return None; }
    let dist = WeightedIndex::new(weights).ok()?;
    Some(keys[dist.sample(rng)])
}
fn weighted_choice_char(keys: &[char], weights: &[f64], rng: &mut (impl Rng + ?Sized)) -> Option<char> {
    if keys.is_empty() { return None; }
    let dist = WeightedIndex::new(weights).ok()?;
    Some(keys[dist.sample(rng)])
}

fn node_type_name(n: &Node) -> &'static str {
    match n {
        Node::Literal(_) => "Literal",
        Node::CharClass { .. } => "CharClass",
        Node::AnyChar => "AnyChar",
        Node::Empty => "Empty",
        Node::Sequence(_) => "Sequence",
        Node::Alternation(_) => "Alternation",
        Node::Repeat { .. } => "Repeat",
        Node::Group { .. } => "Group",
    }
}

/// Convenience constructor + fit in one call.
///
/// # Errors
///
/// Returns [`ProbreError::Parse`] if the pattern is invalid/unsupported.
///
/// # Examples
///
/// ```
/// use probre::fit;
///
/// let model = fit("[ab]", &["a", "a", "b"]).unwrap();
/// assert!(model.prob("a") > model.prob("b"));
/// ```
pub fn fit(pattern: &str, strings: &[&str]) -> Result<ProbabilisticRegex, ProbreError> {
    let mut m = ProbabilisticRegex::new(pattern)?;
    m.fit_strs(strings);
    Ok(m)
}
