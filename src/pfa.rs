//! Probabilistic Finite Automaton (PFA) backend.
//!
//! This is the Track A implementation from the roadmap. A regex template is
//! compiled into a finite automaton whose edges carry learned probabilities:
//!
//! - alternation branches get categorical weights,
//! - repetition counts get categorical weights,
//! - character-class emissions get categorical weights,
//! - literals are deterministic edges.
//!
//! Unlike the AST backend, the PFA backend supports exact forward scoring over
//! ambiguous templates, Baum-Welch (soft EM) training, and Viterbi (hard EM)
//! decoding/training.

use crate::ast::Node;
use crate::model::{FitStats, ModelFileError, ProbreError, DEFAULT_UNBOUNDED_CAP};
use crate::parser::{any_default, parse};
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt;

/// A parameter group in the PFA (one choice point in the regex template).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ParamSpec {
    /// Alternation choice for an AST node (id, alternative index).
    Alt(usize),
    /// Repetition-count choice for an AST node (id).
    Repeat(usize),
    /// Character emission for a char-class/wildcard AST node (id).
    Char(usize),
}

/// A key inside a parameter group.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ParamKey {
    /// Alternative index.
    Index(usize),
    /// Repetition count.
    Count(usize),
    /// Emitted character.
    Char(char),
}

impl fmt::Display for ParamKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParamKey::Index(i) => write!(f, "alt[{i}]"),
            ParamKey::Count(n) => write!(f, "count[{n}]"),
            ParamKey::Char(c) => write!(f, "char[{c}]"),
        }
    }
}

/// Human-readable summary of one learned PFA parameter group.
#[derive(Debug, Clone, PartialEq)]
pub struct PfaParamSummary {
    /// Kind of choice (`alt`, `repeat`, or `char`).
    pub kind: String,
    /// Original AST node id.
    pub node: usize,
    /// Learned probability for each key in the group.
    pub values: Vec<(String, f64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ParamGroup {
    spec: ParamSpec,
    keys: Vec<ParamKey>,
    weights: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Edge {
    from: usize,
    to: usize,
    emission: Option<char>,
    param: Option<(usize, usize)>, // (group index, key index)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Graph {
    n_states: usize,
    start: usize,
    accept: usize,
    edges: Vec<Edge>,
    outgoing: Vec<Vec<usize>>,
    groups: Vec<ParamGroup>,
}

struct Compiler {
    n_states: usize,
    edges: Vec<Edge>,
    groups: Vec<ParamGroup>,
    lookup: HashMap<ParamSpec, usize>,
    unbounded_cap: usize,
}

impl Compiler {
    fn new(unbounded_cap: usize) -> Self {
        Self {
            n_states: 0,
            edges: Vec::new(),
            groups: Vec::new(),
            lookup: HashMap::new(),
            unbounded_cap,
        }
    }

    fn new_state(&mut self) -> usize {
        let id = self.n_states;
        self.n_states += 1;
        id
    }

    fn register_group(&mut self, spec: ParamSpec, keys: Vec<ParamKey>) -> usize {
        if let Some(&g) = self.lookup.get(&spec) {
            return g;
        }
        let n = keys.len().max(1);
        let group = ParamGroup {
            spec: spec.clone(),
            weights: vec![1.0 / n as f64; n],
            keys,
        };
        let g = self.groups.len();
        self.groups.push(group);
        self.lookup.insert(spec, g);
        g
    }

    fn add_edge(&mut self, from: usize, to: usize, emission: Option<char>, param: Option<(usize, usize)>) {
        self.edges.push(Edge { from, to, emission, param });
    }

    fn compile(mut self, pattern: &str) -> Result<Graph, ProbreError> {
        let ast = parse(pattern)?;
        let (start, accept) = self.compile_node(&ast, 0);
        let mut outgoing = vec![Vec::new(); self.n_states];
        for (i, e) in self.edges.iter().enumerate() {
            outgoing[e.from].push(i);
        }
        Ok(Graph {
            n_states: self.n_states,
            start,
            accept,
            edges: self.edges,
            outgoing,
            groups: self.groups,
        })
    }

    fn compile_node(&mut self, node: &Node, id: usize) -> (usize, usize) {
        match node {
            Node::Empty => {
                let s = self.new_state();
                let e = self.new_state();
                self.add_edge(s, e, None, None);
                (s, e)
            }
            Node::Literal(lit) => {
                let start = self.new_state();
                let mut cur = start;
                if lit.is_empty() {
                    let end = self.new_state();
                    self.add_edge(cur, end, None, None);
                    return (start, end);
                }
                for ch in lit.chars() {
                    let next = self.new_state();
                    self.add_edge(cur, next, Some(ch), None);
                    cur = next;
                }
                (start, cur)
            }
            Node::AnyChar => {
                let chars = any_default();
                self.compile_char_choice(id, &chars)
            }
            Node::CharClass { chars, .. } => self.compile_char_choice(id, chars),
            Node::Group { child, .. } => self.compile_node(child, id + 1),
            Node::Sequence(parts) => {
                if parts.is_empty() {
                    return self.compile_node(&Node::Empty, id);
                }
                let roots = child_roots(node, id);
                let mut fragments = Vec::with_capacity(roots.len());
                for (part, &root) in parts.iter().zip(roots.iter()) {
                    fragments.push(self.compile_node(part, root));
                }
                for pair in fragments.windows(2) {
                    self.add_edge(pair[0].1, pair[1].0, None, None);
                }
                (fragments[0].0, fragments[fragments.len() - 1].1)
            }
            Node::Alternation(opts) => {
                let start = self.new_state();
                let end = self.new_state();
                if opts.is_empty() {
                    self.add_edge(start, end, None, None);
                    return (start, end);
                }
                let keys: Vec<ParamKey> = (0..opts.len()).map(ParamKey::Index).collect();
                let g = self.register_group(ParamSpec::Alt(id), keys);
                let roots = child_roots(node, id);
                for (i, (&root, opt)) in roots.iter().zip(opts.iter()).enumerate() {
                    let (s, e) = self.compile_node(opt, root);
                    self.add_edge(start, s, None, Some((g, i)));
                    self.add_edge(e, end, None, None);
                }
                (start, end)
            }
            Node::Repeat { max, min, .. } => {
                let start = self.new_state();
                let end = self.new_state();
                let hi = max.unwrap_or((*min).max(self.cap_for_unbounded()));
                let hi = hi.max(*min);
                let keys: Vec<ParamKey> = (*min..=hi).map(ParamKey::Count).collect();
                let g = self.register_group(ParamSpec::Repeat(id), keys);
                let child_id = id + 1;
                for k in *min..=hi {
                    let key_idx = k - *min;
                    if k == 0 {
                        self.add_edge(start, end, None, Some((g, key_idx)));
                        continue;
                    }
                    let mut prev_end = start;
                    for r in 0..k {
                        let (s, e) = self.compile_node(node_repeat_child(node), child_id);
                        if r == 0 {
                            self.add_edge(prev_end, s, None, Some((g, key_idx)));
                        } else {
                            self.add_edge(prev_end, s, None, None);
                        }
                        prev_end = e;
                    }
                    self.add_edge(prev_end, end, None, None);
                }
                (start, end)
            }
        }
    }

    fn compile_char_choice(&mut self, id: usize, chars: &[char]) -> (usize, usize) {
        let start = self.new_state();
        let end = self.new_state();
        if chars.is_empty() {
            self.add_edge(start, end, None, None);
            return (start, end);
        }
        let keys: Vec<ParamKey> = chars.iter().copied().map(ParamKey::Char).collect();
        let g = self.register_group(ParamSpec::Char(id), keys);
        for (i, &ch) in chars.iter().enumerate() {
            self.add_edge(start, end, Some(ch), Some((g, i)));
        }
        (start, end)
    }

    fn cap_for_unbounded(&self) -> usize {
        self.unbounded_cap
    }
}

fn node_repeat_child(node: &Node) -> &Node {
    match node {
        Node::Repeat { child, .. } => child,
        _ => unreachable!("node_repeat_child called on non-Repeat"),
    }
}

fn child_roots(node: &Node, id: usize) -> Vec<usize> {
    let mut roots = Vec::new();
    let mut cursor = id + 1;
    match node {
        Node::Sequence(parts) | Node::Alternation(parts) => {
            for part in parts {
                roots.push(cursor);
                cursor = after_subtree(part, cursor);
            }
        }
        _ => {}
    }
    roots
}

fn escape_dot(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn escape_mermaid(s: &str) -> String {
    s.replace('"', "'").replace('<', "&lt;").replace('>', "&gt;").replace('|', "/")
}

fn after_subtree(node: &Node, id: usize) -> usize {
    match node {
        Node::Sequence(parts) | Node::Alternation(parts) => {
            let mut cursor = id + 1;
            for part in parts {
                cursor = after_subtree(part, cursor);
            }
            cursor
        }
        Node::Repeat { child, .. } | Node::Group { child, .. } => after_subtree(child, id + 1),
        _ => id + 1,
    }
}

#[derive(Serialize, Deserialize)]
struct PfaSnapshot {
    version: u32,
    backend: String,
    pattern: String,
    graph: Graph,
    alpha: f64,
    unbounded_cap: usize,
    em_iterations: usize,
    stats: FitStats,
}

/// A probabilistic finite automaton compiled from a regex template.
#[derive(Debug, Clone)]
pub struct Pfa {
    /// Original regex pattern.
    pub pattern: String,
    graph: Graph,
    alpha: f64,
    unbounded_cap: usize,
    em_iterations: usize,
    /// Statistics from the most recent [`fit_em`](Self::fit_em) or
    /// [`fit_viterbi`](Self::fit_viterbi) call.
    pub stats: FitStats,
}

impl Pfa {
    /// Build a PFA from a regex pattern using defaults.
    ///
    /// Defaults: `alpha = 1.0`, unbounded-repeat cap `32`, EM iterations `20`.
    pub fn new(pattern: &str) -> Result<Self, ProbreError> {
        Self::with_config(pattern, 1.0, DEFAULT_UNBOUNDED_CAP, 20)
    }

    /// Build a PFA with explicit smoothing, repeat cap, and EM iterations.
    pub fn with_config(
        pattern: &str,
        alpha: f64,
        unbounded_cap: usize,
        em_iterations: usize,
    ) -> Result<Self, ProbreError> {
        let graph = Compiler::new(unbounded_cap).compile(pattern)?;
        Ok(Self {
            pattern: pattern.to_string(),
            graph,
            alpha: alpha.max(0.0),
            unbounded_cap,
            em_iterations,
            stats: FitStats { n_strings: 0, n_matched: 0, n_unmatched: 0 },
        })
    }


    /// Render the compiled PFA as a Graphviz DOT graph.
    ///
    /// Edge labels show emitted character (or epsilon) and learned probability.
    /// Render with: `dot -Tsvg pfa.dot -o pfa.svg`.
    pub fn to_dot(&self) -> String {
        let mut out = String::from("digraph probre_pfa {\n  rankdir=LR;\n  node [shape=circle, fontname=\"Helvetica\"];\n");
        out.push_str(&format!("  n{} [shape=point];\n", "start"));
        out.push_str(&format!("  n{} [shape=doublecircle];\n", self.graph.accept));
        out.push_str(&format!("  nstart -> n{};\n", self.graph.start));
        for e in &self.graph.edges {
            let emit = match e.emission { Some(c) => format!("{c:?}"), None => "ε".to_string() };
            let prob = e.param.map(|(g,k)| self.graph.groups[g].weights[k]).unwrap_or(1.0);
            let label = format!("{emit} / {prob:.3}");
            out.push_str(&format!("  n{} -> n{} [label=\"{}\"];\n", e.from, e.to, escape_dot(&label)));
        }
        out.push_str("}\n");
        out
    }

    /// Render the compiled PFA as a Mermaid flowchart.
    pub fn to_mermaid(&self) -> String {
        let mut out = String::from("flowchart LR\n");
        out.push_str(&format!("  n{}((start))\n", self.graph.start));
        out.push_str(&format!("  n{}(((accept)))\n", self.graph.accept));
        for e in &self.graph.edges {
            let emit = match e.emission { Some(c) => format!("{c:?}"), None => "eps".to_string() };
            let prob = e.param.map(|(g,k)| self.graph.groups[g].weights[k]).unwrap_or(1.0);
            let label = escape_mermaid(&format!("{emit} / {prob:.3}"));
            out.push_str(&format!("  n{} -->|\"{label}\"| n{}\n", e.from, e.to));
        }
        out
    }

    /// Serialize the fitted PFA to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, ModelFileError> {
        let snapshot = PfaSnapshot {
            version: 1,
            backend: "pfa".to_string(),
            pattern: self.pattern.clone(),
            graph: self.graph.clone(),
            alpha: self.alpha,
            unbounded_cap: self.unbounded_cap,
            em_iterations: self.em_iterations,
            stats: self.stats.clone(),
        };
        Ok(serde_json::to_string_pretty(&snapshot)?)
    }

    /// Restore a PFA from JSON produced by [`to_json`](Self::to_json).
    pub fn from_json(json: &str) -> Result<Self, ModelFileError> {
        let header: Value = serde_json::from_str(json)?;
        if header.get("version").and_then(|v| v.as_u64()) != Some(1) {
            return Err(ModelFileError::Invalid(format!(
                "unsupported version {:?}", header.get("version")
            )));
        }
        if header.get("backend").and_then(|v| v.as_str()) != Some("pfa") {
            return Err(ModelFileError::Invalid(format!(
                "expected pfa backend, got {:?}", header.get("backend")
            )));
        }
        let snapshot: PfaSnapshot = serde_json::from_str(json)?;
        if snapshot.version != 1 {
            return Err(ModelFileError::Invalid(format!(
                "unsupported version {}", snapshot.version
            )));
        }
        if snapshot.backend != "pfa" {
            return Err(ModelFileError::Invalid(format!(
                "expected pfa backend, got {}", snapshot.backend
            )));
        }
        Ok(Self {
            pattern: snapshot.pattern,
            graph: snapshot.graph,
            alpha: snapshot.alpha.max(0.0),
            unbounded_cap: snapshot.unbounded_cap,
            em_iterations: snapshot.em_iterations,
            stats: snapshot.stats,
        })
    }

    /// Number of automaton states.
    pub fn state_count(&self) -> usize { self.graph.n_states }
    /// Number of automaton edges.
    pub fn edge_count(&self) -> usize { self.graph.edges.len() }

    /// Return a human-readable summary of learned parameter groups.
    pub fn param_summary(&self) -> Vec<PfaParamSummary> {
        self.graph.groups.iter().map(|g| {
            let kind = match g.spec {
                ParamSpec::Alt(_) => "alt",
                ParamSpec::Repeat(_) => "repeat",
                ParamSpec::Char(_) => "char",
            };
            let node = match g.spec {
                ParamSpec::Alt(n) | ParamSpec::Repeat(n) | ParamSpec::Char(n) => n,
            };
            PfaParamSummary {
                kind: kind.to_string(),
                node,
                values: g.keys.iter().cloned().zip(g.weights.iter().copied())
                    .map(|(k, w)| (k.to_string(), w))
                    .collect(),
            }
        }).collect()
    }

    fn reset_weights(&mut self) {
        for g in &mut self.graph.groups {
            let n = g.keys.len().max(1);
            g.weights = vec![1.0 / n as f64; n];
        }
    }

    /// Current probability weight of an edge, indexed in construction order.
    ///
    /// Deterministic (structural) edges have weight `1.0`. This is useful for
    /// interpreting the edge indices returned by [`viterbi`](Self::viterbi).
    ///
    /// # Panics
    ///
    /// Panics if `edge_idx` is out of range.
    pub fn edge_weight(&self, edge_idx: usize) -> f64 {
        let e = &self.graph.edges[edge_idx];
        match e.param {
            Some((g, k)) => self.graph.groups[g].weights[k],
            None => 1.0,
        }
    }

    /// Train PFA parameters with Baum-Welch (soft EM).
    ///
    /// Non-matching strings are ignored for parameter estimation but counted in
    /// [`stats`](Self::stats). Matching strings contribute expected counts via
    /// forward-backward over all derivations.
    pub fn fit_em(&mut self, strings: &[&str], iterations: usize) -> &mut Self {
        let iters = iterations.max(1);
        let mut n_matched = 0;
        let mut n_unmatched = 0;
        self.reset_weights();
        for _ in 0..iters {
            let mut acc: Vec<Vec<f64>> = self.graph.groups.iter()
                .map(|g| vec![0.0; g.keys.len().max(1)])
                .collect();
            n_matched = 0;
            n_unmatched = 0;
            for &s in strings {
                let chars: Vec<char> = s.chars().collect();
                match self.forward(&chars) {
                    Some((closed, z)) if z > 0.0 => {
                        n_matched += 1;
                        let beta = self.backward(&chars);
                        self.accumulate_counts(&chars, &closed, &beta, z, &mut acc);
                    }
                    _ => n_unmatched += 1,
                }
            }
            for (gi, g) in self.graph.groups.iter_mut().enumerate() {
                let k = g.keys.len().max(1);
                let total: f64 = acc[gi].iter().sum::<f64>() + self.alpha * k as f64;
                if total > 0.0 {
                    g.weights = acc[gi].iter().map(|c| (c + self.alpha) / total).collect();
                } else {
                    g.weights = vec![1.0 / k as f64; k];
                }
            }
        }
        self.stats = FitStats {
            n_strings: strings.len(),
            n_matched,
            n_unmatched,
        };
        self
    }

    /// Train PFA parameters with hard EM (Viterbi).
    ///
    /// Weights are reset to uniform first. On each iteration every matching
    /// string contributes one count per parameterized edge on its single most
    /// likely derivation (see [`viterbi`](Self::viterbi)); counts are then
    /// normalized with the same additive smoothing as [`fit_em`](Self::fit_em).
    /// Non-matching strings are ignored for estimation but counted in
    /// [`stats`](Self::stats).
    ///
    /// Viterbi training is faster than Baum-Welch because it skips the
    /// forward-backward pass, but committing to one path per string can get
    /// stuck in local optima where soft EM would spread probability mass.
    pub fn fit_viterbi(&mut self, strings: &[&str], iterations: usize) -> &mut Self {
        let iters = iterations.max(1);
        let mut n_matched = 0;
        let mut n_unmatched = 0;
        self.reset_weights();
        for _ in 0..iters {
            let mut acc: Vec<Vec<f64>> = self.graph.groups.iter()
                .map(|g| vec![0.0; g.keys.len().max(1)])
                .collect();
            n_matched = 0;
            n_unmatched = 0;
            for &s in strings {
                match self.viterbi(s) {
                    Some((_, path)) => {
                        n_matched += 1;
                        for edge_idx in path {
                            if let Some((g, k)) = self.graph.edges[edge_idx].param {
                                acc[g][k] += 1.0;
                            }
                        }
                    }
                    None => n_unmatched += 1,
                }
            }
            for (gi, g) in self.graph.groups.iter_mut().enumerate() {
                let k = g.keys.len().max(1);
                let total: f64 = acc[gi].iter().sum::<f64>() + self.alpha * k as f64;
                if total > 0.0 {
                    g.weights = acc[gi].iter().map(|c| (c + self.alpha) / total).collect();
                } else {
                    g.weights = vec![1.0 / k as f64; k];
                }
            }
        }
        self.stats = FitStats {
            n_strings: strings.len(),
            n_matched,
            n_unmatched,
        };
        self
    }

    /// Train with the configured number of EM iterations.
    pub fn fit(&mut self, strings: &[&str]) -> &mut Self {
        self.fit_em(strings, self.em_iterations)
    }

    /// Find the single most likely derivation of `s` (Viterbi decoding).
    ///
    /// Returns `(log_probability, edge_indices)` for the best path through the
    /// automaton that consumes the entire string. Epsilon edges are handled by
    /// taking the max/epsilon closure at every input position in log space, so
    /// ambiguous templates resolve to one concrete derivation. Returns `None`
    /// when no path accepts the whole string.
    ///
    /// The returned probability is a *single-path* probability: it is always
    /// less than or equal to [`prob`](Self::prob), which sums over all paths.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::Pfa;
    ///
    /// let pfa = Pfa::new("(cat|dog)").unwrap();
    /// let (lp, path) = pfa.viterbi("cat").unwrap();
    /// assert!(lp < 0.0);
    /// assert!(!path.is_empty());
    /// assert!((lp.exp() - pfa.viterbi_prob("cat")).abs() < 1e-12);
    /// assert!(pfa.viterbi("bird").is_none());
    /// ```
    pub fn viterbi(&self, s: &str) -> Option<(f64, Vec<usize>)> {
        let chars: Vec<char> = s.chars().collect();
        let n = self.graph.n_states;
        let t = chars.len();
        let neg = f64::NEG_INFINITY;

        // raw[pos][q]: best log-weight of being at state q immediately after
        // consuming `pos` characters (before epsilon closure at that position).
        let mut raw = vec![vec![neg; n]; t + 1];
        let mut raw_bp: Vec<Vec<Option<usize>>> = vec![vec![None; n]; t + 1];
        let mut closed_bp: Vec<Vec<Option<usize>>> = vec![vec![None; n]; t + 1];
        let mut closed_all = vec![vec![neg; n]; t + 1];
        raw[0][self.graph.start] = 0.0;

        for pos in 0..=t {
            // Max/epsilon closure. The compiled graph is acyclic, so at most
            // `n` relaxation passes are needed; in-place updates propagate
            // chains of epsilon edges within/between passes.
            let mut closed = raw[pos].clone();
            for _ in 0..n {
                let mut changed = false;
                for (idx, e) in self.graph.edges.iter().enumerate() {
                    if e.emission.is_some() || closed[e.from] == neg {
                        continue;
                    }
                    let w = self.edge_weight(idx);
                    if w <= 0.0 {
                        continue;
                    }
                    let cand = closed[e.from] + w.ln();
                    if cand > closed[e.to] {
                        closed[e.to] = cand;
                        closed_bp[pos][e.to] = Some(idx);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            closed_all[pos] = closed.clone();

            if pos < t {
                for (idx, e) in self.graph.edges.iter().enumerate() {
                    let Some(ch) = e.emission else { continue };
                    if ch != chars[pos] || closed[e.from] == neg {
                        continue;
                    }
                    let w = self.edge_weight(idx);
                    if w <= 0.0 {
                        continue;
                    }
                    let cand = closed[e.from] + w.ln();
                    if cand > raw[pos + 1][e.to] {
                        raw[pos + 1][e.to] = cand;
                        raw_bp[pos + 1][e.to] = Some(idx);
                    }
                }
            }
        }

        let best_lp = closed_all[t][self.graph.accept];
        if best_lp == neg {
            return None;
        }

        // Walk backpointers: within a position follow epsilon edges, then hop
        // to the previous position over one emission edge.
        let mut pos = t;
        let mut state = self.graph.accept;
        let mut path = Vec::new();
        loop {
            while let Some(edge_idx) = closed_bp[pos][state] {
                path.push(edge_idx);
                state = self.graph.edges[edge_idx].from;
            }
            if pos == 0 {
                debug_assert_eq!(state, self.graph.start);
                break;
            }
            let edge_idx = raw_bp[pos][state]?;
            path.push(edge_idx);
            state = self.graph.edges[edge_idx].from;
            pos -= 1;
        }
        path.reverse();
        Some((best_lp, path))
    }

    /// Probability of the single most likely derivation (see [`viterbi`](Self::viterbi)).
    ///
    /// Returns `0.0` if no path accepts the string.
    pub fn viterbi_prob(&self, s: &str) -> f64 {
        match self.viterbi(s) {
            Some((lp, _)) => lp.exp(),
            None => 0.0,
        }
    }

    /// Compute log-probability of a string by the forward algorithm.
    pub fn log_prob(&self, s: &str) -> f64 {
        let chars: Vec<char> = s.chars().collect();
        match self.forward(&chars) {
            Some((_, z)) if z > 0.0 => z.ln(),
            _ => f64::NEG_INFINITY,
        }
    }

    /// Compute probability of a string (0.0 if it does not match the template).
    pub fn prob(&self, s: &str) -> f64 {
        let lp = self.log_prob(s);
        if lp.is_infinite() { 0.0 } else { lp.exp() }
    }

    /// Sample a string by following probabilities through the automaton.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> String {
        let mut state = self.graph.start;
        let mut out = String::new();
        let max_steps = self.graph.n_states.saturating_mul(self.unbounded_cap.saturating_add(2)).saturating_mul(4).saturating_add(64);
        for _ in 0..max_steps {
            if state == self.graph.accept {
                break;
            }
            let edges = &self.graph.outgoing[state];
            if edges.is_empty() {
                break;
            }
            let weights: Vec<f64> = edges.iter().map(|&i| self.edge_weight(i)).collect();
            let pick = weighted_pick(edges, &weights, rng);
            let Some(edge_idx) = pick else { break };
            let e = &self.graph.edges[edge_idx];
            if let Some(ch) = e.emission {
                out.push(ch);
            }
            state = e.to;
        }
        out
    }

    fn forward(&self, chars: &[char]) -> Option<(Vec<Vec<f64>>, f64)> {
        let n = self.graph.n_states;
        let t = chars.len();
        let mut raw = vec![vec![0.0; n]; t + 1];
        raw[0][self.graph.start] = 1.0;
        let mut closed = vec![vec![0.0; n]; t + 1];

        for pos in 0..=t {
            closed[pos] = raw[pos].clone();
            // Epsilon closure: propagate only newly discovered mass so source
            // states are not re-added on every pass.
            let mut frontier = raw[pos].clone();
            for _ in 0..n {
                let mut next_frontier = vec![0.0; n];
                for (idx, e) in self.graph.edges.iter().enumerate() {
                    if e.emission.is_none() {
                        let add = frontier[e.from] * self.edge_weight(idx);
                        if add > 0.0 {
                            next_frontier[e.to] += add;
                            closed[pos][e.to] += add;
                        }
                    }
                }
                frontier = next_frontier;
                if frontier.iter().all(|&v| v == 0.0) { break; }
            }
            if pos < t {
                for (idx, e) in self.graph.edges.iter().enumerate() {
                    if let Some(ch) = e.emission {
                        if ch == chars[pos] {
                            let add = closed[pos][e.from] * self.edge_weight(idx);
                            if add > 0.0 {
                                raw[pos + 1][e.to] += add;
                            }
                        }
                    }
                }
            }
        }
        let z = closed[t][self.graph.accept];
        if z > 0.0 { Some((closed, z)) } else { None }
    }

    fn backward(&self, chars: &[char]) -> Vec<Vec<f64>> {
        let n = self.graph.n_states;
        let t = chars.len();
        let mut beta = vec![vec![0.0; n]; t + 1];
        for pos in (0..=t).rev() {
            // Seed beta with terminal acceptance and consuming transitions at this
            // position, then propagate epsilon transitions using a frontier.
            let mut frontier = vec![0.0; n];
            if pos == t {
                frontier[self.graph.accept] = 1.0;
            }
            if pos < t {
                for (idx, e) in self.graph.edges.iter().enumerate() {
                    if e.emission == Some(chars[pos]) {
                        frontier[e.from] += self.edge_weight(idx) * beta[pos + 1][e.to];
                    }
                }
            }
            beta[pos] = frontier.clone();
            for _ in 0..n {
                let mut next_frontier = vec![0.0; n];
                for (idx, e) in self.graph.edges.iter().enumerate() {
                    if e.emission.is_none() {
                        let add = self.edge_weight(idx) * frontier[e.to];
                        if add > 0.0 {
                            next_frontier[e.from] += add;
                            beta[pos][e.from] += add;
                        }
                    }
                }
                frontier = next_frontier;
                if frontier.iter().all(|&v| v == 0.0) { break; }
            }
        }
        beta
    }

    fn accumulate_counts(
        &self,
        chars: &[char],
        closed: &[Vec<f64>],
        beta: &[Vec<f64>],
        z: f64,
        acc: &mut [Vec<f64>],
    ) {
        for (idx, e) in self.graph.edges.iter().enumerate() {
            let Some((g, k)) = e.param else { continue };
            let w = self.edge_weight(idx);
            let mut expected = 0.0;
            match e.emission {
                None => {
                    for pos in 0..=chars.len() {
                        expected += closed[pos][e.from] * w * beta[pos][e.to];
                    }
                }
                Some(ch) => {
                    for pos in 0..chars.len() {
                        if chars[pos] == ch {
                            expected += closed[pos][e.from] * w * beta[pos + 1][e.to];
                        }
                    }
                }
            }
            if expected > 0.0 {
                acc[g][k] += expected / z;
            }
        }
    }
}

fn weighted_pick(items: &[usize], weights: &[f64], rng: &mut (impl Rng + ?Sized)) -> Option<usize> {
    if items.is_empty() { return None; }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return Some(items[rng.gen_range(0..items.len())]);
    }
    let mut r = rng.gen::<f64>() * total;
    for (&item, &w) in items.iter().zip(weights.iter()) {
        if r < w { return Some(item); }
        r -= w;
    }
    Some(items[items.len() - 1])
}

/// Convenience constructor: build and train a PFA in one call.
pub fn fit_pfa(pattern: &str, strings: &[&str]) -> Result<Pfa, ProbreError> {
    let mut pfa = Pfa::new(pattern)?;
    pfa.fit(strings);
    Ok(pfa)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiler_builds_graph() {
        let pfa = Pfa::new("[A-Z]{2}-[0-9]{2}").unwrap();
        assert!(pfa.state_count() > 2);
        assert!(pfa.edge_count() > 2);
        assert!(!pfa.param_summary().is_empty());
    }

    #[test]
    fn viterbi_path_is_a_valid_accepting_path() {
        for pattern in ["(a|aa)+", "[ab]{1,3}-(cat|dog)", "(a|b|c)*"] {
            let pfa = Pfa::new(pattern).unwrap();
            for s in ["a", "aa", "aaa", "ab-cat", "abc", ""] {
                let Some((lp, path)) = pfa.viterbi(s) else { continue };
                let chars: Vec<char> = s.chars().collect();
                let mut state = pfa.graph.start;
                let mut pos = 0;
                let mut product = 1.0;
                for &idx in &path {
                    let e = &pfa.graph.edges[idx];
                    assert_eq!(e.from, state, "{pattern} / {s}: broken edge chain");
                    if let Some(ch) = e.emission {
                        assert_eq!(chars.get(pos), Some(&ch), "{pattern} / {s}: bad emission");
                        pos += 1;
                    }
                    product *= pfa.edge_weight(idx);
                    state = e.to;
                }
                assert_eq!(state, pfa.graph.accept, "{pattern} / {s}: wrong final state");
                assert_eq!(pos, chars.len(), "{pattern} / {s}: wrong length");
                assert!((product.ln() - lp).abs() < 1e-9, "{pattern} / {s}: weight mismatch");
            }
        }
    }
}
