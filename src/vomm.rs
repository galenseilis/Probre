//! Variable-order Markov model (VOMM) over characters.
//!
//! This is the fallback component for Track D. The model treats a string as a
//! token sequence `START c1 c2 ... cn END` and learns next-token distributions
//! conditioned on the previous `max_order` tokens. If a long context is too rare,
//! it backs off to shorter contexts, ending with a smoothed unigram model.

use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Token used by the VOMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Token {
    /// Beginning of string.
    Start,
    /// An observed character.
    Ch(char),
    /// End of string.
    End,
}

/// Serialization-friendly form of a context -> token-count map.
type CountPairs = Vec<(Vec<Token>, Vec<(Token, f64)>)>;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VommSnapshot {
    max_order: usize,
    alpha: f64,
    min_context_count: f64,
    alphabet: Vec<char>,
    // JSON object keys must be strings, so serialize counts as a list of pairs.
    counts: CountPairs,
}

/// A variable-order character Markov model.
#[derive(Debug, Clone)]
pub struct Vomm {
    /// Maximum context length used for prediction.
    pub max_order: usize,
    /// Additive smoothing amount.
    pub alpha: f64,
    /// Minimum observed context count before using a context.
    pub min_context_count: f64,
    alphabet: Vec<char>,
    counts: BTreeMap<Vec<Token>, BTreeMap<Token, f64>>,
}

impl Vomm {
    /// Create a VOMM with default settings (`max_order = 3`, `alpha = 1.0`).
    pub fn new() -> Self {
        Self::with_config(3, 1.0, 1.0)
    }

    /// Create a VOMM with explicit parameters.
    pub fn with_config(max_order: usize, alpha: f64, min_context_count: f64) -> Self {
        Self {
            max_order,
            alpha: alpha.max(0.0),
            min_context_count: min_context_count.max(0.0),
            alphabet: Vec::new(),
            counts: BTreeMap::new(),
        }
    }

    /// Train the model on example strings (replacing previous parameters).
    pub fn fit(&mut self, strings: &[&str]) -> &mut Self {
        self.counts.clear();
        let mut alphabet = Vec::new();
        for s in strings {
            for ch in s.chars() {
                if !alphabet.contains(&ch) {
                    alphabet.push(ch);
                }
            }
        }
        alphabet.sort();
        self.alphabet = alphabet;

        for s in strings {
            let tokens = tokens_for(s);
            // Unigram counts at the empty context.
            for &target in tokens.iter().skip(1) {
                *self.counts.entry(Vec::new()).or_default().entry(target).or_insert(0.0) += 1.0;
            }
            for i in 1..tokens.len() {
                let start = i.saturating_sub(self.max_order);
                let context = tokens[start..i].to_vec();
                let target = tokens[i];
                *self.counts.entry(context).or_default().entry(target).or_insert(0.0) += 1.0;
            }
        }
        self
    }

    /// Characters observed during training.
    pub fn alphabet(&self) -> &[char] { &self.alphabet }

    /// Log-probability of a full string under the VOMM.
    pub fn log_prob(&self, s: &str) -> f64 {
        let tokens = tokens_for(s);
        let mut prev: Vec<Token> = vec![Token::Start];
        let mut lp = 0.0;
        for &target in tokens.iter().skip(1) {
            let p = self.token_prob(&prev, target);
            if p <= 0.0 {
                return f64::NEG_INFINITY;
            }
            lp += p.ln();
            prev.push(target);
        }
        lp
    }

    /// Probability of a full string under the VOMM.
    pub fn prob(&self, s: &str) -> f64 {
        let lp = self.log_prob(s);
        if lp.is_infinite() { 0.0 } else { lp.exp() }
    }

    /// Sample a string from the VOMM.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R, max_chars: usize) -> String {
        let mut out = String::new();
        let mut prev: Vec<Token> = vec![Token::Start];
        for _ in 0..max_chars.max(1) {
            let token = self.sample_token(&prev, rng);
            match token {
                Token::End => break,
                Token::Ch(ch) => {
                    out.push(ch);
                    prev.push(Token::Ch(ch));
                }
                Token::Start => {} // start is never emitted as a target
            }
        }
        out
    }

    /// Serialize the VOMM to pretty JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        let snapshot = VommSnapshot {
            max_order: self.max_order,
            alpha: self.alpha,
            min_context_count: self.min_context_count,
            alphabet: self.alphabet.clone(),
            counts: self.counts.iter()
                .map(|(ctx, dist)| (ctx.clone(), dist.iter().map(|(t, c)| (*t, *c)).collect()))
                .collect(),
        };
        serde_json::to_string_pretty(&snapshot)
    }

    /// Restore a VOMM from JSON produced by [`to_json`](Self::to_json).
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let snap: VommSnapshot = serde_json::from_str(json)?;
        let counts = snap.counts.into_iter()
            .map(|(ctx, dist)| (ctx, dist.into_iter().collect::<BTreeMap<_, _>>()))
            .collect();
        Ok(Self {
            max_order: snap.max_order,
            alpha: snap.alpha.max(0.0),
            min_context_count: snap.min_context_count.max(0.0),
            alphabet: snap.alphabet,
            counts,
        })
    }

    fn domain(&self) -> Vec<Token> {
        self.alphabet.iter().copied().map(Token::Ch).chain([Token::End]).collect()
    }

    fn token_prob(&self, prev: &[Token], target: Token) -> f64 {
        let domain = self.domain();
        let k = domain.len().max(1) as f64;
        let mut best: Option<&BTreeMap<Token, f64>> = None;
        for len in (0..=prev.len().min(self.max_order)).rev() {
            let context = &prev[prev.len() - len..];
            if let Some(dist) = self.counts.get(context) {
                let total: f64 = dist.values().sum();
                if total >= self.min_context_count {
                    best = Some(dist);
                    break;
                }
            }
        }
        let Some(dist) = best else {
            return 1.0 / k;
        };
        let total: f64 = dist.values().sum();
        let count = dist.get(&target).copied().unwrap_or(0.0);
        (count + self.alpha) / (total + self.alpha * k)
    }

    fn sample_token<R: Rng + ?Sized>(&self, prev: &[Token], rng: &mut R) -> Token {
        let domain = self.domain();
        let weights: Vec<f64> = domain.iter().map(|&t| self.token_prob(prev, t)).collect();
        let total: f64 = weights.iter().sum();
        if total <= 0.0 || !total.is_finite() {
            return domain[rng.gen_range(0..domain.len())];
        }
        let mut r = rng.gen::<f64>() * total;
        for (&token, &w) in domain.iter().zip(weights.iter()) {
            if r < w { return token; }
            r -= w;
        }
        Token::End
    }
}

impl Default for Vomm {
    fn default() -> Self { Self::new() }
}

fn tokens_for(s: &str) -> Vec<Token> {
    let mut tokens = vec![Token::Start];
    tokens.extend(s.chars().map(Token::Ch));
    tokens.push(Token::End);
    tokens
}
