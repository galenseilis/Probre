//! Hybrid regex + VOMM model (Track D).
//!
//! Real-world string columns are often only *mostly* described by a regex.
//! A strict regex model assigns probability zero to near-misses, which makes
//! anomaly scoring brittle. This module combines a regex template model with a
//! variable-order character Markov model (VOMM) fallback:
//!
//! ```text
//! P(x) = lambda * P_regex(x) + (1 - lambda) * P_vomm(x)
//! ```
//!
//! The regex component uses [`Pfa`] (exact forward scoring, Baum-Welch
//! training). The VOMM component uses [`Vomm`] with additive smoothing, so it
//! assigns non-zero probability to any string over its learned alphabet.
//! `lambda` can be supplied manually or tuned on held-out data by maximizing
//! held-out log-likelihood.

use crate::model::{FitStats, ModelFileError, PregexError, DEFAULT_UNBOUNDED_CAP};
use crate::pfa::Pfa;
use crate::vomm::Vomm;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HybridSnapshot {
    version: u32,
    backend: String,
    pattern: String,
    lambda: f64,
    pfa: String,
    vomm: String,
    stats: FitStats,
}

/// A mixture of a regex template model and a character-level VOMM.
#[derive(Debug, Clone)]
pub struct HybridModel {
    /// Original regex pattern.
    pub pattern: String,
    /// Weight of the regex component (`0 <= lambda <= 1`).
    pub lambda: f64,
    /// Regex component (PFA backend).
    pub pfa: Pfa,
    /// Fallback character Markov model.
    pub vomm: Vomm,
    /// Statistics from the most recent fit.
    pub stats: FitStats,
}

impl HybridModel {
    /// Build and fit a hybrid model with default settings.
    ///
    /// Defaults: `lambda = 0.8`, VOMM order 3, PFA with 20 EM iterations.
    pub fn new(pattern: &str, strings: &[&str]) -> Result<Self, PregexError> {
        Self::with_config(pattern, strings, 0.8, 3, 1.0, 20)
    }

    /// Build and fit a hybrid model with explicit configuration.
    pub fn with_config(
        pattern: &str,
        strings: &[&str],
        lambda: f64,
        vomm_order: usize,
        vomm_alpha: f64,
        em_iterations: usize,
    ) -> Result<Self, PregexError> {
        let mut pfa = Pfa::with_config(pattern, 1.0, DEFAULT_UNBOUNDED_CAP, em_iterations)?;
        pfa.fit(strings);
        let mut vomm = Vomm::with_config(vomm_order, vomm_alpha, 1.0);
        vomm.fit(strings);
        let stats = pfa.stats.clone();
        Ok(Self {
            pattern: pattern.to_string(),
            lambda: lambda.clamp(0.0, 1.0),
            pfa,
            vomm,
            stats,
        })
    }

    /// Log-probability of a string under the mixture.
    pub fn log_prob(&self, s: &str) -> f64 {
        let lp_regex = self.pfa.log_prob(s);
        let lp_vomm = self.vomm.log_prob(s);
        log_mix(self.lambda, lp_regex, lp_vomm)
    }

    /// Probability of a string under the mixture.
    pub fn prob(&self, s: &str) -> f64 {
        let lp = self.log_prob(s);
        if lp.is_infinite() { 0.0 } else { lp.exp() }
    }

    /// Sample a string: with probability `lambda` from the regex component,
    /// otherwise from the VOMM fallback.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R, max_chars: usize) -> String {
        if rng.gen::<f64>() < self.lambda {
            self.pfa.sample(rng)
        } else {
            self.vomm.sample(rng, max_chars)
        }
    }

    /// Tune `lambda` on held-out strings by maximizing log-likelihood.
    ///
    /// Returns the best lambda found on a grid of 21 values (`0.0, 0.05, ...,
    /// 1.0`) and updates `self.lambda`.
    pub fn tune_lambda(&mut self, validation: &[&str]) -> f64 {
        let mut best_lambda = self.lambda;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..=20 {
            let lambda = i as f64 / 20.0;
            let score: f64 = validation.iter()
                .map(|&s| log_mix(lambda, self.pfa.log_prob(s), self.vomm.log_prob(s)))
                .sum();
            if score > best_score {
                best_score = score;
                best_lambda = lambda;
            }
        }
        self.lambda = best_lambda;
        best_lambda
    }

    /// Serialize the hybrid model to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, ModelFileError> {
        let snapshot = HybridSnapshot {
            version: 1,
            backend: "hybrid".to_string(),
            pattern: self.pattern.clone(),
            lambda: self.lambda,
            pfa: self.pfa.to_json()?,
            vomm: self.vomm.to_json()?,
            stats: self.stats.clone(),
        };
        Ok(serde_json::to_string_pretty(&snapshot)?)
    }

    /// Restore a hybrid model from JSON produced by [`to_json`](Self::to_json).
    pub fn from_json(json: &str) -> Result<Self, ModelFileError> {
        let header: serde_json::Value = serde_json::from_str(json)?;
        if header.get("version").and_then(|v| v.as_u64()) != Some(1) {
            return Err(ModelFileError::Invalid(format!(
                "unsupported version {:?}", header.get("version")
            )));
        }
        if header.get("backend").and_then(|v| v.as_str()) != Some("hybrid") {
            return Err(ModelFileError::Invalid(format!(
                "expected hybrid backend, got {:?}", header.get("backend")
            )));
        }
        let snap: HybridSnapshot = serde_json::from_str(json)?;
        Ok(Self {
            pattern: snap.pattern,
            lambda: snap.lambda.clamp(0.0, 1.0),
            pfa: Pfa::from_json(&snap.pfa)?,
            vomm: Vomm::from_json(&snap.vomm)
                .map_err(|e| ModelFileError::Invalid(e.to_string()))?,
            stats: snap.stats,
        })
    }
}

fn log_mix(lambda: f64, lp_a: f64, lp_b: f64) -> f64 {
    if lambda <= 0.0 {
        return lp_b;
    }
    if lambda >= 1.0 {
        return lp_a;
    }
    let a = lambda.ln() + lp_a;
    let b = (1.0 - lambda).ln() + lp_b;
    let max = a.max(b);
    if max.is_infinite() {
        return max;
    }
    max + ((a - max).exp() + (b - max).exp()).ln()
}

/// Convenience constructor: build and fit a hybrid model in one call.
pub fn fit_hybrid(pattern: &str, strings: &[&str]) -> Result<HybridModel, PregexError> {
    HybridModel::new(pattern, strings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_mix_normalizes() {
        // Both components assign log-probability -1 (i.e. probability e^-1).
        // With lambda=0.5 the mixture probability is also e^-1.
        let lp = log_mix(0.5, -1.0, -1.0);
        assert!((lp - (-1.0)).abs() < 1e-12, "lp={lp}");
        assert!((lp.exp() - (-1.0f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn log_mix_handles_infinity() {
        let half = 0.5f64.ln();
        assert!((log_mix(0.5, f64::NEG_INFINITY, 0.0) - half).abs() < 1e-12);
        assert_eq!(log_mix(1.0, f64::NEG_INFINITY, 0.0), f64::NEG_INFINITY);
        assert_eq!(log_mix(0.0, f64::NEG_INFINITY, 0.0), 0.0);
    }
}
