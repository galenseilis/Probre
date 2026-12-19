//! Slot-factorized template model (Track B).
//!
//! This backend treats a regex with **named capture groups** as a structured
//! template: each `(?P<name>...)` group is a *slot*, and the model learns an
//! independent categorical distribution over the values observed for that slot.
//! The probability of a whole string is the product of its slot probabilities:
//!
//! ```text
//! P(x) = Π_i P(slot_i = value_i(x))
//! ```
//!
//! Field values are obtained with
//! [`ProbabilisticRegex::extract_fields`](crate::model::ProbabilisticRegex::extract_fields),
//! so the regex remains the source of truth for structure. A string that does
//! not match the template gets log-probability `-inf` (strict mode; there is no
//! soft/VOMM fallback in this backend).
//!
//! Each slot distribution is empirical with additive (Laplace) smoothing. We
//! also reserve a small catch-all mass for values never seen during fitting, so
//! unseen values remain possible. All unseen values share that catch-all mass;
//! the model does not attempt to enumerate the regex's value domain.
//!
//! # Reconstruction limits
//!
//! [`SlotModel::sample`] joins sampled slot values using the literal separators
//! found in the pattern's AST. Literals inside unnamed groups are preserved,
//! but non-literal constructs *outside* named groups (character classes,
//! alternations, wildcards) have no learned value and are ignored during
//! reconstruction. Nested named groups are modeled as slots, but only the
//! outermost named group contributes a placeholder to the reconstructed
//! template. Complex nested templates therefore may not reconstruct perfectly.
//!
//! # Examples
//!
//! ```
//! use probre::fit_slot;
//!
//! let model = fit_slot(
//!     "(?P<prefix>[A-Z]{2})-(?P<serial>[0-9]{3})",
//!     &["AB-001", "AB-002", "CD-001"],
//! ).unwrap();
//!
//! assert_eq!(model.slot_names().len(), 2);
//! assert!(model.prob("AB-001") > model.prob("CD-002"));
//! assert!(model.prob("AB-999") > 0.0); // unseen serial, smoothed
//! assert_eq!(model.log_prob("ab-001"), f64::NEG_INFINITY); // strict
//!
//! let ex = model.explain("CD-002");
//! assert!(ex.matched);
//! assert_eq!(ex.fields.len(), 2);
//! assert_eq!(ex.rarity.len(), 2);
//! ```

use crate::ast::Node;
use crate::model::{FitStats, ModelFileError, ProbreError, ProbabilisticRegex};
use crate::parser::parse;
use rand::distributions::{Distribution, WeightedIndex};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// Version written into slot-model JSON snapshots.
const SNAPSHOT_VERSION: u32 = 1;
/// Backend tag written into slot-model JSON snapshots.
const BACKEND: &str = "slot";
/// Guaranteed minimum catch-all probability, even when `alpha` is zero.
const UNSEEN_FLOOR: f64 = 1e-12;

/// One named slot and its learned categorical distribution over observed values.
///
/// Probabilities are computed from the counts collected during fitting with
/// additive smoothing (`alpha`) plus a reserved catch-all mass for values that
/// were not observed. The observed probabilities and [`Slot::unseen_prob`] sum
/// to one.
///
/// # Examples
///
/// ```
/// use probre::fit_slot;
///
/// let model = fit_slot("(?P<kind>[ab])", &["a", "a", "b"]).unwrap();
/// let slot = &model.slots()[0];
///
/// assert_eq!(slot.name, "kind");
/// assert!(slot.prob("a") > slot.prob("b"));
/// assert!(slot.prob("c") > 0.0); // catch-all mass
/// assert!(slot.is_unseen("c"));
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Slot {
    /// Name of the corresponding `(?P<name>...)` capture group.
    pub name: String,
    /// Raw (unnormalized) counts collected during fitting.
    ///
    /// Counts are kept in the snapshot so a restored model can recompute its
    /// smoothed probabilities with the stored `alpha`.
    pub counts: BTreeMap<String, f64>,
    /// Smoothed probability of each observed value.
    pub probabilities: BTreeMap<String, f64>,
    /// Probability mass reserved for values not seen during fitting.
    ///
    /// Every unseen value receives this same probability.
    pub unseen_prob: f64,
}

impl Slot {
    fn new(name: String, counts: BTreeMap<String, f64>, alpha: f64) -> Self {
        let (probabilities, unseen_prob) = smooth_counts(&counts, alpha);
        Self { name, counts, probabilities, unseen_prob }
    }

    /// Probability assigned to `value` by this slot.
    ///
    /// Observed values use their smoothed empirical probability; unobserved
    /// values receive [`Slot::unseen_prob`].
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let model = fit_slot("(?P<x>[ab])", &["a", "a", "b"]).unwrap();
    /// let slot = &model.slots()[0];
    /// assert!(slot.prob("a") > slot.prob("b"));
    /// assert_eq!(slot.prob("z"), slot.unseen_prob);
    /// ```
    pub fn prob(&self, value: &str) -> f64 {
        self.probabilities.get(value).copied().unwrap_or(self.unseen_prob)
    }

    /// Natural log of [`Slot::prob`].
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let model = fit_slot("(?P<x>[ab])", &["a", "b"]).unwrap();
    /// let slot = &model.slots()[0];
    /// assert!((slot.log_prob("a") - slot.prob("a").ln()).abs() < 1e-12);
    /// ```
    pub fn log_prob(&self, value: &str) -> f64 { self.prob(value).ln() }

    /// Returns `true` when `value` was not observed during fitting.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let model = fit_slot("(?P<x>[ab])", &["a"]).unwrap();
    /// let slot = &model.slots()[0];
    /// assert!(!slot.is_unseen("a"));
    /// assert!(slot.is_unseen("b"));
    /// ```
    pub fn is_unseen(&self, value: &str) -> bool { !self.counts.contains_key(value) }
}

/// Per-field log-probability contribution produced by [`SlotModel::explain`].
///
/// # Examples
///
/// ```
/// use probre::fit_slot;
///
/// let model = fit_slot("(?P<x>[ab])", &["a", "a", "b"]).unwrap();
/// let ex = model.explain("a");
/// let c = &ex.fields[0];
/// assert_eq!(c.name, "x");
/// assert_eq!(c.value, "a");
/// assert!((c.log_prob - c.prob.ln()).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SlotContribution {
    /// Slot (named group) that produced this contribution.
    pub name: String,
    /// Extracted value for this slot.
    pub value: String,
    /// Probability of this value under the slot distribution.
    pub prob: f64,
    /// Natural log of [`SlotContribution::prob`].
    pub log_prob: f64,
    /// Whether the value was unseen during fitting (catch-all mass used).
    pub unseen: bool,
}

/// Explanation of a string under a [`SlotModel`].
///
/// `rarity` lists slot names ordered from the *rarest* observed contribution to
/// the most common one (increasing probability, name as a tie-breaker), which
/// makes it easy to report statements like "field `country` is rare".
///
/// # Examples
///
/// ```
/// use probre::fit_slot;
///
/// let model = fit_slot("(?P<a>[ab])-(?P<n>[0-9])", &["a-1", "b-1"]).unwrap();
/// let ex = model.explain("a-1");
/// assert!(ex.matched);
/// assert!(ex.prob > 0.0);
/// assert_eq!(ex.rarity.len(), 2);
///
/// let bad = model.explain("a-12");
/// assert!(!bad.matched);
/// assert!(bad.rarity.is_empty());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SlotExplanation {
    /// String that was explained.
    pub string: String,
    /// Whether the string matched the template.
    pub matched: bool,
    /// Total log-probability (`-inf` when unmatched).
    pub log_prob: f64,
    /// Total probability (`0.0` when unmatched).
    pub prob: f64,
    /// One contribution per named slot (empty when unmatched).
    pub fields: Vec<SlotContribution>,
    /// Slot names ordered from rarest to most common (empty when unmatched).
    pub rarity: Vec<String>,
}

/// Literal or named-slot piece of the reconstructed template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum TemplatePart {
    /// Literal text between slots (anchors removed, escapes unescaped by the parser).
    Lit(String),
    /// Placeholder for a named slot value.
    Slot(String),
}

/// A factorized model over the named groups of a regex template.
///
/// The model is strict: strings that do not match the regex have probability
/// zero / log-probability `-inf`. Use [`SlotModel::with_config`] to choose the
/// smoothing amount, [`SlotModel::fit`] to re-fit parameters, and
/// [`fit_slot`] as a convenience constructor.
///
/// # Examples
///
/// ```
/// use probre::SlotModel;
///
/// let mut model = SlotModel::new("(?P<x>[ab])", &["a", "a", "b"]).unwrap();
/// assert!(model.prob("a") > model.prob("b"));
///
/// model.fit(&["b", "b", "b"]);
/// assert!(model.prob("b") > model.prob("a"));
/// ```
#[derive(Debug, Clone)]
pub struct SlotModel {
    /// Original regex pattern used as the structural template.
    pub pattern: String,
    /// Additive (Laplace) smoothing amount used for slot distributions.
    pub alpha: f64,
    /// Statistics from the most recent fit.
    pub stats: FitStats,
    /// Learned slots in pattern order.
    slots: Vec<Slot>,
    /// Literal/slot pieces used to reconstruct sampled strings.
    template: Vec<TemplatePart>,
    /// Regex model used for validation and field extraction.
    inner: ProbabilisticRegex,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SlotModelSnapshot {
    version: u32,
    backend: String,
    pattern: String,
    alpha: f64,
    template: Vec<TemplatePart>,
    slots: Vec<Slot>,
    stats: FitStats,
}

impl SlotModel {
    /// Build and fit a slot model with default smoothing (`alpha = 1.0`).
    ///
    /// Named groups are discovered from the pattern; each group's values are
    /// extracted from `strings` with
    /// [`ProbabilisticRegex::extract_fields`](crate::model::ProbabilisticRegex::extract_fields).
    /// Non-matching training strings are counted in [`SlotModel::stats`] and
    /// ignored for parameter estimation.
    ///
    /// # Errors
    ///
    /// Returns [`ProbreError::Parse`] if the pattern is invalid/unsupported.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::SlotModel;
    ///
    /// let model = SlotModel::new("(?P<k>[ab])-(?P<v>[0-9])", &["a-1", "b-2"]).unwrap();
    /// assert_eq!(model.slot_names().len(), 2);
    /// assert!(model.prob("a-1") > 0.0);
    /// ```
    pub fn new(pattern: &str, strings: &[&str]) -> Result<Self, ProbreError> {
        Self::with_config(pattern, strings, 1.0)
    }

    /// Build and fit a slot model with explicit additive smoothing.
    ///
    /// `alpha` is clamped to be non-negative. Positive values give every
    /// observed value a non-zero probability and reserve a catch-all mass for
    /// unseen values; `alpha = 0` still reserves a tiny numerical floor.
    ///
    /// # Errors
    ///
    /// Returns [`ProbreError::Parse`] if the pattern is invalid/unsupported.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::SlotModel;
    ///
    /// let model = SlotModel::with_config(
    ///     "(?P<k>[ab])", &["a", "a", "b"], 0.5,
    /// ).unwrap();
    /// assert!(model.slots()[0].unseen_prob > 0.0);
    /// ```
    pub fn with_config(pattern: &str, strings: &[&str], alpha: f64) -> Result<Self, ProbreError> {
        let ast = parse(pattern)?;
        let names = group_names(&ast);
        let mut template = Vec::new();
        build_template(&ast, &mut template);
        let inner = ProbabilisticRegex::new(pattern)?;
        let mut model = Self {
            pattern: pattern.to_string(),
            alpha: alpha.max(0.0),
            stats: FitStats { n_strings: 0, n_matched: 0, n_unmatched: 0 },
            slots: names.into_iter()
                .map(|n| Slot::new(n, BTreeMap::new(), alpha.max(0.0)))
                .collect(),
            template,
            inner,
        };
        model.fit(strings);
        Ok(model)
    }

    /// Re-fit slot distributions from `strings`, replacing previous counts.
    ///
    /// Strings that do not match the template are skipped and counted in
    /// [`SlotModel::stats`].
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let mut model = fit_slot("(?P<x>[ab])", &["a", "b"]).unwrap();
    /// assert_eq!(model.stats.n_matched, 2);
    /// model.fit(&["b", "b", "not a match"]);
    /// assert_eq!(model.stats.n_matched, 2);
    /// assert_eq!(model.stats.n_unmatched, 1);
    /// assert!(model.prob("b") > model.prob("a"));
    /// ```
    pub fn fit(&mut self, strings: &[&str]) -> &mut Self {
        let mut counts: BTreeMap<String, BTreeMap<String, f64>> = self.slots.iter()
            .map(|s| (s.name.clone(), BTreeMap::new()))
            .collect();
        let mut stats = FitStats { n_strings: strings.len(), n_matched: 0, n_unmatched: 0 };

        for &s in strings {
            let fields = match self.fields_for(s) {
                Some(f) => f,
                None => { stats.n_unmatched += 1; continue; }
            };
            stats.n_matched += 1;
            for (name, value) in fields {
                if let Some(c) = counts.get_mut(&name) {
                    *c.entry(value).or_insert(0.0) += 1.0;
                }
            }
        }

        self.slots = self.slots.iter()
            .map(|slot| {
                let c = counts.remove(&slot.name).unwrap_or_default();
                Slot::new(slot.name.clone(), c, self.alpha)
            })
            .collect();
        self.stats = stats;
        self
    }

    /// Named slots in the order they appear in the pattern.
    ///
    /// Nested named groups are included after their enclosing group.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let model = fit_slot("(?P<a>[A-Z])-(?P<b>[0-9])", &["A-1"]).unwrap();
    /// assert_eq!(model.slot_names(), vec!["a".to_string(), "b".to_string()]);
    /// ```
    pub fn slot_names(&self) -> Vec<String> {
        self.slots.iter().map(|s| s.name.clone()).collect()
    }

    /// Learned slots in pattern order.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let model = fit_slot("(?P<x>[ab])", &["a", "b"]).unwrap();
    /// assert_eq!(model.slots().len(), 1);
    /// assert!(model.slots()[0].probabilities.contains_key("a"));
    /// ```
    pub fn slots(&self) -> &[Slot] { &self.slots }

    /// Natural log-probability of a string under the factorized model.
    ///
    /// Returns `-inf` if the string does not match the template. For matching
    /// strings, `log_prob` is the sum of the per-slot log-probabilities.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let model = fit_slot("(?P<x>[ab])", &["a", "a", "b"]).unwrap();
    /// assert!(model.log_prob("a") > model.log_prob("b"));
    /// assert_eq!(model.log_prob("c"), f64::NEG_INFINITY);
    /// ```
    pub fn log_prob(&self, s: &str) -> f64 {
        let fields = match self.fields_for(s) {
            Some(f) => f,
            None => return f64::NEG_INFINITY,
        };
        let mut lp = 0.0;
        for slot in &self.slots {
            let value = fields.get(&slot.name).map(String::as_str).unwrap_or("");
            lp += slot.log_prob(value);
        }
        lp
    }

    /// Probability of a string under the factorized model.
    ///
    /// Returns `0.0` when the string does not match the template.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let model = fit_slot("(?P<x>[ab])", &["a", "a", "b"]).unwrap();
    /// assert!(model.prob("a") > 0.0);
    /// assert_eq!(model.prob("zzz"), 0.0);
    /// ```
    pub fn prob(&self, s: &str) -> f64 {
        let lp = self.log_prob(s);
        if lp.is_infinite() { 0.0 } else { lp.exp() }
    }

    /// Explain a string with per-field contributions and a rarity ranking.
    ///
    /// Non-matching strings produce an explanation with `matched = false`,
    /// `log_prob = -inf`, and empty `fields`/`rarity`.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    ///
    /// let model = fit_slot("(?P<a>[ab])-(?P<n>[0-9])", &["a-1", "a-2", "b-1"]).unwrap();
    /// let ex = model.explain("b-1");
    /// assert_eq!(ex.fields.len(), 2);
    /// assert_eq!(ex.rarity[0], "a"); // "b" was less common
    /// assert!((ex.prob - ex.log_prob.exp()).abs() < 1e-12);
    /// ```
    pub fn explain(&self, s: &str) -> SlotExplanation {
        let fields = match self.fields_for(s) {
            Some(f) => f,
            None => {
                return SlotExplanation {
                    string: s.to_string(),
                    matched: false,
                    log_prob: f64::NEG_INFINITY,
                    prob: 0.0,
                    fields: Vec::new(),
                    rarity: Vec::new(),
                };
            }
        };

        let mut contributions = Vec::with_capacity(self.slots.len());
        let mut lp = 0.0;
        for slot in &self.slots {
            let value = fields.get(&slot.name).cloned().unwrap_or_default();
            let unseen = slot.is_unseen(&value);
            let p = slot.prob(&value);
            lp += p.ln();
            contributions.push(SlotContribution {
                name: slot.name.clone(),
                value,
                prob: p,
                log_prob: p.ln(),
                unseen,
            });
        }

        let mut ranked: Vec<(f64, &str)> = contributions.iter()
            .map(|c| (c.prob, c.name.as_str()))
            .collect();
        ranked.sort_by(|a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
                .then_with(|| a.1.cmp(b.1))
        });
        let rarity = ranked.into_iter().map(|(_, n)| n.to_string()).collect();

        SlotExplanation {
            string: s.to_string(),
            matched: true,
            log_prob: lp,
            prob: lp.exp(),
            fields: contributions,
            rarity,
        }
    }

    /// Sample a string by drawing each slot value and joining literals.
    ///
    /// Only observed values are drawn (conditional on the slot having seen at
    /// least one value); the reserved catch-all mass is never emitted directly
    /// because the model has no concrete unseen value to insert. A slot with no
    /// observed values contributes an empty string.
    ///
    /// Separators are the literal pieces of the pattern's AST. See the
    /// [module docs](crate::slot) for reconstruction limitations.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::fit_slot;
    /// use rand::{rngs::StdRng, SeedableRng};
    ///
    /// let model = fit_slot("(?P<a>[A-Z]{2})-(?P<b>[0-9]{2})", &["AB-12", "CD-34"]).unwrap();
    /// let mut rng = StdRng::seed_from_u64(7);
    /// let s = model.sample(&mut rng);
    /// assert_eq!(s.len(), 5);
    /// assert_eq!(&s[2..3], "-");
    /// ```
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> String {
        let mut values: BTreeMap<String, String> = BTreeMap::new();
        for slot in &self.slots {
            let value = sample_observed(slot, rng).unwrap_or_default();
            values.insert(slot.name.clone(), value);
        }
        let mut out = String::new();
        for part in &self.template {
            match part {
                TemplatePart::Lit(s) => out.push_str(s),
                TemplatePart::Slot(name) => {
                    if let Some(v) = values.get(name) { out.push_str(v); }
                }
            }
        }
        out
    }

    /// Serialize the model to a versioned, human-readable JSON snapshot.
    ///
    /// The snapshot contains the pattern, smoothing configuration, template
    /// pieces, learned counts/probabilities, and fit statistics. Use
    /// [`SlotModel::from_json`] to restore it.
    ///
    /// # Errors
    ///
    /// Returns [`ModelFileError::Json`] if serialization fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::{fit_slot, SlotModel};
    ///
    /// let model = fit_slot("(?P<x>[ab])", &["a", "b"]).unwrap();
    /// let json = model.to_json().unwrap();
    /// assert!(json.contains("\"backend\": \"slot\""));
    /// let restored = SlotModel::from_json(&json).unwrap();
    /// assert_eq!(model.prob("a"), restored.prob("a"));
    /// ```
    pub fn to_json(&self) -> Result<String, ModelFileError> {
        let snapshot = SlotModelSnapshot {
            version: SNAPSHOT_VERSION,
            backend: BACKEND.to_string(),
            pattern: self.pattern.clone(),
            alpha: self.alpha,
            template: self.template.clone(),
            slots: self.slots.clone(),
            stats: self.stats.clone(),
        };
        Ok(serde_json::to_string_pretty(&snapshot)?)
    }

    /// Restore a model from JSON produced by [`SlotModel::to_json`].
    ///
    /// The pattern is re-parsed and the slot names/template are validated;
    /// probabilities are recomputed from the stored counts and `alpha`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelFileError::Json`] for malformed JSON or
    /// [`ModelFileError::Invalid`] for an unsupported version/backend or an
    /// inconsistent snapshot.
    ///
    /// # Examples
    ///
    /// ```
    /// use probre::{fit_slot, ModelFileError, SlotModel};
    ///
    /// let model = fit_slot("(?P<x>[ab])", &["a", "b"]).unwrap();
    /// let json = model.to_json().unwrap();
    /// let restored = SlotModel::from_json(&json).unwrap();
    /// assert_eq!(restored.slot_names(), model.slot_names());
    /// assert!(matches!(
    ///     SlotModel::from_json("{not json"),
    ///     Err(ModelFileError::Json(_))
    /// ));
    /// ```
    pub fn from_json(json: &str) -> Result<Self, ModelFileError> {
        let header: serde_json::Value = serde_json::from_str(json)?;
        if header.get("version").and_then(|v| v.as_u64()) != Some(SNAPSHOT_VERSION as u64) {
            return Err(ModelFileError::Invalid(format!(
                "unsupported version {:?}", header.get("version")
            )));
        }
        if header.get("backend").and_then(|v| v.as_str()) != Some(BACKEND) {
            return Err(ModelFileError::Invalid(format!(
                "expected slot backend, got {:?}", header.get("backend")
            )));
        }

        let snapshot: SlotModelSnapshot = serde_json::from_str(json)?;
        if snapshot.version != SNAPSHOT_VERSION || snapshot.backend != BACKEND {
            return Err(ModelFileError::Invalid(format!(
                "unexpected snapshot header v{} backend {}", snapshot.version, snapshot.backend
            )));
        }

        let ast = parse(&snapshot.pattern)
            .map_err(|e| ModelFileError::Invalid(e.to_string()))?;
        let expected_names = group_names(&ast);
        let stored_names: Vec<String> = snapshot.slots.iter().map(|s| s.name.clone()).collect();
        if expected_names != stored_names {
            return Err(ModelFileError::Invalid(format!(
                "slot names mismatch: pattern has {expected_names:?}, snapshot has {stored_names:?}"
            )));
        }
        let mut expected_template = Vec::new();
        build_template(&ast, &mut expected_template);
        if expected_template != snapshot.template {
            return Err(ModelFileError::Invalid("template does not match pattern".to_string()));
        }

        let inner = ProbabilisticRegex::new(&snapshot.pattern)
            .map_err(|e| ModelFileError::Invalid(e.to_string()))?;
        let alpha = snapshot.alpha.max(0.0);
        let slots = snapshot.slots.into_iter()
            .map(|s| Slot::new(s.name, s.counts, alpha))
            .collect();

        Ok(Self {
            pattern: snapshot.pattern,
            alpha,
            stats: snapshot.stats,
            slots,
            template: expected_template,
            inner,
        })
    }

    fn fields_for(&self, s: &str) -> Option<BTreeMap<String, String>> {
        // Strict structural validation uses the same AST backend as
        // `extract_fields`. We check `log_prob` first because a matching string
        // may legitimately produce no fields (e.g. an optional named group that
        // did not participate, or a pattern with no named groups).
        if !self.inner.log_prob(s).is_finite() {
            return None;
        }
        Some(self.inner.extract_fields(s))
    }
}

/// Convenience constructor: build and fit a [`SlotModel`] in one call.
///
/// Uses default smoothing (`alpha = 1.0`).
///
/// # Errors
///
/// Returns [`ProbreError::Parse`] if the pattern is invalid/unsupported.
///
/// # Examples
///
/// ```
/// use probre::fit_slot;
///
/// let model = fit_slot("(?P<kind>[ab])-(?P<n>[0-9])", &["a-1", "b-2"]).unwrap();
/// assert!(model.prob("a-1") > 0.0);
/// assert_eq!(model.log_prob("a-x"), f64::NEG_INFINITY);
/// ```
pub fn fit_slot(pattern: &str, strings: &[&str]) -> Result<SlotModel, ProbreError> {
    SlotModel::new(pattern, strings)
}

/// Observed values plus a catch-all bucket, normalized to sum to one.
fn smooth_counts(counts: &BTreeMap<String, f64>, alpha: f64) -> (BTreeMap<String, f64>, f64) {
    let alpha = alpha.max(0.0);
    let total: f64 = counts.values().sum();
    let denom = total + alpha * (counts.len() as f64 + 1.0);
    if denom <= 0.0 {
        return (BTreeMap::new(), 1.0);
    }
    let mut probs = BTreeMap::new();
    for (value, &count) in counts {
        probs.insert(value.clone(), (count + alpha) / denom);
    }
    let raw_unseen = alpha / denom;
    let unseen = if raw_unseen > 0.0 { raw_unseen } else { UNSEEN_FLOOR };
    if unseen != raw_unseen {
        // Keep the observed distribution normalized after introducing the floor.
        let scale = (1.0 - unseen) / (1.0 - raw_unseen);
        for p in probs.values_mut() { *p *= scale; }
    }
    (probs, unseen)
}

fn sample_observed<R: Rng + ?Sized>(slot: &Slot, rng: &mut R) -> Option<String> {
    let values: Vec<&String> = slot.probabilities.keys().collect();
    if values.is_empty() { return None; }
    let weights: Vec<f64> = slot.probabilities.values().copied().collect();
    let dist = WeightedIndex::new(weights).ok()?;
    Some(values[dist.sample(rng)].clone())
}

fn group_names(node: &Node) -> Vec<String> {
    let mut out = Vec::new();
    collect_group_names(node, &mut out);
    out
}

fn collect_group_names(node: &Node, out: &mut Vec<String>) {
    match node {
        Node::Group { name, child } => {
            if let Some(n) = name {
                if !out.contains(n) { out.push(n.clone()); }
            }
            collect_group_names(child, out);
        }
        Node::Sequence(parts) | Node::Alternation(parts) => {
            for p in parts { collect_group_names(p, out); }
        }
        Node::Repeat { child, .. } => collect_group_names(child, out),
        _ => {}
    }
}

fn build_template(node: &Node, out: &mut Vec<TemplatePart>) {
    match node {
        Node::Literal(s) => {
            if s.is_empty() { return; }
            if let Some(TemplatePart::Lit(prev)) = out.last_mut() {
                prev.push_str(s);
            } else {
                out.push(TemplatePart::Lit(s.clone()));
            }
        }
        Node::Group { name: Some(n), .. } => out.push(TemplatePart::Slot(n.clone())),
        Node::Group { name: None, child } => build_template(child, out),
        Node::Sequence(parts) => {
            for p in parts { build_template(p, out); }
        }
        // A repeated group contributes one slot value (the full match).
        Node::Repeat { child, .. } => build_template(child, out),
        // Non-literal constructs outside named groups have no sampled value.
        _ => {}
    }
}
