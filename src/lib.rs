//! # Pregex
//!
//! Probabilistic models from regular expressions.
//!
//! Pregex treats a regular expression as a **structural template** over strings.
//! The regex determines *which* strings are possible, while learned parameters
//! determine *how likely* each choice is (alternation branch, repetition count,
//! character-class emission).
//!
//! ## Learning guide
//!
//! The repository contains a complete beginner-to-end curriculum in `docs/`,
//! starting with `docs/01-what-is-pregex.md` and ending with the
//! `docs/16-cookbook.md` recipe collection. No probability or machine-learning
//! background is assumed. Reference material (CLI, Rust API, glossary, and the
//! mathematical appendix) is in the same directory.
//!
//! ## Core idea
//!
//! ```text
//! example strings
//!   -> regex inductor (grex / rexpy / user-provided)
//!   -> regex AST (template structure)
//!   -> probabilistic model (parameters over template choices)
//!   -> fit on observed strings
//!   -> score P(x), sample, explain
//! ```
//!
//! ## Backends
//!
//! - [`model::ProbabilisticRegex`] (default): probabilistic AST model. Fits by
//!   counting choices in max-likelihood derivations; supports `explain`.
//! - [`pfa::Pfa`]: Probabilistic Finite Automaton. Compiles regex to an automaton,
//!   supports exact forward scoring, Baum-Welch (soft EM) training, and Viterbi
//!   (hard EM) decoding/training.
//! - [`vomm::Vomm`]: Variable-order character Markov model; a fallback for noisy data.
//! - [`slot::SlotModel`]: Slot-factorized model over named regex groups, with
//!   per-slot categorical distributions and named-field explanations.
//! - [`hybrid::HybridModel`]: Mixture of the regex PFA and the VOMM fallback.
//! - [`inductor`]: Pluggable regex inductors (`grex`, `rexpy`) with normalization
//!   and "induce then model" convenience functions.
//!
//! ## Quick example
//!
//! ```
//! use pregex::fit;
//!
//! let model = fit("(cat|dog)", &["cat", "cat", "dog"]).unwrap();
//! assert!(model.prob("cat") > model.prob("dog"));
//! assert_eq!(model.prob("bird"), 0.0); // not in regex language
//! ```
//!
//! ## PFA example
//!
//! ```
//! use pregex::fit_pfa;
//!
//! let pfa = fit_pfa("[ab]{2}", &["aa", "ab", "bb"]).unwrap();
//! assert!(pfa.prob("aa") > 0.0);
//! assert!(!pfa.param_summary().is_empty());
//! ```
//!
//! ## Hybrid model (regex + VOMM)
//!
//! ```
//! use pregex::fit_hybrid;
//!
//! let model = fit_hybrid("[A-Z]{2}-[0-9]", &["AB-1", "CD-2"]).unwrap();
//! // Regex assigns zero to non-matching strings; the mixture does not.
//! assert!(model.prob("AB-1") > 0.0);
//! assert!(model.prob("zzz") > 0.0);
//! ```
//!
//! ## Regex induction (optional)
//!
//! ```no_run
//! use pregex::{GrexInductor, Inductor, induce_pattern};
//!
//! // Requires the `grex` executable on PATH.
//! // let pattern = induce_pattern(&["AB-12", "CD-34"], &GrexInductor::default())?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Model persistence
//!
//! All backends support versioned JSON snapshots:
//!
//! ```
//! use pregex::{fit_pfa, Pfa};
//!
//! let model = fit_pfa("[ab]", &["a", "a", "b"]).unwrap();
//! let json = model.to_json().unwrap();
//! let restored = Pfa::from_json(&json).unwrap();
//! assert_eq!(model.prob("a"), restored.prob("a"));
//! ```
//!
//! ## Supported regex subset (MVP)
//!
//! - Literals and escapes (`\d \w \s \D \W \S \n \t \r`, escaped metacharacters)
//! - Wildcard `.` (any char except newline)
//! - Character classes `[abc]`, ranges `[a-z]`, negation `[^...]`
//! - Grouping `(...)`, non-capturing `(?:...)`, named `(?P<name>...)`
//! - Alternation `a|b`
//! - Quantifiers `? * + {m} {m,} {m,n}`
//! - Anchors `^ $` (accepted)
//!
//! See [`parser`] for parse details and [`model`]/[`pfa`] for scoring behavior.

pub mod ast;
pub mod hybrid;
pub mod inductor;
pub mod model;
pub mod parser;
pub mod pfa;
pub mod slot;
pub mod vomm;

pub use hybrid::{fit_hybrid, HybridModel};
pub use inductor::{
    from_examples_ast, from_examples_hybrid, from_examples_pfa, induce_pattern, normalize,
    GrexInductor, Inductor, InductorError, RexpyInductor,
};
pub use model::{
    fit, Derivation, DerivationEvent, DerivationEventKind, Explanation, ExplainEvent, FitStats,
    ModelFileError, PregexError, ProbabilisticRegex,
};
pub use parser::ParseError;
pub use pfa::{fit_pfa, Pfa, PfaParamSummary};
pub use slot::{fit_slot, SlotExplanation, SlotModel};
pub use vomm::{Token, Vomm};
