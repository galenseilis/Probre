//! Integration checks for the evaluation scenario in `examples/evaluate.rs`.
//!
//! A tiny deterministic slice keeps these tests fast: a strict regex rejects
//! near-misses with `-inf`, while the VOMM fallback and the hybrid mixture give
//! them finite scores. No randomness or external data is involved.

use probre::{fit, fit_hybrid, Vomm};

const PATTERN: &str = "[A-Z]{2}-[0-9]{3}";

fn train() -> Vec<&'static str> {
    vec!["AB-123", "AB-456", "AB-000", "CD-789", "CD-123", "EF-000"]
}

fn anomalies() -> Vec<&'static str> {
    // lowercase prefix, wrong separator, 2 digits, 4 digits
    vec!["ab-123", "AB_123", "AB-12", "AB-1234"]
}

#[test]
fn strict_ast_rejects_but_vomm_and_hybrid_smooth_near_misses() {
    let train = train();
    let strict = fit(PATTERN, &train).unwrap();

    // Vomm::new() matches the fallback config used by fit_hybrid (order 3,
    // alpha 1.0), so the same VOMM score can be used in the floor check below.
    let mut vomm = Vomm::new();
    vomm.fit(&train);

    let hybrid = fit_hybrid(PATTERN, &train).unwrap();

    let mut rejected = 0;
    for &s in &anomalies() {
        if strict.log_prob(s) != f64::NEG_INFINITY {
            continue;
        }
        rejected += 1;

        let vomm_lp = vomm.log_prob(s);
        assert!(vomm_lp.is_finite(), "VOMM should smooth '{s}': {vomm_lp}");

        let hybrid_lp = hybrid.log_prob(s);
        assert!(hybrid_lp.is_finite(), "hybrid should smooth '{s}': {hybrid_lp}");

        // For a non-matching string the regex term is -inf, so the mixture
        // reduces exactly to the VOMM term weighted by (1 - lambda).
        let fallback_floor = (1.0 - hybrid.lambda).ln() + vomm_lp;
        assert!(
            hybrid_lp >= fallback_floor - 1e-9,
            "hybrid score {hybrid_lp} below fallback floor {fallback_floor} for '{s}'"
        );
    }
    assert!(rejected > 0, "strict AST should reject at least one near-miss");
}

#[test]
fn tune_lambda_returns_a_value_in_the_unit_interval() {
    let train = train();
    let mut hybrid = fit_hybrid(PATTERN, &train).unwrap();
    let clean_holdout = ["AB-321", "CD-456", "EF-789"];

    let tuned = hybrid.tune_lambda(&clean_holdout);
    assert!((0.0..=1.0).contains(&tuned), "tuned lambda out of range: {tuned}");
    assert!((hybrid.lambda - tuned).abs() <= 1e-12);
}
