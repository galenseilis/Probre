//! Integration tests for the slot-factorized template model (Track B).

use pregex::{fit_slot, ModelFileError, SlotExplanation, SlotModel};
use rand::rngs::StdRng;
use rand::SeedableRng;

fn close(a: f64, b: f64) -> bool {
    if a.is_infinite() || b.is_infinite() { a == b } else { (a - b).abs() < 1e-9 }
}

fn id_model() -> SlotModel {
    fit_slot(
        "(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})",
        &["AB-123", "AB-456", "CD-123"],
    )
    .unwrap()
}

#[test]
fn fits_named_slots_from_training_strings() {
    let model = id_model();
    assert_eq!(
        model.slot_names(),
        vec!["prefix".to_string(), "num".to_string()]
    );
    assert_eq!(model.stats.n_strings, 3);
    assert_eq!(model.stats.n_matched, 3);
    assert_eq!(model.stats.n_unmatched, 0);

    let prefix = &model.slots()[0];
    assert!((prefix.prob("AB") - 0.5).abs() < 1e-9);
    assert!(close(prefix.prob("CD"), 1.0 / 3.0));
    assert!(prefix.prob("AB") > prefix.prob("CD"));

    let num = &model.slots()[1];
    assert!((num.prob("123") - 0.5).abs() < 1e-9);
    assert!(close(num.prob("456"), 1.0 / 3.0));

    // Re-fitting replaces previous counts.
    let mut model = model;
    model.fit(&["CD-456", "nope"]);
    assert_eq!(model.stats.n_matched, 1);
    assert_eq!(model.stats.n_unmatched, 1);
    assert!(model.prob("CD-456") > model.prob("AB-123"));
}

#[test]
fn log_prob_orders_common_vs_rare_vs_unseen() {
    let model = id_model();
    let common = model.log_prob("AB-123");
    let rare = model.log_prob("CD-456");
    let unseen = model.log_prob("AB-999");

    assert!(common > rare, "common={common} rare={rare}");
    assert!(rare > unseen, "rare={rare} unseen={unseen}");
    assert!(close(common, 0.5_f64.ln() * 2.0));
    assert!(model.prob("AB-123") > model.prob("AB-999"));
}

#[test]
fn unseen_slot_values_are_smoothed() {
    let model = id_model();
    let num = &model.slots()[1];
    assert!(num.unseen_prob > 0.0);
    assert!(close(num.unseen_prob, 1.0 / 6.0));
    assert!(num.prob("999") > 0.0);
    assert_eq!(num.prob("999"), num.unseen_prob);
    assert!(num.prob("123") > num.prob("999"));
    assert!(num.is_unseen("999"));
    assert!(!num.is_unseen("123"));

    // Zero alpha still reserves a tiny numerical floor.
    let strict = SlotModel::with_config("(?P<x>[ab])", &["a", "a"], 0.0).unwrap();
    assert!(strict.slots()[0].unseen_prob > 0.0);
    assert!(strict.prob("b") > 0.0);
    assert!(strict.prob("a") > strict.prob("b"));
}

#[test]
fn explain_ranks_rare_fields_first() {
    let model = fit_slot(
        "(?P<country>[A-Z]{2})-(?P<kind>[ab])",
        &["US-a", "US-a", "US-a", "US-b", "ZZ-b"],
    )
    .unwrap();

    let ex: SlotExplanation = model.explain("ZZ-b");
    assert!(ex.matched);
    assert_eq!(ex.fields.len(), 2);
    assert_eq!(ex.rarity, vec!["country".to_string(), "kind".to_string()]);
    assert!(ex.fields.iter().any(|c| c.name == "country" && c.value == "ZZ"));
    assert!(close(ex.prob, ex.log_prob.exp()));
    for c in &ex.fields {
        assert!(close(c.log_prob, c.prob.ln()));
        assert!(!c.unseen);
    }

    // An unseen field value is even rarer than a rare observed one.
    let unseen = model.explain("QQ-b");
    assert!(unseen.matched);
    assert_eq!(unseen.rarity[0], "country");
    assert!(unseen.fields.iter().any(|c| c.name == "country" && c.unseen));
}

#[test]
fn json_roundtrip_preserves_scores_and_schema() {
    let model = id_model();
    let json = model.to_json().unwrap();
    assert!(json.contains("\"backend\": \"slot\""));
    assert!(json.contains("\"version\": 1"));

    let restored = SlotModel::from_json(&json).unwrap();
    assert_eq!(restored.pattern, model.pattern);
    assert_eq!(restored.slot_names(), model.slot_names());
    assert_eq!(restored.stats, model.stats);
    for s in ["AB-123", "CD-456", "AB-999", "ab-123"] {
        assert!(close(model.log_prob(s), restored.log_prob(s)), "{s}");
    }
    for (a, b) in model.slots().iter().zip(restored.slots().iter()) {
        assert_eq!(a, b);
    }

    // Wrong backend/version and malformed JSON are rejected.
    assert!(matches!(
        SlotModel::from_json("{not json"),
        Err(ModelFileError::Json(_))
    ));
    let mut wrong: serde_json::Value = serde_json::from_str(&json).unwrap();
    wrong["backend"] = serde_json::json!("ast");
    assert!(matches!(
        SlotModel::from_json(&wrong.to_string()),
        Err(ModelFileError::Invalid(_))
    ));
}

#[test]
fn sampling_respects_template() {
    let model = fit_slot(
        "(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})",
        &["AB-123", "AB-456", "CD-123", "EF-789"],
    )
    .unwrap();
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..40 {
        let s = model.sample(&mut rng);
        let chars: Vec<char> = s.chars().collect();
        assert_eq!(chars.len(), 6, "sample={s}");
        assert!(chars[0].is_ascii_uppercase());
        assert!(chars[1].is_ascii_uppercase());
        assert_eq!(chars[2], '-');
        assert!(chars[3..].iter().all(|c| c.is_ascii_digit()));

        // Samples only use observed slot values, so they match and score > 0.
        let ex = model.explain(&s);
        assert!(ex.matched, "sample={s}");
        assert!(ex.prob > 0.0, "sample={s}");
        assert!(!ex.fields.iter().any(|c| c.unseen), "sample={s}");
    }
}

#[test]
fn non_matching_string_has_neg_inf_log_prob() {
    let model = id_model();
    assert_eq!(model.log_prob("AB12"), f64::NEG_INFINITY);
    assert_eq!(model.prob("AB12"), 0.0);

    let ex = model.explain("AB12");
    assert!(!ex.matched);
    assert_eq!(ex.log_prob, f64::NEG_INFINITY);
    assert_eq!(ex.prob, 0.0);
    assert!(ex.fields.is_empty());
    assert!(ex.rarity.is_empty());
}

#[test]
fn invalid_pattern_is_rejected() {
    assert!(fit_slot("(?P<bad>[A-Z]", &["A"]).is_err());
}
