use pregex::{fit_hybrid, HybridModel, Pfa, Vomm};
use rand::rngs::StdRng;
use rand::SeedableRng;

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() < tol
}

#[test]
fn vomm_learns_character_statistics() {
    let mut vomm = Vomm::new();
    vomm.fit(&["aaa", "aaa", "bbb"]);
    assert!(vomm.prob("aaa") > vomm.prob("bbb"));
    assert!(vomm.prob("bbb") > 0.0);
    assert!(vomm.alphabet().contains(&'a'));
    assert!(vomm.alphabet().contains(&'b'));
}

#[test]
fn vomm_smooths_unseen_strings() {
    let mut vomm = Vomm::new();
    vomm.fit(&["abc", "abc"]);
    // Every string has non-zero probability thanks to additive smoothing.
    assert!(vomm.prob("xyz") > 0.0);
    assert!(vomm.prob("") > 0.0);
}

#[test]
fn vomm_json_roundtrip_preserves_scores() {
    let mut vomm = Vomm::with_config(2, 0.5, 1.0);
    vomm.fit(&["cat", "cat", "dog"]);
    let json = vomm.to_json().unwrap();
    let restored = Vomm::from_json(&json).unwrap();
    for s in ["cat", "dog", "bird"] {
        assert!(approx(vomm.log_prob(s), restored.log_prob(s), 1e-9), "{s}");
    }
}

#[test]
fn vomm_sample_respects_max_chars() {
    let mut vomm = Vomm::new();
    vomm.fit(&["cat", "dog"]);
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..10 {
        let s = vomm.sample(&mut rng, 5);
        assert!(s.chars().count() <= 5);
    }
}

#[test]
fn hybrid_mixture_never_gives_zero_to_seen_chars() {
    let model = fit_hybrid("[ab]{2}", &["aa", "ab", "bb"]).unwrap();
    // Regex PFA gives zero to "zz"; VOMM fallback keeps it positive.
    assert_eq!(model.pfa.prob("zz"), 0.0);
    assert!(model.vomm.prob("zz") > 0.0);
    assert!(model.prob("zz") > 0.0);
    assert!(model.prob("aa") > model.prob("zz"));
}

#[test]
fn hybrid_lambda_controls_regex_weight() {
    let examples = ["cat", "cat", "dog"];
    let strict = HybridModel::with_config("(cat|dog)", &examples, 1.0, 3, 1.0, 20).unwrap();
    let soft = HybridModel::with_config("(cat|dog)", &examples, 0.0, 3, 1.0, 20).unwrap();
    assert_eq!(strict.prob("bird"), 0.0);
    assert!(soft.prob("bird") > 0.0);
}

#[test]
fn hybrid_tune_lambda_prefers_regex_on_clean_data() {
    let examples = ["AB-1", "AB-2", "CD-3", "EF-4"];
    let mut model = fit_hybrid("[A-Z]{2}-[0-9]", &examples).unwrap();
    let best = model.tune_lambda(&examples);
    assert!(best >= 0.5, "best lambda = {best}");
}

#[test]
fn hybrid_json_roundtrip_preserves_scores() {
    let model = fit_hybrid("[A-Z]{2}-[0-9]", &["AB-1", "CD-2"]).unwrap();
    let json = model.to_json().unwrap();
    let restored = HybridModel::from_json(&json).unwrap();
    for s in ["AB-1", "CD-2", "zzz"] {
        assert!(approx(model.log_prob(s), restored.log_prob(s), 1e-9), "{s}");
    }
}

#[test]
fn hybrid_from_json_rejects_wrong_backend() {
    let mut pfa = Pfa::new("a").unwrap();
    pfa.fit(&["a"]);
    let json = pfa.to_json().unwrap();
    assert!(HybridModel::from_json(&json).is_err());
}
