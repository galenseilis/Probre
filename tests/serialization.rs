use probre::{fit, fit_pfa, ModelFileError, Pfa, ProbabilisticRegex};

fn close(a: f64, b: f64) -> bool {
    if a.is_infinite() || b.is_infinite() {
        a == b
    } else {
        (a - b).abs() < 1e-9
    }
}

#[test]
fn ast_model_json_roundtrip_preserves_scores() {
    let model = fit("(cat|dog)-[0-9]", &["cat-1", "cat-2", "dog-9"]).unwrap();
    let json = model.to_json().unwrap();
    let restored = ProbabilisticRegex::from_json(&json).unwrap();

    for s in ["cat-1", "dog-9", "bird-1"] {
        assert!(close(model.log_prob(s), restored.log_prob(s)), "{s}");
    }
    assert_eq!(
        model.explain("cat-1").events.len(),
        restored.explain("cat-1").events.len()
    );
}

#[test]
fn pfa_json_roundtrip_preserves_scores_and_params() {
    let model = fit_pfa("[A-Z]{2}-[0-9]", &["AB-1", "AB-2", "CD-9"]).unwrap();
    let json = model.to_json().unwrap();
    let restored = Pfa::from_json(&json).unwrap();

    for s in ["AB-1", "CD-9", "ab-1"] {
        assert!(close(model.log_prob(s), restored.log_prob(s)), "{s}");
    }
    assert_eq!(model.param_summary(), restored.param_summary());
}

#[test]
fn from_json_rejects_wrong_backend() {
    let ast = fit("a", &["a"]).unwrap();
    let json = ast.to_json().unwrap();
    assert!(matches!(
        Pfa::from_json(&json),
        Err(ModelFileError::Invalid(_))
    ));
}

#[test]
fn from_json_rejects_malformed_json() {
    assert!(matches!(
        ProbabilisticRegex::from_json("{not json"),
        Err(ModelFileError::Json(_))
    ));
}
