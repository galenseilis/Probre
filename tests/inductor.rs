use pregex::inductor::{from_examples_ast, from_examples_hybrid, from_examples_pfa, induce_pattern, Inductor, InductorError};
use pregex::{normalize, ProbabilisticRegex};

struct MockInductor {
    pattern: String,
}

impl Inductor for MockInductor {
    fn name(&self) -> &str { "mock" }

    fn induce(&self, _strings: &[&str]) -> Result<String, InductorError> {
        Ok(self.pattern.clone())
    }
}

#[test]
fn normalize_handles_common_inductor_dialects() {
    assert_eq!(normalize("^[A-Z]{2}-\\d{2}$").unwrap(), "[A-Z]{2}-\\d{2}");
    assert_eq!(normalize("(?P<code>[a-z]+)").unwrap(), "(?P<code>[a-z]+)");
    assert_eq!(normalize("^[0-9]{4}$").unwrap(), "[0-9]{4}");
}

#[test]
fn normalize_rejects_unsupported_constructs() {
    assert!(normalize("(?=foo)bar").is_err());
    assert!(normalize("a\\1").is_err());
    assert!(normalize("[\\p{L}]+").is_err());
}

#[test]
fn induce_pattern_normalizes_output() {
    let inductor = MockInductor {
        pattern: "^[A-Z]{2}-[0-9]{2}$".to_string(),
    };
    let pattern = induce_pattern(&["AB-12", "CD-34"], &inductor).unwrap();
    assert_eq!(pattern, "[A-Z]{2}-[0-9]{2}");
}

#[test]
fn from_examples_ast_fits_model() {
    let inductor = MockInductor {
        pattern: "^(cat|dog)$".to_string(),
    };
    let model = from_examples_ast(
        &["cat", "cat", "dog"],
        &inductor,
    )
    .unwrap();
    assert!(model.prob("cat") > model.prob("dog"));
    assert_eq!(model.prob("bird"), 0.0);
}

#[test]
fn from_examples_pfa_fits_model() {
    let inductor = MockInductor {
        pattern: "^[ab]+$".to_string(),
    };
    let pfa = from_examples_pfa(&["aa", "ab", "bb"], &inductor).unwrap();
    assert!(pfa.prob("aa") > 0.0);
    assert_eq!(pfa.prob("zz"), 0.0);
}

#[test]
fn from_examples_hybrid_fits_model() {
    let inductor = MockInductor {
        pattern: "^[ab]{2}$".to_string(),
    };
    let model = from_examples_hybrid(&["aa", "ab", "bb"], &inductor).unwrap();
    assert!(model.prob("aa") > 0.0);
    // Hybrid never assigns exactly zero, even outside the regex language.
    assert!(model.prob("zz") > 0.0);
}

#[test]
fn from_examples_rejects_unsupported_inductor_output() {
    let inductor = MockInductor {
        pattern: "a(?=b)".to_string(),
    };
    let result = from_examples_ast(&["ab"], &inductor);
    assert!(result.is_err());
}

#[test]
fn normalized_pattern_is_usable_directly() {
    let pattern = normalize("^(?i)^[a-z]{2}-\\d{2}$").unwrap();
    let mut model = ProbabilisticRegex::new(&pattern).unwrap();
    model.fit_strs(&["AB-12", "cd-34"]);
    assert!(model.prob("AB-12") > 0.0);
    assert!(model.prob("cd-34") > 0.0);
}
