use probre::{fit, fit_pfa, Pfa};
use rand::rngs::StdRng;
use rand::SeedableRng;

fn approx(a: f64, b: f64, tol: f64) -> bool { (a - b).abs() < tol }

#[test]
fn pfa_uniform_finite_language_normalizes() {
    let pfa = Pfa::new("[ab]{2}").unwrap();
    let total = pfa.prob("aa") + pfa.prob("ab") + pfa.prob("ba") + pfa.prob("bb");
    assert!(approx(total, 1.0, 1e-9), "total={total}");
}

#[test]
fn pfa_em_learns_alternation() {
    let pfa = fit_pfa("(cat|dog)", &["cat", "cat", "cat", "dog"]).unwrap();
    assert!(pfa.prob("cat") > pfa.prob("dog"));
    assert!(approx(pfa.prob("cat") + pfa.prob("dog"), 1.0, 1e-6));
}

#[test]
fn pfa_em_learns_char_class() {
    let pfa = fit_pfa("[ab]", &["a", "a", "a", "a", "a", "b"]).unwrap();
    assert!(pfa.prob("a") > pfa.prob("b"));
    assert!(approx(pfa.prob("a") + pfa.prob("b"), 1.0, 1e-6));
}

#[test]
fn pfa_em_learns_repeat_count() {
    let pfa = fit_pfa("a{1,3}", &["a", "aa", "aa", "aa", "aaa"]).unwrap();
    assert!(pfa.prob("aa") > pfa.prob("a"));
    assert!(pfa.prob("aaa") > 0.0);
    let total = pfa.prob("a") + pfa.prob("aa") + pfa.prob("aaa");
    assert!(approx(total, 1.0, 1e-6), "total={total}");
}

#[test]
fn pfa_unmatched_strings_have_zero_probability() {
    let pfa = fit_pfa("[A-Z]{2}", &["AB", "CD"]).unwrap();
    assert_eq!(pfa.prob("A1"), 0.0);
    assert_eq!(pfa.log_prob("A1"), f64::NEG_INFINITY);
}

#[test]
fn pfa_em_counts_unmatched() {
    let mut pfa = Pfa::new("[A-Z]{2}").unwrap();
    pfa.fit(&["AB", "a1", "CD"]);
    assert_eq!(pfa.stats.n_strings, 3);
    assert_eq!(pfa.stats.n_matched, 2);
    assert_eq!(pfa.stats.n_unmatched, 1);
}

#[test]
fn pfa_sampling_respects_template() {
    let pfa = fit_pfa("[A-Z]{2}[0-9]{3}", &["AB123", "CD456", "EF789"]).unwrap();
    let mut rng = StdRng::seed_from_u64(7);
    for _ in 0..40 {
        let s = pfa.sample(&mut rng);
        let chars: Vec<char> = s.chars().collect();
        assert_eq!(chars.len(), 5);
        assert!(chars[0].is_ascii_uppercase());
        assert!(chars[1].is_ascii_uppercase());
        assert!(chars[2].is_ascii_digit());
        assert!(chars[3].is_ascii_digit());
        assert!(chars[4].is_ascii_digit());
    }
}

#[test]
fn pfa_agrees_with_ast_on_simple_pattern() {
    let examples = ["cat", "cat", "dog"];
    let ast = fit("(cat|dog)", &examples).unwrap();
    let pfa = fit_pfa("(cat|dog)", &examples).unwrap();
    assert!(approx(ast.prob("cat"), pfa.prob("cat"), 1e-6));
    assert!(approx(ast.prob("dog"), pfa.prob("dog"), 1e-6));
}

#[test]
fn pfa_param_summary_is_exposed() {
    let pfa = Pfa::new("(cat|dog)-[0-9]{2}").unwrap();
    let summary = pfa.param_summary();
    assert!(summary.iter().any(|p| p.kind == "alt"));
    assert!(summary.iter().any(|p| p.kind == "char"));
    assert!(summary.iter().any(|p| p.kind == "repeat"));
}

#[test]
fn viterbi_log_prob_is_at_most_forward_log_prob() {
    // Ambiguous: "aa" can be one `aa` branch or two `a` branches.
    let pfa = fit_pfa("(a|aa)+", &["a", "aa", "aaa", "aaaa"]).unwrap();
    for s in ["a", "aa", "aaa", "aaaa", "aaaaa"] {
        let hard = pfa.viterbi(s).unwrap().0;
        let soft = pfa.log_prob(s);
        assert!(soft.is_finite(), "{s}: soft={soft}");
        assert!(hard <= soft + 1e-9, "{s}: hard={hard} > soft={soft}");
    }
}

#[test]
fn viterbi_path_weights_multiply_to_viterbi_prob() {
    let pfa = fit_pfa("(cat|dog)", &["cat", "cat", "cat", "dog"]).unwrap();
    for s in ["cat", "dog"] {
        let (lp, path) = pfa.viterbi(s).unwrap();
        assert!(!path.is_empty());
        let product: f64 = path.iter().map(|&e| pfa.edge_weight(e)).product();
        assert!(approx(product, lp.exp(), 1e-12), "{s}: product={product} exp={}", lp.exp());
        assert!(approx(product, pfa.viterbi_prob(s), 1e-12));
    }
}

#[test]
fn fit_viterbi_learns_alternation_bias() {
    let mut pfa = Pfa::new("(cat|dog)").unwrap();
    pfa.fit_viterbi(&["cat", "cat", "cat", "cat", "dog"], 10);
    assert!(pfa.prob("cat") > pfa.prob("dog"));
    assert!(approx(pfa.prob("cat") + pfa.prob("dog"), 1.0, 1e-6));
    assert_eq!(pfa.stats.n_strings, 5);
    assert_eq!(pfa.stats.n_matched, 5);
    assert_eq!(pfa.stats.n_unmatched, 0);
}

#[test]
fn viterbi_returns_none_when_no_path_matches() {
    let pfa = fit_pfa("[A-Z]{2}", &["AB", "CD"]).unwrap();
    assert!(pfa.viterbi("A1").is_none());
    assert_eq!(pfa.viterbi_prob("A1"), 0.0);
}
