use probre::{fit, ProbabilisticRegex};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn approx(a: f64, b: f64) -> bool { (a - b).abs() < 1e-6 }

#[test]
fn literal_prob() {
    let m = fit("abc", &["abc", "abc"]).unwrap();
    assert!(approx(m.prob("abc"), 1.0));
    assert!(approx(m.prob("abd"), 0.0));
}

#[test]
fn alternation_learns_weights() {
    let m = fit("(cat|dog)", &["cat", "cat", "dog"]).unwrap();
    assert!(m.prob("cat") > m.prob("dog"));
    assert!(approx(m.prob("cat") + m.prob("dog"), 1.0));
}

#[test]
fn char_class_learns_distribution() {
    let m = fit("[ab]", &["a", "a", "a", "b"]).unwrap();
    assert!(m.prob("a") > m.prob("b"));
    assert!(approx(m.prob("a") + m.prob("b"), 1.0));
}

#[test]
fn quantifier_learns_length() {
    let m = fit("a{1,3}", &["a", "aa", "aa", "aaa"]).unwrap();
    assert!(m.prob("aa") > m.prob("a"));
    assert!(m.prob("aaa") > 0.0);
    let total = m.prob("a") + m.prob("aa") + m.prob("aaa");
    assert!(approx(total, 1.0), "total={total}");
}

#[test]
fn structured_id() {
    let m = fit("[A-Z]{2}-[0-9]{2}", &["AB-12", "AB-34", "CD-99"]).unwrap();
    assert!(m.prob("AB-12") > 0.0);
    assert!(approx(m.prob("ab-12"), 0.0));
    let mut rng = StdRng::seed_from_u64(0);
    let s = m.sample(&mut rng);
    assert_eq!(s.len(), 5);
    assert_eq!(&s[2..3], "-");
}

#[test]
fn explain_matched() {
    let m = fit("(cat|dog)", &["cat", "cat", "dog"]).unwrap();
    let e = m.explain("cat");
    assert!(e.matched);
    assert!(e.prob > 0.0);
    assert!(e.events.iter().any(|ev| ev.kind == "alt" && ev.value == "0"));
}

#[test]
fn unmatched() {
    let m = fit("[A-Z]{2}", &["AB"]).unwrap();
    let e = m.explain("A1");
    assert!(!e.matched);
    assert!(e.log_prob.is_infinite());
}

#[test]
fn sampling_respects_regex() {
    let pattern = "[A-Z]{2}[0-9]{3}";
    let m = fit(pattern, &["AB123", "CD456", "EF789"]).unwrap();
    let mut rng = StdRng::seed_from_u64(42);
    // simple manual check: regex-like constraints
    for _ in 0..30 {
        let s = m.sample(&mut rng);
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
fn extract_named_group_fields() {
    let model = fit("(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})", &["AB-123"]).unwrap();
    let fields = model.extract_fields("AB-123");
    assert_eq!(fields.get("prefix").map(String::as_str), Some("AB"));
    assert_eq!(fields.get("num").map(String::as_str), Some("123"));
    assert!(model.extract_fields("zzz").is_empty());
}

#[test]
fn parse_error() {
    let e = ProbabilisticRegex::new("(abc");
    assert!(e.is_err());
}
