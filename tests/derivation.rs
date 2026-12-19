use pregex::{fit, DerivationEventKind, ProbabilisticRegex};

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn ambiguous_template_has_multiple_derivations() {
    let model = fit("(a|aa)+", &["a", "aa", "aaa"]).unwrap();
    let derivs = model.derivations("aaa");
    assert!(
        derivs.len() > 1,
        "expected multiple derivations for ambiguous 'aaa', got {}",
        derivs.len()
    );
    // best-first ordering
    for w in derivs.windows(2) {
        assert!(w[0].log_prob >= w[1].log_prob);
    }
}

#[test]
fn best_derivation_matches_log_prob_for_unambiguous() {
    let model = fit("[A-Z]{2}-[0-9]{2}", &["AB-12", "CD-34"]).unwrap();
    let d = model.best_derivation("AB-12").expect("should match");
    assert!(approx(d.log_prob, model.log_prob("AB-12"), 1e-12));
    assert!(approx(d.prob, model.prob("AB-12"), 1e-12));
    assert_eq!(model.derivation_count("AB-12"), 1);
}

#[test]
fn derivation_probabilities_sum_to_total_prob() {
    let model = fit("(a|aa)+", &["a", "aa", "aaa", "aaaa"]).unwrap();
    let s = "aaa";
    let derivs = model.derivations(s);
    assert!(!derivs.is_empty());
    let total: f64 = derivs.iter().map(|d| d.prob).sum();
    let model_prob = model.prob(s);
    assert!(
        approx(total, model_prob, 1e-9),
        "sum of derivation probs {total} != model.prob {model_prob}"
    );
    // also check log_prob/prob consistency per derivation
    for d in &derivs {
        assert!(approx(d.prob, d.log_prob.exp(), 1e-12));
    }
}

#[test]
fn group_markers_appear_for_named_groups() {
    let model = fit(
        "(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})",
        &["AB-123", "CD-456"],
    )
    .unwrap();
    let d = model.best_derivation("AB-123").expect("should match");
    let starts: Vec<String> = d
        .events
        .iter()
        .filter_map(|e| match &e.kind {
            DerivationEventKind::GroupStart(name, _) if !name.is_empty() => Some(name.clone()),
            _ => None,
        })
        .collect();
    let ends: Vec<String> = d
        .events
        .iter()
        .filter_map(|e| match &e.kind {
            DerivationEventKind::GroupEnd(name, _) => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert!(starts.contains(&"prefix".to_string()));
    assert!(starts.contains(&"num".to_string()));
    assert!(ends.contains(&"prefix".to_string()));
    assert!(ends.contains(&"num".to_string()));

    // Verify spans correspond to the actual fields.
    let mut prefix_span = None;
    let mut num_span = None;
    let mut open: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for e in &d.events {
        match &e.kind {
            DerivationEventKind::GroupStart(name, pos) if !name.is_empty() => {
                open.insert(name.clone(), *pos);
            }
            DerivationEventKind::GroupEnd(name, end) => {
                if let Some(start) = open.get(name) {
                    let span = (*start, *end);
                    if name == "prefix" { prefix_span = Some(span); }
                    if name == "num" { num_span = Some(span); }
                }
            }
            _ => {}
        }
    }
    let chars: Vec<char> = "AB-123".chars().collect();
    let (ps, pe) = prefix_span.expect("prefix span");
    let (ns, ne) = num_span.expect("num span");
    assert_eq!(chars[ps..pe].iter().collect::<String>(), "AB");
    assert_eq!(chars[ns..ne].iter().collect::<String>(), "123");
}

#[test]
fn no_derivation_for_non_matching_string() {
    let model = fit("[A-Z]{2}", &["AB"]).unwrap();
    assert!(model.derivations("A1").is_empty());
    assert!(model.best_derivation("A1").is_none());
    assert_eq!(model.derivation_count("A1"), 0);
}

#[test]
fn derivation_count_agrees_with_derivations_len() {
    let model = fit("(a|aa)+", &["a", "aa", "aaa"]).unwrap();
    for s in ["a", "aa", "aaa", "aaaa", "b", ""] {
        assert_eq!(
            model.derivation_count(s),
            model.derivations(s).len(),
            "count mismatch for {s:?}"
        );
    }
}

#[test]
fn derivations_include_char_and_repeat_events() {
    // Use a char class so per-character emission events are recorded.
    let model = fit("[ab]{1,3}", &["a", "ab", "ba", "aaa"]).unwrap();
    let d = model.best_derivation("ab").expect("match");
    assert!(d
        .events
        .iter()
        .any(|e| matches!(e.kind, DerivationEventKind::Repeat(2))));
    let chars: Vec<char> = d
        .events
        .iter()
        .filter_map(|e| match e.kind {
            DerivationEventKind::Char(c) => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(chars, vec!['a', 'b']);

    // For a literal repeat, the repeat event is still present (literals emit no char events).
    let model2 = fit("a{1,3}", &["a", "aa", "aaa"]).unwrap();
    let d2 = model2.best_derivation("aa").expect("match");
    assert!(d2
        .events
        .iter()
        .any(|e| matches!(e.kind, DerivationEventKind::Repeat(2))));
}

#[test]
fn best_derivation_none_only_when_no_match() {
    // Ensure the convenience method behaves consistently.
    let model = ProbabilisticRegex::new("(cat|dog)").unwrap();
    assert!(model.best_derivation("cat").is_some());
    assert!(model.best_derivation("bird").is_none());
}
