//! Evaluation harness: strict regex vs pure VOMM vs hybrid mixture (Track D).
//!
//! This example compares four scorers on one deterministic synthetic ID column:
//! a strict AST model (`fit`), a strict PFA (`fit_pfa`), a pure variable-order
//! character Markov model, and the regex+VOMM mixture (`fit_hybrid`) both with
//! its default lambda and with lambda tuned on a small clean-only tuning slice.
//! The PFA/hybrid models are built via `with_config` with 5 EM iterations — the
//! same models as the convenience constructors, just capped for a quick run.
//!
//! How to read the table:
//!
//! - `clean_lp` / `anomaly_lp`: mean natural log-probability on held-out clean
//!   IDs and on near-miss anomalies. Larger (less negative) means more likely.
//! - `separation`: `clean_lp - anomaly_lp`. Positive means clean IDs score
//!   higher than anomalies; `inf` means the strict model assigned `-inf` to
//!   every anomaly (perfect structural rejection).
//! - `AUC`: probability that a randomly chosen clean ID scores above a random
//!   anomaly, plus half the probability of a tie (rank counting with tie
//!   handling). `0.5` is chance, `1.0` is perfect separation.
//!
//! The tuned lambda is chosen only from clean tuning strings, so it can land on
//! a boundary (e.g. `0.00` when the VOMM models the skewed synthetic column
//! better than the smoothed regex); it is not optimized for anomaly detection.
//!
//! The dataset is generated in code with a skewed prefix/digit distribution and
//! fixed near-miss cases. **This is a demonstration harness, not a benchmark on
//! real data**: the absolute numbers depend entirely on this synthetic column
//! and should only be compared with each other, not with other systems.
//!
//! Run with:
//!   cargo run --example evaluate

use probre::model::DEFAULT_UNBOUNDED_CAP;
use probre::{fit, HybridModel, Pfa, Vomm};

const PATTERN: &str = "[A-Z]{2}-[0-9]{3}";
const N_CLEAN: usize = 300;
const N_TRAIN: usize = 240;
const N_ANOMALIES: usize = 60;
const TUNE_SLICE: usize = 12;
const EM_ITERATIONS: usize = 5; // keep the debug-mode run quick
const PREFIXES: [&str; 3] = ["AB", "CD", "EF"];

/// Skewed empirical distribution over 3-digit suffixes (25% `000`, 20% `123`,
/// 15% `999`, 10% `007`, 10% `100`, 20% spread-out suffixes).
fn digits_for(index: usize) -> &'static str {
    const SUFFIXES: [&str; 20] = [
        "000", "000", "000", "000", "000", "123", "123", "123", "123", "999", "999", "999",
        "007", "007", "100", "100", "202", "203", "204", "205",
    ];
    SUFFIXES[index % SUFFIXES.len()]
}

/// 300 clean IDs with 60% `AB`, 30% `CD`, 10% `EF` prefixes. Interleaving by
/// `i % 10` makes the first 240 (train) and last 60 (validation) splits keep
/// exactly the same 6:3:1 prefix ratio.
fn clean_ids() -> Vec<String> {
    let mut seen = [0usize; PREFIXES.len()];
    (0..N_CLEAN)
        .map(|i| {
            let p = match i % 10 {
                0..=5 => 0,
                6..=8 => 1,
                _ => 2,
            };
            let suffix = digits_for(seen[p]);
            seen[p] += 1;
            format!("{}-{}", PREFIXES[p], suffix)
        })
        .collect()
}

/// 60 near-misses: 15 each of lowercase prefix, wrong separator, 2 digits,
/// and 4 digits. Every one is outside the regex language.
fn anomaly_ids() -> Vec<String> {
    (0..N_ANOMALIES)
        .map(|i| {
            let prefix = PREFIXES[(i / 4) % PREFIXES.len()];
            let digits = digits_for(i);
            match i % 4 {
                0 => format!("{}-{}", prefix.to_ascii_lowercase(), digits),
                1 => format!("{}_{}", prefix, digits),
                2 => format!("{}-{}", prefix, &digits[..2]),
                _ => format!("{}-{}{}", prefix, digits, digits.as_bytes()[0] as char),
            }
        })
        .collect()
}

struct Scores {
    clean: Vec<f64>,
    anomalies: Vec<f64>,
}

fn scores(score: impl Fn(&str) -> f64, clean: &[&str], anomalies: &[&str]) -> Scores {
    Scores {
        clean: clean.iter().map(|&s| score(s)).collect(),
        anomalies: anomalies.iter().map(|&s| score(s)).collect(),
    }
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// AUC by rank counting: wins plus half the ties, over all clean/anomaly pairs.
fn auc(clean: &[f64], anomalies: &[f64]) -> f64 {
    let mut favourable = 0.0;
    for &c in clean {
        for &a in anomalies {
            if a < c {
                favourable += 1.0;
            } else if a == c {
                favourable += 0.5;
            }
        }
    }
    favourable / (clean.len() * anomalies.len()) as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dataset = clean_ids();
    let train: Vec<&str> = dataset[..N_TRAIN].iter().map(String::as_str).collect();
    let clean_val: Vec<&str> = dataset[N_TRAIN..].iter().map(String::as_str).collect();
    let anomalies = anomaly_ids();
    let anomaly_refs: Vec<&str> = anomalies.iter().map(String::as_str).collect();

    // Tuning sees only a small slice of clean validation data — never the
    // anomaly labels, which are reserved for evaluation.
    let tuning: Vec<&str> = clean_val[..TUNE_SLICE].to_vec();

    let ast = fit(PATTERN, &train)?;

    let mut pfa = Pfa::with_config(PATTERN, 1.0, DEFAULT_UNBOUNDED_CAP, EM_ITERATIONS)?;
    pfa.fit(&train);

    let mut vomm = Vomm::new();
    vomm.fit(&train);

    let hybrid = HybridModel::with_config(PATTERN, &train, 0.8, 3, 1.0, EM_ITERATIONS)?;
    let mut tuned = hybrid.clone();
    let tuned_lambda = tuned.tune_lambda(&tuning);

    let rows = [
        ("ast", scores(|s| ast.log_prob(s), &clean_val, &anomaly_refs)),
        ("pfa", scores(|s| pfa.log_prob(s), &clean_val, &anomaly_refs)),
        ("vomm", scores(|s| vomm.log_prob(s), &clean_val, &anomaly_refs)),
        ("hybrid", scores(|s| hybrid.log_prob(s), &clean_val, &anomaly_refs)),
        (
            "hybrid(tuned)",
            scores(|s| tuned.log_prob(s), &clean_val, &anomaly_refs),
        ),
    ];

    println!("pattern: {PATTERN}");
    println!(
        "train: {} clean | validation: {} clean + {} anomalies | tuning: {} clean (no anomaly labels)",
        train.len(),
        clean_val.len(),
        anomaly_refs.len(),
        tuning.len()
    );
    println!();
    println!(
        "{:<15} {:>12} {:>12} {:>12} {:>8}",
        "model", "clean_lp", "anomaly_lp", "separation", "AUC"
    );
    println!("{:-<15} {:->12} {:->12} {:->12} {:->8}", "", "", "", "", "");
    for (name, s) in &rows {
        let clean_lp = mean(&s.clean);
        let anomaly_lp = mean(&s.anomalies);
        println!(
            "{:<15} {:>12.3} {:>12.3} {:>12.3} {:>8.3}",
            name,
            clean_lp,
            anomaly_lp,
            clean_lp - anomaly_lp,
            auc(&s.clean, &s.anomalies)
        );
    }
    println!();
    println!("Tuned lambda (clean-only tuning slice): {tuned_lambda:.2}");

    Ok(())
}
