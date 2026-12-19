//! Throughput micro-benchmark for the AST, PFA, and hybrid backends.
//!
//! Uses a synthetic structured-ID column generated in code and only the
//! standard library for timing, so it stays deterministic and dependency-free.
//!
//! Run with:
//!   cargo run --example benchmark

use probre::model::DEFAULT_UNBOUNDED_CAP;
use probre::{HybridModel, Pfa, ProbabilisticRegex};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::hint::black_box;
use std::time::Instant;

const PATTERN: &str = "[A-C]{2}-[0-2]{2}";
const N_STRINGS: usize = 200;
const N_SAMPLES: usize = 200;
const EM_ITERATIONS: usize = 5; // keep the debug-mode run quick

/// Generate a deterministic synthetic structured-ID column (e.g. `AB-12`).
fn synthetic_ids(n: usize) -> Vec<String> {
    let letters = ['A', 'B', 'C'];
    let digits = ['0', '1', '2'];
    (0..n)
        .map(|i| {
            format!(
                "{}{}-{}{}",
                letters[i % 3],
                letters[(i / 3) % 3],
                digits[(i / 9) % 3],
                digits[(i / 27) % 3]
            )
        })
        .collect()
}

fn measure<M, F, S, G>(name: &str, refs: &[&str], fit: F, score: S, sample: G)
where
    F: FnOnce() -> M,
    S: Fn(&M, &str) -> f64,
    G: Fn(&M, &mut StdRng) -> String,
{
    let start = Instant::now();
    let model = fit();
    let fit_ms = start.elapsed().as_secs_f64() * 1000.0;

    let start = Instant::now();
    let mut log_acc = 0.0;
    for &s in refs {
        log_acc += score(&model, s);
    }
    let score_secs = start.elapsed().as_secs_f64();
    black_box(log_acc);

    let mut rng = StdRng::seed_from_u64(0x5EED);
    let start = Instant::now();
    let mut len_acc = 0usize;
    for _ in 0..N_SAMPLES {
        len_acc += sample(&model, &mut rng).len();
    }
    let sample_secs = start.elapsed().as_secs_f64();
    black_box(len_acc);

    let score_rate = refs.len() as f64 / score_secs.max(f64::MIN_POSITIVE);
    let sample_rate = N_SAMPLES as f64 / sample_secs.max(f64::MIN_POSITIVE);
    println!("{name:<8} {fit_ms:>10.2} {score_rate:>16.0} {sample_rate:>14.0}");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dataset = synthetic_ids(N_STRINGS);
    let refs: Vec<&str> = dataset.iter().map(String::as_str).collect();

    println!("pattern: {PATTERN}, {} strings, {N_SAMPLES} samples", refs.len());
    println!("{:<8} {:>10} {:>16} {:>14}", "backend", "fit ms", "score/s", "samples/s");
    println!("{:-<8} {:->10} {:->16} {:->14}", "", "", "", "");

    measure(
        "ast",
        &refs,
        || {
            let mut m = ProbabilisticRegex::new(PATTERN).unwrap();
            m.fit_strs(&refs);
            m
        },
        |m, s| m.log_prob(s),
        |m, rng| m.sample(rng),
    );

    measure(
        "pfa",
        &refs,
        || {
            let mut m = Pfa::with_config(PATTERN, 1.0, DEFAULT_UNBOUNDED_CAP, EM_ITERATIONS).unwrap();
            m.fit(&refs);
            m
        },
        |m, s| m.log_prob(s),
        |m, rng| m.sample(rng),
    );

    measure(
        "hybrid",
        &refs,
        || HybridModel::with_config(PATTERN, &refs, 0.8, 3, 1.0, EM_ITERATIONS).unwrap(),
        |m, s| m.log_prob(s),
        |m, rng| m.sample(rng, 12),
    );

    Ok(())
}
