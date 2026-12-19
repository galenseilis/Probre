//! Structured ID example: fit a regex template to observed IDs, then score and sample.
//!
//! This mirrors a common use case for regex inductors (grex/rexpy): you infer or
//! write a template for structured strings, then Pregex learns which values are
//! common.
//!
//! Run with:
//!   cargo run --example structured_ids

use pregex::fit;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Template: two uppercase letters, dash, two digits.
    // (You could obtain a similar pattern from grex or rexpy.)
    let pattern = "[A-Z]{2}-[0-9]{2}";
    let examples = [
        "AB-12", "AB-34", "AB-56", "CD-12", "CD-99", "EF-00",
    ];

    let model = fit(pattern, &examples)?;
    println!("Pattern: {pattern}");
    println!(
        "Fit stats: {} strings, {} matched, {} unmatched",
        model.stats.n_strings, model.stats.n_matched, model.stats.n_unmatched
    );

    // Score some candidates.
    let candidates = ["AB-12", "AB-77", "ZZ-99", "ab-12", "AB-123"];
    println!("\nScores:");
    for s in candidates {
        let lp = model.log_prob(s);
        println!("  {s:>7}  log_prob={lp:>10.4}  prob={:.8}", model.prob(s));
    }

    // Sample synthetic strings from the learned distribution.
    println!("\nSamples:");
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..8 {
        println!("  {}", model.sample(&mut rng));
    }

    // Explain why a string is (un)likely.
    println!("\nExplain AB-12:");
    let ex = model.explain("AB-12");
    for ev in &ex.events {
        println!(
            "  node={:<10} kind={:<6} value={:<4} prob={:.6}",
            ev.node, ev.kind, ev.value, ev.prob
        );
    }

    Ok(())
}
