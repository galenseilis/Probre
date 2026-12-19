//! PFA example: exact forward scoring and Baum-Welch training.
//!
//! Run with:
//!   cargo run --example pfa_baum_welch

use pregex::fit_pfa;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pattern = "(PRD|DEV)-[0-9]{2}";
    let examples = [
        "PRD-01", "PRD-01", "PRD-02", "PRD-99", "DEV-07",
    ];

    let pfa = fit_pfa(pattern, &examples)?;
    println!("PFA pattern: {pattern}");
    println!(
        "Fit stats: {} strings, {} matched, {} unmatched",
        pfa.stats.n_strings, pfa.stats.n_matched, pfa.stats.n_unmatched
    );
    println!("Automaton: {} states, {} edges", pfa.state_count(), pfa.edge_count());

    println!("\nScores:");
    for s in ["PRD-01", "DEV-07", "PRD-77", "TST-01"] {
        println!("  {s:<8} log_prob={:>10.4} prob={:.8}", pfa.log_prob(s), pfa.prob(s));
    }

    println!("\nLearned parameters (first 6 values per group):");
    for p in pfa.param_summary() {
        let values: Vec<String> = p.values.iter().take(6)
            .map(|(k, v)| format!("{k}={v:.4}"))
            .collect();
        println!("  {}@{}: {}", p.kind, p.node, values.join(", "));
    }

    println!("\nSamples:");
    let mut rng = StdRng::seed_from_u64(123);
    for _ in 0..6 {
        println!("  {}", pfa.sample(&mut rng));
    }

    Ok(())
}
