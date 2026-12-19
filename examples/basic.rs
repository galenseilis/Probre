//! Basic Probre example: learn a tiny distribution over an alternation.
//!
//! Run with:
//!   cargo run --example basic

use probre::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The regex is the structural template. The examples teach probabilities.
    let model = fit("(cat|dog)", &["cat", "cat", "dog"])?;

    println!("Pattern: {}", model.pattern);
    println!("P(cat)  = {:.6}", model.prob("cat"));
    println!("P(dog)  = {:.6}", model.prob("dog"));
    println!("P(bird) = {:.6}", model.prob("bird")); // not in the regex language

    let ex = model.explain("cat");
    println!("\nExplanation for 'cat':");
    println!("  matched  = {}", ex.matched);
    println!("  log_prob = {:.6}", ex.log_prob);
    for ev in &ex.events {
        println!(
            "  - node={} kind={} value={} prob={:.4}",
            ev.node, ev.kind, ev.value, ev.prob
        );
    }

    Ok(())
}
