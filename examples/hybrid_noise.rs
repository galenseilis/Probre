//! Hybrid model example: regex template + VOMM fallback for noisy data.
//!
//! A strict regex model assigns probability zero to near-misses. The hybrid
//! model keeps a small amount of probability mass for the character-level
//! fallback, so "almost valid" strings get a low but non-zero score.
//!
//! Run with:
//!   cargo run --example hybrid_noise

use pregex::fit_hybrid;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pattern = "[A-Z]{2}-[0-9]{2}";
    let examples = [
        "AB-12", "AB-34", "CD-56", "EF-78", "GH-90",
    ];

    let mut model = fit_hybrid(pattern, &examples)?;
    println!("Pattern: {pattern}");
    println!("Lambda (regex weight): {:.2}", model.lambda);

    println!("\nScores (strict PFA vs hybrid mixture):");
    for s in ["AB-12", "CD-99", "ab-12", "AB12", "zzz"] {
        let pfa_p = model.pfa.prob(s);
        let hybrid_p = model.prob(s);
        println!(
            "  {:<8} PFA={:>12.8e}  hybrid={:>12.8e}",
            s, pfa_p, hybrid_p
        );
    }

    // Tune lambda on held-out clean data; it should stay high.
    let validation = ["AB-11", "CD-22", "EF-33"];
    let best = model.tune_lambda(&validation);
    println!("\nTuned lambda on held-out clean data: {best:.2}");

    println!("\nSamples (mix of regex and fallback):");
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..8 {
        println!("  {}", model.sample(&mut rng, 8));
    }

    Ok(())
}
