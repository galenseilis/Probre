//! Slot-factorized template model for structured IDs.
//!
//! Each named capture group becomes an independently learned slot. The example
//! fits a template, scores candidate IDs, explains which fields are rare, and
//! samples synthetic IDs from the learned slot distributions.
//!
//! Run with:
//!   cargo run --example slot_model

use pregex::{fit_slot, SlotModel};
use rand::rngs::StdRng;
use rand::SeedableRng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pattern = "^(?P<region>[A-Z]{2})-(?P<kind>[A-Z])-(?P<serial>[0-9]{3})$";
    let examples = [
        "US-A-001", "US-A-002", "US-A-003", "US-B-001",
        "CA-A-001", "CA-A-002", "GB-B-007",
    ];

    let model = fit_slot(pattern, &examples)?;
    println!("Pattern: {pattern}");
    println!(
        "Slots: {:?} (fit {} strings, {} unmatched)",
        model.slot_names(), model.stats.n_matched, model.stats.n_unmatched
    );

    println!("\nLearned slot distributions:");
    for slot in model.slots() {
        println!("  {}: {:?} (unseen mass {:.4})", slot.name, slot.probabilities, slot.unseen_prob);
    }

    println!("\nScores and explanations:");
    for s in ["US-A-001", "CA-A-002", "US-C-001", "ZZ-A-001", "US-A-abc"] {
        let ex = model.explain(s);
        if !ex.matched {
            println!("  {s}: does not match template (log_prob = -inf)");
            continue;
        }
        println!(
            "  {s}: log_prob={:.4} prob={:.5}",
            ex.log_prob, ex.prob
        );
        for c in &ex.fields {
            let flag = if c.unseen { " (unseen)" } else { "" };
            println!(
                "      {:<7} = {:<4} log P = {:.4}{}",
                c.name, c.value, c.log_prob, flag
            );
        }
        println!("      rarest field: {}", ex.rarity[0]);
    }

    println!("\nSampled IDs:");
    let mut rng = StdRng::seed_from_u64(7);
    for _ in 0..6 {
        println!("  {}", model.sample(&mut rng));
    }

    // The JSON snapshot doubles as an exported schema of the learned template.
    let json = model.to_json()?;
    let restored = SlotModel::from_json(&json)?;
    assert_eq!(restored.log_prob("US-A-001"), model.log_prob("US-A-001"));
    println!("\nJSON snapshot: {} bytes, backend=slot", json.len());

    Ok(())
}
