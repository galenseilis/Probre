//! Example: named-group field extraction and regex induction normalization.
//!
//! Run with:
//!   cargo run --example fields_and_induction

use pregex::{fit, normalize, ProbabilisticRegex};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Named groups act as slots in a structured template.
    let pattern = "(?P<kind>PRD|DEV)-(?P<region>[A-Z]{2})-(?P<seq>[0-9]{3})";
    let examples = [
        "PRD-US-001", "PRD-US-002", "DEV-EU-007", "PRD-EU-010",
    ];
    let model: ProbabilisticRegex = fit(pattern, &examples)?;

    println!("Pattern: {pattern}");
    println!("P(PRD-US-001) = {:.6}", model.prob("PRD-US-001"));

    println!("\nExtracted fields:");
    for s in ["PRD-US-001", "DEV-EU-007", "TST-XX-000"] {
        let fields = model.extract_fields(s);
        if fields.is_empty() {
            println!("  {s}: (no match)");
        } else {
            let parts: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            println!("  {s}: {}", parts.join(", "));
        }
    }

    // Inductors often emit dialect-specific syntax. `normalize` maps common
    // constructs into Pregex's supported subset.
    println!("\nInductor output normalization:");
    for raw in [
        "^[A-Z]{2}-\\d{2}$",
        "(?i)^[a-z]+$",
        "[[:alpha:]]{3}[[:digit:]]{2}",
    ] {
        match normalize(raw) {
            Ok(normalized) => println!("  {raw}  ->  {normalized}"),
            Err(e) => println!("  {raw}  ->  ERROR: {e}"),
        }
    }

    Ok(())
}
