//! Serialization example: save/restore a fitted model as JSON.
//!
//! Run with:
//!   cargo run --example serialization

use probre::{fit, fit_pfa, Pfa, ProbabilisticRegex};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // AST backend
    let ast = fit("(cat|dog)", &["cat", "cat", "dog"])?;
    let ast_json = ast.to_json()?;
    let ast_restored = ProbabilisticRegex::from_json(&ast_json)?;
    println!("AST roundtrip P(cat) = {}", ast_restored.prob("cat"));

    // PFA backend
    let pfa = fit_pfa("[A-Z]{2}-[0-9]", &["AB-1", "AB-2", "CD-9"])?;
    let pfa_json = pfa.to_json()?;
    let pfa_restored = Pfa::from_json(&pfa_json)?;
    println!("PFA roundtrip P(AB-1) = {}", pfa_restored.prob("AB-1"));

    // The JSON is pretty-printed and versioned; show the first few lines.
    println!("\nPFA JSON preview:");
    for line in pfa_json.lines().take(8) {
        println!("{line}");
    }
    println!("...");

    Ok(())
}
