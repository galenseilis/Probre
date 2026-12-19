//! Anomaly detection example: score strings and flag low-probability ones.
//!
//! The model gives a probability (or log-probability) under the learned template
//! distribution. Strings that don't match the template get probability 0.
//! Among matching strings, rare choices (unusual prefix, rare digit pattern)
//! receive lower scores.
//!
//! Run with:
//!   cargo run --example anomaly_detection

use pregex::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Imagine these are observed product codes from a system.
    let pattern = "(PRD|DEV)-[0-9]{4}";
    let observed = [
        "PRD-0001", "PRD-0002", "PRD-0010", "PRD-0042", "PRD-1337",
        "PRD-2000", "PRD-2001", "DEV-0001", "DEV-0002",
    ];
    let model = fit(pattern, &observed)?;

    // Score incoming strings. Lower log-probability = more anomalous.
    let incoming = [
        "PRD-0003", // common shape
        "DEV-0003", // rarer branch (DEV seen less than PRD)
        "TST-0001", // wrong prefix (matches? no)
        "PRD-9999", // matches template but digit pattern unseen
        "PRD-ABCD", // doesn't match template
    ];

    println!("Pattern: {pattern}");
    println!("Threshold (demo): log_prob < -20.0\n");
    for s in incoming {
        let lp = model.log_prob(s);
        let status = if lp.is_infinite() {
            "REJECT (no match)"
        } else if lp < -20.0 {
            "ANOMALOUS"
        } else {
            "ok"
        };
        println!("{s:<10}  log_prob={lp:>10.4}  {status}");
    }

    Ok(())
}
