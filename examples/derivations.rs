use probre::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // An ambiguous template: "aaa" can be derived as a+a+a, aa+a, a+aa, etc.
    let pattern = "(a|aa)+";
    let model = fit(pattern, &["a", "aa", "aaa", "aaaa"])?;

    println!("Pattern: {pattern}");
    println!("String : aaa\n");

    let derivs = model.derivations("aaa");
    println!("Total probability P(aaa) = {:.8}", model.prob("aaa"));
    println!("Number of derivations     = {}\n", derivs.len());

    for (i, d) in derivs.iter().enumerate() {
        println!(
            "derivation #{i}: log_prob = {:.6}, prob = {:.8}",
            d.log_prob, d.prob
        );
        for ev in &d.events {
            println!("  node {:>2}  {:?}", ev.node_id, ev.kind);
        }
        println!();
    }

    // Best derivation convenience.
    if let Some(best) = model.best_derivation("aaa") {
        println!(
            "best_derivation log_prob = {:.6} (matches top of list: {})",
            best.log_prob,
            (best.log_prob - derivs[0].log_prob).abs() < 1e-12
        );
    }

    // Named-group example: markers are visible in the trace.
    let model2 = fit(
        "(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{2})",
        &["AB-12", "CD-34"],
    )?;
    println!("\nPattern: (?P<prefix>[A-Z]{{2}})-(?P<num>[0-9]{{2}})");
    println!("String : AB-12");
    let d = model2.best_derivation("AB-12").unwrap();
    for ev in &d.events {
        println!("  node {:>2}  {:?}", ev.node_id, ev.kind);
    }

    Ok(())
}
