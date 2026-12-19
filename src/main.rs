use probre::model::DEFAULT_UNBOUNDED_CAP;
use probre::inductor::{GrexInductor, RexpyInductor};
use probre::{fit_hybrid, induce_pattern, normalize, HybridModel, Pfa, ProbabilisticRegex};
use rand::SeedableRng;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Ast,
    Pfa,
    Hybrid,
}

enum LoadedModel {
    Ast(ProbabilisticRegex),
    Pfa(Pfa),
    Hybrid(HybridModel),
}

fn usage() -> &'static str {
    "probre - probabilistic models from regular expressions\n\n\
Usage:\n\
  probre fit     --pattern <REGEX> --examples <FILE> [--model <ast|pfa|hybrid>] [--save <FILE>]\n\
  probre score   [--pattern <REGEX> | --load <FILE>] [--examples <FILE>] [--strings <FILE>] [--model <ast|pfa|hybrid>] [<STRING>...]\n\
  probre sample  [--pattern <REGEX> | --load <FILE>] [--examples <FILE>] [--model <ast|pfa|hybrid>] [-n <N>] [--seed <SEED>]\n\
  probre explain --pattern <REGEX> [--examples <FILE>] --string <STRING>\n\
  probre parse   --pattern <REGEX>\n\
  probre fields  --pattern <REGEX> [--examples <FILE>] --string <STRING>\n\
  probre induce  --examples <FILE> [--inductor <grex|rexpy|none>] [--model <ast|pfa|hybrid>] [--save <FILE>]\n\
  probre viz     [--pattern <REGEX> | --load <FILE>] [--examples <FILE>] [--model <ast|pfa>] [--format <dot|mermaid|chart>]\n\n\
Options:\n\
  --pattern <REGEX>     Regex template (required)\n\
  --examples <FILE>     Training examples, one per line (`-` for stdin)\n\
  --strings <FILE>      Strings to score, one per line (`-` for stdin)\n\
  --string <STRING>     Single string (for explain)\n\
  --model <ast|pfa|hybrid>  Backend for fit/score/sample (default: ast)\n\
  --iters <N>           EM iterations for the pfa backend (default: 20)\n\
  --lambda <F>          Regex weight for the hybrid backend (default: 0.8)\n\
  --inductor <NAME>     Regex inductor for `induce`: grex, rexpy, or none (default: none)\n\
  --save <FILE>         Save fitted model as JSON (for `fit`)\n\
  --load <FILE>         Load a model saved with --save (pattern is optional)\n\
  -n <N>                Number of samples (default: 10)\n\
  --seed <SEED>         RNG seed for sampling (default: 0)\n\
  -h, --help            Show this help\n\n\
Notes:\n\
  - `explain` currently uses the AST backend.\n\
  - The PFA backend supports Baum-Welch training and exact forward scoring.\n\
  - The hybrid backend adds a VOMM fallback for non-matching strings.\n\
  - `induce` with --inductor grex/rexpy requires those external tools on PATH.\n\n\
Examples:\n\
  probre fit --pattern '(cat|dog)' --examples ex.txt --model pfa\n\
  probre fit --pattern '[A-Z]{2}' --examples ex.txt --model hybrid --save hybrid.json\n\
  probre score --pattern '(cat|dog)' --examples ex.txt cat dog bird\n\
  probre score --pattern '[A-Z]{2}' --examples ex.txt --model pfa AB ZZ ab\n\
  probre sample --pattern '[A-Z]{2}-[0-9]{2}' --examples ex.txt -n 5\n\
  probre explain --pattern '(cat|dog)' --examples ex.txt --string cat\n\
  probre induce --examples ex.txt --inductor grex\n\
  probre induce --examples ex.txt --pattern '^[A-Z]{2}-\\d{2}$' --model pfa --save model.json\n\
  probre viz --pattern '[A-Z]{2}-[0-9]{3}' --format dot\n\
  probre viz --pattern '(cat|dog)' --examples ex.txt --model ast --format chart"
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", usage());
        return;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let res = match cmd {
        "fit" => cmd_fit(rest),
        "score" => cmd_score(rest),
        "sample" => cmd_sample(rest),
        "explain" => cmd_explain(rest),
        "parse" => cmd_parse(rest),
        "fields" => cmd_fields(rest),
        "induce" => cmd_induce(rest),
        "viz" => cmd_viz(rest),
        _ => {
            eprintln!("unknown command: {cmd}\n\n{}", usage());
            process::exit(2);
        }
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        process::exit(1);
    }
}

fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name && i + 1 < args.len() {
            return Some(&args[i + 1]);
        }
        i += 1;
    }
    None
}

fn backend(args: &[String]) -> Result<Backend, String> {
    match flag_value(args, "--model").unwrap_or("ast") {
        "ast" => Ok(Backend::Ast),
        "pfa" => Ok(Backend::Pfa),
        "hybrid" => Ok(Backend::Hybrid),
        other => Err(format!("unknown --model {other:?} (expected ast, pfa, or hybrid)")),
    }
}

fn positionals(args: &[String], flags_with_values: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if flags_with_values.contains(&a.as_str()) {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

fn read_lines_file(path: &str) -> Result<Vec<String>, String> {
    let content = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    Ok(content.lines().map(|l| l.to_string()).filter(|l| !l.is_empty()).collect())
}

fn read_stdin_lines() -> Result<Vec<String>, String> {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).map_err(|e| format!("reading stdin: {e}"))?;
    Ok(buf.lines().map(|l| l.to_string()).filter(|l| !l.is_empty()).collect())
}

fn example_strings(args: &[String]) -> Result<Vec<String>, String> {
    match flag_value(args, "--examples") {
        Some("-") => read_stdin_lines(),
        Some(path) => read_lines_file(path),
        None => Ok(Vec::new()),
    }
}

fn build_ast_model(args: &[String]) -> Result<ProbabilisticRegex, String> {
    let pattern = flag_value(args, "--pattern").ok_or("--pattern is required")?;
    let mut model = ProbabilisticRegex::new(pattern).map_err(|e| e.to_string())?;
    let examples = example_strings(args)?;
    if !examples.is_empty() {
        let refs: Vec<&str> = examples.iter().map(|s| s.as_str()).collect();
        model.fit_strs(&refs);
        eprintln!(
            "fit[ast]: {} strings ({} matched, {} unmatched)",
            model.stats.n_strings, model.stats.n_matched, model.stats.n_unmatched
        );
    }
    Ok(model)
}

fn build_pfa_model(args: &[String]) -> Result<Pfa, String> {
    let pattern = flag_value(args, "--pattern").ok_or("--pattern is required")?;
    let iters: usize = flag_value(args, "--iters").unwrap_or("20").parse().map_err(|_| "invalid --iters")?;
    let mut model = Pfa::with_config(pattern, 1.0, DEFAULT_UNBOUNDED_CAP, iters).map_err(|e| e.to_string())?;
    let examples = example_strings(args)?;
    if !examples.is_empty() {
        let refs: Vec<&str> = examples.iter().map(|s| s.as_str()).collect();
        model.fit(&refs);
        eprintln!(
            "fit[pfa]: {} strings ({} matched, {} unmatched), {iters} EM iterations",
            model.stats.n_strings, model.stats.n_matched, model.stats.n_unmatched
        );
    }
    Ok(model)
}

fn build_hybrid_model(args: &[String]) -> Result<HybridModel, String> {
    let pattern = flag_value(args, "--pattern").ok_or("--pattern is required")?;
    let iters: usize = flag_value(args, "--iters").unwrap_or("20").parse().map_err(|_| "invalid --iters")?;
    let lambda: f64 = flag_value(args, "--lambda").unwrap_or("0.8").parse().map_err(|_| "invalid --lambda")?;
    let examples = example_strings(args)?;
    let refs: Vec<&str> = examples.iter().map(|s| s.as_str()).collect();
    let model = fit_hybrid(pattern, &refs).map_err(|e| e.to_string())?;
    // Rebuild with custom lambda/iters if requested.
    let model = if (lambda - 0.8).abs() > 1e-12 || iters != 20 {
        HybridModel::with_config(pattern, &refs, lambda, 3, 1.0, iters).map_err(|e| e.to_string())?
    } else {
        model
    };
    eprintln!(
        "fit[hybrid]: {} strings ({} matched, {} unmatched), lambda={:.2}",
        model.stats.n_strings, model.stats.n_matched, model.stats.n_unmatched, model.lambda
    );
    Ok(model)
}

fn load_model(args: &[String]) -> Result<LoadedModel, String> {
    let path = flag_value(args, "--load").ok_or("--load is required")?;
    let json = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    match backend(args)? {
        Backend::Ast => ProbabilisticRegex::from_json(&json)
            .map(LoadedModel::Ast)
            .map_err(|e| e.to_string()),
        Backend::Pfa => Pfa::from_json(&json)
            .map(LoadedModel::Pfa)
            .map_err(|e| e.to_string()),
        Backend::Hybrid => HybridModel::from_json(&json)
            .map(LoadedModel::Hybrid)
            .map_err(|e| e.to_string()),
    }
}

fn save_json(path: &str, json: &str) -> Result<(), String> {
    fs::write(path, json).map_err(|e| format!("writing {path}: {e}"))
}

fn cmd_fit(args: &[String]) -> Result<(), String> {
    if example_strings(args)?.is_empty() {
        return Err("fit requires --examples <FILE> (or --examples -)".into());
    }
    match backend(args)? {
        Backend::Ast => {
            let model = build_ast_model(args)?;
            if let Some(path) = flag_value(args, "--save") {
                save_json(path, &model.to_json().map_err(|e| e.to_string())?)?;
                println!("saved: {path}");
            }
            println!("backend: ast");
            println!("pattern: {}", model.pattern);
            println!(
                "strings: {} ({} matched, {} unmatched)",
                model.stats.n_strings, model.stats.n_matched, model.stats.n_unmatched
            );
        }
        Backend::Pfa => {
            let model = build_pfa_model(args)?;
            if let Some(path) = flag_value(args, "--save") {
                save_json(path, &model.to_json().map_err(|e| e.to_string())?)?;
                println!("saved: {path}");
            }
            println!("backend: pfa");
            println!("pattern: {}", model.pattern);
            println!(
                "strings: {} ({} matched, {} unmatched)",
                model.stats.n_strings, model.stats.n_matched, model.stats.n_unmatched
            );
            println!("states: {}", model.state_count());
            println!("edges: {}", model.edge_count());
            println!("parameters:");
            for p in model.param_summary() {
                let preview: Vec<String> = p.values.iter().take(6)
                    .map(|(k, v)| format!("{k}={v:.4}"))
                    .collect();
                println!("  {}@{}: {}", p.kind, p.node, preview.join(", "));
            }
        }
        Backend::Hybrid => {
            let model = build_hybrid_model(args)?;
            if let Some(path) = flag_value(args, "--save") {
                save_json(path, &model.to_json().map_err(|e| e.to_string())?)?;
                println!("saved: {path}");
            }
            println!("backend: hybrid");
            println!("pattern: {}", model.pattern);
            println!("lambda: {:.4}", model.lambda);
            println!(
                "strings: {} ({} matched, {} unmatched)",
                model.stats.n_strings, model.stats.n_matched, model.stats.n_unmatched
            );
            println!("vomm alphabet: {} chars", model.vomm.alphabet().len());
        }
    }
    Ok(())
}

fn cmd_score(args: &[String]) -> Result<(), String> {
    let mut strings: Vec<String> = Vec::new();
    if let Some(path) = flag_value(args, "--strings") {
        strings.extend(if path == "-" { read_stdin_lines()? } else { read_lines_file(path)? });
    }
    strings.extend(positionals(
        args,
        &["--pattern", "--examples", "--strings", "--model", "--iters", "--load", "--save", "--lambda", "--inductor"],
    ));
    if strings.is_empty() {
        return Err("no strings to score (pass positional args or --strings <FILE>)".into());
    }
    if flag_value(args, "--load").is_some() {
        match load_model(args)? {
            LoadedModel::Ast(model) => {
                for s in &strings {
                    let lp = model.log_prob(s);
                    let p = if lp.is_infinite() { 0.0 } else { lp.exp() };
                    println!("{p:.8e}\t{lp:.6}\t{s}");
                }
            }
            LoadedModel::Pfa(model) => {
                for s in &strings {
                    let lp = model.log_prob(s);
                    let p = if lp.is_infinite() { 0.0 } else { lp.exp() };
                    println!("{p:.8e}\t{lp:.6}\t{s}");
                }
            }
            LoadedModel::Hybrid(model) => {
                for s in &strings {
                    let lp = model.log_prob(s);
                    let p = if lp.is_infinite() { 0.0 } else { lp.exp() };
                    println!("{p:.8e}\t{lp:.6}\t{s}");
                }
            }
        }
    } else {
        match backend(args)? {
            Backend::Ast => {
                let model = build_ast_model(args)?;
                for s in &strings {
                    let lp = model.log_prob(s);
                    let p = if lp.is_infinite() { 0.0 } else { lp.exp() };
                    println!("{p:.8e}\t{lp:.6}\t{s}");
                }
            }
            Backend::Pfa => {
                let model = build_pfa_model(args)?;
                for s in &strings {
                    let lp = model.log_prob(s);
                    let p = if lp.is_infinite() { 0.0 } else { lp.exp() };
                    println!("{p:.8e}\t{lp:.6}\t{s}");
                }
            }
            Backend::Hybrid => {
                let model = build_hybrid_model(args)?;
                for s in &strings {
                    let lp = model.log_prob(s);
                    let p = if lp.is_infinite() { 0.0 } else { lp.exp() };
                    println!("{p:.8e}\t{lp:.6}\t{s}");
                }
            }
        }
    }
    Ok(())
}

fn cmd_sample(args: &[String]) -> Result<(), String> {
    let n: usize = flag_value(args, "-n").unwrap_or("10").parse().map_err(|_| "invalid -n")?;
    let seed: u64 = flag_value(args, "--seed").unwrap_or("0").parse().map_err(|_| "invalid --seed")?;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    if flag_value(args, "--load").is_some() {
        match load_model(args)? {
            LoadedModel::Ast(model) => {
                for _ in 0..n { println!("{}", model.sample(&mut rng)); }
            }
            LoadedModel::Pfa(model) => {
                for _ in 0..n { println!("{}", model.sample(&mut rng)); }
            }
            LoadedModel::Hybrid(model) => {
                for _ in 0..n { println!("{}", model.sample(&mut rng, 32)); }
            }
        }
    } else {
        match backend(args)? {
            Backend::Ast => {
                let model = build_ast_model(args)?;
                for _ in 0..n { println!("{}", model.sample(&mut rng)); }
            }
            Backend::Pfa => {
                let model = build_pfa_model(args)?;
                for _ in 0..n { println!("{}", model.sample(&mut rng)); }
            }
            Backend::Hybrid => {
                let model = build_hybrid_model(args)?;
                for _ in 0..n { println!("{}", model.sample(&mut rng, 32)); }
            }
        }
    }
    Ok(())
}

fn cmd_explain(args: &[String]) -> Result<(), String> {
    match backend(args)? {
        Backend::Ast => {}
        _ => return Err("explain currently supports --model ast only".into()),
    }
    let model = build_ast_model(args)?;
    let s = flag_value(args, "--string").ok_or("--string is required")?;
    let ex = model.explain(s);
    if !ex.matched {
        println!("string: {s}");
        println!("matched: false");
        println!("log_prob: -inf");
        return Ok(());
    }
    println!("string: {}", ex.string);
    println!("matched: true");
    println!("log_prob: {:.6}", ex.log_prob);
    println!("prob: {:.8e}", ex.prob);
    println!("events:");
    for ev in &ex.events {
        println!(
            "  - node={} kind={} value={} prob={:.6}",
            ev.node, ev.kind, ev.value, ev.prob
        );
    }
    Ok(())
}

fn cmd_fields(args: &[String]) -> Result<(), String> {
    let model = build_ast_model(args)?;
    let s = flag_value(args, "--string").ok_or("--string is required")?;
    let fields = model.extract_fields(s);
    if fields.is_empty() {
        println!("(no named groups matched)");
    } else {
        for (name, value) in fields {
            println!("{name}\t{value}");
        }
    }
    Ok(())
}

fn cmd_induce(args: &[String]) -> Result<(), String> {
    let examples = example_strings(args)?;
    if examples.is_empty() {
        return Err("induce requires --examples <FILE> (or --examples -)".into());
    }
    let refs: Vec<&str> = examples.iter().map(|s| s.as_str()).collect();
    let inductor_name = flag_value(args, "--inductor").unwrap_or("none");

    let pattern = match inductor_name {
        "none" => {
            let raw = flag_value(args, "--pattern").ok_or(
                "--pattern is required when --inductor none (or use --inductor grex/rexpy)"
            )?;
            normalize(raw).map_err(|e| e.to_string())?
        }
        "grex" => induce_pattern(&refs, &GrexInductor::default()).map_err(|e| e.to_string())?,
        "rexpy" => induce_pattern(&refs, &RexpyInductor::default()).map_err(|e| e.to_string())?,
        other => return Err(format!("unknown --inductor {other:?} (expected grex, rexpy, or none)")),
    };

    println!("pattern: {pattern}");

    if flag_value(args, "--save").is_some() || flag_value(args, "--model").is_some() {
        match backend(args)? {
            Backend::Ast => {
                let mut model = ProbabilisticRegex::new(&pattern).map_err(|e| e.to_string())?;
                model.fit_strs(&refs);
                if let Some(path) = flag_value(args, "--save") {
                    save_json(path, &model.to_json().map_err(|e| e.to_string())?)?;
                    println!("saved: {path}");
                }
                println!("backend: ast");
            }
            Backend::Pfa => {
                let mut model = Pfa::new(&pattern).map_err(|e| e.to_string())?;
                model.fit(&refs);
                if let Some(path) = flag_value(args, "--save") {
                    save_json(path, &model.to_json().map_err(|e| e.to_string())?)?;
                    println!("saved: {path}");
                }
                println!("backend: pfa");
            }
            Backend::Hybrid => {
                let model = fit_hybrid(&pattern, &refs).map_err(|e| e.to_string())?;
                if let Some(path) = flag_value(args, "--save") {
                    save_json(path, &model.to_json().map_err(|e| e.to_string())?)?;
                    println!("saved: {path}");
                }
                println!("backend: hybrid");
            }
        }
    }
    Ok(())
}

fn cmd_viz(args: &[String]) -> Result<(), String> {
    let format = flag_value(args, "--format").unwrap_or("dot");
    let backend = match flag_value(args, "--model") {
        Some("ast") | None => Backend::Ast,
        Some("pfa") => Backend::Pfa,
        Some("hybrid") => return Err("viz does not support the hybrid backend (use ast or pfa)".to_string()),
        Some(other) => return Err(format!("unknown --model {other:?} (expected ast or pfa)")),
    };

    if flag_value(args, "--load").is_some() {
        let loaded = load_model(args)?;
        return emit_viz_loaded(&loaded, format);
    }

    let pattern = flag_value(args, "--pattern").ok_or("--pattern (or --load) is required")?;
    let examples = example_strings(args)?;
    let refs: Vec<&str> = examples.iter().map(|s| s.as_str()).collect();

    match backend {
        Backend::Ast => {
            let mut model = ProbabilisticRegex::new(pattern).map_err(|e| e.to_string())?;
            if !refs.is_empty() { model.fit_strs(&refs); }
            match format {
                "dot" => println!("{}", model.ast_dot()),
                "mermaid" => println!("{}", model.ast_mermaid()),
                "chart" => {
                    if refs.is_empty() { return Err("--examples is required for --format chart".to_string()); }
                    print!("{}", model.distribution_chart());
                }
                other => return Err(format!("unknown --format {other:?} (expected dot, mermaid, or chart)")),
            }
        }
        Backend::Pfa => {
            let mut model = Pfa::new(pattern).map_err(|e| e.to_string())?;
            if !refs.is_empty() { model.fit(&refs); }
            match format {
                "dot" => println!("{}", model.to_dot()),
                "mermaid" => println!("{}", model.to_mermaid()),
                "chart" => {
                    if refs.is_empty() { return Err("--examples is required for --format chart".to_string()); }
                    for p in model.param_summary() {
                        println!("{} node {}", p.kind, p.node);
                        for (k,v) in &p.values {
                            let width = (v.clamp(0.0,1.0) * 30.0).round() as usize;
                            println!("  {:>10} {:>6.3} {}", k, v, "#".repeat(width));
                        }
                    }
                }
                other => return Err(format!("unknown --format {other:?} (expected dot, mermaid, or chart)")),
            }
        }
        Backend::Hybrid => unreachable!(),
    }
    Ok(())
}

fn emit_viz_loaded(model: &LoadedModel, format: &str) -> Result<(), String> {
    match model {
        LoadedModel::Ast(m) => match format {
            "dot" => { println!("{}", m.ast_dot()); Ok(()) }
            "mermaid" => { println!("{}", m.ast_mermaid()); Ok(()) }
            "chart" => { print!("{}", m.distribution_chart()); Ok(()) }
            other => Err(format!("unknown --format {other:?} (expected dot, mermaid, or chart)")),
        },
        LoadedModel::Pfa(m) => match format {
            "dot" => { println!("{}", m.to_dot()); Ok(()) }
            "mermaid" => { println!("{}", m.to_mermaid()); Ok(()) }
            "chart" => {
                for p in m.param_summary() {
                    println!("{} node {}", p.kind, p.node);
                    for (k,v) in &p.values {
                        let width = (v.clamp(0.0,1.0) * 30.0).round() as usize;
                        println!("  {:>10} {:>6.3} {}", k, v, "#".repeat(width));
                    }
                }
                Ok(())
            }
            other => Err(format!("unknown --format {other:?} (expected dot, mermaid, or chart)")),
        },
        LoadedModel::Hybrid(_) => Err("viz does not support hybrid models".to_string()),
    }
}

fn cmd_parse(args: &[String]) -> Result<(), String> {
    let pattern = flag_value(args, "--pattern").ok_or("--pattern is required")?;
    let ast = probre::parser::parse(pattern).map_err(|e| e.to_string())?;
    println!("{ast:#?}");
    Ok(())
}
