# Probre

Probabilistic models from regular expressions.

Probre treats a regular expression as a **template** for string structure, then learns
probabilities over the template's choices (alternations, quantifiers, character classes)
from example strings.

## 📚 Documentation — start here

New to Probre? There is a complete beginner-to-end curriculum in
[`docs/`](docs/README.md), also published at
[galenseilis.github.io/Probre](https://galenseilis.github.io/Probre/).
No math or machine-learning background required.

| If you want to… | Read |
|-----------------|------|
| Understand what this is for | [1. What is Probre?](docs/01-what-is-probre.md) |
| Install and verify | [2. Installation](docs/02-installation.md) |
| Build something in 5 minutes | [3. Your first model](docs/03-first-model.md) |
| Learn the regex syntax | [4. Regex templates](docs/04-regex-templates.md) |
| Understand the numbers | [5. Probabilities, gently](docs/05-probabilities-explained.md) |
| Detect anomalies end-to-end | [6. Anomaly detection tutorial](docs/06-tutorial-anomaly-detection.md) |
| Work with structured records | [7. Structured data tutorial](docs/07-tutorial-structured-data.md) |
| Pick a backend | [8. Backend selection](docs/08-backends.md) |
| Infer regexes from data | [9. Regex induction](docs/09-inductors.md) |
| Look up a command or type | [CLI](docs/10-cli-reference.md) · [Rust API](docs/11-api-reference.md) |
| Find a quick recipe | [16. Cookbook](docs/16-cookbook.md) |
| Measure model quality | [17. Evaluation](docs/17-evaluation.md) |
| Understand ambiguity | [18. Derivations](docs/18-derivations.md) |
| Read model internals | [20. AST](docs/20-ast-model.md) · [21. PFA](docs/21-pfa-model.md) · [22. Slot](docs/22-slot-model.md) · [23. VOMM/Hybrid](docs/23-vomm-and-hybrid.md) |
| See model/data diagrams | [19. Visual guide](docs/19-visual-guide.md) |
| Tune parameters | [12. Configuration](docs/12-configuration-and-tuning.md) |
| Get unstuck | [13. FAQ](docs/13-faq-and-troubleshooting.md) |
| Learn the theory | [15. Math appendix](docs/15-math-appendix.md) |

The docs include tutorials, how-to guides, a full API reference, a glossary,
and a gentle explanation of the mathematics.

## Pipeline

```text
example strings
  -> regex inductor (grex / rexpy / user-provided)
  -> regex AST (template structure)
  -> probabilistic model (parameters over template choices)
  -> fit on observed strings
  -> score P(x), sample, explain, detect anomalies
```

The regex defines *which strings are possible*. The probabilistic layer defines *how likely each choice is*.

## Status

Early Rust library crate + CLI. See [ROADMAP.md](ROADMAP.md).

Implemented:

- Regex parser for a supported subset (literals, `.`, char classes like `[A-Z]`/`\d`/`\w`, groups, alternation `|`, quantifiers `? * + {m,n}`, anchors)
- **AST backend** (`ProbabilisticRegex`): fast count-based fitting, `explain()`, `extract_fields()` for named groups, and public derivation traces for ambiguous templates
- **PFA backend** (`Pfa`): finite-automaton compilation, exact forward scoring, Baum-Welch (soft EM) training
- **PFA hard decoding**: `viterbi` / `viterbi_prob` (single best derivation) and `fit_viterbi` (hard-EM training; faster, but can get stuck in local optima where Baum-Welch spreads mass)
- **Slot backend** (`SlotModel`): field-factorized model over named groups with per-field explanations
- **Hybrid backend** (`HybridModel`): regex + VOMM mixture for noisy/near-miss strings
- **Inductor adapters** for `grex` and `rexpy` with dialect normalization, plus "induce then model" helpers
- Library API: `fit`, `fit_pfa`, `fit_hybrid`, `fit_slot`, `log_prob`, `prob`, `sample`, `explain`, `extract_fields`, `derivations`, `param_summary`
- Versioned JSON serialization (`to_json` / `from_json`) and CLI `--save` / `--load` for the AST, PFA, and hybrid backends (slot models have library-level JSON)
- CLI: `probre fit|score|sample|explain|parse|fields|induce`

## Library (Rust)

### AST backend

```rust
use probre::fit;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("(cat|dog)", &["cat", "cat", "dog"])?;

    println!("P(cat) = {}", model.prob("cat"));
    println!("P(dog) = {}", model.prob("dog"));

    let mut rng = StdRng::seed_from_u64(0);
    println!("sample = {}", model.sample(&mut rng));
    println!("explain = {:?}", model.explain("cat"));
    Ok(())
}
```

### PFA backend (Baum-Welch)

```rust
use probre::fit_pfa;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit_pfa("[A-Z]{2}-[0-9]{2}", &["AB-12", "AB-34", "CD-99"])?;

    println!("P(AB-12) = {}", model.prob("AB-12"));
    println!("states = {}, edges = {}", model.state_count(), model.edge_count());
    for p in model.param_summary() {
        println!("{}@{}: {:?}", p.kind, p.node, p.values);
    }
    Ok(())
}
```

### Hybrid model (regex + VOMM fallback)

```rust
use probre::fit_hybrid;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit_hybrid("[A-Z]{2}-[0-9]", &["AB-1", "CD-2"])?;

    println!("P(AB-1) = {}", model.prob("AB-1"));
    println!("P(zzz)  = {}", model.prob("zzz")); // non-zero thanks to VOMM

    // Tune the regex weight on held-out data.
    let best = model.tune_lambda(&["AB-9", "EF-3"]);
    println!("tuned lambda = {best}");
    Ok(())
}
```

### Named-group field extraction

```rust
use probre::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})", &["AB-123"])?;
    let fields = model.extract_fields("AB-123");
    assert_eq!(fields["prefix"], "AB");
    assert_eq!(fields["num"], "123");
    Ok(())
}
```

### Regex induction (optional external tools)

```rust,no_run
use probre::{GrexInductor, Inductor, induce_pattern};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Requires the `grex` executable on PATH.
    // let pattern = induce_pattern(&["AB-12", "CD-34"], &GrexInductor::default())?;
    // println!("{pattern}");
    Ok(())
}
```

### Save / load models

```rust
use probre::{fit_pfa, Pfa};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit_pfa("[ab]{2}", &["aa", "ab", "bb"])?;
    let json = model.to_json()?;

    let restored = Pfa::from_json(&json)?;
    assert_eq!(model.prob("aa"), restored.prob("aa"));
    Ok(())
}
```

## CLI

```bash
# Fit and save a model (using bundled sample data)
cargo run -- fit --pattern '[A-Z]{2}-[0-9]{3}' --examples examples/data/ids.txt --save model.json

# Fit and inspect PFA parameters
cargo run -- fit --pattern '(cat|dog)' --examples examples/data/animals.txt --model pfa

# Score strings (AST backend by default)
cargo run -- score --pattern '(cat|dog)' --examples examples/data/animals.txt cat dog bird

# Score with the PFA backend
cargo run -- score --pattern '[A-Z]{2}' --examples examples/data/ids.txt --model pfa AB ZZ ab

# Score using a saved model (no --pattern needed)
cargo run -- score --load model.json --model pfa AB-12 ZZ-00

# Sample strings (with optional seed)
cargo run -- sample --pattern '[A-Z]{2}-[0-9]{3}' --examples examples/data/ids.txt -n 5 --seed 0

# Score near-misses with the hybrid backend
cargo run -- score --pattern '[A-Z]{2}-[0-9]{3}' --examples examples/data/ids.txt --model hybrid AB-123 ab-123 zzz

# Explain a string (AST backend)
cargo run -- explain --pattern '(cat|dog)' --examples examples/data/animals.txt --string cat

# Extract named-group fields
cargo run -- fields --pattern '(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})' --string AB-123

# Induce a regex with grex (requires grex on PATH), then fit and save
cargo run -- induce --examples examples.txt --inductor grex --model pfa --save induced.json

# Normalize a hand-written inductor pattern without external tools
cargo run -- induce --examples examples.txt --pattern '^[A-Z]{2}-\d{2}$'

# Inspect the parsed AST
cargo run -- parse --pattern '[A-Z]{2}-[0-9]{2}'

# Visualize the regex AST / PFA / learned distributions
cargo run -- viz --pattern '(cat|dog)' --format dot
cargo run -- viz --pattern '(cat|dog)' --examples examples/data/animals.txt --model ast --format chart
cargo run -- viz --pattern '[A-Z]{2}-[0-9]{3}' --examples examples/data/ids.txt --model pfa --format mermaid
```

`--examples`, `--strings`, `--load`, and `--save` use file paths; `--examples -` and `--strings -` read stdin.

Run `cargo run -- --help` for full CLI help.

## Examples

Runnable examples are in [`examples/`](examples/):

```bash
cargo run --example basic
cargo run --example structured_ids
cargo run --example anomaly_detection
cargo run --example pfa_baum_welch
cargo run --example serialization
cargo run --example hybrid_noise
cargo run --example fields_and_induction
cargo run --example slot_model
cargo run --example derivations
cargo run --example benchmark
cargo run --example evaluate
```

- `basic.rs` – fit an alternation and inspect probabilities/explanation
- `structured_ids.rs` – fit a structured ID template, score candidates, sample
- `anomaly_detection.rs` – flag non-matching/anomalous strings by log-probability
- `pfa_baum_welch.rs` – PFA forward scoring, learned parameters, sampling (and Viterbi)
- `serialization.rs` – save/restore AST and PFA models as JSON
- `hybrid_noise.rs` – strict regex vs hybrid mixture scoring on near-misses
- `fields_and_induction.rs` – named-group extraction and inductor output normalization
- `slot_model.rs` – field-factorized scoring with per-field explanations
- `derivations.rs` – enumerate the parses of an ambiguous template
- `benchmark.rs` – fit/score/sample throughput for AST, PFA, and hybrid backends
- `evaluate.rs` – held-out comparison of strict, VOMM, and hybrid models (separation + AUC)

## Development

```bash
cargo test
cargo doc --no-deps
```

### Documentation site

The curriculum in [`docs/`](docs/README.md) is built with
[Zensical](https://zensical.org/). Configuration lives in `zensical.toml`, and
`.github/workflows/docs.yml` publishes the site to GitHub Pages on every push to
`main`. Enable Pages in the repository settings with **Source: GitHub Actions**
before the first deployment.

```bash
pip install zensical
zensical serve    # local preview at http://localhost:8000
zensical build    # static site written to site/
```

Before pushing documentation changes, compile-check every Rust snippet:

```bash
python3 scripts/check_doc_examples.py
```

## Regex inductors

- [grex](https://github.com/pemistahl/grex) – generate a regex from test cases
- [rexpy](https://tdda.readthedocs.io/en/latest/rexpy-regex.html) – infer regexes from examples (structured strings)

Raw regexes from either tool can be used directly. Dedicated adapters are available:

- `GrexInductor` shells out to the `grex` CLI.
- `RexpyInductor` calls `python3 -m rexpy`.
- `normalize()` maps common dialect constructs (anchors, `(?i)`, POSIX classes,
  `(?<name>...)`) into Probre's supported subset.
- `from_examples_ast/pfa/hybrid()` induce and fit in one call.
- `probre induce` exposes all of this from the CLI.

The external tools are optional; Probre reports a clear error if they are not installed.

## Probabilistic model tracks

- Probabilistic Finite Automaton (PFA) — implemented
- Probabilistic Context-Free Grammar (PCFG) / probabilistic regex AST — partially implemented
- Slot-factorized template model (`SlotModel`) — implemented (learned field dependencies still planned)
- Variable-Order Markov Model (VOMM) fallback — implemented
- Variable-Order Bayesian network — planned
- Hybrid regex + VOMM mixture — implemented
- Named-group/slot extraction — implemented

See [ROADMAP.md](ROADMAP.md) for the full plan.

## Supported regex subset (MVP)

Literals and escapes (`\d \w \s \D \W \S \n \t \r`, escaped metacharacters), `.`, character classes (`[abc]`, `[a-z]`, `[^...]`), groups (`(...)`, `(?:...)`, `(?P<name>...)`), alternation (`|`), quantifiers (`? * + {m} {m,} {m,n}`), anchors (`^ $`).

Backreferences, lookaround, Unicode property classes, and full-PCRE features are not supported yet.
