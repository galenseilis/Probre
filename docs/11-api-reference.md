# 11. Rust API reference

This is the reference for the `probre` crate. For a guided introduction, see
[Your first model](03-first-model.md) and the [tutorials](06-tutorial-anomaly-detection.md).

## Crate layout

```rust
pub mod ast;        // regex AST types
pub mod hybrid;     // hybrid regex + VOMM model
pub mod inductor;   // regex induction adapters
pub mod model;      // AST backend
pub mod parser;     // regex parser
pub mod pfa;        // PFA backend
pub mod slot;       // slot-factorized backend
pub mod vomm;       // character Markov model
```

Commonly used items are re-exported at the crate root:

```rust
use probre::{
    fit, fit_hybrid, fit_pfa, fit_slot,
    ProbabilisticRegex, Pfa, HybridModel, SlotModel,
    Explanation, ExplainEvent, SlotExplanation, FitStats,
    Derivation, DerivationEvent, DerivationEventKind,
    ProbreError, ModelFileError, ParseError,
    GrexInductor, RexpyInductor, Inductor, InductorError,
    induce_pattern, normalize,
    from_examples_ast, from_examples_pfa, from_examples_hybrid,
    Vomm, Token,
};

// Additional public types live under their modules:
//   probre::slot::{Slot, SlotContribution}
//   probre::ast::Node
//   probre::hybrid::HybridModel (re-exported above)
```

## Convenience constructors

### `fit`

```rust
pub fn fit(pattern: &str, strings: &[&str]) -> Result<ProbabilisticRegex, ProbreError>
```

Parse `pattern`, fit an AST model on `strings`, return it. The most common
entry point.

```rust
use probre::fit;
let model = fit("(cat|dog)", &["cat", "dog"]).unwrap();
assert!(model.prob("cat") > 0.0);
```

### `fit_pfa`

```rust
pub fn fit_pfa(pattern: &str, strings: &[&str]) -> Result<Pfa, ProbreError>
```

Same, but for the PFA backend with default settings.

### `fit_hybrid`

```rust
pub fn fit_hybrid(pattern: &str, strings: &[&str]) -> Result<HybridModel, ProbreError>
```

Builds a hybrid model (PFA + VOMM) with `lambda = 0.8`.

### `fit_slot`

```rust
pub fn fit_slot(pattern: &str, strings: &[&str]) -> Result<SlotModel, ProbreError>
```

Builds a field-factorized model from named groups.

## `ProbabilisticRegex` (AST backend)

```rust
pub struct ProbabilisticRegex {
    pub pattern: String,
    pub stats: FitStats,
    // internals private
}
```

| Method | Signature | Purpose |
|--------|-----------|---------|
| `new` | `(&str) -> Result<Self, ProbreError>` | Build an unfitted model (uniform parameters) |
| `with_config` | `(&str, f64, usize) -> Result<Self, ProbreError>` | Set smoothing `alpha` and unbounded-repeat cap |
| `fit` | `(&mut self, &[String]) -> &mut Self` | Fit from owned strings |
| `fit_strs` | `(&mut self, &[&str]) -> &mut Self` | Fit from string slices |
| `log_prob` | `(&self, &str) -> f64` | Natural log of probability; `-inf` if no match |
| `prob` | `(&self, &str) -> f64` | Probability; `0.0` if no match |
| `sample` | `(&self, &mut R) -> String` | Generate a string (`R: Rng`) |
| `explain` | `(&self, &str) -> Explanation` | Score breakdown |
| `extract_fields` | `(&self, &str) -> BTreeMap<String, String>` | Named-group values |
| `derivations` | `(&self, &str) -> Vec<Derivation>` | Every parse, best first |
| `best_derivation` | `(&self, &str) -> Option<Derivation>` | Most probable parse |
| `derivation_count` | `(&self, &str) -> usize` | Number of parses |
| `to_json` | `(&self) -> Result<String, ModelFileError>` | Serialize |
| `from_json` | `(&str) -> Result<Self, ModelFileError>` | Deserialize |

`Derivation` has `log_prob`, `prob`, and `events: Vec<DerivationEvent>`.
`DerivationEvent` has `node_id` (AST node index) and `kind`, one of
`Alt(usize)`, `Repeat(usize)`, `Char(char)`, `GroupStart(String, usize)`, or
`GroupEnd(String, usize)`. See [Derivations](18-derivations.md).

Example:

```rust
use probre::ProbabilisticRegex;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = ProbabilisticRegex::new("[ab]{2}")?;
    model.fit_strs(&["aa", "ab", "bb"]);

    let mut rng = StdRng::seed_from_u64(1);
    println!("{}", model.sample(&mut rng));
    println!("{:?}", model.extract_fields("ab")); // empty: no named groups
    println!("{}", model.log_prob("aa"));
    Ok(())
}
```

## `Pfa` (PFA backend)

```rust
pub struct Pfa {
    pub pattern: String,
    pub stats: FitStats,
    // internals private
}
```

| Method | Signature | Purpose |
|--------|-----------|---------|
| `new` | `(&str) -> Result<Self, ProbreError>` | Defaults: `alpha=1`, cap 32, 20 EM iterations |
| `with_config` | `(&str, f64, usize, usize)` | Set alpha, cap, EM iterations |
| `fit` | `(&mut self, &[&str]) -> &mut Self` | Baum-Welch training |
| `fit_em` | `(&mut self, &[&str], usize) -> &mut Self` | Baum-Welch with explicit iteration count |
| `fit_viterbi` | `(&mut self, &[&str], usize) -> &mut Self` | Hard-EM (Viterbi) training |
| `log_prob` / `prob` | `(&self, &str)` | Exact score over all derivations |
| `viterbi` | `(&self, &str) -> Option<(f64, Vec<usize>)>` | Best single path: log-prob and edge indices |
| `viterbi_prob` | `(&self, &str) -> f64` | Probability of the best single path |
| `state_count` / `edge_count` | `(&self) -> usize` | Automaton size |
| `edge_weight` | `(&self, usize) -> f64` | Current weight of an edge (matches `viterbi` indices) |
| `param_summary` | `(&self) -> Vec<PfaParamSummary>` | Learned parameters |
| `sample` | `(&self, &mut R) -> String` | Random walk through the automaton |
| `to_json` / `from_json` | — | Serialization |

`PfaParamSummary` has fields `kind: String` (`alt`, `repeat`, or `char`),
`node: usize`, and `values: Vec<(String, f64)>`.

```rust
use probre::fit_pfa;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pfa = fit_pfa("(cat|dog)", &["cat", "cat", "dog"])?;
    println!("soft  P(cat) = {}", pfa.prob("cat"));
    println!("hard  P(cat) = {}", pfa.viterbi_prob("cat"));
    println!("states = {}, edges = {}", pfa.state_count(), pfa.edge_count());
    Ok(())
}
```

## `HybridModel`

```rust
pub struct HybridModel {
    pub pattern: String,
    pub lambda: f64,
    pub pfa: Pfa,
    pub vomm: Vomm,
    pub stats: FitStats,
}
```

| Method | Purpose |
|--------|---------|
| `new(pattern, strings)` | Fit with defaults (`lambda=0.8`) |
| `with_config(pattern, strings, lambda, vomm_order, vomm_alpha, em_iters)` | Full control |
| `log_prob` / `prob` | Mixture score |
| `sample(&mut R, max_chars)` | Sample from the chosen component |
| `tune_lambda(&[&str]) -> f64` | Grid-search `lambda` on held-out strings |
| `to_json` / `from_json` | Serialization |

## `SlotModel`

```rust
pub struct SlotModel { /* ... */ }
```

| Method | Purpose |
|--------|---------|
| `new(pattern, strings)` | Fit field distributions from named groups |
| `with_config(pattern, strings, alpha)` | Set smoothing strength |
| `fit(&[&str]) -> &mut Self` | Re-fit on new examples |
| `log_prob` / `prob` | Product of field probabilities (strict on non-matches) |
| `explain(&str) -> SlotExplanation` | Per-field contributions and `rarity` ranking |
| `slot_names() -> Vec<String>` | Field names |
| `slots() -> &[Slot]` | Per-slot learned distributions |
| `sample(&mut R)` | Generate a record by sampling each field |
| `to_json` / `from_json` | Versioned JSON serialization |

`Slot` (at `probre::slot::Slot`) exposes `name`, `counts`, `probabilities`,\n`unseen_prob`, plus `prob(value)` and `is_unseen(value)`.
`SlotExplanation` has `string`, `matched`, `log_prob`, `prob`, `fields`
(`Vec<SlotContribution>`), and `rarity` (`Vec<String>`, rarest field first).
`SlotContribution` has `name`, `value`, `prob`, `log_prob`, and `unseen`.

See [Tutorial: structured data](07-tutorial-structured-data.md) and
`examples/slot_model.rs`.

## `Vomm`

```rust
pub struct Vomm {
    pub max_order: usize,
    pub alpha: f64,
    pub min_context_count: f64,
    // internals private
}
```

| Method | Purpose |
|--------|---------|
| `new()` | Defaults: order 3, alpha 1, min context 1 |
| `with_config(order, alpha, min_context_count)` | Full control |
| `fit(&[&str])` | Train |
| `log_prob` / `prob` | Score any string (usually non-zero) |
| `sample(&mut R, max_chars)` | Generate |
| `alphabet() -> &[char]` | Observed characters |
| `to_json` / `from_json` | Serialization (returns `serde_json::Error`) |

## Inductor API

The `Inductor` trait:

```rust
pub trait Inductor {
    fn name(&self) -> &str;
    fn induce(&self, strings: &[&str]) -> Result<String, InductorError>;
}
```

Implement it to plug in your own tool. Adapters: `GrexInductor`,
`RexpyInductor` (both implement `Default` and `new(executable)`).

Functions:

- `induce_pattern(strings, inductor) -> Result<String, InductorError>` — induce + normalize.
- `from_examples_ast/pfa/hybrid(strings, inductor)` — induce + fit.
- `normalize(pattern) -> Result<String, InductorError>` — dialect normalization only.

## Data types

### `FitStats`

```rust
pub struct FitStats {
    pub n_strings: usize,    // supplied examples
    pub n_matched: usize,    // fit the template
    pub n_unmatched: usize,  // rejected
}
```

### `Explanation` / `ExplainEvent`

```rust
pub struct Explanation {
    pub string: String,
    pub matched: bool,
    pub log_prob: f64,
    pub prob: f64,
    pub events: Vec<ExplainEvent>,
}

pub struct ExplainEvent {
    pub node: String,    // AST node type
    pub kind: String,    // "alt", "repeat", "char"
    pub value: String,   // chosen alternative/count/character
    pub prob: f64,       // probability of this choice
    pub log_prob: f64,
}
```

### Errors

- `ProbreError::Parse(ParseError)` — invalid regex.
- `ModelFileError::Json(serde_json::Error)` — malformed JSON.
- `ModelFileError::Invalid(String)` — wrong version/backend or node mismatch.
- `InductorError` — `Spawn`, `Failed`, `EmptyOutput`, `Unsupported`.

All implement `Display` and `std::error::Error`.

## Parser helpers

`probre::parser::parse(pattern) -> Result<Node, ParseError>` returns the AST.
`probre::ast::Node` has variants `Empty`, `Literal`, `AnyChar`, `CharClass`,
`Group`, `Sequence`, `Alternation`, `Repeat`.

Character-set helpers: `digits()`, `lower()`, `upper()`, `word_chars()`,
`space_chars()`, `printable_ascii()`, `any_default()`.

## Next steps

- [Configuration & tuning](12-configuration-and-tuning.md)
- [FAQ & troubleshooting](13-faq-and-troubleshooting.md)
