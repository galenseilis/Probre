# 16. Cookbook: common recipes

Short, copy-pasteable solutions to frequent tasks. Each recipe assumes you have
[installed](02-installation.md) Pregex and are running commands from the repository
root (`cargo run -- ...`) or have the `pregex` binary on your `PATH`.

If you don't know which backend to use, start with [Backend selection](08-backends.md).

## Batch-score a column of strings

Put one string per line in `candidates.txt`, then:

```bash
pregex score --pattern '[A-Z]{2}-[0-9]{3}' --examples train.txt \
  --strings candidates.txt > scored.tsv
```

`scored.tsv` has three tab-separated columns: probability, log-probability,
string. Sort by the second column to find the least likely values:

```bash
sort -n -k2 scored.tsv | head -20
```

Use `--model hybrid` instead of the default `ast` if the column contains
near-misses that should be ranked rather than rejected outright.

## Generate reproducible synthetic data

```bash
pregex sample --pattern '[A-Z]{2}-[0-9]{3}' --examples train.txt \
  -n 100 --seed 42 > synthetic.txt
```

The same seed always produces the same 100 strings. In Rust:

```rust
use pregex::fit;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("[A-Z]{2}-[0-9]{3}", &["AB-123", "CD-456"])?;
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..10 {
        println!("{}", model.sample(&mut rng));
    }
    Ok(())
}
```

## Explain one string

```bash
pregex explain --pattern '[A-Z]{2}-[0-9]{3}' --examples train.txt --string 'ZZ-999'
```

The output lists every choice along the most likely derivation and its
probability. Low-probability events tell you what made the string unusual.

## Compare strict and hybrid behavior

```bash
PATTERN='[A-Z]{2}-[0-9]{3}'

pregex score --pattern "$PATTERN" --examples train.txt --model ast   AB-1 ab-1
pregex score --pattern "$PATTERN" --examples train.txt --model hybrid AB-1 ab-1
```

With `ast`, `ab-1` gets `-inf`. With `hybrid`, it gets a small but usable score.
See [Anomaly detection](06-tutorial-anomaly-detection.md).

## Extract structured fields

```bash
pregex fields \
  --pattern '(?P<region>[A-Z]{2})-(?P<seq>[0-9]{3})' \
  --string 'AB-123'
```

From Rust, use `extract_fields()`:

```rust
use pregex::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("(?P<region>[A-Z]{2})-(?P<seq>[0-9]{3})", &["AB-123"])?;
    let fields = model.extract_fields("AB-123");
    println!("region={}, seq={}", fields["region"], fields["seq"]);
    Ok(())
}
```

For field-by-field scoring and rarity rankings, use the slot model:

```rust
use pregex::fit_slot;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit_slot("(?P<region>[A-Z]{2})-(?P<seq>[0-9]{3})", &["AB-123", "CD-456"])?;
    let ex = model.explain("ZZ-999");
    for name in &ex.rarity {
        println!("rarest-first: {name}");
    }
    Ok(())
}
```

## Train once, score many times (save/load)

```bash
pregex fit --pattern '[A-Z]{2}-[0-9]{3}' --examples train.txt --save model.json
pregex score --load model.json AB-123 ZZ-999
```

Loading a model does not require the pattern or the training file. The backend
is recorded in the JSON.

From Rust:

```rust
use pregex::ProbabilisticRegex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let json = std::fs::read_to_string("model.json")?;
    let model = ProbabilisticRegex::from_json(&json)?;
    println!("{}", model.prob("AB-123"));
    Ok(())
}
```

## Tune the hybrid weight on held-out data

```rust
use pregex::fit_hybrid;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let train = ["AB-1", "CD-2", "EF-3"];
    let validation = ["AB-9", "GH-4", "ab-5"];
    let mut model = fit_hybrid("[A-Z]{2}-[0-9]", &train)?;
    let lambda = model.tune_lambda(&validation);
    println!("best lambda = {lambda}");
    Ok(())
}
```

Do not tune on the same strings you trained on — that rewards overfitting.
See [Configuration & tuning](12-configuration-and-tuning.md).

## Fast pretraining with Viterbi, then refine

```rust
use pregex::Pfa;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut pfa = Pfa::new("(cat|dog)")?;
    let examples = ["cat", "cat", "cat", "dog"];

    pfa.fit_viterbi(&examples, 3); // fast, hard assignments
    println!("after Viterbi:  {}", pfa.prob("cat"));

    pfa.fit_em(&examples, 20);    // gentle, soft assignments
    println!("after Baum-Welch: {}", pfa.prob("cat"));
    Ok(())
}
```

Viterbi can converge to a worse local optimum; use it to get close quickly,
then switch to Baum-Welch for the final model.

## Use an inductor instead of writing a regex

```bash
# Requires grex on PATH
pregex induce --examples train.txt --inductor grex --model pfa --save model.json

# No external tool: just normalize a pattern you wrote
pregex induce --examples train.txt --pattern '^[A-Z]{2}-\d{2}$'
```

See [Regex induction](09-inductors.md).

## Inspect how a pattern was parsed

```bash
pregex parse --pattern '(?P<kind>PRD|DEV)-(?P<seq>[0-9]{3})'
```

This is the fastest way to debug a template that rejects everything.

## Check the model's learned parameters

```bash
pregex fit --pattern '(cat|dog)' --examples train.txt --model pfa
```

The output includes counts of states/edges and a summary such as
`alt@0: 0=0.571, 1=0.429`, showing exactly what was learned.

## Benchmark your own workload

```bash
cargo run --example benchmark
```

The bundled benchmark measures fit, score, and sample throughput for the AST,
PFA, and hybrid backends on a synthetic dataset. Copy and edit
`examples/benchmark.rs` to substitute your own pattern and data.

## Next steps

- [Tutorials](06-tutorial-anomaly-detection.md) for full workflows
- [API reference](11-api-reference.md) for exact signatures
- [FAQ](13-faq-and-troubleshooting.md) when something goes wrong
