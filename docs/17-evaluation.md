# 17. Evaluating a model

Fitting a model is easy. Knowing whether it is *useful* takes a little care.
This chapter shows how to measure quality without any machine-learning background.
The runnable harness is `examples/evaluate.rs`.

## Why hold out data

If you score the same strings you trained on, almost any model looks good. That's
like testing a student with the answers visible. Instead, split your data:

```text
all examples
  ├── training set  (fit the model)
  └── validation set (measure quality, never used for fitting)
```

A common split is 70–80% training, 20–30% validation. Keep the split deterministic
so results are reproducible.

## What to measure

### 1. Held-out log-likelihood

Score every validation string and average the log-probabilities. Higher is
better. This measures how well the model predicts data it hasn't seen.

```rust
use pregex::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let train = ["AB-123", "CD-456", "AB-789"];
    let valid = ["AB-111", "EF-222"];
    let model = fit("[A-Z]{2}-[0-9]{3}", &train)?;

    let mean: f64 = valid.iter().map(|s| model.log_prob(s)).sum::<f64>() / valid.len() as f64;
    println!("mean held-out logP = {mean:.3}");
    Ok(())
}
```

### 2. Separation (for anomaly detection)

If you have labelled examples of both normal and anomalous strings, compare the
average log-probability of each group:

```text
separation = mean(logP of normal) − mean(logP of anomalies)
```

Larger separation means the model distinguishes the two groups better. This is
usually the first number to look at.

### 3. AUC (threshold-free ranking)

Anomaly detection usually works by picking a threshold. AUC asks a more robust
question: *if you pick one normal and one anomalous string at random, how often
does the normal one get the higher score?*

- **1.0**: perfect ranking.
- **0.5**: random guessing.
- **Below 0.5**: the model has the ranking backwards.

AUC ignores where the threshold is, so it is a good way to compare models before
choosing an operating point. `examples/evaluate.rs` computes AUC by rank counting
(with ties handled), so no extra dependency is needed.

## Comparing the backends

The evaluation harness compares four models on the same split:

| Model | What it shows |
|-------|---------------|
| Strict AST | Baseline; assigns zero to non-matching strings |
| Strict PFA | Exact probability for ambiguous templates |
| Pure VOMM | How much signal is in characters alone, without the template |
| Hybrid | Whether combining structure and characters improves robustness |

Run it with:

```bash
cargo run --example evaluate
```

The output looks like this (numbers are illustrative):

```text
model            clean logP   anomaly logP   separation   AUC
ast                  -12.3           -inf          inf  1.000
pfa                  -13.1           -inf          inf  1.000
vomm                 -15.8          -18.4         2.6  0.94
hybrid               -12.9          -20.1         7.2  0.99
```

How to read this:

- The strict models get infinite separation because they reject anomalies
  outright. That is convenient but brittle: a small typo also gets `-inf`.
- The VOMM has finite scores everywhere, but gives up template precision.
- The hybrid keeps most of the template precision while still ranking near-misses
  below clean strings.

The harness also prints a `tune_lambda` result. It tunes on a clean validation
slice only — never on anomaly labels.

## Choosing a threshold

AUC tells you ranking quality; deployment needs a cutoff. A practical method:

1. Score known-good validation strings.
2. Take a low percentile (e.g. the 1st) as the cutoff.
3. Add a safety margin.
4. Measure the false-positive rate on more held-out clean data.

```rust
use pregex::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let train = ["AB-123", "CD-456", "AB-789"];
    let model = fit("[A-Z]{2}-[0-9]{3}", &train)?;

    let clean_scores: Vec<f64> = ["AB-111", "EF-222", "AB-333"]
        .iter().map(|s| model.log_prob(s)).collect();
    let mut sorted = clean_scores.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // 1st percentile with only 3 points: just take the minimum.
    let cutoff = sorted[0] - 2.0; // safety margin of ~10x in probability
    println!("threshold = {cutoff:.3}");
    Ok(())
}
```

Tune the margin against the cost of false alarms versus missed anomalies.

## Common evaluation mistakes

- **Scoring only training data.** Always hold out.
- **Tuning on labels you will later measure.** Keep a separate tuning split for
  `lambda`, thresholds, and smoothing.
- **Using a tiny validation set.** Ten strings give a very noisy estimate; use
  at least a few dozen, preferably hundreds.
- **Comparing different datasets.** A model's absolute log-probability depends
  on string length and template size. Compare models on the *same* strings.
- **Ignoring unmatched training examples.** Check the `n_unmatched` count in
  `FitStats`; a high count means the template is wrong.

## When you have no labels

If you only have clean-ish data, you can still:

- Look at the lowest-scoring examples and inspect them manually.
- Compare strict vs hybrid scores; strings where they disagree the most are
  worth reviewing.
- Use the AST `explain()` or slot `rarity` to see *why* a string is unusual.

See [Anomaly detection](06-tutorial-anomaly-detection.md) for that workflow.

## Next steps

- [Configuration & tuning](12-configuration-and-tuning.md)
- [Backend selection](08-backends.md)
- [Cookbook](16-cookbook.md)
