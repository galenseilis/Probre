# 12. Configuration and tuning

Probre has a small number of knobs. This chapter explains what they do and how
to choose values.

## Smoothing (`alpha`)

**What it does:** adds pretend observations to every choice, so nothing gets
probability zero.

**Default:** `1.0`.

**Where:** `ProbabilisticRegex::with_config(pattern, alpha, cap)`,
`Pfa::with_config(pattern, alpha, cap, iters)`,
`Vomm::with_config(order, alpha, min_context)`,
`SlotModel::with_config(pattern, strings, alpha)`.

| Alpha | Effect |
|-------|--------|
| `0.0` | No smoothing; unseen choices get zero probability. Only use with huge datasets. |
| `0.1` | Mild smoothing; keeps strong empirical frequencies. |
| `1.0` | Standard Laplace smoothing. Good default. |
| `5.0+` | Heavy smoothing; pushes distribution toward uniform. |

**How to choose:** with hundreds of examples per choice point, `0.1`–`1.0`
works. With fewer than ~20 examples, keep `1.0` to avoid overconfidence.

## Unbounded repeat cap

**What it does:** `*`, `+`, and `{m,}` have no upper limit. Probre expands
repeats into a finite structure, so it needs a maximum.

**Default:** 32.

**Where:** second numeric argument to `ProbabilisticRegex::with_config` and
`Pfa::with_config`.

**Trade-off:**

- Larger cap: can model longer strings, but more memory and slower scoring.
- Smaller cap: faster, but strings longer than the cap get probability zero.

If your data has tokens longer than 32 repetitions, raise the cap modestly
(e.g. 64). Avoid very large values unless necessary.

## EM iterations (`--iters`)

**What it does:** number of Baum-Welch passes during PFA/hybrid fitting.

**Default:** 20.

**Where:** `Pfa::with_config(..., iters)`, `fit_em(strings, iterations)`,
CLI `--iters N`.

More iterations can improve the fit but cost time. Convergence is usually
fast for simple templates; 10–50 is typical. If scores stop changing between
iterations, you've converged.

## Viterbi vs Baum-Welch

`fit_viterbi()` is a faster, "hard" alternative to `fit_em()`: it commits to
the single best parse of each string.

| | Baum-Welch (`fit`) | Viterbi (`fit_viterbi`) |
|---|---|---|
| Uses | all parses, weighted | best parse only |
| Speed | slower | faster |
| Local optima | less prone | more prone |
| Good for | final models | initialization / quick experiments |

A common pattern: run a few Viterbi iterations, then switch to Baum-Welch.

## Hybrid `lambda`

**What it does:** weight of the regex component in the mixture.

```text
P(x) = λ · P_regex(x) + (1 − λ) · P_vomm(x)
```

**Default:** 0.8.

| Lambda | Meaning |
|--------|---------|
| `1.0` | Pure strict regex; near-misses get zero |
| `0.8` | Mostly regex, small fallback mass (recommended starting point) |
| `0.5` | Equal trust in template and character model |
| `0.0` | Pure character model; ignores the regex |

**Tuning:** use `tune_lambda(&validation_strings)` on held-out data. It tries
21 grid values and keeps the one with the highest log-likelihood.

```rust
use probre::fit_hybrid;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let train = ["AB-1", "CD-2", "EF-3"];
    let valid = ["AB-9", "GH-4", "IJ-5"];
    let mut model = fit_hybrid("[A-Z]{2}-[0-9]", &train)?;
    let best = model.tune_lambda(&valid);
    println!("chosen lambda = {best}");
    Ok(())
}
```

On clean validation data the tuned value tends toward 1.0; with noisy data it
settles lower.

## VOMM order

**What it does:** how many previous characters the fallback conditions on.

**Default:** 3.

Higher orders capture longer patterns (e.g. common bigrams/trigrams) but need
more data. With fewer than ~100 examples, order 2 is safer. `min_context_count`
controls when Probre backs off to a shorter context; keep it at 1.

## Random seed

Sampling uses `rand::rngs::StdRng`. Use a fixed seed for reproducibility:

```rust
use probre::fit;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("[A-Z]{2}", &["AB", "CD"])?;
    let mut rng = StdRng::seed_from_u64(42);
    println!("{}", model.sample(&mut rng));
    Ok(())
}
```

CLI equivalent: `--seed 42`.

## Practical recipes

### Small dataset (10–50 strings)

- `alpha = 1.0`
- AST backend
- cap 32
- Avoid tuning `lambda`; just use default hybrid if needed.

### Large clean dataset (10,000+ strings)

- `alpha = 0.1`
- PFA backend for ambiguous templates, AST otherwise
- More EM iterations (30–50) if using PFA

### Noisy dataset

- Hybrid backend
- `tune_lambda` on a held-out validation set
- VOMM order 2 or 3

### Structured records with independent fields

- Slot backend with named groups
- `alpha = 1.0`

## What not to tune

Don't optimize `alpha`, cap, and lambda simultaneously on the same data without
a validation split — you'll overfit. Change one thing at a time and measure on
held-out strings.

## Next steps

- [FAQ & troubleshooting](13-faq-and-troubleshooting.md)
- [Mathematical appendix](15-math-appendix.md)
