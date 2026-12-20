# 6. Tutorial: anomaly detection

This is a complete, realistic workflow. You'll build a system that flags
unusual strings in a stream of data. No prior statistics knowledge needed.

## The scenario

You operate a service that issues license keys of the form:

```text
PRD-US-0042
PRD-EU-1001
DEV-AP-0007
```

You receive a batch of keys and want to find suspicious ones — typos,
malformed entries, or fabricated keys. A plain regex tells you which keys are
*well-formed*, but a key can be well-formed and still highly unusual.

## Step 1: Collect normal examples

Create `good_keys.txt` with a few hundred known-good keys. For this tutorial,
generate a small file:

```bash
cat > good_keys.txt <<'EOF'
PRD-US-0042
PRD-US-0043
PRD-US-0100
PRD-EU-1001
PRD-EU-1002
DEV-AP-0007
DEV-AP-0008
DEV-AP-0009
EOF
```

Eight examples is too few for production, but enough to see the mechanics.

## Step 2: Write a template

The shape is: three letters, dash, two letters, dash, four digits.

```text
[A-Z]{3}-[A-Z]{2}-[0-9]{4}
```

Save it in a shell variable to avoid retyping:

```bash
PATTERN='[A-Z]{3}-[A-Z]{2}-[0-9]{4}'
```

## Step 3: Fit a strict model and look at scores

```bash
cargo run -- score --pattern "$PATTERN" --examples good_keys.txt --model pfa \
  PRD-US-0042 PRD-EU-1001 DEV-AP-0007 PRD-US-9999 XXX-ZZ-0000 prd-us-0042
```

You'll see that:

- Known keys score relatively high.
- `PRD-US-9999` is well-formed but uses unusual digits.
- `XXX-ZZ-0000` is well-formed but uses unseen letters — very low.
- `prd-us-0042` (lowercase) has $P(x)=0$ under the strict model because it does not match the template.

That last case is the problem. A typo should usually be flagged as low-probability,
not assigned zero probability just because the strict template rejects it.

## Step 4: Use the hybrid model for graceful degradation

The hybrid model mixes the strict template with a character-level fallback
(VOMM). It never gives zero to a string made of familiar characters.

```bash
cargo run -- score --pattern "$PATTERN" --examples good_keys.txt --model hybrid \
  PRD-US-0042 PRD-US-9999 XXX-ZZ-0000 prd-us-0042
```

Now even the lowercase typo gets a small non-zero probability, so you can rank
it against other suspicious strings instead of treating it as a special case.

## Step 5: Choose a threshold

A robust way to pick a cutoff without labels:

1. Score your known-good set.
2. Record the worst score (or the 1st percentile).
3. Subtract a safety margin.

```bash
# Scores of all training examples, sorted by log-probability
cargo run -- score --pattern "$PATTERN" --examples good_keys.txt --model hybrid \
  --strings good_keys.txt 2>/dev/null | sort -n | head -5
```

Suppose the worst training log-probability is around `-16`. A threshold of
`-20` gives some headroom. Any new key scoring below `-20` is flagged.

> Real systems should validate the threshold on held-out data and tune it to
> the cost of false positives vs. missed anomalies.

## Step 6: Explain a flagged key

Use the AST backend to see which choice was unusual:

```bash
cargo run -- explain --pattern "$PATTERN" --examples good_keys.txt \
  --string 'PRD-ZZ-9999'
```

The explanation lists each character choice with its probability. `Z` in the
region field and `9` in the digits will stand out.

## Step 7: Save the model for production

```bash
cargo run -- fit --pattern "$PATTERN" --examples good_keys.txt \
  --model hybrid --save license_model.json
```

Then in a service:

```bash
cargo run -- score --load license_model.json --model hybrid "$NEW_KEY"
```

Or from Rust:

```rust
use probre::{HybridModel, Pfa};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let json = std::fs::read_to_string("license_model.json")?;
    let model = HybridModel::from_json(&json)?;

    let threshold = -20.0;
    for key in ["PRD-US-0042", "prd-us-0042", "XXX-ZZ-0000"] {
        let lp = model.log_prob(key);
        let verdict = if lp < threshold { "ANOMALY" } else { "ok" };
        println!("{key:<12} logP={lp:8.2}  {verdict}");
    }
    Ok(())
}
```

## When to use which backend here

| Situation | Backend |
|-----------|---------|
| All inputs guaranteed to match the template | AST or PFA |
| Typos and near-misses occur | Hybrid |
| You need to explain which field was odd | AST (`explain`, `extract_fields`) |
| Template is ambiguous and exact probabilities matter | PFA |

## Checklist for production

- [ ] Train on hundreds or thousands of clean examples, not eight.
- [ ] Hold out a validation set and measure false-positive rate.
- [ ] Decide how to treat empty strings and very long strings.
- [ ] Retrain periodically as the distribution of keys drifts.
- [ ] Keep the saved JSON model under version control alongside its training data hash.

## Next steps

- [Tutorial: structured data](07-tutorial-structured-data.md)
- [Backend selection](08-backends.md)
- [Configuration & tuning](12-configuration-and-tuning.md)
