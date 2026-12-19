# 8. Backend selection guide

Probre has three modeling backends. They all accept the same kind of regex
template and expose similar methods, but they make different trade-offs. This
chapter helps you choose.

## The short answer

| If you want to... | Use |
|-------------------|-----|
| Get started quickly, explain scores, extract fields | **AST** (`ProbabilisticRegex`) |
| Exact probabilities when a string has several parses | **PFA** (`Pfa`) |
| Handle typos and near-misses without zero probabilities | **Hybrid** (`HybridModel`) |
| Field-by-field explanations of structured records | **Slot** (`SlotModel`) |

## How they work, intuitively

### AST backend

The regex is turned into a tree. Every choice point (alternation, repeat,
character class) gets a probability table. To score a string, Probre walks the
tree along all matching paths and adds up the probabilities.

- **Fitting**: count choices in the best parse of each training string.
- **Strengths**: fast, transparent, `explain()` and `extract_fields()`.
- **Caveats**: fitting uses one parse per string, so ambiguous templates may
  learn slightly biased parameters.

### PFA backend

The same tree is compiled into a graph (an automaton). Scoring runs the
*forward algorithm* over the graph, which is exact even when many paths match.
Training uses *Baum-Welch*, which adjusts probabilities gently across all
paths rather than committing to one.

- **Fitting**: forward-backward expected counts (soft EM).
- **Strengths**: mathematically principled, exact for ambiguous templates.
- **Caveats**: slower than AST; no `explain()`; repeats are expanded into
  states, so large caps cost memory.

### Hybrid backend

A PFA plus a character-level VOMM fallback:

```text
P(x) = λ · P_pfa(x) + (1 − λ) · P_vomm(x)
```

- **Fitting**: fits both components; optionally tune `λ` on held-out data.
- **Strengths**: no hard zeros; graceful behavior on messy input.
- **Caveats**: probabilities are a blend, so `explain()` is not available;
  you must decide or tune `λ`.

### Slot backend

Each named group becomes an independent categorical variable over the values
you observed. Scoring extracts fields and multiplies their probabilities.

- **Fitting**: count field values with smoothing.
- **Strengths**: clearest field-level explanations; simple generation.
- **Caveats**: assumes fields are independent; only works with named groups.

## Comparison table

| Feature | AST | PFA | Hybrid | Slot |
|---------|-----|-----|--------|------|
| Full-string probability | yes | yes (exact) | yes (mixture) | yes |
| `explain()` | yes | no | no | field-level |
| `extract_fields()` | yes | no | no | yes |
| Soft EM training | no | yes | via PFA | no |
| Viterbi training | no | yes | no | no |
| Non-zero on near-misses | no | no | yes | no |
| JSON save/load | yes | yes | yes | yes |
| Speed (relative) | fastest | medium | slowest | fast |

## Decision workflow

1. **Does your data always match the template?**
   - Yes → AST or PFA.
   - No → Hybrid.

2. **Is the template ambiguous** (can one string be parsed several ways)?
   - Yes and exactness matters → PFA.
   - Otherwise → AST.

3. **Do you need to explain results to humans in terms of fields?**
   - Yes → Slot or AST `extract_fields()`.

4. **Are you unsure?** Start with AST. It's the simplest and fastest. Switch
   to PFA or Hybrid only when you observe a concrete need.

## CLI flag

```bash
cargo run -- score --pattern '...' --examples ex.txt --model ast     # default
cargo run -- score --pattern '...' --examples ex.txt --model pfa
cargo run -- score --pattern '...' --examples ex.txt --model hybrid
```

## Switching without retraining

A saved JSON model records its backend. `--load` uses that backend; you can
also pass `--model` explicitly:

```bash
cargo run -- score --load model.json --model pfa 'AB-12'
```

Trying to load a model with the wrong `--model` produces a clear error.

## Next steps

- [Configuration & tuning](12-configuration-and-tuning.md)
- [Mathematical appendix](15-math-appendix.md)
