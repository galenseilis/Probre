# 13. FAQ and troubleshooting

## General

### Is Pregex a regex engine?

No. It uses a deliberately small, regular subset of regex syntax as a
*template language*. It does not support backreferences, lookaround, or full
PCRE features. See [Regex templates](04-regex-templates.md).

### Do I need to know statistics?

No. Start with [Probabilities, gently](05-probabilities-explained.md). The
[Mathematical appendix](15-math-appendix.md) is optional.

### Why does my string get probability 0?

For the AST, PFA, and Slot backends, probability 0 means the string does not
match the template at all. Check with:

```bash
cargo run -- parse --pattern 'YOUR_PATTERN'
```

Common causes:

- Lowercase where the template requires uppercase (`[A-Z]`).
- Wrong number of digits (`{3}` vs `{4}`).
- Missing literal separator.
- A repeat exceeding the cap (32 by default).

If you want near-misses to get non-zero scores, use the **hybrid** backend.

### Why is my score `-inf`?

`log_prob()` returns negative infinity exactly when `prob()` is zero. See above.

### Why are probabilities so small?

Every character and every position contributes a factor. A 20-character string
with 10 choices at each position has a small probability even if all choices
are likely. Compare *relative* scores, or use `log_prob()` differences.

## Fitting

### It says my strings were "unmatched". What now?

Check the pattern against one example with `pregex parse` and `pregex score`.
Unmatched examples are ignored during fitting, so a high unmatched count means
you're learning from less data than you think.

### Fitting is slow / uses lots of memory

Unbounded repeats are expanded. If your pattern has `.*` or `[A-Z]+`, lower the
cap via `with_config`. For the PFA backend, cap directly controls automaton
size.

### Scores don't change after fitting

Possible causes:

- All examples matched but the template has no choice points (pure literals).
- You loaded a model with `--load` and passed new examples — loaded models are
  not re-fitted.
- Smoothing is very high relative to data size; lower `alpha`.

## Backends

### Which backend should I use?

See [Backend selection](08-backends.md). When in doubt, start with AST.

### PFA gives a different score than AST. Which is right?

Both are correct under different definitions. AST sums derivations at scoring
time but fits using one derivation; PFA uses all derivations for both. For an
unambiguous template they agree. For ambiguous ones, PFA is the principled
choice.

### `explain` fails with the PFA backend

`explain()` is only implemented for the AST backend. Use `--model ast` for
explanations, or `extract_fields()` for field-level insight.

### Hybrid samples contain malformed strings

That's expected: part of hybrid sampling deliberately comes from the character
fallback. Reduce `lambda` if you want more template-like samples, or set it to
1.0 for strict generation.

## Induction

### `could not start grex`

The executable isn't installed or isn't on `PATH`. Install with
`cargo install grex`. You can also write the regex yourself and use
`--inductor none`.

### `No module named rexpy`

Install the Python package: `pip install rexpy`. Ensure `python3` is the
Python that has it installed.

### Normalization rejects my pattern

The pattern uses a construct Pregex can't represent (lookaround,
backreferences, Unicode properties). Simplify it, or expand it manually into
the [supported subset](04-regex-templates.md).

### The induced regex is huge

Inductors sometimes enumerate every observed value. That's valid but spreads
probability thin. Edit the pattern by hand to use character classes or
quantifiers where appropriate.

## Serialization

### `invalid model file: expected pfa backend, got ...`

You passed `--model pfa` while loading an AST model (or vice versa). Either
omit `--model` or pass the matching backend.

### `invalid model file: unsupported version`

The JSON was produced by an incompatible version of Pregex. Refit the model.

### Can I edit the JSON by hand?

Technically yes — it's pretty-printed — but the internal node ordering matters.
Prefer retraining.

## CLI quirks

### `cargo run -- score ... cat dog` doesn't work

Remember the `--` separator: everything after it goes to the program. If you
see `cargo: unknown argument`, you forgot it.

### Positional arguments starting with `-` are ignored

The CLI treats `-`-prefixed tokens as flags. To score a string that starts with
a dash, put it in a `--strings` file.

### Empty lines in example files

They are skipped. If you need to model the empty string, use the library API
directly.

## Still stuck?

1. Run `cargo test` to confirm the installation is healthy.
2. Use `pregex parse --pattern ...` to inspect your template.
3. Reduce to the smallest failing example.
4. Check the [glossary](14-glossary.md) for terminology.
