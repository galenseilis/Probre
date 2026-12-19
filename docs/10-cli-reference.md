# 10. CLI reference

All commands are invoked as `cargo run -- <command> ...` during development,
or `pregex <command> ...` if the release binary is on your `PATH`.

## Command overview

| Command | Purpose |
|---------|---------|
| `fit` | Learn parameters from examples and optionally save a model |
| `score` | Compute probability and log-probability of strings |
| `sample` | Generate strings from the learned distribution |
| `explain` | Show the choices behind one string's score |
| `parse` | Print the internal regex AST |
| `fields` | Extract named-group values from a string |
| `induce` | Generate a regex from examples with an external inductor |

Run `pregex --help` for a compact summary.

## Common options

These can appear on most commands:

| Option | Meaning |
|--------|---------|
| `--pattern <REGEX>` | The regex template |
| `--examples <FILE>` | Training examples, one per line; `-` means stdin |
| `--model <ast\|pfa\|hybrid>` | Backend to use (default: `ast`) |
| `--load <FILE>` | Load a previously saved JSON model |
| `--save <FILE>` | Save the fitted model as JSON |
| `--iters <N>` | EM iterations for PFA/hybrid (default: 20) |
| `--lambda <F>` | Regex weight for hybrid, 0–1 (default: 0.8) |
| `-h`, `--help` | Show help |

## `fit`

```bash
pregex fit --pattern <REGEX> --examples <FILE> [--model ast|pfa|hybrid] [--save <FILE>]
```

Learns parameters and prints a summary. Examples:

```bash
# AST backend (default)
pregex fit --pattern '(cat|dog)' --examples words.txt

# PFA backend with parameter inspection
pregex fit --pattern '[A-Z]{2}-[0-9]{2}' --examples codes.txt --model pfa

# Hybrid backend, saved for later
pregex fit --pattern '[A-Z]{2}' --examples codes.txt --model hybrid --save m.json
```

The stderr line `fit[...]: N strings (M matched, K unmatched)` tells you how
many examples actually fit the template. Investigate unmatched examples — they
often reveal a mistake in the pattern.

For `--model pfa`, the output includes the automaton's state/edge counts and a
learned parameter summary like `char@2: char[A]=0.094, char[B]=0.094, ...`.

## `score`

```bash
pregex score [--pattern <REGEX> | --load <FILE>] [--examples <FILE>]
             [--strings <FILE>] [--model ast|pfa|hybrid] [<STRING>...]
```

Prints one line per string: `probability  log_probability  string`.

Examples:

```bash
# Positional strings
pregex score --pattern '(cat|dog)' --examples words.txt cat dog bird

# Strings from a file (or stdin with '-')
pregex score --pattern '[A-Z]{2}' --examples ex.txt --strings candidates.txt
cat candidates.txt | pregex score --pattern '[A-Z]{2}' --examples ex.txt --strings -

# Load a saved model — no pattern needed
pregex score --load model.json --model pfa AB-12 zz-99
```

Interpreting output:

```text
5.71428571e-1	-0.559616	cat
0.00000000e0	-inf	bird
```

`-inf` means the string is impossible under a strict template. Use the hybrid
backend if you need non-zero scores for near-misses.

## `sample`

```bash
pregex sample [--pattern <REGEX> | --load <FILE>] [--examples <FILE>]
              [--model ast|pfa|hybrid] [-n <N>] [--seed <SEED>]
```

Generates `N` strings (default 10). The seed makes results reproducible:

```bash
pregex sample --pattern '[A-Z]{2}-[0-9]{2}' --examples ex.txt -n 5 --seed 0
```

For the hybrid backend, roughly `--lambda` fraction of samples come from the
regex component and the rest from the character fallback. The fallback sample
length is capped at 32 characters.

## `explain`

```bash
pregex explain --pattern <REGEX> [--examples <FILE>] --string <STRING>
```

Uses the AST backend. Output shows whether the string matched, its probability,
and the choice events from the most likely derivation:

```text
string: cat
matched: true
log_prob: -0.559616
prob: 5.71428571e-1
events:
  - node=Alternation kind=alt value=0 prob=0.571429
```

`kind` is `alt`, `repeat`, or `char`; `value` is the chosen alternative index,
repeat count, or character.

## `parse`

```bash
pregex parse --pattern <REGEX>
```

Prints the internal AST. Useful for checking how Pregex interprets a template:

```bash
pregex parse --pattern '[A-Z]{2}-\d{3}'
```

## `fields`

```bash
pregex fields --pattern <REGEX> [--examples <FILE>] --string <STRING>
```

Extracts named groups:

```bash
pregex fields --pattern '(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})' --string AB-123
```

Output (tab-separated):

```text
num	123
prefix	AB
```

## `induce`

```bash
pregex induce --examples <FILE> [--inductor grex|rexpy|none] [--model ast|pfa|hybrid] [--save <FILE>]
```

| Inductor | Requirement |
|----------|-------------|
| `none` (default) | `--pattern` must be supplied; normalizes it |
| `grex` | `grex` executable on `PATH` |
| `rexpy` | `python3` and the `rexpy` package |

Examples:

```bash
# Just print the induced, normalized pattern
pregex induce --examples codes.txt --inductor grex

# Induce, fit a PFA, and save
pregex induce --examples codes.txt --inductor grex --model pfa --save m.json

# Normalize a hand-written pattern without external tools
pregex induce --examples codes.txt --pattern '^[A-Z]{2}-\d{2}$'
```

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Runtime error (bad pattern, missing file, inductor failure) |
| 2 | Unknown command |

Errors are printed to stderr with a short message.

## Input file format

`--examples` and `--strings` files contain one string per line. Empty lines are
skipped. Whitespace inside a line is significant. Use `-` to read from stdin.

## Next steps

- [Rust API reference](11-api-reference.md)
- [Configuration & tuning](12-configuration-and-tuning.md)
