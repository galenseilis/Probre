# 10. CLI reference

All commands are invoked as `cargo run -- <command> ...` during development,
or `probre <command> ...` if the release binary is on your `PATH`.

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

Run `probre --help` for a compact summary.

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
probre fit --pattern <REGEX> --examples <FILE> [--model ast|pfa|hybrid] [--save <FILE>]
```

Learns parameters and prints a summary. Examples:

```bash
# AST backend (default)
probre fit --pattern '(cat|dog)' --examples words.txt

# PFA backend with parameter inspection
probre fit --pattern '[A-Z]{2}-[0-9]{2}' --examples codes.txt --model pfa

# Hybrid backend, saved for later
probre fit --pattern '[A-Z]{2}' --examples codes.txt --model hybrid --save m.json
```

The stderr line `fit[...]: N strings (M matched, K unmatched)` tells you how
many examples actually fit the template. Investigate unmatched examples — they
often reveal a mistake in the pattern.

For `--model pfa`, the output includes the automaton's state/edge counts and a
learned parameter summary like `char@2: char[A]=0.094, char[B]=0.094, ...`.

## `score`

```bash
probre score [--pattern <REGEX> | --load <FILE>] [--examples <FILE>]
             [--strings <FILE>] [--model ast|pfa|hybrid] [<STRING>...]
```

Prints one line per string: `probability  log_probability  string`.

Examples:

```bash
# Positional strings
probre score --pattern '(cat|dog)' --examples words.txt cat dog bird

# Strings from a file (or stdin with '-')
probre score --pattern '[A-Z]{2}' --examples ex.txt --strings candidates.txt
cat candidates.txt | probre score --pattern '[A-Z]{2}' --examples ex.txt --strings -

# Load a saved model — no pattern needed
probre score --load model.json --model pfa AB-12 zz-99
```

Interpreting output:

```text
5.71428571e-1	-0.559616	cat
0.00000000e0	-inf	bird
```

`-inf` means the model assigned probability $0$ to the string. For a strict
template backend, this happens when the string does not match the template. Use
the hybrid backend if you need non-zero scores for near-misses.

## `sample`

```bash
probre sample [--pattern <REGEX> | --load <FILE>] [--examples <FILE>]
              [--model ast|pfa|hybrid] [-n <N>] [--seed <SEED>]
```

Generates `N` strings (default 10). The seed makes results reproducible:

```bash
probre sample --pattern '[A-Z]{2}-[0-9]{2}' --examples ex.txt -n 5 --seed 0
```

For the hybrid backend, roughly `--lambda` fraction of samples come from the
regex component and the rest from the character fallback. The fallback sample
length is capped at 32 characters.

## `explain`

```bash
probre explain --pattern <REGEX> [--examples <FILE>] --string <STRING>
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
probre parse --pattern <REGEX>
```

Prints the internal AST. Useful for checking how Probre interprets a template:

```bash
probre parse --pattern '[A-Z]{2}-\d{3}'
```

## `fields`

```bash
probre fields --pattern <REGEX> [--examples <FILE>] --string <STRING>
```

Extracts named groups:

```bash
probre fields --pattern '(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})' --string AB-123
```

Output (tab-separated):

```text
num	123
prefix	AB
```

## `induce`

```bash
probre induce --examples <FILE> [--inductor grex|rexpy|none] [--model ast|pfa|hybrid] [--save <FILE>]
```

| Inductor | Requirement |
|----------|-------------|
| `none` (default) | `--pattern` must be supplied; normalizes it |
| `grex` | `grex` executable on `PATH` |
| `rexpy` | `python3` and the `rexpy` package |

Examples:

```bash
# Just print the induced, normalized pattern
probre induce --examples codes.txt --inductor grex

# Induce, fit a PFA, and save
probre induce --examples codes.txt --inductor grex --model pfa --save m.json

# Normalize a hand-written pattern without external tools
probre induce --examples codes.txt --pattern '^[A-Z]{2}-\d{2}$'
```

## `viz`

Render a visualization of the regex template or a learned model.

```bash
probre viz --pattern '(cat|dog)' --format dot
probre viz --pattern '(cat|dog)' --format mermaid
probre viz --pattern '(cat|dog)' --examples ex.txt --model ast --format chart
probre viz --pattern '[A-Z]{2}-[0-9]{3}' --model pfa --format dot
probre viz --load model.json --model ast --format mermaid
```

| Option | Meaning |
|--------|---------|
| `--format <dot\|mermaid\|chart>` | Output format (default: `dot`) |
| `--model <ast\|pfa>` | Which structure to visualize (default: `ast`) |
| `--examples <FILE>` | Fit before charting learned distributions (required for `chart`) |
| `--load <FILE>` | Visualize a saved model |

Formats:

- `dot` — Graphviz DOT graph (pipe to `dot -Tsvg` / `dot -Tpng`)
- `mermaid` — Mermaid flowchart text (paste into docs or Mermaid Live)
- `chart` — text bar chart of learned distributions (AST/PFA)

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Runtime error (bad pattern, missing file, inductor failure) |
| 2 | Unknown command |

Errors are printed to stderr with a short message.

## Sample data files

The repository includes small example data files you can use directly:

- `examples/data/animals.txt` — `cat`/`dog` labels
- `examples/data/ids.txt` — IDs like `AB-123`
- `examples/data/emails.txt` — simple email-like strings

```bash
# Score with a bundled file
cargo run -- score --pattern '(cat|dog)' --examples examples/data/animals.txt cat dog bird

# Fit and chart learned distributions
cargo run -- viz --pattern '(cat|dog)' --examples examples/data/animals.txt --model ast --format chart

# Fit a PFA on structured IDs
cargo run -- fit --pattern '[A-Z]{2}-[0-9]{3}' --examples examples/data/ids.txt --model pfa

# Visualize the PFA graph
cargo run -- viz --pattern '[A-Z]{2}-[0-9]{3}' --model pfa --format dot
```

## Input file format

`--examples` and `--strings` files contain one string per line. Empty lines are
skipped. Whitespace inside a line is significant. Use `-` to read from stdin.

## Next steps

- [Rust API reference](11-api-reference.md)
- [Configuration & tuning](12-configuration-and-tuning.md)
