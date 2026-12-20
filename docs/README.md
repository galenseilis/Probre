# Probre Documentation

Welcome. This is a complete, start-to-finish guide to Probre. You do **not** need
a background in probability, machine learning, or formal language theory. We
start from everyday intuitions and build up gradually.

The hosted version lives at <https://galenseilis.github.io/Probre/>. To preview
or rebuild it locally with [Zensical](https://zensical.org/), run `zensical serve`
or `zensical build` from the repository root.

## Choose your path

### I'm completely new — teach me from scratch

Read these in order. Each chapter builds on the previous one.

| # | Chapter | What you'll learn | Time |
|---|---------|-------------------|------|
| 1 | [What is Probre?](01-what-is-probre.md) | The problem Probre solves, in plain language | 5 min |
| 2 | [Installation](02-installation.md) | Get the CLI and library running | 5 min |
| 3 | [Your first model](03-first-model.md) | Fit, score, and sample with the CLI | 15 min |
| 4 | [Regex templates](04-regex-templates.md) | The regex syntax Probre understands | 15 min |
| 5 | [Probabilities, gently](05-probabilities-explained.md) | What the numbers mean, no formulas required | 10 min |
| 6 | [Tutorial: anomaly detection](06-tutorial-anomaly-detection.md) | A complete real-world workflow | 25 min |
| 7 | [Tutorial: structured data](07-tutorial-structured-data.md) | Named fields, explanations, generation | 25 min |
| 8 | [Cookbook: common recipes](16-cookbook.md) | Copy-paste solutions for frequent tasks | reference |
| 9 | [Evaluating a model](17-evaluation.md) | Held-out scores, separation, AUC, thresholds | 15 min |
| 10 | [Derivations](18-derivations.md) | All the ways a string can match (advanced) | 15 min |
| 11 | [Visual guide](19-visual-guide.md) | Diagrams of models, regex structure, and data flow | 10 min |

### I know regexes and want to use the library

Start at [Your first model](03-first-model.md), then jump to
[Backend selection guide](08-backends.md) and the
[Rust API reference](11-api-reference.md).

### I want to understand the models in detail

Read the model chapters:

- [AST model](20-ast-model.md)
- [PFA model](21-pfa-model.md)
- [Slot model](22-slot-model.md)
- [VOMM and hybrid](23-vomm-and-hybrid.md)

### I want to understand the math

Read [Probabilities, gently](05-probabilities-explained.md) first, then the
[Mathematical appendix](15-math-appendix.md).

### I just need to look something up

- [Cookbook](16-cookbook.md) — recipes for frequent tasks
- [Evaluating a model](17-evaluation.md) — measuring quality
- [Derivations](18-derivations.md) — ambiguity and parse traces
- [Visual guide](19-visual-guide.md) — diagrams of models, regexes, and input/output
- [CLI reference](10-cli-reference.md) — every command and flag
- [Rust API reference](11-api-reference.md) — every public type and method
- [Configuration & tuning](12-configuration-and-tuning.md) — smoothing, caps, lambda
- [FAQ & troubleshooting](13-faq-and-troubleshooting.md)
- [Glossary](14-glossary.md)

## What this documentation covers

Probre sits at the intersection of three familiar ideas:

1. **Regular expressions** describe the *shape* of a string (two uppercase
   letters, a dash, three digits).
2. **Probability distributions** describe how *likely* each valid shape is
   (uppercase letters aren't uniform; some product codes are rare).
3. **Learning from examples** fills in those probabilities automatically.

The docs explain each piece, how they connect, and when to choose which of
Probre's four modeling backends.

## Conventions used here

- `P(x)` means "the probability Probre assigns to string `x`".
- `log_prob(x)` is the same number on a different scale; the
  [probabilities guide](05-probabilities-explained.md) explains why that's useful.
- Code blocks marked `rust` are complete, runnable programs.
- Code blocks marked `bash` are CLI commands.
- Terms defined in the [glossary](14-glossary.md) are linked on first use.

## Maintaining these docs

Every runnable Rust snippet in these chapters is compile-checked. After editing
a chapter, run:

```bash
python3 scripts/check_doc_examples.py
```

The script extracts the snippets, compiles them as a temporary example, and
cleans up afterwards. CLI output samples are verified by running the commands
shown in the tutorials.

## Quick links

- [Main README](https://github.com/galenseilis/Probre#readme)
- [Roadmap](https://github.com/galenseilis/Probre/blob/main/ROADMAP.md)
- [Runnable examples](https://github.com/galenseilis/Probre/tree/main/examples)
