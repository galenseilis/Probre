# 1. What is Probre?

## The problem

Imagine you have a column of product codes like these:

```text
PRD-US-001
PRD-US-002
PRD-EU-007
DEV-EU-010
```

You want a computer program that can answer questions such as:

- Is `PRD-US-999` a plausible code? What about `prd-us-1`?
- Which code is *most* plausible: `PRD-US-003` or `DEV-EU-003`?
- Generate ten new codes that look like the ones above.
- Explain *why* a code got a low score — which part was unusual?

A plain regular expression gets you partway. The pattern

```text
[A-Z]{3}-[A-Z]{2}-[0-9]{3}
```

correctly says which strings are *possible*. But it says nothing about which
ones are *common*. It treats `PRD-US-001` and `DEV-EU-007` as equally likely,
even if 90% of your real data starts with `PRD`.

## The idea

Probre combines the two:

> A regular expression defines **what is possible**.
> Learned probabilities define **what is likely**.

You give Probre:

1. a regex template (or let a tool infer one from examples), and
2. a set of example strings.

Probre learns probabilities for every *choice point* in the template:

- which branch of an alternation `(PRD|DEV)` is taken,
- how many times a quantifier `[0-9]{1,3}` repeats,
- which character of a class `[A-Z]` appears at each position.

Then it can score, generate, and explain strings.

## A concrete mental model

Think of the regex as a **choose-your-own-adventure book**:

```text
Start
  ├─ choose "PRD" (80%) or "DEV" (20%)
  ├─ choose a region: "US" (60%), "EU" (30%), "AP" (10%)
  └─ choose three digits, each usually "0" or "1" in position 1
```

Reading a string means walking a path through this book. The probability of
the string is the product of the probabilities of the choices along the path.
Probre learns those percentages from your examples.

If a string can be read in more than one way, Probre adds up the probabilities
of all the readings. (The [mathematical appendix](15-math-appendix.md) explains
this carefully; you don't need it to use the tool.)

## What Probre is good at

- **Anomaly detection**: rank strings by plausibility and flag outliers.
- **Validation with nuance**: not just "valid/invalid" but "how typical".
- **Synthetic data generation**: produce new strings with realistic frequencies.
- **Understanding structured data**: see which fields drive a low score.
- **Probabilistic parsing**: handle templates where one string has several parses.

## What Probre is *not*

- A general-purpose regex engine. It supports a deliberately small,
  well-defined subset — see [Regex templates](04-regex-templates.md).
- A replacement for a full machine-learning library. It models *one string at
  a time* with a simple, interpretable structure.
- A secret black box. Every probability is inspectable via `explain()`,
  `param_summary()`, and `extract_fields()`.

## The four backends, in one sentence each

| Backend | Best for |
|---------|----------|
| **AST** (`ProbabilisticRegex`) | Fast fitting, clear explanations, named fields |
| **PFA** (`Pfa`) | Exact probabilities when a string has many possible parses; soft EM training |
| **Slot** (`SlotModel`) | Field-level scoring and explanations for structured records |
| **Hybrid** (`HybridModel`) | Messy data where near-misses should get low probability, not be ruled out by the template |

The [backend selection guide](08-backends.md) goes deeper.

## Where to go next

- [Installation](02-installation.md) — get set up.
- [Your first model](03-first-model.md) — see it work in five minutes.
- [Probabilities, gently](05-probabilities-explained.md) — understand the numbers.
