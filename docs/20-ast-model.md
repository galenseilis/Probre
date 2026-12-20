# 20. AST model (`ProbabilisticRegex`)

This chapter explains the AST backend in detail: what it represents, how it
learns from data, how it scores strings, and how sampling/explanations work.

For a shorter overview, see [Backend selection](08-backends.md).

## What the model is

A `ProbabilisticRegex` is a regex template plus learned probability parameters
attached to choice points in the template's abstract syntax tree (AST).

The regex defines the support structure (which strings can match). The learned
parameters define a distribution over choices inside that structure.

```mermaid
flowchart TD
    R["Regex pattern"] --> P["Parser"]
    P --> A["AST nodes"]
    A --> C["Choice points\nalt / repeat / char class"]
    D["Training strings"] --> F["Fit counts from best derivation"]
    F --> S["Smoothed probabilities"]
    C --> S
    S --> M["Trained ProbabilisticRegex"]
```

## AST node types

The parser produces nodes such as:

| Node | Meaning | Learned parameter? |
|---|---|---|
| `Literal("ab")` | exact text | no |
| `Sequence([...])` | concatenation | no (structure only) |
| `Alternation([...])` | choose one branch | yes, branch probabilities |
| `Repeat { min, max, child }` | repeat child | yes, repetition-count probabilities |
| `CharClass { chars, ... }` | choose one character | yes, character probabilities |
| `AnyChar` (`.`) | choose one char from default domain | yes, character probabilities |
| `Group { name, child }` | capture/grouping | no (delegates to child) |
| `Empty` | empty match | no |

You can inspect the parsed structure:

```bash
cargo run -- parse --pattern '(?P<prefix>[A-Z]{2})-[0-9]{3}'
```

Or visualize it:

```bash
cargo run -- viz --pattern '(?P<prefix>[A-Z]{2})-[0-9]{3}' --format dot
```

## Parameters

For each node with a choice, the model stores a categorical distribution:

- **Alternation** node $i$ with options $0,\ldots,k-1$:
  $$
  P_i(\mathrm{alt}=j), \qquad j \in \{0,\ldots,k-1\}.
  $$
- **Repeat** node $i$ with allowed counts $r \in R_i$:
  $$
  P_i(\mathrm{rep}=r), \qquad r \in R_i.
  $$
  For unbounded quantifiers (`*`, `+`, `{m,}`), Probre caps the represented
  count at `unbounded_cap` (default 32).
- **Char class / AnyChar** node $i$ with domain $C_i$:
  $$
  P_i(c), \qquad c \in C_i.
  $$

All parameters are stored per AST node id (preorder index).

## Derivations

A **derivation** is one complete way the template can generate/match a string.
It is represented as a sequence of events:

- `Alt(i)` — chose alternation branch $i$
- `Repeat(n)` — repeated $n$ times
- `Char(c)` — emitted character $c$
- `GroupStart/GroupEnd` — named-group boundaries (no probability mass)

For a derivation $d$,

$$
P(d \mid \theta) = \prod_{e \in d} P(e \mid \theta),
$$

where group boundary events contribute factor $1$.

If a string has multiple derivations $D(x)$, the model's string probability is

$$
P(x \mid \theta) = \sum_{d \in D(x)} P(d \mid \theta).
$$

## Fitting (training)

`fit_strs` learns by counting events from matched training strings.

Algorithm (high level):

1. Parse pattern into AST and create parameter/count tables per node.
2. For each training string $x$:
   - enumerate all derivations $D(x)$.
   - if $D(x)$ is empty, count as unmatched and skip.
   - choose the best derivation under current parameters:
     $$
     d^*(x) = \arg\max_{d \in D(x)} P(d \mid \theta).
     $$
   - increment counts for each event in $d^*(x)$.
3. Convert counts to probabilities with additive smoothing.

This is a hard-count / Viterbi-style counting pass (fast and simple). It is not
full EM over all derivations; the PFA backend provides soft EM.

### Smoothing

For a choice with observed count $c(k)$ over domain size $K$:

$$
P(k) = \frac{c(k) + \alpha}{\sum_{k'} c(k') + \alpha K}.
$$

- $\alpha = 1.0$ by default (Laplace smoothing).
- $\alpha > 0$ gives every allowed choice non-zero probability.
- $\alpha = 0$ gives raw frequencies (possible zeros).

## Scoring

`log_prob(x)`:

1. Enumerates all derivations for $x$.
2. Computes $\log P(d\mid\theta)$ for each.
3. Returns log-sum-exp over derivations.

If no derivation exists, returns $-\infty$.

`prob(x)` returns $\exp(\log P(x))$ when finite, else $0$.

## Sampling

`sample(rng)` draws a string by walking the AST:

- `Literal` emits its text.
- `Alternation` samples a branch according to learned weights.
- `Repeat` samples a repetition count, then samples the child that many times.
- `CharClass/AnyChar` samples a character.
- `Sequence/Group` recurse through children.

Sampling only produces strings inside the template's language.

## Explanation and fields

`explain(x)` returns the best derivation's score decomposition and events.
This is useful for debugging and human-readable audits.

`extract_fields(x)` uses the best derivation to recover named-group spans and
returns a map `name -> matched substring`.

## Complexity

Let $L$ be string length and let derivation count depend on template ambiguity.

| Operation | Cost (rough) |
|---|---|
| Parse/compile AST | linear in pattern size |
| Fit one string | enumerate derivations + count events |
| Score one string | enumerate derivations + log-sum-exp |
| Sample | $O($generated length$)$ |

For unambiguous templates there is one derivation. For highly ambiguous
templates, the PFA backend is usually a better fit.

## API summary

```rust
use probre::ProbabilisticRegex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = ProbabilisticRegex::new("(cat|dog)")?;
    model.fit_strs(&["cat", "cat", "dog"]);

    let _p = model.prob("cat");
    let _lp = model.log_prob("cat");
    let _ex = model.explain("cat");
    let _fields = model.extract_fields("cat");
    let _derivs = model.derivations("cat");
    Ok(())
}
```

Useful methods: `fit_strs`, `log_prob`, `prob`, `sample`, `explain`,
`extract_fields`, `derivations`, `best_derivation`, `derivation_count`,
`ast_dot`, `ast_mermaid`, `distribution_chart`, `to_json`/`from_json`.

## When to use it

Use AST when you want a fast, inspectable baseline with clear per-choice
parameters and explanations. If ambiguity or path-marginal training matters
more, use [PFA](21-pfa-model.md).

## Sources

- Additive (Laplace) smoothing: Laplace (1814); practical treatment in Manning
  & Schütze (1999). See [References](15-references.md).
- Maximum-likelihood / EM background for count-based estimation: Dempster,
  Laird, & Rubin (1977); Manning & Schütze (1999).
- Probabilistic grammar/derivation view (related context): Manning & Schütze
  (1999).

