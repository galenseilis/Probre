# 22. Slot-factorized model (`SlotModel`)

This chapter explains Probre's slot-factorized backend for named-group templates.

> **Terminology note.** `SlotModel` is a descriptive name used by Probre, not a
> standard named model class in the literature. Mathematically it is a factorized
> model over named capture groups: one categorical distribution per field, with
> an independence assumption across fields (a naive-Bayes-style factorization
> over extracted fields). See [References](15-references.md).

## What the model is

`SlotModel` is designed for structured strings whose important parts are named
regex groups. It learns one categorical distribution per named group (slot) and
assumes slots are independent.

For a string $x$ with slot values $v_1, \ldots, v_k$:

$$
P(x) = \prod_{i=1}^{k} P_i(v_i),
$$

if $x$ matches the template. If $x$ does not match, $P(x)=0$.

```mermaid
flowchart TD
    T["Regex with named groups"] --> E["Extract fields"]
    S["Training strings"] --> E
    E --> A["slot kind counts"]
    E --> B["slot region counts"]
    E --> C["slot id counts"]
    A --> M["independent categorical models"]
    B --> M
    C --> M
    M --> O["prob / explain / sample"]
```

## When this is the right model

Use SlotModel when:

- the template has meaningful named groups (`(?P<name>...)`)
- you care about per-field probabilities/explanations
- independence between fields is an acceptable approximation

Do not use it when field dependencies are essential (e.g. `region` strongly
determines valid `id` format) unless you handle that separately.

## Data extraction

Fitting and scoring start by extracting fields with the AST backend:

```rust
use probre::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})", &["AB-123"])?;
    let fields = model.extract_fields("AB-123");
    assert_eq!(fields.get("prefix").map(String::as_str), Some("AB"));
    assert_eq!(fields.get("num").map(String::as_str), Some("123"));
    Ok(())
}
```

If the regex has no named groups, construction fails with `ProbreError::NoNamedGroups`.

## Parameters and smoothing

For each slot $i$, training counts observed values $c_i(v)$. With additive
smoothing $\alpha$ and $K_i$ observed distinct values, the model assigns

$$
P_i(v) = \frac{c_i(v) + \alpha}{N_i + \alpha K_i + \alpha}
\quad \text{for observed } v,
$$

and reserves an unseen-value mass

$$
P_i(\mathrm{unseen}) = \frac{\alpha}{N_i + \alpha K_i + \alpha},
$$

where $N_i = \sum_v c_i(v)$.

Implementation notes:

- Unseen values share the same catch-all probability mass (`unseen_prob`).
- A small floor is used so unseen mass is not exactly zero even in edge cases.
- The model does not enumerate the full regex domain for a slot; it uses a
  compact catch-all for unseen values.

## Scoring

`log_prob(x)`:

1. extract named fields from $x$
2. if extraction fails or is incomplete, return $-\infty$
3. sum slot log-probabilities:

$$
\log P(x) = \sum_{i=1}^{k} \log P_i(v_i).
$$

`prob(x)` is the exponential of `log_prob(x)` when finite.

## Explanation

`explain(x)` returns a `SlotExplanation` with:

- `matched`
- `log_prob` / `prob`
- per-field `SlotContribution { name, value, log_prob, seen }`
- `rarity`: fields sorted from least to most probable

This makes it easy to answer “which field made this string unusual?”

## Sampling

`sample(rng)` samples each slot independently from its smoothed categorical
distribution (including unseen mass). It then reconstructs a string by filling
named-group placeholders in the pattern's literal skeleton.

Reconstruction limitation: literals outside named groups are preserved; complex
non-literal structure outside named groups may not be reconstructed perfectly.
For exact template sampling, prefer the AST or PFA sampler.

## Serialization

`SlotModel` supports `to_json()` / `from_json()` with a versioned snapshot.

## API summary

```rust
use probre::fit_slot;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit_slot(
        "(?P<kind>PRD|DEV)-(?P<region>US|EU)-(?P<id>[0-9]{4})",
        &["PRD-US-0001", "PRD-EU-0002", "DEV-US-0003"],
    )?;

    let _p = model.prob("PRD-US-0099");
    let _ex = model.explain("DEV-EU-9999");
    Ok(())
}
```

Useful methods: `fit`/`fit_slot`, `log_prob`, `prob`, `explain`,
`sample`, `slot_names`, `slots`, `param_summary`, `to_json`/`from_json`.

## Complexity

Let $k$ be the number of named slots and $m$ training strings.

| Operation | Cost (rough) |
|---|---|
| Fit | $O(m \cdot k)$ after field extraction |
| Score | $O(k)$ after field extraction |
| Sample | $O(k)$ plus reconstruction |

## When to use it

Use SlotModel for structured records where named fields are the unit of
explanation. For full-regex distributions or ambiguous parses, use
[AST](20-ast-model.md) or [PFA](21-pfa-model.md).

## Sources

- Additive smoothing: Laplace (1814); Manning & Schütze (1999).
- Factorized/independence-model context (related, not the same as this
  implementation name): Duda, Hart, & Stork (2001) on naive Bayes; Pearl (1988)
  on factorized probabilistic models.

See [References](15-references.md) for full citations and terminology note.

