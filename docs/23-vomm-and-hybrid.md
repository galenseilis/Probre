# 23. VOMM and hybrid model (`Vomm`, `HybridModel`)

This chapter explains the variable-order Markov model fallback and the hybrid
regex+VOMM mixture.

## Why this exists

Strict regex models assign $P(x)=0$ to strings outside the template. That is
useful for hard validation, but sometimes you want a soft score for near-misses
(typos, format drift, noisy data).

The hybrid backend combines:

- a regex-structured model (PFA)
- a character VOMM fallback

so every string can receive a non-zero score.

## VOMM

### Tokenization

VOMM models a string as a token sequence

$$
\langle \mathrm{START}, c_1, c_2, \ldots, c_n, \mathrm{END} \rangle.
$$

The END token makes the model a proper distribution over finite strings.

### Contexts and backoff

The model stores next-token counts for contexts up to `max_order`.

To score/simulate the next token after prefix $u$:

1. try the longest suffix of $u$ (up to `max_order`)
2. if that context exists and its total count is at least `min_context_count`, use it
3. otherwise back off to a shorter suffix
4. if no context qualifies, use a uniform distribution over the domain

This is "variable-order" because it uses long context when supported and shorter
context otherwise.

### Probability

For a chosen context $u$ with next-token counts $c(u,t)$, domain size $K$, and
smoothing $\alpha$:

$$
P(t \mid u) = \frac{c(u,t) + \alpha}{\sum_{t'} c(u,t') + \alpha K}.
$$

The domain is the training alphabet plus `END`.

The full string probability is

$$
P(x) = \prod_{j=1}^{n+1} P(t_j \mid u_j).
$$

### Sampling

Sampling starts at `START`, repeatedly draws the next token from the
context-conditioned distribution, appends characters, and stops at `END` (or
max length).

## Hybrid model

`HybridModel` combines a PFA and a VOMM:

$$
P_{\mathrm{hybrid}}(x) = \lambda P_{\mathrm{regex}}(x) + (1-\lambda) P_{\mathrm{vomm}}(x),
\qquad \lambda \in [0,1].
$$

```mermaid
flowchart LR
    X["Input string x"] --> R["PFA / regex model\nP_regex(x)"]
    X --> V["VOMM fallback\nP_vomm(x)"]
    R --> M["Mixture"]
    V --> M
    M --> Y["P_hybrid(x)"]
```

### Why this works

- If $x$ matches the regex, the regex term usually dominates.
- If $x$ does not match, $P_{\mathrm{regex}}(x)=0$ but $P_{\mathrm{vomm}}(x)$ can
  still be positive.
- The mixture gives a soft boundary instead of a hard reject.

In log-space:

$$
\log P_{\mathrm{hybrid}}(x) = \operatorname{logaddexp}(\log \lambda + \log P_{\mathrm{regex}}(x),\; \log(1-\lambda) + \log P_{\mathrm{vomm}}(x)).
$$

## Tuning $\lambda$

`fit_hybrid` uses a default $\lambda$ (0.8). You can tune it on held-out
examples:

```rust
use probre::fit_hybrid;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = fit_hybrid("[A-Z]{2}-[0-9]{3}", &["AB-123", "CD-456"])?;
    let best = model.tune_lambda(&["EF-789", "GH-012"]);
    println!("best lambda = {best}");
    Ok(())
}
```

`tune_lambda` selects the $\lambda$ that maximizes mean held-out log-probability
over a small grid.

Practical note: use clean held-out data that represents normal strings; do not
tune $\lambda$ on the anomaly labels themselves.

## Sampling

`HybridModel::sample` chooses a component by Bernoulli($\lambda$):

- with probability $\lambda$, sample from PFA
- otherwise sample from VOMM

## API summary

```rust
use probre::{fit_hybrid, Vomm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut vomm = Vomm::new();
    vomm.fit(&["AB-123", "CD-456"]);
    let _lp = vomm.log_prob("AB-129");

    let hybrid = fit_hybrid("[A-Z]{2}-[0-9]{3}", &["AB-123", "CD-456"])?;
    let _p = hybrid.prob("ab-123"); // non-zero (fallback)
    Ok(())
}
```

## When to use it

Use Hybrid when input is messy and you want graceful degradation. Use strict
AST/PFA/Slot when non-matching strings should have probability zero.

See also: [Backend selection](08-backends.md), [Evaluation](17-evaluation.md).

## Sources

- Variable-order Markov / backoff context models: Cleary & Witten (1984, PPM);
  Ron, Singer, & Tishby (1996); Begleiter, El-Yaniv, & Yona (2004).
- Additive smoothing: Laplace (1814); Manning & Schütze (1999).
- Mixture modeling uses standard probability identities; see
  [References](15-references.md).

