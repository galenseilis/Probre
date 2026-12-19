# 15. Mathematical appendix

This chapter is optional. It gives the precise mathematics behind Probre for
readers who want it. If the notation is unfamiliar, read
[Probabilities, gently](05-probabilities-explained.md) first, or skip this
chapter entirely.

## Notation

- `x` — a string, viewed as a sequence of characters `c₁ … cₙ`.
- `T` — a regex template.
- `d` — a derivation: a complete sequence of choices that generates `x` from `T`.
- `D(x)` — the set of all derivations generating `x`.
- `θ` — all learned parameters.
- `p_i(k; θ)` — probability assigned by parameter group `i` to choice `k`.

## Generative view

A template plus parameters defines a generative process: start at the root of
the AST and repeatedly make random choices until a string is produced.

For a fixed derivation `d`, let `k_i(d)` be the choice made at parameter group
`i`. The probability of the derivation is

```
P(d | θ) = ∏_{i ∈ choices(d)} p_i(k_i(d); θ)          (1)
```

Fixed structure (literals, concatenation) contributes probability 1.

## Scoring

The probability of a string sums over all derivations:

```
P(x | θ) = Σ_{d ∈ D(x)} P(d | θ)                       (2)
```

If `D(x)` is empty, `P(x) = 0`.

Computing (2) directly is exponential in the number of choice points. Probre
uses dynamic programming:

- **AST backend**: enumerates derivations for a string (fine for typical
  templates), summing their probabilities.
- **PFA backend**: compiles the template into an acyclic ε-automaton and runs
  the forward algorithm, which marginalizes over paths in polynomial time.

### Forward algorithm (PFA)

Let `α_t(q)` be the total probability of all paths that consume the first `t`
characters and end in automaton state `q` (after ε-closure). Initialize
`α₀(start) = 1`. For each character `c_{t+1}`:

```
α_{t+1}(q') = Σ_{q} Σ_{e: q→q', label(e)=c_{t+1}} α_t(q) · w(e)    (3)
```

After ε-closure the answer is `α_n(accept)`. Implementation actually works in
log-space for numerical stability.

### Viterbi

Replace the sum in (3) with a maximum, tracking back-pointers:

```
δ_{t+1}(q') = max_{q,e} δ_t(q) · w(e)                  (4)
```

`δ_n(accept)` is the probability of the best single derivation.

`viterbi_prob(x) ≤ prob(x)`, with equality when `D(x)` has one element.

## Learning

Given training strings `x₁ … xₘ`, maximum likelihood seeks

```
θ* = argmax_θ ∏_{j=1..m} P(x_j | θ)                    (5)
```

### Hard counting (AST backend)

For each string, pick the most probable derivation `d_j` under the current
parameters. Count chosen choices:

```
c_i(k) = Σ_{j} 1[ k_i(d_j) = k ]                       (6)
```

Then normalize with additive smoothing:

```
p_i(k) = (c_i(k) + α) / ( Σ_{k'} c_i(k') + α K_i )     (7)
```

`K_i` is the number of choices in group `i`. This is maximum a posteriori
estimation with a symmetric Dirichlet prior of concentration `α`.

### Soft EM (PFA backend)

The forward-backward algorithm computes, for each training string and each
edge, the expected number of times that edge is used under the current model:

```
γ_e = Σ_{d ∈ D(x)} P(d | x, θ) · 1[e ∈ d]             (8)
```

where

```
P(d | x, θ) = P(d | θ) / P(x | θ)                     (9)
```

The E-step accumulates `γ_e` for each parameter group; the M-step applies the
same normalization as (7). Iterating gives the Baum-Welch algorithm, which
monotonically increases the training likelihood until convergence.

### Hard EM (Viterbi training)

Replace the expectation in (8) with the indicator of the single best path.
Faster, but can converge to worse local optima.

## Hybrid mixture

```
P_hybrid(x) = λ · P_pfa(x) + (1 − λ) · P_vomm(x)       (10)
```

Because this is a sum of probabilities, it is itself a valid probability
distribution over strings (assuming the VOMM is normalized over a finite
alphabet plus END). In log-space we compute

```
log P_hybrid = logaddexp( log λ + log P_pfa,
                         log(1−λ) + log P_vomm )       (11)
```

### VOMM

The VOMM models the token sequence `START c₁ … cₙ END`. For context
`u` (the last `m` tokens), the next-token distribution is

```
P(t | u) = (count(u,t) + α) / ( Σ_{t'} count(u,t') + α K )   (12)
```

with backoff: choose the longest `u` whose total count exceeds
`min_context_count`; if none qualifies, use the empty context.

## Why smoothing is Bayesian

Equation (7) is the posterior mean of a categorical parameter under a
`Dirichlet(α, …, α)` prior:

```
E[p_i(k) | counts] = (c_i(k) + α) / (N_i + α K_i)      (13)
```

With uniform prior (`α → ∞`) all choices become equally likely; with no prior
(`α = 0`) you get raw frequencies and possible zeros.

## Complexity

Let `L` be string length, `S` automaton states, `E` edges, `M` training strings.

| Operation | AST | PFA |
|-----------|-----|-----|
| Score one string | O(#derivations × L) | O(L · E) |
| Fit one string | O(#derivations × L) | O(L · E) per EM iteration |
| Sample | O(L) | O(L) |

The AST derivation count depends on template ambiguity; for unambiguous
templates it is 1. The PFA cost is predictable and bounded by `E`, which grows
with the repeat cap.

## Limitations of the model

- Parameters at distinct AST node ids are independent; dependencies between
  fields are only captured implicitly through shared structure.
- Unbounded repeats are truncated, so the model's support is technically a
  finite subset of the regex language.
- AM/EM training can find local optima; multiple random restarts are not
  implemented.
- The VOMM alphabet is learned from training data; characters never seen have
  only smoothing mass.

## Further reading

- Durbin et al., *Biological Sequence Analysis* — forward-backward and Viterbi.
- Jurafsky & Martin, *Speech and Language Processing* — n-gram models and EM.
- Manning & Schütze, *Foundations of Statistical Natural Language Processing*.
