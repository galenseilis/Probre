# 5. Probabilities, gently

This chapter explains what Probre's numbers mean. It introduces notation as it
goes, so you do not need prior probability background.

## What a probability is

A **probability** assigns a number to an event. We write the probability of an
event $A$ as $P(A)$. Probabilities follow a few rules:

- $0 \le P(A) \le 1$ for any event $A$.
- If $A$ and $B$ cannot both happen, then $P(A \text{ or } B) = P(A) + P(B)$.
- The probabilities of all mutually exclusive outcomes in a model add up to $1$.

In Probre, the events are usually “the model generated string $x$”, so we write
$P(x)$.

Two edge values need care:

- $P(A)=0$ means $A$ is a **null event** under the model (it receives no
  probability mass). It does **not** mean $A$ is logically impossible in every
  mathematical setting.
- $P(A)=1$ means $A$ happens **almost surely** under the model. It does **not**
  mean there is no other imaginable outcome in every mathematical setting.

For the discrete string models used by Probre, you can read $P(x)=0$ as “this
model assigns no mass to $x$.” In a strict regex backend, that happens when $x$
does not match the template at all.

## A small example

If you train on 10 strings and 3 of them are `cat`, the observed frequency is

$$
\frac{3}{10} = 0.3.
$$

Probre adjusts counts slightly with smoothing (below), so the reported
probability may be close to $0.3$ without being exactly $0.3$. The core idea is
simple: estimate choice probabilities from counts, then use those probabilities
to score whole strings.

## Multiplying choices

Suppose a code has two independent parts:

| Part | Value | Probability |
|------|-------|-------------|
| tier | `PRD` | $0.8$ |
| tier | `DEV` | $0.2$ |
| region | `US` | $0.5$ |
| region | `EU` | $0.5$ |

If the choices are independent, the probability of the combined outcome
`PRD-US` is the product

$$
P(\texttt{PRD-US}) = P(\texttt{PRD}) \times P(\texttt{US}) = 0.8 \times 0.5 = 0.4.
$$

This is why Probre talks about *choice points*: alternations, repeat counts, and
character-class positions are modeled choices. The probability of a full string
is the product of the probabilities along the path that generated it.

When there is more than one valid path, Probre sums path probabilities:

$$
P(x) = \sum_{d \in D(x)} P(d),
$$

where $D(x)$ is the set of derivations (parse paths) that produce $x$.

## Why nothing gets zeroed out by one unseen example (smoothing)

If you train on `cat`, `cat`, `cat` and never see `dog`, a raw frequency
estimate would give

$$
\hat{P}(\texttt{dog}) = \frac{0}{3} = 0.
$$

That is often too sharp: an unseen value may still be possible. Probre uses
**additive smoothing** (Laplace smoothing): add a small constant $\alpha$ to each
count before normalizing.

With $\alpha = 1$ and two options:

$$
P(\texttt{cat}) = \frac{3 + 1}{3 + 2} = \frac{4}{5} = 0.8,
\qquad
P(\texttt{dog}) = \frac{0 + 1}{3 + 2} = \frac{1}{5} = 0.2.
$$

The $+1$ in each numerator is the smoothing mass; the $+2$ in the denominator is
one $+1$ for each of the two options. This keeps unseen-but-allowed choices from
being assigned zero probability, while preserving the ordering of observed
frequencies.

## Why we use log-probability

Multiplying many small probabilities produces very small numbers. Taking the
natural logarithm turns products into sums:

$$
\log(ab) = \log(a) + \log(b).
$$

For example,

$$
\log(0.8 \times 0.5) = \log(0.8) + \log(0.5) \approx -0.223 + (-0.693) = -0.916.
$$

Rules of thumb:

| Probability $p$ | $\log(p)$ (natural log) |
|-----------------|-------------------------|
| $1$ | $0$ |
| $0.5$ | $-0.693\ldots$ |
| $0.1$ | $-2.303\ldots$ |
| $0.01$ | $-4.605\ldots$ |
| $0$ | $-\infty$ |

So:

- A larger (closer to $0$) log-probability means more probability mass under the model.
- $\log P(x) = -\infty$ means $P(x)=0$ under that model.
- A log-probability difference of about $\log(10) \approx 2.303$ corresponds to
  a factor of about $10$ in probability.

Probre gives you both `prob()` and `log_prob()`. Use `prob()` when you want a
direct probability value; use `log_prob()` for comparisons, thresholds, and
numerical stability.

## Thresholding for anomaly detection

A practical workflow:

1. Score a set of known-good strings.
2. Look at the distribution of their log-probabilities.
3. Pick a cutoff below most of them (for example, a low percentile).
4. Flag new strings below that cutoff for review.

The [anomaly detection tutorial](06-tutorial-anomaly-detection.md) walks
through this.

## When a string has multiple parses

A string like `aaa` can match the template `(a|aa)+` in several ways. Probre
scores the string by summing over those parses:

$$
P(\texttt{aaa}) = P(d_1) + P(d_2) + P(d_3) + \cdots
$$

where each $d_i$ is one derivation. This is why the PFA backend can differ from
a single-best-path view: `prob()` sums paths, while Viterbi methods report the
best path.

## Next steps

- [Tutorial: anomaly detection](06-tutorial-anomaly-detection.md)
- [Backend selection](08-backends.md)
- [References](15-references.md)

## Sources

- Additive (Laplace) smoothing: Laplace (1814); see also Manning & Schütze (1999).
- Log-probability / numerical stability in probabilistic models: standard practice; see Durbin et al. (1998) and Manning & Schütze (1999).

Full citations: [References](15-references.md).
