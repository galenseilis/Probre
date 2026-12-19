# 5. Probabilities, gently

No formulas until the end. This chapter explains what Probre's numbers mean
using everyday reasoning.

## Probability as "how surprised should I be?"

A probability is a number between 0 and 1:

- **1** means "certain".
- **0** means "impossible".
- **0.5** means "a coin flip".
- **0.001** means "very surprising".

Probre assigns a probability to each string. A high score means the string
looks like the examples you trained on. A low score means it's unusual.

If you have 10 example strings and 3 are `cat`, the raw frequency is:

```text
3 / 10 = 0.3
```

Probre adjusts this slightly with smoothing (explained below), so the reported
probability will be close to 0.3 but not exactly equal. That's the whole idea:
count what you saw, then soften the counts. The rest is bookkeeping for more
complicated templates.

## Multiplying choices

Suppose a code has two parts:

```text
tier:  PRD (80%) or DEV (20%)
region: US (50%) or EU (50%)
```

If the choices are independent, the probability of `PRD-US` is:

```text
0.8 × 0.5 = 0.4
```

This is why Probre talks about *choice points*: every alternation, repeat
count, and character-class position is a little dice roll. The probability of
a full string is the product of all the dice rolls along its path.

## Why nothing is ever exactly zero (smoothing)

If you train on `cat`, `cat`, `cat` and never see `dog`, a naive model would say
`P(dog) = 0`. But maybe `dog` is possible and you just didn't observe it.

Probre uses **additive smoothing** (also called Laplace smoothing): pretend you
saw every option a small number of extra times. With smoothing strength
`alpha = 1`:

```text
P(cat) = (3 + 1) / (3 + 2) = 4/5 = 0.8
P(dog) = (0 + 1) / (3 + 2) = 1/5 = 0.2
```

The `+1` in the numerator is the pretend observation; the `+2` in the
denominator is one extra for each of the two options. Nothing is impossible,
and common things stay common.

This is why `ZZ-00` in the earlier tutorial got a small non-zero score even
though `Z` and `0` were never seen in those positions.

## Why we use log-probability

Multiplying many small probabilities creates very tiny numbers that computers
handle poorly. Taking the natural logarithm turns multiplication into addition:

```text
log(0.8 × 0.5) = log(0.8) + log(0.5) = -0.223 + (-0.693) = -0.916
```

Rules of thumb:

| Probability | log-probability |
|-------------|-----------------|
| 1 | 0 |
| 0.5 | -0.69 |
| 0.1 | -2.30 |
| 0.01 | -4.61 |
| 0 | -∞ (negative infinity) |

So:

- **Higher log-probability is better** (closer to zero).
- `-inf` means "impossible under this template".
- A difference of about 2.3 in log-probability means roughly 10× more likely.

Probre gives you both `prob()` and `log_prob()`. Use `prob()` when talking to
humans, `log_prob()` when comparing or thresholding.

## Thresholding for anomaly detection

A practical workflow:

1. Score a set of known-good strings.
2. Look at the distribution of their log-probabilities.
3. Pick a cutoff below most of them (e.g. the 1st percentile).
4. Flag new strings below that cutoff as anomalies.

The [anomaly detection tutorial](06-tutorial-anomaly-detection.md) walks
through this.

## When a string has multiple parses

A string like `aaa` under the template `(a|aa)+` can be generated in several
ways. Probre's scoring adds up the probabilities of all the ways, so the final
probability is

```text
P(string) = sum over paths of P(path)
```

This is why the PFA backend can give a higher score than a single-path method.
With a fixed, unambiguous template this subtlety disappears.

## The optional math

<details>
<summary>Click to see the formal notation</summary>

Let `T` be a template and `x` a string. A derivation `d` is a sequence of
choices that generates `x`. Each choice point `i` has a categorical
distribution `p_i`; let `p_i(d)` be the probability assigned to the choice
made by derivation `d`.

The probability of one derivation is:

```
P(d) = Π_i p_i(d)
```

The probability of the string is the sum over all derivations:

```
P(x) = Σ_{d : d generates x} P(d)
```

Parameters are estimated by maximizing the likelihood of the training data.
The AST backend uses the single most likely derivation per string (hard
counting). The PFA backend uses the forward-backward algorithm (soft expected
counts, Baum-Welch / EM). Additive smoothing with strength `alpha` gives

```
p_i(k) = (count_i(k) + alpha) / (Σ_j count_i(j) + alpha * K_i)
```

where `K_i` is the number of possible choices at point `i`.

</details>

## Next steps

- [Tutorial: anomaly detection](06-tutorial-anomaly-detection.md)
- [Mathematical appendix](15-math-appendix.md) (deeper)
