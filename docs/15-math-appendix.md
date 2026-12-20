# 15. Mathematical appendix

This chapter is optional. It gives the precise mathematics behind Probre for
readers who want it. If the notation is unfamiliar, read
[Probabilities, gently](05-probabilities-explained.md) first, or skip this
chapter entirely.

## Notation

- $x$ — a string, viewed as a sequence of characters $c_1, \ldots, c_n$.
- $T$ — a regex template.
- $d$ — a derivation: a complete sequence of choices that generates $x$ from $T$.
- $D(x)$ — the set of all derivations generating $x$.
- $\theta$ — all learned parameters.
- $p_i(k; \theta)$ — probability assigned by parameter group $i$ to choice $k$.

## Generative view

A template plus parameters defines a generative process: start at the root of
the AST and repeatedly make random choices until a string is produced.

For a fixed derivation $d$, let $k_i(d)$ be the choice made at parameter group
$i$. The probability of the derivation is

$$
P(d \mid \theta) = \prod_{i \in \mathrm{choices}(d)} p_i\!\left(k_i(d); \theta\right). \tag{1}
$$

Fixed structure (literals, concatenation) contributes factor $1$.

## Scoring

The probability of a string sums over all derivations:

$$
P(x \mid \theta) = \sum_{d \in D(x)} P(d \mid \theta). \tag{2}
$$

If $D(x)$ is empty, $P(x \mid \theta)=0$ (the model assigns no mass to $x$).

Computing (2) directly can be expensive when there are many derivations. Probre
uses two strategies:

- **AST backend**: enumerates derivations for a string and sums their
  probabilities.
- **PFA backend**: compiles the template into an acyclic $\varepsilon$-automaton
  and runs the forward algorithm, marginalizing over paths in polynomial time.

### Forward algorithm (PFA)

Let $\alpha_t(q)$ be the total probability of all paths that consume the first
$t$ characters and end in automaton state $q$ (after $\varepsilon$-closure).
Initialize $\alpha_0(\mathrm{start}) = 1$. For each character $c_{t+1}$:

$$
\alpha_{t+1}(q') = \sum_{q} \sum_{e:\, q \xrightarrow{c_{t+1}} q'} \alpha_t(q)\, w(e). \tag{3}
$$

After $\varepsilon$-closure the answer is $\alpha_n(\mathrm{accept})$. The
implementation works in log-space for numerical stability.

### Viterbi

Replace the sum in (3) with a maximum, tracking back-pointers:

$$
\delta_{t+1}(q') = \max_{q,e:\, q \xrightarrow{c_{t+1}} q'} \delta_t(q)\, w(e). \tag{4}
$$

$\delta_n(\mathrm{accept})$ is the probability of the best single derivation.

This gives $\mathrm{viterbi\_prob}(x) \le P(x)$, with equality when $|D(x)| = 1$.

## Learning

Given training strings $x_1, \ldots, x_m$, maximum likelihood seeks

$$
\theta^* = \arg\max_{\theta} \prod_{j=1}^{m} P(x_j \mid \theta). \tag{5}
$$

### Hard counting (AST backend)

For each string, pick the most probable derivation $d_j$ under the current
parameters. Count chosen choices:

$$
c_i(k) = \sum_{j=1}^{m} \mathbf{1}\!\left[k_i(d_j) = k\right]. \tag{6}
$$

Then normalize with additive smoothing:

$$
p_i(k) = \frac{c_i(k) + \alpha}{\sum_{k'} c_i(k') + \alpha K_i}. \tag{7}
$$

$K_i$ is the number of choices in group $i$. This is maximum a posteriori
estimation with a symmetric Dirichlet prior of concentration $\alpha$.

### Soft EM (PFA backend)

The forward-backward algorithm computes, for each training string and each edge,
the expected number of times that edge is used under the current model:

$$
\gamma_e = \sum_{d \in D(x)} P(d \mid x, \theta)\, \mathbf{1}[e \in d], \tag{8}
$$

where

$$
P(d \mid x, \theta) = \frac{P(d \mid \theta)}{P(x \mid \theta)}. \tag{9}
$$

The E-step accumulates $\gamma_e$ for each parameter group; the M-step applies
the same normalization as (7). Iterating gives the Baum-Welch algorithm.

### Hard EM (Viterbi training)

Replace the expectation in (8) with the indicator of the single best path.
This is faster, but can converge to worse local optima.

## Hybrid mixture

$$
P_{\mathrm{hybrid}}(x) = \lambda\, P_{\mathrm{pfa}}(x) + (1-\lambda)\, P_{\mathrm{vomm}}(x). \tag{10}
$$

Assuming both components define valid distributions over the same outcome space,
the mixture is also a valid distribution. In log-space we compute

$$
\log P_{\mathrm{hybrid}}(x) = \operatorname{logaddexp}\!\left(\log \lambda + \log P_{\mathrm{pfa}}(x),\; \log(1-\lambda) + \log P_{\mathrm{vomm}}(x)\right). \tag{11}
$$

### VOMM

The VOMM models the token sequence $\langle \mathrm{START}, c_1, \ldots, c_n, \mathrm{END} \rangle$.
For context $u$ (the last $m$ tokens), the next-token distribution is

$$
P(t \mid u) = \frac{\mathrm{count}(u,t) + \alpha}{\sum_{t'} \mathrm{count}(u,t') + \alpha K}, \tag{12}
$$

with backoff: choose the longest $u$ whose total count exceeds
`min_context_count`; if none qualifies, use the empty context.

## Why smoothing is Bayesian

Equation (7) is the posterior mean of a categorical parameter under a
$\mathrm{Dirichlet}(\alpha, \ldots, \alpha)$ prior:

$$
\mathbb{E}[p_i(k) \mid \mathrm{counts}] = \frac{c_i(k) + \alpha}{N_i + \alpha K_i}. \tag{13}
$$

With a strong uniform prior (large $\alpha$), choices move toward uniform; with
$\alpha = 0$ you get raw frequencies and may assign zero probability to unseen
choices.

## Complexity

Let $L$ be string length, $S$ automaton states, $E$ edges, and $M$ training
strings.

| Operation | AST | PFA |
|-----------|-----|-----|
| Score one string | $O(\#\mathrm{derivations} \times L)$ | $O(L \cdot E)$ |
| Fit one string | $O(\#\mathrm{derivations} \times L)$ | $O(L \cdot E)$ per EM iteration |
| Sample | $O(L)$ | $O(L)$ |

The AST derivation count depends on template ambiguity; for unambiguous
templates it is $1$. The PFA cost is predictable and bounded by $E$, which grows
with the repeat cap.

## Limitations of the model

- Parameters at distinct AST node ids are independent; dependencies between
  fields are only captured implicitly through shared structure.
- Unbounded repeats are truncated, so the model's support is a finite subset of
  the regex language.
- AM/EM training can find local optima; multiple random restarts are not
  implemented.
- The VOMM alphabet is learned from training data; characters never seen have
  only smoothing mass.

## Further reading

- Durbin et al., *Biological Sequence Analysis* — forward-backward and Viterbi.
- Jurafsky & Martin, *Speech and Language Processing* — n-gram models and EM.
- Manning & Schütze, *Foundations of Statistical Natural Language Processing*.
