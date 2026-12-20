# 21. PFA model (`Pfa`)

This chapter explains the probabilistic finite automaton backend: compilation,
parameters, forward scoring, Viterbi, and Baum-Welch / Viterbi training.

## What the model is

A `Pfa` is a compiled automaton for a regex template. Unlike the AST backend,
which works directly on the tree, the PFA backend turns the template into
states and edges and uses dynamic programming over paths.

```mermaid
flowchart LR
    R["Regex pattern"] --> C["Compiler"]
    C --> G["Automaton graph\nstates + edges"]
    G --> P["Parameterized edge weights"]
    D["Training strings"] --> EM["Forward-backward / Viterbi training"]
    EM --> P
    P --> S["score / sample / viz"]
```

## Compilation

The compiler builds a finite-state graph with:

- a `start` state
- an `accept` state
- edges with optional emission (`Some(char)` or epsilon `None`)
- optional parameter references `(group_index, key_index)`

Compilation is structural:

| Regex construct | PFA shape |
|---|---|
| literal `"ab"` | chain of char-emitting edges |
| char class / `.` | edges from start-like state to end-like state, one per allowed char, parameterized by `Char` group |
| sequence | concatenate fragments with epsilon glue |
| alternation | epsilon branch edges (parameterized by `Alt` group) + epsilon joins |
| repeat `{m,n}` / `*` / `+` / `?` | expanded count choices with `Repeat` parameter group |
| group | compiled as child |

Unbounded repeats are capped by `unbounded_cap` (default 32).

## Parameters

Parameters are grouped by `ParamSpec`:

- `Alt(node_id)` with keys `Index(i)`
- `Repeat(node_id)` with keys `Count(n)`
- `Char(node_id)` with keys `Char(c)`

Each group stores a categorical weight vector that sums to 1.

Example (conceptually):

```text
Alt(3):  alt[0]=0.60, alt[1]=0.40
Char(7): 'A'=0.08, 'B'=0.12, ...
Repeat(2): count[2]=0.9, count[3]=0.1
```

You can inspect learned groups with `param_summary()` or `probre viz --format chart --model pfa`.

## Scoring (forward algorithm)

For a string $x = c_1\ldots c_n$, define $\alpha_t(q)$ as the total probability
mass of paths that have consumed $c_1\ldots c_t$ and are in state $q$.

The implementation computes this in log-space:

- initialize at start state
- apply epsilon closure
- for each observed character, transition along matching char edges
- after final epsilon closure, read accept-state mass

The result is

$$
P(x \mid \theta) = \sum_{\pi \in \Pi(x)} P(\pi \mid \theta),
$$

where $\Pi(x)$ are accepting paths labeled by $x$.

`log_prob(x)` returns $-\infty$ when no accepting path exists.

## Viterbi (best path)

`viterbi(x)` computes the single highest-probability accepting path:

$$
\pi^*(x) = \arg\max_{\pi \in \Pi(x)} P(\pi \mid \theta).
$$

It returns `(log_prob, edge_indices)`.

- `viterbi_prob(x)` returns $\exp(\log P(\pi^*(x)))$ (or 0).
- For unambiguous strings, Viterbi and forward probability agree.
- In general, $\mathrm{viterbi\_prob}(x) \le P(x)$.

## Training

### Soft EM (`fit` / Baum-Welch)

`fit` runs forward-backward EM:

1. **E-step:** for each training string, compute forward and backward masses and
   accumulate expected edge/parameter usage.
2. **M-step:** normalize each parameter group with additive smoothing:

$$
p_g(k) = \frac{\mathbb{E}[c_g(k)] + \alpha}{\sum_{k'} \mathbb{E}[c_g(k')] + \alpha K_g}.
$$

3. Repeat for `em_iterations`.

This optimizes the marginal likelihood of strings (summing over all derivations).

### Hard EM (`fit_viterbi`)

`fit_viterbi` uses only the best path per string:

1. find Viterbi path for each matched string
2. count parameter uses on that path
3. normalize with smoothing
4. repeat

This is faster and sometimes sharper, but can lock into local optima.

## Sampling

`sample(rng)` performs a random walk from `start`:

- at each state, choose an outgoing edge by edge weight
- emit its character if it is a char edge
- stop when `accept` is reached

Because transitions are parameterized, sampled strings follow the learned
distribution.

## Visualization

Use `viz` to inspect structure and learned weights:

```bash
# Structure + learned edge probabilities
cargo run -- viz --pattern '(cat|dog)' --examples examples/data/animals.txt --model pfa --format dot

# Mermaid form
cargo run -- viz --pattern '(cat|dog)' --model pfa --format mermaid

# Learned parameter chart
cargo run -- viz --pattern '(cat|dog)' --examples examples/data/animals.txt --model pfa --format chart
```

In DOT output:

- `ε / p` means epsilon transition with probability $p$.
- `'c' / p` means emit character `c` with probability $p$.
- Some epsilon edges are structural ($p=1$), others carry learned choices.

## API summary

```rust
use probre::fit_pfa;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit_pfa("(cat|dog)", &["cat", "cat", "dog"])?;
    let _lp = model.log_prob("cat");
    let (_v_lp, _path) = model.viterbi("cat").unwrap();
    let _params = model.param_summary();
    Ok(())
}
```

Useful methods: `new`/`with_config`, `fit`, `fit_viterbi`, `log_prob`, `prob`,
`viterbi`, `viterbi_prob`, `sample`, `param_summary`, `state_count`,
`edge_count`, `edge_weight`, `to_dot`, `to_mermaid`, `to_json`/`from_json`.

## When to use it

Use PFA when you need exact path-marginal scoring, soft EM, or Viterbi path
analysis. For simple named-field extraction workflows, [Slot](22-slot-model.md)
may be more direct.

## Sources

- Viterbi decoding: Viterbi (1967); tutorial treatment in Rabiner (1989).
- Forward-backward / Baum-Welch: Baum et al. (1970); Rabiner (1989); Durbin
  et al. (1998).
- EM: Dempster, Laird, & Rubin (1977).
- Regex-to-automaton construction lineage (general): Thompson (1968). Probre's
  compiler is a direct implementation for the supported regex subset.

See [References](15-references.md) for full citations.

