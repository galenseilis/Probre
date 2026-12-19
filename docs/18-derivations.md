# 18. Derivations (all the ways a string can match)

This is an advanced chapter. You don't need it for basic use, but it explains one
of the most interesting parts of Pregex and gives you access to the internal
decisions behind a score.

## What is a derivation?

A **derivation** is one complete path through a template that generates a
string. Think of it as a particular reading of the string.

For a simple template like `[A-Z]{2}-[0-9]{3}` there is exactly one derivation:
pick character 1, character 2, a literal dash, then three digits.

For an ambiguous template there can be several. Consider:

```text
template: (a|aa)+
string:   aaa
```

The string can be generated as:

1. `a` + `a` + `a` — three repetitions, each taking the first branch
2. `aa` + `a` — two repetitions, taking the second branch then the first
3. `a` + `aa` — two repetitions, taking the first branch then the second

Each of these is a distinct derivation.

## Why derivations matter

Pregex's probability for a string is the **sum** of the probabilities of all its
derivations. A string with three plausible readings can be three times more
likely than one with a single equally-plausible reading. This is why the
[backend guide](08-backends.md) recommends PFA for highly ambiguous templates.

Fitting and explanation use the *best* (most probable) derivation to keep things
fast and readable. Scoring sums all of them.

## The public API

The AST backend exposes three methods:

| Method | Returns |
|--------|---------|
| `derivations(&str)` | `Vec<Derivation>` — all derivations, best first |
| `best_derivation(&str)` | `Option<Derivation>` — the most probable one |
| `derivation_count(&str)` | `usize` — how many there are |

A `Derivation` has:

- `log_prob: f64` — log-probability of this derivation alone
- `prob: f64` — the same as a normal probability
- `events: Vec<DerivationEvent>` — the choices that make up the path

Each `DerivationEvent` has a `node_id` (the AST node index, in preorder) and a
`kind`:

| Kind | Meaning |
|------|---------|
| `Alt(i)` | Chose alternative `i` of an alternation |
| `Repeat(n)` | Repeats a sub-expression `n` times |
| `Char(c)` | Emitted character `c` from a class or wildcard |
| `GroupStart(name, pos)` | Entered a named group at character position `pos` |
| `GroupEnd(name, pos)` | Left a named group at character position `pos` |

The group markers carry no probability mass; they are there so you can see
which characters belong to a named field. The events are a **flattened trace**
rather than a nested tree, but the `node_id` values identify the AST node that
produced each choice, so you can reconstruct the structure if you need it.

## Example: enumerate the parses

```rust
use pregex::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("(a|aa)+", &["aaa", "aa", "a"])?;

    let derivations = model.derivations("aaa");
    println!("number of derivations: {}", derivations.len());

    for (i, d) in derivations.iter().enumerate() {
        println!("derivation {i}: P={:.4}, events={}", d.prob, d.events.len());
        for event in &d.events {
            println!("   node {}: {:?}", event.node_id, event.kind);
        }
    }

    // The sum of derivation probabilities equals the model's score,
    // up to floating-point rounding.
    let total: f64 = derivations.iter().map(|d| d.prob).sum();
    assert!((total - model.prob("aaa")).abs() < 1e-12);
    Ok(())
}
```

Run the full demonstration with:

```bash
cargo run --example derivations
```

## Example: inspect a named field's span

```rust
use pregex::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})", &["AB-123"])?;
    let d = model.best_derivation("AB-123").unwrap();

    for event in &d.events {
        println!("{:?}", event.kind);
    }
    Ok(())
}
```

If you only need the extracted values, `extract_fields()` is simpler — see
[Tutorial: structured data](07-tutorial-structured-data.md).

## Derivations in the PFA backend

The PFA backend exposes the related idea through `viterbi()`:

```rust
use pregex::fit_pfa;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit_pfa("(a|aa)+", &["aaa", "aa", "a"])?;
    let (logp, edge_indices) = model.viterbi("aaa").unwrap();
    println!("best path logP = {logp}, using {} edges", edge_indices.len());
    println!("best path prob = {}", model.viterbi_prob("aaa"));
    Ok(())
}
```

`viterbi_prob(x)` is always less than or equal to `prob(x)`; they are equal when
there is only one derivation. `edge_weight(i)` returns the learned weight of an
edge so you can inspect the returned indices.

## When to use this API

- **Debugging**: see exactly which branch or repeat count Pregex chose.
- **Understanding ambiguity**: count derivations to find templates where the
  AST backend's hard-counting fit might be biased.
- **Auditing**: show the evidence behind a probability in a regulated setting.
- **Advanced features**: build your own explanation or rule-extraction layer.

If you simply want a human-readable breakdown, use `explain()` instead — it
presents the best derivation in a friendlier format.

## Next steps

- [Backend selection](08-backends.md)
- [Mathematical appendix](15-math-appendix.md)
- [API reference](11-api-reference.md)
