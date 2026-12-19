# 19. Visual guide: models, regexes, and data

This chapter gives a picture of how Probre works. It is meant to build
intuition before (or alongside) the code and math.

## The big picture (input → output)

```mermaid
flowchart LR
    A[Example strings\ntraining data] --> B[Regex template\nuser-provided or induced]
    B --> C[Parser]
    C --> D[Regex AST\ntemplate structure]
    D --> E{Choose backend}
    E --> F[AST model]
    E --> G[PFA model]
    E --> H[Slot model]
    E --> I[VOMM]
    F --> J[Fit learned parameters]
    G --> J
    H --> J
    I --> J
    J --> K[Outputs\nlog_prob / prob\nsample / explain\nextract_fields / derivations]
    L[New string to score] --> K
```

**Inputs**

- A **regex template** (the shape).
- **Training strings** (examples of what normal looks like).
- Optional **new strings** to score, explain, or parse.

**Outputs**

- `prob` / `log_prob`: how likely a string is.
- `sample`: generate a new synthetic string.
- `explain`: which choices were made and their probabilities.
- `extract_fields`: named-group values.
- `derivations`: all parse paths (AST backend).

## Regex as a template (AST)

The regex is not just a matcher. Probre parses it into an AST (abstract syntax
tree). Every node becomes a place where structure or probability lives.

Example template:

```text
(?P<prefix>[A-Z]{2})-(?P<num>[0-9]{3})
```

```mermaid
flowchart TD
    R[Seq] --> G1[Group prefix]
    G1 --> REP1[Repeat exactly 2]
    REP1 --> C1[Class A-Z]
    R --> LIT[Literal '-']
    R --> G2[Group num]
    G2 --> REP2[Repeat exactly 3]
    REP2 --> C2[Class 0-9]
```

How to read this:

- **Seq** means "then": prefix, then dash, then number.
- **Repeat** means "do this N times".
- **Class** means "pick one allowed character".
- **Group** gives a name to a sub-piece so it can be extracted later.

## What the AST model learns

The AST backend learns a probability distribution over the choices in that tree.

```mermaid
flowchart TD
    subgraph Template
        A["Alt: cat or dog"] --> B["Branch 0: cat"]
        A --> C["Branch 1: dog"]
    end
    subgraph Learned parameters
        P["alternation weights\nP(cat)=0.67, P(dog)=0.33"]
    end
    subgraph Data
        D["training: cat, cat, dog"]
    end
    D --> P
    P --> A
```

For richer templates, different nodes learn different kinds of parameters:

| Regex piece | Model choice | Example learned parameter |
|-------------|--------------|---------------------------|
| `cat\|dog` | alternation weights | `P(cat)=0.67` |
| `[A-Z]` | class character probabilities | `P(A)=0.08, ...` |
| `a{2,4}` | repeat-count distribution | `P(2)=0.1, P(3)=0.7, P(4)=0.2` |
| literal `-` | fixed (probability 1) | no parameter |

## Input/output example (AST)

```mermaid
flowchart LR
    P["Pattern\n(cat|dog)"] --> M[fit]
    E["Examples\ncat, cat, dog"] --> M
    M --> Model[Trained model]
    Q["Query\ncat"] --> S1[score]
    Q2["Query\ndog"] --> S1
    Q3["Query\nbird"] --> S1
    Model --> S1
    S1 --> O1["cat  -> 0.5714"]
    S1 --> O2["dog  -> 0.4286"]
    S1 --> O3["bird -> 0.0 (no match)"]
    Model --> Samp[sample]
    Samp --> O4["cat / dog / cat ..."]
```

## PFA model (automaton view)

The PFA backend compiles the same template into a small automaton. Scoring uses
the forward algorithm (sum over all valid paths). Viterbi finds the single best
path.

```mermaid
flowchart LR
    S((start)) -->|A-Z: p1| Q1((q1))
    Q1 -->|A-Z: p2| Q2((q2))
    Q2 -->|'-': 1.0| Q3((q3))
    Q3 -->|0-9: p3| Q4((q4))
    Q4 -->|0-9: p4| Q5((q5))
    Q5 -->|0-9: p5| A((accept))
```

This corresponds to `[A-Z]{2}-[0-9]{3}` (simplified: edge labels stand for a
class; actual PFA has per-character/epsilon transitions).

```mermaid
flowchart TD
    In[Input string: AB-123] --> F[Forward algorithm]
    F --> Sum[Sum probabilities of all accepting paths]
    Sum --> Out["P(AB-123)"]
    In --> V[Viterbi]
    V --> Best[Keep only best path]
    Best --> Out2["viterbi_prob(AB-123)"]
```

## Slot model (named fields)

The slot model is for named-group templates. It treats each named field as an
independent slot with its own categorical distribution.

```mermaid
flowchart TD
    T["Template: kind-region-id"] --> P["Parse named groups"]
    P --> K["kind slot"]
    P --> R["region slot"]
    P --> I["id slot"]
    D["Training rows"] --> K
    D --> R
    D --> I
    K --> DK["P(PRD)=0.80\nP(DEV)=0.20"]
    R --> DR["P(US)=0.75\nP(EU)=0.25"]
    I --> DI["P(0001)=...\nP(0042)=..."]
    DK --> Score["P(x) = P(kind) * P(region) * P(id)"]
    DR --> Score
    DI --> Score
```

```mermaid
flowchart LR
    X["Input: PRD-US-0042"] --> Ex[extract_fields]
    Ex --> F["kind=PRD\nregion=US\nid=0042"]
    F --> S[score each slot]
    S --> O["field logP values\n+ rarity explanation"]
```

## Hybrid model (strict + soft fallback)

The hybrid model mixes a strict regex model with a character VOMM fallback. This
is useful when near-misses should get non-zero probability.

```mermaid
flowchart LR
    X["Input string"] --> R["Regex/PFA branch\nP_regex(x)"]
    X --> V["VOMM branch\nP_vomm(x)"]
    R --> Mix["P(x) = lambda * P_regex(x) + (1-lambda) * P_vomm(x)"]
    V --> Mix
    Mix --> O["Final score"]
```

```mermaid
flowchart TD
    subgraph Strict
        A["AB-12"] --> A1["high"]
        B["ab-12"] --> B1["0.0 (no match)"]
    end
    subgraph Hybrid
        A2["AB-12"] --> A3["high (regex dominates)"]
        B2["ab-12"] --> B3["low but non-zero (VOMM fallback)"]
    end
```

## Derivations (ambiguous parses)

Some templates can generate the same string in more than one way.

```mermaid
flowchart TD
    S["String: aaa\nTemplate: (a or aa) repeated"] --> D1["Derivation 1: a + a + a"]
    S --> D2["Derivation 2: aa + a"]
    S --> D3["Derivation 3: a + aa"]
    D1 --> Sum["P(aaa) = P(d1) + P(d2) + P(d3)"]
    D2 --> Sum
    D3 --> Sum
    D1 --> Best["best_derivation = argmax P(di)"]
    D2 --> Best
    D3 --> Best
```

## How to choose a view

```mermaid
flowchart TD
    Q{"What do you need?"} -->|"Score / sample / explain"| AST["AST backend"]
    Q -->|"Ambiguous regex, EM training"| PFA["PFA backend"]
    Q -->|"Named fields with per-field rarity"| Slot["Slot backend"]
    Q -->|"Near-misses should not be 0"| Hyb["Hybrid / VOMM"]
    Q -->|"Inspect parse choices"| Deriv["derivations / viterbi"]
```

## Next steps

- [What is Probre?](01-what-is-probre.md)
- [Backend selection](08-backends.md)
- [Derivations](18-derivations.md)
- [Mathematical appendix](15-math-appendix.md)
