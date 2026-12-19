# Probre Roadmap

Probre builds **probabilistic models over strings using regular expressions as templates**.

Pipeline:

```text
example strings
  -> regex inductor (grex / rexpy / user-provided)
  -> regex AST (template structure)
  -> probabilistic model (parameters over template choices)
  -> fit on observed strings
  -> score P(x), sample, explain, detect anomalies
```

The regex defines *which strings are possible* (structure). The probabilistic layer defines *how likely each choice is* (distribution).

## Guiding decisions

- **Rust-first**: library crate + CLI are the primary interfaces. Python can be added later as a wrapper.
- **Bring your own regex**: accept a user-supplied regex; inductor integration is optional/pluggable.
- **Supported regex subset (MVP)**: anchors (`^$`), literals, `.`, character classes (`[A-Z]`, `\d`, `\w`, `\s` and negations), grouping `(...)`, alternation `|`, quantifiers `? * + {m,n}`.
- **Dialect normalization**: normalize common dialect differences from inductor outputs (rexpy/grex) into the supported subset.
- **Probability semantics**: every valid choice gets non-zero probability via smoothing (Laplace/additive). Defaults are uniform over char classes and empirical over branches/counts.
- **Ambiguity**: the AST backend uses max-likelihood/first derivation for fitting; the PFA backend uses forward-backward/soft EM over all derivations.
- **Strict vs soft**: default strict (support = regex language). Soft/mixture models are Track D.

## MVP — complete (Rust)

**Goal:** a working vertical slice for structured-string likelihood scoring.

- [x] Rust library crate + CLI scaffold (`Cargo.toml`, `src/lib.rs`, `src/main.rs`)
- [x] Regex parser for the supported subset -> internal AST (literals, char classes, sequence, alternation, repeat, group)
- [x] Probabilistic AST model (Track C/B hybrid):
  - alternation -> categorical weights
  - quantifier -> empirical/capped count distribution (smoothed)
  - char class -> categorical over allowed chars (learned or uniform prior)
- [x] Fit by parsing matched strings and collecting choice counts (with smoothing)
- [x] Inference API: `fit_strs()`, `log_prob()`, `prob()`, `sample()`, `explain()`
- [x] Bring-your-own-regex adapter (raw regex accepted by library and CLI)
- [x] Examples + docs: basic, structured IDs, anomaly detection

**MVP non-goals:** full PCRE support, context-sensitive features (backrefs/lookaround), large-scale performance.

## Track A — Probabilistic Finite Automaton (PFA)

**Status:** implemented (finite-repeat expansion + Baum-Welch).

- [x] Compile regex AST -> finite automaton structure (epsilon + emission edges, bounded repeat expansion)
- [x] Assign/learn transition probabilities (alternation branches, repeat counts, char-class emissions)
- [x] Scoring: exact `P(x)` by forward algorithm over all derivations
- [x] Training: Baum-Welch (soft EM) via forward-backward expected counts
- [x] Viterbi (hard EM) decoding/training (`viterbi`, `viterbi_prob`, `fit_viterbi`) for fast pretraining
- [ ] Support weighted acceptance / end-of-string distribution
- [x] Sampling by random walk through the automaton
- [x] Validation: probabilities sum to ~1 on finite languages; equivalence vs. AST model on simple cases

**Use cases:** anomaly scoring, membership+likelihood, generative sampling.

## Track B — Slot / Bayesian-network template model

**Status:** factorized categorical model implemented via `SlotModel` (`src/slot.rs`);
learned slot dependencies are still planned.

- [x] Extract slots from named capture groups (`extract_fields()` on the AST backend)
- [x] Named-field values returned for scoring/explanation workflows
- [x] Per-slot distributions: categorical value (empirical + Laplace smoothing, with unseen mass)
- [x] Independent factorized model (`P(x)=∏ P(slot_i)`)
- [ ] Bayesian-network option: learn dependencies between slots (e.g., prefix influences suffix format)
- [x] Named-field scoring/explanation ("field `country` is rare")
- [x] Schema export (human-readable template + learned parameters)

**Use cases:** column validation, anomaly detection in structured records, synthetic ID generation.

## Track C — Probabilistic grammar over regex AST (PCFG-like)

**Status:** partially implemented; the AST/PFA backends share the regex AST semantics.

- [x] AST node types (sequence, alt, repeat, class, literal, group)
- [x] Production-style probabilities per node with additive smoothing
- [x] Derivation-based parsing for counting and explanation (AST backend)
- [x] Parameter tying/sharing for repeated subpatterns (PFA backend shares params by AST node id)
- [x] Named groups used in field extraction (`extract_fields()`) and in derivation event traces
- [x] Expose derivations in the public API (`derivations()`, `best_derivation()`, `derivation_count()`) as event traces with AST node ids
- [x] Serialization of models (versioned JSON) for reuse

**Use cases:** general template modeling; foundation shared by MVP and other tracks.

## Track D — Hybrid regex template + VOMM/n-gram fallback

**Status:** implemented.

- [x] Variable-Order Markov Model (VOMM) over characters with backoff and smoothing
- [x] Mixture model: `P(x) = λ * P_regex(x) + (1-λ) * P_vomm(x)` (`HybridModel`)
- [x] Tune `λ` on held-out data (`tune_lambda()`)
- [x] Soft-boundary mode: near-misses get low but non-zero probability
- [x] VOMM sampling and JSON serialization
- [x] Evaluation: compare strict regex model, pure VOMM, and mixture on a synthetic noisy column (`examples/evaluate.rs`, with held-out splits and AUC)

**Use cases:** noisy real-world strings, semi-structured data, graceful degradation.

## Inductor integration (cross-cutting)

**Status:** implemented (adapters require external tools on PATH).

- [x] Raw regex input adapter (library + CLI)
- [x] `grex` adapter: shell out to `grex` CLI, read examples from stdin
- [x] `rexpy` adapter: call `python3 -m rexpy` via an inline Python snippet
- [x] Normalizer: map common dialect constructs into the supported subset
- [x] "Induce then model" convenience: `from_examples_ast/pfa/hybrid`
- [x] CLI `induce` command with `--inductor grex|rexpy|none`
- [ ] Optional: link to grex as a Rust library dependency instead of shelling out

## Evaluation & quality

- [x] Unit tests: parsing, scoring, sampling, fit convergence, PFA forward/EM/Viterbi, VOMM, hybrid, inductors, field extraction
- [x] Property-style tests: sampled strings respect template; probabilities normalize on finite languages
- [x] Benchmarks: fit/score/sample throughput on a synthetic structured-ID column (`examples/benchmark.rs`)
- [x] Examples: basic, structured IDs, anomaly detection, PFA EM, serialization, hybrid, fields/induction, slot model, derivations, benchmark, evaluation

## Packaging & docs

- [x] API docs (`cargo doc`) and README examples
- [x] Hosted documentation site: Zensical config (`zensical.toml`) plus GitHub Actions deployment to GitHub Pages (`.github/workflows/docs.yml`)
- [x] Visual guide with model/regex/data-flow diagrams (`docs/19-visual-guide.md`)
- [x] Visualization features: AST/PFA DOT+Mermaid export and learned-distribution text charts (`viz` CLI, `ast_dot/ast_mermaid/distribution_chart`, `Pfa::to_dot/to_mermaid`)
- [x] CLI (`fit`, `score`, `sample`, `explain`, `parse`, `fields`, `induce`) with `--model ast|pfa|hybrid`
- [x] Model save/load (`fit --save`, `score/sample --load`) via versioned JSON (all three backends)
- [ ] Python wrapper package (later)
- [ ] Release/versioning automation
