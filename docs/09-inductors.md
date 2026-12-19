# 9. Regex induction

Writing a regex by hand is fine when you know the format. Sometimes you don't:
you have a column of strings and want a tool to *infer* the pattern. That's
called **regex induction**, and Pregex integrates two popular tools.

## The two tools

| Tool | Language | Install | Website |
|------|----------|---------|---------|
| grex | Rust | `cargo install grex` | <https://github.com/pemistahl/grex> |
| rexpy | Python | `pip install rexpy` | <https://tdda.readthedocs.io/en/latest/rexpy-regex.html> |

Both are **optional**. Pregex works perfectly without them.

## The pipeline

```text
example strings
   │
   ├─ inductor (grex / rexpy) ──> raw regex (dialect-specific)
   │
   ├─ normalize() ──────────────> Pregex-compatible regex
   │
   └─ fit model ────────────────> score / sample / explain
```

## CLI: induce and inspect

```bash
printf '%s\n' AB-12 CD-34 EF-99 > codes.txt

cargo run -- induce --examples codes.txt --inductor grex
```

Output:

```text
pattern: ^[A-Z]{2}-\d{2}$
```

If you don't have grex installed, you'll get a clear error. You can still
normalize a pattern you wrote yourself:

```bash
cargo run -- induce --examples codes.txt --pattern '^[A-Z]{2}-\d{2}$'
```

Output:

```text
pattern: [A-Z]{2}-\d{2}
```

Note that the anchors were stripped — Pregex always matches whole strings.

## CLI: induce and fit in one step

```bash
cargo run -- induce --examples codes.txt --inductor grex \
  --model pfa --save induced.json
```

This prints the pattern, fits a PFA, and saves the model.

## Library: adapters

```rust
use pregex::{GrexInductor, Inductor, RexpyInductor, induce_pattern};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let examples = ["AB-12", "CD-34"];

    // Both adapters implement the same `Inductor` trait.
    let pattern = induce_pattern(&examples, &GrexInductor::default())?;
    println!("grex pattern: {pattern}");

    // Requires python3 and the rexpy package.
    // let pattern2 = induce_pattern(&examples, &RexpyInductor::default())?;
    Ok(())
}
```

## Library: induce then model

Convenience functions do induction, normalization, and fitting together:

```rust,no_run
use pregex::{from_examples_ast, GrexInductor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let examples = ["AB-12", "CD-34"];
    let model = from_examples_ast(&examples, &GrexInductor::default())?;
    println!("P(AB-12) = {}", model.prob("AB-12"));
    Ok(())
}
```

Also available: `from_examples_pfa()` and `from_examples_hybrid()`.

## What `normalize()` does

Inductors come from different regex dialects. `normalize()` bridges the
common differences:

| Input | Output | Why |
|-------|--------|-----|
| `^abc$` | `abc` | Pregex matches whole strings already |
| `^(?i)^abc$` | `[aAbBcC]` | Inline case-insensitive flag expanded |
| `[[:alpha:]]` | `[a-zA-Z]` | POSIX class to explicit range |
| `(?<year>\d{4})` | `(?P<year>\d{4})` | Named-group syntax |
| `\Aabc\z` | `abc` | Alternate anchors |

Constructs that can't be faithfully represented — lookaround, backreferences,
Unicode properties — produce a descriptive error rather than silently changing
meaning.

## Limitations and tips

- **Induced regexes can be overly specific.** A tool may produce a huge
  alternation listing every observed value. That still works, but the learned
  probabilities will be spread thin. Consider simplifying the pattern by hand.
- **Induced regexes can be overly general.** If grex decides `[A-Z]+` where
  you know it's exactly two letters, edit it to `[A-Z]{2}`.
- **Named groups are usually lost.** Induction tools rarely emit them. Add
  them manually if you want [field extraction](07-tutorial-structured-data.md).
- **Normalization is ASCII-oriented.** `(?i)` expands ASCII letters only.

## Writing your own inductor

Any type implementing the `Inductor` trait works with all convenience
functions:

```rust
use pregex::inductor::{Inductor, InductorError, induce_pattern};

struct MyInductor;

impl Inductor for MyInductor {
    fn name(&self) -> &str { "my-inductor" }
    fn induce(&self, strings: &[&str]) -> Result<String, InductorError> {
        if strings.is_empty() {
            return Err(InductorError::EmptyOutput);
        }
        Ok("[A-Z]+".to_string())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("{}", induce_pattern(&["ABC"], &MyInductor)?);
    Ok(())
}
```

## Next steps

- [Regex templates](04-regex-templates.md)
- [Rust API reference](11-api-reference.md)
