# 4. Regex templates

Pregex uses regular expressions as *templates*. This chapter teaches the exact
subset Pregex understands. If you're new to regexes, read from the top; if you
know regexes, skim the table and note the limitations.

## What a template means here

A template is a description of a *whole string*. Pregex always tries to match
the entire input — it does not search for a substring the way `grep` does.
Anchors `^` and `$` are accepted but optional; they don't change anything.

When a string does not fit the template, Pregex assigns it probability zero
(unless you use the [hybrid model](08-backends.md)).

## The building blocks

### Literals

Ordinary characters match themselves:

```text
cat        matches exactly "cat"
ABC-123    matches exactly "ABC-123"
```

Special characters must be escaped with a backslash:

```text
\.   a literal dot
\-   a literal dash
\+   a literal plus
\?   a literal question mark
```

### The wildcard dot

`.` matches any single character except a newline.

```text
c.t        matches "cat", "cot", "c-t", ...
```

Pregex learns a distribution over the characters actually observed in that
position.

### Character classes

A character class matches *one* character from a set.

| Syntax | Meaning |
|--------|---------|
| `[abc]` | `a`, `b`, or `c` |
| `[A-Z]` | any uppercase ASCII letter |
| `[a-z0-9]` | lowercase letter or digit |
| `[^abc]` | any character **except** `a`, `b`, `c` |
| `\d` | digit (`0-9`) |
| `\D` | not a digit |
| `\w` | word character (letter, digit, underscore) |
| `\W` | not a word character |
| `\s` | whitespace |
| `\S` | not whitespace |

Example:

```text
[A-Z]{2}-\d{3}    "AB-123", "ZZ-000", ...
```

Pregex learns how often each character in a class occurs. With uniform priors
and no data, all characters are equally likely.

### Groups

Parentheses group sub-expressions so a quantifier can apply to the whole group:

```text
(ab)+          "ab", "abab", "ababab", ...
```

Three group forms are supported:

| Syntax | Meaning |
|--------|---------|
| `(...)` | capturing group |
| `(?:...)` | non-capturing group (same behavior for modeling) |
| `(?P<name>...)` | named group — also used for [field extraction](07-tutorial-structured-data.md) |

Example with named groups:

```text
(?P<prefix>[A-Z]{2})-(?P<number>\d{3})
```

### Alternation

The vertical bar `|` means "or":

```text
cat|dog          "cat" or "dog"
(PRD|DEV)-\d{3}  "PRD-123" or "DEV-456"
```

Alternation has the lowest precedence. Use groups to control scope:

```text
^cat|dog$   // in a search engine this means "starts with cat" OR "ends with dog"
(cat|dog)   // in Pregex this cleanly means "cat" or "dog" as a whole string
```

### Quantifiers

Quantifiers say how many times the preceding item may repeat.

| Syntax | Meaning | Example |
|--------|---------|---------|
| `?` | zero or one | `colou?r` → `color`, `colour` |
| `*` | zero or more | `ab*` → `a`, `ab`, `abb`, ... |
| `+` | one or more | `\d+` → `1`, `12`, `123`, ... |
| `{m}` | exactly `m` | `\d{3}` → `123` |
| `{m,n}` | between `m` and `n` | `\d{2,4}` → `12`, `123`, `1234` |
| `{m,}` | at least `m` | `a{2,}` → `aa`, `aaa`, ... |

Pregex learns a *distribution over repeat counts*. If you train on `a`,
`aa`, `aa`, `aaa`, then `aa` will be most likely.

> **Unbounded repeats** (`*`, `+`, `{m,}`) have no natural maximum, but a
> computer model must. Pregex caps them at 32 by default. See
> [Configuration & tuning](12-configuration-and-tuning.md).

### Anchors

`^` (start) and `$` (end) are accepted but ignored — Pregex always matches the
whole string. They are useful when copying patterns from other tools.

## What is *not* supported

Pregex deliberately stays within a tractable subset. Unsupported constructs
produce a parse error:

- Backreferences (`\1`, `(?P=name)`)
- Lookahead/lookbehind (`(?=...)`, `(?!...)`, `(?<=...)`)
- Inline flags (`(?i)`, `(?s)`) — but the [inductor normalizer](09-inductors.md)
  expands `(?i)` for you
- Unicode property classes (`\p{L}`)
- Lazy/possessive quantifiers (`*?`, `++`)
- Conditional patterns and recursion

POSIX classes like `[[:alpha:]]` are accepted by `normalize()`, which rewrites
them to `[a-zA-Z]`.

## Ambiguity: one string, many paths

Consider `(a|aa)+` and the string `aaa`. It can be parsed as:

- `a` + `a` + `a` (three repetitions of the first branch), or
- `aa` + `a` (two repetitions, second branch then first).

The AST backend picks one derivation for *fitting* and *explanation*, but sums
all derivations when *scoring*. The PFA backend uses forward-backward to handle
all derivations during training too. See [Backend selection](08-backends.md).

## Test your understanding

Before moving on, try these with `cargo run -- parse --pattern '...'`:

1. `[A-Z]{3}-\d{2}`
2. `(cat|dog)s?`
3. `(?P<user>[a-z]+)@(?P<domain>[a-z]+)\.[a-z]{2,3}`

The `parse` command prints the internal AST, which is a great way to see how
Pregex interprets your template.

## Next steps

- [Probabilities, gently](05-probabilities-explained.md)
- [Tutorial: anomaly detection](06-tutorial-anomaly-detection.md)
