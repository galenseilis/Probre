# 3. Your first model

This tutorial uses the CLI. By the end you will have fitted a model, scored
strings, explained a score, generated new strings, and saved the model.

## Step 1: Make some example data

Create a file called `words.txt`:

```text
cat
cat
cat
dog
dog
```

Each line is one observation. There are three `cat`s and two `dog`s.

## Step 2: Understand the template

We'll use the regex `(cat|dog)`. Read it as:

- `(` and `)` group a choice,
- `cat|dog` means "either the literal text `cat` or the literal text `dog`".

This regex says: *only* `cat` and `dog` are possible. Probre will learn how
likely each is.

## Step 3: Fit the model

```bash
cargo run -- fit --pattern '(cat|dog)' --examples words.txt
```

Expected output (rounded):

```text
fit[ast]: 5 strings (5 matched, 0 unmatched)
backend: ast
pattern: (cat|dog)
strings: 5 (5 matched, 0 unmatched)
```

The `fit` command learns from examples and reports how many matched the
template. Here all five matched.

## Step 4: Score strings

```bash
cargo run -- score --pattern '(cat|dog)' --examples words.txt cat dog bird
```

Output columns are: probability, log-probability, the string.

```text
5.71428571e-1	-0.559616	cat
4.28571429e-1	-0.847298	dog
0.00000000e0	-inf	bird
```

Interpretation:

- `cat` has probability about $0.571$. The raw count is 3 out of 5, but Probre
  applies smoothing: it adds one pseudo-count per option, giving
  $(3+1)/(5+2) = 4/7 \approx 0.571$. See [Probabilities, gently](05-probabilities-explained.md).
- `dog` has probability about $0.429$ ($(2+1)/7 = 3/7$).
- `bird` does not match the template, so the model assigns it $P(\texttt{bird}) = 0$
  and $\log P(\texttt{bird}) = -\infty$.

> **Why the weird `-0.559616`?** That is $\log(4/7) \approx -0.5596$, the natural
> logarithm of the probability. Logs are convenient for computation and for
> comparing very small values. [Probabilities, gently](05-probabilities-explained.md)
> explains this.

## Step 5: Explain a score

```bash
cargo run -- explain --pattern '(cat|dog)' --examples words.txt --string cat
```

You'll see the chosen alternative and its probability. This is how you answer
"why did this string get this score?"

## Step 6: Generate new strings

```bash
cargo run -- sample --pattern '(cat|dog)' --examples words.txt -n 10 --seed 0
```

The `--seed` makes output reproducible. With a 0.6/0.4 model, roughly 6 of 10
samples will be `cat`.

## Step 7: Save and reload

```bash
cargo run -- fit --pattern '(cat|dog)' --examples words.txt --save words.json
cargo run -- score --load words.json cat dog bird
```

Once saved, you don't need the examples or even the pattern again.

## Step 8: Try a richer template

Create `ids.txt`:

```text
AB-12
AB-34
CD-99
```

Score with the PFA backend, which handles ambiguity exactly:

```bash
cargo run -- score --pattern '[A-Z]{2}-[0-9]{2}' --examples ids.txt --model pfa AB-12 ZZ-00 ab-12
```

- `[A-Z]{2}` means exactly two uppercase letters.
- `-` is a literal dash.
- `[0-9]{2}` means exactly two digits.

`ZZ-00` matches the shape but uses letters/digits never seen in training — it
gets a small but non-zero probability because of smoothing.

`ab-12` does not match the shape at all, so the strict PFA gives it zero.
The [hybrid model](06-tutorial-anomaly-detection.md) fixes that.

## What you learned

1. A regex template defines the allowed shape.
2. Examples teach Probre which allowed choices are common.
3. `score` gives a number, `explain` gives reasons, `sample` generates data.
4. Saved models are self-contained JSON files.

## Next steps

- [Regex templates](04-regex-templates.md) — learn the full supported syntax.
- [Probabilities, gently](05-probabilities-explained.md) — understand the numbers.
- [Tutorial: anomaly detection](06-tutorial-anomaly-detection.md) — a complete application.
