# 7. Tutorial: structured data and named fields

Many real strings are record-like: order IDs, account numbers, SKUs, log
lines. This tutorial shows how to name the parts, extract them, explain them,
and generate new records.

## The scenario

Your order IDs look like this:

```text
US-2024-0042
EU-2024-1003
US-2023-0007
```

Three fields: a region, a year, and a sequence number.

## Step 1: Name the fields in the template

Use named groups `(?P<name>...)`:

```text
(?P<region>[A-Z]{2})-(?P<year>[0-9]{4})-(?P<seq>[0-9]{4})
```

Named groups don't change which strings are valid; they let Pregex tell you
which substring belongs to which field.

## Step 2: Fit and extract fields from Rust

Create a Cargo project with `pregex` and `rand` dependencies, then:

```rust
use pregex::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let examples = [
        "US-2024-0042", "US-2024-0043", "EU-2024-1003", "US-2023-0007",
    ];
    let model = fit(
        "(?P<region>[A-Z]{2})-(?P<year>[0-9]{4})-(?P<seq>[0-9]{4})",
        &examples,
    )?;

    for id in ["US-2024-0099", "XX-1999-0001", "not-an-id"] {
        let fields = model.extract_fields(id);
        println!("{id}: {fields:?}");
    }
    Ok(())
}
```

Output:

```text
US-2024-0099: {"region": "US", "seq": "0099", "year": "2024"}
XX-1999-0001: {"region": "XX", "seq": "0001", "year": "1999"}
not-an-id: {}
```

An empty map means the string didn't match the template.

## Step 3: Or do it from the CLI

```bash
printf '%s\n' US-2024-0042 US-2024-0043 EU-2024-1003 US-2023-0007 > orders.txt

cargo run -- fields \
  --pattern '(?P<region>[A-Z]{2})-(?P<year>[0-9]{4})-(?P<seq>[0-9]{4})' \
  --examples orders.txt \
  --string US-2024-0099
```

Output:

```text
region	US
year	2024
seq	0099
```

## Step 4: Explain which part is unusual

```bash
cargo run -- explain \
  --pattern '(?P<region>[A-Z]{2})-(?P<year>[0-9]{4})-(?P<seq>[0-9]{4})' \
  --examples orders.txt \
  --string 'XX-1999-0001'
```

The events list the character choices. `X` in the region and `1999` in the
year will have low probabilities, telling you exactly *why* the ID is rare.

## Step 5: Generate realistic new IDs

```bash
cargo run -- sample \
  --pattern '(?P<region>[A-Z]{2})-(?P<year>[0-9]{4})-(?P<seq>[0-9]{4})' \
  --examples orders.txt -n 10 --seed 7
```

Samples follow the learned frequencies: `US` appears more often than `EU`,
`2024` more often than `2023`, and so on.

## Step 6: Use the slot model for field-level scoring

The `SlotModel` backend treats each named field as an independent categorical
variable. It is simpler and more interpretable when the fields really are
independent.

```rust
use pregex::fit_slot;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let examples = [
        "US-2024-0042", "US-2024-0043", "EU-2024-1003", "US-2023-0007",
    ];
    let model = fit_slot(
        "(?P<region>[A-Z]{2})-(?P<year>[0-9]{4})-(?P<seq>[0-9]{4})",
        &examples,
    )?;

    for id in ["US-2024-0099", "XX-1999-0001"] {
        println!("{id}: logP = {:.3}", model.log_prob(id));
        for field in model.explain(id).fields {
            println!("   {:<8} {:<6} logP={:.3}", field.name, field.value, field.log_prob);
        }
    }
    Ok(())
}
```

The `SlotExplanation` also has a `rarity` field: slot names ordered from the
rarest observed value to the most common. This lets you say "the region `XX`
is what makes this ID unusual." Each entry in `fields` also has an `unseen`
flag, so you can distinguish a value that was never seen during training from
one that is merely uncommon.

## Choosing between AST and slot model

| Need | Recommended |
|------|-------------|
| Exact string probability with character-level detail | AST / PFA |
| Field-level explanation ("region is rare") | Slot model |
| Dependencies between fields (e.g. region determines year format) | AST / PFA (they model the full path) |
| Simple synthetic data with independent fields | Slot model |

## Nested templates

Named groups can nest:

```text
(?P<prefix>(?P<kind>PRD|DEV)-(?P<region>[A-Z]{2}))
```

`extract_fields()` returns both `prefix` and its children. This is useful for
hierarchical schemas.

## Next steps

- [Backend selection](08-backends.md)
- [Rust API reference](11-api-reference.md)
- [Configuration & tuning](12-configuration-and-tuning.md)
