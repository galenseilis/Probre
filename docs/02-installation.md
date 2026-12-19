# 2. Installation

Probre is a Rust library crate with a command-line interface. You need a
reasonably recent Rust toolchain (edition 2021; Rust 1.70 or newer is safe).

## Check your toolchain

```bash
rustc --version
cargo --version
```

If these commands fail, install Rust from <https://rustup.rs>.

## Option A: Use the CLI from a checkout

```bash
git clone https://github.com/galenseilis/Pregex.git
cd Probre
cargo build --release
```

The binary is now at `target/release/probre`. For convenience:

```bash
export PATH="$PWD/target/release:$PATH"
probre --help
```

While developing, `cargo run -- <args>` works without installing anything:

```bash
cargo run -- --help
```

## Option B: Use the library in your own Rust project

Add this to your `Cargo.toml`:

```toml
[dependencies]
probre = { path = "../probre" }   # adjust the path
rand = "0.8"
```

(When Probre is published to crates.io, this becomes `probre = "0.1"`.)

Then in `src/main.rs`:

```rust
use probre::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fit("(cat|dog)", &["cat", "dog"])?;
    println!("{}", model.prob("cat"));
    Ok(())
}
```

Run with `cargo run`.

## Optional: regex inductors

Probre can ask external tools to *generate* a regex from examples. These are
**not required** — you can always write the regex yourself.

- **grex**: <https://github.com/pemistahl/grex>. Install with
  `cargo install grex` and ensure `grex` is on your `PATH`.
- **rexpy**: <https://tdda.readthedocs.io/en/latest/rexpy-regex.html>.
  Install with `pip install rexpy` and ensure `python3` is on your `PATH`.

Verify with:

```bash
grex --version
python3 -c "import rexpy; print('rexpy ok')"
```

See [Regex induction](09-inductors.md) for how to use them.

## Verify the installation

Run the test suite:

```bash
cargo test
```

Build the API documentation:

```bash
cargo doc --no-deps
open target/doc/probre/index.html   # macOS; use xdg-open on Linux
```

Run a bundled example:

```bash
cargo run --example basic
```

You should see probabilities and an explanation printed. If so, you're ready
for [Your first model](03-first-model.md).

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `error: could not compile` | Old Rust | `rustup update` |
| `cargo run -- --help` shows usage | Correct behaviour | Use `cargo run -- fit ...` for commands |
| `could not start grex` | Not installed or not on `PATH` | Install it, or don't use `--inductor grex` |
| `No module named rexpy` | Python package missing | `pip install rexpy` |

More in [FAQ & troubleshooting](13-faq-and-troubleshooting.md).
