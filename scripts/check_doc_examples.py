#!/usr/bin/env python3
"""Compile-check every runnable Rust snippet in docs/*.md.

The script extracts ```rust code blocks, skips blocks that are API signatures
rather than runnable programs, wraps the rest in a temporary Cargo example, and
runs `cargo check` on it. The temporary file is always removed afterwards.

Usage (from the repository root):
    python3 scripts/check_doc_examples.py
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMP_EXAMPLE = os.path.join(ROOT, "examples", "_doc_check.rs")


def is_reference_block(code: str) -> bool:
    """True for signature listings that are not meant to compile."""
    if re.search(r"^\s*pub (mod|struct|enum|trait|fn|use) ", code, re.M):
        return True
    if "use probre::{" in code:
        return True
    return False


def collect_snippets() -> list[tuple[str, str]]:
    snippets: list[tuple[str, str]] = []
    for path in sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))):
        text = open(path, encoding="utf-8").read()
        for match in re.finditer(r"```rust(?:,no_run)?\n(.*?)```", text, re.S):
            code = match.group(1).strip()
            if code and not is_reference_block(code):
                snippets.append((os.path.relpath(path, ROOT), code))
    return snippets


def build_source(snippets: list[tuple[str, str]]) -> str:
    uses: set[str] = set()
    bodies: list[str] = []
    for index, (path, code) in enumerate(snippets):
        lines = code.splitlines()
        kept: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.startswith("use "):
                statement = line
                while not statement.rstrip().endswith(";"):
                    i += 1
                    statement += "\n" + lines[i]
                uses.add(statement)
            else:
                kept.append(line)
            i += 1
        body = "\n".join(kept).replace("fn main()", f"fn doc_example_{index}()")
        bodies.append(f"// from {path}\nfn doc_example_{index}() {{\n{body}\n}}")

    header = "#![allow(dead_code, unused_imports, unused_variables)]\n\n"
    return header + "\n".join(sorted(uses)) + "\n\n" + "\n\n".join(bodies) + "\n\nfn main() {}\n"


def main() -> int:
    snippets = collect_snippets()
    print(f"checking {len(snippets)} runnable Rust snippets in docs/")
    with open(TEMP_EXAMPLE, "w", encoding="utf-8") as handle:
        handle.write(build_source(snippets))
    try:
        result = subprocess.run(
            ["cargo", "check", "--example", "_doc_check"],
            cwd=ROOT,
            check=False,
        )
        return result.returncode
    finally:
        if os.path.exists(TEMP_EXAMPLE):
            os.remove(TEMP_EXAMPLE)


if __name__ == "__main__":
    sys.exit(main())
