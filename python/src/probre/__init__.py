"""Probre: probabilistic models from regular expressions.

This is a minimal placeholder package to reserve the ``probre`` name on PyPI.
The Rust library/CLI lives at https://github.com/galenseilis/Probre and the
documentation at https://galenseilis.github.io/Probre/.

A full Python wrapper is planned; for now, use the Rust crate/CLI.
"""

__all__ = ["__version__", "version"]
__version__ = "0.0.1"


def version() -> str:
    """Return the installed probre package version."""
    return __version__
