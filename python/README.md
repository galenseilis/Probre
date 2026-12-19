# probre (Python stub)

This is a minimal placeholder package to reserve the `probre` name on PyPI.

Probre builds probabilistic models from regular expressions. The working
implementation is currently the Rust library and CLI:

- Repository: <https://github.com/galenseilis/Pregex>
- Documentation: <https://galenseilis.github.io/Pregex/>
- Rust crate: `probre`

A full Python wrapper is planned. Until then, this package only exposes a
version marker:

```python
import probre

print(probre.__version__)
```
