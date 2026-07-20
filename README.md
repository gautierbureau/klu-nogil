# klu-nogil

GIL-releasing Python bindings for [SuiteSparse
KLU](https://github.com/DrTimothyAldenDavis/SuiteSparse) — the sparse LU
factorisation for circuit-simulation-shaped matrices (very sparse, unsymmetric,
refactored many times over one sparsity pattern).

## Why this exists

Two things the obvious alternatives don't give you together:

| | `scipy.sparse.linalg.splu` | `PyKLU` | `scikit-sparse` | this |
|---|---|---|---|---|
| `klu_refactor` (reuse symbolic) | — | — | ✅ | ✅ |
| transpose solve (`klu_tsolve`) | ✅ | — | ✅ | ✅ |
| releases the GIL | — | — | — (needs a patch) | ✅ |

`klu_analyze` is the expensive part and it depends only on the *pattern*. If you
factor a sequence of matrices that share one pattern — Newton iterations, a
contingency screen, a time series — you want to pay it once. That's
`refactorize`, and it is roughly 2× cheaper per call than a fresh factor.

The GIL point is what makes threading worthwhile: with every numeric call inside
`with nogil:`, N solvers in a `ThreadPoolExecutor` actually overlap.

## Install

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

That is the whole thing — no system packages needed. If SuiteSparse isn't
already on the machine, the build downloads and compiles a private static copy
(needs `cmake`, which is pulled in as a build requirement, and a C compiler).
It lands in `~/.cache/klu-nogil/suitesparse-<version>/` and is reused by
every later build, so you pay the few minutes once.

`setup.py` looks in three places, in order:

1. **`SUITESPARSE_INSTALL_DIR`** — link statically against a prefix you built
   yourself. Used for redistributable wheels; the result has no runtime
   dependency on libsuitesparse.
2. **System SuiteSparse** — `libsuitesparse-dev` (Debian/Ubuntu) or
   `brew install suite-sparse` (macOS). Fastest build, links dynamically.
3. **Bootstrap** — the download-and-compile path above.

Set `KLU_NOGIL_NO_BOOTSTRAP=1` to disable (3) and fail instead, which is what
you want in CI when you mean to test against a specific SuiteSparse. To
pre-build a prefix by hand:

```bash
python scripts/build_suitesparse.py /opt/suitesparse
SUITESPARSE_INSTALL_DIR=/opt/suitesparse pip install -e .
```

## Use

```python
import numpy as np
import scipy.sparse as sp
from klu_nogil import KLUSolver

solver = KLUSolver()

for a in matrices_sharing_one_sparsity_pattern:
    solver.refactorize(a)          # klu_analyze once, then klu_refactor
    x = solver.solve(b)            # A  x = b
    y = solver.solve(b, "T")       # A' y = b   (for adjoint / VJP work)
```

`b` may be 1D `(n,)` or 2D `(n, k)`; the right-hand side is never modified in
place. Pass `force_rebuild=True` when the sparsity pattern itself changes.

`KLUSolver(reorder=True)` first applies a weighted row permutation (MC64 JOB-4
flavour) that puts large entries on the diagonal — worth trying if your natural
row order leaves small or zero pivots there.

### Lower level

`KLUFactorNoGIL` is the raw lifecycle if you want to drive it yourself:

```python
from klu_nogil import KLUFactorNoGIL

fac = KLUFactorNoGIL()
fac.analyze(n, Ap, Ai)         # int32 CSC structure
fac.factorize(Ap, Ai, Ax)      # float64 values
ok = fac.refactorize(Ap, Ai, Ax)
x = fac.solve(b.copy())        # in-place — pass a copy you own
```

Arrays must be C-contiguous, `int32` for the structure and `float64` for the
values. There is no dtype dispatch: real double precision with int32 indices
only.

## Singularity

`halt_if_singular` is set to `0`. `klu_factor` then returns a valid-but-singular
factor rather than `NULL`, so a singular matrix never leaves the object in the
unrecoverable "valid symbolic, null numeric" state that would break every later
refactor. The trade-off: `solve` succeeds and returns non-finite entries instead
of raising. Guard on `singular_col >= 0` (normalised to `-1` when non-singular,
matching scikit-sparse's convention) and on `rgrowth`.

`KLUSolver` already does this — it rebuilds from scratch when a refactor reports
failure, a singular column, or reciprocal pivot growth below `1e-10`, because
`klu_refactor` reuses the original pivot order and can silently lose accuracy as
values drift.

## Tests

```bash
pip install -e .[dev]
pytest tests/ -q
```

## License

This package is [MPL-2.0](LICENSE). `cmake/suitesparse_toplevel.cmake` is
adapted from powsybl-math-native (MPL-2.0, RTE) and keeps its attribution.

It does **not** bundle SuiteSparse. What you get depends on how you built:

| Component | License | Linked how |
|---|---|---|
| KLU, BTF | LGPL-2.1-or-later | statically in the bootstrap path, dynamically against a system install |
| AMD, COLAMD, SuiteSparse_config | BSD-3-Clause | same |

The LGPL matters only when you **distribute a binary** that has KLU compiled
into it. Nothing here does that today: the sdist ships no SuiteSparse, and the
bootstrap downloads and compiles it on the installing machine. If you later
publish wheels built via `SUITESPARSE_INSTALL_DIR`, those wheels contain
statically-linked LGPL code and LGPL-2.1 §6 obligations attach — relinkable
object files or a shared-library build, plus the SuiteSparse source offer.
Dynamic linking against a system SuiteSparse avoids the question entirely.
