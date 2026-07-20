# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""GIL-releasing Python bindings for SuiteSparse KLU.

Two layers:

* :class:`KLUFactorNoGIL` — a thin ``cdef class`` over the KLU C API
  (``klu_analyze`` / ``klu_factor`` / ``klu_refactor`` / ``klu_solve`` /
  ``klu_tsolve``), int32 + float64 real path only, with every numeric call
  inside ``with nogil:``.
* :class:`KLUSolver` — the policy layer on top: refactor amortisation across a
  fixed sparsity pattern, a singularity / pivot-growth rebuild guard, optional
  weighted row permutation, and 1D/2D right-hand sides.

Most callers want ``KLUSolver``.  Reach for ``KLUFactorNoGIL`` when you need to
drive the factor lifecycle yourself.
"""

from __future__ import annotations

from klu_nogil.solver import KLUSolver

__all__ = ["KLUSolver", "KLUFactorNoGIL", "KLUError", "__version__"]

__version__ = "0.1.0"


def __getattr__(name: str):
    # Lazy so `import klu_nogil` still works (and raises a useful error from
    # KLUSolver) when the compiled extension is missing.
    if name in ("KLUFactorNoGIL", "KLUError"):
        from klu_nogil import _core
        return getattr(_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
