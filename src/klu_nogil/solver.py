# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""High-level KLU solver — refactor amortisation + rebuild guard.

Wraps :class:`KLUFactorNoGIL` with the policy a Newton-type loop wants:

* ``klu_analyze`` runs once per sparsity pattern; every subsequent call is a
  numeric-only ``klu_refactor`` (~2x cheaper than a fresh factor).
* A rebuild guard watches ``singular_col`` and reciprocal pivot growth, because
  ``klu_refactor`` reuses the original pivot order and can silently lose
  accuracy as the values drift.
* Optional one-time weighted row permutation (see :mod:`klu_nogil.reorder`).

All numeric work happens with the GIL released, so several ``KLUSolver``
instances driven from a ``ThreadPoolExecutor`` get real parallelism.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

# Reciprocal pivot growth below this triggers a full rebuild.
_RGROWTH_MIN = 1e-10


class KLUSolver:
    """SuiteSparse KLU factorisation with refactor amortisation.

    Typical use::

        solver = KLUSolver()
        for a in matrices_sharing_one_pattern:
            solver.refactorize(sp.csc_matrix(a))
            x = solver.solve(b)          # A x  = b
            y = solver.solve(b, "T")     # A' y = b

    ``refactorize`` accepts any SciPy sparse matrix; CSC avoids a conversion.
    Pass ``force_rebuild=True`` to discard the symbolic analysis (needed when
    the sparsity pattern itself changes).
    """

    def __init__(self, reorder: bool = False) -> None:
        try:
            from klu_nogil._core import KLUError, KLUFactorNoGIL
        except ImportError as e:  # pragma: no cover - build-environment issue
            raise ImportError(
                "klu_nogil could not load its compiled extension.  Build it "
                "with `pip install -e .` after installing SuiteSparse "
                "(libsuitesparse-dev on Debian/Ubuntu, `brew install "
                "suite-sparse` on macOS), or set SUITESPARSE_INSTALL_DIR to a "
                "prefix built by scripts/build_suitesparse.py."
            ) from e
        self._KLUFactorNoGIL = KLUFactorNoGIL
        self._KLUError = KLUError
        self._fac: Any = None
        # Opt-in: weighted row permutation.  P is derived from the first matrix
        # (pattern-pinned) and applied as a cheap gather every iteration.
        self._reorder = bool(reorder)
        self._perm: np.ndarray | None = None
        self._gather: np.ndarray | None = None
        self._indptr_p: np.ndarray | None = None
        self._indices_p: np.ndarray | None = None
        self._pattern_key: tuple | None = None

    # ------------------------------------------------------------------
    # Row-reorder helpers
    # ------------------------------------------------------------------

    def _build_perm(self, a: sp.csc_matrix) -> None:
        from klu_nogil.reorder import (
            build_row_permute_gather, weighted_row_permutation,
        )
        try:
            self._perm = weighted_row_permutation(a)
            self._gather, self._indptr_p, self._indices_p = (
                build_row_permute_gather(a, self._perm))
        except ValueError:
            # No perfect matching → structurally singular.  Fall back
            # gracefully: KLU handles it with its own detection.
            self._perm = np.arange(a.shape[0])
            self._gather = np.arange(a.nnz)
            self._indptr_p, self._indices_p = a.indptr, a.indices
        self._pattern_key = (a.nnz, a.shape)

    def _permuted(self, a: sp.csc_matrix) -> sp.csc_matrix:
        return sp.csc_matrix(
            (a.data[self._gather], self._indices_p, self._indptr_p),
            shape=a.shape,
        )

    # ------------------------------------------------------------------
    # Array preparation
    # ------------------------------------------------------------------

    @staticmethod
    def _to_arrays(
        a: sp.csc_matrix,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (Ap, Ai, Ax) as int32 / float64 C-contiguous 1D arrays."""
        Ap = np.asarray(a.indptr, dtype=np.int32)
        Ai = np.asarray(a.indices, dtype=np.int32)
        Ax = np.ascontiguousarray(a.data, dtype=np.float64)
        return Ap, Ai, Ax

    # ------------------------------------------------------------------
    # LU protocol
    # ------------------------------------------------------------------

    def refactorize(self, a: sp.spmatrix, force_rebuild: bool = False) -> None:
        """Factor ``a``, reusing the symbolic analysis where possible."""
        if not sp.isspmatrix_csc(a):
            a = sp.csc_matrix(a)

        if self._reorder:
            if self._perm is None or self._pattern_key != (a.nnz, a.shape):
                self._build_perm(a)
                force_rebuild = True
            a = self._permuted(a)

        Ap, Ai, Ax = self._to_arrays(a)

        if force_rebuild:
            self._fac = None

        if self._fac is None:
            # First factor (or forced rebuild): symbolic + numeric.
            self._fac = self._KLUFactorNoGIL()
            self._fac.analyze(a.shape[0], Ap, Ai)
            self._fac.factorize(Ap, Ai, Ax)
        else:
            # Subsequent iterations: numeric-only refactor (GIL released).
            ok = self._fac.refactorize(Ap, Ai, Ax)
            # Stale pivots from klu_refactor can silently lose accuracy
            # (singular_col or rgrowth collapse) without KLU flagging an error.
            if not ok or (
                self._fac.singular_col >= 0
                or self._fac.rgrowth < _RGROWTH_MIN
            ):
                self._fac = self._KLUFactorNoGIL()
                self._fac.analyze(a.shape[0], Ap, Ai)
                self._fac.factorize(Ap, Ai, Ax)

    # ------------------------------------------------------------------
    # Internal 1D solve helpers (the Cython layer is 1D-only)
    # ------------------------------------------------------------------

    def _solve_1d(self, b: np.ndarray) -> np.ndarray:
        # Always copy: klu_solve overwrites the buffer in-place.  NumPy considers
        # (n, 1) arrays C-contiguous (last dim = 1 → stride irrelevant), so
        # np.ascontiguousarray(b[:, 0]) for a (n, 1) input returns b[:, 0] itself
        # (no copy), and the in-place overwrite would corrupt the caller's matrix.
        b_work = np.ascontiguousarray(b, dtype=np.float64)
        if b_work is b:
            b_work = b_work.copy()
        return self._fac.solve(b_work)

    def _tsolve_1d(self, b: np.ndarray) -> np.ndarray:
        b_work = np.ascontiguousarray(b, dtype=np.float64)
        if b_work is b:
            b_work = b_work.copy()
        return self._fac.tsolve(b_work)

    def _solve_nd(self, b: np.ndarray, transpose: bool) -> np.ndarray:
        """Solve for 1D or 2D b; dispatches to the 1D Cython calls."""
        _s = self._tsolve_1d if transpose else self._solve_1d
        if b.ndim == 1:
            return _s(b)
        # 2D (n, k): SuperLU-style layout; solve per column.
        result = np.empty(b.shape, dtype=np.float64)
        for k in range(b.shape[1]):
            result[:, k] = _s(b[:, k])
        return result

    def solve(self, b: np.ndarray, trans: str = "N") -> np.ndarray:
        """Solve ``A x = b`` (``trans="N"``) or ``A' x = b`` (``trans="T"``)."""
        assert self._fac is not None, "refactorize() must be called before solve()"
        if self._reorder:
            perm = self._perm
            if trans == "N":
                rhs = b[perm] if b.ndim == 1 else b[perm, :]
                return self._solve_nd(rhs, transpose=False)
            # transpose: factor is of P·A; A'x = b ⟺ scatter solution rows into P
            if b.ndim == 2:
                result = np.empty(b.shape, dtype=np.float64)
                for k in range(b.shape[1]):
                    y = self._tsolve_1d(b[:, k])
                    result[perm, k] = y
                return result
            y = self._tsolve_1d(b)
            x = np.empty_like(y)
            x[perm] = y
            return x

        return self._solve_nd(b, transpose=(trans == "T"))
