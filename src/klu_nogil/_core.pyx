# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Native Cython KLU wrapper — GIL-releasing numeric operations.

int32 / double (real) path only.  The 64-bit and complex paths are left out for
simplicity: the target workload is real-valued sparse systems whose index
arrays fit in int32 (millions of nonzeros, not billions).

Declared with ``nogil`` so the three hot operations (klu_factor, klu_refactor,
klu_solve / klu_tsolve) can be called inside ``with nogil:`` blocks, letting
multiple threads overlap their solves in a ThreadPoolExecutor.
"""

cimport cython
import numpy as np
cimport numpy as np

np.import_array()

# ---------------------------------------------------------------------------
# C declarations — int32 / double (real) path only
# ---------------------------------------------------------------------------

cdef extern from "klu.h" nogil:

    # Opaque handles — we only need the struct names for pointer types;
    # the C compiler resolves the actual layout from the included header.
    ctypedef struct klu_symbolic:
        pass

    ctypedef struct klu_numeric:
        pass

    # Only the fields we actually read.  The C compiler includes the full
    # struct definition from klu.h, so field offsets are correct even though
    # Cython's parser only sees a subset.
    ctypedef struct klu_common:
        int    status           # 0 = OK, 1 = SINGULAR, < 0 = fatal
        int    singular_col     # first singular column index; -1 if none
        double rgrowth          # reciprocal pivot growth (set by klu_rgrowth)
        double tol              # partial pivoting tolerance (default 0.001)
        int    halt_if_singular # 1 = stop on singular (default); 0 = continue

    int           klu_defaults(klu_common *Common)

    klu_symbolic *klu_analyze(int n, int *Ap, int *Ai, klu_common *Common)

    klu_numeric  *klu_factor(int *Ap, int *Ai, double *Ax,
                              klu_symbolic *Symbolic, klu_common *Common)

    int           klu_refactor(int *Ap, int *Ai, double *Ax,
                                klu_symbolic *Symbolic, klu_numeric *Numeric,
                                klu_common *Common)

    int           klu_rgrowth(int *Ap, int *Ai, double *Ax,
                               klu_symbolic *Symbolic, klu_numeric *Numeric,
                               klu_common *Common)

    int           klu_solve(klu_symbolic *Symbolic, klu_numeric *Numeric,
                             int ldim, int nrhs, double *B, klu_common *Common)

    int           klu_tsolve(klu_symbolic *Symbolic, klu_numeric *Numeric,
                              int ldim, int nrhs, double *B, klu_common *Common)

    int           klu_free_symbolic(klu_symbolic **Symbolic, klu_common *Common)
    int           klu_free_numeric(klu_numeric **Numeric, klu_common *Common)


# KLU status codes
KLU_OK       = 0
KLU_SINGULAR = 1   # structurally or numerically singular (factor may still work)


class KLUError(Exception):
    """Raised when KLU reports a fatal error (status < 0)."""


@cython.final
cdef class KLUFactorNoGIL:
    """KLU LU factorisation with GIL released during numeric operations.

    Lifecycle::

        fac = KLUFactorNoGIL()
        fac.analyze(n, Ap, Ai)       # once per sparsity pattern (klu_analyze)
        fac.factorize(Ap, Ai, Ax)    # first numeric factor (klu_factor)
        fac.refactorize(Ap, Ai, Ax)  # subsequent (klu_refactor, ~2x cheaper)
        x = fac.solve(b.copy())      # forward  Ax  = b, in-place
        x = fac.tsolve(b.copy())     # transpose A'x = b, in-place

    All ``int`` arrays must be int32 C-contiguous; ``Ax`` and ``b`` must be
    float64 C-contiguous.  Use ``np.ascontiguousarray(arr, dtype=np.float64)``
    and ``np.asarray(indptr, dtype=np.int32)`` before calling.

    ``klu_factor``, ``klu_refactor``, ``klu_solve``, and ``klu_tsolve`` are
    all called inside ``with nogil:`` so threads do not block each other.
    ``klu_analyze`` is ordering-only (tiny cost, runs once per pattern) and
    is allowed to hold the GIL.
    """

    cdef klu_symbolic *_sym
    cdef klu_numeric  *_num
    cdef klu_common    _cm
    cdef int           _n

    def __cinit__(self):
        klu_defaults(&self._cm)
        # klu_defaults sets halt_if_singular=1: klu_factor returns NULL on a
        # singular matrix, which would corrupt the shared LU strategy's state
        # (valid _sym but NULL _num) and break all subsequent refactor calls.
        # Setting 0 matches scikit-sparse: klu_factor returns a valid (but
        # possibly singular) numeric; singularity is detected via singular_col
        # at refactorize-time or via the klu_solve return value at solve-time,
        # so the shared strategy is never left in an unrecoverable state.
        self._cm.halt_if_singular = 0
        self._sym = NULL
        self._num = NULL
        self._n   = 0

    def __dealloc__(self):
        if self._num != NULL:
            klu_free_numeric(&self._num, &self._cm)
            self._num = NULL
        if self._sym != NULL:
            klu_free_symbolic(&self._sym, &self._cm)
            self._sym = NULL

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, int n, int[::1] Ap not None, int[::1] Ai not None):
        """Symbolic ordering (klu_analyze).  Call once per sparsity pattern."""
        cdef int *Ap_ptr
        cdef int *Ai_ptr
        if self._sym != NULL:
            klu_free_symbolic(&self._sym, &self._cm)
            self._sym = NULL
        if self._num != NULL:
            klu_free_numeric(&self._num, &self._cm)
            self._num = NULL
        self._n = n
        Ap_ptr = &Ap[0]
        Ai_ptr = &Ai[0]
        # Ordering-only — negligible cost; fine to hold GIL here.
        self._sym = klu_analyze(n, Ap_ptr, Ai_ptr, &self._cm)
        if self._sym == NULL:
            raise KLUError(f"klu_analyze failed: status={self._cm.status}")

    def factorize(self,
                  int[::1] Ap not None,
                  int[::1] Ai not None,
                  double[::1] Ax not None):
        """Fresh numeric factor (klu_factor + klu_rgrowth). Drops the GIL."""
        cdef int    *Ap_ptr
        cdef int    *Ai_ptr
        cdef double *Ax_ptr
        if self._sym == NULL:
            raise RuntimeError("analyze() must be called before factorize()")
        if self._num != NULL:
            klu_free_numeric(&self._num, &self._cm)
            self._num = NULL
        Ap_ptr = &Ap[0]
        Ai_ptr = &Ai[0]
        Ax_ptr = &Ax[0]
        with nogil:
            self._num = klu_factor(Ap_ptr, Ai_ptr, Ax_ptr, self._sym, &self._cm)
            if self._num != NULL:
                klu_rgrowth(Ap_ptr, Ai_ptr, Ax_ptr, self._sym, self._num, &self._cm)
        if self._num == NULL:
            raise KLUError(f"klu_factor failed: status={self._cm.status}")

    def refactorize(self,
                    int[::1] Ap not None,
                    int[::1] Ai not None,
                    double[::1] Ax not None):
        """Numeric-only refactor (klu_refactor + klu_rgrowth). Drops the GIL.

        Returns True if KLU reports success, False if it flagged a singular
        or near-singular factor — caller decides whether to rebuild.
        """
        cdef int    *Ap_ptr
        cdef int    *Ai_ptr
        cdef double *Ax_ptr
        cdef int ok
        if self._num == NULL:
            raise RuntimeError("factorize() must be called before refactorize()")
        Ap_ptr = &Ap[0]
        Ai_ptr = &Ai[0]
        Ax_ptr = &Ax[0]
        with nogil:
            ok = klu_refactor(Ap_ptr, Ai_ptr, Ax_ptr, self._sym, self._num,
                              &self._cm)
            if ok:
                klu_rgrowth(Ap_ptr, Ai_ptr, Ax_ptr, self._sym, self._num,
                            &self._cm)
        return bool(ok)

    def solve(self, double[::1] b not None):
        """Forward solve Ax = b in-place; returns b. Drops GIL.

        Raises ``KLUError`` if klu_solve reports failure (singular or
        structurally defective factor) — matching scikit-sparse's solve-time
        error behaviour, so a caller can catch one exception type here without
        the factor object being left in a corrupt state.
        """
        cdef double *b_ptr
        cdef int n, ok
        if self._num == NULL:
            raise RuntimeError("factorize() must be called before solve()")
        b_ptr = &b[0]
        n = self._n
        with nogil:
            ok = klu_solve(self._sym, self._num, n, 1, b_ptr, &self._cm)
        if not ok:
            raise KLUError(
                f"klu_solve failed: status={self._cm.status}, "
                f"singular_col={self._cm.singular_col}"
            )
        return np.asarray(b)

    def tsolve(self, double[::1] b not None):
        """Transpose solve A'x = b in-place; returns b. Drops GIL.

        Raises ``KLUError`` on a singular factor (same as ``solve``).
        """
        cdef double *b_ptr
        cdef int n, ok
        if self._num == NULL:
            raise RuntimeError("factorize() must be called before tsolve()")
        b_ptr = &b[0]
        n = self._n
        with nogil:
            ok = klu_tsolve(self._sym, self._num, n, 1, b_ptr, &self._cm)
        if not ok:
            raise KLUError(
                f"klu_tsolve failed: status={self._cm.status}, "
                f"singular_col={self._cm.singular_col}"
            )
        return np.asarray(b)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def singular_col(self):
        """First singular column index, or -1 if non-singular (sksparse convention).

        Raw KLU (SuiteSparse 7.x) sets ``Common.singular_col = n`` at the start
        of ``klu_factor`` / ``klu_refactor`` and overwrites it with the offending
        column index only when singularity is detected.  Normalising to -1 for
        the non-singular case keeps the interface identical to scikit-sparse's
        ``KLUFactor.info.singular_col``, so callers can use a plain
        ``singular_col >= 0`` guard.
        """
        cdef int col = self._cm.singular_col
        # 0 <= col < n  → genuine singular column
        # col == n or col == -1 (EMPTY, pre-factor state) → non-singular
        if 0 <= col < self._n:
            return col
        return -1

    @property
    def rgrowth(self):
        """Reciprocal pivot growth from last factor/refactor (0 if not computed)."""
        return self._cm.rgrowth

    @property
    def n(self):
        """System size."""
        return self._n
