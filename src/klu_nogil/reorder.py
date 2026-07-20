# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Weighted row permutation — put large entries on the diagonal.

An MC64 JOB-4 flavour of static pivoting: find the zero-free maximum-product
diagonal via a min-weight bipartite matching on ``-log|a_ij|``, then apply it as
a cheap gather every iteration.  Useful for matrices whose natural row order
puts small (or zero) entries on the diagonal, where KLU's own partial pivoting
would otherwise churn.

Only pattern and rough magnitudes are used, so a permutation derived from one
representative matrix stays valid for every same-pattern matrix after it — the
hot loop refills a fixed permuted structure with ``data[gather]``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def weighted_row_permutation(a: sp.spmatrix) -> np.ndarray:
    """Return ``perm`` such that ``a[perm]`` carries the largest-magnitude
    entries on its diagonal (zero-free, MC64 JOB-4 flavour).

    Raises ``ValueError`` if ``a`` is not square or is structurally singular
    (no perfect matching exists).
    """
    m = sp.csr_matrix(a).copy()
    m.eliminate_zeros()
    if m.shape[0] != m.shape[1]:
        raise ValueError("matrix must be square")
    w = m.copy()
    w.data = -np.log(np.abs(w.data))          # large |a_ij| -> small cost
    w.data -= w.data.min() - 1.0              # keep strictly positive & finite
    row_ind, col_ind = min_weight_full_bipartite_matching(w)
    if np.unique(col_ind).size != m.shape[0]:
        raise ValueError("matrix is structurally singular -- no perfect matching")
    perm = np.empty(m.shape[0], dtype=np.int64)
    perm[col_ind] = row_ind                   # row placed at diagonal slot col
    return perm


def build_row_permute_gather(a: sp.spmatrix, perm: np.ndarray):
    """Precompute the cheap apply of row permutation ``perm`` to a pinned pattern.

    Returns host arrays ``(gather, indptr, indices)`` in ``a``'s own format
    (CSR or CSC) such that, for *any* same-pattern matrix ``B``,
    ``(perm-row-permuted B).data == B.data[gather]`` with structure
    ``(indptr, indices)``.

    Vectorised (no Python loop over rows), so it stays cheap at large n.
    """
    arange = np.arange(a.nnz, dtype=float)
    if sp.isspmatrix_csr(a):
        m = sp.csr_matrix((arange, a.indices, a.indptr), shape=a.shape)[perm]
    elif sp.isspmatrix_csc(a):
        m = sp.csc_matrix(
            (arange, a.indices, a.indptr), shape=a.shape
        ).tocsr()[perm].tocsc()
    else:
        raise TypeError(f"expected CSR or CSC, got {type(a).__name__}")
    return m.data.astype(np.int64), m.indptr, m.indices
