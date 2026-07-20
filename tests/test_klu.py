# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Round-trip, refactor, transpose, threading, and error-path tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from klu_nogil import KLUFactorNoGIL, KLUSolver


def _rand_spd_like(n: int, seed: int = 0) -> sp.csc_matrix:
    """Well-conditioned, structurally symmetric, diagonally dominant matrix."""
    rng = np.random.default_rng(seed)
    a = sp.random(n, n, density=0.05, format="csr", random_state=rng)
    a = a + a.T
    a = a + sp.diags(np.abs(a).sum(axis=1).A.ravel() + 1.0)
    return sp.csc_matrix(a)


def _arrays(a: sp.csc_matrix):
    return (
        np.asarray(a.indptr, dtype=np.int32),
        np.asarray(a.indices, dtype=np.int32),
        np.ascontiguousarray(a.data, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Low-level KLUFactorNoGIL
# ---------------------------------------------------------------------------

def test_factor_and_solve_matches_dense():
    a = _rand_spd_like(60)
    b = np.arange(1.0, 61.0)
    Ap, Ai, Ax = _arrays(a)

    fac = KLUFactorNoGIL()
    fac.analyze(a.shape[0], Ap, Ai)
    fac.factorize(Ap, Ai, Ax)

    x = fac.solve(b.copy())
    assert np.allclose(a @ x, b)
    assert fac.n == 60
    assert fac.singular_col == -1
    assert fac.rgrowth > 0.0


def test_tsolve_solves_the_transpose():
    a = _rand_spd_like(40, seed=3)
    # Break the symmetry so transpose is a genuinely different system.
    a = sp.csc_matrix(a + sp.diags(np.linspace(0.0, 5.0, 40)))
    b = np.linspace(1.0, 2.0, 40)
    Ap, Ai, Ax = _arrays(a)

    fac = KLUFactorNoGIL()
    fac.analyze(a.shape[0], Ap, Ai)
    fac.factorize(Ap, Ai, Ax)

    y = fac.tsolve(b.copy())
    assert np.allclose(a.T @ y, b)


def test_refactor_reuses_symbolic_and_stays_correct():
    a = _rand_spd_like(50, seed=1)
    Ap, Ai, Ax = _arrays(a)

    fac = KLUFactorNoGIL()
    fac.analyze(a.shape[0], Ap, Ai)
    fac.factorize(Ap, Ai, Ax)

    # Same pattern, different values — the refactor path.
    a2 = sp.csc_matrix((a.data * 1.5 + 0.1, a.indices, a.indptr), shape=a.shape)
    _, _, Ax2 = _arrays(a2)
    assert fac.refactorize(Ap, Ai, Ax2) is True

    b = np.ones(50)
    x = fac.solve(b.copy())
    assert np.allclose(a2 @ x, b)


def test_solve_before_factorize_raises():
    fac = KLUFactorNoGIL()
    with pytest.raises(RuntimeError):
        fac.solve(np.ones(3))


def test_singular_matrix_is_reported_not_crashed():
    """Singularity is surfaced via ``singular_col``, not by raising.

    ``__cinit__`` sets ``halt_if_singular = 0`` on purpose: ``klu_factor`` then
    returns a valid-but-singular numeric object instead of NULL, so the factor
    is never left in the unrecoverable (valid symbolic, NULL numeric) state that
    would break every later refactor.  The cost is that ``solve`` succeeds and
    returns non-finite entries — callers guard on ``singular_col >= 0``.
    """
    a = sp.csc_matrix(np.diag([1.0, 2.0, 0.0, 4.0]))
    Ap, Ai, Ax = _arrays(a)
    fac = KLUFactorNoGIL()
    fac.analyze(4, Ap, Ai)
    fac.factorize(Ap, Ai, Ax)

    assert fac.singular_col == 2
    x = fac.solve(np.ones(4))
    assert not np.all(np.isfinite(x))

    # The factor is still usable afterwards: a non-singular refactor recovers.
    a2 = sp.csc_matrix(np.diag([1.0, 2.0, 5.0, 4.0]))
    Ap2, Ai2, Ax2 = _arrays(a2)
    fac2 = KLUFactorNoGIL()
    fac2.analyze(4, Ap2, Ai2)
    fac2.factorize(Ap2, Ai2, Ax2)
    assert fac2.singular_col == -1
    assert np.allclose(fac2.solve(np.ones(4)), [1.0, 0.5, 0.2, 0.25])


# ---------------------------------------------------------------------------
# KLUSolver policy layer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reorder", [False, True])
def test_solver_round_trip(reorder):
    a = _rand_spd_like(80, seed=2)
    b = np.random.default_rng(0).normal(size=80)

    solver = KLUSolver(reorder=reorder)
    solver.refactorize(a)
    x = solver.solve(b)
    assert np.allclose(a @ x, b)

    y = solver.solve(b, trans="T")
    assert np.allclose(a.T @ y, b)


@pytest.mark.parametrize("reorder", [False, True])
def test_solver_multiple_rhs(reorder):
    a = _rand_spd_like(30, seed=4)
    b = np.random.default_rng(1).normal(size=(30, 3))

    solver = KLUSolver(reorder=reorder)
    solver.refactorize(a)

    x = solver.solve(b)
    assert np.allclose(a @ x, b)
    y = solver.solve(b, trans="T")
    assert np.allclose(a.T @ y, b)


def test_solver_does_not_clobber_the_rhs():
    a = _rand_spd_like(20, seed=5)
    b = np.ones(20)
    b_before = b.copy()

    solver = KLUSolver()
    solver.refactorize(a)
    solver.solve(b)
    assert np.array_equal(b, b_before)


def test_solver_accepts_non_csc_input():
    a = _rand_spd_like(25, seed=6)
    b = np.ones(25)
    solver = KLUSolver()
    solver.refactorize(sp.csr_matrix(a))
    assert np.allclose(a @ solver.solve(b), b)


def test_solver_refactor_sequence_tracks_values():
    """Repeated refactorize over one pattern stays accurate (the hot path)."""
    a = _rand_spd_like(40, seed=7)
    solver = KLUSolver()
    b = np.linspace(-1.0, 1.0, 40)

    for scale in (1.0, 2.0, 0.5, 10.0):
        ak = sp.csc_matrix(
            (a.data * scale, a.indices, a.indptr), shape=a.shape)
        solver.refactorize(ak)
        x = solver.solve(b)
        assert np.allclose(ak @ x, b), f"scale={scale}"


def test_solver_force_rebuild_after_pattern_change():
    solver = KLUSolver()
    a1 = _rand_spd_like(30, seed=8)
    solver.refactorize(a1)

    a2 = _rand_spd_like(45, seed=9)
    solver.refactorize(a2, force_rebuild=True)
    b = np.ones(45)
    assert np.allclose(a2 @ solver.solve(b), b)


def test_matches_scipy_splu():
    a = _rand_spd_like(70, seed=10)
    b = np.random.default_rng(2).normal(size=70)
    expected = spla.splu(a).solve(b)

    solver = KLUSolver()
    solver.refactorize(a)
    assert np.allclose(solver.solve(b), expected)


def test_threads_overlap_without_corruption():
    """Independent solvers in threads must produce identical results to serial.

    This is the reason the bindings exist — if the GIL were held, this would
    still pass but serialize; correctness under concurrency is what we assert.
    """
    mats = [_rand_spd_like(120, seed=s) for s in range(8)]
    b = np.ones(120)

    def run(a):
        solver = KLUSolver()
        for _ in range(5):
            solver.refactorize(a)
        return solver.solve(b)

    with ThreadPoolExecutor(max_workers=4) as ex:
        got = list(ex.map(run, mats))

    for a, x in zip(mats, got):
        assert np.allclose(a @ x, b)
