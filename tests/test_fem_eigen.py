"""Block Lanczos for B x = θ A x (fem/eigen.py) against dense eigenvalues."""

import numpy as np
import pytest
import scipy.linalg as la

from kstruct.fem.eigen import NoConvergence, largest_eigenpairs


def _pencil(theta, seed=0):
    """(A, B) with A positive definite and the given eigenvalues θ of B x = θ A x."""
    rng = np.random.default_rng(seed)
    n = len(theta)
    L = np.tril(rng.normal(size=(n, n)), -1) * 0.1 + np.diag(rng.uniform(1, 30, n))
    Q, _ = la.qr(rng.normal(size=(n, n)))
    X = L @ Q  # A = X Xᵀ, B = X Θ Xᵀ: Bx = θAx for x = X⁻ᵀ e
    return X @ X.T, X @ np.diag(theta) @ X.T


def _run(A, B, k, **options):
    factor = la.cho_factor(A)
    return largest_eigenpairs(
        lambda f: la.cho_solve(factor, f), lambda x: B @ x, len(A), k, **options
    )


def _check(A, B, theta, x, expected):
    assert theta == pytest.approx(expected, rel=1e-9)
    assert x.T @ A @ x == pytest.approx(np.eye(len(theta)), abs=1e-8)
    assert np.abs(B @ x - (A @ x) * theta).max() < 1e-6 * np.abs(A @ x).max() * theta[0]


def test_largest_pairs_with_repeated_values():
    """Like a round bar: every bending frequency twice."""
    spectrum = np.r_[np.repeat(1.0 / np.arange(1, 6) ** 2, 2), 1.0 / np.linspace(40, 4000, 390)]
    A, B = _pencil(spectrum)
    theta, x = _run(A, B, 6)
    _check(A, B, theta, x, np.sort(spectrum)[::-1][:6])


def test_indefinite_pencil_gives_the_positive_end_only():
    """Buckling: the reversed load has far larger |θ|, which must not come back."""
    rng = np.random.default_rng(3)
    spectrum = np.r_[0.4, 0.3, 0.1, -5.0, -3.0, -2.0, rng.uniform(-1e-3, 1e-3, 294)]
    A, B = _pencil(spectrum)
    theta, x = _run(A, B, 3)
    _check(A, B, theta, x, [0.4, 0.3, 0.1])


def test_values_under_the_floor_are_left_out():
    rng = np.random.default_rng(4)
    noise = rng.uniform(-1e-7, 1e-7, 197)
    A, B = _pencil(np.r_[0.5, -5.0, -3.0, noise])
    theta, _ = _run(A, B, 4, floor=1e-4)
    assert theta == pytest.approx([0.5], rel=1e-9)
    A, B = _pencil(np.r_[-0.5, -5.0, -3.0, noise])  # nothing buckles
    assert len(_run(A, B, 4, floor=1e-4)[0]) == 0


def test_tiny_problem_is_solved_in_full():
    spectrum = np.array([3.0, 2.0, 1.0, 0.5, -1.0])
    A, B = _pencil(spectrum)
    theta, x = _run(A, B, 10)  # more than there are: all the positive ones
    _check(A, B, theta, x, [3.0, 2.0, 1.0, 0.5])


def test_same_digits_on_every_run_and_no_endless_search():
    spectrum = 1.0 / np.linspace(1, 60, 300) ** 2
    A, B = _pencil(spectrum)
    first, second = _run(A, B, 5), _run(A, B, 5)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])
    clustered = np.linspace(1.0, 1.001, 300)  # nothing stands out
    A, B = _pencil(clustered)
    with pytest.raises(NoConvergence):
        _run(A, B, 5, max_vectors=40, tolerance=1e-14)
