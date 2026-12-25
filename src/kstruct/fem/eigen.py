"""Eigenpairs of B x = θ A x for a symmetric positive definite A: block Lanczos.

Natural frequencies (A = K + |σ| M, B = M, θ = 1/(ω² + |σ|)) and buckling (A = K,
B = −K_G, θ = 1/λ) both ask for the largest θ of such a pencil. ARPACK gets them one
back-substitution at a time; a sparse direct solver is several times faster per vector
when it is given a block of right-hand sides at once, and multiplying by a block costs
less per vector as well. Lanczos on A⁻¹B in the A inner product needs one solve and one
multiplication by B per block; A itself is never applied, because A·(A⁻¹B V) = B V is
known already. The largest *algebraic* θ are what is wanted, so buckling does not spend
vectors on the load-reversal modes (θ < 0) that ARPACK's shift-invert found first.

The basis is kept in full and re-orthogonalised twice (a few dozen vectors: small
against the factorization), so no spurious copies appear, and a block start finds
repeated eigenvalues (the two bending modes of a round bar). The start block is fixed:
the same model gives the same digits on every run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

log = logging.getLogger(__name__)

BLOCK = 8
TOLERANCE = 1e-8  # residual of an eigenpair, in the A norm, relative to its θ
MAX_VECTORS = 400  # basis size at which the search is given up
DEPENDENT = 1e-10  # a new direction this small against what it came from is not new
GUARDS = 2  # pairs after the wanted ones that must have come out roughly as well
GUARD_TOLERANCE = 1e-2
START = 20261224  # seed of the start block


class NoConvergence(RuntimeError):
    """The basis filled up; `theta`, `x` hold the pairs that did converge."""

    def __init__(self, theta: np.ndarray, x: np.ndarray) -> None:
        super().__init__("block Lanczos: basis full")
        self.theta, self.x = theta, x


def _orthonormalise(W, AW, limit):
    """A-orthonormal basis of span(W): (Q, AQ, R) with W = Q R, dropping directions whose
    A-norm² is not above `limit` (rank-revealing, by the eigenvectors of WᵀAW)."""
    G = W.T @ AW
    g, U = np.linalg.eigh(0.5 * (G + G.T))
    keep = g > limit
    root = np.sqrt(g[keep])
    C = U[:, keep] / root
    return W @ C, AW @ C, (U[:, keep] * root).T


def largest_eigenpairs(
    solve: Callable[[np.ndarray], np.ndarray],
    multiply: Callable[[np.ndarray], np.ndarray],
    n: int,
    k: int,
    *,
    tolerance: float = TOLERANCE,
    block: int = BLOCK,
    max_vectors: int = MAX_VECTORS,
    floor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """The k largest θ (descending) of B x = θ A x and their vectors (n, k), xᵀAx = 1.

    solve(F) = A⁻¹F and multiply(X) = B X take (n, b) blocks. Pairs with θ ≤ floor·max|θ|
    are left out (buckling: modes of the reversed load, or far beyond any use): fewer than
    k come back when there are no more above it.
    """
    k = min(k, n)
    block = min(max(block, 1), n)
    max_vectors = min(max(max_vectors, 2 * (k + block)), n)
    rng = np.random.default_rng(START)
    F = multiply(rng.standard_normal((n, block)))  # start in the range of A⁻¹B: smooth
    W = solve(F)
    Q, AQ, _ = _orthonormalise(W, F, _smallest(W, F))
    if not Q.shape[1]:
        return np.zeros(0), np.zeros((n, 0))
    # column-major, so that the basis so far is one contiguous block; pages of vectors
    # never reached are never touched
    basis, a_basis = (np.empty((n, max_vectors + block), order="F") for _ in range(2))
    m, end = 0, 0
    T = np.zeros((0, 0))  # Vᵀ B V
    while True:
        m, end = end, end + Q.shape[1]
        basis[:, m:end], a_basis[:, m:end] = Q, AQ
        V, AV = basis[:, :end], a_basis[:, :end]
        F = multiply(Q)  # = A · (A⁻¹B Q)
        W = solve(F)
        H = V.T @ F
        T = np.block([[T, H[:m]], [H[:m].T, 0.5 * (H[m:] + H[m:].T)]])
        smallest = _smallest(W, F)
        for _ in range(2):  # Gram-Schmidt in the A inner product, twice is enough
            W, F = W - V @ H, F - AV @ H
            H = AV.T @ W
        Q, AQ, R = _orthonormalise(W, F, smallest)
        theta, S = np.linalg.eigh(T)
        theta, S = theta[::-1], S[:, ::-1]
        size = np.abs(theta).max()
        # A⁻¹B V s − θ V s lies along the next block alone: R times the end of s
        residual = np.linalg.norm(R @ S[m:], axis=0) if Q.shape[1] else np.zeros(len(theta))
        useful = theta[:k] > floor * size
        done = residual[:k] <= np.where(useful, tolerance * np.abs(theta[:k]), floor * size)
        everything = not Q.shape[1] or V.shape[1] >= n
        guards = residual[k : k + GUARDS]  # the next ones are not about to overtake
        if everything or (
            len(theta) >= k + GUARDS and done.all() and np.all(guards <= GUARD_TOLERANCE * size)
        ):
            log.debug("block Lanczos: %d vectors for %d pairs", V.shape[1], int(useful.sum()))
            return theta[:k][useful], V @ S[:, :k][:, useful]
        if V.shape[1] + block > max_vectors:
            good = useful & done
            raise NoConvergence(theta[:k][good], V @ S[:, :k][:, good])


def _smallest(W: np.ndarray, AW: np.ndarray) -> float:
    """A-norm² under which what is left of the directions W is round-off."""
    return DEPENDENT**2 * max(float(np.einsum("ij,ij->j", W, AW).max()), 0.0)
