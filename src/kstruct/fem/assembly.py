"""Global matrix assembly, boundary conditions and linear solve."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from kstruct.fem import pardiso, tet10
from kstruct.fem.mesh import FEMesh
from kstruct.model import Material

CHUNK = 4000  # elements per assembly batch (bounds peak memory)
# measured: at 90k DOF the direct solve (21 s) still beats AMG (25 s); contact and bolt
# preload loops factorize several times, so the direct path is kept up to this size
DIRECT_SOLVER_MAX_DOF = 120_000
# A refactorization costs about this many back-substitutions per nonzero-per-column of
# the factor (measured 0.17-0.30 from 17k to 85k DOF); the contact loop uses it to choose
# between a low-rank update and a fresh factorization without timing anything
REFACTOR_COLUMNS_PER_FILL = 0.25
AMG_BREAKEVEN = 2.0  # AMG setup is worth about this many preconditioned CG solves

# PARDISO (MKL, Windows/Linux x86-64): measured 18-55x faster factorization than SuperLU
# (85k-DOF bracket 16.2 s -> 0.9 s, 73k-DOF bolted joint 52 s -> 1.2 s, same answers),
# so with it the direct path is kept for much larger models (73k DOF peaked at 320 MB;
# fill grows about as n^(4/3), so 300k DOF stays near 2.3 GB)
PARDISO_MIN_DOF = 2_000  # below this SuperLU is as fast and starts no threads
PARDISO_MAX_DOF = 300_000
# a factor pivot below this fraction of its diagonal entry means K is singular (a part
# not held): an exact singularity came out at 1.7e-14, a 1e-9 stabilising spring at 5e-10
PARDISO_PIVOT_TOL = 1e-12
# refactorization vs low-rank update break-even for PARDISO: a factorization costs about
# this many (batched) back-substitutions per nonzero-per-column of the factor (73k DOF:
# 1.2 s factorization, 0.02 s per batched column, 460 nonzeros per column)
PARDISO_REFACTOR_COLUMNS_PER_FILL = 0.12

# Where a system can be solved either way (constraints eliminated, no contact), up to this
# size a PARDISO factorization beats p-multigrid CG (fem/multigrid.py): 33k DOF 0.5 s vs
# 2.3 s, 85k 2.3 vs 5.3 s, 245k 12 vs 11 s and 3 GB more memory (measured on the same
# machine) -- and further load cases or Newton steps then cost next to nothing.
PARDISO_PREFERRED_DOF = 150_000

log = logging.getLogger(__name__)

Progress = Callable[[float, str], None]


class SolverError(Exception):
    """An analysis that cannot be done as set up. `parts`: the parts it is about, when the
    solver knows (the UI paints them)."""

    def __init__(self, *args, parts=()) -> None:
        super().__init__(*args)
        self.parts = tuple(parts)
        self.case: str | None = None  # name of the load case, when there are several


class TooLarge(SolverError):
    """The analysis needs a factorization (penalty contact, bolt springs) and the system
    is bigger than the direct solvers take on."""

    def __init__(self, dof: int, limit: int) -> None:
        super().__init__("too large")
        self.dof, self.limit = dof, limit


def direct_limit() -> int:
    """Largest system make_solver factorizes: PARDISO where MKL is present, SuperLU
    otherwise. Above it comes AMG-preconditioned CG, which does not converge once penalty
    contact rows are in the matrix: a 1.75M-DOF wheel on the floor ran 56 min and then
    failed (or ran out of memory setting AMG up)."""
    return PARDISO_MAX_DOF if pardiso.available() else DIRECT_SOLVER_MAX_DOF


def direct_preferred(n: int) -> bool:
    """Factorize n unknowns rather than iterate, given the choice."""
    return n <= PARDISO_PREFERRED_DOF and pardiso.available()


def require_direct(n: int) -> None:
    """Refuse at once an analysis that must factorize n unknowns but cannot."""
    limit = direct_limit()
    if n > limit:
        raise TooLarge(n, limit)


def element_dofs(tets: np.ndarray) -> np.ndarray:
    """(E, 30) global DOF numbers in [u0x u0y u0z u1x ...] order."""
    return (tets[:, :, None] * 3 + np.arange(3)).reshape(len(tets), 30)


def element_materials(mesh: FEMesh, materials: dict[int, Material]) -> list[Material]:
    return [materials[int(pid)] for pid in mesh.tet_part]


def nodal_average(mesh: FEMesh, values: np.ndarray) -> np.ndarray:
    """(E, 10, k) element nodal values -> (N, k) averages over the elements at each node
    (one sparse product; np.add.at is an order of magnitude slower)."""
    n_entries = mesh.tets.size
    scatter = sp.csr_matrix(
        (np.ones(n_entries), (mesh.tets.ravel(), np.arange(n_entries))),
        shape=(mesh.n_nodes, n_entries),
    )
    count = np.asarray(scatter.sum(axis=1)).ravel()
    return (scatter @ values.reshape(n_entries, -1)) / np.maximum(count, 1)[:, None]


class NodePattern:
    """Sparsity of the matrices of a mesh, node by node: every pair of nodes that share an
    element is a 3×3 block. Finding it (a sort) used to be done for every matrix, entry by
    entry and chunk by chunk; now it is done once per mesh on a ninth of the entries, and
    a matrix is the element blocks summed into place."""

    def __init__(self, tets: np.ndarray, n_nodes: int) -> None:
        self.n = n_nodes
        self.n_elements = len(tets)
        t = tets.astype(np.int64)
        keys = (t[:, :, None] * n_nodes + t[:, None, :]).ravel()
        found, slot = np.unique(keys, return_inverse=True)
        self.slot = slot.astype(np.int32 if len(found) < 2**31 else np.int64)
        self.indices = (found % n_nodes).astype(np.int32)
        self.indptr = np.zeros(n_nodes + 1, dtype=np.int32)
        np.cumsum(np.bincount(found // n_nodes, minlength=n_nodes), out=self.indptr[1:])

    def add(self, total: np.ndarray, sl: slice, blocks: np.ndarray, only=None) -> None:
        """Add element values (e, 10, 10) or (e, 10, 10, 3, 3) of the elements sl (or of
        those numbered `only` within sl) to `total` (nnz,) or (nnz, 3, 3)."""
        slot = self.slot[sl.start * 100 : sl.stop * 100]
        if only is not None:
            slot = slot.reshape(-1, 100)[only].ravel()
        flat = blocks.reshape(len(slot), -1)
        out = total.reshape(len(total), -1)
        for c in range(flat.shape[1]):
            out[:, c] += np.bincount(slot, weights=flat[:, c], minlength=len(total))

    def scalar(self, values: np.ndarray) -> sp.csr_matrix:
        """(N, N) matrix of one value per pair of nodes."""
        return sp.csr_matrix((values, self.indices, self.indptr), shape=(self.n, self.n))

    def blocks(self, values: np.ndarray) -> sp.csr_matrix:
        """(3N, 3N) matrix of one 3×3 block per pair of nodes."""
        size = 3 * self.n
        K = sp.bsr_matrix((values, self.indices, self.indptr), shape=(size, size)).tocsr()
        K.has_sorted_indices = True
        return K


def node_pattern(mesh: FEMesh) -> NodePattern:
    """The pattern of the mesh, kept with it (stiffness, mass, geometric stiffness and the
    Newton tangents all share it)."""
    pattern = getattr(mesh, "_node_pattern", None)
    if pattern is None or pattern.n != mesh.n_nodes or pattern.n_elements != len(mesh.tets):
        pattern = NodePattern(mesh.tets, mesh.n_nodes)
        mesh._node_pattern = pattern
    return pattern


def chunks(n: int):
    """Slices of at most CHUNK elements."""
    return (slice(start, min(start + CHUNK, n)) for start in range(0, n, CHUNK))


def part_property(mesh: FEMesh, materials: dict[int, Material], attr: str) -> np.ndarray:
    out = np.empty(len(mesh.tet_part))
    for pid in np.unique(mesh.tet_part):
        out[mesh.tet_part == pid] = getattr(materials[int(pid)], attr)
    return out


def d_matrices(mesh: FEMesh, materials: dict[int, Material], sl: slice) -> np.ndarray:
    parts = mesh.tet_part[sl]
    D = np.empty((len(parts), 6, 6))
    for pid in np.unique(parts):
        m = materials[int(pid)]
        D[parts == pid] = tet10.elasticity_matrix(m.youngs_modulus, m.poisson_ratio)
    return D


def stiffness_matrix(mesh: FEMesh, materials: dict[int, Material]) -> sp.csr_matrix:
    pattern = node_pattern(mesh)
    E = part_property(mesh, materials, "youngs_modulus")
    nu = part_property(mesh, materials, "poisson_ratio")
    values = np.zeros((len(pattern.indices), 3, 3))
    for sl in chunks(len(mesh.tets)):
        pattern.add(values, sl, tet10.stiffness_blocks(mesh.nodes[mesh.tets[sl]], E[sl], nu[sl]))
    return pattern.blocks(values)


def mass_matrix(mesh: FEMesh, materials: dict[int, Material]) -> sp.csr_matrix:
    pattern = node_pattern(mesh)
    rho = part_property(mesh, materials, "density")
    values = np.zeros(len(pattern.indices))
    for sl in chunks(len(mesh.tets)):
        pattern.add(values, sl, tet10.nodal_mass(mesh.nodes[mesh.tets[sl]], rho[sl]))
    return per_axis(pattern.scalar(values))


def per_axis(S: sp.csr_matrix) -> sp.csr_matrix:
    """(3N, 3N) matrix that applies the nodal (N, N) matrix S to x, y and z alike."""
    return sp.kron(S, sp.identity(3), format="csr")


def rigid_body_modes(nodes: np.ndarray) -> np.ndarray:
    """(3N, 6) translations + rotations, used as near-nullspace for AMG."""
    n = len(nodes)
    c = nodes - nodes.mean(axis=0)
    B = np.zeros((n, 3, 6))
    for i in range(3):
        B[:, i, i] = 1
    x, y, z = c.T
    B[:, 0, 3], B[:, 1, 3] = -y, x
    B[:, 1, 4], B[:, 2, 4] = -z, y
    B[:, 0, 5], B[:, 2, 5] = z, -x
    return B.reshape(3 * n, 6)


def make_solver(K: sp.csr_matrix, near_null: np.ndarray):
    """Factorize once, solve many right-hand sides: returns `solve(f) -> x` for f (n,) or
    a block (n, m), which the direct solvers do several times faster per column.

    near_null: rigid body modes restricted to the same DOFs (for AMG).
    A singular K (part not held in place) raises SolverError("unstable").
    """
    import warnings

    n = K.shape[0]
    if PARDISO_MIN_DOF <= n <= PARDISO_MAX_DOF and pardiso.available():
        solve = factorized(K)
        if solve is not None:
            return solve
    if n <= DIRECT_SOLVER_MAX_DOF:
        with warnings.catch_warnings():
            warnings.simplefilter("error", spla.MatrixRankWarning)
            try:
                # K is symmetric positive definite: symmetric minimum-degree ordering with
                # plain diagonal pivots. Partial pivoting (SuperLU's default) wrecks the
                # ordering once stiff penalty ties are present (30x more fill, 30x slower).
                lu = spla.splu(
                    K.tocsc(),
                    permc_spec="MMD_AT_PLUS_A",
                    options={"SymmetricMode": True, "DiagPivotThresh": 0.0},
                )
            except (RuntimeError, spla.MatrixRankWarning) as e:
                raise SolverError("unstable") from e

        def solve(f: np.ndarray) -> np.ndarray:
            x = lu.solve(f)
            if not np.all(np.isfinite(x)):
                raise SolverError("unstable")
            return x

        solve.breakeven = REFACTOR_COLUMNS_PER_FILL * lu.nnz / max(n, 1)
        return solve

    import pyamg

    ml = pyamg.smoothed_aggregation_solver(
        K, B=near_null, symmetry="symmetric", strength="symmetric"
    )

    def solve(f: np.ndarray) -> np.ndarray:
        if f.ndim == 2:
            return np.column_stack([solve(column) for column in f.T])
        residuals: list[float] = []
        x = ml.solve(f, tol=1e-9, accel="cg", maxiter=800, residuals=residuals)
        if residuals and residuals[-1] > 1e-6 * residuals[0]:
            raise SolverError("not converged")
        if not np.all(np.isfinite(x)):
            raise SolverError("unstable")
        return x

    solve.breakeven = AMG_BREAKEVEN
    return solve


def factorized(K: sp.csr_matrix):
    """PARDISO factorization of the SPD K, or None to fall back to SuperLU / AMG: a K
    that is not positive definite (singular, or an indefinite buckling shift) is left
    to them so that they diagnose it exactly as before."""
    try:
        factor = pardiso.factorize(K)
        df, da = factor.pivots()
    except pardiso.PardisoError as e:
        log.info("PARDISO declined (%s): using SuperLU", e)
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        smallest = float(np.min(df / np.abs(da))) if len(df) else 1.0
    if not smallest > PARDISO_PIVOT_TOL:
        factor.free()
        log.info("PARDISO: relative pivot %.1e, treating K as singular", smallest)
        return None

    def solve(f: np.ndarray) -> np.ndarray:
        x = factor.solve(f)
        if not np.all(np.isfinite(x)):
            raise SolverError("unstable")
        return x

    solve.breakeven = PARDISO_REFACTOR_COLUMNS_PER_FILL * factor.nnz_factor / K.shape[0]
    solve.factor = factor  # keeps the factorization alive as long as the solver
    return solve


def definite_solver(K: sp.csr_matrix):
    """Direct solver of K when it is positive definite, else None (also when K is too
    large to factorize): a proof that no eigenvalue has crossed zero."""
    n = K.shape[0]
    if PARDISO_MIN_DOF <= n <= PARDISO_MAX_DOF and pardiso.available():
        return factorized(K)
    if n > DIRECT_SOLVER_MAX_DOF:
        return None
    try:
        lu = spla.splu(
            K.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            options={"SymmetricMode": True, "DiagPivotThresh": 0.0},
        )
    except RuntimeError:  # exactly singular
        return None
    # pivoted on the diagonal alone the signs of U's diagonal are those of the eigenvalues
    if not np.array_equal(lu.perm_r, lu.perm_c) or not np.all(lu.U.diagonal() > 0):
        return None
    return lu.solve


def solve_spd(K: sp.csr_matrix, f: np.ndarray, near_null: np.ndarray) -> np.ndarray:
    """Solve K x = f once for a symmetric positive definite K (free DOFs only)."""
    return make_solver(K, near_null)(f)
