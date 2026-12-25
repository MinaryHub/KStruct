"""Linear (eigenvalue) buckling: (K + λ K_G(σ)) φ = 0.

σ is the stress of a linear static solve under the project's loads; λ is the load factor
at which the structure buckles (critical load = λ × applied load).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from kstruct.fem import tet10
from kstruct.fem.assembly import (
    SolverError,
    chunks,
    d_matrices,
    definite_solver,
    element_dofs,
    make_solver,
    node_pattern,
    part_property,
    rigid_body_modes,
)
from kstruct.fem.constraints import build_constraints
from kstruct.fem.eigen import NoConvergence, largest_eigenpairs
from kstruct.fem.mesh import FEMesh
from kstruct.fem.modal import constrained_stiffness
from kstruct.fem.static import THERMAL_STRAIN, StaticResult, solve_static, temperature_change
from kstruct.i18n import N_, tr
from kstruct.model import Material, Project

Progress = Callable[[float, str], None]
NO_COMPRESSION = N_(
    "이 하중으로는 좌굴이 생기지 않습니다(누르는 힘이 없음). "
    "좌굴은 압축을 받는 가늘거나 얇은 부품에서 확인하세요."
)
NOT_BELOW = N_(
    "하중을 {n:,.0f}배로 키워도 좌굴이 생기지 않습니다. 좌굴은 압축을 받는 가늘거나 얇은 "
    "부품에서 확인하세요."
)
NOT_FOUND = N_(
    "좌굴 하중을 찾지 못했습니다. 하중이 부품을 주로 당기고 있어 누르는 쪽의 좌굴이 훨씬 큰 "
    "하중에서만 생기는 모델일 수 있습니다. 누르는 하중만 남긴 하중 케이스로 다시 확인하세요."
)
HIGHEST = 1000.0  # load factor beyond which buckling is not looked for
STEP, STEPS = 4.0, 12  # going down from there
# modes whose load factor is this many times beyond that of the reversed load are no
# buckling under the load at all (a bar in tension has some of them: the sideways squeeze
# at its clamped end), and there is no end of them to look for
IRRELEVANT = 1e-4


@dataclass
class BucklingResult:
    mesh: FEMesh
    factors: np.ndarray  # (m,) positive load factors, ascending
    shapes: np.ndarray  # (m, N, 3) normalised mode shapes (max displacement 1)
    static: StaticResult  # the pre-buckling solution


def _geometric_stiffness(mesh: FEMesh, materials: dict[int, Material], u, dT) -> sp.csr_matrix:
    """(N, N) initial-stress stiffness ∫∇N_a·σ·∇N_b dV; it acts alike on x, y and z."""
    alpha = part_property(mesh, materials, "thermal_expansion")
    pattern = node_pattern(mesh)
    values = np.zeros(len(pattern.indices))
    for sl in chunks(len(mesh.tets)):
        tets = mesh.tets[sl]
        X = mesh.nodes[tets]
        ue = u[element_dofs(tets)]
        D = d_matrices(mesh, materials, sl)
        G = np.zeros((len(tets), 10, 10))
        for p, w in zip(tet10.GAUSS_POINTS, tet10.GAUSS_WEIGHTS, strict=True):
            dNdx, det = tet10.gradients(X, p)
            eps = (tet10.strain_matrix(dNdx) @ ue[:, :, None])[:, :, 0]
            if dT is not None:
                dT_gp = dT[tets] @ tet10.shape_functions(p)
                eps = eps - np.outer(alpha[sl] * dT_gp, THERMAL_STRAIN)
            s = (D @ eps[:, :, None])[:, :, 0]
            S = s[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(-1, 3, 3)
            G += (dNdx @ S @ dNdx.transpose(0, 2, 1)) * (det * w)[:, None, None]
        pattern.add(values, sl, G)
    return pattern.scalar(values)


def _just_below(K: sp.csr_matrix, Kg: sp.csr_matrix):
    """(λ₀, solver of K + λ₀ K_G) with λ₀ below the lowest buckling factor by at most
    a factor STEP: K + λ K_G stays positive definite exactly up to that factor, so a
    factorization tells. In the pencil −K_G φ = θ (K + λ₀ K_G) φ, θ = 1/(λ − λ₀), the wanted
    modes then stand out and those of the reversed load do not. Raises when nothing buckles
    up to HIGHEST."""
    factor = HIGHEST
    if definite_solver((K + factor * Kg).tocsr()) is not None:
        raise SolverError(tr(NOT_BELOW, n=HIGHEST))
    for _ in range(STEPS):
        factor /= STEP
        solve = definite_solver((K + factor * Kg).tocsr())
        if solve is not None:
            return factor, solve
    raise SolverError(tr(NOT_FOUND))


def solve_buckling(
    project: Project,
    mesh: FEMesh,
    materials: dict[int, Material],
    n_modes: int = 4,
    progress: Progress | None = None,
) -> BucklingResult:
    from kstruct.fem.carried import analysis_project

    project = analysis_project(project)
    report = progress or (lambda frac, msg: None)
    static = solve_static(
        project, mesh, materials, lambda f, m: report(0.4 * f, tr("하중 상태 계산: {m}", m=m))
    )
    # no compression anywhere -> nothing can buckle (and ARPACK would search in vain)
    if static.principal[:, 2].min() > -1e-6 * max(static.von_mises.max(), 1e-30):
        raise SolverError(tr(NO_COMPRESSION))
    report(0.45, tr("기하 강성 행렬 조립 중"))
    n_dof = mesh.n_nodes * 3
    u = static.displacement.ravel()
    thermal = static.thermal
    dT = temperature_change(project, mesh, thermal)
    Kg = _geometric_stiffness(mesh, materials, u, dT)
    c = build_constraints(project, mesh)
    _, T, unknowns, Kf = constrained_stiffness(project, mesh, materials, c)
    TT = T.T.tocsr()
    solve = make_solver(Kf, rigid_body_modes(mesh.nodes)[unknowns])

    report(0.6, tr("좌굴 하중 계산 중"))

    # -K_G φ = θ K φ with K positive definite: the largest θ = 1/λ > 0 are the lowest
    # buckling loads, the negative ones belong to the reversed load
    def multiply(x: np.ndarray) -> np.ndarray:
        full = T @ x
        return -(TT @ (Kg @ full.reshape(mesh.n_nodes, -1)).reshape(n_dof, -1))

    shift = 0.0
    try:
        theta, phi = largest_eigenpairs(solve, multiply, len(unknowns), n_modes, floor=IRRELEVANT)
    except NoConvergence as e:
        theta, phi = e.theta, e.x
    if not len(theta):
        # nothing yet proves nothing: where the reversed load buckles something far more
        # easily (a thin strip in tension next to a column) those modes hide the others
        Kg3 = (TT @ sp.kron(Kg, sp.identity(3), format="csr") @ T).tocsr()
        shift, solve = _just_below(Kf, Kg3)
        try:
            theta, phi = largest_eigenpairs(
                solve, multiply, len(unknowns), n_modes, floor=IRRELEVANT
            )
        except NoConvergence as e:
            theta, phi = e.theta, e.x
        if not len(theta):
            raise SolverError(tr(NOT_FOUND))
    factors = shift + 1.0 / theta  # ascending
    shapes = (T @ phi).T.reshape(len(factors), -1, 3)
    peak = np.linalg.norm(shapes, axis=2).max(axis=1)
    shapes /= np.where(peak > 0, peak, 1.0)[:, None, None]
    report(1.0, tr("완료"))
    return BucklingResult(mesh, factors, shapes, static)
