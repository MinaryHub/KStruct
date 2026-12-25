"""Natural frequencies and mode shapes: K φ = ω² M φ."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse.csgraph import connected_components

from kstruct.fem.assembly import (
    SolverError,
    make_solver,
    mass_matrix,
    rigid_body_modes,
    stiffness_matrix,
)
from kstruct.fem.bolts import bolt_stiffness_and_preload, build_bolts
from kstruct.fem.constraints import build_constraints
from kstruct.fem.eigen import BLOCK, NoConvergence, largest_eigenpairs
from kstruct.fem.mesh import FEMesh
from kstruct.i18n import tr
from kstruct.model import Material, Project

Progress = Callable[[float, str], None]
MAX_MODES = 48  # when looking for modes up to the operating frequency
RESONANCE_MARGIN = 1.25  # times the operating frequency (the verdict looks at ±20 %)
RIGID_HZ = 1e-2  # modes below this are rigid-body motion of an unheld part


@dataclass
class ModalResult:
    mesh: FEMesh
    frequencies: np.ndarray  # (m,) Hz, ascending
    shapes: np.ndarray  # (m, N, 3) mass-normalised displacement shapes
    participation: np.ndarray  # (m, 3) effective mass fraction in X, Y, Z
    rigid_modes: int  # number of ~0 Hz modes dropped (free-floating parts)

    def near(self, frequency: float, band: float = 0.2) -> list[int]:
        """Modes within ±band of an excitation frequency (resonance risk)."""
        if frequency <= 0:
            return []
        return [i for i, f in enumerate(self.frequencies) if abs(f - frequency) <= band * frequency]


@dataclass
class ModalSystem:
    """Stiffness and mass restricted to the unconstrained unknowns û (u = T û), shared by
    the modal and the harmonic (frequency response) analyses."""

    K: object  # full (3N, 3N) stiffness with springs and bolts, no penalty terms
    M: object
    T: object  # (3N, n) csr, see Constraints.reduction
    unknowns: np.ndarray  # DOF each unknown stands for
    Kf: object  # csr, Tᵀ K T (plus the penalty terms where T is not exact)
    Mf: object
    constraints: object  # fem.constraints.Constraints
    solve: object = None  # factorized K - σM, kept for a second call of eigenmodes

    @cached_property
    def groups(self) -> int:
        """Number of bodies nothing connects (each has six rigid motions of its own)."""
        return connected_components(self.Kf, directed=False)[0]


def modal_system(project: Project, mesh: FEMesh, materials: dict[int, Material]) -> ModalSystem:
    n_dof = mesh.n_nodes * 3
    from kstruct.fem.floor import touches_floor

    if project.fixtures or touches_floor(project, mesh):  # the floor holds what rests on it
        c = build_constraints(project, mesh)
    else:  # free-free modal is legitimate: rigid modes come out at ~0 Hz and are skipped
        from kstruct.fem.constraints import Constraints, add_bonded

        c = Constraints(fixed=np.zeros(n_dof, dtype=bool))
        for conn in project.connections:
            add_bonded(c, mesh, conn)
    K, T, unknowns, Kf = constrained_stiffness(project, mesh, materials, c)
    M = mass_matrix(mesh, materials)
    return ModalSystem(K, M, T, unknowns, Kf, _reduced(M, T, unknowns), c)


def constrained_stiffness(project: Project, mesh: FEMesh, materials, c):
    """(K with the elastic supports and bolts, T, unknowns, Tᵀ K T) under the constraints c:
    eliminated exactly where possible. (Tying a steel part to a soft one with penalty
    springs shifted the frequencies of a rubber-mounted block by 0.4 %.)"""
    n_dof = mesh.n_nodes * 3
    K0 = stiffness_matrix(mesh, materials)
    K = K0 + c.spring_matrix()
    K = K + bolt_stiffness_and_preload(build_bolts(project, mesh), n_dof)[0]
    T, unknowns, exact = c.reduction()
    held = K if exact else K + c.penalty_matrix(n_dof, K0.diagonal())
    return K, T, unknowns, _reduced(held, T, unknowns)


def _reduced(A, T, unknowns):
    if T.nnz == len(unknowns):  # nothing tied: T only drops the fixed DOFs
        return A[unknowns][:, unknowns].tocsr()
    return (T.T.tocsr() @ (A @ T)).tocsr()


def eigenmodes(
    system: ModalSystem, mesh: FEMesh, k: int, multiplicity: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """The k lowest eigenpairs (ω², φ over the unknowns), ascending. `multiplicity`: how
    many of them may share one value (zero, for bodies that float free)."""
    n = len(system.unknowns)
    k = min(k, n - 2)
    # shift slightly below zero so rigid-body (zero) modes don't make K - σM singular
    sigma = -1.0 * (2 * np.pi) ** 2
    Kf, Mf = system.Kf, system.Mf
    # K - σM = K + |σ|M is positive definite even for a free-floating part
    if system.solve is None:
        system.solve = make_solver(
            (Kf - sigma * Mf).tocsr(), rigid_body_modes(mesh.nodes)[system.unknowns]
        )
    # a block finds at most as many copies of a repeated value as it has vectors
    block = max(BLOCK, multiplicity + 2)
    try:
        # M φ = θ (K - σM) φ: the largest θ = 1/(ω² - σ) are the lowest frequencies
        theta, phi = largest_eigenpairs(system.solve, lambda x: Mf @ x, n, k, block=block)
    except NoConvergence as e:
        raise SolverError("not converged") from e
    phi = phi / np.sqrt(np.einsum("ij,ij->j", phi, Mf @ phi))  # mass-normalised
    return 1.0 / theta + sigma, phi


def solve_modal(
    project: Project,
    mesh: FEMesh,
    materials: dict[int, Material],
    n_modes: int = 6,
    progress: Progress | None = None,
) -> ModalResult:
    report = progress or (lambda frac, msg: None)
    n_dof = mesh.n_nodes * 3
    report(0.05, tr("경계조건 준비 중"))
    report(0.15, tr("강성·질량 행렬 조립 중"))
    system = modal_system(project, mesh, materials)
    M = system.M

    report(0.4, tr("고유진동수 계산 중"))
    extra = 0 if project.fixtures else 6 * system.groups
    # far enough to say whether the machine's own frequency meets a mode
    beyond = RESONANCE_MARGIN * project.operating_frequency
    wanted = n_modes
    while True:
        omega2, phi = eigenmodes(system, mesh, wanted + extra, extra)
        freq = np.sqrt(np.clip(omega2, 0, None)) / (2 * np.pi)
        keep = freq > RIGID_HZ
        rigid = int((~keep).sum())
        if project.fixtures and rigid:
            raise SolverError("unstable")
        freq, phi = freq[keep][:wanted], phi[:, keep][:, :wanted]
        if len(freq) < wanted or freq[-1] > beyond or wanted >= MAX_MODES:
            break
        wanted = min(MAX_MODES, 2 * wanted)
        report(0.6, tr("운전 진동수까지 더 높은 진동수 계산 중"))
    count = max(n_modes, int(np.searchsorted(freq, beyond)) + 1)
    freq, phi = freq[:count], phi[:, :count]

    shapes = (system.T @ phi).T
    # effective modal mass fraction per direction: (φᵀ M r)² / (φᵀ M φ) / total mass
    participation = np.zeros((len(freq), 3))
    total = np.zeros(3)
    for d in range(3):
        r = np.zeros(n_dof)
        r[d::3] = 1.0
        Mr = M @ r
        total[d] = r @ Mr
        participation[:, d] = (shapes @ Mr) ** 2 / np.einsum("mi,mi->m", shapes @ M, shapes)
    participation /= total

    report(1.0, tr("완료"))
    return ModalResult(mesh, freq, shapes.reshape(len(freq), -1, 3), participation, rigid)
