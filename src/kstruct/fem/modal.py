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
    if project.carried:  # what stands on it swings with it
        from kstruct.fem.carried import carried_mass

        extra = carried_mass(project, mesh)
        M = M if extra is None else (M + extra).tocsr()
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
    system: ModalSystem, mesh: FEMesh, k: int, multiplicity: int = 1, loose: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The k lowest eigenpairs (ω², φ over the unknowns), ascending. `multiplicity`: how
    many of them may share one value (zero, for bodies that float free). loose: nothing
    holds the parts, so the lowest ones are rigid motions."""
    n = len(system.unknowns)
    k = min(k, n - 2)
    # shift slightly below zero so rigid-body (zero) modes don't make K - σM singular
    sigma = -1.0 * (2 * np.pi) ** 2
    if loose:
        # 1 Hz is next to nothing on a part of a few millimetres (first real mode 50 kHz):
        # the rigid motions then drown the others and a made-up mode appeared at 2 kHz
        sigma = min(sigma, -1e-10 * _stiffest(system))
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


def _stiffest(system: ModalSystem) -> float:
    """Scale of the highest ω² of the mesh (its stiffest, lightest node)."""
    return float((system.Kf.diagonal() / system.Mf.diagonal()).max())


def rigid_modes(
    system: ModalSystem, mesh: FEMesh, omega2: np.ndarray, phi: np.ndarray
) -> np.ndarray:
    """(m,) bool: which modes are a part moving as a whole with nothing to push it back.
    Their computed frequency is round-off, and round-off grows with the stiffest element:
    0.01-0.3 Hz on a part of a few millimetres, where a fixed limit let them pass as
    'natural frequencies of 0.0 Hz'. So a frequency within reach of round-off counts as
    rigid when the shape is one: every part moves without deforming."""
    rigid = omega2 < (2 * np.pi * RIGID_HZ) ** 2
    round_off = 1e-12 * _stiffest(system)
    doubtful = np.flatnonzero(~rigid & (omega2 < round_off))
    if len(doubtful) == 0:
        return rigid
    shape = system.T @ phi[:, doubtful]
    left_over = np.zeros(len(doubtful))
    for pid in np.unique(mesh.tet_part):
        nodes = mesh.part_nodes(int(pid))
        rows = (nodes[:, None] * 3 + np.arange(3)).ravel()
        B = rigid_body_modes(mesh.nodes[nodes])
        fit = B @ np.linalg.lstsq(B, shape[rows], rcond=None)[0]
        left_over += ((shape[rows] - fit) ** 2).sum(axis=0)
    rigid[doubtful] = left_over < 1e-6 * (shape**2).sum(axis=0)
    return rigid


def solve_modal(
    project: Project,
    mesh: FEMesh,
    materials: dict[int, Material],
    n_modes: int = 6,
    progress: Progress | None = None,
) -> ModalResult:
    from kstruct.fem.carried import analysis_project

    project = analysis_project(project)
    report = progress or (lambda frac, msg: None)
    n_dof = mesh.n_nodes * 3
    report(0.05, tr("경계조건 준비 중"))
    report(0.15, tr("강성·질량 행렬 조립 중"))
    system = modal_system(project, mesh, materials)
    M = system.M

    report(0.4, tr("고유진동수 계산 중"))
    loose = not project.fixtures
    extra = 6 * system.groups if loose else 0
    # far enough to say whether the machine's own frequency meets a mode
    beyond = RESONANCE_MARGIN * project.operating_frequency
    wanted = n_modes
    while True:
        omega2, phi = eigenmodes(system, mesh, wanted + extra, max(extra, 1), loose)
        freq = np.sqrt(np.clip(omega2, 0, None)) / (2 * np.pi)
        keep = ~rigid_modes(system, mesh, omega2, phi)
        rigid = int((~keep).sum())
        if not loose and rigid:
            raise SolverError("unstable")
        if rigid > extra and len(freq) >= wanted + extra:
            extra = rigid  # more mechanisms than expected: ask for as many modes again
            continue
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
