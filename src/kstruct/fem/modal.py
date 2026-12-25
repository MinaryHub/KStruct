"""Natural frequencies and mode shapes: K φ = ω² M φ."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla

from kstruct.fem.assembly import (
    SolverError,
    inverse_operator,
    mass_matrix,
    rigid_body_modes,
    stiffness_matrix,
)
from kstruct.fem.bolts import bolt_stiffness_and_preload, build_bolts
from kstruct.fem.constraints import build_constraints
from kstruct.fem.mesh import FEMesh
from kstruct.i18n import tr
from kstruct.model import Material, Project

Progress = Callable[[float, str], None]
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
    """Stiffness and mass restricted to the free DOFs, shared by the modal and the
    harmonic (frequency response) analyses."""

    K: object  # full (3N, 3N) stiffness, constraints' penalty and springs included
    M: object
    free: np.ndarray
    Kf: object  # csc, free DOFs
    Mf: object
    constraints: object  # fem.constraints.Constraints
    scale: float  # penalty stiffness scale (for the penalty equations' forces)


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
    K = stiffness_matrix(mesh, materials)
    scale = K.diagonal().max()
    K = K + c.penalty_matrix(n_dof, scale) + c.spring_matrix()
    K = K + bolt_stiffness_and_preload(build_bolts(project, mesh), n_dof)[0]
    M = mass_matrix(mesh, materials)
    if project.carried:  # what stands on it swings with it
        from kstruct.fem.carried import carried_mass

        extra = carried_mass(project, mesh)
        M = M if extra is None else (M + extra).tocsr()
    free = np.flatnonzero(~c.fixed)
    return ModalSystem(K, M, free, K[free][:, free].tocsc(), M[free][:, free].tocsc(), c, scale)


def eigenmodes(
    system: ModalSystem, mesh: FEMesh, k: int, loose: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The k lowest eigenpairs (ω², φ over the free DOFs), ascending. loose: nothing holds
    the parts, so the lowest ones are rigid motions."""
    k = min(k, len(system.free) - 2)
    # shift slightly below zero so rigid-body (zero) modes don't make K - σM singular
    sigma = -1.0 * (2 * np.pi) ** 2
    if loose:
        # 1 Hz is next to nothing on a part of a few millimetres (first real mode 50 kHz):
        # the rigid motions then drown the others and a made-up mode appeared at 2 kHz
        sigma = min(sigma, -1e-10 * _stiffest(system))
    Kf, Mf = system.Kf, system.Mf
    try:
        # K - σM = K + |σ|M is positive definite even for a free-floating part
        OPinv = inverse_operator(Kf - sigma * Mf, rigid_body_modes(mesh.nodes)[system.free])
        omega2, phi = spla.eigsh(Kf, k=k, M=Mf, sigma=sigma, which="LM", OPinv=OPinv)
    except (RuntimeError, spla.ArpackNoConvergence) as e:
        raise SolverError("not converged") from e
    order = np.argsort(omega2)
    return omega2[order], phi[:, order]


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
    shape = np.zeros((mesh.n_nodes * 3, len(doubtful)))
    shape[system.free] = phi[:, doubtful]
    left_over = np.zeros(len(doubtful))
    for pid in np.unique(mesh.tet_part):
        nodes = mesh.part_nodes(int(pid))
        rows = (nodes[:, None] * 3 + np.arange(3)).ravel()
        B = rigid_body_modes(mesh.nodes[nodes])
        fit = B @ np.linalg.lstsq(B, shape[rows], rcond=None)[0]
        left_over += ((shape[rows] - fit) ** 2).sum(axis=0)
    rigid[doubtful] = left_over < 1e-6 * (shape**2).sum(axis=0)
    return rigid


def _loose_bodies(project: Project) -> int:
    """Groups of parts joined to each other: each moves freely in 6 ways when nothing
    holds it."""
    group = {p.id: p.id for p in project.parts}
    links = [(c.faces_a, c.faces_b) for c in project.connections]
    links += [([b.hole_a], [b.hole_b]) for b in project.bolts]
    for a, b in links:
        joined = {group[r.part_id] for r in [*a, *b] if r.part_id in group}
        for pid, g in group.items():
            if g in joined:
                group[pid] = min(joined)
    return len(set(group.values()))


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
    M, free = system.M, system.free

    report(0.4, tr("고유진동수 계산 중"))
    extra = 0 if project.fixtures else 6 * _loose_bodies(project)
    while True:
        omega2, phi = eigenmodes(system, mesh, n_modes + extra, loose=not project.fixtures)
        freq = np.sqrt(np.clip(omega2, 0, None)) / (2 * np.pi)
        keep = ~rigid_modes(system, mesh, omega2, phi)
        rigid = int((~keep).sum())
        if project.fixtures or rigid <= extra or len(freq) < n_modes + extra:
            break
        extra = rigid  # more mechanisms than expected: ask for as many modes again
    if project.fixtures and rigid:
        raise SolverError("unstable")
    freq, phi = freq[keep][:n_modes], phi[:, keep][:, :n_modes]

    shapes = np.zeros((len(freq), n_dof))
    shapes[:, free] = phi.T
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
