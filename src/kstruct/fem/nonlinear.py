"""Nonlinear static analysis: yielding (elastic–plastic material) and large deformation.

* Material: J2 plasticity with linear isotropic hardening (fem/plasticity.py).
* Geometry: total Lagrangian — Green–Lagrange strain E = ½(FᵀF − I), second
  Piola–Kirchhoff stress S, nonlinear strain-displacement matrix B(F) and the initial
  stress (geometric) stiffness. Plasticity works additively on E, which is exact for
  large rotations and adequate for the moderate strains of metal parts.
* Solution: the load factor λ goes from 0 to 1 in increments, each solved by Newton's
  method with the consistent tangent; an increment that does not converge is halved.
  Loads are dead loads (a pressure keeps its original direction). Imposed displacements
  grow with λ.
* After the full load, a part that yielded is unloaded in two steps: what remains is the
  permanent deformation.

Where the load cannot be carried (Newton fails even with tiny steps, the tangent turns
singular, or the plastic strain runs away) the analysis stops and reports the load
factor it reached: the part collapses at about that share of the load.

Constraints are eliminated exactly where possible (u = T û, as for the multigrid path of
the linear solver), else enforced by penalty springs. Bolts are the linear solver's
springs, tightened as a first loading stage; frictionless contact opens and closes
inside the Newton iterations (small sliding). Friction and the per-case reuse of
factorizations of the linear solver are not supported here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp

from kstruct.fem import multigrid, tet10
from kstruct.fem.assembly import (
    SolverError,
    chunks,
    direct_limit,
    direct_preferred,
    element_dofs,
    element_materials,
    make_solver,
    nodal_average,
    node_pattern,
    part_property,
    require_direct,
    rigid_body_modes,
)
from kstruct.fem.constraints import Constraints, build_constraints
from kstruct.fem.contact import Anderson, stabilizer_springs
from kstruct.fem.mesh import FEMesh
from kstruct.fem.plasticity import point_material, radial_return
from kstruct.i18n import tr
from kstruct.model import ConnectionKind, Material, Project

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]

FIRST_STEP = 0.1  # load factor of the first increment
MIN_STEP = 1e-3  # smallest increment before the load is declared not carried
MAX_NEWTON = 12  # iterations per increment
TOLERANCE = 1e-5  # residual norm relative to the load (or to the first residual)
RUNAWAY_PLASTIC_STRAIN = 0.5  # beyond this the part has collapsed for any practical use
ITERATIVE_MIN_DOF = 30_000  # p-multigrid CG for the Newton systems from this size
CONTACT_EXTRA_ITERATIONS = 20  # contact pairs opening and closing need more iterations
MAX_FLIPS = 3  # open/closed changes of one contact pair within an increment
LOCK_ITERATIONS = 4  # corrections of the bolt pulls towards the exact preload
LOCK_TOLERANCE = 1e-4  # relative to the largest preload
STAB_PASSES = 40  # re-anchorings of the stabilising springs in one increment, at most
STAB_STALL = 5  # ... after which a part they still push as far is not held
STAB_DEPTH = 5  # Anderson history
STAB_SHARE = 0.1  # load share left on the springs when they cannot be let go of: loose
_THERMAL = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
_SHEAR_PAIRS = ((0, 1), (1, 2), (2, 0))  # Voigt 3, 4, 5


class NotCarried(Exception):
    """The current increment cannot be completed (no convergence / singular tangent)."""


@dataclass
class NonlinearInfo:
    plasticity: bool
    large_deformation: bool
    load_factor: float  # share of the full load that was carried (1.0 = all)
    plastic_strain: np.ndarray  # (N,) equivalent plastic strain, nodal average
    permanent: np.ndarray | None  # (N, 3) displacement left after unloading (mm)
    increments: int
    iterations: int
    limit_reason: str = ""  # why the load was not carried in full
    unloaded: bool = True  # False: taking the load away did not work out (permanent None)

    @property
    def completed(self) -> bool:
        return self.load_factor >= 1.0 - 1e-9

    @property
    def yielded(self) -> bool:
        return bool(self.plastic_strain.max() > 0)


CACHED = 128  # elements whose tangents fit the processor cache together (6x faster so)

# --- element routine ------------------------------------------------------------------


class _Elements:
    """Gradients at the four Gauss points of every element (computed once) and the
    material constants per point."""

    def __init__(self, mesh: FEMesh, materials: dict[int, Material], dT_nodes):
        X = mesh.nodes[mesh.tets]
        self.dN: list[np.ndarray] = []
        self.dv: list[np.ndarray] = []
        for p, w in zip(tet10.GAUSS_POINTS, tet10.GAUSS_WEIGHTS, strict=True):
            dNdx, det = tet10.gradients(X, p)
            self.dN.append(dNdx)
            self.dv.append(det * w)
        self.mat = point_material(element_materials(mesh, materials))
        alpha = part_property(mesh, materials, "thermal_expansion")
        self.thermal: list[np.ndarray | None] = []
        for p in tet10.GAUSS_POINTS:
            if dT_nodes is None:
                self.thermal.append(None)
            else:
                self.thermal.append(alpha * (dT_nodes[mesh.tets] @ tet10.shape_functions(p)))
        self.n = len(mesh.tets)
        self._elastic = None  # tangent blocks of the unyielded body (small strain)


def _elastic_values(el: _Elements, mesh: FEMesh) -> np.ndarray:
    """Node blocks (in the mesh's NodePattern) of the small-strain elastic stiffness: the
    tangent of every point that is not yielding right now, assembled once."""
    if el._elastic is None:
        pattern = node_pattern(mesh)
        values = np.zeros((len(pattern.indices), 3, 3))
        for sl in chunks(el.n):
            grads, dv = (np.stack([x[sl] for x in points]) for points in (el.dN, el.dv))
            pattern.add(values, sl, tet10.isotropic_blocks(grads, dv, el.mat.E[sl], el.mat.nu[sl]))
        el._elastic = values
    return el._elastic


def _deformation_gradient(ue: np.ndarray, dN: np.ndarray) -> np.ndarray:
    """F = I + Σ_a u_a ⊗ ∇N_a, (E, 3, 3)."""
    return np.eye(3) + ue.transpose(0, 2, 1) @ dN


def _strain(ue: np.ndarray, dN: np.ndarray, large: bool) -> tuple[np.ndarray, np.ndarray]:
    """Voigt strain (E, 6) and F: the identity for small strain, whose equations then are
    those of large strain with F = I."""
    F = _deformation_gradient(ue, dN)
    if large:
        C = F.transpose(0, 2, 1) @ F  # Green-Lagrange: E = (C − I)/2, shear 2 E_km = C_km
    else:
        C = F + F.transpose(0, 2, 1) - np.eye(3)
        F = np.broadcast_to(np.eye(3), F.shape)
    strain = np.empty((len(ue), 6))
    for i in range(3):
        strain[:, i] = 0.5 * (C[:, i, i] - 1)
    for row, (k, m) in zip((3, 4, 5), _SHEAR_PAIRS, strict=True):
        strain[:, row] = C[:, k, m]
    return strain, F


def _strain_matrix(dN: np.ndarray, F: np.ndarray) -> np.ndarray:
    """B (E, 6, 30): the derivative of the Voigt strain by the element displacements."""
    B = np.zeros((len(dN), 6, 10, 3))
    for k in range(3):  # δE_kk = Σ F_ik ∂N_a/∂X_k δu_ai
        B[:, k] = dN[:, :, k, None] * F[:, None, :, k]
    for row, (k, m) in zip((3, 4, 5), _SHEAR_PAIRS, strict=True):
        B[:, row] = dN[:, :, m, None] * F[:, None, :, k] + dN[:, :, k, None] * F[:, None, :, m]
    return B.reshape(len(dN), 6, 30)


def _large_strain_blocks(dN, F, S, dv, E, nu) -> np.ndarray:
    """Tangent of whole elements for large strain and the elastic material, as node blocks
    (n, 10, 10, 3, 3). All four Gauss points at once: dN (n, 4, 10, 3), F and S
    (n, 4, 3, 3), dv (n, 4). With g_a = F ∇N_a and d_ab = ∇N_a·∇N_b each contributes
    λ g_a g_bᵀ + μ g_b g_aᵀ + μ d_ab F Fᵀ, plus the initial stress ∇N_a·S·∇N_b I."""
    n = len(dN)
    lam = (E * nu / ((1 + nu) * (1 - 2 * nu)))[:, None, None, None, None]
    mu = (E / (2 * (1 + nu)))[:, None, None, None, None]
    Nt = dN.transpose(0, 1, 3, 2)
    g = (dN @ F.transpose(0, 1, 3, 2)).reshape(n, 4, 30) * np.sqrt(dv)[:, :, None]
    H = (g.transpose(0, 2, 1) @ g).reshape(n, 10, 3, 10, 3)
    d = (dN @ Nt).reshape(n, 4, 100) * dv[:, :, None]
    b = (F @ F.transpose(0, 1, 3, 2)).reshape(n, 4, 9)
    K = (d.transpose(0, 2, 1) @ b).reshape(n, 10, 10, 3, 3)
    K += H.transpose(0, 1, 3, 4, 2)
    K *= mu
    K += lam * H.transpose(0, 1, 3, 2, 4)
    initial = ((dN @ S @ Nt) * dv[:, :, None, None]).sum(axis=1)
    for i in range(3):
        K[..., i, i] += initial
    return K


def _evaluate(
    el: _Elements,
    mesh: FEMesh,
    u: np.ndarray,
    state: tuple[np.ndarray, np.ndarray],
    large: bool,
    want_matrix: bool = True,
):
    """Internal forces, tangent stiffness (or None) and the trial plastic state for the
    displacement u. state = (plastic strain (E, 4, 6), alpha (E, 4)), committed."""
    eps_p, alpha = state
    new_eps_p, new_alpha = eps_p.copy(), alpha.copy()
    forces = np.empty((el.n, 10, 3))
    # The tangent is that of the elastic body (small strain: assembled once, it does not
    # change) plus Bᵀ(D_t − D_e)B on the points that are yielding: the full BᵀDB of every
    # point was most of a Newton step.
    if want_matrix:
        pattern = node_pattern(mesh)
        values = (
            np.zeros((len(pattern.indices), 3, 3)) if large else _elastic_values(el, mesh).copy()
        )
    S_points = np.zeros((el.n, 4, 6))
    for sl in chunks(el.n):
        tets = mesh.tets[sl]
        ue = u[element_dofs(tets)].reshape(len(tets), 10, 3)
        fe = np.zeros((len(tets), 10, 3))
        points = []  # (gradients, F, S) for the large-strain tangent
        plastic = np.zeros((len(tets), 30, 30)) if want_matrix else None
        yielded = np.zeros(len(tets), dtype=bool)
        mat = el.mat.subset(sl)
        for g in range(4):
            dN, dv = el.dN[g][sl], el.dv[g][sl]
            strain, F = _strain(ue, dN, large)
            if el.thermal[g] is not None:
                strain = strain - np.outer(el.thermal[g][sl], _THERMAL)
            S, i, dD, ep, a = radial_return(strain, eps_p[sl, g], alpha[sl, g], mat, want_matrix)
            new_eps_p[sl, g], new_alpha[sl, g] = ep, a
            S_points[sl, g] = S
            St = _tensor(S)
            fe += (dN @ St @ F.transpose(0, 2, 1)) * dv[:, None, None]
            if want_matrix and large:
                points.append((dN, F, St, dv))
            if want_matrix and len(i):
                B = _strain_matrix(dN[i], F[i])
                plastic[i] += (B.transpose(0, 2, 1) @ (dD @ B)) * dv[i][:, None, None]
                yielded[i] = True
        forces[sl] = fe
        if points:
            stacked = [np.stack(x, axis=1) for x in zip(*points, strict=True)]
            stacked += [mat.E, mat.nu]
            Ke = np.empty((len(tets), 10, 10, 3, 3))
            for start in range(0, len(tets), CACHED):
                part = slice(start, start + CACHED)
                Ke[part] = _large_strain_blocks(*(x[part] for x in stacked))
            pattern.add(values, sl, Ke)
        if yielded.any():
            i = np.flatnonzero(yielded)
            blocks = plastic[i].reshape(-1, 10, 3, 10, 3).transpose(0, 1, 3, 2, 4)
            pattern.add(values, sl, blocks, i)
    f_int = np.empty((mesh.n_nodes, 3))
    for i in range(3):
        f_int[:, i] = np.bincount(
            mesh.tets.ravel(), weights=forces[:, :, i].ravel(), minlength=mesh.n_nodes
        )
    K = pattern.blocks(values) if want_matrix else None
    return f_int.ravel(), K, (new_eps_p, new_alpha), S_points


def _tensor(s: np.ndarray) -> np.ndarray:
    T = np.empty((len(s), 3, 3))
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = s[:, 3]
    T[:, 1, 2] = T[:, 2, 1] = s[:, 4]
    T[:, 2, 0] = T[:, 0, 2] = s[:, 5]
    return T


# --- constraint handling --------------------------------------------------------------


class _Space:
    """The unknowns of the Newton systems: û with u = T û + λ u_set when the constraints
    can be eliminated exactly, else the free DOFs with penalty springs P."""

    def __init__(
        self,
        c: Constraints,
        mesh: FEMesh,
        diagonal: np.ndarray,  # of the elastic stiffness
        bolts: sp.csr_matrix | None = None,
        contacts: _Contacts | None = None,
        stab: np.ndarray | None = None,
    ):
        self.c, self.mesh, self.diagonal = c, mesh, diagonal
        self.bolts, self.contacts = bolts, contacts
        # parts held only by contact (or by bolts through contact) are free to slide
        # along it: tiny springs on their DOFs keep the tangent regular (like the linear
        # contact solver; contact.stabilizer_springs). They pull toward `anchor`, which
        # each increment moves onto its solution until they carry nothing (a soft
        # structure deflecting far would otherwise hand them a real share of the load)
        n = mesh.n_nodes * 3
        self.stab = np.zeros(n) if contacts is None or stab is None else stab
        self.anchor = np.zeros(mesh.n_nodes * 3)
        self.n_dof = mesh.n_nodes * 3
        self.u_set = c.prescribed()
        self.T, self.unknowns, exact = c.reduction()
        self.TT = self.T.T.tocsr()
        self.P = None if exact else c.penalty_matrix(self.n_dof, diagonal)
        self.springs = c.spring_matrix() if c.springs else None
        self.near_null = rigid_body_modes(mesh.nodes)[self.unknowns]

    @property
    def exact(self) -> bool:
        return self.P is None

    def internal(self, f_int: np.ndarray, u: np.ndarray, penalty: bool = True) -> np.ndarray:
        """Add the other parts (supports, bolts, contact, penalty springs) to the internal
        forces of the elements."""
        if self.springs is not None:
            f_int = f_int + self.springs @ u
        if self.bolts is not None:
            f_int = f_int + self.bolts @ u
        if self.contacts is not None:
            f_int = f_int + self.contacts.force(u) + self.stab * (u - self.anchor)
        if self.P is not None and penalty:
            f_int = f_int + self.P @ u
        return f_int

    def full(self, K: sp.csr_matrix) -> sp.csr_matrix:
        """Tangent over all DOFs: elements plus the linear parts and the closed contacts."""
        for extra in (self.springs, self.bolts, self.P):
            if extra is not None:
                K = K + extra
        if self.contacts is not None:
            K = K + self.contacts.matrix() + sp.diags(self.stab, format="csr")
        return K

    def tangent(self, K: sp.csr_matrix) -> sp.csr_matrix:
        return (self.TT @ self.full(K) @ self.T).tocsr()

    def solver(self, A: sp.csr_matrix):
        """Solve A x = b for the reduced tangent: a factorization, or p-multigrid CG for
        exact systems too large for one (assembly.direct_preferred). A singular / indefinite tangent means the structure
        can no longer carry an increase of the load. The tangent repeats exactly while
        nothing yields and no contact changes (small strain): then the last
        factorization is used again."""
        last = getattr(self, "_last", None)
        if (
            last is not None
            and last[0].shape == A.shape
            and last[0].nnz == A.nnz
            and np.array_equal(last[0].indptr, A.indptr)
            and np.array_equal(last[0].indices, A.indices)
            and np.array_equal(last[0].data, A.data)
        ):
            return last[1]
        solve = self._new_solver(A)
        self._last = (A.copy(), solve)
        return solve

    def _new_solver(self, A: sp.csr_matrix):
        # penalty contact or bolt springs: multigrid does not converge with them
        direct = self.contacts is not None or self.bolts is not None or direct_preferred(A.shape[0])
        if self.exact and not direct and A.shape[0] >= ITERATIVE_MIN_DOF:
            from kstruct.fem.static import _coarse_dofs

            coarse_free = np.flatnonzero(~self.c.fixed[_coarse_dofs(self.mesh)])
            P = multigrid.dof_prolongation(self.mesh)[self.unknowns][:, coarse_free]
            try:
                pmg = multigrid.PMGSolver(A, P)

                def run(b):
                    try:
                        return pmg.solve(b)
                    except multigrid.NotSuitable:
                        return make_solver(A, self.near_null)(b)

                return run
            except multigrid.NotSuitable:
                pass
        try:
            return make_solver(A, self.near_null)
        except SolverError as e:
            raise NotCarried("singular tangent") from e


class _Contacts:
    """Frictionless node-to-surface contact inside the Newton iterations. A closed pair is
    a penalty spring on its gap g = g0 + c·u (small sliding: the pairing and normals of
    the undeformed mesh, as in the linear contact solver). After every Newton iteration
    the pairs are chosen again: a closed pair stays closed while it is compressed (g ≤ 0)
    and an open one closes once it penetrates. A pair may change at most MAX_FLIPS times
    per increment (no chatter)."""

    def __init__(self, sets, alpha: float, n_dof: int):
        self.sets, self.alpha, self.n_dof = sets, alpha, n_dof
        self.flips = [np.zeros(len(cs.active), dtype=int) for cs in sets]
        self._matrix = None  # (state, K_c) of the last assembly

    def snapshot(self) -> list[np.ndarray]:
        return [cs.active.copy() for cs in self.sets]

    def restore(self, saved: list[np.ndarray]) -> None:
        for cs, active, flips in zip(self.sets, saved, self.flips, strict=True):
            cs.active[:] = active
            flips[:] = 0

    def matrix(self) -> sp.csr_matrix:
        key = tuple(cs.active.tobytes() for cs in self.sets)
        if self._matrix is None or self._matrix[0] != key:
            K = sp.csr_matrix((self.n_dof, self.n_dof))
            for cs in self.sets:
                K = K + cs.penalty(self.n_dof, self.alpha)[0]
            self._matrix = (key, K.tocsr())
        return self._matrix[1]

    def force(self, u: np.ndarray) -> np.ndarray:
        """Spring forces of the closed pairs: α g c (pushes apart while penetrating)."""
        f = np.zeros(self.n_dof)
        for cs in self.sets:
            act = cs.active
            pull = self.alpha * cs.share[act] * cs.gap(u)[act]
            np.add.at(f, cs.dofs[act].ravel(), (cs.coefs[act] * pull[:, None]).ravel())
        return f

    def update(self, u: np.ndarray) -> bool:
        """Choose the closed pairs for u; True when any changed."""
        changed = False
        for cs, flips in zip(self.sets, self.flips, strict=True):
            g = cs.gap(u)
            new = np.where(cs.active, g <= 0.0, g < -cs.tol)
            new = np.where(flips >= MAX_FLIPS, cs.active, new)
            diff = new != cs.active
            if diff.any():
                flips += diff
                cs.active[:] = new
                changed = True
        return changed

    def new_increment(self) -> None:
        for flips in self.flips:
            flips[:] = 0

    def stats(self) -> list[tuple[int, int, int]]:
        return [(int(cs.active.sum()), len(cs.active), 0) for cs in self.sets]


@dataclass
class _Path:
    """One loading stage: λ runs 0 → 1 between the external forces f0 and f1, the imposed
    displacements between the factors set0 and set1 of their full value and the thermal
    strain between th0 and th1 of its full value."""

    f0: np.ndarray
    f1: np.ndarray
    set0: float = 0.0
    set1: float = 0.0
    th0: float = 0.0
    th1: float = 0.0

    def force(self, lam: float) -> np.ndarray:
        return self.f0 + lam * (self.f1 - self.f0)

    def moved(self, lam: float) -> float:
        return self.set0 + lam * (self.set1 - self.set0)

    def heat(self, lam: float) -> float:
        return self.th0 + lam * (self.th1 - self.th0)


# --- driver ---------------------------------------------------------------------------


def unsupported(project: Project) -> str | None:
    """Why this project cannot be solved nonlinearly (None: it can)."""
    if any(c.kind == ConnectionKind.CONTACT and c.friction > 0 for c in project.connections):
        return tr(
            "마찰이 있는 접촉은 비선형(항복·큰 변형) 해석에서 아직 지원하지 않습니다. "
            "마찰 계수를 0으로 하면 계산할 수 있습니다."
        )
    return None


def solve_nonlinear(
    project: Project,
    mesh: FEMesh,
    materials: dict[int, Material],
    progress: Progress | None = None,
):
    """Static analysis with yielding and/or large deformation (project.plasticity,
    project.large_deformation). Returns a StaticResult with `nonlinear` filled in.

    Bolts are springs as in the linear analysis; their tightening is the first loading
    stage (the pulls are then corrected so every bolt carries exactly its preload), and
    the other loads follow with the bolts held tight. Contacts (frictionless) open and
    close inside the Newton iterations."""
    from kstruct.fem.bolts import (
        axial_vectors,
        bolt_stiffness_and_preload,
        build_bolts,
        evaluate,
        thermal_pulls,
    )
    from kstruct.fem.carried import analysis_project
    from kstruct.fem.contact import CONTACT_PENALTY_FACTOR, build_contact, soften
    from kstruct.fem.static import (
        NO_EXPANSION,
        StaticResult,
        _load_vector,
        _thermal_load,
        temperature_change,
    )
    from kstruct.fem.thermal import has_thermal_loads, solve_thermal

    project = analysis_project(project)
    report = progress or (lambda frac, msg: None)
    reason = unsupported(project)
    if reason:
        raise SolverError(reason)
    plastic = bool(getattr(project, "plasticity", False))
    large = bool(getattr(project, "large_deformation", False))
    n_dof = mesh.n_nodes * 3

    report(0.02, tr("경계조건 준비 중"))
    c = build_constraints(project, mesh, contacts_as_bonded=False)
    # the floor and the walls the parts lean on: frictionless contacts for pressing and
    # lifting, and (with friction) the touching nodes held sideways, i.e. they stick
    # (Coulomb friction is not part of the Newton iteration here)
    from kstruct.fem.floor import plane_contacts, plane_nodes

    held_by_fixtures = c.fixed.copy()
    supports = plane_contacts(project, mesh, c.fixed)
    touching = []
    for plane, cs in supports:
        touching.append(int(cs.active.sum()))
        cs.friction, cs.tcoefs = 0.0, None
        if plane.friction > 0:
            nodes = plane_nodes(project, mesh, plane).touching
            c.fixed[(nodes[:, None] * 3 + np.array(plane.tangents)).ravel()] = True
    # contacts and bolt springs make the tangent a factorization job (see _Space): too
    # large for that, refuse -- unless only planes are there and none touches a node that
    # can move: then go without them and refuse only if a node reaches one after all
    unknowns = int(np.count_nonzero(~c.fixed))
    idle_planes = []
    linked = project.bolts or any(x.kind == ConnectionKind.CONTACT for x in project.connections)
    if (supports or linked) and unknowns > direct_limit():
        if linked or any(cs.active.any() for _, cs in supports):
            require_direct(unknowns)
        idle_planes = [cs for _, cs in supports]
        supports, touching = [], []
    f_mech = _load_vector(project, mesh, materials)
    thermal = None
    if has_thermal_loads(project):
        thermal = solve_thermal(
            project, mesh, materials, lambda f, m: report(0.02 + 0.08 * f, tr("열전달: {m}", m=m))
        )
    dT = temperature_change(project, mesh, thermal)
    if not plastic:  # large deformation only: nothing yields
        materials_used = {pid: _never_yields(m) for pid, m in materials.items()}
    else:
        materials_used = materials
    el = _Elements(mesh, materials_used, dT)
    zero_state = (np.zeros((el.n, 4, 6)), np.zeros((el.n, 4)))
    # scale of the penalty springs: like the linear solver, from the elastic stiffness
    from kstruct.fem.assembly import stiffness_matrix

    K0 = stiffness_matrix(mesh, materials)
    scale = K0.diagonal().max()
    connectors = build_bolts(project, mesh)
    K_bolts = bolt_stiffness_and_preload(connectors, n_dof)[0] if connectors else None
    contact_links = [x for x in project.connections if x.kind == ConnectionKind.CONTACT]
    contact_sets = [build_contact(mesh, x, project) for x in contact_links]
    contact_sets += [cs for _, cs in supports]
    soften(contact_sets, mesh, materials)
    contacts = (
        _Contacts(contact_sets, CONTACT_PENALTY_FACTOR * scale, n_dof) if contact_sets else None
    )
    stab = (
        stabilizer_springs(project, mesh, materials, K0, c.wall_dofs)
        if contacts is not None
        else None
    )
    space = _Space(c, mesh, K0.diagonal(), K_bolts, contacts, stab)
    preload = np.array([bc.bolt.preload for bc in connectors]) if connectors else np.zeros(0)
    warm_pulls = thermal_pulls(connectors, dT)  # the bolts expand as well, with the load
    if np.any(warm_pulls):
        f_mech = f_mech + bolt_stiffness_and_preload(connectors, n_dof, warm_pulls)[1]
    if preload.any():
        joined = {
            frozenset((x.faces_a[0].part_id, x.faces_b[0].part_id)) for x in project.connections
        }
        for bc in connectors:
            pair = frozenset((bc.bolt.hole_a.part_id, bc.bolt.hole_b.part_id))
            if bc.bolt.preload and pair not in joined:
                raise SolverError("bolt without contact")
    if not np.any(f_mech) and not np.any(space.u_set) and dT is None and not preload.any():
        raise SolverError(tr("하중이 없습니다. 힘, 압력, 중력 또는 온도 하중을 추가하세요."))
    size = float(np.ptp(mesh.nodes, axis=0).max())
    # past this the part is running away (collapse): half its size beyond what the fixtures
    # themselves move it, with large deformations (a strip curling up) twice its size
    runaway = (2.0 if large else 0.5) * size + float(np.abs(space.u_set).max())
    max_newton = MAX_NEWTON + (CONTACT_EXTRA_ITERATIONS if contacts is not None else 0)

    # thermal strain also ramps with λ: it is part of the load
    def thermal_scale(lam):
        for g in range(4):
            if el.thermal[g] is not None:
                el.thermal[g] = base_thermal[g] * lam

    # size of the forces a held part's thermal strain exerts (on the supports as well: in a
    # part clamped all round nothing else is left to measure the balance against)
    thermal_push = 0.0
    if dT is not None:
        thermal_push = float(np.linalg.norm(_thermal_load(mesh, materials, dT)))
        if not thermal_push and not np.any(f_mech) and not np.any(space.u_set):
            if not preload.any() and np.any(dT):
                raise SolverError(tr(NO_EXPANSION))

    base_thermal = [t.copy() if t is not None else None for t in el.thermal]

    counts = {"increments": 0, "iterations": 0}

    def increment(target: float, u_start: np.ndarray, committed, lam_start: float, path: _Path):
        """Newton iterations to equilibrium at `target` on the path, starting with a
        tangent predictor: the whole increment (load and imposed movement) is first
        applied through the last converged tangent. Moving only the imposed DOFs and
        iterating from there yields a thin layer of spurious plastic strain next to them
        that Newton's method then chases for many iterations."""
        moved = space.u_set != 0
        f_ext = path.force(target)
        space.anchor = u_start.copy()
        thermal_scale(path.heat(lam_start))
        f_int, K, _, _ = _evaluate(el, mesh, u_start, committed, large)
        du_set = np.zeros(n_dof)
        du_set[moved] = (path.moved(target) - path.moved(lam_start)) * space.u_set[moved]
        thermal_scale(path.heat(target))
        A = space.tangent(K)
        if dT is not None:  # the thermal strain of the increment pushes too
            f_int, _, _, _ = _evaluate(el, mesh, u_start, committed, large, False)
        # linearised residual at the end of the increment
        Kfull = space.full(K)
        r_pred = space.TT @ (space.internal(f_int, u_start) + Kfull @ du_set - f_ext)
        u = u_start + du_set + space.T @ space.solver(A)(-r_pred)
        reference = max(
            np.linalg.norm(space.TT @ f_ext),
            np.linalg.norm(r_pred),
            abs(path.heat(target)) * thermal_push,
            1e-30,
        )
        previous = np.inf
        accel, passes, first = Anderson(STAB_DEPTH), 0, None
        for _ in range(max_newton + STAB_PASSES):
            f_int, K, trial, S = _evaluate(el, mesh, u, committed, large)
            changed = contacts.update(u) if contacts is not None else False
            r = space.TT @ (space.internal(f_int, u) - f_ext)
            norm = np.linalg.norm(r)
            if norm <= TOLERANCE * reference and not changed:
                held = space.TT @ (space.stab * (u - space.anchor))
                if np.linalg.norm(held) <= TOLERANCE * reference:
                    return u, trial, S
                # the stabilising springs still carry some load: anchor them nearer the
                # solution and go on. Where that does not settle (a part only they hold,
                # or a mode the contact leaves to them) the answer with them stands if
                # they carry little of the load, else the part has come loose
                moved = float(np.abs(u - space.anchor).max())
                if first is None:
                    first = moved
                elif passes >= STAB_STALL and moved > 0.5 * first:
                    pull = np.abs(space.stab * (u - space.anchor)).reshape(-1, 3).sum(axis=0)
                    total = np.abs(f_ext).reshape(-1, 3).sum(axis=0)
                    if np.linalg.norm(pull) > STAB_SHARE * max(np.linalg.norm(total), 1e-30):
                        log.info("nonlinear: only the stabilising springs hold a part")
                        raise SolverError("contact unstable")
                    return u, trial, S
                passes += 1
                space.anchor = accel.step(space.anchor, u)
                previous = np.inf
                continue
            if norm > 10 * previous and not changed:
                raise NotCarried("diverging")
            previous = norm
            du = space.solver(space.tangent(K))(-r)
            if not np.all(np.isfinite(du)):
                raise NotCarried("singular tangent")
            step_du = space.T @ du
            # backtracking: take a shorter step when the full one makes things worse
            for _ in range(4):
                trial_u = u + step_du
                f_try, _, _, _ = _evaluate(el, mesh, trial_u, committed, large, False)
                r_try = np.linalg.norm(space.TT @ (space.internal(f_try, trial_u) - f_ext))
                if r_try < norm or r_try <= TOLERANCE * reference:
                    break
                step_du = 0.5 * step_du
            u = trial_u
            counts["iterations"] += 1
            if np.abs(u).max() > runaway:
                raise NotCarried("runaway displacement")
        raise NotCarried("no convergence")

    def ramp(path: _Path, u, state, stress_points, lo: float, hi: float, first=FIRST_STEP):
        """Follow the path from λ = 0 to 1 in adaptive increments. Returns the last
        converged state and the λ reached (< 1: the load was not carried in full)."""
        lam, step, why = 0.0, first, ""
        while lam < 1.0 - 1e-12:
            target = min(1.0, lam + step)
            saved = contacts.snapshot() if contacts is not None else None
            if contacts is not None:
                contacts.new_increment()
            try:
                u_new, trial, S = increment(target, u, state, lam, path)
                if trial[1].max() > RUNAWAY_PLASTIC_STRAIN:
                    raise NotCarried("runaway plastic strain")
            except NotCarried as e:
                if contacts is not None:
                    contacts.restore(saved)
                step /= 2
                if step < MIN_STEP:
                    why = str(e)
                    log.info("nonlinear: load not carried beyond %.3f (%s)", lam, e)
                    break
                continue
            u, state, stress_points, lam = u_new, trial, S, target
            counts["increments"] += 1
            report(
                lo + (hi - lo) * lam,
                tr("하중 {pct:.0f}% 계산 완료 (증분 {n})", pct=lam * 100, n=counts["increments"]),
            )
            step = min(step * 1.5, 0.25)  # easy increments: larger steps
        return u, state, stress_points, lam, why

    state = zero_state
    u = np.zeros(n_dof)
    stress_points = np.zeros((el.n, 4, 6))
    zero = np.zeros(n_dof)

    pulls = preload.astype(float)
    f_base = zero
    u_tight = None
    if preload.any():
        # stage 1: tighten the bolts, then correct the pulls until every bolt carries
        # exactly its preload (the parts give a little as the bolts pull them together)
        report(0.1, tr("볼트 체결 상태 계산 중"))
        axial = axial_vectors(connectors, n_dof)
        k = np.array([bc.k_axial for bc in connectors])

        def f_pull(t):
            return bolt_stiffness_and_preload(connectors, n_dof, t)[1]

        u, state, stress_points, lam, why = ramp(
            _Path(zero, f_pull(pulls)), u, state, stress_points, 0.1, 0.25
        )
        if lam < 1.0 - 1e-9:
            raise SolverError(
                tr("볼트 체결력만으로도 부품이 버티지 못합니다. 체결력이나 볼트 자리를 확인하세요.")
            )
        for _ in range(LOCK_ITERATIONS):
            carried = pulls + k * (axial @ u)
            if np.abs(preload - carried).max() <= LOCK_TOLERANCE * preload.max():
                break
            _, K, _, _ = _evaluate(el, mesh, u, state, large)
            solve = space.solver(space.tangent(K))
            U = np.column_stack(
                [space.T @ solve(space.TT @ -axial[j]) for j in range(len(connectors))]
            )
            change = np.linalg.solve(np.eye(len(k)) + k[:, None] * (axial @ U), preload - carried)
            u, state, stress_points, lam, why = ramp(
                _Path(f_pull(pulls), f_pull(pulls + change)),
                u,
                state,
                stress_points,
                0.25,
                0.3,
                first=1.0,  # a small correction: one increment unless it fails
            )
            if lam < 1.0 - 1e-9:
                raise SolverError(
                    tr(
                        "볼트 체결력만으로도 부품이 버티지 못합니다. "
                        "체결력이나 볼트 자리를 확인하세요."
                    )
                )
            pulls = pulls + change
        f_base = f_pull(pulls)
        u_tight = u.copy()

    report(0.3 if preload.any() else 0.1, tr("비선형 해석 시작"))
    loading = _Path(f_base, f_base + f_mech, 0.0, 1.0, 0.0, 1.0)
    before = counts["increments"]
    u, state, stress_points, lam, limit_reason = ramp(
        loading, u, state, stress_points, 0.3 if preload.any() else 0.1, 0.85
    )
    if counts["increments"] == before:
        if not limit_reason:
            raise SolverError("unstable")
        if _held(space, K0, loading.force(1.0), size):
            raise SolverError(
                tr(
                    "하중이 너무 큽니다. 적용한 하중의 {pct:g} %도 버티지 못하고 무너집니다. "
                    "하중의 크기와 단위, 재료와 치수를 확인하세요.",
                    pct=100 * MIN_STEP * 2,
                )
            )
        raise SolverError(
            tr("처음 하중 단계부터 풀리지 않습니다. 부품이 충분히 고정되었는지 확인하세요.")
        )

    if any((cs.gap(u) < -cs.tol).any() for cs in idle_planes):
        require_direct(unknowns)  # it does need the contact after all

    report(0.88, tr("응력 계산 중"))
    loaded_u = u.copy()
    contact_state = contacts.stats() if contacts is not None else []
    bolt_results = evaluate(connectors, loaded_u, pulls + lam * warm_pulls) if connectors else []
    points = _cauchy(stress_points, el, mesh, u) if large else stress_points.copy()
    # in elements that yielded the stress is capped by the flow stress: a linear
    # extrapolation to the corners overshoots it (676 MPa shown for a 360 MPa material),
    # so those elements contribute their Gauss point average
    yielded = (state[1] > 0).any(axis=1)
    points[yielded] = points[yielded].mean(axis=1, keepdims=True)
    stress = _nodal(mesh, points)
    peeq = np.maximum(_nodal(mesh, state[1][:, :, None])[:, 0], 0.0)
    f_int, _, _, _ = _evaluate(el, mesh, u, state, large, False)
    # equilibrium residual without the penalty springs: at the fixed DOFs it is the support
    # force (and what a tie ending there carries); on the free DOFs, what the constraint
    # equations carry
    residual = space.internal(f_int, u, penalty=False) - loading.force(lam)
    support, reactions, _ = c.support_forces(residual, u)
    floor_state = floor_reaction = None
    walls = getattr(project, "walls", [])
    wall_states: list = [None] * len(walls)
    wall_reactions: list = [None] * len(walls)
    plane_states = contact_state[len(contact_state) - len(supports) :] if supports else []
    if supports:
        contact_state = contact_state[: len(contact_state) - len(supports)]
    for (plane, cs), first, st in zip(supports, touching, plane_states, strict=True):
        # pressing: minus the closed pairs' spring forces along the normal (they are part
        # of the internal forces, so the residual there is ~0); sideways: the residual at
        # the held DOFs
        spring = contacts.alpha * (cs.share * cs.gap(u))[cs.active]
        force = np.zeros(3)
        force[plane.axis] = -plane.sign * float(spring.sum())
        rows = cs.dofs[:, list(plane.tangents)].ravel()
        rows = rows[c.fixed[rows] & ~held_by_fixtures[rows]]
        held_by_fixtures[rows] = True  # a DOF two planes hold counts toward the first
        np.add.at(force, rows % 3, support[rows])
        plane_state = (st[0], first, 0)
        if plane.wall is None:
            floor_state, floor_reaction = plane_state, force
        else:
            wall_states[plane.wall], wall_reactions[plane.wall] = plane_state, force
    for i, dofs in c.wall_dofs.items():  # attached walls: the support force at their DOFs
        force = np.zeros(3)
        np.add.at(force, dofs % 3, support[dofs])
        wall_reactions[i] = force

    permanent, unloaded = None, True
    if plastic and state[1].max() > 0 and lam >= 1.0 - 1e-9:
        report(0.94, tr("하중을 뺀 뒤 남는 변형 계산 중"))
        moved_dofs = np.flatnonzero(space.u_set)
        if len(moved_dofs):
            # an imposed movement is let go of, not driven back to zero (which would bend
            # the part the other way): its DOFs are set free under the force that holds
            # them there, and that force is taken away with the other loads
            c = replace(c, fixed=c.fixed.copy(), values=None)
            c.fixed[moved_dofs] = False
            space = _Space(c, mesh, K0.diagonal(), K_bolts, contacts, stab)
            pushed = f_base + f_mech
            pushed[moved_dofs] += support[moved_dofs]
            loading = _Path(f_base, pushed, 0.0, 0.0, 0.0, 1.0)
        try:
            for start, target in ((1.0, 0.5), (0.5, 0.0)):
                if contacts is not None:
                    contacts.new_increment()
                u, state, _ = increment(target, u, state, start, loading)
            if np.abs(u).max() > max(size, runaway):
                raise NotCarried("runaway displacement")
            # with bolts: what remains of the working load, the bolts still tight
            permanent = (u - (u_tight if u_tight is not None else 0.0)).reshape(-1, 3)
        except (NotCarried, SolverError):  # nothing else holds the part, for example
            log.info("nonlinear: unloading did not converge; no permanent deformation")
            unloaded = False
    thermal_scale(lam)  # leave the element data as loaded

    info = NonlinearInfo(
        plasticity=plastic,
        large_deformation=large,
        load_factor=lam,
        plastic_strain=peeq,
        permanent=permanent,
        unloaded=unloaded,
        increments=counts["increments"],
        iterations=counts["iterations"],
        limit_reason=limit_reason,
    )
    report(1.0, tr("완료"))
    return StaticResult(
        mesh=mesh,
        materials=materials,
        displacement=loaded_u.reshape(-1, 3),
        stress=stress,
        reactions=reactions,
        applied_load=lam * f_mech.reshape(-1, 3).sum(axis=0),
        thermal=thermal,
        contact=contact_state,
        floor=floor_state,
        floor_reaction=floor_reaction,
        walls=wall_states if walls else None,
        wall_reactions=wall_reactions if walls else None,
        bolts=bolt_results,
        bolt_nodes=np.unique(
            np.concatenate([np.r_[b.weights_a[0], b.weights_b[0]] for b in connectors])
        )
        if connectors
        else np.zeros(0, dtype=int),
        nonlinear=info,
    )


def _never_yields(m: Material) -> Material:
    from dataclasses import replace

    return replace(m, yield_strength=np.inf)


def _cauchy(S_points: np.ndarray, el: _Elements, mesh: FEMesh, u: np.ndarray) -> np.ndarray:
    """σ = F S Fᵀ / det F at each Gauss point (the stress a user expects to see)."""
    out = np.empty_like(S_points)
    ue = u[element_dofs(mesh.tets)].reshape(el.n, 10, 3)
    for g in range(4):
        F = _deformation_gradient(ue, el.dN[g])
        sigma = F @ _tensor(S_points[:, g]) @ F.transpose(0, 2, 1) / np.linalg.det(F)[:, None, None]
        out[:, g] = np.stack(
            [
                sigma[:, 0, 0],
                sigma[:, 1, 1],
                sigma[:, 2, 2],
                sigma[:, 0, 1],
                sigma[:, 1, 2],
                sigma[:, 2, 0],
            ],
            axis=1,
        )
    return out


def _held(space: _Space, K: sp.csr_matrix, f: np.ndarray, size: float) -> bool:
    """True when the elastic structure can carry f at all (its supports hold it)."""
    b = space.TT @ f
    try:
        A = space.tangent(K)
        x = make_solver(A, space.near_null)(b)
    except SolverError:
        return False
    fits = np.linalg.norm(A @ x - b) <= 1e-6 * np.linalg.norm(b)
    return bool(fits and np.abs(x).max() < 1e4 * size)


def _nodal(mesh: FEMesh, values: np.ndarray) -> np.ndarray:
    """(E, 4, k) Gauss point values -> (N, k) nodal averages."""
    return nodal_average(mesh, tet10.to_nodes(values))
