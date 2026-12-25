"""Linear static analysis."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from kstruct.fem import multigrid, tet10
from kstruct.fem.assembly import (
    SolverError,
    d_matrices,
    direct_limit,
    direct_preferred,
    element_dofs,
    factorized,
    make_solver,
    nodal_average,
    part_property,
    require_direct,
    rigid_body_modes,
    stiffness_matrix,
)
from kstruct.fem.bolts import (
    axial_vectors,
    bolt_stiffness_and_preload,
    build_bolts,
    evaluate,
    locked_pulls,
    thermal_pulls,
)
from kstruct.fem.constraints import Constraints, build_constraints
from kstruct.fem.contact import ContactSolver, build_contact, soften, stabilizer_springs
from kstruct.fem.floor import plane_contacts, tipping_margin
from kstruct.fem.loads import (
    bearing_forces,
    centrifugal_forces,
    rigid_face_forces,
    torque_forces,
)
from kstruct.fem.mesh import FEMesh
from kstruct.fem.thermal import ThermalResult, has_thermal_loads, solve_thermal
from kstruct.i18n import N_, tr
from kstruct.model import ConnectionKind, LoadKind, Material, Project, with_case

Progress = Callable[[float, str], None]

THERMAL_STRAIN = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
FOS_CAP = 100.0  # safety factors above this are shown as "100+"
# A plain static solve with ties, pins or slanted supports eliminates them exactly instead
# of using penalty rows (_exact_solver); contact solves, which change the matrix every
# iteration, keep the penalty rows. From this many free DOFs on that is an iterative solve
# where MKL is missing or the model is very large.
EXACT_MIN_DOF = 30_000
# share of the work of the loads that may end up in the contact solver's stabilising
# springs before a part counts as not held. A held part stores next to nothing in them
# (stiffness 1e-9 of the largest diagonal: measured ≤ 1.4 %); a part that tips over or
# lifts off moves as a rigid body on them alone and stores about all of it (98-101 %). A
# frictionless single-bolt lap that may spin about its bolt sits in between (13 %) and was
# always accepted.
STAB_SHARE = 0.5
log = logging.getLogger(__name__)


@dataclass
class StaticResult:
    mesh: FEMesh
    materials: dict[int, Material]
    displacement: np.ndarray  # (N, 3) mm
    stress: np.ndarray  # (N, 6) MPa, nodal average within each part
    reactions: list[np.ndarray]  # per fixture, (3,) N
    applied_load: np.ndarray  # (3,) N, sum of external forces
    thermal: ThermalResult | None = None  # temperature field used for thermal stress
    # per contact: (closed pairs, all pairs, slipping) where slipping = closed x the share
    # of the clamping force on slipping pairs (see ContactSet.slip_share)
    contact: list[tuple[int, int, int]] | None = None
    contact_converged: bool = True  # False: the contact/friction iteration did not settle
    bolts: list | None = None  # fem.bolts.BoltResult per bolt
    bolt_nodes: np.ndarray | None = None  # nodes under bolt heads / nuts
    nonlinear: object | None = None  # fem.nonlinear.NonlinearInfo for yield / large runs
    harmonic: object | None = None  # fem.harmonic.HarmonicResult: a vibration response
    harmonic_frequency: float | None = None  # Hz this state belongs to
    # the floor: (closed pairs, all pairs, slipping) like `contact`, and the force it
    # pushes the parts with (N); None when there is no floor or nothing rests on it
    floor: tuple[int, int, int] | None = None
    floor_reaction: np.ndarray | None = None
    floor_margin: float | None = None  # floor.tipping_margin
    # the walls, in project.walls order: the same state (None for a wall the parts are
    # attached to, or that nothing touches) and the force each pushes with (None: none)
    walls: list | None = None
    wall_reactions: list | None = None
    gap_closed: bool = False  # surfaces that started apart touch in this state
    cases: list | None = None  # an envelope: the results of the load cases it is made of

    @property
    def von_mises(self) -> np.ndarray:
        s = self.stress
        return np.sqrt(
            0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2)
            + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2)
        )

    @property
    def principal(self) -> np.ndarray:
        """(N, 3) principal stresses, descending."""
        s = self.stress
        T = np.empty((len(s), 3, 3))
        T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = s[:, 3]
        T[:, 1, 2] = T[:, 2, 1] = s[:, 4]
        T[:, 0, 2] = T[:, 2, 0] = s[:, 5]
        return np.linalg.eigvalsh(T)[:, ::-1]

    @property
    def displacement_magnitude(self) -> np.ndarray:
        return np.linalg.norm(self.displacement, axis=1)

    def node_material(self, attr: str) -> np.ndarray:
        """Per-node material property (nodes belong to exactly one part)."""
        out = np.zeros(self.mesh.n_nodes)
        for pid, m in self.materials.items():
            out[self.mesh.part_nodes(pid)] = getattr(m, attr)
        return out

    @property
    def safety_factor(self) -> np.ndarray:
        """Per node. Ductile: yield / von Mises. Brittle: the smaller of tensile strength /
        largest tensile principal stress and compressive strength / largest compressive
        principal stress (compressive strength = tensile strength unless the material
        says otherwise; checking tension only called a crushed part 100x safe)."""
        fos = np.full(self.mesh.n_nodes, FOS_CAP)
        for pid, m in self.materials.items():
            nodes = self.mesh.part_nodes(pid)
            if m.ductile:
                demand, capacity = self.von_mises[nodes], m.yield_strength
            else:
                principal = self.principal[nodes]
                demand, capacity = np.maximum(principal[:, 0], 0), m.tensile_strength
                crush = np.maximum(-principal[:, 2], 0)
                with np.errstate(divide="ignore"):
                    fos[nodes] = np.minimum(
                        (m.compressive_strength or m.tensile_strength) / crush, FOS_CAP
                    )
            with np.errstate(divide="ignore"):
                fos[nodes] = np.minimum(fos[nodes], np.minimum(capacity / demand, FOS_CAP))
        return fos


def _load_vector(
    project: Project, mesh: FEMesh, materials: dict[int, Material], loads=None
) -> np.ndarray:
    """(3N,) nodal forces of `loads` (default: the project's)."""
    f = np.zeros((mesh.n_nodes, 3))
    for load in project.loads if loads is None else loads:
        if load.kind in (LoadKind.FORCE, LoadKind.PRESSURE):
            tris = mesh.tris[mesh.face_tris(load.faces)]
            if len(tris) == 0:
                raise SolverError(tr("하중을 줄 면이 메시에 없습니다. 메시를 다시 만들어 주세요."))
            X = mesh.nodes[tris]
            if load.kind == LoadKind.FORCE:
                weights, _, area = tet10.tri6_load_weights(X)
                nodal = weights[:, :, None] * (np.asarray(load.vector) / area.sum())
            else:
                nodal = -load.magnitude * tet10.tri6_pressure_weights(X)
            np.add.at(f, tris.ravel(), nodal.reshape(-1, 3))
        elif load.kind == LoadKind.GRAVITY:
            X = mesh.nodes[mesh.tets]
            rho = part_property(mesh, materials, "density")
            w = tet10.mass_lumped_volume(X) * rho[:, None]
            np.add.at(f, mesh.tets.ravel(), np.outer(w.ravel(), load.vector))
        elif load.kind == LoadKind.TORQUE:
            f += torque_forces(project, mesh, load)
        elif load.kind == LoadKind.BEARING:
            f += bearing_forces(project, mesh, load)
        elif load.kind == LoadKind.CENTRIFUGAL:
            f += centrifugal_forces(project, mesh, materials, load)
        elif load.kind == LoadKind.REMOTE:
            f += rigid_face_forces(
                mesh, load.faces, np.asarray(load.vector), np.zeros(3), load.point
            )
        elif load.kind == LoadKind.MOMENT:
            f += rigid_face_forces(mesh, load.faces, np.zeros(3), np.asarray(load.vector))
    if project.carried:  # people, boxes...: what stands on the structure
        from kstruct.fem.carried import carried_forces

        f += carried_forces(project, mesh)
    return f.ravel()


NO_EXPANSION = N_(
    "온도 하중이 있지만 재료의 열팽창 계수가 0이라 힘이 생기지 않습니다. "
    "재료에 열팽창 계수를 넣어 주세요."
)


def temperature_change(
    project: Project, mesh: FEMesh, thermal: ThermalResult | None
) -> np.ndarray | None:
    """Nodal temperature change from the stress-free state, or None without thermal loads."""
    uniform = sum(ld.magnitude for ld in project.loads if ld.kind == LoadKind.TEMPERATURE)
    if thermal is None and uniform == 0:
        return None
    dT = np.full(mesh.n_nodes, float(uniform))
    if thermal is not None:
        dT += thermal.temperature - project.reference_temperature
    return dT


def _thermal_load(mesh: FEMesh, materials: dict[int, Material], dT: np.ndarray) -> np.ndarray:
    """Equivalent nodal forces of free thermal expansion alpha * dT."""
    alpha = part_property(mesh, materials, "thermal_expansion")
    X = mesh.nodes[mesh.tets]
    D = d_matrices(mesh, materials, slice(None))
    dTe = dT[mesh.tets]
    fe = np.zeros((len(mesh.tets), 30))
    for p, w in zip(tet10.GAUSS_POINTS, tet10.GAUSS_WEIGHTS, strict=True):
        dNdx, det = tet10.gradients(X, p)
        B = tet10.strain_matrix(dNdx)
        eps_th = np.outer(alpha * (dTe @ tet10.shape_functions(p)), THERMAL_STRAIN)
        fe += np.einsum("eji,ejk,ek,e->ei", B, D, eps_th, det * w)
    f = np.zeros(mesh.n_nodes * 3)
    np.add.at(f, element_dofs(mesh.tets).ravel(), fe.ravel())
    return f


class StressRecovery:
    """Nodal stresses of displacement fields of one mesh: strains at each element's Gauss
    points, extrapolated to its nodes (tet10.to_nodes), averaged over the elements. The
    gradients are computed once for any number of fields."""

    def __init__(self, mesh: FEMesh, materials: dict[int, Material]):
        self.mesh = mesh
        E = part_property(mesh, materials, "youngs_modulus")
        nu = part_property(mesh, materials, "poisson_ratio")
        self.lam = (E * nu / ((1 + nu) * (1 - 2 * nu)))[:, None, None]
        self.mu = (E / (2 * (1 + nu)))[:, None, None]
        self.alpha = part_property(mesh, materials, "thermal_expansion")
        X = mesh.nodes[mesh.tets]
        grads = [tet10.gradients(X, p)[0].transpose(0, 2, 1) for p in tet10.GAUSS_POINTS]
        self.grads = np.concatenate(grads, axis=1)  # (E, 4 points · 3, 10)

    def __call__(self, u: np.ndarray, dT: np.ndarray | None = None) -> np.ndarray:
        tets = self.mesh.tets
        H = (self.grads @ u.reshape(-1, 3)[tets]).reshape(len(tets), 4, 3, 3)  # ∂u_j/∂x_i
        eps = np.stack(
            [
                H[..., 0, 0],
                H[..., 1, 1],
                H[..., 2, 2],
                H[..., 0, 1] + H[..., 1, 0],
                H[..., 1, 2] + H[..., 2, 1],
                H[..., 2, 0] + H[..., 0, 2],
            ],
            axis=-1,
        )
        eps = tet10.to_nodes(eps)  # (E, 10, 6)
        if dT is not None:
            eps -= (self.alpha[:, None] * dT[tets])[:, :, None] * THERMAL_STRAIN
        sig = self.mu * eps
        sig[..., :3] *= 2
        sig[..., :3] += self.lam * eps[..., :3].sum(axis=-1, keepdims=True)
        return nodal_average(self.mesh, sig)


def recover_stress(
    mesh: FEMesh, materials: dict[int, Material], u: np.ndarray, dT: np.ndarray | None = None
) -> np.ndarray:
    """(N, 6) nodal stresses of one displacement field."""
    return StressRecovery(mesh, materials)(u, dT)


@dataclass
class _Stiffness:
    """Everything of a static solve that does not depend on the loads, so the load cases
    of one project share a single assembly and (without contact) a single factorization."""

    constraints: Constraints
    connectors: list
    K: object  # stiffness incl. bolt springs, without penalty rows
    Kp: object  # K + penalty equations
    free: np.ndarray
    near_null: np.ndarray
    scale: float  # largest stiffness diagonal (contact springs)
    diagonal: np.ndarray  # of K (penalty equations)
    mesh: FEMesh | None = None
    solver: Callable | None = None  # full-size rhs -> u, made on first use
    # True when `solver` enforces the constraints exactly (eliminated) instead of by
    # penalty springs: the reactions then come from multipliers, not from spring forces
    exact: bool = False
    iterations: int = 0  # CG iterations of the last iterative solve (0: direct)


def _stiffness(
    project: Project,
    mesh: FEMesh,
    materials: dict[int, Material],
    constraints: Constraints | None = None,
) -> _Stiffness:
    n_dof = mesh.n_nodes * 3
    c = constraints or build_constraints(project, mesh, contacts_as_bonded=False)
    connectors = build_bolts(project, mesh)
    K = stiffness_matrix(mesh, materials)
    if connectors:
        K = K + bolt_stiffness_and_preload(connectors, n_dof)[0]
    if c.springs:
        K = K + c.spring_matrix()  # elastic supports are stiffness, not constraints
    diagonal = K.diagonal()
    free = np.flatnonzero(~c.fixed)
    return _Stiffness(
        constraints=c,
        connectors=connectors,
        K=K,
        Kp=K + c.penalty_matrix(n_dof, diagonal),
        free=free,
        near_null=rigid_body_modes(mesh.nodes)[free],
        scale=float(diagonal.max()),
        diagonal=diagonal,
        mesh=mesh,
    )


def _penalty_solver(st: _Stiffness) -> Callable:
    """Direct (or AMG) solve of K + penalty equations on the free DOFs."""
    n_dof, free = st.K.shape[0], st.free
    solve = make_solver(st.Kp[free][:, free].tocsr(), st.near_null)

    def run(rhs: np.ndarray) -> np.ndarray:
        out = np.zeros(n_dof)
        out[free] = solve(rhs[free])
        return out

    return run


def _exact_solver(st: _Stiffness) -> Callable | None:
    """Solver of the system with the constraints eliminated: a factorization up to
    PARDISO_PREFERRED_DOF (EXACT_MIN_DOF without MKL), p-multigrid CG beyond. None when
    the constraints cannot be eliminated or the system is singular."""
    eliminated = st.constraints.elimination()
    if eliminated is None:
        return None
    T, unknowns = eliminated
    TT = T.T.tocsr()
    A = (TT @ st.K @ T).tocsr()
    if direct_preferred(len(unknowns)):
        factored = factorized(A)
        if factored is None:
            return None
        return lambda rhs: T @ factored(TT @ rhs)
    if len(unknowns) < EXACT_MIN_DOF:
        try:
            factored = make_solver(A, None)
        except SolverError:
            return None
        return lambda rhs: T @ factored(TT @ rhs)
    # coarse unknowns: every corner DOF that is not fixed (a tied corner keeps its column:
    # it then only steers the midside nodes next to it, which keeps rigid motions in the
    # coarse space)
    coarse_free = np.flatnonzero(~st.constraints.fixed[_coarse_dofs(st.mesh)])
    P = multigrid.dof_prolongation(st.mesh)[unknowns][:, coarse_free]
    try:
        pmg = multigrid.PMGSolver(A, P)
    except multigrid.NotSuitable:
        return None

    def run(rhs: np.ndarray) -> np.ndarray:
        x = pmg.solve(TT @ rhs)
        st.iterations = pmg.iterations
        return T @ x

    return run


def _contact_basis(c: Constraints, contacts, free: np.ndarray, near_null: np.ndarray):
    """(T, near-null space of the unknowns) with the ties and pins eliminated from a contact
    solve, u_free = T y; (None, near_null) where they stay penalty springs: no equations,
    equations that cannot be eliminated, or one that ends on a node of a contact's slave
    side, where K u - f would be the force of both."""
    if not c.penalty_rows:
        return None, near_null
    joined = np.unique(np.concatenate([dofs.ravel() for dofs in c.penalty_rows]))
    pressed = np.concatenate([cs.dofs[:, :3].ravel() for cs in contacts])
    if np.isin(pressed, joined).any():
        return None, near_null
    eliminated = c.elimination()
    if eliminated is None:
        return None, near_null
    T, unknowns = eliminated
    return T[free].tocsr(), near_null[np.searchsorted(free, unknowns)]


# Contact solves put tiny springs to the ground on every free DOF (ContactSolver.
# stabilizer) so that parts held by contact alone are not singular. On a soft structure
# that deflects far they would carry a real share of the load (a POM bracket gave 40 % of
# its weight to them), so they are let go of: solved again with their anchors moved onto
# the solution until they carry nothing (_release_stabilizers).
STAB_RELEASE = 1e-7  # ... when they hold more than this share of the work
STAB_PASSES = 40  # re-solves at most
STAB_TOL = 1e-5  # converged: the solution moves less than this share of its largest value
# ... or, when the passes run out, the best pass moved less than this share: the springs
# hold nothing to speak of and a pair on the edge of the contact keeps flipping
STAB_ACCEPT = 1e-3
STAB_STALL = 8  # passes after which a part the springs still push as far is not held
STAB_DEPTH = 5  # Anderson history


def _release_stabilizers(solver, f: np.ndarray, offset, u: np.ndarray, size: float):
    """The solution with the stabilising springs carrying nothing: the fixed point of
    anchor x -> solution with the springs anchored at x, accelerated (Anderson; each
    plain pass only removes a share s / (k + s) of the springs' load, slow on a soft
    structure). None when it does not settle: a part that only the springs hold moves as
    far again on every pass (and so does the turn of a gross-sliding part about its bolt,
    which the friction model leaves to them). The solver keeps the anchors the returned
    solution was solved with (what its springs pull with is measured from them); without a
    solution they go back to the ground."""
    from kstruct.fem.contact import Anderson

    free = solver.free
    keep = solver.has_friction  # the last increment again, from its committed state
    accel = Anderson(STAB_DEPTH)
    x = solver.stab_anchor.copy()
    first = None
    best = (np.inf, u, x)
    settled = None  # anchors of the solution returned
    found, last = None, np.inf
    try:
        for k in range(STAB_PASSES):
            g = u[free]
            moved = float(np.abs(g - x).max())
            biggest = float(np.abs(u).max())
            log.debug("contact: release pass %d: moved %.3g, |u| %.3g", k, moved, biggest)
            if moved <= STAB_TOL * max(biggest, 1e-30):
                if k:
                    log.info("contact: stabilising springs let go of in %d re-solves", k)
                settled = x
                return u
            stuck = found is not None and moved > 0.5 * last  # as close as round-off lets it
            last = moved
            if moved / max(biggest, 1e-30) < best[0]:
                best = (moved / max(biggest, 1e-30), u, x)
            if stuck and best[0] <= STAB_ACCEPT:
                break
            if first is None:
                first = moved
            elif biggest > 10.0 * size or (k >= STAB_STALL and moved > 0.5 * first):
                log.info("contact: the stabilising springs cannot be let go of")
                return None
            # with few contact points the passes are made on those alone first
            found = solver.release_on_points(f, offset, u)
            x = found if found is not None else accel.step(x, g)
            solver.stab_anchor = x
            u = solver.solve(f, keep, offset)[0]
        if best[0] <= STAB_ACCEPT:
            log.info("contact: stabilising springs let go of to %.2g of the solution", best[0])
            settled = best[2]
            return best[1]
        log.warning("contact: stabilising springs not let go of after %d passes", STAB_PASSES)
        return None
    finally:
        solver.stab_anchor = np.zeros(len(free)) if settled is None else settled


GROSS_HOLD = 1e-3  # stabilising force on a sliding part above this share of its grip


def _slides_away(mesh: FEMesh, solver, contacts, u: np.ndarray) -> bool:
    """True when an interface slides as a whole and nothing but the stabilising springs
    keeps its part from sliding on: friction gives at most mu N, the rest of the push sits
    on the springs. (The share of the work they hold can stay small then: they carry only
    the excess over the grip.)"""
    gross = [cs for cs in contacts if cs.gross and cs.active.any()]
    if not gross:
        return False
    node_part = np.full(mesh.n_nodes, -1)
    for pid in np.unique(mesh.tri_part):
        node_part[mesh.part_nodes(int(pid))] = pid
    held = np.zeros(len(u))
    held[solver.free] = solver.stabilizer * (u[solver.free] - solver.stab_anchor)  # their load
    for cs in gross:
        grip = cs.friction * float(np.maximum(cs.normal, 0.0)[cs.active].sum())
        for pid in np.unique(node_part[cs.dofs[cs.active, 0] // 3]):
            nodes = np.flatnonzero(node_part == pid)
            pull = np.linalg.norm(held.reshape(-1, 3)[nodes].sum(axis=0))
            if pull > GROSS_HOLD * max(grip, 1e-300):
                log.info("contact: a part slides away (%.3g N on the stabilisers)", pull)
                return True
    return False


SLID_OFF = 0.5  # sliding by more than this share of the contact area's length


def _slid_off(contacts, u: np.ndarray) -> bool:
    """True when an interface that slides as a whole went so far that the parts no longer
    lie on each other where the model has them (the pairs stay those of the start). The
    floor and the walls have no end to slide off."""
    for cs in contacts:
        between_parts = bool(cs.coefs[:, 3:].any())
        if not (cs.gross and between_parts and cs.active.any()) or cs.place is None:
            continue
        weight = np.where(cs.active, np.maximum(cs.normal, 0.0), 0.0)
        moved = np.einsum("p,pk,pki->i", weight, cs.sliding(u), cs.tcoefs[:, :, :3])
        moved /= max(weight.sum(), 1e-300)
        distance = float(np.linalg.norm(moved))
        length = np.ptp(cs.place[cs.active] @ moved) / max(distance, 1e-300)
        if distance > SLID_OFF * length:
            log.info("contact: slid %.3g mm on an area %.3g mm long", distance, length)
            return True
    return False


def _coarse_dofs(mesh: FEMesh) -> np.ndarray:
    corners = np.unique(mesh.tets[:, :4])
    return (corners[:, None] * 3 + np.arange(3)).ravel()


def _planes_within_reach(project: Project, mesh: FEMesh, c: Constraints) -> tuple[list, list]:
    """(supports, idle planes): the floor and leaning walls as [(plane, ContactSet)], after
    making sure the contact can be solved at this size -- the contact loop factorizes, and
    past the direct solvers' size it is refused here, before the assembly (90 s at 1.75M
    DOF), instead of an hour of hopeless CG. Unless only planes are there and none touches
    a node that can move (the faces on the floor fixed, side nodes just above it): they are
    then left out ("idle", solved as the plain analysis can at any size) and the caller
    refuses only if a node reaches one after all."""
    supports = plane_contacts(project, mesh, c.fixed)
    linked = any(x.kind == ConnectionKind.CONTACT for x in project.connections)
    unknowns = int(np.count_nonzero(~c.fixed))
    if (linked or supports) and unknowns > direct_limit():
        if linked or any(cs.active.any() for _, cs in supports):
            require_direct(unknowns)
        return [], [cs for _, cs in supports]
    return supports, []


def solve_static(
    project: Project,
    mesh: FEMesh,
    materials: dict[int, Material],
    progress: Progress | None = None,
    constraints: Constraints | None = None,
    shared: _Stiffness | None = None,
) -> StaticResult:
    """`shared` (from _stiffness, same mesh, materials, fixtures, connections and bolts)
    skips the assembly and reuses its factorization; only the loads may differ."""
    from kstruct.fem.carried import analysis_project

    project = analysis_project(project)
    report = progress or (lambda frac, msg: None)
    n_dof = mesh.n_nodes * 3

    report(0.05, tr("경계조건 준비 중"))
    if shared is not None:
        constraints = shared.constraints
    elif constraints is None:
        constraints = build_constraints(project, mesh, contacts_as_bonded=False)
    # the floor and the walls the parts lean on: contacts with planes that stay put
    supports, idle_planes = _planes_within_reach(project, mesh, constraints)
    contact_connections = [x for x in project.connections if x.kind == ConnectionKind.CONTACT]
    contacts = [build_contact(mesh, x, project) for x in contact_connections]

    report(0.1, tr("강성행렬 조립 중"))
    st = shared or _stiffness(project, mesh, materials, constraints)
    c, connectors, K, Kp = st.constraints, st.connectors, st.K, st.Kp
    free, near_null, scale = st.free, st.near_null, st.scale
    contacts = [*contacts, *(cs for _, cs in supports)]
    soften(contacts, mesh, materials)
    touching = [int(cs.active.sum()) for _, cs in supports]  # pairs touching at the start
    f_mech = _load_vector(project, mesh, materials)
    thermal = None
    if has_thermal_loads(project):
        thermal = solve_thermal(
            project,
            mesh,
            materials,
            lambda frac, msg: report(0.1 + 0.2 * frac, tr("열전달: {msg}", msg=msg)),
        )
    dT = temperature_change(project, mesh, thermal)
    f = f_mech if dT is None else f_mech + _thermal_load(mesh, materials, dT)
    pulls = np.zeros(len(connectors))
    warm_pulls = thermal_pulls(connectors, dT)  # the bolts expand as well
    if np.any(warm_pulls):
        f = f + bolt_stiffness_and_preload(connectors, n_dof, warm_pulls)[1]
    unit_solver = None
    u_set = c.prescribed()  # displacement imposed by DISPLACEMENT fixtures (else zero)
    moved = bool(np.any(u_set))
    if not np.any(f) and not moved and not any(c.bolt.preload for c in connectors):
        if dT is not None and np.any(dT):
            raise SolverError(tr(NO_EXPANSION))
        raise SolverError(tr("하중이 없습니다. 힘, 압력, 중력 또는 온도 하중을 추가하세요."))

    report(0.4, tr("연립방정식 푸는 중"))
    size = np.ptp(mesh.nodes, axis=0).max()

    def linear_solver():
        """Solver for full-size right-hand sides, set up once per _Stiffness: with the
        constraints eliminated where there are any (_exact_solver), a factorization of K +
        penalty terms otherwise (and whenever the former is not suitable, e.g. a part that
        is not held: the factorization diagnoses that)."""
        if st.solver is None:
            tied = bool(st.constraints.penalty_rows)
            exact = _exact_solver(st) if tied or len(free) >= EXACT_MIN_DOF else None
            if exact is None:
                st.solver = _penalty_solver(st)
            else:
                st.exact = True

                def guarded(rhs):
                    if st.exact:
                        try:
                            return exact(rhs)
                        except multigrid.NotSuitable as e:
                            log.warning("iterative solver gave up (%s): factorizing instead", e)
                            st.exact, st.iterations = False, 0
                            st.solver = _penalty_solver(st)
                    return st.solver(rhs)

                st.solver = guarded
        return st.solver

    contact_solver = None
    if contacts:
        basis, modes = _contact_basis(c, contacts, free, near_null)
        contact_solver = ContactSolver(
            Kp if basis is None else K,
            free,
            contacts,
            lambda A: make_solver(A.tocsr(), modes),
            scale,
            stabilizer_springs(project, mesh, materials, K, c.wall_dofs)[free],
            basis,
        )

    f_preload = np.zeros(n_dof)  # the bolt tightening, applied before the other loads
    if any(c.bolt.preload for c in connectors):
        joined = {
            frozenset((x.faces_a[0].part_id, x.faces_b[0].part_id)) for x in project.connections
        }
        for bc in connectors:
            pair = frozenset((bc.bolt.hole_a.part_id, bc.bolt.hole_b.part_id))
            if bc.bolt.preload and pair not in joined:
                raise SolverError("bolt without contact")
        # lock the preload: settle contact under the nominal pulls, then (with that contact
        # state frozen) solve for the pulls that give exactly P in each bolt
        report(0.35, tr("볼트 체결 상태 계산 중"))
        _, f_nominal = bolt_stiffness_and_preload(connectors, n_dof)
        if contact_solver is not None:
            contact_solver.solve(f_nominal, friction_tol=1e-2)
            unit_solver = contact_solver.current_solver()
        else:
            unit_solver = linear_solver()
        axial = axial_vectors(connectors, n_dof)
        pulls = locked_pulls(connectors, axial, unit_solver)
        f_preload = bolt_stiffness_and_preload(connectors, n_dof, pulls)[1]
        f = f + f_preload
    if contact_solver is not None:
        report(0.5, tr("접촉 상태 계산 중 (반복)"))
        u = contact_solver.solve_path(f_preload, f, u_set if moved else None)[0]
        # only the stabilising springs hold a part that slid or lifted off: they then
        # carry a real share of the load (a light part may not move far on them, so the
        # displacement alone does not show it)
        stretch = u[free] - contact_solver.stab_anchor
        stab_energy = float(stretch @ (contact_solver.stabilizer * stretch))
        # the work of the loads, or the strain energy when the parts are moved by an
        # imposed displacement instead (no load does any work then)
        work = max(abs(float(f @ u)), float(u @ (K @ u)))
        log.info(
            "contact: stabilising springs hold %.3g of the work", stab_energy / max(work, 1e-300)
        )
        # signs that the springs hold a part up: they no longer decide on their own (a
        # soft structure deflecting far shows them too) but the springs must then be let
        # go of, which only settles where the part is held
        loose = (
            np.abs(u).max() > 0.2 * size
            or stab_energy > STAB_SHARE * max(work, 1e-300)
            or _slides_away(mesh, contact_solver, contacts, u)
        )
        released = None
        if loose or stab_energy > STAB_RELEASE * max(work, 1e-300):
            released = _release_stabilizers(contact_solver, f, u_set if moved else None, u, size)
        if released is None:
            if loose:
                raise SolverError("contact unstable")
            # the springs could not be let go of but hold only a small share: the
            # answer with them, as before; solve the last state again for the
            # reported contact state (the passes moved it)
            if stab_energy > STAB_RELEASE * max(work, 1e-300):
                u = contact_solver.solve(f, contact_solver.has_friction, u_set if moved else None)[
                    0
                ]
        else:
            u = released
        if _slid_off(contacts, u):
            raise SolverError("contact unstable")
    else:
        # the preload stage may already have factorized this matrix
        solve = unit_solver if unit_solver is not None else linear_solver()
        # imposed displacements: solve for the rest with their forces moved to the right
        u = u_set + solve(f - Kp @ u_set) if moved else solve(f)
    if any((cs.gap(u) < -cs.tol).any() for cs in idle_planes):
        require_direct(len(free))  # it does need the contact after all
    if np.abs(u).max() > 1e3 * size:
        raise SolverError("unstable")

    report(0.85, tr("응력 계산 중"))
    stress = recover_stress(mesh, materials, u, dT)

    # what the supports push with: the residual less what the ties, pins and contacts carry
    residual = K @ u - f
    links, ends = None, [0]
    if contact_solver is not None:
        # the stabilising springs' last share (none where they were let go of) is no support
        pull = np.zeros(n_dof)
        pull[free] = contact_solver.stabilizer * (u[free] - contact_solver.stab_anchor)
        residual = residual + pull
        pairs = [cs.links(u, contact_solver.alpha, contact_solver.alpha_t) for cs in contacts]
        rows = sp.vstack([C for C, _ in pairs], format="csr")
        # of each set's rows the first are the normals, the rest the two tangents
        rubbing = [
            np.arange(len(q)) >= cs.active.sum() for cs, (_, q) in zip(contacts, pairs, strict=True)
        ]
        links = rows, np.concatenate([q for _, q in pairs]), np.concatenate(rubbing)
        ends = np.cumsum([0] + [len(q) for _, q in pairs])
    support, reactions, carried = c.support_forces(residual, u, links)
    applied = f_mech.reshape(-1, 3).sum(axis=0)
    floor_state = floor_reaction = floor_margin = None
    walls = getattr(project, "walls", [])
    wall_states: list = [None] * len(walls)
    wall_reactions: list = [None] * len(walls)
    first_plane = len(contacts) - len(supports)
    for i, ((plane, cs), first) in enumerate(zip(supports, touching, strict=True)):
        pairs_of = slice(ends[first_plane + i], ends[first_plane + i + 1])
        force = (rows[pairs_of].T @ carried[pairs_of]).reshape(-1, 3).sum(axis=0)
        plane_state = (int(cs.active.sum()), first, int(round(cs.slip_share() * cs.active.sum())))
        if plane.wall is None:
            floor_state, floor_reaction = plane_state, force
            closed = cs.active.nonzero()[0]
            up = np.maximum(carried[pairs_of][: len(closed)], 0.0)  # the normals come first
            floor_margin = tipping_margin(mesh.nodes[cs.dofs[closed, 0] // 3, :2], up)
        else:
            wall_states[plane.wall], wall_reactions[plane.wall] = plane_state, force
    for i, dofs in c.wall_dofs.items():  # attached walls: the support force at their DOFs
        force = np.zeros(3)
        np.add.at(force, dofs % 3, support[dofs])
        wall_reactions[i] = force
    gap_closed = any(bool((cs.active & (cs.gap0 > cs.tol)).any()) for cs in contacts)
    if supports:
        contacts = contacts[: len(contacts) - len(supports)]

    report(1.0, tr("완료"))
    return StaticResult(
        mesh=mesh,
        materials=materials,
        displacement=u.reshape(-1, 3),
        stress=stress,
        reactions=reactions,
        applied_load=applied,
        thermal=thermal,
        contact=[
            (
                int(cs.active.sum()),
                len(cs.active),
                int(round(cs.slip_share() * cs.active.sum())),
            )
            for cs in contacts
        ],
        contact_converged=contact_solver.converged if contact_solver is not None else True,
        floor=floor_state,
        floor_reaction=floor_reaction,
        floor_margin=floor_margin,
        walls=wall_states if walls else None,
        wall_reactions=wall_reactions if walls else None,
        gap_closed=gap_closed,
        bolts=evaluate(connectors, u, pulls + warm_pulls),
        bolt_nodes=np.unique(
            np.concatenate([np.r_[b.weights_a[0], b.weights_b[0]] for b in connectors])
        )
        if connectors
        else np.zeros(0, dtype=int),
    )


def solve_cases(
    project: Project,
    mesh: FEMesh,
    materials: dict[int, Material],
    progress: Progress | None = None,
) -> list[StaticResult]:
    """One StaticResult per load case, in project.cases order."""
    from kstruct.fem.carried import analysis_project

    project = analysis_project(project)
    report = progress or (lambda frac, msg: None)
    n = len(project.cases)
    results = []
    if project.plasticity or project.large_deformation:
        from kstruct.fem.nonlinear import solve_nonlinear

        for i, case in enumerate(project.cases):
            prefix = f"[{case.name}] " if n > 1 else ""

            def sub(frac, msg, i=i, prefix=prefix):
                report((i + frac) / n, prefix + msg)

            with _naming(case, n):
                results.append(solve_nonlinear(with_case(project, i), mesh, materials, sub))
        return results
    shared = None
    if project.cases:
        c = build_constraints(project, mesh, contacts_as_bonded=False)
        _planes_within_reach(project, mesh, c)  # a hopeless size: refused before assembling
        shared = _stiffness(project, mesh, materials, c)
    for i, case in enumerate(project.cases):
        prefix = f"[{case.name}] " if n > 1 else ""

        def sub(frac, msg, i=i, prefix=prefix):
            report((i + frac) / n, prefix + msg)

        with _naming(case, n):
            results.append(solve_static(with_case(project, i), mesh, materials, sub, shared=shared))
    return results


@contextmanager
def _naming(case, n: int):
    """An error of one of several load cases says which (`e.case`, for the message)."""
    try:
        yield
    except SolverError as e:
        if n > 1:
            e.case = case.name
        raise


def envelope(results: list[StaticResult]) -> StaticResult:
    """The worst of several load cases at every node: the stress state of the case with
    the lowest safety factor there (the highest von Mises stress for ductile parts) and
    the largest displacement, and every bolt in the case that loads it most. Reactions and
    contact states belong to single cases and are left out."""
    first = results[0]
    fos = np.stack([r.safety_factor for r in results])  # (cases, N)
    weakest = np.argmin(fos, axis=0)
    # where every case is capped (FOS_CAP, next to no stress) the factors tie: take the
    # most stressed case there, not simply the first
    capped = fos.min(axis=0) >= FOS_CAP
    if capped.any():
        vm = np.stack([r.von_mises for r in results])
        weakest[capped] = np.argmax(vm[:, capped], axis=0)
    nodes = np.arange(first.mesh.n_nodes)
    stress = np.stack([r.stress for r in results])[weakest, nodes]
    disp = np.stack([r.displacement for r in results])
    largest = np.argmax(np.linalg.norm(disp, axis=2), axis=0)
    bolts = [r.bolts or [] for r in results]
    return StaticResult(
        mesh=first.mesh,
        materials=first.materials,
        displacement=disp[largest, nodes],
        stress=stress,
        reactions=[np.zeros(3) for _ in first.reactions],
        applied_load=np.zeros(3),
        bolts=[min(b, key=lambda x: x.safety_factor) for b in zip(*bolts, strict=True)] or None,
        contact_converged=all(r.contact_converged for r in results),
        cases=list(results),
    )
