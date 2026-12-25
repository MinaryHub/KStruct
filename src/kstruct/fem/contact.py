"""Contact between parts (node-to-surface, penalty, active set, Coulomb friction).

Each node of the contact faces_b is paired with the closest point on faces_a. With master
outward normal n, the gap is g = g0 + n·(u_slave - Σ N_i u_master_i). Active pairs are
held at g = 0 by a stiff spring; a pair is released when its spring would pull (tension)
and re-engaged when it penetrates.

With a friction coefficient μ > 0 every closed pair also carries two tangential springs
(TANGENT_PENALTY_FACTOR × the normal penalty) on the relative sliding
s = t·(u_slave − Σ N_i u_master_i), relaxed at an anchor. Coulomb's law is enforced by
return mapping on the anchors: the elastic trial force −α_t (s − base), measured from the
anchor committed at the start of the load increment, is cut back onto the friction cone
|F| ≤ μ N and the spring is re-anchored so that it carries exactly that force. The
matrix does not change while the anchors move, so each sweep is one back-substitution
(Aitken-accelerated), every pair keeps tangential support, and friction can only resist.
When nearly every pair is on the cone and their forces add up to the grip μ ΣN, the
interface slides as a whole: its springs leave the matrix and each pair carries μ N
against the resultant. Friction depends on the load path, so solve_path applies the
load in increments on top of the bolt tightening. Without friction parts slide freely
along the contact.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere

from kstruct.fem import tet10
from kstruct.fem.constraints import (
    ConstraintError,
    _surface_kind,
    closest_points,
)
from kstruct.fem.mesh import FEMesh
from kstruct.i18n import tr
from kstruct.model import Connection, FaceRef

MAX_ITERATIONS = 40
MAX_FLIPS = 3  # open/closed changes allowed per pair within one solve (anti-chatter)
# Friction depends on the load path: the external load is applied in this many equal
# increments on top of the bolt tightening, each starting from the friction state the
# previous one committed
FRICTION_INCREMENTS = 4
# Tangential springs are softer than the normal ones (and than ties): their stiffness sets
# how fast the anchor iteration settles (each sweep removes about the share k / (k +
# alpha_t) of the error, k = the parts' own stiffness against sliding). Elastic sliding
# within the grip stays ~1e-3 of the displacements.
TANGENT_PENALTY_FACTOR = 1e-3
FRICTION_TOL = 1e-3  # anchor movement (as force) relative to the friction forces: settled
# a gross slide: this share of the closed pairs on the friction cone, and the friction
# forces adding up to this share of the grip (they cannot exceed it)
GROSS_SLIP_SHARE = 0.9
GROSS_GRIP_SHARE = 0.98
MAX_FRICTION_SWEEPS = 400  # back-substitutions allowed for the anchor iteration of a solve
# Few contact points on a soft structure (the legs of a table spreading on the floor): each
# sweep covers only a small share of the way. After this many sweeps without settling the
# contact points are solved together by Newton's method (ContactSolver._newton) when they
# have no more than so many unknowns (three per pair); a failed try waits ever longer.
NEWTON_AFTER = 4
NEWTON_MAX_UNKNOWNS = 900
NEWTON_ITERATIONS = 60
NEWTON_TOL = 1e-9  # done: force left over, relative to the contact forces
NEWTON_ACCEPT = 1e-5  # good enough where round-off or a kink stops it earlier
NEWTON_STALL = 12  # steps without real progress
SAME_PLACE = 1e-8  # of the largest displacement: two solves cannot agree better
NEWTON_TRIES = 6  # answers in a row the sweeps may correct before they go on alone
NEWTON_GROWTH = 12  # times the pairs that close are added to the problem
RELEASE_PASSES = 40  # moves of the stabilising springs' anchors on the contact points
RELEASE_TOL = 5e-6  # settled: moved by less than this share of the largest displacement
# the same for an interface that slides as a whole: what is left over across the slide only
# the stabilising springs hold, and they must be let go of
SLIDE_TOL = 1e-7
MAX_LANDINGS = 20  # steps in which parts over a gap are set down (ContactSolver._land)
LANDING_SHARE = 1e-2  # of the loads' work in the stabilising springs: more is not held
ANDERSON_DEPTH = 5  # past sweeps the anchor extrapolation uses
# Contact uses a softer penalty than ties (constraints.PENALTY_FACTOR = 1e6): penetration
# stays ~1e-3 of the contact displacement, and releasing a pair can then be done as a
# low-rank update of the factorization (with 1e6 the subtraction cancels catastrophically)
CONTACT_PENALTY_FACTOR = 1e3
log = logging.getLogger(__name__)


@dataclass
class ContactSet:
    dofs: np.ndarray  # (P, 21) slave xyz + 6 master nodes xyz
    coefs: np.ndarray  # (P, 21) gap gradient
    gap0: np.ndarray  # (P,) initial gap (mm), positive = open
    active: np.ndarray  # (P,) bool
    tol: float = 0.0  # penetration deeper than this engages a pair (mm, ~1e-6 edge)
    friction: float = 0.0  # Coulomb coefficient μ (0: frictionless)
    tcoefs: np.ndarray | None = None  # (P, 2, 21) sliding gradients along two tangents
    stick: np.ndarray | None = None  # (P,) bool: within the grip (meaningful when closed)
    anchor: np.ndarray | None = None  # (P, 2) sliding at which the tangential springs relax
    base: np.ndarray | None = None  # (P, 2) anchor committed at the start of the increment
    # ((P,) gap, (P, 2) sliding, (P, 2) base) at the start of the increment
    start: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    # the start of a new solution: relaxed springs and the gaps as built, or where the
    # parts have landed (ContactSolver._land)
    origin: tuple | None = None
    gross: bool = False  # the interface slides as a whole: no springs, mu N along `slide`
    slide: np.ndarray | None = None  # (2,) direction the slide as a whole was found with
    slip_force: np.ndarray | None = None  # (P, 2) friction force on the slave when gross
    place: np.ndarray | None = None  # (P, 3) where the slave nodes are
    aitken: tuple | None = None  # anchor history of the solve (ContactSolver._accelerate)
    normal: np.ndarray | None = None  # (P,) compressive normal force of the last iteration (N)
    # (P,) stiffness of each pair's springs as a share of the model's (see soften): 1 where
    # the parts it joins are as stiff as the stiffest one
    share: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = len(self.active)
        if self.stick is None:
            self.stick = np.ones(n, dtype=bool)
        if self.slip_force is None:
            self.slip_force = np.zeros((n, 2))
        if self.anchor is None:
            self.anchor = np.zeros((n, 2))
        if self.base is None:
            self.base = np.zeros((n, 2))
        if self.share is None:
            self.share = np.ones(n)
        if self.origin is None:
            self.origin = (self.gap0, np.zeros((n, 2)), np.zeros((n, 2)))
        if self.start is None:
            self.start = self.origin

    @property
    def has_friction(self) -> bool:
        return self.friction > 0 and self.tcoefs is not None

    @property
    def sprung(self) -> np.ndarray:
        """Pairs that carry tangential springs: every closed pair unless the interface
        slides as a whole."""
        if not self.has_friction or self.gross:
            return np.zeros(len(self.active), dtype=bool)
        return self.active.copy()

    @property
    def slipping(self) -> np.ndarray:
        if not self.has_friction:
            return np.zeros(len(self.active), dtype=bool)
        return self.active & (~self.stick | self.gross)

    def slip_share(self) -> float:
        """Share of the clamping (normal) force that sits on slipping pairs. Counting pairs
        would mislead: the corner nodes of quadratic triangles carry next to no normal
        force under a uniform pressure, so they "slip" anywhere while transmitting
        nothing."""
        if not self.has_friction or self.normal is None:
            return 0.0
        n = np.maximum(self.normal, 0.0)
        total = n[self.active].sum()
        return float(n[self.slipping].sum() / total) if total > 0 else 0.0

    def commit_friction(self, u: np.ndarray, alpha_t: float) -> None:
        """End of a load increment: the springs keep the friction forces they carry (for a
        gross slide the anchors move onto the friction cone) and become the reference
        the next increment measures its elastic trial forces from. A gross slide carries
        over: the load of the next increment grows in the same direction."""
        if not self.has_friction:
            return
        if self.gross:
            # the load grows in proportion: a slide as a whole goes on in the next
            # increment (finding it again from sticking springs takes hundreds of sweeps)
            self.anchor = self.sliding(u) + self.slip_force / (alpha_t * self.share)[:, None]
        else:
            self.stick[:] = True
        self.base = self.anchor.copy()
        self.start = (self.gap(u), self.sliding(u), self.base.copy())

    def reset_friction(self, keep_anchor: bool = False) -> None:
        """Every pair sticks again with relaxed springs (a new load is a new solution, not
        an increment of the last one). keep_anchor: the anchors of the last solve stay as
        the first guess of the iteration (the problem itself, measured from the same base,
        is the same; it only starts closer to its answer)."""
        self.stick[:] = True
        self.slip_force[:] = 0.0
        self.start = self.origin
        base = self.start[2]
        if not keep_anchor or self.gross:
            self.anchor[:] = base
        self.base[:] = base
        self.gross = False

    def touchdown(self, u: np.ndarray) -> np.ndarray:
        """(P, 2) base of the pairs that close under u: where their gap ran out on the way
        from the start of the increment, or what it was then for those that touched
        already. Not where u has them: the solves of an unsettled contact state throw the
        parts about, and friction would keep them there (a block pressed straight down
        through a gap of 0.02 mm ended up 1 mm aside; pairs of a slipping bolted plate
        that opened for one sweep dragged it round its bolt)."""
        gap, sliding, base = self.start
        went = gap - self.gap(u)
        lands = (gap > self.tol) & (went > gap)
        share = np.where(lands, gap / np.where(lands, went, 1.0), 1.0)
        there = sliding + share[:, None] * (self.sliding(u) - sliding)
        return np.where((gap > self.tol)[:, None], there, base)

    def gap(self, u: np.ndarray) -> np.ndarray:
        return self.gap0 + np.einsum("pi,pi->p", self.coefs, u[self.dofs])

    def sliding(self, u: np.ndarray) -> np.ndarray:
        """(P, 2) relative tangential displacement of the slave against the master."""
        return np.einsum("pki,pi->pk", self.tcoefs, u[self.dofs])

    def modes(self, weight: np.ndarray) -> np.ndarray:
        """(P, 2, r) sliding of the pairs in each of the r <= 6 ways this side can slide
        over the other as a whole (on a plane: two shifts and the turn), square to each
        other under `weight` and scaled to a mean square of 1."""
        total = weight.sum()
        shift = self.tcoefs[:, :, :3]
        ways = shift
        if self.place is not None:
            arm = self.place - weight @ self.place / total
            arm = arm / max(math.sqrt(float(weight @ (arm**2).sum(axis=1)) / total), 1e-300)
            ways = np.concatenate([shift, np.cross(arm[:, None, :], shift)], axis=2)
        gram = np.einsum("p,pki,pkj->ij", weight, ways, ways) / total
        size, vectors = np.linalg.eigh(gram)
        real = size > 1e-6 * size.max()
        return ways @ (vectors[:, real] / np.sqrt(size[real]))

    def links(
        self, u: np.ndarray, alpha: float, alpha_t: float
    ) -> tuple[sp.csr_matrix, np.ndarray]:
        """(rows (k, n_dof), force of each (k,)) of the closed pairs: along the normal and,
        with friction, along the two tangents. force() is rowsᵀ · force."""
        act = self.active
        share = self.share[act]
        blocks = [(self.coefs[act], -alpha * share * np.minimum(self.gap(u)[act], 0.0))]
        if self.has_friction:
            if self.gross:
                tangential = self.slip_force[act]
            else:
                tangential = -alpha_t * share[:, None] * (self.sliding(u) - self.anchor)[act]
            blocks += [(self.tcoefs[act, k], tangential[:, k]) for k in range(2)]
        coefs = np.vstack([c for c, _ in blocks])
        dofs = np.tile(self.dofs[act], (len(blocks), 1))
        rows = np.repeat(np.arange(len(coefs)), coefs.shape[1])
        C = sp.csr_matrix((coefs.ravel(), (rows, dofs.ravel())), shape=(len(coefs), len(u)))
        return C, np.concatenate([f for _, f in blocks])

    def penalty(self, n_dof: int, alpha: float) -> tuple[sp.csr_matrix, np.ndarray]:
        dofs, c = self.dofs[self.active], self.coefs[self.active]
        rows = np.repeat(dofs, 21, axis=1).ravel()
        cols = np.tile(dofs, (1, 21)).ravel()
        stiffness = alpha * self.share[self.active]
        vals = (stiffness[:, None, None] * np.einsum("pi,pj->pij", c, c)).ravel()
        K = sp.csr_matrix((vals, (rows, cols)), shape=(n_dof, n_dof))
        f = np.zeros(n_dof)
        np.add.at(f, dofs.ravel(), (c * (-stiffness * self.gap0[self.active])[:, None]).ravel())
        return K, f


def build_contact(mesh: FEMesh, connection: Connection, project=None) -> ContactSet:
    """The pairs between the nodes of faces_b and the faces_a. project: gives the CAD
    surfaces the gaps are measured from (plane, cylinder, sphere)."""
    tri_index = mesh.face_tris(connection.faces_a)
    master = mesh.tris[tri_index]
    slave_nodes = mesh.face_nodes(connection.faces_b)
    if len(master) == 0 or len(slave_nodes) == 0:
        raise ConstraintError(tr("접촉할 면이 메시에 없습니다."))
    X = mesh.nodes
    edge = np.linalg.norm(X[master[:, 1]] - X[master[:, 0]], axis=1).mean()
    kept, tri, L = closest_points(mesh, master, slave_nodes, reach=0.5)
    if len(kept) == 0:
        raise ConstraintError(tr("접촉면이 서로 너무 멀리 떨어져 있습니다."))
    nodes = slave_nodes[kept]
    N = tet10.tri6_shape(*L.T)
    normals, gap0 = _gaps(mesh, project, tri_index[tri], X[nodes], X[master[tri]], L, N)
    dofs = (np.column_stack([nodes, master[tri]])[:, :, None] * 3 + np.arange(3)).reshape(-1, 21)
    weights = np.column_stack([np.ones(len(nodes)), -N])

    def gradient(directions):  # of the slave's movement against the master along them
        return (weights[:, :, None] * directions[:, None, :]).reshape(-1, 21)

    t1, t2 = _tangents(normals)
    return ContactSet(
        dofs,
        gradient(normals),
        gap0,
        gap0 <= 1e-6 * edge,
        1e-6 * edge,
        friction=max(float(connection.friction), 0.0),
        tcoefs=np.stack([gradient(t1), gradient(t2)], axis=1),
        place=X[nodes],
    )


def _engage_deepest_first(active: np.ndarray, new_active: np.ndarray, g: np.ndarray) -> None:
    """Hold back pairs that are about to close when they are more than the closed ones, in
    favour of those that penetrate most (in place). A bar bending down onto the floor goes
    through it along half its length before any pair is closed; closing them all glued it
    down, and it then came loose only one row of nodes per iteration, never in time. From
    its tip the contact grows to the right size in a few steps."""
    closing = np.flatnonzero(new_active & ~active)
    if len(closing) <= active.sum():
        return
    depth = g[closing]
    allowed = max(int(active.sum()), int((depth <= 0.9 * depth.min()).sum()))
    if allowed < len(closing):
        new_active[closing[np.argsort(depth, kind="stable")[allowed:]]] = False


def _gaps(mesh, project, tris, points, X, L, N) -> tuple[np.ndarray, np.ndarray]:
    """(outward unit normal of the master face (P, 3), gap (P,)) at each pair.

    From the CAD surface where it is a plane, cylinder or sphere, else from the curved
    TRI6 face. Measured to the corner triangle, the pin of a snug hole started up to
    0.5 mm inside the wall or in front of it: 10 000 MPa from a 1 N load."""
    vectors = 0.5 * np.cross(*(np.einsum("pa,pai->pi", d, X) for d in tet10.tri6_derivatives(*L.T)))
    normals = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    gaps = ((points - np.einsum("pa,pai->pi", N, X)) * normals).sum(axis=1)
    _, flat, _ = tet10.tri6_load_weights(X)
    faces = np.column_stack([mesh.tri_part[tris], mesh.tri_face[tris]])
    for pid, index in np.unique(faces, axis=0) if project is not None else ():
        at = np.flatnonzero((faces == (pid, index)).all(axis=1))
        surf = _surface_kind(project, FaceRef(int(pid), int(index)))
        kind = surf.GetType()
        if kind == GeomAbs_Plane:
            n = np.array(surf.Plane().Axis().Direction().Coord())
            normals[at] = flat[at]
            origin = np.array(surf.Plane().Location().Coord())
            distance = (points[at] - origin) @ n
            gaps[at] = distance * np.sign(flat[at] @ n)
            continue
        if kind == GeomAbs_Cylinder:
            axis = surf.Cylinder().Axis()
            along = np.array(axis.Direction().Coord())
            radial = points[at] - np.array(axis.Location().Coord())
            radial = radial - np.outer(radial @ along, along)
            radius = surf.Cylinder().Radius()
        elif kind == GeomAbs_Sphere:
            radial = points[at] - np.array(surf.Sphere().Location().Coord())
            radius = surf.Sphere().Radius()
        else:
            continue
        r = np.linalg.norm(radial, axis=1)
        side = np.sign((radial * normals[at]).sum(axis=1))  # -1: the wall of a hole
        normals[at] = radial / r[:, None] * side[:, None]
        gaps[at] = (r - radius) * side
    scale = np.abs(X).max()
    return normals, np.where(np.abs(gaps) < 1e-12 * scale, 0.0, gaps)


def _tangents(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors (P, 3) spanning the plane normal to each n (P, 3)."""
    helper = np.zeros_like(n)
    helper[np.arange(len(n)), np.argmin(np.abs(n), axis=1)] = 1.0
    t1 = np.cross(n, helper)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return t1, np.cross(n, t1)


def soften(sets: list[ContactSet], mesh: FEMesh, materials) -> None:
    """Size every pair's springs from the softer of the parts it joins (relative to the
    stiffest part of the model, which sets the penalty): on a rubber strip under a steel
    block springs sized for steel turned round-off into forces of a per cent of the load."""
    moduli = {pid: m.youngs_modulus for pid, m in materials.items()}
    stiffest = max(moduli[int(p)] for p in np.unique(mesh.tet_part))
    of_node = np.full(mesh.n_nodes, stiffest)
    for pid in np.unique(mesh.tet_part):
        of_node[mesh.part_nodes(int(pid))] = moduli[int(pid)]
    for cs in sets:
        ends = of_node[cs.dofs[:, [0, 3]] // 3]  # the slave node, a node of the master face
        cs.share = ends.min(axis=1) / stiffest


MAX_UPDATE_RANK = 400  # more changed pairs than this: factorize again


STABILIZER = 1e-9  # stabilising spring per DOF, as a share of its own stiffness
# ... times the modulus of the model's softest part over its own part's, at least this (a
# weaker spring drowns in the round-off of a steel part)
STABILIZER_SOFTEST = 1e-2


def held_parts(project, wall_dofs: dict, mesh) -> set[int]:
    """Parts that cannot move without contact: a fully fixed face or an attached wall,
    or bonded (through any chain) to such a part. Rollers, pins, springs and bolts alone
    may leave a part free to slide or turn, so they do not count."""
    from kstruct.model import ConnectionKind, FixtureKind

    held = {
        ref.part_id for fx in project.fixtures if fx.kind == FixtureKind.FIXED for ref in fx.faces
    }
    if wall_dofs:
        node_part = np.full(mesh.n_nodes, -1)
        for pid in np.unique(mesh.tri_part):
            node_part[mesh.part_nodes(int(pid))] = pid
        for dofs in wall_dofs.values():
            held |= {int(p) for p in np.unique(node_part[np.asarray(dofs) // 3]) if p >= 0}
    links = [
        (c.faces_a[0].part_id, c.faces_b[0].part_id)
        for c in project.connections
        if c.kind == ConnectionKind.BONDED and c.faces_a and c.faces_b
    ]
    grew = True
    while grew:
        grew = False
        for a, b in links:
            if (a in held) != (b in held):
                held |= {a, b}
                grew = True
    return held


def stabilizer_springs(project, mesh, materials, K: sp.spmatrix, wall_dofs: dict) -> np.ndarray:
    """Stabilising spring of every DOF (n_dof): STABILIZER times the DOF's own stiffness
    on the parts that only contact may hold, none on the held ones (they are not
    singular). Sized from the whole model's stiffest DOF and put everywhere, they used to
    take a real share of the load of a soft structure (a plastic bracket under a steel
    block: 40 %). A steel part lying on rubber gets springs that suit the rubber: sized by
    the steel they were stiffer than the pad below, and with friction the solve that lets
    go of them did not settle (a quarter of the weight missing, or "contact unstable")."""
    out = STABILIZER * np.abs(K.diagonal())
    parts = [int(pid) for pid in np.unique(mesh.tet_part)]
    softest = min(materials[pid].youngs_modulus for pid in parts)
    for pid in parts:
        nodes = mesh.part_nodes(pid)
        share = max(softest / materials[pid].youngs_modulus, STABILIZER_SOFTEST)
        out[(3 * nodes[:, None] + np.arange(3)).ravel()] *= share
    for pid in held_parts(project, wall_dofs, mesh):
        nodes = mesh.part_nodes(int(pid))
        out[(3 * nodes[:, None] + np.arange(3)).ravel()] = 0.0
    return out


class Anderson:
    """Anderson acceleration of a fixed point x = G(x): from the last few (x, G(x)) the
    next x is extrapolated where the residual G(x) - x would vanish if G were linear."""

    REACH = 10.0  # an extrapolation further than this many plain steps is not trusted

    def __init__(self, depth: int, reach: float = REACH):
        self.depth, self.reach = depth, reach
        self.xs: list[np.ndarray] = []
        self.gs: list[np.ndarray] = []
        self.key = None

    def step(self, x: np.ndarray, g: np.ndarray, key=None) -> np.ndarray:
        """The next x after G(x) = g. A change of `key` (the map changed, e.g. other
        contact pairs closed) restarts the history."""
        if key != self.key:
            self.xs, self.gs, self.key = [], [], key
        self.xs.append(x.copy())
        self.gs.append(g.copy())
        del self.xs[: -(self.depth + 1)], self.gs[: -(self.depth + 1)]
        if len(self.xs) < 2:
            return g.copy()
        F = np.array(self.gs) - np.array(self.xs)
        try:
            gamma, *_ = np.linalg.lstsq(np.diff(F, axis=0).T, F[-1], rcond=1e-10)
        except np.linalg.LinAlgError:
            return g.copy()
        out = g - gamma @ np.diff(np.array(self.gs), axis=0)
        plain = float(np.abs(g - x).max())
        if not np.all(np.isfinite(out)) or np.abs(out - g).max() > self.reach * plain:
            self.xs, self.gs = [x.copy()], [g.copy()]
            return g.copy()
        return out


class PointState(NamedTuple):
    q: np.ndarray  # (P, 3) forces on the condensed parts (contact + soft springs)
    moved: np.ndarray  # (P, 3) gap change and sliding
    force: np.ndarray  # (P, 3) contact force: normal, two tangential
    closed: np.ndarray  # (P,) bool


class ContactPoints:
    """The chosen contact pairs of a ContactSolver with the parts condensed onto them:
    their movement is y = free + W q with q the forces on them, a dense problem of three
    unknowns per pair, solved by Newton's method for the contact law of the sweeps."""

    def __init__(self, solver: ContactSolver, chosen, springs: np.ndarray, u: np.ndarray):
        self.solver, self.chosen = solver, chosen
        rows, base, mu, start, q, own = [], [], [], [], [], []  # per pair, set after set
        first = 0
        for cs, pick in zip(solver.contacts, chosen, strict=True):
            index = np.flatnonzero(pick)
            rows.append((first + 3 * index[:, None] + np.arange(3)).ravel())
            first += 3 * len(pick)
            base.append(springs[rows[-1]].reshape(-1, 3))
            y = np.zeros((len(index), 3))  # movement now, and where it started from
            y0 = np.zeros((len(index), 3))
            y0[:, 0] = cs.gap(solver._offset)[pick]
            y[:, 0] = cs.gap(u)[pick] - y0[:, 0]
            if cs.has_friction:
                fixed = cs.sliding(solver._offset)[pick]
                y0[:, 1:] = fixed - cs.base[pick]
                y[:, 1:] = cs.sliding(u)[pick] - fixed
            mu.append(np.full(len(index), cs.friction if cs.has_friction else 0.0))
            start.append(y0)
            q.append(base[-1] * y)
            own.append(solver.pair_springs(cs)[pick])
            now = cs.active[pick]
            q[-1][now, 0] -= own[-1][now, 0] * (y0 + y)[now, 0]
            if cs.has_friction:
                q[-1][now, 1:] -= own[-1][now, 1:] * (cs.sliding(u) - cs.anchor)[pick][now]
        rows = np.concatenate(rows)
        self.mu, self.base = np.concatenate(mu), np.concatenate(base)
        self.start, self.q = np.concatenate(start), np.concatenate(q)
        self.C = solver._gradients()[rows]
        self.W = solver._compliance_of(rows)
        self.spring = np.concatenate(own)  # (P, 3) normal, two tangential
        # Whether a pair is closed (slides) is read off the force it would need to stay so,
        # judged with the parts' own stiffness at that point; with the penalty stiffness a
        # pair opening by a hair would look like a million newtons.
        parts = 1.0 / np.maximum(np.diag(self.W), 1e-300).reshape(-1, 3) - self.base
        rho = np.clip(parts, 1e-6 * self.spring, self.spring)
        rho[:, 1:] = rho[:, 1:].min(axis=1, keepdims=True)
        self.rho = rho
        self.lam_q = np.eye(self.q.size) - self.base.ravel()[:, None] * self.W  # d(force) / dq

    def free(self, f_f: np.ndarray) -> np.ndarray:
        """(P, 3) movement under the loads alone (f_f: one value per unknown)."""
        return (self.C @ self.solver._soft[0](f_f)).reshape(-1, 3)

    def _left_over(self, free: np.ndarray, q: np.ndarray, rho: np.ndarray):
        y = free + (self.W @ q.ravel()).reshape(-1, 3)
        lam = q - self.base * y
        z = lam - rho * (self.start + y + lam / self.spring)
        normal = np.maximum(z[:, 0], 0.0)
        size = np.linalg.norm(z[:, 1:], axis=1)
        slips = size > self.mu * normal
        cut = np.where(slips, self.mu * normal / np.where(size > 0, size, 1.0), 1.0)
        r = lam - np.column_stack([normal, cut[:, None] * z[:, 1:]])
        return r, float(np.abs(r).sum()), (y, lam, z, size, slips, cut)

    def solve(self, free: np.ndarray) -> PointState | None:
        """Contact forces under the loads that move the points by `free`, starting from
        the last answer. None: Newton's method found none."""
        best = (np.inf, self.q)
        for factor in (1.0, 0.1, 10.0, 0.01):  # other branch weights when it goes in circles
            rho = np.minimum(self.rho * factor, self.spring)
            size, q, state = self._newton(free, best[1], rho)
            if size < best[0]:
                best = (size, q)
            if size <= NEWTON_ACCEPT * max(np.abs(state[1]).sum(), 1e-30):
                self.q = q
                return PointState(q, state[0], state[1], state[2][:, 0] > 0)
        log.debug("contact points: Newton found no state (%.3g N left over)", best[0])
        return None

    def _newton(self, free: np.ndarray, q: np.ndarray, rho: np.ndarray):
        """(force left over, q, state) where Newton's method stops making progress."""
        n = q.size
        soft = self.spring.ravel()[:, None]
        z_q = self.lam_q - rho.ravel()[:, None] * (self.W + self.lam_q / soft)
        z_q = z_q.reshape(-1, 3, n)
        r, size, state = self._left_over(free, q, rho)
        best, since = (size, q, state), 0
        step = 0
        while step < NEWTON_ITERATIONS:
            y, lam, z, length, slips, cut = state
            if size <= NEWTON_TOL * max(np.abs(lam).sum(), 1e-30) or since > NEWTON_STALL:
                break
            along = z[:, 1:] / np.where(length > 0, length, 1.0)[:, None]
            closed = z[:, 0] > 0
            d = np.zeros((len(q), 3, 3))
            d[:, 0, 0] = closed
            across = np.eye(2) - slips[:, None, None] * np.einsum("pi,pj->pij", along, along)
            d[:, 1:, 1:] = cut[:, None, None] * across
            d[:, 1:, 0] = (self.mu * (slips & closed))[:, None] * along
            J = self.lam_q - np.matmul(d, z_q).reshape(n, n)
            try:
                dq = np.linalg.solve(J, -r.ravel()).reshape(-1, 3)
            except np.linalg.LinAlgError:
                break
            taken = None
            for scale in (1.0, 0.5, 0.25, 0.1, 0.03, 0.01):
                trial = self._left_over(free, q + scale * dq, rho)
                if np.isfinite(trial[1]) and (taken is None or trial[1] < taken[1][1]):
                    taken = (scale, trial)
                if trial[1] < (1 - 0.3 * scale) * size:
                    break
            if taken is None:
                break
            q = q + taken[0] * dq
            r, size, state = taken[1]
            since += 1
            step += 1
            if size < best[0]:
                since = 0 if size < 0.9 * best[0] else since
                best = (size, q, state)
        log.debug("contact points: %.2g N left over after %d Newton steps", best[0], step)
        return best

    def store(self, state: PointState) -> None:
        """Hand the state to the contact sets: closed pairs and friction anchors."""
        i = 0
        for cs, pick in zip(self.solver.contacts, self.chosen, strict=True):
            part = slice(i, i + int(pick.sum()))
            closed = state.closed[part]
            if cs.has_friction:
                sliding = cs.sliding(self.solver._offset)[pick] + state.moved[part, 1:]
                held = closed[:, None] * state.force[part, 1:] / self.spring[part, 1:]
                cs.anchor[pick] = sliding + held
                cs.aitken = None
            cs.active[pick] = closed
            i = part.stop


def _columns(solve, B: np.ndarray) -> np.ndarray:
    """solve() for every column of B."""
    try:
        Y = solve(np.asfortranarray(B))
        if Y.shape != B.shape:
            raise ValueError
    except Exception:  # solver only takes vectors
        Y = np.column_stack([solve(B[:, j]) for j in range(B.shape[1])])
    return np.asarray(Y)


class ContactSolver:
    """Active-set loop that factorizes once and updates the factorization.

    Changing the active set adds or removes rank-one penalty terms, so the matrix of the
    next iteration is the factorized one plus a low-rank update K_c = K_f + Cᵀ D C (one
    row of C per changed pair, D = ±alpha). The Woodbury identity then solves it with k
    back-substitutions of the old factorization instead of a new factorization, which
    dominated the run time before (a bolted-plate example spent three minutes
    refactorizing an 82k-DOF system nine times). This only works with a moderate
    penalty: with alpha = 1e6 × stiffness the release update cancels catastrophically
    and preconditioned CG stalls, hence CONTACT_PENALTY_FACTOR.

    `factorize(K_reduced) -> solve(rhs)` supplies the exact solver (direct or AMG); the
    solver may accept a (n, k) right-hand side (SuperLU does) and is used column by
    column otherwise.

    `basis` T (free DOFs x unknowns, optional): the ties and pins eliminated, u_free = T y.
    The matrices are then those of the unknowns y and `K` comes without penalty
    equations; everything else stays per DOF. As springs of 1e6 times the stiffness of
    steel, a joint between two steel parts drowned what lies on a rubber pad in round-off
    (1 % of the load, or "contact unstable").
    """

    def __init__(
        self,
        K: sp.csr_matrix,
        free: np.ndarray,
        contacts: list[ContactSet],
        factorize,
        scale: float,
        stabilizer: np.ndarray | None = None,
        basis: sp.csr_matrix | None = None,
    ):
        self.basis = basis
        self.n_dof = K.shape[0]
        self.K = K  # without contact terms: K u - f on a slave node is its contact force
        self.free = free
        self.contacts = contacts
        self.factorize = factorize
        self.alpha = CONTACT_PENALTY_FACTOR * scale
        self.alpha_t = TANGENT_PENALTY_FACTOR * self.alpha
        self.position = np.full(self.n_dof, -1)
        self.position[free] = np.arange(len(free))
        # tiny springs keep parts that are only held by contact from being singular
        # while the active set settles (N/mm per free DOF; see stabilizer_springs)
        self.stabilizer = (
            np.full(len(free), STABILIZER * scale)
            if stabilizer is None
            else np.asarray(stabilizer, dtype=float)
        )
        # where the stabilising springs pull toward (free DOFs; zero: the ground). Moved
        # onto the solution by static._release_stabilizers so that they end up carrying
        # nothing on a part that is held (a soft, far-deflecting structure would otherwise
        # hand them a real share of its load)
        self.stab_anchor = np.zeros(len(free))
        self.K_ff = self._to_unknowns(
            (K[free][:, free] + sp.diags(self.stabilizer, format="csr")).tocsr()
        )
        self._fact_solve = None
        self._fact_state: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._update = None  # (signature, C, Y, S) of the last Woodbury update
        # penalty matrix of the last spring state: friction sweeps only move anchors and
        # forces, so the matrix (and K_ff + it) repeats for hundreds of iterations
        self._matrix_cache: tuple | None = None  # (signature, K_c)
        self._last: tuple | None = None  # (signature, x) of the last Woodbury solve
        self._answers: tuple | None = None  # (state, modes, A) of _slide
        self._landed: np.ndarray | None = None  # displacement after _land
        # K u - f is only needed on the slave nodes (their contact forces)
        rows = np.unique(np.concatenate([cs.dofs[:, :3].ravel() for cs in contacts]))
        self._slave_rows = rows
        self._K_slave = K[rows].tocsr()
        self._by_gap = [self._not_alone(cs) for cs in contacts]
        # how many update columns (back-substitutions) one refactorization is worth; set
        # from the factorization's size, never from wall-clock time (that made the result
        # of a contact solve change from run to run)
        self._breakeven = 0.0
        self.factorizations = 0
        self.updates = 0
        # False once any solve stopped at MAX_ITERATIONS with the state still changing:
        # the result then belongs to an arbitrary intermediate contact/friction state
        self.converged = True
        self._offset = np.zeros(self.n_dof)  # imposed displacement of the current solve
        self._friction_tol = FRICTION_TOL
        self._newton_after = NEWTON_AFTER  # sweeps before the first try of a solve
        self._all_rows: sp.csr_matrix | None = None  # gap / sliding gradients of every pair
        # Newton's method on the contact points: (solve with soft springs in place of the
        # contact, their stiffness per gradient row), and the compliances known so far
        self._soft: tuple | None = None
        self._by_points = False  # the state of this solve came from _settle_points
        self._exact_next = False  # the next solve is not to be a low-rank update
        self._compliance: tuple = (np.zeros(0, dtype=int), np.zeros((0, 0)))

    def _not_alone(self, cs: ContactSet) -> np.ndarray:
        """(P,) pairs whose force K u - f on the slave node does not show: the node is held
        along the normal (the support's reaction is in it: a pin whose fixed end sits in the
        hole) or another pair acts on it as well (a corner between two contacts). Judged by
        that sum they opened and closed for ever."""
        fixed = self.position[cs.dofs[:, :3]] < 0
        touches = np.zeros(self.n_dof, dtype=int)
        for other in self.contacts:
            ends = other.dofs[np.abs(other.coefs) > 1e-9]
            touches += np.bincount(ends, minlength=self.n_dof)
        across = np.abs(cs.coefs[:, :3]) > 1e-9
        others = (touches.reshape(-1, 3)[cs.dofs[:, 0] // 3].max(axis=1)) > 1
        return (fixed & across).any(axis=1) | others

    def _normal_spring(self, k: int, g: np.ndarray, residual: np.ndarray) -> np.ndarray:
        """(P,) what the normal spring of each pair of set k carries: negative = pressed.
        From equilibrium where the pair is alone on its node (K u - f there is -alpha*g*n
        without the round-off alpha would amplify), else from the gap itself."""
        cs = self.contacts[k]
        spring = -np.einsum("pi,pi->p", cs.coefs[:, :3], residual[cs.dofs[:, :3]])
        by_gap = self._by_gap[k]
        if by_gap.any():
            moves = (self.position[cs.dofs[by_gap]] >= 0) & (np.abs(cs.coefs[by_gap]) > 1e-9)
            # two held points: nothing passes between them, their gap is round-off
            closed = cs.active[by_gap] & moves.any(axis=1)
            stiffness = self.alpha * cs.share[by_gap]
            spring[by_gap] = np.where(closed, stiffness * g[by_gap], 0.0)
        return spring

    # --- assembly --------------------------------------------------------------------

    def _to_unknowns(self, K_free: sp.csr_matrix) -> sp.csr_matrix:
        if self.basis is None:
            return K_free
        return (self.basis.T @ K_free @ self.basis).tocsr()

    def _solve_free(self, K_c: sp.csr_matrix, rhs: np.ndarray) -> np.ndarray:
        """Displacement of the free DOFs under a right-hand side on the free DOFs."""
        if self.basis is None:
            return self.reduced_solve(K_c, rhs)
        return self.basis @ self.reduced_solve(K_c, self.basis.T @ rhs)

    def _rows(
        self, cs: ContactSet, mask: np.ndarray, coefs: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reduced DOF numbers and coefficients of the pairs selected by mask (fixed DOFs
        get a zero coefficient). `coefs` defaults to the gap gradients."""
        dofs = self.position[cs.dofs[mask]]
        c = (cs.coefs if coefs is None else coefs)[mask]
        c = np.where(dofs >= 0, c, 0.0)
        dofs = np.where(dofs >= 0, dofs, 0)
        return dofs, c

    def pair_springs(self, cs: ContactSet) -> np.ndarray:
        """(P, 3) stiffness of each pair's springs: normal, two tangential."""
        return np.outer(cs.share, [self.alpha, self.alpha_t, self.alpha_t])

    def _springs(self, cs: ContactSet, active, sprung) -> list:
        """(mask, coefs, stiffness (P,)) of every penalty spring family for a given state: the
        normal spring of each closed pair and the two tangential springs of each sprung
        pair."""
        out = [(active, None, self.alpha * cs.share)]
        if cs.has_friction:
            out += [(sprung, cs.tcoefs[:, k], self.alpha_t * cs.share) for k in range(2)]
        return out

    def _penalty(self) -> tuple[sp.csr_matrix, np.ndarray]:
        return self._penalty_matrix() - self.K_ff, self._penalty_force()

    def _penalty_matrix(self) -> sp.csr_matrix:
        """K_ff plus the springs of the current state, reused while the state repeats:
        friction sweeps only move anchors and forces, so the same matrix (same values,
        same order: the result does not change by a bit) serves hundreds of them."""
        signature = self._signature()
        if self._matrix_cache is not None and self._matrix_cache[0] == signature:
            return self._matrix_cache[1]
        rows, cols, vals = [], [], []
        for cs in self.contacts:
            for mask, coefs, stiffness in self._springs(cs, cs.active, cs.sprung):
                dofs, c = self._rows(cs, mask, coefs)
                rows.append(np.repeat(dofs, 21, axis=1).ravel())
                cols.append(np.tile(dofs, (1, 21)).ravel())
                blocks = np.einsum("pi,pj->pij", c, c)
                vals.append((stiffness[mask][:, None, None] * blocks).ravel())
        K_pen = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(self.free), len(self.free)),
        )
        K_c = self.K_ff + self._to_unknowns(K_pen)
        self._matrix_cache = (signature, K_c)
        return K_c

    def _penalty_force(self) -> np.ndarray:
        """Right-hand side of the springs: gaps closed at the imposed displacement, the
        anchors of the tangential springs, and the Coulomb forces of a gross slide."""
        f_c = np.zeros(len(self.free))
        for cs in self.contacts:
            dofs, c = self._rows(cs, cs.active)
            # a moved fixed node shifts the gap; its coefficient is not in the matrix
            gap0 = cs.gap(self._offset)[cs.active]
            pull = -self.alpha * cs.share[cs.active] * gap0
            np.add.at(f_c, dofs.ravel(), (c * pull[:, None]).ravel())
            if cs.has_friction:
                sprung, gross = cs.sprung, cs.active & cs.gross
                for k in range(2):
                    # springs relaxed at the anchor: f = -alpha_t (s - anchor)
                    dofs, c = self._rows(cs, sprung, cs.tcoefs[:, k])
                    moved = cs.sliding(self._offset)[sprung, k]
                    offset = self.alpha_t * cs.share[sprung] * (cs.anchor[sprung, k] - moved)
                    np.add.at(f_c, dofs.ravel(), (c * offset[:, None]).ravel())
                    # gross slide: Coulomb force on the slave, reaction on the master
                    dofs, c = self._rows(cs, gross, cs.tcoefs[:, k])
                    force = cs.slip_force[gross, k]
                    np.add.at(f_c, dofs.ravel(), (c * force[:, None]).ravel())
        return f_c

    def _state(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(cs.active.copy(), cs.sprung) for cs in self.contacts]

    def _signature(self) -> tuple:
        return tuple(cs.active.tobytes() + cs.sprung.tobytes() for cs in self.contacts)

    def matrix(self) -> sp.csr_matrix:
        """Reduced matrix of the current active set."""
        return self._penalty_matrix()

    # --- linear solves ---------------------------------------------------------------

    def _change(self) -> tuple[sp.csr_matrix, np.ndarray] | None:
        """(C, D) with K_c = K_f + Cᵀ diag(D) C: one row per pair whose state differs from
        the factorized one, D = +alpha (engaged) or -alpha (released). None before the
        first factorization."""
        if self._fact_state is None:
            return None
        rows, cols, vals, signs = [], [], [], []
        n = self.K_ff.shape[0]
        k = 0
        for cs, (old_active, old_stick) in zip(self.contacts, self._fact_state, strict=True):
            springs = [
                (now, old, coefs, stiffness)
                for (now, coefs, stiffness), (old, _, _) in zip(
                    self._springs(cs, cs.active, cs.sprung),
                    self._springs(cs, old_active, old_stick),
                    strict=True,
                )
            ]
            for now, old, coefs, stiffness in springs:
                for mask, signed in ((now & ~old, stiffness), (~now & old, -stiffness)):
                    if not mask.any():
                        continue
                    dofs, c = self._rows(cs, mask, coefs)
                    m = len(dofs)
                    rows.append(np.repeat(np.arange(k, k + m), 21))
                    cols.append(dofs.ravel())
                    vals.append(c.ravel())
                    signs.append(signed[mask])
                    k += m
        if k == 0:
            return sp.csr_matrix((0, n)), np.zeros(0)
        C = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(k, len(self.free)),
        )
        if self.basis is not None:
            C = (C @ self.basis).tocsr()
        return C, np.concatenate(signs)

    def reduced_solve(self, K_c: sp.csr_matrix, rhs: np.ndarray) -> np.ndarray:
        change = self._change()
        k = change[0].shape[0] if change is not None else MAX_UPDATE_RANK + 1
        if k == 0:
            self._last = None
            return self._fact_solve(rhs)
        # the update costs about k back-substitutions; refactorize when that is more than
        # a fresh factorization is worth (small systems factorize fast)
        log.debug("contact solve: %d changed pairs, break-even %.0f", k, self._breakeven)
        if k <= MAX_UPDATE_RANK and k < self._breakeven and not self._exact_next:
            x = self._woodbury(K_c, rhs, *change)
            if x is not None:
                return x
        self._exact_next = False
        self._fact_solve = self.factorize(K_c)
        self._breakeven = float(getattr(self._fact_solve, "breakeven", 0.0))
        self._fact_state = self._state()
        self._update = None
        self._last = None
        self.factorizations += 1
        return self._fact_solve(rhs)

    def _woodbury(self, K_c, rhs: np.ndarray, C: sp.csr_matrix, D: np.ndarray):
        """x = K_c⁻¹ rhs with K_c = K_f + Cᵀ diag(D) C and K_f factorized."""
        signature = self._signature()
        if self._update is None or self._update[0] != signature:
            Y = _columns(self._fact_solve, C.T.toarray())  # (n, k)
            S = np.diag(1.0 / D) + C @ Y  # (k, k)
            try:
                if np.linalg.cond(S) > 1e12:
                    return None
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                return None
            self._update = (signature, C, Y, S_inv)
        _, C, Y, S_inv = self._update

        def apply(b: np.ndarray) -> np.ndarray:
            y = self._fact_solve(b)
            return y - Y @ (S_inv @ (C @ y))

        last = self._last
        if last is not None and last[0] == signature:
            # Same matrix as the previous solve (a friction sweep moved only anchors and
            # forces): continue from that solution, x + K_c⁻¹(rhs − K_c x). This one
            # back-substitution is the new solve and a refinement step at once, so the
            # accuracy below holds with half the back-substitutions.
            x = last[1] + apply(rhs - K_c @ last[1])
            if not np.all(np.isfinite(x)):
                return None
        else:
            x = apply(rhs)
            if not np.all(np.isfinite(x)):
                return None
            # The update alone is only as accurate as cond(S)·eps allows: on a lap joint
            # cond(S) ~ 1e6 left 8e-7 of the peak displacement (a fresh factorization
            # agrees with another ordering to 6e-10), and on Windows CI it crossed 1e-6.
            # One step of iterative refinement with the same operator brings it to
            # 1.5e-9. The residual itself is no accuracy measure (the penalty rows amplify
            # round-off), so the step is kept only when it is a small correction;
            # otherwise the plain update stands.
            dx = apply(rhs - K_c @ x)
            if np.all(np.isfinite(dx)) and np.abs(dx).max() <= 1e-3 * np.abs(x).max():
                x = x + dx
        self._last = (signature, x)
        self.updates += 1
        return x

    # --- active-set loop -------------------------------------------------------------

    @property
    def has_friction(self) -> bool:
        return any(cs.has_friction for cs in self.contacts)

    def solve_path(
        self, f_start: np.ndarray, f: np.ndarray, offset: np.ndarray | None = None
    ) -> tuple[np.ndarray, sp.csr_matrix]:
        """Settle the contact under f_start (the bolt tightening, or nothing), then apply
        the rest of the load in (up to) FRICTION_INCREMENTS steps, each from the friction state the
        previous one committed. Without friction the answer does not depend on the path:
        a single solve under f."""
        self.stab_anchor = np.zeros(len(self.free))
        if not self.has_friction:
            return self.solve(f, offset=offset)
        u = self._land(f if not np.any(f_start) else f_start, offset)
        if np.any(f_start):
            # the bolt preload was settled once already (under the nominal pulls): start
            # the anchors from there
            u = self.solve(f_start, warm=True)[0]
        else:
            for cs in self.contacts:
                cs.reset_friction()
        # Faces that touch from the start and loads that all grow together from nothing: the
        # contact and friction conditions are then the same at every load level, so the
        # state just grows in proportion and one step is the whole path.
        straight = not np.any(f_start) and all(
            (np.abs(cs.gap0) <= cs.tol).all() for cs in self.contacts
        )
        steps = 1 if straight else FRICTION_INCREMENTS
        for k in range(1, steps + 1):
            for cs in self.contacts:
                cs.commit_friction(u, self.alpha_t)
            share = k / steps  # imposed displacements grow with the load
            u, K_c = self.solve(
                f_start + (f - f_start) * share,
                True,
                None if offset is None else offset * share,
            )
        return u, K_c  # the last increment's stick/slip state is the reported one

    def solve(
        self,
        f: np.ndarray,
        keep_friction: bool = False,
        offset: np.ndarray | None = None,
        warm: bool = False,
        friction_tol: float = FRICTION_TOL,
    ) -> tuple[np.ndarray, sp.csr_matrix]:
        """Settle the active set (and the stick/slip state) under the full-size load f.
        Returns the displacement and the reduced matrix of the final contact state.
        keep_friction starts from the committed friction state (an increment of
        solve_path) instead of relaxing every tangential spring at zero sliding.
        offset: displacement imposed on the fixed DOFs (prescribed movements).
        warm: a fresh solve (not an increment) that starts its anchor iteration from the
        last solve's anchors, for a load close to the last one."""
        self._offset = np.zeros(self.n_dof) if offset is None else offset
        self._friction_tol = friction_tol
        f_f = (f - self.K @ self._offset)[self.free] + self.stabilizer * self.stab_anchor
        load_scale = max(np.abs(f).max(), np.abs(f_f).max(), 1e-30)
        if not keep_friction and self.has_friction:
            self._land(f, offset)
        u = self._offset.copy()
        K_c = self.K_ff
        changed = True
        for cs in self.contacts:  # the open/closed state carries over, friction starts afresh
            cs.aitken = None
            if not keep_friction:
                cs.reset_friction(keep_anchor=warm)
        seen = {self._signature()}
        flips = [np.zeros(len(cs.active), dtype=int) for cs in self.contacts]
        exhausted = True
        changes = 0  # iterations that changed the springs (each needs a new solve matrix)
        sweeps = 0  # iterations that only moved anchors / friction forces (same matrix)
        due = self._newton_after
        answers = 0
        self._by_points = False
        while True:
            K_c = self._penalty_matrix()
            f_c = self._penalty_force()
            u = self._offset.copy()
            u[self.free] = self._solve_free(K_c, f_f + f_c)
            # Decide by the spring force, not the gap: a stiff penalty keeps even a
            # pulling pair's gap at round-off size. The force is taken from equilibrium
            # (K u - f on the slave node equals the contact force) rather than alpha * gap,
            # which would amplify solver round-off. Release a pair when it pulls with more
            # than a negligible share of the contact forces; engage an open pair when it
            # penetrates noticeably on the scale of the displacements. Pairs carrying
            # next to nothing would otherwise chatter between the two states for many
            # iterations, so each pair may change state only a few times per solve.
            residual = np.zeros(self.n_dof)
            residual[self._slave_rows] = self._K_slave @ u - f[self._slave_rows]
            geom_tol = 1e-6 * max(np.abs(u).max(), 1e-30)
            changed = False  # the springs changed (pairs opened / closed, gross slide)
            # only anchors or Coulomb forces moved (same matrix)
            forces_changed = self._slide(K_c, u, residual)
            for k, (cs, count) in enumerate(zip(self.contacts, flips, strict=True)):
                g = cs.gap(u)
                spring = self._normal_spring(k, g, residual)
                # release threshold: 0.1 % of the largest contact pressure. Pairs far from
                # the loaded area carry round-off-sized forces of either sign; releasing
                # them on a tiny tension only to re-engage them one iteration later used
                # to take ten extra factorizations on a bolted plate pair.
                pressure = -spring[cs.active & (spring < 0)]
                force_tol = max(1e-9 * load_scale, 1e-3 * (pressure.max() if len(pressure) else 0))
                new_active = np.where(cs.active, spring <= force_tol, g < -max(cs.tol, geom_tol))
                _engage_deepest_first(cs.active, new_active, g)
                # over the cap a pair stays open but is never glued shut: a pulling pair
                # held closed turned a strip touching down into one stuck to the floor
                frozen = (count >= MAX_FLIPS) & ~cs.active
                new_active = np.where(frozen, cs.active, new_active)
                flipped = new_active != cs.active
                count += flipped
                changed |= bool(np.any(flipped))
                if cs.has_friction:
                    switched, moved = self._coulomb(cs, new_active, u, -spring, force_tol)
                    changed |= switched
                    forces_changed |= moved
                cs.active = new_active
            log.debug(
                "contact iteration: %d changes so far, %d closed, springs %s, forces %s",
                sum(int(x.sum()) for x in flips),
                sum(int(cs.active.sum()) for cs in self.contacts),
                "changed" if changed else "same",
                "moving" if forces_changed else "settled",
            )
            if not changed and not forces_changed:
                exhausted = False
                break
            if changed and not forces_changed:
                # a pure open/closed change: the active-set loop proper
                changes += 1
                signature = self._signature()
                if signature in seen:  # chattering between two states: keep the current one
                    log.info("contact: active set cycles, stopping")
                    exhausted = False
                    break
                seen.add(signature)
                if changes >= MAX_ITERATIONS:
                    break
            else:
                # The friction forces are still moving. Pairs that open or close meanwhile
                # follow the friction relaxation (under a bolt preload the rim of the
                # clamped area opens pair by pair as the anchors settle): they count as
                # sweeps, not as active-set iterations, or the loop gave up after 40 of
                # them with the anchors half settled. MAX_FLIPS still bounds every pair.
                if changed:
                    seen.add(self._signature())
                sweeps += 1
                if sweeps >= MAX_FRICTION_SWEEPS:
                    break
                if sweeps >= due:
                    if self._newton(u, f_f):
                        seen.add(self._signature())
                        self._by_points = True
                        self._newton_after = 2  # the next load will be like this one
                        # judged with a fresh factorization: a part barely held in the
                        # last factorized state leaves an update accurate to a few newtons
                        self._exact_next = True
                        # the next sweep checks it: only new pairs move. Corrected again
                        # and again it is of no help, the sweeps have to get there
                        answers += 1
                        due = sweeps + 1 if answers < NEWTON_TRIES else 2 * sweeps
                    else:
                        self._newton_after = NEWTON_AFTER
                        due = 2 * sweeps
        if exhausted:
            self.converged = False
            log.warning(
                "contact: no settled state after %d state changes and %d friction sweeps",
                changes,
                sweeps,
            )
        log.info(
            "contact: %d iterations (%d state changes), %d factorizations, %d low-rank updates",
            changes + sweeps + 1,
            changes,
            self.factorizations,
            self.updates,
        )
        return u, K_c

    # --- Newton's method on the contact points -----------------------------------------

    def _gradients(self) -> sp.csr_matrix:
        """(3 P, unknowns): gap and two sliding gradients of every pair, set after set."""
        if self._all_rows is None:
            rows, cols, vals = [], [], []
            start = 0
            for cs in self.contacts:
                every = np.ones(len(cs.active), dtype=bool)
                t = cs.tcoefs if cs.has_friction else np.zeros((len(every), 2, 21))
                for k, coefs in enumerate((cs.coefs, t[:, 0], t[:, 1])):
                    dofs, c = self._rows(cs, every, coefs)
                    rows.append(np.repeat(start + 3 * np.arange(len(every)) + k, 21))
                    cols.append(dofs.ravel())
                    vals.append(c.ravel())
                start += 3 * len(every)
            self._all_rows = sp.csr_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(start, len(self.free)),
            )
            if self.basis is not None:
                self._all_rows = (self._all_rows @ self.basis).tocsr()
        return self._all_rows

    def _soft_solve(self) -> np.ndarray:
        """Factorize the parts held at the closed pairs by springs about as stiff as the
        parts themselves, once; returns the spring stiffness of every gradient row. With
        the contact's own stiff springs in the matrix, its round-off times that stiffness
        would be tens of newtons on a slender structure."""
        if self._soft is None:
            C = self._gradients()
            springs = np.concatenate(
                [np.repeat(cs.active * cs.share * self.alpha_t, 3) for cs in self.contacts]
            )
            A = self.K_ff + C.T @ sp.diags(springs) @ C
            self._soft = (self.factorize(A.tocsr()), springs)
            self.factorizations += 1
        return self._soft[1]

    def _compliance_of(self, rows: np.ndarray) -> np.ndarray:
        """W = C A⁻¹ Cᵀ of the given gradient rows, A the matrix of _soft_solve: how far
        the contact points move under unit contact forces. Each column is computed once."""
        C = self._gradients()
        known, W = self._compliance
        new = np.setdiff1d(rows, known)
        if len(new):
            every = np.concatenate([known, new])
            columns = [
                C[every] @ _columns(self._soft[0], C[new[i : i + 64]].T.toarray())
                for i in range(0, len(new), 64)
            ]
            block = np.concatenate(columns, axis=1)  # (every, new)
            grown = np.zeros((len(every), len(every)))
            grown[: len(known), : len(known)] = W
            grown[:, len(known) :] = block
            grown[len(known) :, : len(known)] = block[: len(known)].T
            known, W = every, grown
            self._compliance = (known, W)
        order = np.argsort(known)
        at = order[np.searchsorted(known, rows, sorter=order)]
        return W[np.ix_(at, at)]

    def _newton(self, u: np.ndarray, f_f: np.ndarray) -> bool:
        """Solve for the state of all contact points at once: which are closed, which
        slide, with which force. With the parts condensed onto the contact points the
        problem is small and dense, and the law of every pair is the one of the sweeps
        (penalty normal force, friction cut back to mu N), so a sweep that starts from the
        answer finds nothing left to move. That sweep stays the judge: this only finds the
        answer sooner. False: too many points, no solution found, nothing changed."""
        before = [(cs.active.copy(), cs.anchor.copy(), cs.base.copy()) for cs in self.contacts]
        if self._settle_points(u, f_f) is not None:
            return True
        for cs, (active, anchor, base) in zip(self.contacts, before, strict=True):
            cs.active, cs.anchor, cs.base = active, anchor, base
        return False

    def _settle_points(self, u: np.ndarray, f_f: np.ndarray) -> np.ndarray | None:
        """The displacement (free DOFs) with the closed pairs and their friction settled
        under the reduced load f_f, starting from u and the present state, which is moved
        along. Pairs that turn out to close are added until none is left over."""
        if any(cs.gross for cs in self.contacts):
            return None
        sets = np.cumsum([len(cs.active) for cs in self.contacts])[:-1]
        if 3 * sum(int(cs.active.sum()) for cs in self.contacts) > NEWTON_MAX_UNKNOWNS:
            return None
        springs = self._soft_solve()
        if self.basis is not None:
            f_f = self.basis.T @ f_f
        chosen = np.concatenate([cs.active for cs in self.contacts]) | (springs[::3] > 0)
        gap0 = np.concatenate([cs.gap(self._offset) for cs in self.contacts])
        for _ in range(NEWTON_GROWTH):
            if 3 * int(chosen.sum()) > NEWTON_MAX_UNKNOWNS:
                return None
            for cs in self.contacts:
                if cs.has_friction:  # where the pairs that may close now touched
                    cs.base[~cs.active] = cs.touchdown(u)[~cs.active]
            points = ContactPoints(self, np.split(chosen, sets), springs, u)
            state = points.solve(points.free(f_f))
            if state is None:
                return None
            points.store(state)
            x = self._soft[0](f_f + points.C.T @ state.q.ravel())
            gap = gap0 + self._gradients()[::3] @ x
            if self.basis is not None:
                x = self.basis @ x
            more = chosen | (gap < -1e-6 * np.abs(x).max())
            if (more == chosen).all():
                return x
            chosen = more
            u = self._offset.copy()
            u[self.free] = x
        return None

    def release_on_points(self, f: np.ndarray, offset, u: np.ndarray) -> np.ndarray | None:
        """Where the stabilising springs have to be anchored to pull on nothing (free
        DOFs), found on the contact points alone: the passes of
        static._release_stabilizers without a contact solve each. None: no help."""
        if self._soft is None:  # the sweeps settled quickly
            return None
        self._offset = np.zeros(self.n_dof) if offset is None else offset
        loads = (f - self.K @ self._offset)[self.free]
        x = u[self.free]
        accel = Anderson(ANDERSON_DEPTH, reach=100.0)
        for k in range(RELEASE_PASSES):
            g = self._settle_points(u, loads + self.stabilizer * x)
            if g is None:
                return x if k else None  # as far as it got
            moved, biggest = float(np.abs(g - x).max()), float(np.abs(g).max())
            log.debug("contact points: release pass %d moved %.3g of %.3g", k, moved, biggest)
            if moved <= RELEASE_TOL * biggest:
                return g
            x = accel.step(x, g)
            u = self._offset.copy()
            u[self.free] = g
        return x

    def _land(self, f: np.ndarray, offset: np.ndarray | None) -> np.ndarray:
        """Let parts that hang over a gap down onto what is below them, before any friction
        is worked out; returns the displacement that brings them there. Until it lands such
        a part is held by the stabilising springs alone, and the solves that find its pairs
        closing one after the other throw it metres about. Friction remembers where a pair
        closed: a block pressed straight down through a gap of 0.02 mm ended up 1 mm aside.

        So the part moves toward the solution only as far as the next pair that touches,
        which then holds (both ways, for now) where it is, until the stabilising springs
        carry nothing to speak of. Done once: where the parts land is part of the problem,
        not of one solve."""
        if self._landed is not None:
            return self._landed
        u = np.zeros(self.n_dof) if offset is None else offset.copy()
        self._landed = np.zeros(self.n_dof)
        above = [cs.gap0 > cs.tol for cs in self.contacts]
        if not any(np.any(a & ~cs.active) for a, cs in zip(above, self.contacts, strict=True)):
            return self._landed
        f_f = (f - self.K @ u)[self.free]
        landings = 0
        while landings < MAX_LANDINGS:
            target = u.copy()
            target[self.free] = self._solve_free(
                self._penalty_matrix(), f_f + self._penalty_force()
            )
            v = target[self.free]
            if v @ (self.stabilizer * v) <= LANDING_SHARE * abs(f_f @ v):
                break  # held by something
            share = 1.0
            for cs in self.contacts:
                now, then = cs.gap(u), cs.gap(target)
                meets = ~cs.active & (now > cs.tol) & (then < -cs.tol)
                if meets.any():
                    share = min(share, float((now[meets] / (now - then)[meets]).min()))
            if share >= 1.0:
                break  # nothing in the way: it flies off
            u += share * (target - u)
            for cs in self.contacts:
                touching = ~cs.active & (cs.gap(u) <= cs.tol)
                cs.active = cs.active | touching
                if cs.has_friction:
                    cs.anchor[touching] = cs.sliding(u)[touching]
            landings += 1
        if landings:
            log.info("contact: parts above a gap set down in %d steps", landings)
            for cs in self.contacts:
                if cs.has_friction:
                    cs.origin = (cs.gap(u), cs.sliding(u), cs.anchor.copy())
            self._landed = u
        return self._landed

    def _coulomb(self, cs, new_active, u, normal, force_tol):
        """Friction update of one contact set after a solve; `normal` is the compressive
        normal force of each pair (N). Returns (springs changed, forces still moving).

        Partial slip (return mapping on fixed springs): the elastic trial force
        -alpha_t (s - base) is measured from the anchors committed at the start of the
        increment. Within mu N the pair sticks and its spring stays at the base;
        beyond, the force is cut back onto the friction cone, mu N along the trial force,
        and the spring is re-anchored to carry exactly that force at the current sliding.
        The springs never leave the matrix, so each sweep is one back-substitution, no
        pair can lose its tangential support (a fully slipping bolted plate used to spin
        about the bolt), and friction can only resist: a pair pushed back by its own
        friction force sticks again.

        Gross slide: when the tangential load on the whole interface exceeds mu sum(N),
        no anchor can hold it; the springs leave and every pair carries mu N against the
        movement (_slide; the part is then held only by whatever else holds it, or slides
        away). It starts with mu N against the resultant.
        """
        sliding = cs.sliding(u)
        cs.normal = normal
        limit = cs.friction * np.maximum(normal, 0.0)
        alpha_t = (self.alpha_t * cs.share)[:, None]
        # what the springs carried in this solve: in balance with the loads, unlike `trial`
        demanded = (-alpha_t * (sliding - cs.anchor))[cs.sprung].sum(axis=0)
        # pairs that are open (or have just closed) are force-free where they are
        fresh = ~new_active | ~cs.active
        landed = cs.touchdown(u)
        cs.base[fresh] = landed[fresh]
        cs.anchor[fresh] = landed[fresh]
        trial = -alpha_t * (sliding - cs.base)
        magnitude = np.linalg.norm(trial, axis=1)
        grip = limit[new_active].sum()
        # round-off-sized tangential forces on nearly unloaded pairs are not slip
        over = new_active & (magnitude > limit * (1 + 1e-6) + force_tol)
        # A gross slide needs all three: more tangential load than the grip, as the
        # equilibrium of this solve has it (cut back pair by pair the trial forces of an
        # unsettled sweep add up to the grip as well: a box on a shelf that sags under it
        # was declared sliding with nothing pushing it) and as the friction cones leave
        # it, and no sticking core. Part of the load can be self-equilibrated (a pressed block's Poisson
        # expansion held back by a side support) and relaxes by partial slip instead.
        force = trial.copy()
        force[over] *= (limit[over] / magnitude[over])[:, None]
        if not cs.gross and over.sum() >= GROSS_SLIP_SHARE * new_active.sum() > 0:
            carried = force[new_active].sum(axis=0)
            demand = np.linalg.norm(carried)
            if min(demand, np.linalg.norm(demanded)) >= GROSS_GRIP_SHARE * grip:
                cs.gross = True
                cs.slide = carried / demand
                log.info(
                    "contact: interface slides as a whole (%.4g N of grip %.4g N)", demand, grip
                )
                cs.slip_force = np.where(new_active[:, None], limit[:, None] * cs.slide, 0.0)
                cs.stick[:] = False
                return True, True
        if cs.gross:  # its forces: _slide
            cs.stick[:] = False
            return False, False
        anchor = np.where(new_active[:, None], sliding + force / alpha_t, cs.anchor)
        shift = np.abs(anchor - cs.anchor)
        movement = (alpha_t * shift)[new_active].sum()
        # a state found on the contact points agrees with this sweep to round-off, which
        # the stiff springs turn into tenths of a newton on a long, thin-walled structure
        furthest = shift[new_active].max(initial=0.0)
        same = self._by_points and furthest <= SAME_PLACE * np.abs(u).max()
        anchor = self._accelerate(cs, anchor, new_active)
        total = np.abs(force[new_active]).sum()
        log.debug(
            "friction: closed %d, slipping %d, anchor movement %.3g N of %.3g N",
            int(new_active.sum()),
            int(over.sum()),
            movement,
            total,
        )
        cs.anchor = anchor
        cs.stick = ~over
        return False, bool(not same and movement > self._friction_tol * max(total, force_tol))

    def _slide(self, K_c: sp.csr_matrix, u: np.ndarray, residual: np.ndarray) -> bool:
        """The Coulomb forces of the interfaces that slide as a whole: mu N on every pair,
        against the way it slides. True while they still change.

        How the interfaces slide as a whole (ContactSet.modes) follows from the forces
        through the parts, q = c + A g(q), with the answer A of the model to a unit force
        in each mode: the minimum of a convex function of a few unknowns, found exactly
        (_least_sliding). The direction used to stay as it was when the slide was found.
        Nothing then held the part across it, the last digits of that direction made it
        drift for good, and the stabilising springs, which could not be let go of, kept
        1.5 % of the load of a plate pulled out of a clamp."""
        sets = []
        for cs in self.contacts:
            if cs.has_friction and cs.gross:
                # where the pairs that closed since touched, as this solve has it
                cs.base = cs.touchdown(u)
                normal = np.einsum("pi,pi->p", cs.coefs[:, :3], residual[cs.dofs[:, :3]])
                limit = np.where(cs.active, cs.friction * np.maximum(normal, 0.0), 0.0)
                if limit.sum() > 0:
                    sets.append((cs, limit))
                else:
                    cs.slip_force = np.zeros_like(cs.slip_force)
        if not sets:
            return False
        key = (self._signature(), tuple(id(cs) for cs, _ in sets))
        if self._answers is None or self._answers[0] != key:
            ways = [(cs, limit / limit.sum(), cs.modes(limit)) for cs, limit in sets]
            columns = []
            for cs, weight, modes in ways:
                for j in range(modes.shape[2]):
                    push = np.zeros(self.n_dof)
                    force = np.einsum("p,pk,pki->pi", weight, modes[:, :, j], cs.tcoefs)
                    np.add.at(push, cs.dofs.ravel(), force.ravel())
                    moved = np.zeros(self.n_dof)
                    moved[self.free] = self._solve_free(K_c, push[self.free])
                    columns.append(np.concatenate([_slid(*way, moved) for way in ways]))
            A = np.column_stack(columns)
            self._answers = (key, ways, 0.5 * (A + A.T))
        _, ways, A = self._answers
        now = np.concatenate([_slid(*way, u, way[0].base) for way in ways])
        carried = np.concatenate(
            [np.einsum("pkj,pk->j", modes, cs.slip_force) for cs, _, modes in ways]
        )
        parts, start = [], 0
        for (cs, limit), (_, _, modes) in zip(sets, ways, strict=True):
            # below this it is the parts giving way, not sliding (as the springs of a pair
            # that sticks do)
            least = float((limit * limit / (self.alpha_t * cs.share)).sum() / limit.sum())
            parts.append((slice(start, start + modes.shape[2]), limit, modes, least))
            start += modes.shape[2]
        q = _least_sliding(now - A @ carried, A, parts)
        moving = False
        for (cs, _), (at, limit, modes, least) in zip(sets, parts, strict=True):
            force = -limit[:, None] * _directions(modes @ q[at], least)[0]
            change = np.abs(force - cs.slip_force).sum() / np.abs(force).sum()
            log.debug("friction: slides as a whole, forces moved by %.3g, %s", change, q[at])
            moving |= bool(change > SLIDE_TOL)
            cs.slip_force = force
        return moving

    def _accelerate(self, cs: ContactSet, plain: np.ndarray, active: np.ndarray) -> np.ndarray:
        """Anderson acceleration of the anchor fixed point a -> G(a) (G = one sweep:
        solve, then return mapping). Each plain sweep only removes a small share of the
        error when the springs are stiff against the parts; the last few sweeps tell
        how the error shrinks and the next anchors are extrapolated from them. The
        history restarts when the set of closed pairs changes (the map changes)."""
        x = cs.anchor.ravel()
        g = plain.ravel()
        hist = cs.aitken
        if hist is None or not np.array_equal(hist[2], active):
            cs.aitken = ([x.copy()], [g.copy()], active.copy())
            return plain
        xs, gs, _ = hist
        xs.append(x.copy())
        gs.append(g.copy())
        del xs[: -(ANDERSON_DEPTH + 1)], gs[: -(ANDERSON_DEPTH + 1)]
        F = np.array(gs) - np.array(xs)  # residuals G(x) - x, oldest first
        dF = np.diff(F, axis=0)  # (m, n)
        dG = np.diff(np.array(gs), axis=0)
        try:
            gamma, *_ = np.linalg.lstsq(dF.T, F[-1], rcond=1e-10)
        except np.linalg.LinAlgError:
            return plain
        accelerated = g - gamma @ dG
        if not np.all(np.isfinite(accelerated)):
            return plain
        return np.where(active[:, None], accelerated.reshape(plain.shape), plain)

    def current_solver(self):
        """Exact solver for the current active set on full-size right-hand sides (used for
        the unit responses of the bolt preload)."""
        K_c = self.matrix()

        def run(rhs: np.ndarray) -> np.ndarray:
            out = np.zeros(self.n_dof)
            out[self.free] = self._solve_free(K_c, rhs[self.free])
            return out

        return run


def _slid(cs: ContactSet, weight, modes, u, base=0.0) -> np.ndarray:
    """(r,) how far the interface has slid in each of its modes."""
    return np.einsum("p,pkj,pk->j", weight, modes, cs.sliding(u) - base)


def _directions(sliding: np.ndarray, least: float) -> tuple[np.ndarray, np.ndarray]:
    """((P, 2) direction of each pair's sliding, fading out below `least`, (P,) its size)."""
    size = np.sqrt((sliding**2).sum(axis=1) + least**2)
    return sliding / size[:, None], size


def _least_sliding(c: np.ndarray, A: np.ndarray, parts: list) -> np.ndarray:
    """The sliding q of the interfaces under their friction: the minimum of
    (q - c)ᵀ A⁻¹ (q - c) / 2 + sum of limit · |modes q| over all pairs, c being where they
    would go without it. parts: [(slice of q, limit (P,), modes (P, 2, r), least)].

    Newton's method on a function that has a kink where nothing slides: rounded off first
    over the whole way c, then less and less down to `least`."""
    stiffness = np.linalg.inv(A)
    stiffness = 0.5 * (stiffness + stiffness.T)

    def slope(q, rounding):
        g, H = stiffness @ (q - c), stiffness.copy()
        for at, limit, modes, least in parts:
            d, size = _directions(modes @ q[at], max(least, rounding))
            g[at] += np.einsum("p,pk,pkj->j", limit, d, modes)
            across = np.eye(2) - d[:, :, None] * d[:, None, :]
            H[at, at] += np.einsum("p,pki,pkl,plj->ij", limit / size, modes, across, modes)
        return g, H

    q = c.copy()
    rounding = float(np.abs(c).max())
    finest = min(least for *_, least in parts)
    while True:
        for _ in range(50):
            g, H = slope(q, rounding)
            step = -np.linalg.solve(H, g)
            fall, share = float(g @ step), 1.0
            for _ in range(30):  # along the step the slope rises from fall < 0: stop near 0
                if float(slope(q + share * step, rounding)[0] @ step) <= -0.5 * fall:
                    break
                share *= 0.5
            q = q + share * step
            if np.abs(step).max() <= 1e-9 * max(np.abs(q).max(), rounding):
                break
        if rounding <= finest:
            return q
        rounding = max(0.1 * rounding, finest)


def solve_with_contact(K, f, free, contacts, solve, scale):
    """Compatibility wrapper around ContactSolver with a plain `solve(K_free, f_free)`."""
    solver = ContactSolver(K, free, contacts, lambda A: lambda b: solve(A, b), scale)
    return solver.solve(f)
