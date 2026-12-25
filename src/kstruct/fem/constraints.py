"""Boundary conditions: fixtures and bonded connections.

Where the constrained direction is a global axis (fixed faces, axis-aligned rollers) the
DOF is dropped. Everything else (inclined rollers, pins, bonded ties between non-matching
part meshes) is an equation: eliminated exactly where that is possible (reduction()), a
stiff penalty spring where it is not and in contact solves. The forces of the supports are
taken from equilibrium in both cases (support_forces()).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph  # noqa: F401  (sp.csgraph)
import scipy.sparse.linalg  # noqa: F401  (sp.linalg)
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from scipy.spatial import cKDTree

from kstruct.fem import tet10
from kstruct.fem.mesh import FEMesh
from kstruct.geometry.tessellate import faces_of
from kstruct.i18n import tr
from kstruct.model import Connection, ConnectionKind, FaceRef, FixtureKind, Project

# Stiffness of a penalty equation relative to the softest DOF it joins. Relative to the
# stiffest DOF of the whole model (as it once was) a steel block bonded to a thin plastic
# strip gave equations 1e10 times stiffer than the strip bends: what the rounding of its
# displacement left in them was forces of several per cent of the load.
PENALTY_FACTOR = 1e6
AXIS_TOL = 1e-6


class ConstraintError(Exception):
    pass


@dataclass
class Constraints:
    fixed: np.ndarray  # (3N,) bool, DOFs held at zero
    penalty_rows: list[np.ndarray] = field(default_factory=list)  # each (k,) dof indices
    penalty_coefs: list[np.ndarray] = field(default_factory=list)  # each (k,) coefficients
    # per fixture, for reactions: DOFs it eliminated, and its range of penalty equations
    fixture_dofs: list[np.ndarray] = field(default_factory=list)
    fixture_equations: list[range] = field(default_factory=list)
    # prescribed displacement of the fixed DOFs (mm); zero for ordinary fixed DOFs
    values: np.ndarray | None = None
    # elastic supports: (fixture index, stiffness matrix 3N x 3N) per support
    springs: list[tuple[int, sp.csr_matrix]] = field(default_factory=list)
    # DOFs the floor holds in a linear analysis (contacts_as_bonded)
    floor_dofs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    wall_dofs: dict = field(default_factory=dict)  # {wall index: DOFs an attached wall holds}

    def prescribed(self) -> np.ndarray:
        """(3N,) displacement imposed on the fixed DOFs (all zero without DISPLACEMENT)."""
        return self.values if self.values is not None else np.zeros(len(self.fixed))

    def spring_matrix(self) -> sp.csr_matrix:
        """Sum of the elastic supports' stiffness (added to K, not a constraint)."""
        n = len(self.fixed)
        total = sp.csr_matrix((n, n))
        for _, K in self.springs:
            total = total + K
        return total

    def add_equation(self, dofs: np.ndarray, coefs: np.ndarray) -> None:
        """Penalty-enforce sum(coefs * u[dofs]) == 0."""
        self.penalty_rows.append(np.asarray(dofs))
        self.penalty_coefs.append(np.asarray(coefs, dtype=float))

    def equation_matrix(self, fixed_too: bool = False) -> sp.csr_matrix:
        """(m, 3N) one row per penalty equation; the fixed DOFs' columns are zeroed unless
        fixed_too."""
        n_dof = len(self.fixed)
        if not self.penalty_rows:
            return sp.csr_matrix((0, n_dof))
        sizes = np.array([len(d) for d in self.penalty_rows])
        rows = np.repeat(np.arange(len(sizes)), sizes)
        cols = np.concatenate(self.penalty_rows)
        vals = np.concatenate(self.penalty_coefs)
        if not fixed_too:
            vals = vals * ~self.fixed[cols]
        C = sp.csr_matrix((vals, (rows, cols)), shape=(len(sizes), n_dof))
        C.eliminate_zeros()
        return C

    def penalties(self, diagonal: np.ndarray) -> np.ndarray:
        """(m,) stiffness of each penalty equation for a stiffness matrix with this
        diagonal: PENALTY_FACTOR times the softest DOF it joins."""
        if not self.penalty_rows:
            return np.zeros(0)
        starts = np.cumsum([0] + [len(d) for d in self.penalty_rows[:-1]])
        d = np.asarray(diagonal, dtype=float)[np.concatenate(self.penalty_rows)]
        softest = np.minimum.reduceat(np.where(d > 0, d, np.inf), starts)
        return PENALTY_FACTOR * np.where(np.isfinite(softest), softest, np.max(diagonal))

    def support_forces(
        self, residual: np.ndarray, u: np.ndarray, links=None
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        """(what each DOF's support pushes with, (3N,); the force of each fixture, (3,);
        the force of each link, (k,)).

        residual: K u - f with the elements' (and bolts', elastic supports') stiffness
        only. At a fixed DOF that is what everything outside the elements pushes with:
        the support, but also a tie, a pin or a contact that ends there. Taking it all for
        the support reported 340 N of a 1000 N load where a fixed side face ends at a
        bonded joint. links: more such springs, (matrix (k, 3N), first guess (k,)): the
        closed contact pairs; a third item (k,) marks the frictional ones.
        """
        C = self.equation_matrix(fixed_too=True)
        m = C.shape[0]
        guess = np.zeros(m)
        if links is not None and links[0].shape[0]:
            C = sp.vstack([C, links[0]], format="csr")
            guess = np.concatenate([guess, links[1]])
        support = residual
        mu = np.zeros(C.shape[0], dtype=residual.dtype)
        if C.shape[0]:
            rubbing = np.zeros(len(guess), dtype=bool)
            if links is not None and len(links) > 2:
                rubbing[m:] = links[2]
            mu = link_forces(C, self.fixed, residual, guess, rubbing)
            support = residual - C.T @ mu
        out = []
        springs = dict(self.springs)
        for i, (dofs, equations) in enumerate(
            zip(self.fixture_dofs, self.fixture_equations, strict=True)
        ):
            r = support[dofs]
            total = np.array([r[dofs % 3 == k].sum() for k in range(3)])
            if i in springs:
                total = total - (springs[i] @ u).reshape(-1, 3).sum(axis=0)
            if len(equations):
                rows = slice(equations.start, equations.stop)
                total = total + (C[rows].T @ mu[rows]).reshape(-1, 3).sum(axis=0)
            out.append(total)
        return support, out, mu[m:]

    def elimination(self) -> tuple[sp.csr_matrix, np.ndarray] | None:
        """(T, unknowns): T (3N, k) with u = T û satisfying every constraint exactly, and
        the DOF each û stands for. Fixed DOFs are zero rows, each equation removes one
        slave DOF (u_s = -Σ c_j u_j / c_s), the other free DOFs are the unknowns.
        Tᵀ K T is then positive definite without penalty terms, which iterative solvers
        need.

        Returns None when the equations cannot be untangled cheaply (a slave of one tie
        is the master of another over a large area, or dependent equations); the caller
        then keeps the penalty formulation.
        """
        n_dof = len(self.fixed)
        free = ~self.fixed
        values = self.prescribed()
        if np.any(values) and self.penalty_rows:
            moved = np.flatnonzero(values)
            if any(np.isin(dofs, moved).any() for dofs in self.penalty_rows):
                return None  # an equation through a moved DOF is not homogeneous
        C = self.equation_matrix()
        kept = np.flatnonzero(np.diff(C.indptr) > 0)  # equations on fixed DOFs only: void
        C = C[kept]
        m = C.shape[0]
        if m == 0:
            masters = np.flatnonzero(free)
            T = sp.csr_matrix(
                (np.ones(len(masters)), (masters, np.arange(len(masters)))),
                shape=(n_dof, len(masters)),
            )
            return T, masters
        # pivot: the DOF the equation was written for (listed first: the tied node's own
        # DOF) when it is free, unused and not small; otherwise the largest coefficient
        is_slave = np.zeros(n_dof, dtype=bool)
        slave = np.empty(m, dtype=np.int64)
        for i, eq in enumerate(kept):
            lo, hi = C.indptr[i], C.indptr[i + 1]
            cols, vals = C.indices[lo:hi], np.abs(C.data[lo:hi])
            vals = np.where(is_slave[cols], -1.0, vals)
            k = int(np.argmax(vals))
            if vals[k] < 1e-8:
                return None
            first = self.penalty_rows[eq][0]
            at = np.flatnonzero(cols == first)
            if len(at) and vals[at[0]] >= 0.5 * vals[k]:
                k = int(at[0])
            slave[i] = cols[k]
            is_slave[cols[k]] = True
        masters = np.flatnonzero(free & ~is_slave)
        Css = C[:, slave].tocsc()  # (m, m): identity-like unless equations share slaves
        Csm = C[:, masters].tocsr()
        pattern = (Css != 0).astype(np.int8)
        n_comp, label = sp.csgraph.connected_components(pattern, directed=False)
        diag = Css.diagonal()
        if n_comp == m:  # every equation has its own slave: plain division
            X = sp.diags(1.0 / diag) @ Csm
        else:
            order = np.argsort(label, kind="stable")
            bounds = np.flatnonzero(np.diff(label[order])) + 1
            groups = np.split(order, bounds)
            if max(len(g) for g in groups) > 12:
                return None
            # block-diagonal inverse, one small dense block per coupled group
            rows, cols, vals = [], [], []
            dense = Css.tocsr()
            for g in groups:
                if len(g) == 1:
                    block = np.array([[1.0 / diag[g[0]]]])
                else:
                    block = dense[g][:, g].toarray()
                    if np.linalg.cond(block) > 1e6:
                        return None
                    block = np.linalg.inv(block)
                rows.append(np.repeat(g, len(g)))
                cols.append(np.tile(g, len(g)))
                vals.append(block.ravel())
            inv = sp.csr_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m)
            )
            X = inv @ Csm
        if X.nnz and np.abs(X.data).max() > 1e3:
            return None
        k = len(masters)
        identity = sp.csr_matrix((np.ones(k), (masters, np.arange(k))), shape=(n_dof, k))
        X = X.tocoo()
        slaves = sp.csr_matrix((-X.data, (slave[X.row], X.col)), shape=(n_dof, k))
        return (identity + slaves).tocsr(), masters

    def reduction(self) -> tuple[sp.csr_matrix, np.ndarray, bool]:
        """(T, unknowns, exact) with u = T û: the constraints eliminated where they can be
        (exact), else T only drops the fixed DOFs and the caller adds penalty_matrix()."""
        eliminated = self.elimination()
        if eliminated is not None:
            return *eliminated, True
        free = np.flatnonzero(~self.fixed)
        shape = (len(self.fixed), len(free))
        T = sp.csr_matrix((np.ones(len(free)), (free, np.arange(len(free)))), shape=shape)
        return T, free, False

    def penalty_matrix(self, n_dof: int, diagonal: np.ndarray) -> sp.csr_matrix:
        """The penalty equations as springs, for a stiffness matrix with this diagonal."""
        if not self.penalty_rows:
            return sp.csr_matrix((n_dof, n_dof))
        C = self.equation_matrix(fixed_too=True)
        return (C.T @ sp.diags(self.penalties(diagonal)) @ C).tocsr()


def link_forces(
    C: sp.csr_matrix,
    fixed: np.ndarray,
    residual: np.ndarray,
    guess: np.ndarray,
    rubbing: np.ndarray | None = None,
) -> np.ndarray:
    """(m,) forces μ of the links between the parts (one row of C each: ties, pins, closed
    contacts) that balance the free DOFs: residual = Cᵀ μ there. Spring forces α·gap carry
    the round-off of the displacements (and the tolerance of the friction iteration) α
    times enlarged; equilibrium does not. Of the possible answers (a node held twice) the
    one closest to `guess`. Links that end on supports alone carry nothing, except the
    `rubbing` ones (k,): friction on a node the fixture drags along is a real force, and
    its spring says how large."""
    free = ~fixed
    Cf = C @ sp.diags(free.astype(float))
    used = np.flatnonzero(np.diff(_pruned(Cf).indptr) > 0)
    mu = np.array(guess, dtype=np.result_type(residual, float))
    void = np.ones(len(mu), dtype=bool)
    void[used] = False
    mu[void if rubbing is None else void & ~rubbing] = 0.0
    if len(used) == 0:
        return mu
    Cf = Cf[used].tocsr()
    G = (Cf @ Cf.T).tocsc()
    # dependent rows leave G singular: a slightly shifted G and a few corrections
    # (proximal point iteration) still reach the least-squares answer
    shift = 1e-9 * G.diagonal().max()
    solve = sp.linalg.splu(
        (G + shift * sp.identity(G.shape[0], format="csc")).tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    ).solve
    size = np.linalg.norm(residual[free])
    for _ in range(5):
        r = Cf @ (residual - Cf.T @ mu[used])
        step = solve(r.real) + 1j * solve(r.imag) if np.iscomplexobj(r) else solve(r)
        mu[used] += step
        if np.linalg.norm(Cf.T @ step) <= 1e-12 * max(size, 1e-300):
            break
    return mu


def _pruned(C: sp.csr_matrix) -> sp.csr_matrix:
    C = C.tocsr()
    C.eliminate_zeros()
    return C


def _node_normals(mesh: FEMesh, refs: list[FaceRef]) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted outward normals at the nodes of the given faces."""
    tri_idx = mesh.face_tris(refs)
    tris = mesh.tris[tri_idx]
    _, normal, area = tet10.tri6_load_weights(mesh.nodes[tris])
    acc = np.zeros((mesh.n_nodes, 3))
    np.add.at(acc, tris.ravel(), np.repeat(normal * area[:, None], 6, axis=0))
    nodes = np.unique(tris)
    n = acc[nodes]
    return nodes, n / np.linalg.norm(n, axis=1, keepdims=True)


def _surface_kind(project: Project, ref: FaceRef) -> BRepAdaptor_Surface:
    return BRepAdaptor_Surface(faces_of(project.part(ref.part_id).shape)[ref.face_index])


def build_constraints(
    project: Project, mesh: FEMesh, contacts_as_bonded: bool = True
) -> Constraints:
    """Fixtures, connections and the floor. Contact connections and the floor are linear
    (bonded; the floor holds the nodes touching it) unless the caller handles them itself
    (`contacts_as_bonded=False`, static analysis)."""
    from kstruct.fem.floor import attached_dofs, floor_held_dofs, planes, touches_floor

    if not project.fixtures:
        if not planes(project):
            raise ConstraintError(
                tr("고정이 하나도 없습니다. 부품이 공중에 떠 있어 해석할 수 없습니다.")
            )
        if not touches_floor(project, mesh):  # raises when a part goes through a plane
            raise ConstraintError(
                tr(
                    "고정이 없고 바닥이나 벽에 닿은 부품도 없습니다. 1단계에서 부품을 바닥에 "
                    "내려놓거나 벽에 붙이거나 고정을 추가하세요."
                )
            )
    c = Constraints(fixed=np.zeros(mesh.n_nodes * 3, dtype=bool))

    for fixture in project.fixtures:
        nodes = mesh.face_nodes(fixture.faces)
        if len(nodes) == 0:
            raise ConstraintError(tr("고정할 면이 메시에 없습니다. 메시를 다시 만들어 주세요."))
        already_fixed = c.fixed.copy()
        first_equation = len(c.penalty_rows)

        if fixture.kind == FixtureKind.FIXED:
            c.fixed[(nodes[:, None] * 3 + np.arange(3)).ravel()] = True

        elif fixture.kind == FixtureKind.DISPLACEMENT:
            if all(d is None for d in fixture.displacement):
                raise ConstraintError(
                    tr("강제 변위에 움직일 방향(X·Y·Z 중 하나 이상)을 지정하세요.")
                )
            if c.values is None:
                c.values = np.zeros(mesh.n_nodes * 3)
            for axis, d in enumerate(fixture.displacement):
                if d is None:
                    continue
                dofs = nodes * 3 + axis
                fresh = dofs[~c.fixed[dofs]]  # a DOF already held keeps its first value
                c.fixed[fresh] = True
                c.values[fresh] = float(d)

        elif fixture.kind == FixtureKind.ELASTIC:
            if fixture.stiffness <= 0:
                raise ConstraintError(tr("탄성 지지의 강성은 0보다 커야 합니다."))
            c.springs.append(
                (len(c.fixture_dofs), elastic_support(mesh, fixture.faces, fixture.stiffness))
            )

        elif fixture.kind == FixtureKind.ROLLER:
            for ref in fixture.faces:
                surf = _surface_kind(project, ref)
                face_nodes, normals = _node_normals(mesh, [ref])
                if surf.GetType() == GeomAbs_Plane:
                    n = np.array(surf.Plane().Axis().Direction().Coord())
                    axis = int(np.argmax(np.abs(n)))
                    if 1 - abs(n[axis]) < AXIS_TOL:
                        c.fixed[face_nodes * 3 + axis] = True
                        continue
                for node, n in zip(face_nodes, normals, strict=True):
                    c.add_equation(node * 3 + np.arange(3), n)

        elif fixture.kind == FixtureKind.PIN:
            for ref in fixture.faces:
                surf = _surface_kind(project, ref)
                if surf.GetType() != GeomAbs_Cylinder:
                    raise ConstraintError(
                        tr("핀 고정은 원통면(구멍이나 축)에만 지정할 수 있습니다.")
                    )
                ax = surf.Cylinder().Axis()
                origin = np.array(ax.Location().Coord())
                direction = np.array(ax.Direction().Coord())
                face_nodes = mesh.face_nodes([ref])
                rel = mesh.nodes[face_nodes] - origin
                radial = rel - np.outer(rel @ direction, direction)
                radial /= np.linalg.norm(radial, axis=1, keepdims=True)
                for node, r in zip(face_nodes, radial, strict=True):
                    dofs = node * 3 + np.arange(3)
                    c.add_equation(dofs, r)
                    c.add_equation(dofs, direction)

        # a DOF shared by two fixtures (edge between faces) counts toward the first one
        c.fixture_dofs.append(np.flatnonzero(c.fixed & ~already_fixed))
        c.fixture_equations.append(range(first_equation, len(c.penalty_rows)))

    for connection in project.connections:
        if connection.kind == ConnectionKind.CONTACT and not contacts_as_bonded:
            continue
        add_bonded(c, mesh, connection)
    c.wall_dofs = attached_dofs(project, mesh)  # walls the parts are fastened to
    for wall, dofs in c.wall_dofs.items():
        # not a fixture: the wall's reaction is reported on its own (and a DOF a fixture or
        # another wall holds already belongs to that one)
        c.wall_dofs[wall] = dofs[~c.fixed[dofs]]
        c.fixed[dofs] = True
    if contacts_as_bonded:
        held = floor_held_dofs(project, mesh)
        c.fixed[held] = True  # not a fixture: no reaction entry of its own
        c.floor_dofs = held
    return c


def elastic_support(mesh: FEMesh, refs: list[FaceRef], stiffness: float) -> sp.csr_matrix:
    """Spring foundation on the faces, acting along each triangle's normal: a total
    stiffness `stiffness` (N/mm) spread evenly over the area. Consistent matrix
    k/A · ∫ N_i N_j dA · n nᵀ, so a uniform push of the faces by δ costs exactly k·δ."""
    tri_idx = mesh.face_tris(refs)
    if len(tri_idx) == 0:
        raise ConstraintError(tr("탄성 지지할 면이 메시에 없습니다. 메시를 다시 만들어 주세요."))
    tris = mesh.tris[tri_idx]
    X = mesh.nodes[tris]
    _, normal, area = tet10.tri6_load_weights(X)
    per_area = stiffness / area.sum()
    # ∫ N_i N_j dA on a flat TRI6 (exact): degree-4 integrand, 6-point rule
    M = _tri6_mass(area)  # (S, 6, 6)
    nn = np.einsum("si,sj->sij", normal, normal)  # (S, 3, 3)
    blocks = per_area * np.einsum("sab,sij->saibj", M, nn).reshape(len(tris), 18, 18)
    dofs = (tris[:, :, None] * 3 + np.arange(3)).reshape(len(tris), 18)
    rows = np.repeat(dofs, 18, axis=1).ravel()
    cols = np.tile(dofs, (1, 18)).ravel()
    n = mesh.n_nodes * 3
    return sp.csr_matrix((blocks.ravel(), (rows, cols)), shape=(n, n))


def _tri6_mass(area: np.ndarray) -> np.ndarray:
    """∫ N_i N_j dA for flat TRI6 triangles of the given areas (S, 6, 6), node order
    corners 0..2 then midsides (1,2) (0,2) (0,1)."""
    # standard result for the quadratic triangle (corner-corner 6, corner-own-opposite
    # midside -4, corner-corner off -1, midside 32, midside off 16) / 180
    m = np.array(
        [
            [6, -1, -1, -4, 0, 0],
            [-1, 6, -1, 0, -4, 0],
            [-1, -1, 6, 0, 0, -4],
            [-4, 0, 0, 32, 16, 16],
            [0, -4, 0, 16, 32, 16],
            [0, 0, -4, 16, 16, 32],
        ],
        dtype=float,
    )
    return area[:, None, None] * m[None] / 180.0


# --- bonded (tie) connections -------------------------------------------------------


def _project_to_triangles(p: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray):
    """Closest point on triangles ABC (vectorized). Returns barycentrics and distance."""
    ab, ac, ap = B - A, C - A, p - A
    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    d20 = np.einsum("ij,ij->i", ap, ab)
    d21 = np.einsum("ij,ij->i", ap, ac)
    denom = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    # clamp into the triangle (approximate, good enough for choosing the closest triangle)
    v, w = np.clip(v, 0, 1), np.clip(w, 0, 1)
    s = v + w
    over = s > 1
    v[over], w[over] = v[over] / s[over], w[over] / s[over]
    u = 1 - v - w
    q = u[:, None] * A + v[:, None] * B + w[:, None] * C
    return u, v, w, np.linalg.norm(p - q, axis=1)


def closest_points(
    mesh: FEMesh, master: np.ndarray, nodes: np.ndarray, reach: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each of `nodes` meets the triangles `master` (T, 6): (kept (P,) positions in
    `nodes`, triangle (P,), barycentric coordinates (P, 3)); nodes further than reach ×
    the mean edge from every triangle are left out. The nearest corner triangle is
    looked for first, then the nearest point of its curved face."""
    X = mesh.nodes
    A, B, C = X[master[:, 0]], X[master[:, 1]], X[master[:, 2]]
    edge = np.linalg.norm(B - A, axis=1).mean()
    k = min(8, len(master))
    _, cand = cKDTree((A + B + C) / 3).query(X[nodes], k=k)
    cand = cand.reshape(len(nodes), k)
    flat = cand.ravel()
    p = np.repeat(X[nodes], k, axis=0)
    u, v, w, dist = _project_to_triangles(p, A[flat], B[flat], C[flat])
    best = np.argmin(dist.reshape(-1, k), axis=1) + k * np.arange(len(nodes))
    kept = np.flatnonzero(dist[best] <= reach * edge)
    best = best[kept]
    tri, L = flat[best], np.column_stack([u[best], v[best], w[best]])
    return kept, tri, _onto_curved(X[nodes[kept]], X[master[tri]], L)


def _onto_curved(p: np.ndarray, X: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Barycentric coordinates of the points of the TRI6 faces X (P, 6, 3) nearest to p,
    from those on the corner triangles (Gauss-Newton); flat faces keep theirs."""
    mid = 0.5 * (X[:, [1, 0, 0]] + X[:, [2, 2, 1]])
    size = np.linalg.norm(X[:, 1] - X[:, 0], axis=1)
    curved = np.linalg.norm(X[:, 3:] - mid, axis=2).max(axis=1) > 1e-6 * size
    if not curved.any():
        return L
    L = L.copy()
    p, X, l1, l2 = p[curved], X[curved], L[curved, 1], L[curved, 2]
    for _ in range(6):
        l0 = 1 - l1 - l2
        d1, d2 = tet10.tri6_derivatives(l0, l1, l2)
        t1, t2 = np.einsum("pa,pai->pi", d1, X), np.einsum("pa,pai->pi", d2, X)
        r = p - np.einsum("pa,pai->pi", tet10.tri6_shape(l0, l1, l2), X)
        a, b, c = (t1 * t1).sum(1), (t1 * t2).sum(1), (t2 * t2).sum(1)
        r1, r2 = (t1 * r).sum(1), (t2 * r).sum(1)
        det = a * c - b * b
        l1 = np.clip(l1 + (c * r1 - b * r2) / det, 0, 1)
        l2 = np.clip(l2 + (a * r2 - b * r1) / det, 0, 1)
        over = np.maximum(l1 + l2, 1.0)
        l1, l2 = l1 / over, l2 / over
    L[curved] = np.column_stack([1 - l1 - l2, l1, l2])
    return L


def add_bonded(c: Constraints, mesh: FEMesh, connection: Connection, reach: float = 0.25):
    """Tie every node of faces_b to the surface of faces_a (u_b == interpolated u_a)."""
    master = mesh.tris[mesh.face_tris(connection.faces_a)]
    slave_nodes = mesh.face_nodes(connection.faces_b)
    if len(master) == 0 or len(slave_nodes) == 0:
        raise ConstraintError(tr("접합할 면이 메시에 없습니다."))
    kept, tri, L = closest_points(mesh, master, slave_nodes, reach)
    N = tet10.tri6_shape(*L.T)
    coefs = np.column_stack([np.ones(len(kept)), -N])
    nodes = np.column_stack([slave_nodes[kept], master[tri]])
    for row, coef in zip(nodes, coefs, strict=True):
        for d in range(3):
            c.add_equation(row * 3 + d, coef)
