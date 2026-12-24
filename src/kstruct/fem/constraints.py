"""Boundary conditions: fixtures and bonded connections.

Exact DOF elimination is used where the constrained direction is a global axis (fixed
faces, axis-aligned rollers). Everything else (inclined rollers, pins, bonded ties between
non-matching part meshes) is enforced with stiff penalty springs.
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

PENALTY_FACTOR = 1e6  # relative to the largest stiffness diagonal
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

    def support_forces(
        self, u: np.ndarray, residual: np.ndarray, stiffness_scale: float, exact: bool
    ) -> tuple[list[np.ndarray], np.ndarray] | None:
        """((3,) force each fixture puts on the structure, (3N,) support force at every
        fixed DOF, whatever holds it). residual = internal forces minus
        loads, without the constraint equations' own forces: on a fixed DOF it is the
        support force *plus* whatever the equations through that DOF carry (a part bonded
        along the edge of a fixed face hands its load over right there), so those come off.
        exact: the equations were eliminated and carry multipliers instead of penalty
        springs. None when these cannot be determined although a fixture needs them."""
        full = self.equation_matrix(with_fixed=True)
        if exact:
            mu = self._multipliers(residual)
            if mu is None:
                if any(len(eqs) for eqs in self.fixture_equations):
                    return None
                mu = np.zeros(full.shape[0])
        else:
            mu = -PENALTY_FACTOR * stiffness_scale * (full @ u)
        at_supports = residual - full.T @ mu
        pushes = {i: -(Ks @ u) for i, Ks in self.springs}  # elastic supports
        out = []
        for i, (dofs, eqs) in enumerate(
            zip(self.fixture_dofs, self.fixture_equations, strict=True)
        ):
            r = np.zeros(3)
            np.add.at(r, dofs % 3, at_supports[dofs])
            if i in pushes:
                r += pushes[i].reshape(-1, 3).sum(axis=0)
            if len(eqs):
                own = full[eqs.start : eqs.stop].T @ mu[eqs.start : eqs.stop]
                r += own.reshape(-1, 3).sum(axis=0)
            out.append(r)
        return out, at_supports

    def penalty_forces(self, u: np.ndarray, equations: range, stiffness_scale: float) -> np.ndarray:
        """(3,) total force the given penalty equations exert on the structure."""
        alpha = PENALTY_FACTOR * stiffness_scale
        total = np.zeros(3)
        for i in equations:
            dofs, c = self.penalty_rows[i], self.penalty_coefs[i]
            force = -alpha * c * (c @ u[dofs])
            np.add.at(total, dofs % 3, force)
        return total

    def equation_matrix(self, with_fixed: bool = False) -> sp.csr_matrix:
        """(m, 3N) one row per penalty equation, with the fixed DOFs' columns zeroed
        (unless with_fixed)."""
        n_dof = len(self.fixed)
        if not self.penalty_rows:
            return sp.csr_matrix((0, n_dof))
        sizes = np.array([len(d) for d in self.penalty_rows])
        rows = np.repeat(np.arange(len(sizes)), sizes)
        cols = np.concatenate(self.penalty_rows)
        vals = np.concatenate(self.penalty_coefs)
        if not with_fixed:
            vals = vals * ~self.fixed[cols]
        C = sp.csr_matrix((vals, (rows, cols)), shape=(len(sizes), n_dof))
        C.eliminate_zeros()
        return C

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

    def _multipliers(self, residual: np.ndarray) -> np.ndarray | None:
        """(m,) multiplier μ of each equation when the constraints hold exactly:
        K u - f = Cᵀ μ on the free DOFs, solved for μ in the least-squares sense.
        None when the equations are dependent."""
        C = self.equation_matrix()
        m = C.shape[0]
        mu = np.zeros(m)
        if m == 0:
            return mu
        r = residual * ~self.fixed
        G = (C @ C.T).tocsc()
        idx = np.flatnonzero(G.diagonal() > 0)
        try:
            mu[idx] = sp.linalg.spsolve(G[idx][:, idx], (C @ r)[idx])
        except RuntimeError:
            return None
        return mu if np.all(np.isfinite(mu)) else None

    def penalty_matrix(self, n_dof: int, stiffness_scale: float) -> sp.csr_matrix:
        if not self.penalty_rows:
            return sp.csr_matrix((n_dof, n_dof))
        rows, cols, vals = [], [], []
        for dofs, c in zip(self.penalty_rows, self.penalty_coefs, strict=True):
            rows.append(np.repeat(dofs, len(dofs)))
            cols.append(np.tile(dofs, len(dofs)))
            vals.append(np.outer(c, c).ravel())
        alpha = PENALTY_FACTOR * stiffness_scale
        return sp.csr_matrix(
            (alpha * np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_dof, n_dof),
        )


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
    for dofs in c.wall_dofs.values():
        c.fixed[dofs] = True  # not a fixture: the wall's reaction is reported on its own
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


def _tri6_shape(l0: np.ndarray, l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            l0 * (2 * l0 - 1),
            l1 * (2 * l1 - 1),
            l2 * (2 * l2 - 1),
            4 * l1 * l2,
            4 * l0 * l2,
            4 * l0 * l1,
        ],
        axis=-1,
    )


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


def add_bonded(c: Constraints, mesh: FEMesh, connection: Connection, tol: float | None = None):
    """Tie every node of faces_b to the surface of faces_a (u_b == interpolated u_a)."""
    master = mesh.tris[mesh.face_tris(connection.faces_a)]
    slave_nodes = mesh.face_nodes(connection.faces_b)
    if len(master) == 0 or len(slave_nodes) == 0:
        raise ConstraintError(tr("접합할 면이 메시에 없습니다."))
    X = mesh.nodes
    A, B, C = X[master[:, 0]], X[master[:, 1]], X[master[:, 2]]
    edge = np.linalg.norm(B - A, axis=1).mean()
    tol = tol if tol is not None else 0.25 * edge

    tree = cKDTree((A + B + C) / 3)
    k = min(8, len(master))
    _, cand = tree.query(X[slave_nodes], k=k)
    cand = cand.reshape(len(slave_nodes), k)

    for node, tris in zip(slave_nodes, cand, strict=True):
        p = np.repeat(X[node][None], len(tris), axis=0)
        u, v, w, dist = _project_to_triangles(p, A[tris], B[tris], C[tris])
        best = int(np.argmin(dist))
        if dist[best] > tol:
            continue  # node not on the shared area
        N = _tri6_shape(u[best], v[best], w[best])
        tri_nodes = master[tris[best]]
        for d in range(3):
            c.add_equation(np.concatenate([[node * 3 + d], tri_nodes * 3 + d]), np.r_[1.0, -N])
