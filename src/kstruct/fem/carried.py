"""Things that are only a load: a person on a stool, boxes on a shelf, a motor on its frame.

A part marked `weight_only` is not meshed. It is a rigid body whose weight (and whatever
pushes on it) reaches the structure through the areas where it touches it:

- parts of that kind that touch each other (a stack of boxes) move as one rigid body;
- the body stands on a bed of equal springs over its touching areas. Where it is glued or
  bolted on (a bonded connection) the bed also pulls, where it only rests (contact) it can
  only push. The pressure is therefore linear over the area, and drops to zero on the side
  that wants to lift when the weight sits off centre;
- force and moment balance exactly. A body whose weight falls outside what it stands on
  topples, one that is pushed harder than friction holds slides: both are errors that say
  so, never a made-up result;
- when the structure vibrates the body takes part with its mass and its height.

What a real box does on a shelf that sags is carry a little more on its edges; the even bed
gives the shelf the larger bending, so it errs on the safe side.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp

from kstruct.fem.assembly import SolverError
from kstruct.fem.constraints import _tri6_shape
from kstruct.fem.mesh import FEMesh
from kstruct.i18n import tr, tr_data
from kstruct.model import (
    Connection,
    ConnectionKind,
    FaceRef,
    LoadCase,
    LoadKind,
    Part,
    Project,
    active_project,
)

ACROSS = 16  # sample points across the touching area (fewer: it topples a little late)
MAX_SPLIT = 48  # each surface triangle is sampled with at most this many rows
SLIP_STIFFNESS = 1e-3  # sideways / normal stiffness of the bed where the body only rests
MASS_NODES = 48  # nodes that carry a body's mass when the structure vibrates


@dataclass(eq=False)
class Carried:
    """One rigid body on the structure: parts that touch each other, what they rest on and
    what pushes on them (per load case)."""

    parts: tuple[Part, ...]
    connections: tuple[Connection, ...]  # to structural parts, the body's face second
    planes: tuple[tuple[FaceRef, bool], ...]  # faces on the floor / a wall (attached?)
    loads: tuple[tuple, ...]  # per load case: the loads put on the body's faces
    masses: dict[int, float]  # t, by part id

    @property
    def name(self) -> str:
        return ", ".join(tr_data(p.name) for p in self.parts)

    @property
    def mass(self) -> float:  # t
        return sum(self.masses.values())

    @cached_property
    def centre(self) -> np.ndarray:
        """Centre of mass."""
        from kstruct.geometry.assembly import centre_of_volume

        if self.mass <= 0:
            return np.mean([centre_of_volume(p.shape) for p in self.parts], axis=0)
        return sum(self.masses[p.id] * centre_of_volume(p.shape) for p in self.parts) / self.mass

    @cached_property
    def radius(self) -> float:
        """Radius of gyration (mm), from the boxes around the parts: how much the body
        resists being turned."""
        from kstruct.geometry.assembly import bounds, centre_of_volume

        total = 0.0
        for p in self.parts:
            lo, hi = bounds([p.shape])
            own = ((hi - lo) ** 2).sum() / 12 * 2 / 3
            away = ((centre_of_volume(p.shape) - self.centre) ** 2).sum() * 2 / 3
            total += self.masses[p.id] * (own + away)
        return float(np.sqrt(total / self.mass)) if self.mass > 0 else 0.0

    def triangles(self, ref: FaceRef) -> np.ndarray:
        """(n, 3, 3) triangles of one face of the body."""
        from kstruct.geometry.tessellate import tessellate

        part = next(p for p in self.parts if p.id == ref.part_id)
        surface = tessellate(part.shape)
        cells = surface.faces.reshape(-1, 4)[:, 1:]
        return np.asarray(surface.points)[cells[surface.cell_data["face_id"] == ref.face_index]]


def part_mass(project: Project, part: Part) -> float | None:
    """The mass of a part (kg): entered by hand, or from its material; None without either."""
    from kstruct import standards
    from kstruct.geometry.assembly import volume

    if part.mass is not None and part.mass > 0:
        return part.mass
    material = standards.project_materials(project).get(part.material_id)
    return volume(part.shape) * material.density * 1e3 if material is not None else None


def analysis_project(project: Project) -> Project:
    """The project as the solvers take it: the visible parts whose strength is calculated,
    with everything that is only a load gathered in `carried`. The same project when there
    is nothing of that kind (or when it has been done)."""
    project = active_project(project)
    bodies = {p.id for p in project.parts if p.weight_only}
    if not bodies:
        return project

    def on_body(refs) -> bool:
        return any(r.part_id in bodies for r in refs)

    out = Project(**{k: getattr(project, k) for k in project.__dataclass_fields__})
    out.parts = [p for p in project.parts if p.id not in bodies]
    out.fixtures = [f for f in project.fixtures if not on_body(f.faces)]
    out.bolts = [b for b in project.bolts if not on_body([b.hole_a, b.hole_b])]
    out.connections = [c for c in project.connections if not on_body([*c.faces_a, *c.faces_b])]
    out.mesh_refinements = [r for r in project.mesh_refinements if not on_body(r.faces)]
    out.cases = [
        LoadCase(c.name, [ld for ld in c.loads if not on_body(ld.faces)]) for c in project.cases
    ]
    out.carried = _bodies(project, bodies)
    return out


def _bodies(project: Project, ids: set[int]) -> list[Carried]:
    from kstruct.geometry.assembly import support_faces

    group = {i: i for i in ids}
    outside = []
    for c in project.connections:
        a = {r.part_id for r in c.faces_a}
        b = {r.part_id for r in c.faces_b}
        if a <= ids and b <= ids:  # one on the other: they move together
            joined = {group[i] for i in a | b}
            for i, g in group.items():
                if g in joined:
                    group[i] = min(joined)
        elif b <= ids and not a & ids:
            outside.append(c)
        elif a <= ids and not b & ids:
            outside.append(Connection(c.kind, c.faces_b, c.faces_a, c.friction))
    standing = support_faces(project)
    out = []
    for g in dict.fromkeys(group.values()):
        parts = tuple(p for p in project.parts if group.get(p.id) == g)
        own = {p.id for p in parts}
        out.append(
            Carried(
                parts=parts,
                connections=tuple(c for c in outside if c.faces_b[0].part_id in own),
                planes=tuple((r, a) for r, a in standing if r.part_id in own),
                loads=tuple(
                    tuple(ld for ld in case.loads if any(r.part_id in own for r in ld.faces))
                    for case in project.cases
                ),
                masses={p.id: 1e-3 * (part_mass(project, p) or 0.0) for p in parts},
            )
        )
    return out


def misused(project: Project) -> list[tuple[str, Part]]:
    """Weight-only parts that are asked for more than that, with what is wrong: "fixed"
    (held or bolted), "holds" (a structural part stands on it) or "mass" (no weight)."""
    from kstruct.geometry.face_info import outward_normal
    from kstruct.geometry.tessellate import faces_of

    project = active_project(project)
    out = []
    for p in project.parts:
        if not p.weight_only:
            continue
        held = any(r.part_id == p.id for f in project.fixtures for r in f.faces)
        if held or any(p.id in (b.hole_a.part_id, b.hole_b.part_id) for b in project.bolts):
            out.append(("fixed", p))
        if part_mass(project, p) is None:
            out.append(("mass", p))
        for c in project.connections:
            for mine, other in ((c.faces_a, c.faces_b), (c.faces_b, c.faces_a)):
                if mine[0].part_id != p.id or project.part(other[0].part_id).weight_only:
                    continue
                n = outward_normal(faces_of(p.shape)[mine[0].face_index])
                if n is not None and n[2] > 0.5 and c.kind == ConnectionKind.CONTACT:
                    out.append(("holds", p))
    return list({(what, p.id): (what, p) for what, p in out}.values())


# --- where it touches ----------------------------------------------------------------------


@dataclass
class _Bed:
    """Sample points of the areas a body rests on."""

    points: np.ndarray  # (q, 3)
    area: np.ndarray  # (q,)
    normals: np.ndarray  # (q, 3) the way the support pushes the body
    glued: np.ndarray  # (q,) bool: it can also pull
    friction: np.ndarray  # (q,)
    nodes: np.ndarray  # (q, 6) mesh nodes under the point, -1 on the floor or a wall
    shape: np.ndarray  # (q, 6) their shape functions


def _samples(split: int) -> np.ndarray:
    """Barycentric centres of the split² equal triangles a triangle divides into."""
    i, j = np.meshgrid(np.arange(split), np.arange(split), indexing="ij")
    up = i + j < split
    down = i + j < split - 1
    a = np.stack([i[up] + 1 / 3, j[up] + 1 / 3], axis=1)
    b = np.stack([i[down] + 2 / 3, j[down] + 2 / 3], axis=1)
    ab = np.vstack([a, b]) / split
    return np.column_stack([1 - ab.sum(axis=1), ab])


def _inside(points: np.ndarray, triangles: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Which points lie in the triangles, seen along the normal."""
    e1 = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    axes = np.stack([e1, np.cross(normal, e1)], axis=1)
    p, t = points @ axes, triangles @ axes  # (q, 2), (n, 3, 2)
    a, u, v = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    good = np.abs(det) > 1e-12 * max(float(np.abs(det).max()), 1e-300)
    a, u, v, det = a[good], u[good], v[good], det[good]
    hit = np.zeros(len(p), dtype=bool)
    chunk = max(1, 2_000_000 // max(len(a), 1))
    for s in range(0, len(p), chunk):
        d = p[s : s + chunk, None, :] - a
        x = (d[..., 0] * v[:, 1] - d[..., 1] * v[:, 0]) / det
        y = (u[:, 0] * d[..., 1] - u[:, 1] * d[..., 0]) / det
        hit[s : s + chunk] = ((x >= -1e-9) & (y >= -1e-9) & (x + y <= 1 + 1e-9)).any(axis=1)
    return hit


def _on_structure(mesh: FEMesh, body: Carried, c: Connection) -> list[tuple]:
    """Sample points on the structure's surface that the body covers."""
    rows = mesh.face_tris(c.faces_a)
    if len(rows) == 0:
        raise SolverError(tr("하중을 줄 면이 메시에 없습니다. 메시를 다시 만들어 주세요."))
    cover = np.concatenate([body.triangles(r) for r in c.faces_b])
    lo, hi = cover.min(axis=(0, 1)), cover.max(axis=(0, 1))
    corners = mesh.nodes[mesh.tris[rows][:, :3]]
    size = float(np.max(hi - lo))
    near = np.all(
        (corners.min(axis=1) <= hi + 1e-3 * size) & (corners.max(axis=1) >= lo - 1e-3 * size),
        axis=1,
    )
    rows, corners = rows[near], corners[near]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(2 * area, 1e-300)[:, None]
    # the narrow way across the area (two feet of a person: across one foot)
    narrow = np.sqrt(0.5 * np.linalg.norm(
        np.cross(cover[:, 1] - cover[:, 0], cover[:, 2] - cover[:, 0]), axis=1
    ).sum())  # fmt: skip
    edge = np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2).max(axis=1)
    split = np.clip(np.ceil(edge * ACROSS / max(narrow, 1e-9)), 3, MAX_SPLIT).astype(int)
    flat = len(normals) > 0 and float((normals @ normals[0]).min()) > 1 - 1e-6
    out = []
    for s in np.unique(split):
        some = split == s
        L = _samples(int(s))
        pts = np.einsum("ql,tld->tqd", L, corners[some])
        shape = _tri6_shape(*L.T)
        t = len(pts)
        q = pts.reshape(-1, 3)
        if flat:
            hit = _inside(q, cover, normals[0])
        else:  # a round surface: whatever is within the body's extent
            slack = 1e-2 * size
            hit = np.all((q >= lo - slack) & (q <= hi + slack), axis=1)
        which = np.repeat(np.arange(t), len(L))[hit]
        sample = np.tile(np.arange(len(L)), t)[hit]
        out.append(
            (
                q[hit],
                (area[some] / s**2)[which],
                normals[some][which],
                mesh.tris[rows[some]][which],
                shape[sample],
            )
        )
    return out


def _bed(mesh: FEMesh, body: Carried) -> _Bed | None:
    points, area, normals, glued, friction, nodes, shape = [], [], [], [], [], [], []

    def add(p, a, n, sticks, mu, tri, N):
        points.append(p)
        area.append(a)
        normals.append(n)
        glued.append(np.full(len(p), sticks))
        friction.append(np.full(len(p), mu))
        nodes.append(tri)
        shape.append(N)

    for c in body.connections:
        for p, a, n, tri, N in _on_structure(mesh, body, c):
            add(p, a, n, c.kind == ConnectionKind.BONDED, c.friction, tri, N)
    for ref, attached in body.planes:  # what the floor or a wall takes goes nowhere else
        t = body.triangles(ref)
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        L = _samples(8)
        p = np.einsum("ql,tld->tqd", L, t).reshape(-1, 3)
        n = -cross / np.maximum(np.linalg.norm(cross, axis=1), 1e-300)[:, None]
        add(
            p,
            np.repeat(0.5 * np.linalg.norm(cross, axis=1) / len(L), len(L)),
            np.repeat(n, len(L), axis=0),
            attached,
            np.inf,
            np.full((len(p), 6), -1),
            np.zeros((len(p), 6)),
        )
    if not points or sum(len(p) for p in points) == 0:
        return None
    return _Bed(
        *(np.concatenate(x) for x in (points, area, normals, glued, friction, nodes, shape))
    )


# --- equilibrium -----------------------------------------------------------------------------


def _settle(bed: _Bed, force: np.ndarray, moment: np.ndarray, origin: np.ndarray):
    """Force of the body on every sample point (q, 3) for a force and a moment about
    `origin`; None when the bed cannot hold it (the body topples).

    Minimises ½ Σ a |v|² - F·d - M·θ over the rigid motion (d, θ): convex, so Newton with
    a line search finds the one solution there is."""
    size = float(
        np.sqrt((((bed.points - origin) ** 2).sum(axis=1) * bed.area).sum() / bed.area.sum())
    )
    size = max(size, 1e-6)
    r = (bed.points - origin) / size  # moments and turns scaled to the bed's size
    q = len(r)
    G = np.zeros((q, 3, 6))  # v = G ξ
    G[:, [0, 1, 2], [0, 1, 2]] = 1.0
    G[:, 0, 4], G[:, 0, 5] = r[:, 2], -r[:, 1]
    G[:, 1, 3], G[:, 1, 5] = -r[:, 2], r[:, 0]
    G[:, 2, 3], G[:, 2, 4] = r[:, 1], -r[:, 0]
    w = bed.area / bed.area.sum()
    b = np.concatenate([force, np.asarray(moment) / size])
    scale = float(np.linalg.norm(b))
    if scale == 0:
        return np.zeros((q, 3))
    b = b / scale
    Gn = np.einsum("qkj,qk->qj", G, bed.normals)
    full = np.einsum("q,qki,qkj->ij", w * np.where(bed.glued, 1.0, SLIP_STIFFNESS), G, G)
    rest = ~bed.glued
    side = np.einsum("q,qi,qj->ij", w * rest * SLIP_STIFFNESS, Gn, Gn)
    base = full - side + 1e-12 * np.eye(6)

    def pressed(x):
        return np.where(rest, np.minimum(Gn @ x, 0.0), 0.0)

    def energy(x):
        return 0.5 * x @ base @ x + 0.5 * (w * pressed(x) ** 2).sum() - b @ x

    x = np.linalg.lstsq(base + np.einsum("q,qi,qj->ij", w * rest, Gn, Gn), b, rcond=None)[0]
    for _ in range(200):
        p = pressed(x)
        g = base @ x + Gn.T @ (w * p) - b
        if np.linalg.norm(g) < 1e-10:
            break
        on = w * (p < 0)
        H = base + np.einsum("q,qi,qj->ij", on, Gn, Gn)
        step = np.linalg.lstsq(H, -g, rcond=None)[0]
        slope, before, t = g @ step, energy(x), 1.0
        while energy(x + t * step) > before + 1e-4 * t * slope + 1e-15 and t > 1e-10:
            t *= 0.5
        x = x + t * step
    v = np.einsum("qkj,j->qk", G, x)
    vn = np.einsum("qk,qk->q", v, bed.normals)
    normal = np.where(rest, np.minimum(vn, 0.0), vn)
    sideways = v - vn[:, None] * bed.normals
    out = normal[:, None] * bed.normals + np.where(rest, SLIP_STIFFNESS, 1.0)[:, None] * sideways
    out *= w[:, None]
    left = np.concatenate([out.sum(axis=0), np.cross(r, out).sum(axis=0)]) - b
    if np.linalg.norm(left) > 1e-6:
        return None
    return out * scale


def _surface_centre(triangles: np.ndarray) -> np.ndarray:
    area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    return area @ triangles.mean(axis=1) / area.sum()


def _pushes(project: Project, body: Carried) -> tuple[np.ndarray, np.ndarray]:
    """Force on the body in the active load case and its moment about the centre of mass."""
    from kstruct.fem.loads import load_axis

    F, M = np.zeros(3), np.zeros(3)

    def add(force, point) -> None:
        nonlocal F, M
        F = F + force
        M = M + np.cross(np.asarray(point, dtype=float) - body.centre, force)

    for ld in project.loads:
        if ld.kind == LoadKind.GRAVITY:
            add(body.mass * np.asarray(ld.vector, dtype=float), body.centre)
        elif ld.kind == LoadKind.CENTRIFUGAL:
            origin, axis = load_axis(project, ld)
            rel = body.centre - origin
            add(body.mass * ld.magnitude**2 * (rel - (rel @ axis) * axis), body.centre)
    for ld in body.loads[project.active_case]:
        tris = np.concatenate([body.triangles(r) for r in ld.faces])
        vector = np.asarray(ld.vector, dtype=float)
        if ld.kind in (LoadKind.FORCE, LoadKind.BEARING):
            add(vector, _surface_centre(tris))
        elif ld.kind == LoadKind.PRESSURE:
            cross = 0.5 * np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            for push, at in zip(-ld.magnitude * cross, tris.mean(axis=1), strict=True):
                add(push, at)
        elif ld.kind == LoadKind.REMOTE:
            add(vector, ld.point if ld.point is not None else _surface_centre(tris))
        elif ld.kind == LoadKind.MOMENT:
            M = M + vector
        elif ld.kind == LoadKind.TORQUE:
            whole = Project(parts=list(body.parts))
            M = M + ld.magnitude * load_axis(whole, ld)[1]
    return F, M


def carried_forces(project: Project, mesh: FEMesh) -> np.ndarray:
    """(n, 3) nodal forces of everything the structure carries in the active load case."""
    f = np.zeros((mesh.n_nodes, 3))
    for body in project.carried:
        F, M = _pushes(project, body)
        if not (np.any(F) or np.any(M)):
            continue
        bed = _bed(mesh, body)
        if bed is None:
            raise SolverError(
                tr(
                    "'{name}'이(가) 공중에 떠 있습니다. 1단계에서 다른 부품이나 바닥의 평평한 면 "
                    "위에 올려 주세요.",
                    name=body.name,
                ),
                parts=[p.id for p in body.parts],
            )
        t = _settle(bed, F, M, body.centre)
        if t is None:
            raise SolverError(
                tr(
                    "'{name}'이(가) 넘어집니다: 무게 중심이 받치는 면 밖에 있습니다. 더 안쪽으로 "
                    "옮기거나, 실제로 붙어 있다면 1단계의 '부품 사이 연결'을 '붙어 있음'으로 "
                    "바꾸세요.",
                    name=body.name,
                ),
                parts=[p.id for p in body.parts],
            )
        _check_grip(bed, t, body)
        on = bed.nodes[:, 0] >= 0
        share = bed.shape[on][:, :, None] * t[on][:, None, :]
        np.add.at(f, bed.nodes[on].ravel(), share.reshape(-1, 3))
    return f


def riding(project: Project, mesh: FEMesh, displacement: np.ndarray) -> list[tuple]:
    """How far each carried body moves with what it stands on, for showing it there:
    [(part ids, mean displacement (3,) of the area it touches)]."""
    out = []
    for body in project.carried:
        bed = _bed(mesh, body)
        moved = np.zeros(3)
        on = bed.nodes[:, 0] >= 0 if bed is not None else np.zeros(0, dtype=bool)
        if on.any():
            u = np.einsum("qn,qnd->qd", bed.shape[on], displacement[bed.nodes[on]])
            moved = bed.area[on] @ u / bed.area[on].sum()
        out.append((tuple(p.id for p in body.parts), moved))
    return out


def _check_grip(bed: _Bed, t: np.ndarray, body: Carried) -> None:
    """A body that only rests is held sideways by friction, no more."""
    if bed.glued.any() or not np.all(np.isfinite(bed.friction)):
        return
    pressing = np.maximum(-np.einsum("qk,qk->q", t, bed.normals), 0.0)
    sideways = t + pressing[:, None] * bed.normals
    push = float(np.linalg.norm(sideways, axis=1).sum())
    if push > (1 + 1e-6) * float((bed.friction * pressing).sum()) + 1e-9 * float(np.abs(t).sum()):
        raise SolverError(
            tr(
                "'{name}'이(가) 미끄러집니다: 옆으로 미는 힘이 마찰로 버티는 힘보다 큽니다. "
                "1단계의 '부품 사이 연결'에서 마찰계수를 확인하거나, 실제로 붙어 있다면 '붙어 "
                "있음'으로 바꾸세요.",
                name=body.name,
            ),
            parts=[p.id for p in body.parts],
        )


# --- vibration -------------------------------------------------------------------------------


def carried_mass(project: Project, mesh: FEMesh) -> sp.csr_matrix | None:
    """Mass matrix of the carried bodies: each follows the area it stands on as a rigid
    body, with its mass at its own height (a person on a table makes it sway slower than
    the same weight lying on it)."""
    n = mesh.n_nodes * 3
    total = None
    for body in project.carried:
        if body.mass <= 0:
            continue
        bed = _bed(mesh, body)
        if bed is None or not np.any(bed.nodes[:, 0] >= 0):
            continue
        weight = np.zeros(mesh.n_nodes)
        on = bed.nodes[:, 0] >= 0
        np.add.at(weight, bed.nodes[on].ravel(), (bed.shape[on] * bed.area[on, None]).ravel())
        nodes = np.flatnonzero(np.abs(weight) > 1e-9 * np.abs(weight).max())
        nodes, share = _few(mesh.nodes[nodes], np.maximum(weight[nodes], 0.0), nodes)
        G = _follow(mesh.nodes[nodes], share, body.centre)
        inertia = body.mass * np.array([1, 1, 1, *([body.radius**2] * 3)])
        block = G.T @ (inertia[:, None] * G)
        dofs = (nodes[:, None] * 3 + np.arange(3)).ravel()
        rows, cols = np.meshgrid(dofs, dofs, indexing="ij")
        M = sp.csr_matrix((block.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n))
        total = M if total is None else total + M
    return total


def _few(x: np.ndarray, w: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """At most MASS_NODES nodes spread over the area, each with the share around it."""
    if len(nodes) <= MASS_NODES:
        return nodes, w / w.sum()
    chosen = [int(np.argmax(w))]
    d = np.linalg.norm(x - x[chosen[0]], axis=1)
    for _ in range(MASS_NODES - 1):
        chosen.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(x - x[chosen[-1]], axis=1))
    nearest = np.argmin(np.linalg.norm(x[:, None] - x[chosen][None], axis=2), axis=1)
    share = np.bincount(nearest, weights=w, minlength=len(chosen))
    keep = share > 0
    return nodes[np.array(chosen)[keep]], share[keep] / share.sum()


def _follow(x: np.ndarray, w: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """(6, 3n): the rigid motion (of `centre`, and the turn) that fits the nodes' motion
    best, weighted by w."""
    mid = w @ x
    r = x - mid
    J = (w[:, None, None] * ((r * r).sum(axis=1)[:, None, None] * np.eye(3)
         - r[:, :, None] * r[:, None, :])).sum(axis=0)  # fmt: skip
    # θ = J⁻¹ Σ w r × u
    cross = np.zeros((len(x), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2] = -r[:, 2], r[:, 1]
    cross[:, 1, 0], cross[:, 1, 2] = r[:, 2], -r[:, 0]
    cross[:, 2, 0], cross[:, 2, 1] = -r[:, 1], r[:, 0]
    turn = np.einsum("ij,qjk->iqk", np.linalg.pinv(J, rcond=1e-9), w[:, None, None] * cross)
    move = np.einsum("q,ik->iqk", w, np.eye(3))
    arm = centre - mid  # u_centre = u_mid + θ × arm
    lever = np.array([[0, arm[2], -arm[1]], [-arm[2], 0, arm[0]], [arm[1], -arm[0], 0]])
    move = move + np.einsum("ij,jqk->iqk", lever, turn)
    return np.concatenate([move, turn]).reshape(6, -1)
