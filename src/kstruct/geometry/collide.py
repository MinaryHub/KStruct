"""Keeping parts from passing through each other while they are moved (step 1).

`travel` says how far a part can move along a direction before it touches another part:
every surface point of one (tessellation corners plus points along the face edges, so
that two edges crossing are caught too) is cast along the movement onto the other's
triangles, both ways round, as `assembly.drop_distance` does straight down. `limit`
moves a part toward a target one axis at a time, each as far as it is free to go, so a
part pushed against another stops there and slides along it instead of going through.

Parts that already overlap (an imported assembly with interference) are not stopped from
moving apart: only contacts ahead of the surface points count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCP.TopoDS import TopoDS_Shape

from kstruct.geometry.assembly import bounds
from kstruct.geometry.tessellate import tessellate

EDGE_SAMPLES = 40  # points along the longest face edge of a part (shorter edges: fewer)


@dataclass
class Body:
    """A part's surface for collision tests, where it is now."""

    points: np.ndarray  # (n, 3) surface points
    triangles: np.ndarray  # (m, 3, 3)
    rim: np.ndarray  # (m, 3) bool: edge (B,C), (C,A), (A,B) of the triangle is a face edge
    normals: np.ndarray  # (m, 3) outward (not unit length)
    lo: np.ndarray
    hi: np.ndarray

    def moved(self, d: np.ndarray) -> Body:
        return Body(
            self.points + d, self.triangles + d, self.rim, self.normals, self.lo + d, self.hi + d
        )


def body(shape: TopoDS_Shape) -> Body:
    mesh = tessellate(shape, 2e-3)
    lo, hi = bounds([shape])
    if mesh.n_cells == 0:
        empty = np.zeros((0, 3))
        return Body(empty, np.zeros((0, 3, 3)), np.zeros((0, 3), bool), empty, lo, hi)
    points = np.asarray(mesh.points, dtype=float)
    idx = mesh.faces.reshape(-1, 4)[:, 1:]
    triangles = points[idx]
    # faces are tessellated one by one: an edge used by one triangle only is a face edge
    edges = np.stack([idx[:, [1, 2]], idx[:, [2, 0]], idx[:, [0, 1]]], axis=1)  # (m, 3, 2)
    keys = np.sort(edges, axis=2).reshape(-1, 2)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    rim = (counts[inverse.ravel()] == 1).reshape(-1, 3)
    # points along the triangle edges, so that an edge crossing a face is seen
    step = max(float(np.max(hi - lo)) / EDGE_SAMPLES, 1e-9)
    a = triangles.reshape(-1, 3)
    b = np.roll(triangles, -1, axis=1).reshape(-1, 3)
    count = np.minimum(np.linalg.norm(b - a, axis=1) // step, EDGE_SAMPLES).astype(int)
    extra = []
    for k in range(1, int(count.max(initial=0)) + 1):
        sel = count >= k
        t = (k / (count[sel] + 1))[:, None]  # k-th of count evenly spaced points
        extra.append(a[sel] + t * (b[sel] - a[sel]))
    if extra:
        points = np.vstack([points, *extra])
    # an edge between two triangles was sampled from both sides, corners once per face
    digits = 9 - int(np.floor(np.log10(max(float(np.max(hi - lo)), 1e-9))))
    points = points[np.unique(np.round(points, digits), axis=0, return_index=True)[1]]
    # tessellate() winds every triangle outward (reversed faces are flipped)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return Body(points, triangles, rim, normals, lo, hi)


RIM = 1e-6  # a point this close (barycentric) to a face's edge only grazes the face


def _pairs(points: np.ndarray, lo: np.ndarray, hi: np.ndarray, limit: int = 4_000_000):
    """Index pairs (points, boxes) with lo <= point <= hi in the plane, a chunk at a time,
    through a uniform grid over the boxes: testing every point against every triangle made
    a drilled plate lag behind the mouse."""
    n = len(lo)
    if n == 0 or len(points) == 0:
        return
    origin = lo.min(axis=0)
    span = np.maximum(hi.max(axis=0) - origin, 1e-12)
    cells = int(np.clip(np.sqrt(n), 1, 128))
    size = span / cells

    def cell_of(q):
        return np.clip(((q - origin) // size).astype(int), 0, cells - 1)

    # every box is listed in each cell it covers
    first, last = cell_of(lo), cell_of(hi)
    wide = last - first + 1
    count = wide[:, 0] * wide[:, 1]
    box = np.repeat(np.arange(n), count)
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    cell = (first[box, 0] + k % wide[box, 0]) * cells + first[box, 1] + k // wide[box, 0]
    order = np.argsort(cell, kind="stable")
    box = box[order]
    start = np.searchsorted(cell[order], np.arange(cells * cells + 1))

    near = np.flatnonzero(np.all((points >= origin) & (points <= origin + span), axis=1))
    q = cell_of(points[near])
    q = q[:, 0] * cells + q[:, 1]
    many = start[q + 1] - start[q]
    ends = np.cumsum(many)
    a = 0
    while a < len(near):
        done = ends[a - 1] if a else 0
        b = max(a + 1, int(np.searchsorted(ends, done + limit, side="right")))
        r = np.repeat(np.arange(a, b), many[a:b])
        if len(r):
            offset = np.arange(len(r)) - np.repeat(np.cumsum(many[a:b]) - many[a:b], many[a:b])
            t = box[start[q[r]] + offset]
            r = near[r]
            inside = np.all((points[r] >= lo[t]) & (points[r] <= hi[t]), axis=1)
            yield r[inside], t[inside]
        a = b


def _weights(q, A, B, C, D):
    """Barycentric weights of B and C at the points q (plan view; D: twice the area)."""
    l1 = ((q[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (q[:, 1] - A[:, 1])) / D
    l2 = ((B[:, 0] - A[:, 0]) * (q[:, 1] - A[:, 1]) - (q[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])) / D
    return l1, l2


def _plan(triangles: np.ndarray):
    """Corners and plan-view determinant of the triangles, and which are not edge-on."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    area = np.abs(det)
    flat = area > 1e-12 * max(1.0, float(area.max(initial=0.0)))  # edge-on: nothing to hit
    return a[flat], b[flat], c[flat], det[flat], flat


def _gaps(points, triangles, rim, tol: float) -> float:
    """Smallest distance from the points down (-Z) onto the triangles below them; inf when
    none is below. A point that only meets a face at the face's edge (the parts slide
    along each other in contact) does not count; inner triangle edges do."""
    if len(points) == 0 or len(triangles) == 0:
        return np.inf
    a, b, c, det, flat = _plan(triangles)
    rim = rim[flat]
    lo = np.minimum(np.minimum(a, b), c)[:, :2] - tol
    hi = np.maximum(np.maximum(a, b), c)[:, :2] + tol
    best = np.inf
    for r, t in _pairs(points[:, :2], lo, hi):
        q = points[r]
        A, B, C = a[t], b[t], c[t]
        l1, l2 = _weights(q, A, B, C, det[t])
        bary = np.stack([1.0 - l1 - l2, l1, l2], axis=1)  # weights of A, B, C
        need = np.where(rim[t], RIM, -1e-9)  # weight of A belongs to edge (B, C), ...
        hit = np.all(bary >= need, axis=1)
        if not hit.any():
            continue
        z = A[:, 2] + l1 * (B[:, 2] - A[:, 2]) + l2 * (C[:, 2] - A[:, 2])
        gap = (q[:, 2] - z)[hit]
        gap = gap[gap >= -tol]
        if len(gap):
            best = min(best, float(gap.min()))
    return best


def _frame(u: np.ndarray) -> np.ndarray:
    """Rotation taking the unit vector u to -Z."""
    z = -u
    x = np.cross(z, [1.0, 0.0, 0.0])
    if np.linalg.norm(x) < 0.5:
        x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])


def travel(moving: Body, others: list[Body], u, reach: float, tol: float) -> float:
    """How far `moving` can go along the unit vector u (up to `reach`) before it touches
    one of `others`. 0 when it already touches something ahead."""
    u = np.asarray(u, dtype=float)
    swept_lo = np.minimum(moving.lo, moving.lo + reach * u) - tol
    swept_hi = np.maximum(moving.hi, moving.hi + reach * u) + tol
    R = _frame(u)
    best = reach
    for other in others:
        if np.any(other.lo > swept_hi) or np.any(other.hi < swept_lo):
            continue  # nowhere near the path
        tris = other.triangles
        # only faces met from outside: theirs facing against the movement, ours facing
        # along it (a part that already overlaps leaves through faces met from inside)
        keep = np.all((tris.max(axis=1) >= swept_lo) & (tris.min(axis=1) <= swept_hi), axis=1)
        keep &= other.normals @ u < 0
        pts = other.points[np.all((other.points >= swept_lo) & (other.points <= swept_hi), axis=1)]
        own_pts = moving.points
        facing = moving.normals @ u > 0
        own_tris = moving.triangles[facing]
        flip = np.diag([1.0, 1.0, -1.0])  # their points move up into our faces
        best = min(
            best,
            # our points run into their faces; their points into ours (going the other way)
            _gaps(own_pts @ R.T, tris[keep] @ R.T, other.rim[keep], tol),
            _gaps(pts @ R.T @ flip, own_tris @ R.T @ flip, moving.rim[facing], tol),
        )
        if best <= 0:
            return 0.0
    return max(best, 0.0)


def _plane_room(moving: Body, planes, u: np.ndarray, tol: float) -> float:
    """How far the part can go along the axis direction u before reaching one of the
    support planes [(point, normal facing the parts)] ahead of it; inf when none is. A
    part already through a plane (put there with the check off) may leave it."""
    room = np.inf
    k = int(np.argmax(np.abs(u)))
    for point, normal in planes:
        normal = np.asarray(normal, dtype=float)
        if float(normal @ u) >= -0.5:
            continue  # not ahead (only planes square to the axes)
        near = moving.lo[k] if normal[k] > 0 else moving.hi[k]
        gap = (float(near) - float(np.asarray(point)[k])) * np.sign(normal[k])
        if gap >= -tol:
            room = min(room, max(gap, 0.0))
    return room


def limit(moving: Body, others: list[Body], start, target, tol: float, planes=()) -> np.ndarray:
    """Where a part moved from offset `start` toward offset `target` ends up when it may
    not pass through `others` nor through the support planes (floor, walls: [(point,
    normal facing the parts)]): one axis at a time, each as far as it is free to go."""
    current = np.asarray(start, dtype=float).copy()
    target = np.asarray(target, dtype=float)
    for axis in np.argsort(-np.abs(target - current)):
        step = float(target[axis] - current[axis])
        if abs(step) <= tol:
            current[axis] = target[axis]
            continue
        u = np.zeros(3)
        u[axis] = np.sign(step)
        here = moving.moved(current)
        free = min(travel(here, others, u, abs(step), tol), _plane_room(here, planes, u, tol))
        current[axis] += np.sign(step) * min(abs(step), free)
    return current


def overlapping(project, part_id: int) -> list[int]:
    """Ids of the visible parts the part overlaps (shares volume with; touching is fine),
    for movements that jump instead of travelling (a quarter turn)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

    from kstruct.geometry.assembly import volume

    part = project.part(part_id)
    lo, hi = bounds([part.shape])
    own = volume(part.shape)
    out = []
    for other in project.parts:
        if other.id == part_id or not other.visible:
            continue
        olo, ohi = bounds([other.shape])
        if np.any(olo >= hi) or np.any(ohi <= lo):
            continue
        common = BRepAlgoAPI_Common(part.shape, other.shape)
        common.Build()
        if not common.IsDone():
            continue
        shared = volume(common.Shape())
        if shared > 1e-6 * max(min(own, volume(other.shape)), 1e-12):
            out.append(other.id)
    return out


def turned(b: Body, m: np.ndarray) -> Body:
    """The body moved by the rigid 4x4 matrix m (a turn, possibly with a shift)."""
    r, t = np.asarray(m, dtype=float)[:3, :3], np.asarray(m, dtype=float)[:3, 3]
    points = b.points @ r.T + t
    corners = b.triangles.reshape(-1, 3) @ r.T + t
    every = np.vstack([points, corners]) if len(corners) else points
    lo = every.min(axis=0) if len(every) else b.lo
    hi = every.max(axis=0) if len(every) else b.hi
    return Body(points, corners.reshape(-1, 3, 3), b.rim, b.normals @ r.T, lo, hi)


# two slanted directions for the inside test: a ray along a face edge of a part that is
# square to the axes would count one crossing twice; both rays must say "inside"
_RAYS = (np.array([0.2113, 0.3271, -0.9211]), np.array([-0.3412, 0.1543, -0.9272]))


def _inside(points: np.ndarray, other: Body, tol: float) -> np.ndarray:
    """Which points lie inside the closed surface of `other` (more than tol from it)."""
    out = np.ones(len(points), dtype=bool)
    for u in _RAYS:
        R = _frame(u / np.linalg.norm(u))
        q = points @ R.T
        a, b, c, det, _ = _plan(other.triangles @ R.T)
        lo = np.minimum(np.minimum(a, b), c)[:, :2] - tol
        hi = np.maximum(np.maximum(a, b), c)[:, :2] + tol
        crossings = np.zeros(len(q), dtype=int)
        touching = np.zeros(len(q), dtype=bool)
        for r, t in _pairs(q[:, :2], lo, hi):
            s = q[r]
            A, B, C, D = a[t], b[t], c[t], det[t]
            l1, l2 = _weights(s, A, B, C, D)
            l0 = 1.0 - l1 - l2
            z = A[:, 2] + l1 * (B[:, 2] - A[:, 2]) + l2 * (C[:, 2] - A[:, 2])
            gap = s[:, 2] - z
            hit = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            np.add.at(crossings, r[hit & (gap > tol)], 1)
            # on (or within tol of) the surface: touching, not inside
            size = tol / np.maximum(np.abs(D), 1e-300) ** 0.5
            near = (l0 >= -size) & (l1 >= -size) & (l2 >= -size) & (np.abs(gap) <= tol)
            touching[r[near]] = True
        out &= (crossings % 2 == 1) & ~touching
    return out


def intersects(a: Body, b: Body, tol: float) -> bool:
    """Whether two bodies share volume (touching is fine): a surface point of one (corners
    and points along the edges, so that crossing edges are seen) lies inside the other."""
    if np.any(a.lo >= b.hi - tol) or np.any(b.lo >= a.hi - tol):
        return False
    for p, other in ((a.points, b), (b.points, a)):
        near = p[np.all((p > other.lo + tol) & (p < other.hi - tol), axis=1)]
        if len(near) and _inside(near, other, tol).any():
            return True
    return False
