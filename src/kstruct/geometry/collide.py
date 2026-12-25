"""Keeping parts from passing through each other while they are moved (step 1).

`travel` says how far a part can move along a direction before it touches another part:
every surface point of one is cast along the movement onto the other's triangles, both
ways round, and every edge of one is met with every edge of the other (two bars that
cross touch with no corner of either near the other). Where the outlines run along each
other (two boxes with flush sides) every corner is on a rim of the other and no edges
cross: there a point just inside the face tells the parts ahead from those alongside.
`limit`
moves a part toward a target one axis at a time, each as far as it is free to go, so a
part pushed against another stops there and slides along it instead of going through.

Parts that already overlap (an imported assembly with interference) are not stopped from
moving apart: only contacts ahead of the surface points count.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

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
    # (k, 2) triangle numbers on either side of every edge that is a corner of the surface
    # (not a diagonal inside a flat face), and (k, 2, 3) its ends
    sides: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), int))
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))

    def moved(self, d: np.ndarray) -> Body:
        return replace(
            self,
            points=self.points + d,
            triangles=self.triangles + d,
            lo=self.lo + d,
            hi=self.hi + d,
            edges=self.edges + d,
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
    # tessellate() winds every triangle outward (reversed faces are flipped)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    ends, sides = _edges(triangles, normals)
    return Body(points, triangles, rim, normals, lo, hi, sides, ends)


def _edges(triangles: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """((k, 2, 3) ends, (k, 2) triangles on either side) of the edges where the surface
    turns; the same triangle twice where no neighbour was found."""
    if len(triangles) == 0:
        return np.zeros((0, 2, 3)), np.zeros((0, 2), int)
    size = max(float(np.ptp(triangles.reshape(-1, 3), axis=0).max()), 1e-12)
    keys = np.round(triangles.reshape(-1, 3) / (1e-7 * size)).astype(np.int64)
    _, first, node = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    node = node.reshape(-1, 3)
    pairs = np.stack([node[:, [0, 1]], node[:, [1, 2]], node[:, [2, 0]]], axis=1).reshape(-1, 2)
    owner = np.repeat(np.arange(len(triangles)), 3)
    pairs = np.sort(pairs, axis=1)
    real = pairs[:, 0] != pairs[:, 1]
    pairs, owner = pairs[real], owner[real]
    unique, inverse, count = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.ravel(), kind="stable")
    at = np.concatenate([[0], np.cumsum(count)[:-1]])
    sides = np.stack([owner[order[at]], owner[order[at + (count > 1)]]], axis=1)
    n = normals / np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
    turns = np.einsum("ij,ij->i", n[sides[:, 0]], n[sides[:, 1]]) < 1 - 1e-9
    keep = turns | (count != 2)
    return triangles.reshape(-1, 3)[first[unique[keep]]], sides[keep]


def _crossings(ours: np.ndarray, theirs: np.ndarray, tol: float) -> float:
    """Smallest distance from our edges down (-Z) to the edges of theirs they cross; inf
    when none do. Edges that run side by side or meet at an end only graze."""
    best = np.inf
    if len(ours) == 0 or len(theirs) == 0:
        return best
    q, s = theirs[:, 0], theirs[:, 1] - theirs[:, 0]
    lo, hi = theirs[:, :, :2].min(axis=1), theirs[:, :, :2].max(axis=1)
    bottom = theirs[:, :, 2].min(axis=1)
    length = np.linalg.norm(s, axis=1)
    chunk = max(1, 2_000_000 // len(theirs))
    for start in range(0, len(ours), chunk):
        part = ours[start : start + chunk]
        near = np.all(part[:, None, :, :2].min(axis=2) <= hi, axis=2)
        near &= np.all(part[:, None, :, :2].max(axis=2) >= lo, axis=2)
        near &= part[:, :, 2].max(axis=1)[:, None] >= bottom - tol
        i, j = np.nonzero(near)
        if len(i) == 0:
            continue
        p, r = part[i, 0], part[i, 1] - part[i, 0]
        t = s[j]
        det = r[:, 0] * t[:, 1] - r[:, 1] * t[:, 0]
        cross = np.abs(det) > 1e-9 * np.linalg.norm(r, axis=1) * length[j]
        i, j, p, r, t, det = i[cross], j[cross], p[cross], r[cross], t[cross], det[cross]
        d = q[j] - p
        a = (d[:, 0] * t[:, 1] - d[:, 1] * t[:, 0]) / det
        b = (d[:, 0] * r[:, 1] - d[:, 1] * r[:, 0]) / det
        hit = (a > RIM) & (a < 1 - RIM) & (b > RIM) & (b < 1 - RIM)
        gap = (p[:, 2] + a * r[:, 2] - q[j, 2] - b * t[:, 2])[hit]
        gap = gap[gap >= -tol]
        if len(gap):
            best = min(best, float(gap.min()))
    return best


RIM = 1e-6  # a point this close (barycentric) to a face's edge only grazes the face


INWARD = 1e-3  # how far inside its face (share of the triangle) a corner is looked at


def _just_inside(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """((k, 3) points a little inside each triangle at its corners and halfway along its
    sides, (k, 3) those corners and halfway points themselves)."""
    halfway = 0.5 * (triangles + np.roll(triangles, -1, axis=1))
    at = np.concatenate([triangles, halfway], axis=1)
    inside = at + INWARD * (triangles.mean(axis=1, keepdims=True) - at)
    return inside.reshape(-1, 3), at.reshape(-1, 3)


def _gaps(points, triangles, rim, tol: float, at=None) -> float:
    """Smallest distance from the points down (-Z) onto the triangles below them; inf when
    none is below. A point that only meets a face at the face's edge (the parts slide
    along each other in contact) does not count; inner triangle edges do. at: measure from
    these places instead, which the points stand for (_just_inside)."""
    if len(points) == 0 or len(triangles) == 0:
        return np.inf
    lo, hi = triangles.reshape(-1, 3).min(axis=0), triangles.reshape(-1, 3).max(axis=0)
    over = np.all((points[:, :2] >= lo[:2] - tol) & (points[:, :2] <= hi[:2] + tol), axis=1)
    over &= points[:, 2] >= lo[2] - tol
    points, at = points[over], None if at is None else at[over]
    if len(points) == 0:
        return np.inf
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    area = np.abs(det)
    flat = area > 1e-12 * max(1.0, float(area.max(initial=0.0)))  # edge-on: nothing to hit
    a, b, c, det, rim = a[flat], b[flat], c[flat], det[flat], rim[flat]
    lo = np.minimum(np.minimum(a, b), c)[:, :2] - tol
    hi = np.maximum(np.maximum(a, b), c)[:, :2] + tol
    best = np.inf
    for r, t in _near(points[:, :2], lo, hi):
        q = points[r]
        A, B, C, D = a[t], b[t], c[t], det[t]
        l1, l2 = _weights(q, A, B, C, D)
        bary = np.stack([1.0 - l1 - l2, l1, l2], axis=1)  # weights of A, B, C
        need = np.where(rim[t], RIM, -1e-9)  # weight of A belongs to edge (B, C), ...
        hit = np.all(bary >= need, axis=1)
        if at is None:
            # corner on corner: the parts may lie side by side there (with a face cut into
            # triangles from that corner no side of the middle ones is a rim); where they
            # do not, the points just inside tell
            hit &= bary.max(axis=1) < 1 - RIM
        if not hit.any():
            continue
        if at is not None:
            q = at[r]
            l1, l2 = _weights(q, A, B, C, D)
        z = A[:, 2] + l1 * (B[:, 2] - A[:, 2]) + l2 * (C[:, 2] - A[:, 2])
        gap = (q[:, 2] - z)[hit]
        gap = gap[gap >= -tol]
        if len(gap):
            best = min(best, float(gap.min()))
    return best


PAIRS = 1_000_000  # point-box pairs looked at in one go


def _near(points: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """The pairs (point numbers, box numbers) of the points (n, 2) inside the boxes lo..hi
    (m, 2), in batches: the boxes are sorted into a grid, so that a finely meshed curved
    part is not tried point by point against every triangle."""
    if len(points) == 0 or len(lo) == 0:
        return
    low, high = lo.min(axis=0), hi.max(axis=0)
    # cells about as large as a box, but no more than a box count's worth of them
    cells = np.clip(np.ceil(np.sqrt(len(lo))), 1, 128)
    size = np.maximum(np.median(hi - lo, axis=0), (high - low) / cells)
    size = np.maximum(size, 1e-300)
    n = np.floor((high - low) / size).astype(int) + 1
    first = np.floor((lo - low) / size).astype(int)
    span = np.minimum(np.floor((hi - low) / size).astype(int), n - 1) - first + 1
    count = span[:, 0] * span[:, 1]
    box = np.repeat(np.arange(len(lo)), count)
    k = np.arange(len(box)) - np.repeat(np.cumsum(count) - count, count)
    cell = (first[box, 0] + k // span[box, 1]) * n[1] + first[box, 1] + k % span[box, 1]
    order = np.argsort(cell, kind="stable")
    box, starts = box[order], np.searchsorted(cell[order], np.arange(n[0] * n[1] + 1))
    inside = np.flatnonzero(np.all((points >= low) & (points <= high), axis=1))
    at = np.minimum(np.floor((points[inside] - low) / size).astype(int), n - 1)
    at = at[:, 0] * n[1] + at[:, 1]
    count = starts[at + 1] - starts[at]
    total = np.cumsum(count)
    begin = 0
    while begin < len(inside):
        done = total[begin - 1] if begin else 0
        end = max(int(np.searchsorted(total, done + PAIRS, side="right")), begin + 1)
        some = count[begin:end]
        r = np.repeat(inside[begin:end], some)
        k = np.arange(len(r)) - np.repeat(np.cumsum(some) - some, some)
        t = box[np.repeat(starts[at[begin:end]], some) + k]
        hit = np.all((points[r] >= lo[t]) & (points[r] <= hi[t]), axis=1)
        if hit.any():
            yield r[hit], t[hit]
        begin = end


def _weights(q, a, b, c, det):
    """Barycentric weights of b and c at q, seen from above."""
    l1 = (q[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1])
    l2 = (b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (q[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    return l1 / det, l2 / det


def _frame(u: np.ndarray) -> np.ndarray:
    """Rotation taking the unit vector u to -Z."""
    z = -u
    x = np.cross(z, [1.0, 0.0, 0.0])
    if np.linalg.norm(x) < 0.5:
        x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])


SIDEWAYS = 1e-9  # a face whose normal has no more than this along the movement slides past


def _along(normals: np.ndarray, u: np.ndarray) -> np.ndarray:
    return normals @ u / np.maximum(np.linalg.norm(normals, axis=1), 1e-300)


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
        against = _along(other.normals, u) < -SIDEWAYS
        keep &= against
        facing = _along(moving.normals, u) > SIDEWAYS
        own_tris = moving.triangles[facing]
        ahead = np.all(
            (own_tris.max(axis=1) + reach * np.maximum(u, 0) >= other.lo - tol)
            & (own_tris.min(axis=1) + reach * np.minimum(u, 0) <= other.hi + tol),
            axis=1,
        )
        F = R.T @ np.diag([1.0, 1.0, -1.0])  # their points move up into our faces
        ours, theirs = own_tris[ahead], tris[keep]
        own_rim, their_rim = moving.rim[facing][ahead], other.rim[keep]
        # our corners run into their faces; theirs into ours (going the other way)
        for a, b, rim, turn in ((ours, theirs, their_rim, R.T), (theirs, ours, own_rim, F)):
            corners = np.unique(a.reshape(-1, 3), axis=0)
            best = min(best, _gaps(corners @ turn, b @ turn, rim, tol))
            inside, at = _just_inside(a)
            best = min(best, _gaps(inside @ turn, b @ turn, rim, tol, at @ turn))
        # edges of ours beside a face that looks ahead, of theirs beside one that looks back
        ends = other.edges
        lead = facing[moving.sides].any(axis=1)
        back = against[other.sides].any(axis=1) & np.all(
            (ends.max(axis=1) >= swept_lo) & (ends.min(axis=1) <= swept_hi), axis=1
        )
        best = min(best, _crossings(moving.edges[lead] @ R.T, ends[back] @ R.T, tol))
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
    edges = b.edges @ r.T + t
    every = np.vstack([points, corners]) if len(corners) else points
    lo = every.min(axis=0) if len(every) else b.lo
    hi = every.max(axis=0) if len(every) else b.hi
    return replace(
        b,
        points=points,
        triangles=corners.reshape(-1, 3, 3),
        normals=b.normals @ r.T,
        lo=lo,
        hi=hi,
        edges=edges,
    )


# two slanted directions for the inside test: a ray along a face edge of a part that is
# square to the axes would count one crossing twice; both rays must say "inside"
_RAYS = (np.array([0.2113, 0.3271, -0.9211]), np.array([-0.3412, 0.1543, -0.9272]))


def _inside(points: np.ndarray, other: Body, tol: float) -> np.ndarray:
    """Which points lie inside the closed surface of `other` (more than tol from it)."""
    out = np.ones(len(points), dtype=bool)
    for u in _RAYS:
        R = _frame(u / np.linalg.norm(u))
        q = points @ R.T
        tris = other.triangles @ R.T
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        flat = np.abs(det) > 1e-12 * max(1.0, float(np.abs(det).max(initial=0.0)))
        a, b, c, det = a[flat], b[flat], c[flat], det[flat]
        lo = np.minimum(np.minimum(a, b), c)[:, :2]
        hi = np.maximum(np.maximum(a, b), c)[:, :2]
        crossings = np.zeros(len(q), dtype=int)
        touching = np.zeros(len(q), dtype=bool)
        for r, t in _near(q[:, :2], lo - tol, hi + tol):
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
    """Whether two bodies share volume (touching is fine): a surface point of one lies
    inside the other, or an edge of one runs through the surface of the other (thin bars
    that cross have no corner inside each other)."""
    if np.any(a.lo >= b.hi - tol) or np.any(b.lo >= a.hi - tol):
        return False
    for p, other in ((a.points, b), (b.points, a)):
        near = p[np.all((p > other.lo + tol) & (p < other.hi - tol), axis=1)]
        if len(near) and _inside(near, other, tol).any():
            return True
    return _pierced(a, b, tol) or _pierced(b, a, tol)


def _pierced(a: Body, b: Body, tol: float) -> bool:
    """Whether an edge of `a` goes through the inside of a triangle of `b`, more than tol
    from the edge's ends, the triangle's rim and grazing it."""
    ends, tri, normal = a.edges, b.triangles, b.normals
    ends = ends[np.all((ends.max(1) > b.lo + tol) & (ends.min(1) < b.hi - tol), axis=1)]
    near = np.all((tri.max(1) > a.lo + tol) & (tri.min(1) < a.hi - tol), axis=1)
    size = np.linalg.norm(normal, axis=1)
    near &= size > 0
    tri, normal = tri[near], normal[near] / size[near, None]
    rim = b.rim[near]
    if len(ends) == 0 or len(tri) == 0:
        return False
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    level = np.einsum("ij,ij->i", normal, tri[:, 0])
    chunk = max(1, 1_000_000 // len(tri))
    for start in range(0, len(ends), chunk):
        e = ends[start : start + chunk]
        d0, d1 = e[:, 0] @ normal.T - level, e[:, 1] @ normal.T - level
        through = (np.minimum(d0, d1) < -tol) & (np.maximum(d0, d1) > tol)
        through &= np.all(e.max(axis=1)[:, None] >= lo, axis=2)
        through &= np.all(e.min(axis=1)[:, None] <= hi, axis=2)
        i, j = np.nonzero(through)
        if len(i) == 0:
            continue
        s = d0[i, j] / (d0[i, j] - d1[i, j])
        p = e[i, 0] + s[:, None] * (e[i, 1] - e[i, 0])
        inside = np.ones(len(i), dtype=bool)
        for k in range(3):  # distance from each side; rim[k] is the side facing corner k
            u, v = tri[j, (k + 1) % 3], tri[j, (k + 2) % 3]
            side = np.cross(normal[j], v - u)
            away = np.einsum("ij,ij->i", p - u, side) / np.linalg.norm(side, axis=1)
            inside &= away > np.where(rim[j, k], tol, -1e-9)
        if inside.any():
            return True
    return False
