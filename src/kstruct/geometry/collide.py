"""Keeping parts from passing through each other while they are moved (step 1).

`travel` says how far a part can move along a direction before it touches another part:
every surface point of one is cast along the movement onto the other's triangles, both
ways round, and every edge of one is met with every edge of the other (two bars that
cross touch with no corner of either near the other). Seen along the movement, a point on
the outline of the other part only grazes it. Where the outlines run along each other (two
boxes with flush sides) every corner is on the other's outline and no edges cross: there a
point just inside the face tells the parts ahead from those alongside.

Round edges are polygons here, inside the true curve by their `sag`. A pin in a hole of the
same size, its polygon turned against the hole's, would not go in: what lies within the sag
of a round outline grazes it too.

`limit` moves a part toward a target one axis at a time, each as far as it is free to go, so
a part pushed against another stops there and slides along it instead of going through.

Parts that already overlap (an imported assembly with interference) are not stopped from
moving apart: only contacts ahead of the surface points count.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeIndexMap
from OCP.GeomAbs import GeomAbs_Line
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from scipy.spatial import cKDTree

from kstruct.geometry.assembly import bounds
from kstruct.geometry.tessellate import faces_of, tessellate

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
    sag: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (k,) of these edges
    # (m, 3) of each triangle's sides (as in rim): the triangle beyond it (-1: none found)
    # and its sag, and (m, 6) the edges with a sag that meet the triangle's corners (or -1)
    beyond: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), int))
    side_sag: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    round: np.ndarray = field(default_factory=lambda: np.zeros((0, 6), int))
    # (m,) how far a curved face stands off its triangle there (square to it; flat: 0)
    bulge: np.ndarray = field(default_factory=lambda: np.zeros(0))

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
    return Body(points, triangles, rim, normals, lo, hi, *_edges(shape, triangles, normals))


def _edges(shape, triangles: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, ...]:
    """Body.sides, edges, sag, beyond, side_sag, round and bulge. In `sides` the same triangle
    twice where no neighbour was found."""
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
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    at = np.concatenate([[0], np.cumsum(count)[:-1]])
    sides = np.stack([owner[order[at]], owner[order[at + (count > 1)]]], axis=1)
    n = normals / np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
    turns = np.einsum("ij,ij->i", n[sides[:, 0]], n[sides[:, 1]]) < 1 - 1e-9
    keep = turns | (count != 2)
    ends = triangles.reshape(-1, 3)[first[unique]]
    out = np.where(keep[:, None], _sag(shape, ends), 0.0)
    sag = np.linalg.norm(out, axis=1)
    # per side of each triangle; (A, B), (B, C), (C, A) are opposite to C, A, B
    beyond, side_sag = np.full(3 * len(triangles), -1), np.zeros(3 * len(triangles))
    other = sides[inverse].sum(axis=1) - owner
    beyond[real] = np.where(count[inverse] == 2, other, -1)
    side_sag[real] = sag[inverse]
    bulge = np.zeros(3 * len(triangles))
    bulge[real] = np.abs(np.einsum("ij,ij->i", out[inverse], n[owner]))
    bulge = bulge.reshape(-1, 3).max(axis=1)
    bulge[bulge < 1e-9 * size] = 0.0
    beyond, side_sag = (v.reshape(-1, 3)[:, [1, 2, 0]] for v in (beyond, side_sag))
    # the round edges at every corner point (two, where a round edge passes)
    number = np.cumsum(keep) - 1
    curved = np.flatnonzero(sag > 0)
    at_node = np.full((len(first), 2), -1)
    for k in curved:
        for n in unique[k]:
            at_node[n, int(at_node[n, 0] >= 0)] = number[k]
    at_node = at_node[node].reshape(-1, 6)
    return sides[keep], ends[keep], sag[keep], beyond, side_sag, at_node, bulge


def _sag(shape: TopoDS_Shape, ends: np.ndarray) -> np.ndarray:
    """(k, 3): from the middle of each edge of the shape's triangles ((k, 2, 3) ends) to the
    shape's own curve there; 0 on straight ones."""
    middles, depths = [], []
    seen = ShapeIndexMap()
    for face in faces_of(shape):
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while triangulation is not None and explorer.More():
            edge = TopoDS.Edge(explorer.Current())
            explorer.Next()
            if seen.Contains(edge) or BRep_Tool.Degenerated_s(edge):
                continue
            seen.Add(edge)
            curve = BRepAdaptor_Curve(edge)
            if curve.GetType() == GeomAbs_Line:
                continue
            polygon = BRep_Tool.PolygonOnTriangulation_s(edge, triangulation, location)
            if polygon is None or not polygon.HasParameters():
                continue
            t = np.array([polygon.Parameter(i) for i in range(1, polygon.NbNodes() + 1)])
            p = np.array([curve.Value(float(v)).Coord() for v in t])
            top = np.array([curve.Value(float(v)).Coord() for v in 0.5 * (t[1:] + t[:-1])])
            middles.append(0.5 * (p[1:] + p[:-1]))
            depths.append(top - middles[-1])
    out = np.zeros((len(ends), 3))
    if middles:
        far, near = cKDTree(np.concatenate(middles)).query(ends.mean(axis=1))
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        found = far < 1e-3 * length
        out[found] = 1.01 * np.concatenate(depths)[near[found]]  # (what just reaches it counts)
    return out


def _crossings(ours: np.ndarray, theirs: np.ndarray, tol: float, our_sag, their_sag) -> float:
    """Smallest distance from our edges down (-Z) to the edges of theirs they cross; inf
    when none do. Edges that run side by side or meet at an end only graze, and so do round
    ones that cross no deeper than their sag."""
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
        sag = our_sag[start + i] + their_sag[j]
        if np.any(sag[hit] > 0):
            across = np.abs(det)  # over an edge's length: how far the other's ends are off it
            to_theirs = np.minimum(np.abs(a), np.abs(1 - a)) * across / np.hypot(t[:, 0], t[:, 1])
            to_ours = np.minimum(np.abs(b), np.abs(1 - b)) * across / np.hypot(r[:, 0], r[:, 1])
            hit &= np.minimum(to_theirs, to_ours) > sag
        gap = (p[:, 2] + a * r[:, 2] - q[j, 2] - b * t[:, 2])[hit]
        gap = gap[gap >= -tol]
        if len(gap):
            best = min(best, float(gap.min()))
    return best


RIM = 1e-6  # a point this close (barycentric) to a face's edge only grazes the face


INWARD = 1e-3  # how far inside its face (share of the triangle) a corner is looked at


def _just_inside(triangles: np.ndarray, sag: np.ndarray) -> tuple[np.ndarray, ...]:
    """((k, 3) points a little inside each triangle at its corners and halfway along its
    sides, (k, 3) those corners and halfway points themselves, (k,) how far the true surface
    may reach beyond them)."""
    halfway = 0.5 * (triangles + np.roll(triangles, -1, axis=1))
    at = np.concatenate([triangles, halfway], axis=1)
    inside = at + INWARD * (triangles.mean(axis=1, keepdims=True) - at)
    sag = np.concatenate([np.zeros_like(sag), sag[:, [2, 0, 1]]], axis=1)
    return inside.reshape(-1, 3), at.reshape(-1, 3), sag.ravel()


def _gaps(points, seen: _Seen, tol: float, at=None, sag=None) -> float:
    """Smallest distance from the points down (-Z) onto the triangles below them; inf when
    none is below. A point that only meets the outline of the surface below (the parts slide
    along each other in contact) does not count; inner triangle edges do. at, sag: measure
    from these places instead, which the points stand for (_just_inside)."""
    triangles, rim = seen.triangles, seen.outline
    if len(points) == 0 or len(triangles) == 0:
        return np.inf
    lo, hi = triangles.reshape(-1, 3).min(axis=0), triangles.reshape(-1, 3).max(axis=0)
    over = np.all((points[:, :2] >= lo[:2] - tol) & (points[:, :2] <= hi[:2] + tol), axis=1)
    over &= points[:, 2] >= lo[2] - tol
    points, at = points[over], None if at is None else at[over]
    sag = np.zeros(len(points)) if sag is None else sag[over]
    if len(points) == 0:
        return np.inf
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    area = np.abs(det)
    flat = area > 1e-12 * max(1.0, float(area.max(initial=0.0)))  # edge-on: nothing to hit
    a, b, c, det, rim, near = a[flat], b[flat], c[flat], det[flat], rim[flat], seen.round[flat]
    bends = bool(np.any(near >= 0))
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
        if bends and hit.any():
            k = np.flatnonzero(hit)
            edge = near[t[k]]
            start, along = seen.ends[edge, 0, :2], seen.ends[edge, 1, :2] - seen.ends[edge, 0, :2]
            off = q[k, None, :2] - start
            s = np.einsum("ijk,ijk->ij", off, along) / np.maximum(
                np.einsum("ijk,ijk->ij", along, along), 1e-300
            )
            off -= np.clip(s, 0.0, 1.0)[:, :, None] * along
            within = np.hypot(off[:, :, 0], off[:, :, 1]) <= seen.sag[edge] + sag[r[k], None]
            hit[k[np.any(within & (edge >= 0), axis=1)]] = False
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


@dataclass
class _Seen:
    """The part of a body's surface that faces the movement, looked at along it (-Z)."""

    triangles: np.ndarray
    outline: np.ndarray  # (m, 3) bool: nothing that faces the movement beyond this side
    side_sag: np.ndarray
    round: np.ndarray  # as in Body, only those on the outline
    ends: np.ndarray
    sag: np.ndarray


def _seen(b: Body, facing: np.ndarray, some: np.ndarray, turn: np.ndarray) -> _Seen:
    """facing: which triangles face the movement, some: the ones of them to look at."""
    outline = (b.beyond < 0) | ~facing[b.beyond]
    lone = (facing[b.sides[:, 0]] != facing[b.sides[:, 1]]) | (b.sides[:, 0] == b.sides[:, 1])
    near = np.where((b.round >= 0) & np.append(lone, False)[b.round], b.round, -1)
    return _Seen(
        b.triangles[some] @ turn,
        outline[some],
        b.side_sag[some],
        near[some],
        b.edges @ turn if len(b.edges) else np.zeros((1, 2, 3)),
        b.sag if len(b.sag) else np.zeros(1),
    )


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
        own_tris = moving.triangles
        ahead = facing & np.all(
            (own_tris.max(axis=1) + reach * np.maximum(u, 0) >= other.lo - tol)
            & (own_tris.min(axis=1) + reach * np.minimum(u, 0) <= other.hi + tol),
            axis=1,
        )
        # our corners run into their faces; theirs into ours (going the other way: up)
        for down in (True, False):
            turn = R.T if down else R.T @ np.diag([1.0, 1.0, -1.0])
            a, b = _seen(moving, facing, ahead, turn), _seen(other, against, keep, turn)
            a, b = (a, b) if down else (b, a)
            best = min(best, _gaps(np.unique(a.triangles.reshape(-1, 3), axis=0), b, tol))
            inside, at, sag = _just_inside(a.triangles, a.side_sag)
            best = min(best, _gaps(inside, b, tol, at, sag))
        # edges of ours beside a face that looks ahead, of theirs beside one that looks back
        ends = other.edges
        lead = facing[moving.sides].any(axis=1)
        back = against[other.sides].any(axis=1) & np.all(
            (ends.max(axis=1) >= swept_lo) & (ends.min(axis=1) <= swept_hi), axis=1
        )
        best = min(
            best,
            _crossings(
                moving.edges[lead] @ R.T, ends[back] @ R.T, tol, moving.sag[lead], other.sag[back]
            ),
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
    that cross have no corner inside each other), or a point just under the surface of one
    lies in both (two equal parts in the same place)."""
    if np.any(a.lo >= b.hi - tol) or np.any(b.lo >= a.hi - tol):
        return False
    for one, other in ((a, b), (b, a)):
        p = one.points
        near = p[np.all((p > other.lo + tol) & (p < other.hi - tol), axis=1)]
        if len(near) == 0:
            continue
        near = near[_inside(near, other, tol)]
        if len(near) and not _within_bulge(near, one, other, tol):
            return True
    return _pierced(a, b, tol) or _pierced(b, a, tol) or _shared(a, b, tol)


def _shared(a: Body, b: Body, tol: float) -> bool:
    """Whether a point under the middle of one of the larger triangles of `a`, deeper than
    round faces are off their triangles, lies inside both."""
    size = np.linalg.norm(a.normals, axis=1)
    some = np.argsort(-size, kind="stable")[:24]
    some = some[size[some] > 0]
    depth = 0.02 * float(np.min(a.hi - a.lo))
    depth += 2.0 * (a.bulge.max(initial=0.0) + b.bulge.max(initial=0.0)) + 10.0 * tol
    p = a.triangles[some].mean(axis=1) - depth * a.normals[some] / size[some, None]
    p = p[np.all((p > b.lo + tol) & (p < b.hi - tol), axis=1)]
    p = p[_inside(p, a, tol)] if len(p) else p
    p = p[_inside(p, b, tol)] if len(p) else p
    return len(p) > 0 and not (_within_bulge(p, a, b, tol) or _within_bulge(p, b, a, tol))


def _within_bulge(points: np.ndarray, one: Body, other: Body, tol: float) -> bool:
    """Whether the points of `one` inside `other` are all there only because round faces are
    made of flat triangles: a pin turned in a hole of its own size."""
    round_ = np.flatnonzero(other.bulge > 0)
    if len(round_) == 0:
        return False
    tri, n = other.triangles[round_], other.normals[round_]
    size2 = np.einsum("ij,ij->i", n, n)
    n = n / np.sqrt(size2)[:, None]
    level = np.einsum("ij,ij->i", n, tri[:, 0])
    deep = other.bulge[round_] + one.bulge.max(initial=0.0) + tol
    chunk = max(1, 1_000_000 // len(tri))
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk]
        i, j = np.nonzero(np.abs(p @ n.T - level) <= deep)
        excused = np.zeros(len(p), dtype=bool)
        over = np.ones(len(i), dtype=bool)
        for k in range(3):  # over the triangle (a little beyond its sides will do)
            u, v = tri[j, k], tri[j, (k + 1) % 3]
            side = np.cross(n[j], v - u)
            away = np.einsum("ij,ij->i", p[i] - u, side) / np.linalg.norm(side, axis=1)
            over &= away >= -deep[j]
        excused[i[over]] = True
        if not excused.all():
            return False
    return True


def _pierced(a: Body, b: Body, tol: float) -> bool:
    """Whether an edge of `a` goes through the inside of a triangle of `b`, more than tol
    from the edge's ends, the triangle's rim and corners and grazing it (on round faces and along round
    rims: more than the flat triangles are off the true curve)."""
    ends, tri, normal = a.edges, b.triangles, b.normals
    ends = ends[np.all((ends.max(1) > b.lo + tol) & (ends.min(1) < b.hi - tol), axis=1)]
    near = np.all((tri.max(1) > a.lo + tol) & (tri.min(1) < a.hi - tol), axis=1)
    size = np.linalg.norm(normal, axis=1)
    near &= size > 0
    tri, normal = tri[near], normal[near] / size[near, None]
    rim = b.rim[near]
    ours = a.bulge.max(initial=0.0)
    deep = tol + np.where(b.bulge[near] > 0, b.bulge[near] + ours, 0.0)
    edge = tol + np.where(b.side_sag[near] > 0, b.side_sag[near] + ours, 0.0)
    round_ = b.round[near].reshape(-1, 3, 2)  # the round edges at the corners
    corner = np.where(round_ >= 0, np.append(b.sag, 0.0)[round_], 0.0).max(axis=2)
    corner = tol + np.where(corner > 0, corner + ours, 0.0)
    if len(ends) == 0 or len(tri) == 0:
        return False
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    level = np.einsum("ij,ij->i", normal, tri[:, 0])
    chunk = max(1, 1_000_000 // len(tri))
    for start in range(0, len(ends), chunk):
        e = ends[start : start + chunk]
        d0, d1 = e[:, 0] @ normal.T - level, e[:, 1] @ normal.T - level
        through = (np.minimum(d0, d1) < -deep) & (np.maximum(d0, d1) > deep)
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
            inside &= away > np.where(rim[j, k], edge[j, k], -1e-9)
            inside &= np.linalg.norm(p - tri[j, k], axis=1) > corner[j, k]
        if inside.any():
            return True
    return False
