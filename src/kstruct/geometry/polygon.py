"""Triangulation of the polygons mesh files store (OBJ and FBX allow any planar polygon)."""

from __future__ import annotations

import numpy as np

STRAIGHT = 1e-6  # sine of the bend below which a polygon's point lies on a straight side


def _normal(points: np.ndarray) -> np.ndarray:
    """Newell's normal: right for concave polygons too (length = 2 x area)."""
    return np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)


def triangulate(points: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles (indices into the polygon's own (n, 3) points, same winding). A fan for a
    convex polygon; otherwise ears are clipped, because a fan from a corner of an
    L-shaped face also covers the area outside it."""
    n = len(points)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    normal = _normal(points - points[0])
    size = np.linalg.norm(normal)
    if size == 0:
        return [(0, k, k + 1) for k in range(1, n - 1)]
    normal = normal / size
    # in-plane coordinates, counter-clockwise
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(axis, normal)
    u /= np.linalg.norm(u)
    p = np.c_[points @ u, points @ np.cross(normal, u)]

    def turn(a, b, c) -> float:
        return (p[b, 0] - p[a, 0]) * (p[c, 1] - p[a, 1]) - (p[b, 1] - p[a, 1]) * (p[c, 0] - p[a, 0])

    eps = 1e-12 * size
    if all(turn(i - 1, i, (i + 1) % n) >= -eps for i in range(n)):
        # A fan from a corner whose two neighbours are real corners too: a point in the
        # middle of a straight side (the edge of the face beside it ends there) would give
        # a triangle without area, and dropping that leaves a hole.
        side = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        real = [turn(i - 1, i, (i + 1) % n) > STRAIGHT * side[i - 1] * side[i] for i in range(n)]
        start = next((i for i in range(n) if real[i - 1] and real[(i + 1) % n]), None)
        if start is not None:
            return [((start, (start + k) % n, (start + k + 1) % n)) for k in range(1, n - 1)]
    left = list(range(n))
    out = []
    while len(left) > 3:
        best = None
        for i in range(len(left)):
            a, b, c = left[i - 1], left[i], left[(i + 1) % len(left)]
            area = turn(a, b, c)
            if area <= eps:
                continue
            inside = any(
                turn(a, b, q) >= -eps and turn(b, c, q) >= -eps and turn(c, a, q) >= -eps
                for q in left
                if q not in (a, b, c) and not any((p[q] == p[r]).all() for r in (a, b, c))
            )
            if inside:
                continue
            # the ear with the best shape: slivers make bad faces
            longest = max(np.sum((p[x] - p[y]) ** 2) for x, y in ((a, b), (b, c), (c, a)))
            if best is None or area / longest > best[0]:
                best = (area / longest, i)
        if best is None:  # collinear leftovers or a self-crossing outline
            i = next(
                (
                    i
                    for i in range(len(left))
                    if abs(turn(left[i - 1], left[i], left[(i + 1) % len(left)])) <= eps
                ),
                0,
            )
        else:
            i = best[1]
        out.append((left[i - 1], left[i], left[(i + 1) % len(left)]))
        del left[i]
    out.append(tuple(left))
    return out
