"""Putting a part on top of something: what the cursor points at while a part is dragged or
dropped into the 3D view, and where the part comes to rest there.

A part lands on a flat face that looks up (a shelf, a table, the floor). Its underside goes
to that height; when something already stands in the way it goes on top of that instead.
"""

from __future__ import annotations

import numpy as np

from kstruct.geometry.assembly import bounds, move_part, rotation, set_placement, translation
from kstruct.geometry.collide import Body, body, intersects, travel
from kstruct.model import Part, Project

UP = np.cos(np.deg2rad(3.0))  # a face this level counts as one to put things on


def sight(origin, direction, bodies: list[Body]) -> tuple[np.ndarray, np.ndarray, int] | None:
    """The first surface a line of sight meets: (point, outward unit normal, which body)."""
    origin, direction = np.asarray(origin, dtype=float), np.asarray(direction, dtype=float)
    best = None
    for k, b in enumerate(bodies):
        t = b.triangles
        if len(t) == 0:
            continue
        a, u, v = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        p = np.cross(direction, v)
        det = np.einsum("ij,ij->i", u, p)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = origin - a
            x = np.einsum("ij,ij->i", s, p) / det
            q = np.cross(s, u)
            y = (q @ direction) / det
            far = np.einsum("ij,ij->i", v, q) / det
        # seen from outside only
        hit = (b.normals @ direction < 0) & (x >= -1e-9) & (y >= -1e-9) & (x + y <= 1 + 1e-9)
        hit &= far > 0
        if not hit.any():
            continue
        i = int(np.flatnonzero(hit)[np.argmin(far[hit])])
        if best is None or far[i] < best[0]:
            best = (float(far[i]), b.normals[i] / np.linalg.norm(b.normals[i]), k)
    return None if best is None else (origin + best[0] * direction, best[1], best[2])


def land(moving: Body, others: list[Body], base, point, tol: float) -> np.ndarray | None:
    """Movement that puts the part's underside (its point `base`) at `point`; on top of
    what stands there already when it would run into that."""
    delta = np.asarray(point, dtype=float) - np.asarray(base, dtype=float)
    here = moving.moved(delta)
    if not any(intersects(here, b, tol) for b in others):
        return delta
    over = [
        b
        for b in others
        if np.all(b.lo[:2] < here.hi[:2] - tol) and np.all(b.hi[:2] > here.lo[:2] + tol)
    ]
    if not over:
        return None
    lift = max(float(b.hi[2]) for b in over) + 1.0 - float(here.lo[2])
    down = travel(here.moved(np.array([0.0, 0.0, lift])), over, (0.0, 0.0, -1.0), lift + 1.0, tol)
    return delta + np.array([0.0, 0.0, lift - down])


def level_top(shape) -> tuple[float, np.ndarray, np.ndarray] | None:
    """(height, box corners) of the face to put things on: the largest flat one that looks
    up (the plate of a bracket, not the edge of its upright)."""
    from kstruct.geometry.face_info import face_info, outward_normal
    from kstruct.geometry.tessellate import faces_of

    best = None
    for face in faces_of(shape):
        n = outward_normal(face)
        if n is None or n[2] < UP:
            continue
        lo, hi = bounds([face])
        rank = (round(face_info(face).area, 3), float(hi[2]))
        if best is None or rank > best[0]:
            best = (rank, lo, hi)
    return None if best is None else (float(best[2][2]), best[1], best[2])


def place_on(project: Project, part: Part, support: Part) -> bool:
    """Put the part on top of another one, in the middle or on the free spot nearest to it,
    turned by 90° when it only fits that way (what is larger than the face stands over its
    edges). False when there is no level face with room."""
    top = level_top(support.shape)
    if top is None:
        return False
    before = part.placement
    lo, hi = bounds([part.shape])
    size, room = (hi - lo)[:2], (top[2] - top[1])[:2] * (1 + 1e-9)
    ways = [False, True]
    if np.any(size > room) and np.all(size[::-1] <= room):
        ways.reverse()
    for turned in ways:
        set_placement(part, before)
        if turned:
            move_part(part, rotation((0.0, 0.0, 1.0), np.pi / 2, 0.5 * (lo + hi)))
        if _find_spot(project, part, top):
            return True
    set_placement(part, before)
    return False


def _find_spot(project: Project, part: Part, top) -> bool:
    z, lo, hi = top
    moving = body(part.shape)
    others = [body(p.shape) for p in project.parts if p.id != part.id and p.visible]
    size = moving.hi - moving.lo
    base = np.array([*(0.5 * (moving.lo + moving.hi))[:2], moving.lo[2]])
    tol = 1e-6 * max(1.0, float(np.max(size)))
    middle = 0.5 * (lo + hi)
    spots = [middle[:2]]
    # side by side with what is there: steps of a quarter of the part, inside the face
    for k in (0, 1):
        room = 0.5 * (hi[k] - lo[k] - size[k])
        step = 0.25 * size[k]
        if room > 0 and step > 0:
            for d in np.append(np.arange(step, room, step), room):
                for side in (1, -1):
                    spot = middle[:2].copy()
                    spot[k] += side * d
                    spots.append(spot)
    for spot in sorted(spots, key=lambda s: float(np.linalg.norm(s - middle[:2]))):
        delta = np.array([*spot, z]) - base
        here = moving.moved(delta)
        if not any(intersects(here, b, tol) for b in others):
            move_part(part, translation(delta))
            return True
    return False


def place_next_to(project: Project, part: Part, other: Part) -> bool:
    """Put a copy beside the original, on the side where the step is shortest and there is
    room; at the same height."""
    moving = body(part.shape)
    others = [body(p.shape) for p in project.parts if p.id != part.id and p.visible]
    lo, hi = bounds([other.shape])
    size = hi - lo
    gap = 0.25 * float(min(size[0], size[1]))
    tol = 1e-6 * max(1.0, float(np.max(size)))
    for k in np.argsort(size[:2]):
        for side in (1, -1):
            delta = np.zeros(3)
            delta[k] = side * (size[k] + gap)
            here = moving.moved(delta)
            if not any(intersects(here, b, tol) for b in others):
                move_part(part, translation(delta))
                return True
    return False


def is_board(part: Part) -> bool:
    """A flat, level, (nearly) rectangular part: something to put legs under."""
    if part.weight_only:
        return False
    lo, hi = bounds([part.shape])
    size = hi - lo
    if size[2] > 0.25 * min(size[0], size[1]):
        return False
    t = body(part.shape).triangles
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])  # outward, twice the area
    under = (t[:, :, 2] < lo[2] + 1e-6 * max(size)).all(axis=1) & (cross[:, 2] < 0)
    return bool(-0.5 * cross[under, 2].sum() > 0.9 * size[0] * size[1])


def resting_on(project: Project, part_id: int) -> set[int]:
    """The parts that stand on a part, and what stands on those."""
    out: set[int] = set()
    todo = [part_id]
    while todo:
        below = todo.pop()
        top = bounds([project.part(below).shape])[1][2]
        for c in project.connections:
            pair = [c.faces_a[0].part_id, c.faces_b[0].part_id]
            if below not in pair:
                continue
            other = pair[1 - pair.index(below)]
            foot = bounds([project.part(other).shape])[0][2]
            if other not in out and other != part_id and foot > top - 1e-3 * max(1.0, abs(top)):
                out.add(other)
                todo.append(other)
    return out


def put_on_legs(project: Project, board: Part, legs: list[Part]) -> bool:
    """Four upright legs flush with the corners of a board, standing on the floor; the
    board, with what is on it, goes up (or down) onto them. False: no room for them."""
    foot, head = bounds([legs[0].shape])
    width = head - foot
    lo, hi = bounds([board.shape])
    if np.any(2 * width[:2] > (hi - lo)[:2]):
        return False
    level = project.floor.height if project.floor is not None else min(lo[2], 0.0)
    lift = translation([0.0, 0.0, level + width[2] - lo[2]])
    for i in {board.id} | resting_on(project, board.id):
        move_part(project.part(i), lift)
    corners = [(x, y) for x in (0, 1) for y in (0, 1)]
    for leg, (x, y) in zip(legs, corners, strict=True):
        start = bounds([leg.shape])[0]
        end = [
            hi[0] - width[0] if x else lo[0],
            hi[1] - width[1] if y else lo[1],
            level,
        ]
        move_part(leg, translation(np.array(end) - start))
    return True
