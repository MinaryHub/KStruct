"""Snapping a part while it is dragged in the 3D view (step 1, assembly).

While the user drags a part by a translation `delta`, `snap` looks for nearby ways to sit
it exactly against the rest of the assembly and nudges `delta` by at most `tol`:

- face to face: a flat face of the part against an opposed flat face of another part
  (their outlines must overlap), so the parts touch flush;
- floor / wall: the part's side toward a support plane onto it (any shape);
- holes and pins: cylindrical faces with parallel axes become coaxial (bolt holes line
  up), the axial position kept;
- flush sides: a flat face in the same plane as a like-facing face of a nearby part
  (fronts or tops in line).

The nudges are taken in that order of preference, each only along directions no earlier
nudge has fixed, so a part can at once rest on a plate, have its holes on the plate's
holes and keep the user's drag along the free directions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane

from kstruct.geometry.assembly import bounds
from kstruct.geometry.face_info import faces_centroid, outward_normal
from kstruct.geometry.tessellate import faces_of

ANGLE = np.deg2rad(3.0)  # normals / axes this close count as parallel
INDEPENDENT = 0.1  # |cos| below which a nudge direction is free of earlier ones

# kinds of snap, and their preference (lower first)
FACE, SUPPORT, AXIS, FLUSH = "face", "support", "axis", "flush"
PRIORITY = {FACE: 0, SUPPORT: 0, AXIS: 0, FLUSH: 1}


@dataclass
class Features:
    """What a part can snap with, in its current position."""

    points: np.ndarray  # (n, 3) centroid of each flat face
    normals: np.ndarray  # (n, 3) outward unit normal
    lo: np.ndarray  # (n, 3) bounding box of each flat face
    hi: np.ndarray
    axes: list = field(default_factory=list)  # (point, unit direction, radius, s_lo, s_hi)
    box: tuple = (np.zeros(3), np.zeros(3))  # the part's bounding box


@dataclass(frozen=True)
class Snap:
    kind: str
    correction: tuple  # the nudge (mm)


def features(shape) -> Features:
    pts, nrm, lo, hi, axes = [], [], [], [], []
    for face in faces_of(shape):
        n = outward_normal(face)
        if n is not None:
            pts.append(faces_centroid([face]))
            nrm.append(n)
            flo, fhi = bounds([face])
            lo.append(flo)
            hi.append(fhi)
            continue
        surf = BRepAdaptor_Surface(face)
        if surf.GetType() == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            point = np.array(cyl.Axis().Location().Coord())
            d = np.array(cyl.Axis().Direction().Coord())
            d /= np.linalg.norm(d)
            flo, fhi = bounds([face])
            corners = np.array(
                [
                    [x, y, z]
                    for x in (flo[0], fhi[0])
                    for y in (flo[1], fhi[1])
                    for z in (flo[2], fhi[2])
                ]
            )
            s = (corners - point) @ d
            axes.append((point, d, float(cyl.Radius()), float(s.min()), float(s.max())))
        elif surf.GetType() == GeomAbs_Plane:  # a plane without an orientation: skip
            continue
    as_array = lambda v: np.array(v, dtype=float).reshape(-1, 3)  # noqa: E731
    return Features(
        as_array(pts), as_array(nrm), as_array(lo), as_array(hi), axes, tuple(bounds([shape]))
    )


def moved(f: Features, d: np.ndarray) -> Features:
    """The features translated by d."""
    return Features(
        f.points + d,
        f.normals,
        f.lo + d,
        f.hi + d,
        [(p + d, a, r, s0, s1) for p, a, r, s0, s1 in f.axes],  # s: along the axis from p
        (f.box[0] + d, f.box[1] + d),
    )


def _overlap(lo1, hi1, lo2, hi2, skip: int) -> bool:
    """Boxes overlap (with some area) along every axis but `skip`."""
    for k in range(3):
        if k == skip:
            continue
        if min(hi1[k], hi2[k]) - max(lo1[k], lo2[k]) <= 1e-9 * max(1.0, abs(hi1[k]) + abs(hi2[k])):
            return False
    return True


def _near(box1, box2, gap: float) -> bool:
    return bool(np.all(box1[0] <= box2[1] + gap) and np.all(box2[0] <= box1[1] + gap))


def candidates(moving: Features, targets: list[Features], planes, delta, tol: float) -> list:
    """Every way to snap within tol: (priority, |nudge|, kind, nudge, directions it fixes)."""
    m = moved(moving, np.asarray(delta, dtype=float))
    cos = np.cos(ANGLE)
    out = []
    size = float(np.max(m.box[1] - m.box[0]))
    for t in targets:
        near_part = _near(m.box, t.box, tol + 0.1 * size)
        if len(m.points) and len(t.points) and _near(m.box, t.box, tol):
            dots = m.normals @ t.normals.T  # (moving, target)
            dist = np.einsum("jk,jk->j", t.points, t.normals)[None, :] - m.points @ t.normals.T
            for i, j in zip(*np.nonzero((dots < -cos) & (np.abs(dist) <= tol)), strict=True):
                n = t.normals[j]
                c = dist[i, j] * n
                if _overlap(m.lo[i] + c, m.hi[i] + c, t.lo[j], t.hi[j], int(np.argmax(np.abs(n)))):
                    out.append((PRIORITY[FACE], abs(dist[i, j]), FACE, c, [n]))
        if len(m.points) and len(t.points) and near_part:
            dots = m.normals @ t.normals.T
            dist = np.einsum("jk,jk->j", t.points, t.normals)[None, :] - m.points @ t.normals.T
            for i, j in zip(*np.nonzero((dots > cos) & (np.abs(dist) <= tol)), strict=True):
                n = t.normals[j]
                out.append((PRIORITY[FLUSH], abs(dist[i, j]), FLUSH, dist[i, j] * n, [n]))
        for p, a, r, s0, s1 in m.axes:
            for q, b, rt, t0, t1 in t.axes:
                if abs(a @ b) < cos or not 0.5 <= r / max(rt, 1e-12) <= 2.0:
                    continue
                v = q - p
                c = v - (v @ b) * b  # sideways only: the axial position stays
                if np.linalg.norm(c) > tol:
                    continue
                # along the axis the two must meet or overlap (a hole above a hole)
                base = (p - q) @ b
                u0, u1 = sorted((base + s0 * (a @ b), base + s1 * (a @ b)))
                if max(u0, t0) - min(u1, t1) > tol + max(r, rt):
                    continue
                e1 = np.cross(b, [1.0, 0.0, 0.0])
                if np.linalg.norm(e1) < 0.5:
                    e1 = np.cross(b, [0.0, 1.0, 0.0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(b, e1)
                out.append((PRIORITY[AXIS], float(np.linalg.norm(c)), AXIS, c, [e1, e2]))
    for point, normal in planes:
        # the part's extreme toward the plane (its bounding box: the planes are square to
        # the axes), so a turned part or a round bar lying down snaps as well as a flat face
        normal = np.asarray(normal, dtype=float)
        k = int(np.argmax(np.abs(normal)))
        near = m.box[0][k] if normal[k] > 0 else m.box[1][k]
        dist = (float(np.asarray(point)[k]) - float(near)) * np.sign(normal[k])
        if abs(dist) <= tol:
            out.append((PRIORITY[SUPPORT], abs(dist), SUPPORT, dist * normal, [normal]))
    out.sort(key=lambda c: (c[0], c[1]))
    return out


def snap(moving: Features, targets: list[Features], planes, delta, tol: float, free=None):
    """(snapped delta, [Snap]) for a part dragged by `delta` (see the module docstring).
    `planes` are the support planes [(point, normal facing the parts)]. `free`: the only
    directions a nudge may take (unit vectors; a part moved along one gizmo axis snaps
    along that axis only), None for any."""
    delta = np.asarray(delta, dtype=float)
    basis = None
    if free is not None:
        basis = np.linalg.qr(np.asarray(free, dtype=float).reshape(-1, 3).T)[0]  # (3, k)
    fixed: list[np.ndarray] = []
    total = np.zeros(3)
    taken = []
    for _, size, kind, c, dirs in candidates(moving, targets, planes, delta, tol):
        if basis is not None and np.linalg.norm(c - basis @ (basis.T @ c)) > 1e-9 * max(1.0, size):
            continue
        if any(abs(float(u @ a)) >= INDEPENDENT for u in dirs for a in fixed):
            continue
        fixed += [np.asarray(u, dtype=float) for u in dirs]
        total += c
        taken.append(Snap(kind, tuple(float(x) for x in c)))
        if len(fixed) >= 3:
            break
    return delta + total, taken


def support_planes(project) -> list[tuple[np.ndarray, np.ndarray]]:
    """The floor and the walls as (point, normal facing the parts)."""
    out = []
    if project.floor is not None:
        out.append((np.array([0.0, 0.0, project.floor.height]), np.array([0.0, 0.0, 1.0])))
    for w in getattr(project, "walls", []):
        point, normal = np.zeros(3), np.zeros(3)
        point[w.axis] = w.position
        normal[w.axis] = 1.0 if w.side >= 0 else -1.0
        out.append((point, normal))
    return out
