"""Putting parts together: rigid placement, face mating, dropping onto what is below,
the floor level and bolt holes that line up.

A placement is a rigid movement stored as the rows of a 3x4 matrix [R | t]
(model.IDENTITY_PLACEMENT). Placing a part only changes its shape's location
(TopoDS_Shape.Moved), so the faces keep their order and every FaceRef stays valid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.gp import gp_Trsf
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape

from kstruct.geometry.face_info import faces_centroid, outward_normal
from kstruct.geometry.tessellate import faces_of, tessellate
from kstruct.model import IDENTITY_PLACEMENT, FaceRef, Floor, Part, Project, Wall

# --- placement matrices ------------------------------------------------------------------


def matrix(placement: tuple[float, ...]) -> np.ndarray:
    """4x4 homogeneous matrix of a placement."""
    m = np.eye(4)
    m[:3, :] = np.asarray(placement, dtype=float).reshape(3, 4)
    return m


def placement_of(m: np.ndarray) -> tuple[float, ...]:
    """Placement of a 4x4 matrix; the rotation is made exactly orthonormal again (many
    small turns would otherwise drift away from a rigid movement)."""
    u, _, vt = np.linalg.svd(m[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:  # never a mirror
        u[:, -1] *= -1
        r = u @ vt
    out = np.hstack([r, m[:3, 3:4]])
    out[np.abs(out) < 1e-12] = 0.0
    return tuple(float(x) for x in out.ravel())


def translation(d) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = d
    return m


def rotation(axis, angle: float, center=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Turn by `angle` (rad) about the line through `center` along `axis`."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    r = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    c = np.asarray(center, dtype=float)
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = c - r @ c
    return m


def _align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation (3x3) that turns unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = float(a @ b)
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:  # opposite: half a turn about any axis normal to a
        helper = np.zeros(3)
        helper[int(np.argmin(np.abs(a)))] = 1.0
        return rotation(np.cross(a, helper), np.pi)[:3, :3]
    v = np.cross(a, b)
    return rotation(v, np.arctan2(np.linalg.norm(v), c))[:3, :3]


def _trsf(placement: tuple[float, ...]) -> gp_Trsf:
    t = gp_Trsf()
    t.SetValues(*placement)
    return t


def place(base: TopoDS_Shape, placement: tuple[float, ...]) -> TopoDS_Shape:
    """The base shape moved by the placement (the shape itself when it is the identity)."""
    if tuple(placement) == IDENTITY_PLACEMENT:
        return base
    return base.Moved(TopLoc_Location(_trsf(placement)))


def set_placement(part: Part, placement: tuple[float, ...]) -> None:
    base = part.base_shape
    part.base = base
    part.placement = tuple(placement)
    part.shape = place(base, part.placement)


def move_part(part: Part, m: np.ndarray) -> None:
    """Apply the rigid movement m (4x4, world coordinates) to a part."""
    set_placement(part, placement_of(m @ matrix(part.placement)))


# --- extent ----------------------------------------------------------------------------


def bounds(shapes: list[TopoDS_Shape]) -> tuple[np.ndarray, np.ndarray]:
    """Tight axis-aligned box (min corner, max corner) of the shapes."""
    box = Bnd_Box()
    for shape in shapes:
        BRepBndLib.AddOptimal_s(shape, box, False, False)
    return np.array(box.CornerMin().Coord()), np.array(box.CornerMax().Coord())


def volume(shape: TopoDS_Shape) -> float:
    """Volume of a solid (mm³)."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return abs(float(props.Mass()))


def lowest_point(project: Project) -> float:
    """Z of the lowest point of the visible parts (where a floor would touch them)."""
    parts = project.visible_parts() or project.parts
    return float(bounds([p.shape for p in parts])[0][2])


def default_floor(project: Project) -> Floor:
    """A floor right under the parts."""
    return Floor(height=lowest_point(project))


def place_beside(project: Project, part: Part) -> None:
    """Put a newly added part next to the others (+X, with a gap) standing on the floor
    (or at the height of the others' lowest point), so it can be seen and then mated."""
    others = [p for p in project.parts if p.id != part.id and p.visible]
    if not others:
        return
    lo, hi = bounds([p.shape for p in others])
    plo, phi = bounds([part.shape])
    gap = 0.2 * max(float(np.max(hi - lo)), float(np.max(phi - plo)))
    floor = project.floor.height if project.floor is not None else lo[2]
    centre_y = 0.5 * (lo[1] + hi[1]) - 0.5 * (plo[1] + phi[1])
    move_part(part, translation([hi[0] + gap - plo[0], centre_y, floor - plo[2]]))


# --- mating ----------------------------------------------------------------------------


class MateError(Exception):
    pass


@dataclass
class _Surface:
    kind: str  # "plane" / "cylinder"
    point: np.ndarray  # plane: face centroid; cylinder: a point on the axis
    direction: np.ndarray  # plane: outward normal; cylinder: axis direction
    radius: float = 0.0


def _surface(project: Project, ref: FaceRef) -> _Surface:
    face = faces_of(project.part(ref.part_id).shape)[ref.face_index]
    surf = BRepAdaptor_Surface(face)
    if surf.GetType() == GeomAbs_Plane:
        return _Surface("plane", faces_centroid([face]), np.array(outward_normal(face)))
    if surf.GetType() == GeomAbs_Cylinder:
        cyl = surf.Cylinder()
        ax = cyl.Axis()
        # a point on the axis level with the face's middle, so the axial position is known
        point = np.array(ax.Location().Coord())
        direction = np.array(ax.Direction().Coord())
        middle = faces_centroid([face])
        point = point + ((middle - point) @ direction) * direction
        return _Surface("cylinder", point, direction, cyl.Radius())
    raise MateError("surface")


def mate(project: Project, moving: FaceRef, target: FaceRef) -> np.ndarray:
    """Rigid movement (4x4) of `moving`'s part that puts its face against `target`:

    - two flat faces: turned face to face (normals opposite) and pushed flush. The part
      only slides along the target face when its face is not over the target face yet
      (then the face centres are brought together); a part already over it keeps its
      position in the plane, so holes lined up earlier stay lined up.
    - two cylinders (holes, pins): turned parallel and moved sideways onto a common axis;
      the position along the axis does not change, so a flush contact made before stays.
    """
    if moving.part_id == target.part_id:
        raise MateError("same part")
    a, b = _surface(project, moving), _surface(project, target)
    if a.kind != b.kind:
        raise MateError("kinds")
    if a.kind == "plane":
        r = _align(a.direction, -b.direction)
        p = a.point  # turning about this point leaves it where it is
        n = b.direction
        shift = -((p - b.point) @ n) * n  # onto the target plane
        face = faces_of(project.part(target.part_id).shape)[target.face_index]
        lo, hi = bounds([face])
        reach = 1e-6 * max(1.0, float(np.max(hi - lo)))
        q = p + shift
        if np.any(q < lo - reach) or np.any(q > hi + reach):  # not over the face: centre it
            inplane = b.point - q
            shift = shift + inplane - (inplane @ n) * n
    else:
        sign = 1.0 if a.direction @ b.direction >= 0 else -1.0
        r = _align(a.direction, sign * b.direction)
        p = a.point
        d = b.direction / np.linalg.norm(b.direction)
        offset = b.point - p
        shift = offset - (offset @ d) * d  # sideways only
    # turn about the moving face's own point, then shift
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = a.point - r @ a.point + shift
    return m


# --- dropping --------------------------------------------------------------------------


def _surface_triangles(shape: TopoDS_Shape) -> tuple[np.ndarray, np.ndarray]:
    mesh = tessellate(shape, 2e-3)
    if mesh.n_cells == 0:
        return np.zeros((0, 3)), np.zeros((0, 3, 3))
    points = np.asarray(mesh.points, dtype=float)
    return points, points[mesh.faces.reshape(-1, 4)[:, 1:]]


def _height_gaps(points: np.ndarray, triangles: np.ndarray, down: bool, tol: float) -> float:
    """Smallest vertical distance from the points to triangles below them (down=True) or
    above them (down=False); inf when no triangle lies under / over any point."""
    if len(points) == 0 or len(triangles) == 0:
        return np.inf
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    tri_lo = triangles[:, :, :2].min(axis=1) - tol
    tri_hi = triangles[:, :, :2].max(axis=1) + tol
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    flat = np.abs(det) > 1e-14  # triangles standing upright have no height to land on
    a, b, c, det = a[flat], b[flat], c[flat], det[flat]
    tri_lo, tri_hi = tri_lo[flat], tri_hi[flat]
    best = np.inf
    chunk = max(1, 2_000_000 // max(len(a), 1))
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk, None, :]  # (R, 1, 3)
        inside_box = np.all((p[:, :, :2] >= tri_lo) & (p[:, :, :2] <= tri_hi), axis=2)
        if not inside_box.any():
            continue
        r, t = np.nonzero(inside_box)
        q = points[start + r]
        A, B, C, D = a[t], b[t], c[t], det[t]
        l1 = (
            (q[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (q[:, 1] - A[:, 1])
        ) / D
        l2 = (
            (B[:, 0] - A[:, 0]) * (q[:, 1] - A[:, 1]) - (q[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])
        ) / D
        e = 1e-9
        hit = (l1 >= -e) & (l2 >= -e) & (l1 + l2 <= 1 + e)
        if not hit.any():
            continue
        z = A[:, 2] + l1 * (B[:, 2] - A[:, 2]) + l2 * (C[:, 2] - A[:, 2])
        gap = (q[:, 2] - z) if down else (z - q[:, 2])
        gap = gap[hit & ((q[:, 2] - z if down else z - q[:, 2]) >= -tol)]
        if len(gap):
            best = min(best, float(gap.min()))
    return best


def drop_distance(project: Project, part_id: int) -> float | None:
    """How far the part can move straight down (−Z) before it rests on another visible
    part or on the floor; None when nothing is under it."""
    part = project.part(part_id)
    points, triangles = _surface_triangles(part.shape)
    lo, hi = bounds([part.shape])
    tol = 1e-6 * max(1.0, float(np.max(hi - lo)))
    best = np.inf
    if project.floor is not None:
        best = max(float(lo[2]) - project.floor.height, 0.0)
    for other in project.parts:
        if other.id == part_id or not other.visible:
            continue
        olo, ohi = bounds([other.shape])
        if np.any(olo[:2] > hi[:2] + tol) or np.any(ohi[:2] < lo[:2] - tol) or olo[2] > hi[2]:
            continue  # not under this part at all
        o_points, o_triangles = _surface_triangles(other.shape)
        best = min(
            best,
            _height_gaps(points, o_triangles, True, tol),  # our corners onto their faces
            _height_gaps(o_points, triangles, False, tol),  # their corners into our faces
        )
    if not np.isfinite(best):
        return None
    return max(best, 0.0)


# --- bolt holes that line up -----------------------------------------------------------


@dataclass(frozen=True)
class HolePair:
    hole_a: FaceRef
    hole_b: FaceRef
    diameter: float  # the smaller of the two holes (mm)


def _holes(project: Project, part: Part):
    """(face index, axis point, unit direction, radius, axial extent) of each hole face
    (concave cylinder) of a part; faces of one hole split in halves give one entry."""
    out = []
    for i, face in enumerate(faces_of(part.shape)):
        surf = BRepAdaptor_Surface(face)
        if surf.GetType() != GeomAbs_Cylinder:
            continue
        cyl = surf.Cylinder()
        ax = cyl.Axis()
        point = np.array(ax.Location().Coord())
        d = np.array(ax.Direction().Coord())
        d /= np.linalg.norm(d)
        if not _concave(face, point, d):  # a pin or boss, not a hole
            continue
        s = _extent(face, point, d)
        out.append((i, point, d, cyl.Radius(), (float(s.min()), float(s.max()))))
    merged = []
    for h in out:
        if any(
            abs(h[3] - m[3]) < 1e-6 * max(1.0, h[3])
            and _coaxial(h[1], h[2], m[1], m[2], 1e-4 * max(1.0, h[3]))
            for m in merged
        ):
            continue
        merged.append(h)
    return merged


def _extent(face, point: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Positions along the axis (point, d) of the corners of the face's bounding box."""
    lo, hi = bounds([face])
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    return (corners - point) @ d


def _concave(face, point: np.ndarray, d: np.ndarray) -> bool:
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.gp import gp_Pnt, gp_Vec

    props = BRepGProp_Face(face)
    u0, u1, v0, v1 = props.Bounds()
    p, n = gp_Pnt(), gp_Vec()
    props.Normal(0.5 * (u0 + u1), 0.5 * (v0 + v1), p, n)
    x = np.array(p.Coord())
    normal = np.array([n.X(), n.Y(), n.Z()])
    radial = x - point - ((x - point) @ d) * d
    return float(normal @ radial) < 0  # outward normal points at the axis: a hole


def _coaxial(p1, d1, p2, d2, tol: float) -> bool:
    if abs(abs(float(d1 @ d2)) - 1) > 1e-6:
        return False
    off = p2 - p1
    return float(np.linalg.norm(off - (off @ d1) * d1)) <= tol


def aligned_holes(project: Project) -> list[HolePair]:
    """Holes in two different visible parts that share an axis and meet end to end (or
    overlap) along it: places where a bolt would go through both parts. Pairs already
    bolted are left out."""
    bolted = {frozenset((b.hole_a, b.hole_b)) for b in project.bolts}
    bolted_faces = {r for b in project.bolts for r in (b.hole_a, b.hole_b)}
    parts = project.visible_parts()
    holes = {p.id: _holes(project, p) for p in parts}
    lo, hi = bounds([p.shape for p in parts]) if parts else (np.zeros(3), np.ones(3))
    tol = 1e-4 * float(np.max(hi - lo))
    pairs = []
    for i, pa in enumerate(parts):
        for pb in parts[i + 1 :]:
            for fa, a_pt, a_d, a_r, a_ext in holes[pa.id]:
                for fb, b_pt, b_d, b_r, _ in holes[pb.id]:
                    if not _coaxial(a_pt, a_d, b_pt, b_d, max(tol, 0.05 * min(a_r, b_r))):
                        continue
                    # extents along a's axis must touch or overlap
                    s = _extent(faces_of(pb.shape)[fb], a_pt, a_d)
                    if s.min() > a_ext[1] + 10 * tol or s.max() < a_ext[0] - 10 * tol:
                        continue
                    ra, rb = FaceRef(pa.id, fa), FaceRef(pb.id, fb)
                    if frozenset((ra, rb)) in bolted or ra in bolted_faces or rb in bolted_faces:
                        continue
                    pairs.append(HolePair(ra, rb, 2 * min(a_r, b_r)))
    return pairs


def floor_supports(project: Project) -> bool:
    """True when a floor is on and a visible part rests on it (its lowest point is at the
    floor's height)."""
    parts = project.visible_parts()
    if project.floor is None or not parts:
        return False
    lo, hi = bounds([p.shape for p in parts])
    tol = 1e-4 * max(1.0, float(np.max(hi - lo)))
    return abs(float(lo[2]) - project.floor.height) <= tol


def support_faces(project: Project) -> list[tuple[FaceRef, bool]]:
    """The flat faces of the visible parts that lie on the floor or against a wall (face,
    True when it is an attached wall), for showing what the parts rest on."""
    planes = []
    if project.floor is not None:
        planes.append((2, project.floor.height, 1.0, False))
    planes += [
        (w.axis, w.position, 1.0 if w.side >= 0 else -1.0, w.attached) for w in project.walls
    ]
    parts = project.visible_parts()
    if not planes or not parts:
        return []
    lo, hi = bounds([p.shape for p in parts])
    tol = 1e-4 * max(1.0, float(np.max(hi - lo)))
    cos = np.cos(np.deg2rad(3.0))
    out = []
    for part in parts:
        plo, phi = bounds([part.shape])
        near = [
            (k, level, sign, attached)
            for k, level, sign, attached in planes
            if abs(float(plo[k] if sign > 0 else phi[k]) - level) <= tol
        ]
        if not near:
            continue
        for i, face in enumerate(faces_of(part.shape)):
            n = outward_normal(face)
            if n is None:
                continue
            for k, level, sign, attached in near:
                if n[k] * sign > -cos:
                    continue  # not facing the plane
                flo, fhi = bounds([face])
                if abs(flo[k] - level) <= tol and abs(fhi[k] - level) <= tol:
                    out.append((FaceRef(part.id, i), attached))
                    break
    return out


def default_wall(project: Project, axis: int, side: int, attached: bool = False) -> Wall:
    """An upright wall right against the visible parts: side +1 puts it at their lowest
    X (or Y) facing +X (+Y), side -1 at their highest facing -X (-Y)."""
    parts = project.visible_parts() or project.parts
    lo, hi = bounds([p.shape for p in parts])
    position = float(lo[axis] if side > 0 else hi[axis])
    return Wall(axis=axis, position=position, side=1 if side > 0 else -1, attached=attached)


def wall_touches(project: Project, wall: Wall) -> bool:
    """True when a visible part reaches the wall's plane."""
    parts = project.visible_parts()
    if not parts:
        return False
    lo, hi = bounds([p.shape for p in parts])
    tol = 1e-4 * max(1.0, float(np.max(hi - lo)))
    near = lo[wall.axis] if wall.side > 0 else hi[wall.axis]
    return abs(float(near) - wall.position) <= tol


def planes_support(project: Project) -> bool:
    """True when the floor or a wall holds a visible part (it reaches the plane)."""
    return floor_supports(project) or any(wall_touches(project, w) for w in project.walls)


def keep_connection_kinds(old: list, new: list) -> list:
    """Connections found again after parts moved keep the kind and friction the user gave
    them, where they join the same faces as before."""
    chosen = {(frozenset(c.faces_a), frozenset(c.faces_b)): c for c in old} | {
        (frozenset(c.faces_b), frozenset(c.faces_a)): c for c in old
    }
    for c in new:
        before = chosen.get((frozenset(c.faces_a), frozenset(c.faces_b)))
        if before is not None:
            c.kind, c.friction = before.kind, before.friction
    return new
