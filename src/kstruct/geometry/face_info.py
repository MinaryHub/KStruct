"""Plain-language description of a B-rep face (shown when the user clicks a face)."""

from __future__ import annotations

from dataclasses import dataclass

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
from OCP.GProp import GProp_GProps
from OCP.TopoDS import TopoDS_Face

from kstruct.i18n import N_, tr

_KIND_NAMES = {
    GeomAbs_Plane: N_("평면"),
    GeomAbs_Cylinder: N_("원통면"),
    GeomAbs_Cone: N_("원뿔면"),
    GeomAbs_Sphere: N_("구면"),
}


@dataclass(frozen=True)
class FaceInfo:
    kind: str
    area: float  # mm²
    radius: float | None = None  # mm, for cylinders (e.g. bolt holes)

    def describe(self) -> str:
        text = tr("{kind}, 면적 {area:,.1f} mm²", kind=self.kind, area=self.area)
        if self.radius is not None:
            text += tr(", 지름 {d:,.2f} mm", d=self.radius * 2)
        return text


def face_info(face: TopoDS_Face) -> FaceInfo:
    surface = BRepAdaptor_Surface(face)
    kind = surface.GetType()
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    radius = surface.Cylinder().Radius() if kind == GeomAbs_Cylinder else None
    return FaceInfo(tr(_KIND_NAMES.get(kind, N_("곡면"))), props.Mass(), radius)


def face_at(shape, point: tuple[float, float, float]) -> int:
    """Index (faces_of order) of the face closest to a point; used by scripts and tests."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    from kstruct.geometry.tessellate import faces_of

    vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*point)).Vertex()
    distances = [BRepExtrema_DistShapeShape(vertex, f).Value() for f in faces_of(shape)]
    return min(range(len(distances)), key=distances.__getitem__)


def outward_normal(face: TopoDS_Face) -> tuple[float, float, float] | None:
    """Outward unit normal of a planar face, None for curved faces."""
    from OCP.TopAbs import TopAbs_REVERSED

    surface = BRepAdaptor_Surface(face)
    if surface.GetType() != GeomAbs_Plane:
        return None
    x, y, z = surface.Plane().Axis().Direction().Coord()
    sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    return (sign * x, sign * y, sign * z)


def common_axis(faces: list[TopoDS_Face], tol: float = 1e-3):
    """(point, unit direction) of the axis shared by cylindrical faces, or None when a face
    is not a cylinder or the axes differ (used for torque, bearing and centrifugal loads)."""
    import numpy as np

    axis = None
    for face in faces:
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_Cylinder:
            return None
        ax = surface.Cylinder().Axis()
        point = np.array(ax.Location().Coord())
        direction = np.array(ax.Direction().Coord())
        direction /= np.linalg.norm(direction)
        if axis is None:
            axis = (point, direction)
            continue
        p0, d0 = axis
        if abs(abs(d0 @ direction) - 1) > 1e-6:
            return None
        offset = point - p0
        if np.linalg.norm(offset - (offset @ d0) * d0) > tol * max(1.0, np.linalg.norm(offset)):
            return None
    return axis


def faces_centroid(faces: list[TopoDS_Face]):
    """Area-weighted centroid of faces (numpy array)."""
    import numpy as np

    total, acc = 0.0, np.zeros(3)
    for face in faces:
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = props.Mass()
        acc += area * np.array(props.CentreOfMass().Coord())
        total += area
    return acc / total if total > 0 else acc


SIMILAR_TOLERANCE = 5e-3  # relative difference in radius / area still called "the same"
TANGENT_ANGLE = 0.02  # rad (≈1°): faces meeting smoother than this continue each other


def similar_faces(shape, index: int) -> list[int]:
    """Faces of the same kind and size as face `index` (faces_of order, itself included):
    for a cylinder every cylinder of the same radius (all the bolt holes, both halves of
    a split hole, but not corners rounded with that radius), otherwise faces of the same
    surface type and area (repeated bosses)."""
    from kstruct.geometry.tessellate import faces_of

    faces = faces_of(shape)
    holes = set(hole_faces(shape))

    def key(face):
        surface = BRepAdaptor_Surface(face)
        kind = surface.GetType()
        if kind == GeomAbs_Cylinder:
            return kind, surface.Cylinder().Radius(), None
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        # planes also face the same way: the tops of repeated bosses, not a plate's top
        # and bottom
        normal = outward_normal(face) if kind == GeomAbs_Plane else None
        return kind, props.Mass(), normal

    kind, size, normal = key(faces[index])
    found = []
    for i, face in enumerate(faces):
        if (i in holes) != (index in holes):
            continue
        k, s, n = key(face)
        if k != kind or abs(s - size) > SIMILAR_TOLERANCE * max(abs(size), 1e-9):
            continue
        if normal is not None and (
            n is None or sum(a * b for a, b in zip(n, normal, strict=True)) < 0.999
        ):
            continue
        found.append(i)
    return found


def tangent_faces(shape, index: int) -> list[int]:
    """Face `index` and every face joined to it through smooth (tangent) edges: a fillet
    with the faces it rounds, a hole split into halves, a slot's walls and ends."""
    from OCP.BRepLib import BRepLib
    from OCP.GeomAbs import GeomAbs_C0
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from kstruct.geometry.tessellate import faces_of

    faces = faces_of(shape)
    edges = IndexedEdges()
    edge_faces: dict[int, set[int]] = {}
    for i, face in enumerate(faces):
        explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while explorer.More():
            edge_faces.setdefault(edges.add(explorer.Current()), set()).add(i)
            explorer.Next()
    neighbours: dict[int, set[int]] = {}
    for k, owners in edge_faces.items():
        if len(owners) != 2:
            continue  # a seam (one face) or a non-manifold edge
        a, b = sorted(owners)
        edge = TopoDS.Edge(edges.key(k))
        # ContinuityOfFaces does not store anything in the shape (EncodeRegularity
        # would, and change the brep bytes the saved mesh is keyed on)
        if BRepLib.ContinuityOfFaces_s(edge, faces[a], faces[b], TANGENT_ANGLE) != GeomAbs_C0:
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)
    seen = {index}
    todo = [index]
    while todo:
        for j in neighbours.get(todo.pop(), ()):
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return sorted(seen)


FLAT_LEVEL = 1e-3  # planes within this share of the part's height count as one level


def end_faces(shape, axis: int, side: int) -> list[int]:
    """The flat faces a part ends with along an axis (0-2): with axis 2 and side -1 its
    bottom faces, side +1 its top faces. Faces at the outermost level that look that way
    (several feet of one part count together); [] when nothing flat looks that way."""
    from kstruct.geometry.tessellate import faces_of

    levels: list[tuple[float, int]] = []
    for i, face in enumerate(faces_of(shape)):
        normal = outward_normal(face)
        if normal is None or normal[axis] * side < 0.999:
            continue
        level = float(faces_centroid([face])[axis]) * side
        levels.append((level, i))
    if not levels:
        return []
    outermost = max(level for level, _ in levels)
    span = max(outermost - min(level for level, _ in levels), 1.0)
    return [i for level, i in levels if outermost - level <= FLAT_LEVEL * span]


def hole_faces(shape) -> list[int]:
    """The walls of round holes: cylinders seen from inside that go (nearly) all the way
    round, alone or as the halves CAD programs split them into (not fillets)."""
    import numpy as np
    from OCP.TopAbs import TopAbs_REVERSED

    from kstruct.geometry.tessellate import faces_of

    walls: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []
    for i, face in enumerate(faces_of(shape)):
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_Cylinder or face.Orientation() != TopAbs_REVERSED:
            continue
        cylinder = surface.Cylinder()
        point = np.array(cylinder.Axis().Location().Coord())
        direction = np.array(cylinder.Axis().Direction().Coord())
        angle = abs(surface.LastUParameter() - surface.FirstUParameter())
        walls.append((i, point, direction, cylinder.Radius(), angle))
    out = []
    for i, point, direction, radius, _ in walls:
        around = 0.0
        for _, q, d, r, angle in walls:
            offset = q - point
            apart = np.linalg.norm(offset - (offset @ direction) * direction)
            if abs(r - radius) < 1e-3 * radius and abs(abs(d @ direction) - 1) < 1e-6:
                if apart < 1e-3 * radius:
                    around += angle
        if around > 1.9 * np.pi:
            out.append(i)
    return out


class IndexedEdges:
    """Edges numbered by identity (an edge shared by two faces gets one number)."""

    def __init__(self) -> None:
        from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher

        self._map = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()

    def add(self, edge) -> int:
        return self._map.Add(edge)

    def key(self, k: int):
        return self._map.FindKey(k)
