"""Detect faces of different parts that touch (candidates for bonded connections)."""

from __future__ import annotations

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_REVERSED

from kstruct.geometry.face_info import face_info
from kstruct.geometry.tessellate import bounding_diagonal, faces_of
from kstruct.model import Connection, ConnectionKind, FaceRef, Project


def _bbox(shape, gap: float) -> Bnd_Box:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    box.Enlarge(gap)
    return box


def _coincident(fa, fb, tol: float) -> bool:
    sa, sb = BRepAdaptor_Surface(fa), BRepAdaptor_Surface(fb)
    ka, kb = sa.GetType(), sb.GetType()
    if ka != kb:
        return False
    if ka == GeomAbs_Plane:
        pa, pb = sa.Plane(), sb.Plane()
        na = np.array(pa.Axis().Direction().Coord())
        nb = np.array(pb.Axis().Direction().Coord())
        # outward normals of mating faces point at each other
        if fa.Orientation() == TopAbs_REVERSED:
            na = -na
        if fb.Orientation() == TopAbs_REVERSED:
            nb = -nb
        if na @ nb > -1 + 1e-6:
            return False
        offset = np.array(pb.Location().Coord()) - np.array(pa.Location().Coord())
        return abs(offset @ na) < tol
    if ka == GeomAbs_Cylinder:
        ca, cb = sa.Cylinder(), sb.Cylinder()
        if abs(ca.Radius() - cb.Radius()) > tol:
            return False
        da = np.array(ca.Axis().Direction().Coord())
        db = np.array(cb.Axis().Direction().Coord())
        if abs(abs(da @ db) - 1) > 1e-6:
            return False
        rel = np.array(cb.Location().Coord()) - np.array(ca.Location().Coord())
        return np.linalg.norm(rel - (rel @ da) * da) < tol
    return False


def _overlap_area(fa, fb, tol: float) -> float:
    """Area the two faces share. The boolean works within `tol` (fuzzy value): an exact
    one found nothing for faces a micrometre apart, although every other check here
    accepts gaps up to the tolerance."""
    from OCP.collections import List_TopoDS_Shape

    common = BRepAlgoAPI_Common()
    args, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
    args.Append(fa)
    tools.Append(fb)
    common.SetArguments(args)
    common.SetTools(tools)
    common.SetFuzzyValue(tol)
    common.Build()
    if not common.IsDone():
        return 0.0
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(common.Shape(), props)
    return props.Mass()


def find_touching_faces(
    project: Project, tol: float | None = None, only: set[int] | None = None
) -> list[Connection]:
    """Bonded connections for every pair of coincident planar or cylindrical faces of
    different parts. The smaller face is tied onto the larger one. `only`: just the pairs
    with one of these parts in them (the ones that moved)."""
    if len(project.parts) < 2:
        return []
    diag = max(bounding_diagonal(p.shape) for p in project.parts)
    tol = tol if tol is not None else 1e-4 * diag
    faces = {p.id: faces_of(p.shape) for p in project.parts}
    # (n, 2, 3) corner pairs per part: thousands of small faces (a mesh file) are compared
    # as arrays, only the few whose boxes meet go on to the exact tests
    boxes = {pid: np.array([_corners(_bbox(f, tol)) for f in fs]) for pid, fs in faces.items()}

    connections = []
    parts = project.parts
    for i, pa in enumerate(parts):
        for pb in parts[i + 1 :]:
            if only is not None and not {pa.id, pb.id} & only:
                continue
            for ia, ib in _meeting_boxes(boxes[pa.id], boxes[pb.id]):
                fa, fb = faces[pa.id][ia], faces[pb.id][ib]
                if not _coincident(fa, fb, tol):
                    continue
                dist = BRepExtrema_DistShapeShape(fa, fb)
                if not dist.IsDone() or dist.Value() > tol:
                    continue
                area_a, area_b = face_info(fa).area, face_info(fb).area
                if _overlap_area(fa, fb, tol) < 1e-3 * min(area_a, area_b):
                    continue  # only an edge or corner touches
                a, b = FaceRef(pa.id, ia), FaceRef(pb.id, ib)
                if area_a < area_b:
                    a, b = b, a
                connections.append(Connection(ConnectionKind.BONDED, [a], [b]))
    return connections


def _corners(box: Bnd_Box) -> tuple:
    return box.CornerMin().Coord(), box.CornerMax().Coord()


def _meeting_boxes(a: np.ndarray, b: np.ndarray):
    """Index pairs of the boxes of a and b (each (n, 2, 3)) that meet, in order."""
    if len(a) == 0 or len(b) == 0:
        return
    alo, ahi, blo, bhi = a[:, 0].min(0), a[:, 1].max(0), b[:, 0].min(0), b[:, 1].max(0)
    if np.any(alo > bhi) or np.any(blo > ahi):
        return
    near_a = np.flatnonzero(np.all((a[:, 0] <= bhi) & (a[:, 1] >= blo), axis=1))
    near_b = np.flatnonzero(np.all((b[:, 0] <= ahi) & (b[:, 1] >= alo), axis=1))
    for ia in near_a:
        meets = np.all((b[near_b, 0] <= a[ia, 1]) & (b[near_b, 1] >= a[ia, 0]), axis=1)
        for ib in near_b[meets]:
            yield int(ia), int(ib)
