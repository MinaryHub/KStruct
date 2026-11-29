"""Measuring on the model (3D view 'Measure' tool): the face under the cursor (area,
hole diameter and axis, plane normal) and the distance between two picked points, in
the project's display units."""

from __future__ import annotations

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder
from OCP.TopoDS import TopoDS_Face

from kstruct.geometry.face_info import face_info, outward_normal
from kstruct.i18n import tr
from kstruct.units import fmt, quantity


def axis_of(face: TopoDS_Face) -> tuple[np.ndarray, np.ndarray] | None:
    """(point on the axis, unit direction) of a cylinder or cone, else None."""
    surface = BRepAdaptor_Surface(face)
    kind = surface.GetType()
    if kind == GeomAbs_Cylinder:
        ax = surface.Cylinder().Axis()
    elif kind == GeomAbs_Cone:
        ax = surface.Cone().Axis()
    else:
        return None
    return np.array(ax.Location().Coord()), np.array(ax.Direction().Coord())


def _vector(system: str, v) -> str:
    return "(" + ", ".join(fmt(system, "length", float(x), ",.2f") for x in v) + ")"


def face_text(face: TopoDS_Face, system: str, at=None) -> str:
    """Area, and for a hole/shaft its diameter and axis, for a plane its normal."""
    info = face_info(face)
    area = quantity(system, "length")
    area_unit = f"{area.unit}²"
    text = tr(
        "{kind}, 면적 {area:,.2f} {unit}",
        kind=info.kind,
        area=info.area * area.to_display**2,
        unit=area_unit,
    )
    axis = axis_of(face)
    if info.radius is not None:
        text += tr(", 지름 {d}", d=fmt(system, "length", 2 * info.radius, ",.3f"))
    if axis is not None:
        point, direction = axis
        if at is not None:  # the axis point nearest to where the face was picked
            point = point + direction * float(np.dot(np.asarray(at) - point, direction))
        text += tr(
            ", 축 방향 ({x:.3f}, {y:.3f}, {z:.3f}) · 축 위 점 {p}",
            x=direction[0],
            y=direction[1],
            z=direction[2],
            p=_vector(system, point),
        )
    normal = outward_normal(face)
    if normal is not None:
        text += tr(", 바깥 법선 ({x:.3f}, {y:.3f}, {z:.3f})", x=normal[0], y=normal[1], z=normal[2])
    return text


def distance_text(p, q, system: str) -> str:
    d = np.asarray(q, float) - np.asarray(p, float)
    return tr(
        "거리 {d} (ΔX {dx}, ΔY {dy}, ΔZ {dz})",
        d=fmt(system, "length", float(np.linalg.norm(d)), ",.3f"),
        dx=fmt(system, "length", float(d[0]), "+,.3f"),
        dy=fmt(system, "length", float(d[1]), "+,.3f"),
        dz=fmt(system, "length", float(d[2]), "+,.3f"),
    )
