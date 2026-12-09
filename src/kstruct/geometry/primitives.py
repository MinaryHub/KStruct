"""Basic solids the user can put into an assembly without a CAD file: a box, a round bar
(cylinder) and a pipe. Each stands on z = 0 with its footprint centred on the origin, so
placing it is the same as placing an imported part."""

from __future__ import annotations

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.TopoDS import TopoDS_Shape

from kstruct.i18n import N_

# kind -> (name shown, the dimensions it takes: (key, label) in mm)
PRIMITIVES = {
    "box": (
        N_("상자"),
        (("width", N_("가로 (X)")), ("depth", N_("세로 (Y)")), ("height", N_("높이 (Z)"))),
    ),
    "cylinder": (N_("원기둥"), (("diameter", N_("지름")), ("height", N_("높이 (Z)")))),
    "pipe": (
        N_("파이프"),
        (("diameter", N_("바깥 지름")), ("wall", N_("두께")), ("height", N_("높이 (Z)"))),
    ),
}

DEFAULTS = {
    "box": {"width": 100.0, "depth": 100.0, "height": 100.0},
    "cylinder": {"diameter": 50.0, "height": 100.0},
    "pipe": {"diameter": 60.0, "wall": 5.0, "height": 200.0},
}


class PrimitiveError(ValueError):
    pass


def make_primitive(kind: str, dims: dict[str, float]) -> TopoDS_Shape:
    """The solid of a basic shape (mm). Raises PrimitiveError for sizes that make none."""
    if kind not in PRIMITIVES:
        raise PrimitiveError(kind)
    if any(v <= 0 for v in dims.values()):
        raise PrimitiveError("size")
    if kind == "box":
        w, d, h = dims["width"], dims["depth"], dims["height"]
        return BRepPrimAPI_MakeBox(gp_Pnt(-w / 2, -d / 2, 0.0), w, d, h).Shape()
    axis = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    r, h = dims["diameter"] / 2, dims["height"]
    outer = BRepPrimAPI_MakeCylinder(axis, r, h).Shape()
    if kind == "cylinder":
        return outer
    inner_r = r - dims["wall"]
    if inner_r <= 0:
        raise PrimitiveError("wall")
    inner = BRepPrimAPI_MakeCylinder(axis, inner_r, h).Shape()
    cut = BRepAlgoAPI_Cut(outer, inner)
    cut.Build()
    if not cut.IsDone():
        raise PrimitiveError("pipe")
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    found = TopExp_Explorer(cut.Shape(), TopAbs_SOLID)
    if not found.More():
        raise PrimitiveError("pipe")
    return found.Current()  # the solid, not the compound the cut returns
