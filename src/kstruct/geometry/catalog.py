"""Real things to build with: stock of standard sizes (square tube, angle, plate...) and
objects with their usual size and weight (a person, a washing machine, a motor), from
resources/catalog.json.

Every shape stands on z = 0 with its footprint centred on the origin, like the basic solids
(geometry/primitives.py). Stock is drawn with sharp corners: the rounded ones of rolled
sections are left out, which makes it a few per cent lighter and stiffer at most.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files

from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_Transform,
)
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
)
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shape

from kstruct.geometry.primitives import PrimitiveError, make_primitive

# how a length of stock lies: along X, along Y or upright
DIRECTIONS = ("x", "y", "z")


@dataclass(frozen=True)
class Stock:
    """Something cut to length from stock of the same section (or a plate: cut to size)."""

    id: str
    name: str  # Korean (tr_data)
    section: str
    material: str
    sizes: tuple[tuple[str, tuple[float, ...]], ...]  # (shown, section dimensions in mm)
    default: int = 0
    length: float = 1000.0  # mm (sections)
    width: float = 600.0  # mm (plates)
    depth: float = 300.0

    @property
    def flat(self) -> bool:
        return self.section == "plate"


@dataclass(frozen=True)
class Thing:
    """An object that is only a load: its usual weight and size."""

    id: str
    group: str
    name: str  # Korean (tr_data)
    mass: float  # kg
    solids: tuple = field(default=(), hash=False, compare=False)


@cache
def _data() -> dict:
    text = files("kstruct.resources").joinpath("catalog.json").read_text(encoding="utf-8")
    return json.loads(text)


def groups() -> list[tuple[str, str]]:
    """(id, Korean name) of the groups, in order."""
    return [(g["id"], g["name"]) for g in _data()["groups"]]


@cache
def stock() -> dict[str, Stock]:
    out = {}
    for s in _data()["stock"]:
        sizes = tuple((name, tuple(float(v) for v in dims)) for name, dims in s["sizes"])
        out[s["id"]] = Stock(**{**s, "sizes": sizes})
    return out


@cache
def things() -> dict[str, Thing]:
    return {t["id"]: Thing(**{**t, "solids": tuple(t["solids"])}) for t in _data()["things"]}


def find(item_id: str) -> Stock | Thing | None:
    return stock().get(item_id) or things().get(item_id)


# --- stock -----------------------------------------------------------------------------------


def _outline(section: str, d: tuple[float, ...]) -> list[tuple[float, float]]:
    """Corners of an open section, centred on its box."""
    if section == "angle":
        b, h, t = d
        pts = [(0, 0), (b, 0), (b, t), (t, t), (t, h), (0, h)]
    elif section == "channel":
        h, b, tw, tf = d
        pts = [(0, 0), (b, 0), (b, tf), (tw, tf), (tw, h - tf), (b, h - tf), (b, h), (0, h)]
    elif section == "lipped":
        h, b, c, t = d
        pts = [(0, 0), (b, 0), (b, c), (b - t, c), (b - t, t), (t, t), (t, h - t)]
        pts += [(b - t, h - t), (b - t, h - c), (b, h - c), (b, h), (0, h)]
    elif section == "h":
        h, b, tw, tf = d
        a, e = (b - tw) / 2, (b + tw) / 2
        pts = [(0, 0), (b, 0), (b, tf), (e, tf), (e, h - tf), (b, h - tf), (b, h), (0, h)]
        pts += [(0, h - tf), (a, h - tf), (a, tf), (0, tf)]
    else:
        raise PrimitiveError(section)
    x, y = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = (min(x) + max(x)) / 2, (min(y) + max(y)) / 2
    return [(px - cx, py - cy) for px, py in pts]


def _prism(outline: list[tuple[float, float]], length: float, hole=None) -> TopoDS_Shape:
    def wire(points):
        polygon = BRepBuilderAPI_MakePolygon()
        for x, y in points:
            polygon.Add(gp_Pnt(x, y, 0.0))
        polygon.Close()
        return polygon.Wire()

    face = BRepBuilderAPI_MakeFace(wire(outline))
    if hole is not None:
        face.Add(wire(hole[::-1]))
    return BRepPrimAPI_MakePrism(face.Face(), gp_Vec(0.0, 0.0, length)).Shape()


def make_stock(
    item: Stock,
    dims: tuple[float, ...],
    length: float = 0.0,
    direction: str = "x",
    width: float = 0.0,
    depth: float = 0.0,
) -> TopoDS_Shape:
    """The solid of a length of stock lying along X or Y or standing upright (a plate: lying
    flat, or standing across X or Y). Raises PrimitiveError for sizes that make none."""
    if item.flat:
        if min(width, depth, dims[0]) <= 0:
            raise PrimitiveError("size")
        w, d, t = width, depth, dims[0]
        if direction == "x":  # flat on the ground
            box = (w, d, t)
        elif direction == "y":  # upright, its face toward Y
            box = (w, t, d)
        else:  # upright, its face toward X
            box = (t, w, d)
        return make_primitive("box", dict(zip(("width", "depth", "height"), box, strict=True)))
    if length <= 0 or min(dims) <= 0:
        raise PrimitiveError("size")
    s = item.section
    if s == "round":
        shape = make_primitive("cylinder", {"diameter": dims[0], "height": length})
    elif s == "pipe":
        shape = make_primitive("pipe", {"diameter": dims[0], "wall": dims[1], "height": length})
    elif s in ("tube", "bar", "flat"):
        b, h = dims[0], dims[1]
        outer = [(-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2)]
        hole = None
        if s == "tube":
            t = dims[2]
            if 2 * t >= min(b, h):
                raise PrimitiveError("wall")
            hole = [(x - t * (1 if x > 0 else -1), y - t * (1 if y > 0 else -1)) for x, y in outer]
        shape = _prism(outer, length, hole)
    else:
        shape = _prism(_outline(s, dims), length)
    return shape if direction == "z" else _lie(shape, direction)


def _lie(shape: TopoDS_Shape, direction: str) -> TopoDS_Shape:
    """Turn a length of stock from upright to along X (or Y), keeping its height upright,
    and put it back on z = 0 with its middle at the origin."""
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), 1.5707963267948966)  # y -> z
    out = BRepBuilderAPI_Transform(shape, turn, True).Shape()  # now along -Y
    if direction == "x":
        turn = gp_Trsf()
        turn.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 1.5707963267948966)
        out = BRepBuilderAPI_Transform(out, turn, True).Shape()
    return _centred(out)


def _centred(shape: TopoDS_Shape) -> TopoDS_Shape:
    from kstruct.geometry.assembly import bounds

    lo, hi = bounds([shape])
    move = gp_Trsf()
    move.SetTranslation(gp_Vec(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    return BRepBuilderAPI_Transform(shape, move, True).Shape()


# --- things ----------------------------------------------------------------------------------


def _solid(kind: str, v: list[float]) -> TopoDS_Shape:
    if kind == "box":
        return BRepPrimAPI_MakeBox(gp_Pnt(*v[:3]), *v[3:]).Shape()
    if kind == "sphere":
        return BRepPrimAPI_MakeSphere(gp_Pnt(*v[:3]), v[3]).Shape()
    axis = {"cylinder_x": (1, 0, 0), "cylinder_y": (0, 1, 0)}.get(kind, (0, 0, 1))
    at = gp_Ax2(gp_Pnt(*v[:3]), gp_Dir(*axis))
    if kind == "cone":
        return BRepPrimAPI_MakeCone(at, *v[3:]).Shape()
    if kind.startswith("cylinder"):
        return BRepPrimAPI_MakeCylinder(at, *v[3:]).Shape()
    raise PrimitiveError(kind)


@cache
def _thing_shape(item_id: str) -> TopoDS_Shape:
    shape = None
    for solid in things()[item_id].solids:
        ((kind, values),) = solid.items()
        piece = _solid(kind, values)
        shape = piece if shape is None else BRepAlgoAPI_Fuse(shape, piece).Shape()
    unify = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    unify.Build()
    solids = TopExp_Explorer(unify.Shape(), TopAbs_SOLID)
    return TopoDS.Solid(_centred(solids.Current()))


def make_thing(item: Thing) -> TopoDS_Shape:
    """The (single) solid of an object."""
    return _thing_shape(item.id)
