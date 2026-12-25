"""STEP / IGES import via OpenCASCADE.

Every solid found in the file becomes a separate Part, so multi-body files and
assemblies exported as STEP load as several parts.
"""

from __future__ import annotations

from pathlib import Path

from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.BRepLib import BRepLib
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHAPE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shape

from kstruct.i18n import tr
from kstruct.model import Part, Project

STEP_SUFFIXES = {".step", ".stp"}
IGES_SUFFIXES = {".iges", ".igs"}
# mm, how far apart the edges of touching surfaces may be: the first that closes them all
SEWING_TOLERANCES = (1e-3, 1e-2, 5e-2)


class GeometryImportError(Exception):
    pass


def _read_shape(path: Path) -> TopoDS_Shape:
    suffix = path.suffix.lower()
    if suffix in STEP_SUFFIXES:
        reader = STEPControl_Reader()
    elif suffix in IGES_SUFFIXES:
        reader = IGESControl_Reader()
    else:
        raise GeometryImportError(tr("지원하지 않는 파일 형식입니다: {suffix}", suffix=suffix))

    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise GeometryImportError(tr("파일을 읽을 수 없습니다: {name}", name=path.name))
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise GeometryImportError(tr("파일에 형상이 없습니다: {name}", name=path.name))
    return shape


def _decode_name(text: str) -> str:
    """STEP stores names as bytes, read here as one code point per byte (see
    `read_named_solids`): UTF-8 by the standard (some exporters encode it twice), the
    Korean code page from older CAD, else Latin."""
    for _ in range(3):
        if text.isascii() or any(ord(c) > 255 for c in text):
            return text
        raw = text.encode("latin-1")
        try:
            text = raw.decode("utf-8")
            continue
        except UnicodeError:
            pass
        try:
            korean = raw.decode("cp949")
        except UnicodeError:
            return text
        # "Größe" is valid there too, but not as Hangul
        hangul = all(c.isascii() or 0xAC00 <= ord(c) <= 0xD7A3 for c in korean)
        return korean if hangul else text
    return text


_PLACEHOLDER_NAMES = ("open cascade step translator", "unnamed", "none", "nauo", "=>[")


def _label_name(label) -> str:
    from OCP.TDataStd import TDataStd_Name

    name = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), name):
        text = _decode_name(name.Get().ToExtString()).strip()
        # exporters that were given no name write their own: not a part name
        if text.lower().startswith(_PLACEHOLDER_NAMES):
            return ""
        return text
    return ""


def read_named_solids(path: Path) -> tuple[list[tuple[str, TopoDS_Shape]], list[str]]:
    """Solids of a STEP file with the names CAD systems write (XCAF), assemblies flattened
    with their placements (none when the file carries no product structure), and the names
    of the bodies with open surfaces, which are left out."""
    from OCP.collections import Sequence_TDF_Label
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    # names byte for byte: read as UTF-8, Korean names in the old code page were lost
    # before they reached _decode_name
    Interface_Static.SetCVal_s("read.step.codepage", "iso8859-1")
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        return [], []
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    out: list[tuple[str, TopoDS_Shape]] = []
    open_surfaces: list[str] = []

    def visit(label, location: TopLoc_Location, inherited: str) -> None:
        name = _label_name(label) or inherited
        if tool.IsReference_s(label):
            referred = tool.GetReferredShape_s(label)
            visit(referred, location.Multiplied(tool.GetLocation_s(label)), name)
            return
        if tool.IsAssembly_s(label):
            components = Sequence_TDF_Label()
            tool.GetComponents_s(label, components)
            for i in range(1, components.Length() + 1):
                visit(components.Value(i), location, "")
            return
        shape = tool.GetShape_s(label).Moved(location)
        solids, surfaces = _bodies(shape)
        if surfaces:
            open_surfaces.append(name)
        for k, solid in enumerate(solids):
            out.append((name if len(solids) == 1 else f"{name} - {k + 1}", solid))

    roots = Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        visit(roots.Value(i), TopLoc_Location(), "")
    return out, open_surfaces


def _collect(shape: TopoDS_Shape, kind, avoid) -> list[TopoDS_Shape]:
    explorer = TopExp_Explorer(shape, kind, avoid)
    out = []
    while explorer.More():
        out.append(explorer.Current())
        explorer.Next()
    return out


def _bodies(shape: TopoDS_Shape) -> tuple[list[TopoDS_Shape], int]:
    """(solids, number of open surfaces left over) of an imported shape. Surfaces that
    enclose a volume (IGES files and some STEP exports hold nothing else) are solids whose
    file does not say so; open ones cannot be analysed."""
    solids = _collect(shape, TopAbs_SOLID, TopAbs_SHAPE)
    loose = _collect(shape, TopAbs_SHELL, TopAbs_SOLID) + _collect(shape, TopAbs_FACE, TopAbs_SHELL)
    best: tuple[list[TopoDS_Shape], int] = ([], len(loose))
    for tolerance in SEWING_TOLERANCES if loose else ():
        sewn, left = _sew(loose, tolerance)
        if left < best[1] or (left == best[1] and len(sewn) > len(best[0])):
            best = (sewn, left)
        if left == 0:
            break
    return solids + best[0], best[1]


def _sew(surfaces: list[TopoDS_Shape], tolerance: float) -> tuple[list[TopoDS_Shape], int]:
    """(solids the surfaces close up to, number of open ones left)."""
    sewing = BRepBuilderAPI_Sewing(tolerance)
    for s in surfaces:
        sewing.Add(s)
    sewing.Perform()
    sewn = sewing.SewedShape()
    if sewn.IsNull():
        return [], len(surfaces)
    solids, left = [], len(_collect(sewn, TopAbs_FACE, TopAbs_SHELL))
    for shell in _collect(sewn, TopAbs_SHELL, TopAbs_SOLID):
        if not BRep_Tool.IsClosed_s(shell):
            left += 1
            continue
        solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(shell)).Solid()
        BRepLib.OrientClosedSolid_s(solid)
        solids.append(solid)
    return solids, left


def _unique(names: list[str], stem: str) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, name in enumerate(names):
        base = name or (stem if len(names) == 1 else f"{stem} - {i + 1}")
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
    return out


def load_cad(path: str | Path, scale: float = 1.0) -> Project:
    """Read a CAD (STEP/IGES) or mesh (STL/OBJ/glTF/3MF/FBX) file into a new Project (mm).
    `scale` multiplies the coordinates of mesh files, most of which do not say their unit."""
    path = Path(path)
    from kstruct.geometry.mesh_import import MESH_SUFFIXES, load_mesh

    if path.suffix.lower() in MESH_SUFFIXES:
        return load_mesh(path, scale)

    named: list[tuple[str, TopoDS_Shape]] = []
    left_out: list[str] = []
    if path.suffix.lower() in STEP_SUFFIXES:
        try:
            named, left_out = read_named_solids(path)
        except Exception:  # fall back to the plain reader on any XCAF trouble
            named, left_out = [], []
    if named:
        solids = [shape for _, shape in named]
        names = _unique([name for name, _ in named], path.stem)
    else:
        solids, surfaces = _bodies(_read_shape(path))
        left_out = [""] * surfaces
        names = _unique([""] * len(solids), path.stem)
    if not solids:
        raise GeometryImportError(
            tr(
                "솔리드(속이 찬 형상)가 없습니다. 이 파일에는 서로 이어지지 않는 면만 있어 "
                "해석할 수 없습니다. CAD에서 솔리드로 만들어 STEP으로 저장해 주세요."
            )
        )

    project = Project(source_path=path)
    if left_out:
        shown = [n for n in left_out if n]
        project.import_notes.append(
            tr(
                "이 파일에는 속이 차지 않은 곡면이 {n}개 있어 빼고 불러왔습니다. 곡면만 있는 부품은 "
                "해석할 수 없습니다. 빠진 부품이 필요하면 CAD에서 솔리드로 만들어 다시 저장해 주세요.",
                n=len(left_out),
            )
            + ("\n" + ", ".join(shown[:10]) if shown else "")
        )
    for i, (name, solid) in enumerate(zip(names, solids, strict=True)):
        project.parts.append(Part(id=i, name=name, shape=solid))
    return project
