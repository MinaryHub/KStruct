"""STEP / IGES import via OpenCASCADE.

Every solid found in the file becomes a separate Part, so multi-body files and
assemblies exported as STEP load as several parts. Files that hold only faces (IGES as
most CAD programs write it) are sewn into solids where the faces close.
"""

from __future__ import annotations

from pathlib import Path

from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS_Shape

from kstruct.i18n import tr
from kstruct.model import Part, Project

STEP_SUFFIXES = {".step", ".stp"}
IGES_SUFFIXES = {".iges", ".igs"}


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


SEW_TOLERANCES = (1e-3, 1e-2, 5e-2)  # mm; the first that closes the faces is used


def _explore(shape: TopoDS_Shape, what, avoid=None) -> list[TopoDS_Shape]:
    explorer = (
        TopExp_Explorer(shape, what) if avoid is None else TopExp_Explorer(shape, what, avoid)
    )
    out = []
    while explorer.More():
        out.append(explorer.Current())
        explorer.Next()
    return out


def _sew(faces: list[TopoDS_Shape]) -> tuple[list[TopoDS_Shape], int]:
    """Solids from loose faces that close up, and how many faces are left over."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopoDS import TopoDS

    from kstruct.geometry.assembly import volume

    best: tuple[list[TopoDS_Shape], int] = ([], len(faces))
    for tolerance in SEW_TOLERANCES if faces else ():
        sewing = BRepBuilderAPI_Sewing(tolerance)
        for face in faces:
            sewing.Add(face)
        sewing.Perform()
        sewn = sewing.SewedShape()
        solids, used = [], 0
        for shell in [] if sewn.IsNull() else _explore(sewn, TopAbs_SHELL):
            if not BRep_Tool.IsClosed_s(shell):
                continue
            solid = ShapeFix_Solid().SolidFromShell(TopoDS.Shell(shell))
            if not solid.IsNull() and volume(solid) > 0:
                solids.append(solid)
                used += len(_explore(shell, TopAbs_FACE))
        if len(faces) - used < best[1]:
            best = (solids, max(len(faces) - used, 0))
        if best[1] == 0:
            break
    return best


def _solids(shape: TopoDS_Shape) -> tuple[list[TopoDS_Shape], int]:
    """The solids in a shape, its loose faces sewn into more where they close, and how
    many faces belong to no solid."""
    sewn, left = _sew(_explore(shape, TopAbs_FACE, TopAbs_SOLID))
    return _explore(shape, TopAbs_SOLID) + sewn, left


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


def read_named_solids(path: Path) -> tuple[list[tuple[str, TopoDS_Shape]], int]:
    """Solids of a STEP file with the names CAD systems write (XCAF), assemblies
    flattened with their placements, and how many faces belong to no solid. Empty when
    the file carries no product structure."""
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
        return [], 0
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    out: list[tuple[str, TopoDS_Shape]] = []
    loose = 0

    def visit(label, location: TopLoc_Location, inherited: str) -> None:
        nonlocal loose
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
        solids, left = _solids(tool.GetShape_s(label).Moved(location))
        loose += left
        for k, solid in enumerate(solids):
            out.append((name if len(solids) == 1 else f"{name} - {k + 1}", solid))

    roots = Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        visit(roots.Value(i), TopLoc_Location(), "")
    return out, loose


def _unique(names: list[str], stem: str) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, name in enumerate(names):
        base = name or (stem if len(names) == 1 else f"{stem} - {i + 1}")
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
    return out


def load_cad(path: str | Path, notes: list[str] | None = None, scale: float = 1.0) -> Project:
    """Read a CAD (STEP/IGES) or mesh (STL/OBJ/glTF/3MF/FBX) file into a new Project (mm).
    What the user should know about the import goes into `notes`; `scale` multiplies the
    coordinates of mesh files, most of which do not say their unit."""
    path = Path(path)
    from kstruct.geometry.mesh_import import MESH_SUFFIXES, load_mesh

    if path.suffix.lower() in MESH_SUFFIXES:
        return load_mesh(path, scale)

    named: list[tuple[str, TopoDS_Shape]] = []
    loose = 0
    if path.suffix.lower() in STEP_SUFFIXES:
        try:
            named, loose = read_named_solids(path)
        except Exception:  # fall back to the plain reader on any XCAF trouble
            named = []
    if named:
        solids = [shape for _, shape in named]
        names = _unique([name for name, _ in named], path.stem)
    else:
        solids, loose = _solids(_read_shape(path))
        names = _unique([""] * len(solids), path.stem)
    if not solids:
        raise GeometryImportError(
            tr(
                "솔리드(속이 찬 형상)가 없습니다. 이 파일에는 서로 이어지지 않는 면만 있어 "
                "해석할 수 없습니다. CAD에서 솔리드로 만들어 STEP으로 저장해 주세요."
            )
        )
    if loose and notes is not None:
        notes.append(
            tr("속이 찬 부품에 속하지 않는 면 {n}개(보조 평면·곡면 등)는 빼고 열었습니다.", n=loose)
        )

    project = Project(source_path=path)
    for i, (name, solid) in enumerate(zip(names, solids, strict=True)):
        project.parts.append(Part(id=i, name=name, shape=solid))
    return project
