"""Save / load projects as .kst files: a zip with project.json and one BREP file per part."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Builder
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape

from kstruct.i18n import tr
from kstruct.model import (
    IDENTITY_PLACEMENT,
    AnalysisKind,
    Bolt,
    Connection,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Floor,
    Load,
    LoadCase,
    LoadKind,
    MeshRefinement,
    Part,
    Project,
    Wall,
)
from kstruct.standards import material_from_record, material_record

log = logging.getLogger(__name__)

FORMAT_VERSION = 3  # 2: load cases, 3: part placement and floor (older files are read)
SUFFIX = ".kst"


class ProjectFileError(Exception):
    pass


def _refs(refs: list[FaceRef]) -> list[list[int]]:
    return [[r.part_id, r.face_index] for r in refs]


def _unrefs(data: list[list[int]]) -> list[FaceRef]:
    return [FaceRef(int(p), int(f)) for p, f in data]


def mesh_key(project: Project, brep_bytes: dict[int, bytes]) -> str:
    """Identifies the mesh a project state would produce: visible part geometry (not of
    what is only a load), mesh
    preset and refinements. A stored mesh is only reused when the key still matches."""
    h = hashlib.sha256()
    h.update(project.mesh_quality.encode())
    for r in project.mesh_refinements:
        h.update(json.dumps([_refs(r.faces), r.size]).encode())
    for p in project.parts:
        if p.visible and not p.weight_only:
            h.update(f"{p.id}:".encode())
            h.update(hashlib.sha256(brep_bytes[p.id]).digest())
            if tuple(p.placement) != IDENTITY_PLACEMENT:  # moved: the mesh moves with it
                h.update(json.dumps([round(x, 9) for x in p.placement]).encode())
    return h.hexdigest()


def save_project(project: Project, path: str | Path, mesh=None) -> Path:
    """Write the .kst file; with `mesh` (fem.mesh.FEMesh) the mesh is stored too so the
    file reopens without meshing again."""
    path = Path(path)
    doc = to_document(project)
    # write next to the target and swap it in at the end: a failure half-way (disk full,
    # a shape that cannot be written) must not destroy the previous file or the autosave
    partial = path.with_name(path.name + ".part")
    try:
        _write_archive(project, partial, doc, mesh)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def to_document(project: Project) -> dict:
    """Everything of the project except the part shapes, as plain JSON data. This is the
    file's project.json and also the undo history's snapshot (ui/main_window.py)."""
    return {
        "format": "kstruct",
        "version": FORMAT_VERSION,
        "source_path": str(project.source_path) if project.source_path else None,
        "mesh_quality": project.mesh_quality,
        "mesh_refinements": [
            {"faces": _refs(r.faces), "size": r.size} for r in project.mesh_refinements
        ],
        "standard": project.standard,
        "analysis": project.analysis.value,
        "reference_temperature": project.reference_temperature,
        "thermal_duration": project.thermal_duration,
        "initial_temperature": project.initial_temperature,
        "plasticity": project.plasticity,
        "large_deformation": project.large_deformation,
        "operating_frequency": project.operating_frequency,
        "n_modes": project.n_modes,
        "damping_ratio": project.damping_ratio,
        "harmonic_range": list(project.harmonic_range),
        "load_cycle": project.load_cycle,
        "fatigue_surface": project.fatigue_surface,
        "fatigue_reliability": project.fatigue_reliability,
        "units": project.units,
        "target_overrides": dict(project.target_overrides),
        "custom_materials": [material_record(m) for m in project.custom_materials.values()],
        "parts": [
            {
                "id": p.id,
                "name": p.name,
                "material_id": p.material_id,
                "visible": p.visible,
                "placement": list(p.placement),
                "mass": p.mass,
                "weight_only": p.weight_only,
            }
            for p in project.parts
        ],
        "floor": (
            {"height": project.floor.height, "friction": project.floor.friction}
            if project.floor is not None
            else None
        ),
        "walls": [
            {
                "axis": w.axis,
                "position": w.position,
                "side": w.side,
                "attached": w.attached,
                "friction": w.friction,
            }
            for w in project.walls
        ],
        "fixtures": [
            {
                "kind": f.kind.value,
                "faces": _refs(f.faces),
                "displacement": list(f.displacement),
                "stiffness": f.stiffness,
                "symmetry": f.symmetry,
            }
            for f in project.fixtures
        ],
        "active_case": project.active_case,
        "cases": [
            {
                "name": c.name,
                "loads": [
                    {
                        "kind": ld.kind.value,
                        "faces": _refs(ld.faces),
                        "vector": list(ld.vector),
                        "magnitude": ld.magnitude,
                        "ambient": ld.ambient,
                        "point": list(ld.point) if ld.point is not None else None,
                    }
                    for ld in c.loads
                ],
            }
            for c in project.cases
        ],
        "bolts": [
            {
                "hole_a": _refs([b.hole_a])[0],
                "hole_b": _refs([b.hole_b])[0],
                "size": b.size,
                "grade": b.grade,
                "preload": b.preload,
                "name": b.name,
            }
            for b in project.bolts
        ],
        "connections": [
            {
                "kind": c.kind.value,
                "faces_a": _refs(c.faces_a),
                "faces_b": _refs(c.faces_b),
                "friction": c.friction,
            }
            for c in project.connections
        ],
    }


def _write_archive(project: Project, path: Path, doc: dict, mesh) -> None:
    with (
        tempfile.TemporaryDirectory() as tmp,
        zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z,
    ):
        z.writestr("project.json", json.dumps(doc, ensure_ascii=False, indent=2))
        brep_bytes = {}
        for p in project.parts:
            brep = Path(tmp) / f"part{p.id}.brep"
            # the shape as imported: the placement in project.json moves it
            if not BRepTools.Write_s(p.base_shape, str(brep)):
                raise ProjectFileError(tr("부품 형상을 저장할 수 없습니다: {name}", name=p.name))
            brep_bytes[p.id] = brep.read_bytes()
            z.writestr(f"parts/{p.id}.brep", brep_bytes[p.id])
        if mesh is not None:
            buffer = io.BytesIO()
            np.savez_compressed(
                buffer,
                nodes=mesh.nodes,
                tets=mesh.tets,
                tet_part=mesh.tet_part,
                tris=mesh.tris,
                tri_part=mesh.tri_part,
                tri_face=mesh.tri_face,
            )
            z.writestr("mesh.npz", buffer.getvalue())
            z.writestr(
                "mesh.json",
                json.dumps({"key": mesh_key(project, brep_bytes), "notes": list(mesh.notes)}),
            )


def load_project_mesh(path: str | Path, project: Project):
    """The mesh stored in the file, or None when there is none or the project's geometry
    / mesh settings no longer match it."""
    from kstruct.fem.mesh import FEMesh

    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if "mesh.npz" not in names or "mesh.json" not in names:
                return None
            meta = json.loads(z.read("mesh.json"))
            brep_bytes = {p.id: z.read(f"parts/{p.id}.brep") for p in project.parts if p.visible}
            if meta.get("key") != mesh_key(project, brep_bytes):
                return None
            data = np.load(io.BytesIO(z.read("mesh.npz")))
            return FEMesh(
                nodes=data["nodes"],
                tets=data["tets"],
                tet_part=data["tet_part"],
                tris=data["tris"],
                tri_part=data["tri_part"],
                tri_face=data["tri_face"],
                notes=list(meta.get("notes", [])),
            )
    except Exception:  # a damaged mesh entry only costs a re-mesh
        return None


def load_project(path: str | Path) -> Project:
    """Read a .kst file. Anything wrong with the file (not a zip, damaged data, missing or
    mistyped fields, unreadable shapes) is reported as ProjectFileError."""
    path = Path(path)
    try:
        return _load_project(path)
    except ProjectFileError:
        raise
    except Exception as e:  # zlib.error, BadZipFile, KeyError, TypeError, OCP failures ...
        raise ProjectFileError(
            tr(
                "프로젝트 파일이 손상되었거나 형식이 맞지 않아 열 수 없습니다: {name}",
                name=path.name,
            )
        ) from e


def _load_project(path: Path) -> Project:
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        raise ProjectFileError(tr("프로젝트 파일을 열 수 없습니다: {name}", name=path.name)) from e
    with z, tempfile.TemporaryDirectory() as tmp:
        doc = json.loads(z.read("project.json"))
        if doc.get("format") != "kstruct" or doc.get("version", 0) > FORMAT_VERSION:
            raise ProjectFileError(tr("이 버전의 KStruct에서 열 수 없는 프로젝트 파일입니다."))
        shapes = {}
        for pd in doc["parts"]:
            brep = Path(z.extract(f"parts/{pd['id']}.brep", tmp))
            shape = TopoDS_Shape()
            if not BRepTools.Read_s(shape, str(brep), BRep_Builder()):
                raise ProjectFileError(tr("부품 형상을 읽을 수 없습니다: {name}", name=pd["name"]))
            shapes[pd["id"]] = shape
    project = from_document(doc, shapes)
    _drop_dangling(project)
    return project


def _drop_dangling(project: Project) -> None:
    """Leave out what refers to something the file does not have: a material this version
    does not know (the part shows as "no material" instead of failing later), a condition
    on a part or face that is not there."""
    from kstruct.geometry.tessellate import faces_of
    from kstruct.standards import project_materials

    known = project_materials(project)
    for part in project.parts:
        if part.material_id is not None and part.material_id not in known:
            log.warning("%s: unknown material %r", part.name, part.material_id)
            part.material_id = None
    count = {p.id: len(faces_of(p.shape)) for p in project.parts}

    def there(refs) -> bool:
        ok = all(0 <= r.face_index < count.get(r.part_id, 0) for r in refs)
        if not ok:
            log.warning("condition on a face that does not exist left out: %s", refs)
        return ok

    project.fixtures = [f for f in project.fixtures if there(f.faces)]
    for case in project.cases:
        case.loads = [ld for ld in case.loads if there(ld.faces)]
    project.mesh_refinements = [r for r in project.mesh_refinements if there(r.faces)]
    project.connections = [c for c in project.connections if there([*c.faces_a, *c.faces_b])]
    project.bolts = [b for b in project.bolts if there([b.hole_a, b.hole_b])]
    if not project.cases:
        project.cases = [LoadCase(tr("하중 케이스 1"))]
    project.active_case = min(max(project.active_case, 0), len(project.cases) - 1)


def from_document(doc: dict, shapes: dict) -> Project:
    """Inverse of to_document, with the part shapes by part id (as imported, before the
    placement: Part.base_shape)."""
    from kstruct.geometry.assembly import set_placement

    project = Project(
        source_path=Path(doc["source_path"]) if doc.get("source_path") else None,
        mesh_quality=doc.get("mesh_quality", "normal"),
        standard=doc.get("standard", "iso"),
        analysis=AnalysisKind(doc.get("analysis", "static")),
        reference_temperature=doc.get("reference_temperature", 20.0),
        thermal_duration=float(doc.get("thermal_duration", 0.0)),
        initial_temperature=float(doc.get("initial_temperature", 20.0)),
        plasticity=bool(doc.get("plasticity", False)),
        large_deformation=bool(doc.get("large_deformation", False)),
        operating_frequency=doc.get("operating_frequency", 0.0),
        n_modes=doc.get("n_modes", 6),
        damping_ratio=doc.get("damping_ratio", 0.02),
        harmonic_range=tuple(doc.get("harmonic_range", (0.0, 0.0))),
        load_cycle=doc.get("load_cycle", "none"),
        fatigue_surface=doc.get("fatigue_surface", "machined"),
        fatigue_reliability=str(doc.get("fatigue_reliability", "90")),
        units=doc.get("units"),
        target_overrides={k: float(v) for k, v in doc.get("target_overrides", {}).items()},
        custom_materials={
            m["id"]: material_from_record(m) for m in doc.get("custom_materials", [])
        },
    )
    for pd in doc["parts"]:
        part = Part(
            pd["id"],
            pd["name"],
            shapes[pd["id"]],
            pd.get("material_id"),
            pd.get("visible", True),
        )
        if pd.get("mass") is not None:
            part.mass = float(pd["mass"])
        part.weight_only = bool(pd.get("weight_only", False))
        placement = tuple(float(x) for x in pd.get("placement", IDENTITY_PLACEMENT))
        if len(placement) != 12:
            raise ValueError("placement")
        if placement != IDENTITY_PLACEMENT:
            set_placement(part, placement)
        project.parts.append(part)
    floor = doc.get("floor")
    if floor is not None:
        project.floor = Floor(float(floor["height"]), float(floor.get("friction", 0.3)))
    project.walls = [
        Wall(
            int(w["axis"]),
            float(w["position"]),
            1 if int(w.get("side", 1)) >= 0 else -1,
            bool(w.get("attached", False)),
            float(w.get("friction", 0.3)),
        )
        for w in doc.get("walls", [])
    ]
    project.fixtures = [
        Fixture(
            FixtureKind(f["kind"]),
            _unrefs(f["faces"]),
            tuple(None if d is None else float(d) for d in f.get("displacement", [None] * 3)),
            float(f.get("stiffness", 0.0)),
            bool(f.get("symmetry", False)),
        )
        for f in doc["fixtures"]
    ]

    def load(ld: dict) -> Load:
        return Load(
            LoadKind(ld["kind"]),
            _unrefs(ld["faces"]),
            tuple(ld["vector"]),
            ld["magnitude"],
            ld.get("ambient", 20.0),
            tuple(ld["point"]) if ld.get("point") is not None else None,
        )

    if "cases" in doc:
        project.cases = [LoadCase(c["name"], [load(ld) for ld in c["loads"]]) for c in doc["cases"]]
    else:  # format 1: a single flat list
        project.cases = [LoadCase(tr("하중 케이스 1"), [load(ld) for ld in doc.get("loads", [])])]
    project.active_case = int(doc.get("active_case", 0))
    project.mesh_refinements = [
        MeshRefinement(_unrefs(r["faces"]), float(r["size"]))
        for r in doc.get("mesh_refinements", [])
    ]
    project.bolts = [
        Bolt(
            _unrefs([b["hole_a"]])[0],
            _unrefs([b["hole_b"]])[0],
            b["size"],
            b["grade"],
            b["preload"],
            b.get("name", ""),
        )
        for b in doc.get("bolts", [])
    ]
    project.connections = [
        Connection(
            ConnectionKind(c["kind"]), _unrefs(c["faces_a"]), _unrefs(c["faces_b"]), c["friction"]
        )
        for c in doc["connections"]
    ]
    return project
