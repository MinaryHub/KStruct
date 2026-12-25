"""Triangle-mesh formats (STL, OBJ, glTF/GLB, 3MF, FBX) -> solid parts.

The triangles are turned into a B-rep solid with shared vertices and edges (no sewing
needed), then coplanar triangles are merged into single planar faces so the user can
click a whole flat side. Curved regions stay faceted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
)
from OCP.gp import gp_Pnt
from OCP.ShapeFix import ShapeFix_Solid
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopoDS import TopoDS, TopoDS_Shape, TopoDS_Shell, TopoDS_Vertex, TopoDS_Wire

from kstruct.geometry.step_import import GeometryImportError, _unique
from kstruct.i18n import tr
from kstruct.model import Part, Project

MESH_SUFFIXES = {".stl", ".obj", ".gltf", ".glb", ".3mf", ".fbx", ".ply", ".off"}
MAX_TRIANGLES = 40_000
# formats whose coordinates are metres by specification
_METRE_FORMATS = {".gltf", ".glb"}


def _read_triangles(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    suffix = path.suffix.lower()
    if suffix == ".fbx":
        from kstruct.geometry.fbx import FbxError, read_fbx

        try:
            return [(m.name, m.vertices, m.triangles) for m in read_fbx(path)]
        except FbxError as e:
            raise GeometryImportError(str(e)) from e

    if suffix == ".obj":
        from kstruct.geometry.obj import ObjError, read_obj

        try:
            return [part for item in read_obj(path) for part in _by_group(*item)]
        except (ObjError, OSError) as e:
            raise GeometryImportError(tr("파일을 읽을 수 없습니다: {name}", name=path.name)) from e

    import trimesh

    try:
        scene = trimesh.load(str(path), force="scene")
    except Exception as e:  # trimesh raises many exception types for bad files
        raise GeometryImportError(tr("파일을 읽을 수 없습니다: {name}", name=path.name)) from e
    scale = 1000.0 if suffix in _METRE_FORMATS else 1.0
    if suffix == ".3mf":
        unit = (scene.units or "millimeters").lower()
        # the 3MF spec (and trimesh) spell the units in the singular: "inch", "meter"
        scale = {
            "meter": 1000.0,
            "centimeter": 10.0,
            "inch": 25.4,
            "foot": 304.8,
            "micron": 1e-3,
        }.get(unit.rstrip("s").replace("inche", "inch").replace("feet", "foot"), 1.0)
    out = []
    for name, geom in _named(scene):
        vertices = np.asarray(geom.vertices) * scale
        if suffix in _METRE_FORMATS:  # Y is up by specification; here gravity acts along -Z
            vertices = vertices[:, [0, 2, 1]] * [1.0, -1.0, 1.0]
        out.append((name, vertices, np.asarray(geom.faces)))
    return out


def _by_group(name, vertices, triangles, groups) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """OBJ groups are parts in some files and patches of one surface in others: parts when
    each of them is closed."""
    parts = [triangles[groups == g] for g in np.unique(groups)]
    if len(parts) > 1 and all(_clean(vertices, t).is_watertight for t in parts):
        return [(name, vertices, t) for t in parts]
    return [(name, vertices, triangles)]


def _named(scene):
    import trimesh

    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh):
            continue
        yield str(node), geom.copy().apply_transform(transform)


def _clean(vertices: np.ndarray, triangles: np.ndarray):
    """Merge duplicate vertices, drop degenerate and repeated triangles; returns trimesh.
    The winding is kept as it is in the file: it tells a cavity from a body (`_bodies`).

    Holes are deliberately not filled: automatic filling can silently change the shape
    (e.g. cut a corner off), which is worse than asking the user for a closed model.
    """
    import trimesh

    mesh = trimesh.Trimesh(vertices, triangles, process=True, validate=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def _bodies(mesh) -> list[tuple[object, list]]:
    """(outer surface, cavities) of every separate body in the mesh, in file order.

    An STL has no notion of parts: an exported assembly is one list of triangles, and used
    to come in as a single "part" of disconnected pieces. A closed surface inside another
    is a cavity of it when it faces inwards (or the file's winding says nothing)."""
    import trimesh

    pieces = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1
    )
    pieces = sorted((np.sort(p) for p in pieces), key=lambda p: p[0])
    shells, inward = [], []
    for faces in pieces:
        shell = mesh.submesh([faces], append=True, repair=False)
        consistent = shell.is_winding_consistent
        inward.append(not consistent or shell.volume < 0)
        trimesh.repair.fix_normals(shell)
        shells.append(shell)
    if len(shells) == 1:
        return [(shells[0], [])]
    # normally outer surfaces face outwards; some files have everything inside out
    largest = max(range(len(shells)), key=lambda i: abs(shells[i].volume))
    if inward[largest]:
        inward = [not i or not s.is_watertight for i, s in zip(inward, shells, strict=True)]
    home: dict[int, int] = {}
    for i, s in enumerate(shells):
        if not inward[i] or not s.is_watertight:
            continue
        around = [
            j
            for j, other in enumerate(shells)
            if j != i
            and not inward[j]
            and other.is_watertight
            and np.all(other.bounds[0] <= s.bounds[0])
            and np.all(other.bounds[1] >= s.bounds[1])
            and _contains(other, s.vertices[0])
        ]
        if around:
            home[i] = min(around, key=lambda j: abs(shells[j].volume))
    return [
        (s, [shells[k] for k, j in home.items() if j == i])
        for i, s in enumerate(shells)
        if i not in home
    ]


def _contains(shell, point: np.ndarray) -> bool:
    """Is the point inside the closed surface? By its winding number (no ray to graze an
    edge): the solid angles of the triangles add up to 4π inside and to 0 outside."""
    a, b, c = (shell.triangles[:, k] - point for k in range(3))
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    div = (
        la * lb * lc
        + np.einsum("ij,ij->i", a, b) * lc
        + np.einsum("ij,ij->i", b, c) * la
        + np.einsum("ij,ij->i", c, a) * lb
    )
    return abs(2 * np.arctan2(det, div).sum()) > 2 * np.pi


def mesh_to_solid(vertices: np.ndarray, triangles: np.ndarray) -> TopoDS_Shape:
    builder = BRep_Builder()
    vtx = [_vertex(builder, p) for p in vertices]
    edges: dict[tuple[int, int], object] = {}

    def edge(a: int, b: int):
        key = (min(a, b), max(a, b))
        if key not in edges:
            edges[key] = BRepBuilderAPI_MakeEdge(vtx[key[0]], vtx[key[1]]).Edge()
        e = edges[key]
        return e if a == key[0] else TopoDS.Edge(e.Reversed())

    shell = TopoDS_Shell()
    builder.MakeShell(shell)
    for a, b, c in triangles:
        wire = TopoDS_Wire()
        builder.MakeWire(wire)
        for e in (edge(a, b), edge(b, c), edge(c, a)):
            builder.Add(wire, e)
        face = BRepBuilderAPI_MakeFace(wire, True)
        if face.IsDone():
            builder.Add(shell, face.Face())
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    fix = ShapeFix_Solid(solid)
    fix.Perform()
    unify = ShapeUpgrade_UnifySameDomain(fix.Solid(), True, True, False)
    unify.Build()
    return unify.Shape()


def _vertex(builder: BRep_Builder, p: np.ndarray) -> TopoDS_Vertex:
    v = TopoDS_Vertex()
    builder.MakeVertex(v, gp_Pnt(*map(float, p)), 1e-7)
    return v


def load_mesh(path: str | Path) -> Project:
    path = Path(path)
    if path.suffix.lower() not in MESH_SUFFIXES:
        raise GeometryImportError(tr("지원하지 않는 파일 형식입니다: {suffix}", suffix=path.suffix))
    project = Project(source_path=path)
    bodies = []
    for name, vertices, triangles in _read_triangles(path):
        found = _bodies(_clean(vertices, triangles))
        name = name or path.stem
        for k, (outer, cavities) in enumerate(found):
            bodies.append((name if len(found) == 1 else f"{name} - {k + 1}", outer, cavities))
    names = _unique([name for name, _, _ in bodies], path.stem)
    for i, (name, (_, mesh, cavities)) in enumerate(zip(names, bodies, strict=True)):
        if len(mesh.faces) > MAX_TRIANGLES:
            raise GeometryImportError(
                tr(
                    "'{name}'의 삼각형이 {n:,}개로 너무 많습니다 "
                    "(최대 {limit:,}개). CAD에서 STEP으로 저장하거나, 메시를 단순화해 주세요.",
                    name=name,
                    n=len(mesh.faces),
                    limit=MAX_TRIANGLES,
                )
            )
        if not mesh.is_watertight:
            raise GeometryImportError(
                tr(
                    "'{name}' 형상에 구멍이나 틈이 있어 속이 찬 물체로 만들 수 없습니다. "
                    "닫힌(watertight) 메시가 필요합니다. 가능하면 원본 CAD에서 STEP으로 저장해 주세요.",
                    name=name,
                )
            )
        shape = mesh_to_solid(mesh.vertices, mesh.faces)
        for cavity in cavities:
            shape = BRepAlgoAPI_Cut(shape, mesh_to_solid(cavity.vertices, cavity.faces)).Shape()
        project.parts.append(Part(id=i, name=name, shape=shape))
    if not project.parts:
        raise GeometryImportError(tr("파일에 형상이 없습니다."))
    return project
