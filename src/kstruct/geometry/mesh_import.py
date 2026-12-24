"""Triangle-mesh formats (STL, OBJ, glTF/GLB, 3MF, FBX) -> solid parts.

The triangles are turned into a B-rep solid with shared vertices and edges (no sewing
needed), then coplanar triangles are merged into single planar faces so the user can
click a whole flat side. Curved regions stay faceted. Separate bodies in one file
become separate parts; a body inside another is a cavity of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
)
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopoDS import TopoDS, TopoDS_Shape, TopoDS_Shell, TopoDS_Vertex, TopoDS_Wire

from kstruct.geometry.step_import import GeometryImportError
from kstruct.i18n import tr
from kstruct.model import Part, Project

MESH_SUFFIXES = {".stl", ".obj", ".gltf", ".glb", ".3mf", ".fbx", ".ply", ".off"}
MAX_TRIANGLES = 40_000
# formats whose coordinates are metres, with Y up, by specification
_METRE_FORMATS = {".gltf", ".glb"}
# formats that do not say their unit
UNITLESS_FORMATS = {".stl", ".obj", ".ply", ".off"}
# millimetres are assumed for those; a model smaller or larger than this is suspicious
ORDINARY_SIZE = (1.0, 20_000.0)


def _read_triangles(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    suffix = path.suffix.lower()
    if suffix == ".fbx":
        from kstruct.geometry.fbx import FbxError, read_fbx

        try:
            return [(m.name, m.vertices, m.triangles) for m in read_fbx(path)]
        except FbxError as e:
            raise GeometryImportError(str(e)) from e
        except OSError as e:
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
        vertices = np.asarray(geom.vertices, dtype=float) * scale
        if suffix in _METRE_FORMATS:
            vertices = y_up_to_z_up(vertices)
        out.append((name, vertices, np.asarray(geom.faces)))
    return out


def y_up_to_z_up(vertices: np.ndarray) -> np.ndarray:
    """Stand a model from a Y-up format on the floor (gravity is −Z here)."""
    return np.stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]], axis=1)


def _named(scene):
    import trimesh

    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh):
            continue
        yield str(node), geom.copy().apply_transform(transform)


def _clean(vertices: np.ndarray, triangles: np.ndarray):
    """Merge duplicate vertices, drop degenerate triangles, fix winding; returns trimesh.

    Holes are deliberately not filled: automatic filling can silently change the shape
    (e.g. cut a corner off), which is worse than asking the user for a closed model.
    """
    import trimesh

    mesh = trimesh.Trimesh(vertices, triangles, process=True, validate=True)
    mesh.merge_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def mesh_to_solid(
    vertices: np.ndarray, triangles: np.ndarray, cavities: list[np.ndarray] = ()
) -> TopoDS_Shape:
    """A solid from a closed triangle surface wound outward, with `cavities` (closed
    surfaces inside it, triangles over the same vertices, wound outward too)."""
    builder = BRep_Builder()
    vtx = [_vertex(builder, p) for p in vertices]
    edges: dict[tuple[int, int], object] = {}

    def edge(a: int, b: int):
        key = (min(a, b), max(a, b))
        if key not in edges:
            edges[key] = BRepBuilderAPI_MakeEdge(vtx[key[0]], vtx[key[1]]).Edge()
        e = edges[key]
        return e if a == key[0] else TopoDS.Edge(e.Reversed())

    def shell_of(faces: np.ndarray) -> TopoDS_Shell:
        shell = TopoDS_Shell()
        builder.MakeShell(shell)
        corners = vertices[faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        for (a, b, c), normal in zip(faces, normals, strict=True):
            wire = TopoDS_Wire()
            builder.MakeWire(wire)
            for e in (edge(a, b), edge(b, c), edge(c, a)):
                builder.Add(wire, e)
            wire.Closed(True)
            # the plane is known: letting OCC search for it, and repair the finished
            # solid, took four times as long
            plane = gp_Pln(gp_Pnt(*map(float, vertices[a])), gp_Dir(*map(float, normal)))
            face = BRepBuilderAPI_MakeFace(plane, wire, True)
            if face.IsDone():
                builder.Add(shell, face.Face())
        shell.Closed(True)
        return shell

    make = BRepBuilderAPI_MakeSolid(shell_of(np.asarray(triangles)))
    for cavity in cavities:
        make.Add(shell_of(np.asarray(cavity)[:, ::-1]))  # facing into the hollow
    unify = ShapeUpgrade_UnifySameDomain(make.Solid(), True, True, False)
    unify.Build()
    return unify.Shape()


def _winding(point: np.ndarray, corners: np.ndarray) -> float:
    """How often a closed surface ((m, 3, 3), wound outward) goes round a point: 1 inside,
    0 outside (the solid angle it fills)."""
    a, b, c = (corners[:, k] - point for k in range(3))
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    top = np.einsum("ij,ij->i", a, np.cross(b, c))
    bottom = (
        la * lb * lc
        + np.einsum("ij,ij->i", a, b) * lc
        + np.einsum("ij,ij->i", b, c) * la
        + np.einsum("ij,ij->i", c, a) * lb
    )
    return float(np.sum(2.0 * np.arctan2(top, bottom)) / (4.0 * np.pi))


def _bodies(mesh) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """The separate closed bodies of a trimesh as (triangles, cavities): a body inside
    another one is a hollow of it, one inside that a body again."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(mesh.faces)
    pairs = np.asarray(mesh.face_adjacency)
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(faces), len(faces))
    )
    count, label = connected_components(graph, directed=False)
    if count == 1:
        return [(faces, [])]
    points = np.asarray(mesh.vertices)
    groups = []
    for k in range(count):
        own = faces[label == k]
        x = points[own]
        size = float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum())
        groups.append((own if size > 0 else own[:, ::-1], x.min((0, 1)), x.max((0, 1)), abs(size)))

    def holds(j: int, i: int) -> bool:
        (outer, olo, ohi, osize), (inner, lo, hi, size) = groups[j], groups[i]
        if osize <= size or np.any(lo < olo) or np.any(hi > ohi):
            return False
        probes = points[inner[:: max(1, len(inner) // 5), 0]][:5]
        return float(np.median([_winding(p, points[outer]) for p in probes])) > 0.75

    around = [[j for j in range(count) if j != i and holds(j, i)] for i in range(count)]
    solid = [len(a) % 2 == 0 for a in around]
    out = []
    for i in range(count):
        if solid[i]:
            hollow = [
                k for k in range(count) if len(around[k]) == len(around[i]) + 1 and i in around[k]
            ]
            out.append((groups[i][0], [groups[k][0] for k in hollow]))
    return out


def _vertex(builder: BRep_Builder, p: np.ndarray) -> TopoDS_Vertex:
    v = TopoDS_Vertex()
    builder.MakeVertex(v, gp_Pnt(*map(float, p)), 1e-7)
    return v


def suspicious_size(project: Project) -> float | None:
    """The largest dimension (mm) of a model from a format without units when it is
    hardly in millimetres (a part of 0.02 mm was drawn in metres), else None."""
    from kstruct.geometry.assembly import bounds

    path = project.source_path
    if path is None or Path(path).suffix.lower() not in UNITLESS_FORMATS or not project.parts:
        return None
    lo, hi = bounds([p.shape for p in project.parts])
    size = float(np.max(hi - lo))
    return None if ORDINARY_SIZE[0] <= size <= ORDINARY_SIZE[1] else size


def load_mesh(path: str | Path, scale: float = 1.0) -> Project:
    path = Path(path)
    if path.suffix.lower() not in MESH_SUFFIXES:
        raise GeometryImportError(tr("지원하지 않는 파일 형식입니다: {suffix}", suffix=path.suffix))
    project = Project(source_path=path)
    for name, vertices, triangles in _read_triangles(path):
        mesh = _clean(np.asarray(vertices, dtype=float) * scale, triangles)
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
        bodies = _bodies(mesh)
        for k, (faces, cavities) in enumerate(bodies):
            shape = mesh_to_solid(np.asarray(mesh.vertices), faces, cavities)
            own = name if len(bodies) == 1 else f"{name} - {k + 1}"
            project.parts.append(Part(id=len(project.parts), name=own, shape=shape))
    if not project.parts:
        raise GeometryImportError(tr("파일에 형상이 없습니다."))
    return project
