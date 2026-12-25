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

from kstruct.geometry.step_import import GeometryImportError, _unique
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
    shells = [_clean(vertices, t) for t in parts] if len(parts) > 1 else []
    if shells and all(s.is_watertight for s in shells):
        # One facing the other way than the rest is a cavity of the group around it, which
        # `_bodies` cuts out, or else a mirrored part.
        volumes = np.array([s.volume for s in shells])
        turned = (volumes > 0) != (volumes[np.argmax(np.abs(volumes))] > 0)
        for i in np.flatnonzero(turned):
            around = [j for j in np.flatnonzero(~turned) if _encloses(shells[j], shells[i])]
            if around:
                j = min(around, key=lambda j: abs(volumes[j]))
                parts[j], parts[i] = np.concatenate([parts[j], parts[i]]), None
        parts = [t for t in parts if t is not None]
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
    mesh.update_faces(mesh.nondegenerate_faces())
    both = mesh.copy()
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if not mesh.is_watertight:
        for inside_out in (False, True):
            apart = _apart(both, inside_out)
            if apart is not None and apart.is_watertight:
                return apart
    return mesh


def _apart(mesh, inside_out: bool):
    """The mesh with its bodies on vertices of their own, for bodies that touch along whole
    triangles or edges (two boxes with the same outline, stacked): there more than two
    triangles meet at an edge, and the two facing each other in the contact look like one
    stored twice. Around such an edge, the two triangles with material between them belong
    to the same body (inside_out: the triangles face into the material). None when the
    windings do not tell."""
    import trimesh

    faces = np.asarray(mesh.faces)
    # the same triangle twice, facing the same way
    first = np.argmin(faces, axis=1)[:, None]
    turned = np.take_along_axis(faces, (first + np.arange(3)) % 3, axis=1)
    _, keep = np.unique(turned, axis=0, return_index=True)
    faces = faces[np.sort(keep)]
    points = np.asarray(mesh.vertices)
    start = faces.ravel()
    end = np.roll(faces, -1, axis=1).ravel()
    opposite = np.roll(faces, -2, axis=1).ravel()
    owner = np.repeat(np.arange(len(faces)), 3)
    lo, hi = np.minimum(start, end), np.maximum(start, end)
    order = np.lexsort((hi, lo))
    cuts = np.flatnonzero((np.diff(lo[order]) != 0) | (np.diff(hi[order]) != 0)) + 1
    first, last = np.r_[0, cuts], np.r_[cuts, len(order)]
    if np.any(np.add.reduceat(np.where(start[order] == lo[order], 1, -1), first)):
        return None  # an open edge, or triangles that disagree about the outside
    simple = first[last - first == 2]
    pairs = [np.stack([owner[order[simple]], owner[order[simple + 1]]], axis=1)]
    crowded = np.flatnonzero(last - first > 2)
    if len(crowded) == 0:
        return None  # nothing to tell apart
    for group in (order[first[k] : last[k]] for k in crowded):
        forward = start[group] == lo[group]
        a, b = points[lo[group[0]]], points[hi[group[0]]]
        along = (b - a) / np.linalg.norm(b - a)
        out = points[opposite[group]] - a
        out -= np.outer(out @ along, along)
        x = out[0] / np.linalg.norm(out[0])
        angle = np.arctan2(out @ np.cross(along, x), out @ x)
        for i in np.flatnonzero(forward):
            # A triangle running a -> b faces larger angles, so its material is at smaller
            # ones, up to the first triangle running b -> a.
            back = (angle[i] - angle[~forward]) % (2 * np.pi)
            if inside_out:
                back = 2 * np.pi - back
            back[back < 1e-9] = 2 * np.pi  # the one lying on it is the other body's
            back[2 * np.pi - back < 1e-9] = 2 * np.pi
            pairs.append(owner[[[group[i], group[~forward][np.argmin(back)]]]])
    bodies = trimesh.graph.connected_components(
        np.concatenate(pairs), nodes=np.arange(len(faces)), min_len=1
    )
    vertices, triangles, count = [], [], 0
    for body in sorted(bodies, key=lambda f: np.min(f)):
        used, own = np.unique(faces[np.sort(body)], return_inverse=True)
        vertices.append(points[used])
        triangles.append(own.reshape(-1, 3) + count)
        count += len(used)
    return trimesh.Trimesh(np.concatenate(vertices), np.concatenate(triangles), process=False)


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
            if j != i and not inward[j] and other.is_watertight and _encloses(other, s)
        ]
        if around:
            home[i] = min(around, key=lambda j: abs(shells[j].volume))
    return [
        (s, [shells[k] for k, j in home.items() if j == i])
        for i, s in enumerate(shells)
        if i not in home
    ]


def _encloses(outer, inner) -> bool:
    return bool(
        np.all(outer.bounds[0] <= inner.bounds[0])
        and np.all(outer.bounds[1] >= inner.bounds[1])
        and _contains(outer, inner.vertices[0])
    )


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
    """The parts of a mesh file; `scale` multiplies its coordinates (many formats do not
    say their unit)."""
    path = Path(path)
    if path.suffix.lower() not in MESH_SUFFIXES:
        raise GeometryImportError(tr("지원하지 않는 파일 형식입니다: {suffix}", suffix=path.suffix))
    project = Project(source_path=path)
    bodies = []
    for name, vertices, triangles in _read_triangles(path):
        found = _bodies(_clean(np.asarray(vertices, dtype=float) * scale, triangles))
        name = name or path.stem
        for k, (outer, cavities) in enumerate(found):
            bodies.append((name if len(found) == 1 else f"{name} - {k + 1}", outer, cavities))
    names = _unique([name for name, _, _ in bodies], path.stem)
    for i, (name, (_, mesh, cavities)) in enumerate(zip(names, bodies, strict=True)):
        count = len(mesh.faces) + sum(len(c.faces) for c in cavities)
        if count > MAX_TRIANGLES:
            raise GeometryImportError(
                tr(
                    "'{name}'의 삼각형이 {n:,}개로 너무 많습니다 "
                    "(최대 {limit:,}개). CAD에서 STEP으로 저장하거나, 메시를 단순화해 주세요.",
                    name=name,
                    n=count,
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
        shells = [mesh, *cavities]
        start = np.cumsum([0] + [len(s.vertices) for s in shells])
        surfaces = [np.asarray(s.faces) + k for s, k in zip(shells, start[:-1], strict=True)]
        points = np.concatenate([np.asarray(s.vertices) for s in shells])
        shape = mesh_to_solid(points, surfaces[0], surfaces[1:])
        project.parts.append(Part(id=i, name=name, shape=shape))
    if not project.parts:
        raise GeometryImportError(tr("파일에 형상이 없습니다."))
    return project
