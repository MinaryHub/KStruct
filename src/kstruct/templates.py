"""Condition templates: fixtures and loads saved without the model, and put back on
another model's faces of the same kind.

A face is remembered by what it is, not by its index: a cylinder (hole or shaft) by its
radius, a plane by its outward normal and area. Applying a template attaches each
condition to every visible face that matches (a hole fixture saved from one bolt hole
lands on all holes of that size). Conditions without faces (gravity, a uniform
temperature) are copied as they are. Points stored with a load are coordinates of the old
model, so they are kept relative to it: a torque takes the axis of the shaft it lands on
(one load per shaft), a remote force keeps its offset from the faces it acts on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kstruct.geometry.face_info import (
    SIMILAR_TOLERANCE,
    common_axis,
    face_info,
    faces_centroid,
    outward_normal,
)
from kstruct.geometry.tessellate import faces_of
from kstruct.i18n import N_
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind, Project
from kstruct.paths import replacing

NORMAL_TOLERANCE = 0.02  # rad (≈1°) between plane normals still called the same
VERSION = 1

# offered on every model (names are translated when shown)
BUILT_IN = {
    N_("자중 (중력 −Z)"): {
        "version": VERSION,
        "fixtures": [],
        "loads": [{"kind": "gravity", "faces": [], "vector": [0.0, 0.0, -9810.0]}],
    },
}


def signature(project: Project, ref: FaceRef) -> dict:
    face = faces_of(project.part(ref.part_id).shape)[ref.face_index]
    info = face_info(face)
    if info.radius is not None:
        return {"kind": "cylinder", "radius": info.radius}
    normal = outward_normal(face)
    if normal is not None:
        return {"kind": "plane", "normal": list(normal), "area": info.area}
    return {"kind": "other", "area": info.area}


def _matches(project: Project, ref: FaceRef, sig: dict) -> bool:
    mine = signature(project, ref)
    if mine["kind"] != sig["kind"]:
        return False
    if sig["kind"] == "cylinder":
        return abs(mine["radius"] - sig["radius"]) <= SIMILAR_TOLERANCE * sig["radius"]
    if abs(mine["area"] - sig["area"]) > SIMILAR_TOLERANCE * sig["area"]:
        return False
    if sig["kind"] == "plane":
        cos = float(np.dot(mine["normal"], sig["normal"]))
        return cos >= np.cos(NORMAL_TOLERANCE)
    return True


def matching_faces(project: Project, sigs: list[dict]) -> list[FaceRef]:
    """Every visible face matching any of the signatures (each once)."""
    out = []
    for part in project.parts:
        if not part.visible:
            continue
        for i in range(len(faces_of(part.shape))):
            ref = FaceRef(part.id, i)
            if any(_matches(project, ref, s) for s in sigs):
                out.append(ref)
    return out


def _origin(project: Project, faces: list[FaceRef]) -> np.ndarray:
    """What a stored point is measured from: the loaded faces, else the visible parts."""
    if faces:
        return np.asarray(faces_centroid(_shapes(project, faces)), dtype=float)
    parts = project.visible_parts() or project.parts
    return np.mean([faces_centroid(faces_of(p.shape)) for p in parts], axis=0)


def _shapes(project: Project, refs: list[FaceRef]) -> list:
    return [faces_of(project.part(r.part_id).shape)[r.face_index] for r in refs]


def _offset(project: Project, load: Load) -> list[float] | None:
    if load.point is None:
        return None
    return [float(c) for c in np.asarray(load.point) - _origin(project, load.faces)]


def _shafts(project: Project, refs: list[FaceRef]) -> list[tuple[list[FaceRef], tuple | None]]:
    """The faces grouped by shaft, each with its axis (None: not cylinders)."""
    groups: list[list[FaceRef]] = []
    for ref in refs:
        for group in groups:
            if common_axis(_shapes(project, [*group, ref])) is not None:
                group.append(ref)
                break
        else:
            groups.append([ref])
    axes = [common_axis(_shapes(project, g)) for g in groups]
    if any(a is None for a in axes):
        return [(refs, None)]
    return list(zip(groups, axes, strict=True))


def _own_axis(project: Project, load: Load) -> bool:
    axis = common_axis(_shapes(project, load.faces)) if load.faces else None
    length = np.linalg.norm(load.vector)
    return axis is not None and abs(axis[1] @ np.asarray(load.vector)) > 0.999 * length > 0


def _torques(project: Project, faces: list[FaceRef], ld: dict) -> list[Load]:
    vector = np.asarray(ld["vector"], dtype=float)
    magnitude = float(ld.get("magnitude", 0.0))
    out = []
    # "own_axis" is False when the user chose X, Y or Z instead of the shaft's axis
    groups = _shafts(project, faces) if ld.get("own_axis", True) else [(faces, None)]
    for group, axis in groups:
        if axis is None:
            point, direction = _origin(project, group), vector
        else:
            point, direction = axis
            if direction @ vector < 0:  # the same way round as in the saved model
                direction = -direction
        out.append(
            Load(
                LoadKind.TORQUE,
                group,
                tuple(float(c) for c in direction),
                magnitude,
                point=tuple(float(c) for c in point),
            )
        )
    return out


def make_template(project: Project, fixtures: list[Fixture], loads: list[Load]) -> dict:
    return {
        "version": VERSION,
        "fixtures": [
            {
                "kind": f.kind.value,
                "faces": [signature(project, r) for r in f.faces],
                "displacement": list(f.displacement),
                "stiffness": f.stiffness,
                "symmetry": f.symmetry,
            }
            for f in fixtures
        ],
        "loads": [
            {
                "kind": ld.kind.value,
                "faces": [signature(project, r) for r in ld.faces],
                "vector": list(ld.vector),
                "magnitude": ld.magnitude,
                "ambient": ld.ambient,
                "point": list(ld.point) if ld.point is not None else None,
                "offset": _offset(project, ld),
                "own_axis": _own_axis(project, ld),
            }
            for ld in loads
        ],
    }


def apply_template(project: Project, template: dict) -> tuple[list[Fixture], list[Load], int]:
    """The template's conditions on this model's matching faces, and how many found no
    face (left out)."""
    fixtures, loads, missed = [], [], 0
    for f in template.get("fixtures", []):
        faces = matching_faces(project, f["faces"])
        if not faces:
            missed += 1
            continue
        fixtures.append(
            Fixture(
                FixtureKind(f["kind"]),
                faces,
                tuple(None if d is None else float(d) for d in f.get("displacement", [None] * 3)),
                float(f.get("stiffness", 0.0)),
                bool(f.get("symmetry", False)),
            )
        )
    for ld in template.get("loads", []):
        faces = matching_faces(project, ld["faces"]) if ld["faces"] else []
        if ld["faces"] and not faces:
            missed += 1
            continue
        if ld["kind"] == LoadKind.TORQUE.value:
            loads += _torques(project, faces, ld)
            continue
        point = tuple(ld["point"]) if ld.get("point") is not None else None
        if ld.get("offset") is not None:  # (older files have only "point")
            point = tuple(float(c) for c in _origin(project, faces) + ld["offset"])
        loads.append(
            Load(
                LoadKind(ld["kind"]),
                faces,
                tuple(ld.get("vector", (0.0, 0.0, 0.0))),
                float(ld.get("magnitude", 0.0)),
                float(ld.get("ambient", 20.0)),
                point,
            )
        )
    return fixtures, loads, missed


def load_library(path: Path) -> dict[str, dict]:
    try:
        data = json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_library(path: Path, library: dict[str, dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with replacing(path) as tmp:
        tmp.write_text(json.dumps(library, ensure_ascii=False, indent=1), "utf-8")
