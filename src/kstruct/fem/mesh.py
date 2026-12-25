"""Volume meshing with Netgen (quadratic tetrahedra, TET10).

Netgen bundles its own OpenCASCADE build, so OCP shapes cannot be passed directly.
Each part is handed over as a STEP file. Netgen numbers faces in the same order as
geometry.faces_of() (verified in tests), so surface triangles map straight back to FaceRef.

Node orderings (Netgen = VTK conventions):
  TET10 midside nodes 4..9 sit on edges (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
  TRI6  midside nodes 3..5 sit on edges (1,2) (0,2) (0,1)
"""

from __future__ import annotations

import multiprocessing
import os
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from kstruct.geometry.samples import write_step
from kstruct.geometry.tessellate import bounding_diagonal
from kstruct.i18n import tr, tr_data
from kstruct.model import FaceRef, Project

MESH_TIMEOUT = 600  # seconds per part before the meshing process is killed
MAX_WORKERS = 4  # meshing processes (parts are meshed in parallel)
WORKER_TASKS = 20  # meshes per worker process before it is replaced (Netgen memory)


@dataclass(frozen=True)
class MeshPreset:
    divisions: float  # model diagonal / global element size
    grading: float  # Netgen size grading (smaller = smoother transitions, more elements)
    layers: int  # elements wanted through a wall: local size <= thickness / layers
    # long thin parts (a 1 m square tube with a 3 mm wall) would need hundreds of thousands
    # of nodes at that size: past this many the elements get longer, up to `longest` times
    # the thickness. One quadratic element through the wall still bends as theory says
    # (tube and plate: 0.5 % in deflection, 2 % in stress at 5 x the thickness).
    budget: int  # nodes
    longest: float


MESH_PRESETS = {
    "coarse": MeshPreset(10.0, 0.3, 1, 25_000, 6.0),
    "normal": MeshPreset(20.0, 0.3, 2, 60_000, 5.0),
    "fine": MeshPreset(30.0, 0.25, 3, 120_000, 3.5),
    "very_fine": MeshPreset(40.0, 0.2, 4, 240_000, 2.5),
}
NODES_PER_AREA = 7.3  # nodes ~ this x wall surface / (element size)², measured


class MeshingError(Exception):
    pass


@dataclass
class FEMesh:
    nodes: np.ndarray  # (N, 3) float
    tets: np.ndarray  # (E, 10) int, 0-based
    tet_part: np.ndarray  # (E,) part id
    tris: np.ndarray  # (S, 6) int, boundary triangles, 0-based
    tri_part: np.ndarray  # (S,) part id
    tri_face: np.ndarray  # (S,) B-rep face index within the part
    notes: list[str] = field(default_factory=list)  # what the sizing did (shown in step 5)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def face_tris(self, refs: list[FaceRef]) -> np.ndarray:
        """Indices of boundary triangles lying on any of the given faces."""
        mask = np.zeros(len(self.tris), dtype=bool)
        for ref in refs:
            mask |= (self.tri_part == ref.part_id) & (self.tri_face == ref.face_index)
        return np.flatnonzero(mask)

    def face_nodes(self, refs: list[FaceRef]) -> np.ndarray:
        return np.unique(self.tris[self.face_tris(refs)])

    def part_nodes(self, part_id: int) -> np.ndarray:
        return np.unique(self.tets[self.tet_part == part_id])


def _mesh_shape(
    step_path: Path,
    maxh: float,
    face_maxh: dict[int, float] | None = None,
    grading=0.3,
    light: bool = False,
):
    from netgen.occ import OCCGeometry

    geo = OCCGeometry(str(step_path))
    if face_maxh:
        # per-face sizes only take effect when the geometry is rebuilt from the shape
        # after setting them (setting them on geo.shape alone is ignored)
        shape = geo.shape
        faces = shape.faces  # same order as geometry.faces_of (checked by tests)
        for index, h in face_maxh.items():
            if 0 <= index < len(faces):
                faces[index].maxh = float(h)
        geo = OCCGeometry(shape)
    # edges close to each other (both sides of a wall) are refined too, except when the
    # mesh has to stay small: along a tube they cost ten times the nodes for nothing
    close = {} if light else {"closeedgefac": 2.0}
    mesh = geo.GenerateMesh(maxh=maxh, grading=grading, **close)
    mesh.SecondOrder()
    # copy: Coordinates() is a view into netgen memory, freed with the mesh object
    nodes = np.array(mesh.Coordinates(), dtype=float, copy=True)
    tets = mesh.Elements3D().NumPy()["nodes"].astype(np.int64) - 1
    surf = mesh.Elements2D().NumPy()
    tris = surf["nodes"].astype(np.int64) - 1
    faces = surf["index"].astype(np.int64) - 1
    return nodes, tets, tris, faces


def _warm_up() -> None:
    """Worker initializer: import Netgen now, not when the first mesh is wanted."""
    import netgen.occ  # noqa: F401


_pool = None  # spawned worker processes, kept between meshings
_pool_size = 0
_pool_lock = threading.Lock()


def _get_pool(workers: int):
    """The kept worker pool, made (or made bigger) on demand. Starting a process and
    importing Netgen took 1.4 s of a 3 s mesh; a pool kept alive pays that once."""
    global _pool, _pool_size
    with _pool_lock:
        if _pool is None or _pool_size < workers:
            _drop_pool_locked()
            _pool = multiprocessing.get_context("spawn").Pool(
                workers, initializer=_warm_up, maxtasksperchild=WORKER_TASKS
            )
            _pool_size = workers
        return _pool


def _drop_pool_locked() -> None:
    global _pool, _pool_size
    if _pool is not None:
        _pool.terminate()
        _pool.join()
    _pool, _pool_size = None, 0


def drop_pool() -> None:
    """Kill the worker processes (after a timeout, a cancel or an error: a worker may be
    stuck in Netgen)."""
    with _pool_lock:
        _drop_pool_locked()


def prewarm() -> None:
    """Start a meshing worker in the background so that the first mesh does not wait for
    a process and the Netgen import (called once the main window is up)."""
    if os.environ.get("KSTRUCT_INPROCESS_MESH") != "1":
        workers = max(1, min(os.cpu_count() or 1, 2))  # two: assemblies are common
        threading.Thread(target=_get_pool, args=(workers,), daemon=True).start()


def _mesh_all(
    steps: list[Path],
    maxh: float,
    names: list[str],
    face_maxh=None,
    grading=0.3,
    check: Callable[[], None] | None = None,
    light: bool = False,
):
    """Mesh every part in worker processes (in parallel for assemblies).

    Netgen occasionally deadlocks inside its own thread pool; a separate process can be
    killed after MESH_TIMEOUT seconds and retried once, instead of freezing the app.
    `check` is polled while waiting and may raise (the user cancelled); the worker
    processes are then killed. Set KSTRUCT_INPROCESS_MESH=1 to mesh in this process
    (debugging).
    """
    face_maxh = face_maxh or [None] * len(steps)
    if os.environ.get("KSTRUCT_INPROCESS_MESH") == "1":
        return [
            _mesh_or_raise(step, maxh, name, fh, grading, light)
            for step, name, fh in zip(steps, names, face_maxh, strict=True)
        ]
    workers = max(1, min(len(steps), os.cpu_count() or 1, MAX_WORKERS))
    for attempt in (1, 2):
        pool = _get_pool(workers)
        ok = False
        try:
            jobs = [
                pool.apply_async(_mesh_shape, (str(step), maxh, fh, grading, light))
                for step, fh in zip(steps, face_maxh, strict=True)
            ]
            results = []
            deadline = time.monotonic() + MESH_TIMEOUT
            for job, name in zip(jobs, names, strict=True):
                try:
                    results.append(_wait(job, deadline, check))
                except multiprocessing.TimeoutError:
                    if attempt == 2:
                        raise MeshingError(
                            tr(
                                "'{name}' 부품의 메시 생성이 {minutes}분 안에 끝나지 않았습니다. "
                                "메시 품질을 '거침'이나 '보통'으로 바꿔 보세요.",
                                name=name,
                                minutes=MESH_TIMEOUT // 60,
                            )
                        ) from None
                    raise _Retry from None
                except _Stop as stop:  # check() raised: pass its exception on untouched
                    raise stop.error from None
                except Exception as e:  # netgen raises plain Exception
                    raise MeshingError(
                        tr("'{name}' 부품의 메시 생성에 실패했습니다: {e}", name=name, e=e)
                    ) from e
            ok = True
            return results
        except _Retry:
            continue
        finally:
            if not ok:  # a worker may still be busy in (or stuck inside) Netgen
                drop_pool()
    raise AssertionError("unreachable")


class _Retry(Exception):
    pass


class _Stop(Exception):
    def __init__(self, error: BaseException) -> None:
        self.error = error


def _wait(job, deadline: float, check: Callable[[], None] | None):
    """job.get() until the deadline, calling check() (which may raise) a few times a
    second so a cancel does not wait for Netgen."""
    while True:
        if check is not None:
            try:
                check()
            except Exception as e:
                raise _Stop(e) from e
        left = deadline - time.monotonic()
        if left <= 0:
            raise multiprocessing.TimeoutError
        try:
            return job.get(timeout=min(left, 0.25))
        except multiprocessing.TimeoutError:
            continue


def _mesh_or_raise(
    step: Path, maxh: float, name: str, face_maxh=None, grading=0.3, light: bool = False
):
    try:
        return _mesh_shape(step, maxh, face_maxh, grading, light)
    except Exception as e:  # netgen raises plain Exception
        raise MeshingError(
            tr("'{name}' 부품의 메시 생성에 실패했습니다: {e}", name=name, e=e)
        ) from e


def _light(preset: MeshPreset, areas: np.ndarray, walls: np.ndarray, maxh: float) -> float:
    """How many times longer than thickness / layers the elements of the thin walls should
    be to keep the mesh within the preset's budget (1: it fits as it is)."""
    sizes = np.minimum(walls / preset.layers, maxh)
    nodes = NODES_PER_AREA * float((areas / sizes**2).sum())
    if len(areas) == 0 or nodes <= preset.budget:
        return 1.0
    return float(min(np.sqrt(nodes / preset.budget), preset.longest * preset.layers))


class Sizing(NamedTuple):
    maxh: float  # global element size
    per_part: list[dict[int, float]]  # per visible part, the faces that get a smaller size
    notes: list[str]  # for the user
    longer: float  # > 1: thin walls got elements this much longer than usual


def face_sizes(project: Project, quality: str | None = None) -> Sizing:
    """Global element size and the faces that get a smaller size: thin walls (preset.layers
    elements through the thickness, unless that makes too many) and the user's refinements."""
    from kstruct.geometry.face_info import face_info
    from kstruct.geometry.tessellate import faces_of
    from kstruct.geometry.thickness import face_thickness

    preset = MESH_PRESETS[quality or project.mesh_quality]
    parts = [p for p in project.parts if p.visible and not p.weight_only]
    diag = max(bounding_diagonal(p.shape) for p in parts)
    maxh = diag / preset.divisions
    per_part, notes = [], []
    thin = []  # per part {face: thickness}
    areas, walls = [], []
    for part in parts:
        thin.append(
            {i: t for i, t in face_thickness(part.shape).items() if t < maxh * preset.layers}
        )
        faces = faces_of(part.shape) if thin[-1] else []
        areas += [face_info(faces[i]).area for i in thin[-1]]
        walls += list(thin[-1].values())
    longer = _light(preset, np.array(areas), np.array(walls), maxh)
    same: dict[tuple, tuple[list[str], dict]] = {}  # parts with the same note share it
    for part, thickness in zip(parts, thin, strict=True):
        sizes = {
            i: max(min(t / preset.layers * longer, maxh), 1e-3 * diag) for i, t in thickness.items()
        }
        if sizes:
            low, high = f"{min(thickness.values()):.3g}", f"{max(thickness.values()):.3g}"
            values = dict(
                thickness=low if low == high else f"{low}~{high}",
                n=len(thickness),
                size=min(sizes.values()),
                layers=preset.layers,
            )
            key = (values["thickness"], values["n"], f"{values['size']:.3g}")
            same.setdefault(key, ([], values))[0].append(tr_data(part.name))
        for r in project.mesh_refinements:
            for ref in r.faces:
                if ref.part_id == part.id:
                    sizes[ref.face_index] = min(sizes.get(ref.face_index, maxh), r.size)
        per_part.append(sizes)
    for names, values in same.values():
        more = tr(" 외 {n}개", n=len(names) - 2) if len(names) > 3 else ""
        listed = ", ".join(names if len(names) <= 3 else names[:2]) + more
        prefix = f"{listed}: " if len(parts) > 1 else ""
        notes.append(
            tr(
                "{prefix}얇은 부분(두께 약 {thickness} mm) {n}개 면의 "
                "요소를 {size:.3g} mm로 줄여 두께 방향으로 {layers}개 이상 "
                "넣었습니다.",
                prefix=prefix,
                **values,
            )
            if longer == 1.0
            else tr(
                "{prefix}길고 얇은 부품이라(두께 약 {thickness} mm) 면 방향으로 긴 {size:.3g} mm "
                "요소를 썼습니다. 휨과 처짐은 이론과 1~2 % 안에서 맞습니다. 구멍이나 "
                "모서리 둘레의 응력을 자세히 보려면 그 면을 골라 더 세밀하게 나누세요.",
                prefix=prefix,
                **values,
            )
        )
    if project.mesh_refinements:
        n = sum(len(r.faces) for r in project.mesh_refinements)
        notes.append(tr("사용자가 지정한 면 {n}개에 더 작은 요소를 썼습니다.", n=n))
    return Sizing(maxh, per_part, notes, longer)


def generate_mesh(
    project: Project, quality: str | None = None, check: Callable[[], None] | None = None
) -> FEMesh:
    """`check` is polled while the parts are meshed and may raise to abandon the job."""
    quality = quality or project.mesh_quality
    preset = MESH_PRESETS[quality]
    parts = [p for p in project.parts if p.visible and not p.weight_only]
    if not parts:
        raise MeshingError(tr("메시를 만들 부품이 없습니다."))
    maxh, per_part, notes, longer = face_sizes(project, quality)

    nodes, tets, tet_part, tris, tri_part, tri_face = [], [], [], [], [], []
    offset = 0
    with tempfile.TemporaryDirectory() as tmp:
        steps = [write_step(p.shape, Path(tmp) / f"part{p.id}.step") for p in parts]
        meshes = _mesh_all(
            steps, maxh, [p.name for p in parts], per_part, preset.grading, check, longer > 1
        )
        for part, (n, t, s, f) in zip(parts, meshes, strict=True):
            if len(t) == 0:
                raise MeshingError(tr("'{name}' 부품의 메시 생성에 실패했습니다.", name=part.name))
            nodes.append(n)
            tets.append(t + offset)
            tet_part.append(np.full(len(t), part.id))
            tris.append(s + offset)
            tri_part.append(np.full(len(s), part.id))
            tri_face.append(f)
            offset += len(n)

    return FEMesh(
        nodes=np.vstack(nodes),
        tets=np.vstack(tets),
        tet_part=np.concatenate(tet_part),
        tris=np.vstack(tris),
        tri_part=np.concatenate(tri_part),
        tri_face=np.concatenate(tri_face),
        notes=notes,
    )
