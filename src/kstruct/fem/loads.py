"""Nodal force vectors of the rotating-machinery loads: torque, bearing load, centrifugal.

Surface loads are integrated over the curved TRI6 faces (6-point rule); each distribution
is then scaled so that its nodal forces give the requested resultant exactly
(Σ (r × f)·axis = T for torque, Σ f = F for the bearing load).
"""

from __future__ import annotations

import numpy as np

from kstruct.fem import tet10
from kstruct.fem.assembly import SolverError, part_property
from kstruct.fem.mesh import FEMesh
from kstruct.geometry.face_info import common_axis
from kstruct.geometry.tessellate import faces_of
from kstruct.i18n import tr
from kstruct.model import Load, LoadKind, Material, Project


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise SolverError(tr("하중의 축 방향이 정해지지 않았습니다. 하중을 다시 추가해 주세요."))
    return v / n


def load_axis(project: Project, load: Load) -> tuple[np.ndarray, np.ndarray]:
    """(point, unit direction) of the load's axis. Bearing loads always use the axis of the
    selected cylindrical hole; torque and centrifugal loads use the axis stored on the load
    (point + vector) and fall back to a selected cylindrical face."""
    faces = [faces_of(project.part(r.part_id).shape)[r.face_index] for r in load.faces]
    from_faces = common_axis(faces) if faces else None
    if load.kind == LoadKind.BEARING:
        if from_faces is None:
            raise SolverError(
                tr("베어링 하중은 구멍(원통면)에만 줄 수 있습니다. 구멍 안쪽 면을 선택해 주세요.")
            )
        return from_faces
    if load.point is not None and any(load.vector):
        return np.asarray(load.point, dtype=float), _unit(load.vector)
    if from_faces is None:
        raise SolverError(
            tr("토크·원심력의 회전축을 정할 수 없습니다. 원통면을 고르거나 축 방향을 지정하세요.")
        )
    return from_faces


def _radial(points: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> np.ndarray:
    rel = points - origin
    return rel - np.outer(rel @ axis, axis)


def _surface(mesh: FEMesh, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points (S, 6, 3), outward area vectors n·dA (S, 6, 3)) of the integration points."""
    X = mesh.nodes[tris]
    N = tet10.tri6_shape(*tet10.TRI_POINTS.T)
    return N @ X, tet10.tri6_area_vectors(X) * tet10.TRI_WEIGHTS[:, None]


def _nodal(mesh: FEMesh, tris: np.ndarray, force: np.ndarray) -> np.ndarray:
    """(N, 3) nodal forces of the forces (S, 6, 3) at the integration points."""
    N = tet10.tri6_shape(*tet10.TRI_POINTS.T)
    f = np.zeros((mesh.n_nodes, 3))
    np.add.at(f, tris.ravel(), (N.T @ force).reshape(-1, 3))
    return f


def torque_forces(project: Project, mesh: FEMesh, load: Load) -> np.ndarray:
    """Tangential traction growing linearly with the radius (the elastic torsion shear
    distribution), scaled so the moment about the axis equals load.magnitude (N·mm).
    Positive torque follows the right-hand rule about load.vector."""
    origin, axis = load_axis(project, load)
    tris = mesh.tris[mesh.face_tris(load.faces)]
    if len(tris) == 0:
        raise SolverError(tr("하중을 줄 면이 메시에 없습니다. 메시를 다시 만들어 주세요."))
    points, vectors = _surface(mesh, tris)
    dA = np.linalg.norm(vectors, axis=2, keepdims=True)
    radial = _radial(points.reshape(-1, 3), origin, axis).reshape(points.shape)
    if float((dA[..., 0] * (radial**2).sum(axis=2)).sum()) <= 0:
        raise SolverError(tr("토크를 줄 면이 회전축 위에 있습니다. 축에서 떨어진 면을 고르세요."))
    # tangential, |cross| = r: grows with the radius
    f = _nodal(mesh, tris, dA * np.cross(axis, radial))
    moment = float((np.cross(mesh.nodes - origin, f) @ axis).sum())
    return f * (load.magnitude / moment)


def bearing_forces(project: Project, mesh: FEMesh, load: Load) -> np.ndarray:
    """Pin-in-hole load: radial pressure p = p0·cosθ on the half of the surface the other
    part presses on (zero on the other half), scaled so the resultant equals load.vector.
    In a hole that is the half facing the load direction (the pin pushes the wall
    outward); on a shaft the half facing away from it (the bearing pushes inward)."""
    origin, axis = load_axis(project, load)
    force = np.asarray(load.vector, dtype=float)
    radial_force = force - (force @ axis) * axis  # only the radial component bears
    if np.linalg.norm(radial_force) < 0.995 * np.linalg.norm(force):
        # the part along the hole axis would be dropped silently while the condition
        # list and the report still showed the full vector
        raise SolverError(
            tr(
                "베어링 하중의 방향이 구멍 축과 수직이 아닙니다. 베어링(핀)은 구멍 벽을 옆으로만 "
                "누를 수 있으므로, 축에 수직인 방향을 고르거나 축 방향 힘은 '힘' 하중으로 따로 "
                "지정하세요."
            )
        )
    direction = _unit(radial_force)
    tris = mesh.tris[mesh.face_tris(load.faces)]
    if len(tris) == 0:
        raise SolverError(tr("하중을 줄 면이 메시에 없습니다. 메시를 다시 만들어 주세요."))
    points, vectors = _surface(mesh, tris)
    dA = np.linalg.norm(vectors, axis=2, keepdims=True)
    radial = _radial(points.reshape(-1, 3), origin, axis).reshape(points.shape)
    rhat = radial / np.linalg.norm(radial, axis=2, keepdims=True)
    # into the material: away from the axis in a hole, toward it on a shaft (whose outward
    # normal points away from the axis)
    rhat = np.where((vectors * rhat).sum(axis=2, keepdims=True) > 0, -rhat, rhat)
    cos = np.maximum(rhat @ direction, 0.0)[..., None]
    denominator = float((dA * cos**2).sum())
    if denominator <= 0:
        raise SolverError(tr("베어링 하중 방향을 마주 보는 구멍 면이 없습니다."))
    p0 = np.linalg.norm(radial_force) / denominator
    f = _nodal(mesh, tris, p0 * cos * dA * rhat)
    # the mesh is not symmetric about the load direction, so the side components of the
    # cosine distribution do not cancel exactly (well under 1 %); spread that remainder
    # (and the small axial part of a slightly tilted force) over the loaded nodes so the
    # resultant equals the requested force and the reported reactions balance it
    loaded = np.linalg.norm(f, axis=1)
    error = f.sum(axis=0) - force
    f -= np.outer(loaded / loaded.sum(), error)
    return f


def centrifugal_forces(
    project: Project, mesh: FEMesh, materials: dict[int, Material], load: Load
) -> np.ndarray:
    """Body force ρ ω² r directed away from the axis, on every part."""
    origin, axis = load_axis(project, load)
    omega = load.magnitude
    X = mesh.nodes[mesh.tets]  # (E, 10, 3)
    rho = part_property(mesh, materials, "density")
    w = tet10.mass_lumped_volume(X) * rho[:, None]  # (E, 10) nodal mass
    radial = _radial(X.reshape(-1, 3), origin, axis).reshape(X.shape)
    f = np.zeros((mesh.n_nodes, 3))
    np.add.at(f, mesh.tets.ravel(), (w[:, :, None] * omega**2 * radial).reshape(-1, 3))
    return f


def rigid_face_forces(
    mesh: FEMesh, refs: list, force: np.ndarray, moment: np.ndarray, point=None
) -> np.ndarray:
    """Nodal forces on the faces that add up to `force` and, about `point` (default: the
    faces' centroid), to `moment` — the load a rigid fitting bolted to those faces would
    pass on.

    Each node takes the share w_i of its area (TRI6 consistent weights): the force part
    is w_i F / Σw, the moment part w_i (a × r_i) with r_i from the centroid and
    a = J⁻¹ M, J = Σ w_i (|r_i|² I − r_i r_iᵀ). That reproduces M exactly, gives zero net
    force, and is the linear (bending / torsion) distribution of beam theory.
    """
    tris = mesh.tris[mesh.face_tris(refs)]
    if len(tris) == 0:
        raise SolverError(tr("하중을 줄 면이 메시에 없습니다. 메시를 다시 만들어 주세요."))
    weights, _, _ = tet10.tri6_load_weights(mesh.nodes[tris])
    w = np.zeros(mesh.n_nodes)
    np.add.at(w, tris.ravel(), weights.ravel())
    nodes = np.flatnonzero(w)
    w = w[nodes]
    x = mesh.nodes[nodes]
    centroid = (w[:, None] * x).sum(axis=0) / w.sum()
    total_moment = np.asarray(moment, dtype=float).copy()
    if point is not None:  # a force acting away from the faces adds (P - c) x F
        total_moment += np.cross(np.asarray(point, dtype=float) - centroid, force)
    f = np.zeros((mesh.n_nodes, 3))
    f[nodes] = np.outer(w / w.sum(), force)
    if np.any(total_moment):
        r = x - centroid
        J = (w[:, None, None] * ((r * r).sum(axis=1)[:, None, None] * np.eye(3)
             - r[:, :, None] * r[:, None, :])).sum(axis=0)  # fmt: skip
        if np.linalg.cond(J) > 1e12:
            raise SolverError(
                tr("고른 면이 한 줄로 늘어서 있어 모멘트를 전달할 수 없습니다. 넓은 면을 고르세요.")
            )
        a = np.linalg.solve(J, total_moment)
        f[nodes] += w[:, None] * np.cross(a, r)
    return f
