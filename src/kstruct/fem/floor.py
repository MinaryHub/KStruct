"""Rigid support planes: the floor (model.Floor, z = height facing up) and upright walls
(model.Wall, x or y = position facing the parts).

In the strength analysis a plane is a contact like the ones between parts
(fem/contact.py), only with a master surface that does not move: every surface node near
the plane is paired with the plane, the gap is g = g0 + n·u, and the pair carries a stiff
spring while it presses and none when it lifts off. With a friction coefficient the pairs
also hold sideways (Coulomb, return mapping) exactly like a friction contact. A ContactSet
with zero master coefficients therefore needs nothing new in the solver.

A wall the parts are attached to (bolted or glued, Wall.attached) holds the touching
surface fixed in every analysis, like a fixed support.

Vibration, buckling and the vibration response are linear: there the nodes that touch a
plane they lean on are held (in all directions with friction, along the normal without),
the same simplification as treating contacts between parts as bonded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kstruct.fem.constraints import ConstraintError
from kstruct.fem.mesh import FEMesh
from kstruct.i18n import tr, tr_data
from kstruct.model import Project

SEARCH = 0.5  # nodes within this share of an element edge of the plane may touch it
TOUCH = 1e-4  # a node within this share of an element edge of the plane touches it
# deeper than this share of an element edge behind the plane: the part goes through it
THROUGH = 0.05


class FloorError(ConstraintError):
    pass


@dataclass(frozen=True)
class Plane:
    """A support plane: x[axis] = level, the parts on the side sign·(x[axis] − level) ≥ 0."""

    axis: int
    level: float
    sign: int
    friction: float
    attached: bool
    wall: int | None  # index in project.walls; None = the floor

    @property
    def normal(self) -> np.ndarray:
        n = np.zeros(3)
        n[self.axis] = self.sign
        return n

    @property
    def tangents(self) -> tuple[int, int]:
        return tuple(a for a in range(3) if a != self.axis)


def planes(project: Project) -> list[Plane]:
    """The floor (first, when there is one), then the walls in their order."""
    out = []
    if project.floor is not None:
        out.append(Plane(2, project.floor.height, 1, project.floor.friction, False, None))
    for i, w in enumerate(getattr(project, "walls", [])):
        out.append(Plane(w.axis, w.position, 1 if w.side >= 0 else -1, w.friction, w.attached, i))
    return out


def floor_plane(project: Project) -> Plane | None:
    found = [p for p in planes(project) if p.wall is None]
    return found[0] if found else None


@dataclass
class FloorNodes:
    nodes: np.ndarray  # surface nodes near the plane
    gap: np.ndarray  # (n,) mm in front of the plane, never negative
    edge: float  # mean surface element edge (mm)

    @property
    def touching(self) -> np.ndarray:
        return self.nodes[self.gap <= TOUCH * self.edge]


def _edge(mesh: FEMesh) -> float:
    corners = mesh.nodes[mesh.tris[:, :3]]
    return float(np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1).mean())


def plane_nodes(project: Project, mesh: FEMesh, plane: Plane) -> FloorNodes:
    """The surface nodes on or just in front of the plane. A part that goes through it is
    an error (it would be pushed out with a huge force)."""
    edge = _edge(mesh)
    surface = np.unique(mesh.tris)
    gap = plane.sign * (mesh.nodes[surface, plane.axis] - plane.level)
    behind = gap < -THROUGH * edge
    if behind.any():
        pids = np.unique(mesh.tri_part[np.isin(mesh.tris, surface[behind]).any(axis=1)])
        names = ", ".join(tr_data(project.part(int(p)).name) for p in pids)
        if plane.wall is None:
            text = tr(
                "부품이 바닥 아래로 들어가 있습니다: {names}. 1단계에서 부품을 바닥 위로 "
                "옮기거나 '바닥 높이를 가장 낮은 점에 맞추기'를 누르세요.",
                names=names,
            )
        else:
            text = tr(
                "부품이 벽 안으로 들어가 있습니다: {names}. 1단계에서 부품을 벽 앞으로 "
                "옮기거나 벽 위치를 고치세요.",
                names=names,
            )
        raise FloorError(text)
    near = gap <= SEARCH * edge
    return FloorNodes(surface[near], np.maximum(gap[near], 0.0), edge)


def floor_nodes(project: Project, mesh: FEMesh) -> FloorNodes | None:
    """The surface nodes on or just above the floor (None: no floor)."""
    plane = floor_plane(project)
    if plane is None or len(mesh.tris) == 0:
        return None
    return plane_nodes(project, mesh, plane)


def plane_contact(project: Project, mesh: FEMesh, plane: Plane, fixed: np.ndarray | None = None):
    """ContactSet of a plane the parts lean on, or None when it touches nothing that can
    move (nothing near it, or only fixed nodes there)."""
    from kstruct.fem.contact import ContactSet

    found = plane_nodes(project, mesh, plane)
    nodes, gap = found.nodes, found.gap
    if fixed is not None and len(nodes):
        free = ~fixed[nodes * 3 + plane.axis]
        nodes, gap = nodes[free], gap[free]
    if len(nodes) == 0:
        return None
    n = len(nodes)
    own = nodes[:, None] * 3 + np.arange(3)
    # the 18 "master" slots point at the node's own DOFs with zero coefficients: the plane
    # does not move
    dofs = np.hstack([own, np.tile(own, (1, 6))])
    coefs = np.zeros((n, 21))
    coefs[:, plane.axis] = plane.sign  # g = g0 + n·u (n: the plane's normal)
    tcoefs = np.zeros((n, 2, 21))
    t1, t2 = plane.tangents
    tcoefs[:, 0, t1] = 1.0
    tcoefs[:, 1, t2] = 1.0
    tol = 1e-6 * found.edge
    return ContactSet(
        dofs,
        coefs,
        gap.copy(),
        gap <= TOUCH * found.edge,
        tol,
        friction=max(float(plane.friction), 0.0),
        tcoefs=tcoefs,
        place=mesh.nodes[nodes],
    )


def plane_contacts(project: Project, mesh: FEMesh, fixed: np.ndarray | None = None) -> list:
    """[(plane, ContactSet)] of every plane the parts lean on (not the attached walls)
    that touches something that can move."""
    if len(mesh.tris) == 0:
        return []
    out = []
    for plane in planes(project):
        if plane.attached:
            continue
        cs = plane_contact(project, mesh, plane, fixed)
        if cs is not None:
            out.append((plane, cs))
    return out


def floor_contact(project: Project, mesh: FEMesh, fixed: np.ndarray | None = None):
    """ContactSet of the floor (None: no floor or it touches nothing that can move)."""
    plane = floor_plane(project)
    if plane is None or len(mesh.tris) == 0:
        return None
    return plane_contact(project, mesh, plane, fixed)


def attached_dofs(project: Project, mesh: FEMesh) -> dict[int, np.ndarray]:
    """{wall index: DOFs} the attached walls hold (every direction of the touching nodes)."""
    out = {}
    if len(mesh.tris) == 0:
        return out
    for plane in planes(project):
        if plane.attached:
            nodes = plane_nodes(project, mesh, plane).touching
            out[plane.wall] = (nodes[:, None] * 3 + np.arange(3)).ravel()
    return out


def floor_held_dofs(project: Project, mesh: FEMesh) -> np.ndarray:
    """DOFs the planes the parts lean on hold in a linear analysis (vibration, buckling):
    the touching nodes along the normal, and sideways as well when there is friction."""
    held = [np.zeros(0, dtype=int)]
    if len(mesh.tris) == 0:
        return held[0]
    for plane in planes(project):
        if plane.attached:
            continue
        nodes = plane_nodes(project, mesh, plane).touching
        axes = np.arange(3) if plane.friction > 0 else np.array([plane.axis])
        held.append((nodes[:, None] * 3 + axes).ravel())
    return np.unique(np.concatenate(held))


def touches_floor(project: Project, mesh: FEMesh) -> bool:
    """True when some part touches a support plane (the floor or a wall)."""
    if len(mesh.tris) == 0:
        return False
    return any(len(plane_nodes(project, mesh, p).touching) for p in planes(project))


def tipping_margin(points: np.ndarray, push: np.ndarray) -> float | None:
    """How far inside its footprint a structure presses on the floor: distance of the
    centre of pressure from the nearest edge of the convex hull of the contact points,
    relative to the footprint's width across that edge (0.5: in the middle, 0: about to
    topple over the edge). points (n, 2) mm, push (n,) N upward; None: no footprint."""
    from scipy.spatial import ConvexHull, QhullError

    total = push.sum()
    if total <= 0 or len(points) < 3:
        return None
    try:
        hull = ConvexHull(points)
    except QhullError:  # the points lie on one line
        return None
    centre = push @ points / total
    normals, offsets = hull.equations[:, :2], hull.equations[:, 2]  # n·x + c <= 0 inside
    width = -(points @ normals.T + offsets).min(axis=0)
    return float((-(normals @ centre + offsets) / np.maximum(width, 1e-12)).min())


def describe_plane(project: Project, plane: Plane) -> str:
    """Short name of a plane for messages: 바닥 / 벽 1 …"""
    if plane.wall is None:
        return tr("바닥")
    return tr("벽 {n}", n=plane.wall + 1)
