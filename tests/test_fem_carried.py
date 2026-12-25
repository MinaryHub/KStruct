"""Things that are only a load (people, boxes, machines): rigid bodies whose weight goes
into the structure through the faces they stand on (fem/carried.py).

Theory: a cantilever under a uniform load over part of its length; the pressure under a
footing that cannot pull (a triangle over 3(B/2 - e) once the load leaves the middle
third; it topples when the load leaves the footing); a beam with a mass and its rotary
inertia on it.
"""

import numpy as np
import pytest
from scipy.linalg import eigh

from kstruct import standards
from kstruct.fem import SolverError, generate_mesh, solve_static
from kstruct.fem.carried import _bed, _settle, analysis_project, misused, riding
from kstruct.fem.contact import ContactSolver
from kstruct.fem.modal import solve_modal
from kstruct.fem.static import solve_cases
from kstruct.geometry.assembly import reconnect
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import (
    GRAVITY,
    AnalysisKind,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Floor,
    Load,
    LoadKind,
    Part,
    Project,
)

L, B, T = 400.0, 80.0, 8.0
E, RHO = 210_000.0, 7.85e-9
INERTIA = B * T**3 / 12


def _shelf(*boxes) -> Project:
    """A cantilever plate, fixed at x = 0, with boxes (x, y, z, dx, dy, dz, kg) on it."""
    project = Project(parts=[Part(0, "shelf", _box(0, 0, 0, L, B, T), "s235")])
    for i, (x, y, z, dx, dy, dz, kg) in enumerate(boxes, 1):
        project.parts.append(
            Part(i, f"box {i}", _box(x, y, z, dx, dy, dz), None, mass=kg, weight_only=True)
        )
    project.connections = reconnect(project)
    end = FaceRef(0, face_at(project.parts[0].shape, (0, B / 2, T / 2)))
    project.fixtures = [Fixture(FixtureKind.FIXED, [end])]
    project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
    return project


def _solve(project, quality="coarse"):
    mesh = generate_mesh(project, quality)
    materials = standards.part_materials(analysis_project(project))
    return mesh, materials, solve_static(project, mesh, materials)


def test_a_box_on_a_shelf_bends_it_like_its_weight():
    kg = 20.0
    project = _shelf((250, 10, T, 100, 60, 150, kg))
    assert [c.kind for c in project.connections] == [ConnectionKind.CONTACT]  # it just stands
    mesh, _, result = _solve(project)
    assert mesh.nodes[:, 2].max() < T + 1e-6  # the box is not meshed
    weight, own = kg * 9.80665, RHO * B * T * GRAVITY
    x = np.linspace(250, 350, 2001)
    tip = np.trapezoid(weight / 100 * x**2 * (3 * L - x) / (6 * E * INERTIA), x)
    tip += own * L**4 / (8 * E * INERTIA)
    end = mesh.nodes[:, 0] > L - 1e-6
    assert -result.displacement[end, 2].mean() == pytest.approx(tip, rel=0.03)
    assert result.reactions[0][2] == pytest.approx(weight + own * L, rel=2e-3)
    # the picture of the box goes along with what it stands on
    ((ids, moved),) = riding(analysis_project(project), mesh, result.displacement)
    assert ids == (1,)
    under = np.abs(mesh.nodes[:, 0] - 300) < 20
    assert moved[2] == pytest.approx(result.displacement[under, 2].mean(), rel=0.05)


def test_an_off_centre_box_presses_like_a_footing_that_cannot_pull():
    project = analysis_project(_shelf((100, 0, T, 120, 80, 10, 10.0)))
    mesh = generate_mesh(project, "coarse")
    bed = _bed(mesh, project.carried[0])
    assert bed.area.sum() == pytest.approx(120 * 80, rel=1e-3)
    push, about = np.array([0.0, 0.0, -100.0]), np.array([160.0, 40.0, T])
    e = 40.0  # outside the middle third (20), inside the box (60)
    forces = _settle(bed, push, np.cross([e, 0, 0], push), about)
    assert forces.sum(axis=0) == pytest.approx(push, abs=1e-6)
    assert -((bed.points[:, 0] - 160) * forces[:, 2]).sum() == pytest.approx(100 * e, rel=1e-6)
    pressure = -forces[:, 2] / bed.area
    assert pressure.min() >= -1e-12  # it only pushes
    wide = 3 * (60 - e)
    assert pressure.max() == pytest.approx(2 * 100 / (80 * wide), rel=0.08)
    assert np.ptp(bed.points[pressure > 1e-9, 0]) == pytest.approx(wide, rel=0.1)
    assert _settle(bed, push, np.cross([61.0, 0, 0], push), about) is None  # topples


def test_a_box_that_would_fall_off_is_reported_by_name():
    with pytest.raises(SolverError, match="box 1"):
        _solve(_shelf((360, 10, T, 120, 60, 40, 5.0)))  # 40 of 120 mm on the shelf


def test_a_box_on_a_box_counts_with_the_one_below():
    project = _shelf((250, 10, T, 100, 60, 50, 6.0), (260, 20, T + 50, 60, 40, 30, 4.0))
    (body,) = analysis_project(project).carried
    assert body.mass == pytest.approx(10e-3)  # t
    _, _, result = _solve(project)
    own = RHO * B * T * L * GRAVITY
    assert result.reactions[0][2] == pytest.approx(10 * 9.80665 + own, rel=2e-3)


def test_a_box_shakes_with_the_shelf():
    project = _shelf((360, 0, T, 40, 80, 100, 5.0))
    project.connections[0].kind = ConnectionKind.BONDED
    project.analysis = AnalysisKind.MODAL
    mesh = generate_mesh(project, "coarse")
    materials = standards.part_materials(analysis_project(project))
    frequency = solve_modal(project, mesh, materials, 1).frequencies[0]
    # Euler–Bernoulli elements with the box's mass and rotary inertia at x = 380
    n = 60
    h = L / n
    K, M = np.zeros((2 * n + 2,) * 2), np.zeros((2 * n + 2,) * 2)
    k = (E * INERTIA / h**3) * np.array(
        [
            [12, 6 * h, -12, 6 * h],
            [6 * h, 4 * h * h, -6 * h, 2 * h * h],
            [-12, -6 * h, 12, -6 * h],
            [6 * h, 2 * h * h, -6 * h, 4 * h * h],
        ]
    )
    m = (RHO * B * T * h / 420) * np.array(
        [
            [156, 22 * h, 54, -13 * h],
            [22 * h, 4 * h * h, 13 * h, -3 * h * h],
            [54, 13 * h, 156, -22 * h],
            [-13 * h, -3 * h * h, -22 * h, 4 * h * h],
        ]
    )
    for i in range(n):
        s = slice(2 * i, 2 * i + 4)
        K[s, s] += k
        M[s, s] += m
    at, box = round(380 / h), 5e-3
    M[2 * at, 2 * at] += box
    M[2 * at + 1, 2 * at + 1] += box * ((T / 2 + 50) ** 2 + (40**2 + 100**2) / 12)
    theory = np.sqrt(eigh(K[2:, 2:], M[2:, 2:], eigvals_only=True)[0]) / (2 * np.pi)
    assert frequency == pytest.approx(theory, rel=0.03)


def test_what_a_thing_cannot_be_used_for_is_named():
    project = _shelf((250, 10, T, 100, 60, 150, 20.0))
    assert misused(project) == []
    project.parts[1].mass = None  # no weight, no material
    assert [kind for kind, _ in misused(project)] == ["mass"]
    project.parts[1].mass = 5.0
    top = FaceRef(1, face_at(project.parts[1].shape, (300, 40, T + 150)))
    project.fixtures.append(Fixture(FixtureKind.FIXED, [top]))
    assert [kind for kind, _ in misused(project)] == ["fixed"]


def _table(size=400.0, height=300.0, leg=30.0, kg=60.0) -> Project:
    """A thin top on four slender legs that stand on a rough floor, a weight on it: the
    legs bow out and slip a little."""
    far, deep, top = size - leg, size / 2 - leg, size / 66
    project = Project()
    for i, (x, y) in enumerate(((0, 0), (far, 0), (0, deep), (far, deep))):
        project.parts.append(Part(i, f"leg {i}", _box(x, y, 0, leg, leg, height), "s235"))
    project.parts.append(Part(4, "top", _box(0, 0, height, size, size / 2, top), "s235"))
    thing = _box(0.4 * size, 0.15 * size, height + top, 0.2 * size, 0.2 * size, 80)
    project.parts.append(Part(5, "weight", thing, None, mass=kg, weight_only=True))
    project.connections = reconnect(project)
    project.floor = Floor(0.0, 0.3)
    project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
    return project


def test_table_on_a_rough_floor_is_in_equilibrium():
    project = _table()
    mesh = generate_mesh(project, "coarse")
    materials = standards.part_materials(analysis_project(project))
    (result,) = solve_cases(project, mesh, materials)
    assert result.contact_converged
    volume = 4 * 30 * 30 * 300 + 400 * 200 * 400 / 66
    weight = 60 * 9.80665 + volume * RHO * GRAVITY
    assert result.floor_reaction[2] == pytest.approx(weight, rel=1e-3)
    assert np.hypot(*result.floor_reaction[:2]) < 1e-3 * weight  # nothing pushes sideways
    assert result.floor_margin == pytest.approx(0.5, abs=0.03)  # pressed in the middle
    # no leg sinks into the floor
    assert (mesh.nodes[:, 2] + result.displacement[:, 2]).min() > -1e-4


def test_legs_on_a_rough_floor_obey_the_laws_of_contact_and_friction(monkeypatch):
    """The state found on the few contact points (ContactPoints: a Newton iteration on
    those alone) checked against the laws themselves, from the equilibrium of the whole
    model: the floor only pushes, nothing goes through it, no point holds more than μN,
    and a point that slides is held back against the way it goes."""
    last = {}
    solve = ContactSolver.solve

    def kept(self, f, *args, **kwargs):
        u, K_c = solve(self, f, *args, **kwargs)
        last.update(solver=self, f=f, u=u)
        return u, K_c

    monkeypatch.setattr(ContactSolver, "solve", kept)
    project = _table(size=100.0, height=40.0, leg=12.0, kg=20.0)
    mesh = generate_mesh(project, "coarse")
    materials = standards.part_materials(analysis_project(project))
    (result,) = solve_cases(project, mesh, materials)
    assert result.contact_converged
    solver, u = last["solver"], last["u"]
    force = solver.K @ u - last["f"]
    (floor,) = solver.contacts
    x, y, z = floor.dofs[:, 0], floor.dofs[:, 1], floor.dofs[:, 2]
    push, hold = force[z], np.column_stack([force[x], force[y]])
    most = push.max()
    slid = np.column_stack([u[x], u[y]])
    size = np.abs(u).max()
    assert push.min() > -1e-3 * most  # it never pulls
    assert (floor.gap0 + u[z]).min() > -1e-3 * size  # nothing goes through it
    lifted = floor.gap0 + u[z] > 1e-3 * size
    assert lifted.any() and np.abs(push[lifted]).max() < 1e-3 * most
    grip = 0.3 * np.maximum(push, 0.0)
    held = np.linalg.norm(hold, axis=1)
    assert (held <= grip + 2e-3 * most).all()
    sliding = (np.linalg.norm(slid, axis=1) > 0.02 * size) & (push > 0.05 * most)
    assert sliding.any()
    along = np.einsum("ij,ij->i", hold[sliding], slid[sliding])
    along /= held[sliding] * np.linalg.norm(slid[sliding], axis=1)
    assert along.max() < -0.99
    assert held[sliding] == pytest.approx(grip[sliding], abs=2e-3 * most)
