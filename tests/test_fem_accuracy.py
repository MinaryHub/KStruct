"""Force and heat balances, stress recovery and curved faces: results that once were wrong
while everything looked fine."""

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from kstruct.fem import SolverError, generate_mesh, solve_static
from kstruct.fem.modal import solve_modal
from kstruct.fem.nonlinear import solve_nonlinear
from kstruct.fem.thermal import solve_thermal
from kstruct.geometry.contacts import find_touching_faces
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import (
    Connection,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Load,
    LoadKind,
    Material,
    Part,
    Project,
)

E, NU = 210_000.0, 0.3
STEEL = Material(
    "steel", "steel", "steel", E, NU, 7.85e-9, 250.0, 400.0,
    thermal_expansion=12e-6, thermal_conductivity=50.0, specific_heat=460e6,
)  # fmt: skip


def _cylinder(x, y, z, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


def _project(*shapes):
    return Project(parts=[Part(i, f"p{i}", s) for i, s in enumerate(shapes)])


def _face(project, part, point):
    return FaceRef(part, face_at(project.part(part).shape, point))


def _materials(project):
    return {p.id: STEEL for p in project.parts}


# --- supports that end at a joint ---------------------------------------------------


@pytest.mark.parametrize(
    "kind,friction,force",
    [
        (ConnectionKind.BONDED, 0.0, (1000.0, 0.0, 0.0)),
        (ConnectionKind.CONTACT, 0.3, (0.0, 0.0, -1000.0)),
    ],
)
def test_reaction_of_a_fixed_face_that_ends_at_a_joint(kind, friction, force):
    """A post flush with the fixed side of its base plate: the fixed face and the joint
    share an edge, and what the joint carries there is no support force (the reaction
    read 340 to 966 N, with the wrong sign, for a 1000 N load)."""
    project = _project(_box(0, 0, 0, 60, 60, 20), _box(0, 10, 20, 20, 40, 60))
    project.connections = [
        Connection(
            kind,
            [_face(project, 0, (50, 5, 20))],
            [_face(project, 1, (10, 30, 20))],
            friction=friction,
        )
    ]
    project.fixtures = [Fixture(FixtureKind.FIXED, [_face(project, 0, (0, 30, 10))])]
    project.loads = [Load(LoadKind.FORCE, [_face(project, 1, (10, 30, 80))], vector=force)]
    mesh = generate_mesh(project, "coarse")
    r = solve_static(project, mesh, _materials(project))
    assert r.reactions[0] == pytest.approx(-np.array(force), abs=0.05)
    if kind == ConnectionKind.BONDED:
        project.plasticity = True
        r = solve_nonlinear(project, mesh, _materials(project))
        assert r.reactions[0] == pytest.approx(-np.array(force), abs=0.05)


def test_two_attached_walls_share_the_corner_once():
    from kstruct.model import Wall

    project = _project(_box(0, 0, 0, 40, 40, 30))
    project.walls = [
        Wall(axis=0, position=0.0, side=1, attached=True),
        Wall(axis=1, position=0.0, side=1, attached=True),
    ]
    top = _face(project, 0, (20, 20, 30))
    project.loads = [Load(LoadKind.FORCE, [top], vector=(0, 0, -1000.0))]
    r = solve_static(project, generate_mesh(project, "coarse"), {0: STEEL})
    assert sum(r.wall_reactions) == pytest.approx([0, 0, 1000.0], abs=1e-3)


# --- soft parts under stiff ones ----------------------------------------------------


@pytest.mark.parametrize("kind", [ConnectionKind.BONDED, ConnectionKind.CONTACT])
def test_a_steel_block_on_a_rubber_strip_weighs_what_it_weighs(kind):
    """Joint springs sized for the steel turned the round-off of the strip's deflection
    into several per cent of the load."""
    project = _project(_box(0, 0, 0, 60, 20, 10), _box(35, 0, 10, 25, 20, 10))
    project.fixtures = [Fixture(FixtureKind.FIXED, [_face(project, 0, (0, 10, 5))])]
    project.connections = [
        Connection(kind, [_face(project, 0, (37, 10, 10))], [_face(project, 1, (37, 10, 10))])
    ]
    project.loads = [Load(LoadKind.GRAVITY, vector=(0, 0, -9810.0))]
    rubber = Material("r", "r", "plastic", 50.0, 0.45, 1.2e-9, 20.0, 25.0)
    mesh = generate_mesh(project, "coarse")
    r = solve_static(project, mesh, {0: rubber, 1: STEEL})
    weight = 9810.0 * (12000 * 1.2e-9 + 5000 * 7.85e-9)
    limit = 1e-6 if kind == ConnectionKind.BONDED else 2e-3
    assert r.reactions[0][2] == pytest.approx(weight, rel=limit)


def test_modes_are_the_same_with_exact_and_penalty_ties(monkeypatch):
    """Eliminating the ties against penalty equations, on parts of the same stiffness."""
    from kstruct.fem.constraints import Constraints

    project = _project(_box(0, 0, 0, 40, 20, 10), _box(0, 0, 10, 20, 20, 10))
    project.fixtures = [Fixture(FixtureKind.FIXED, [_face(project, 0, (40, 10, 5))])]
    project.connections = find_touching_faces(project)
    mesh = generate_mesh(project, "coarse")
    exact = solve_modal(project, mesh, _materials(project), 4).frequencies
    monkeypatch.setattr(Constraints, "elimination", lambda self: None)
    penalty = solve_modal(project, mesh, _materials(project), 4).frequencies
    assert exact == pytest.approx(penalty, rel=1e-5)


# --- curved faces -------------------------------------------------------------------


def test_a_snug_pin_starts_without_interference():
    """Pin and hole of the same radius in contact: a 1 N push is a 1 N push. Gaps measured
    to the flat corner triangles pressed the pin 0.5 mm into the wall: 10 000 MPa."""
    hole = BRepAlgoAPI_Cut(_box(-30, -30, 0, 60, 60, 20), _cylinder(0, 0, -5, 10, 40)).Shape()
    project = _project(hole, _cylinder(0, 0, 0, 10, 20))
    project.connections = find_touching_faces(project)
    project.connections[0].kind = ConnectionKind.CONTACT
    project.connections[0].friction = 0.3
    project.fixtures = [
        Fixture(FixtureKind.FIXED, [_face(project, 0, (0, -30, 10))]),
        Fixture(FixtureKind.ROLLER, [_face(project, 1, (0, 0, 0))]),
    ]
    top = _face(project, 1, (0, 0, 20))
    project.loads = [Load(LoadKind.FORCE, [top], vector=(0, 1.0, 0))]
    r = solve_static(project, generate_mesh(project, "coarse"), _materials(project))
    assert r.von_mises.max() < 0.1
    assert sum(r.reactions) == pytest.approx([0, -1.0, 0], abs=1e-3)


def test_stress_of_a_pin_on_a_plate_peaks_at_its_root():
    """Second-order elements squeezed against the round edge all but collapse at a corner;
    strains evaluated there showed 857 MPa in the middle of a pin that bends at 199 MPa."""
    project = _project(_box(-60, -60, -20, 120, 120, 20), _cylinder(0, 0, 0, 8, 40))
    project.connections = find_touching_faces(project)
    project.fixtures = [Fixture(FixtureKind.FIXED, [_face(project, 0, (60, 0, -10))])]
    tip = _face(project, 1, (0, 0, 40))
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(2000.0, 0, 0))]
    mesh = generate_mesh(project, "coarse")
    r = solve_static(project, mesh, _materials(project))
    pin = mesh.part_nodes(1)
    z = mesh.nodes[pin, 2]
    beam = 2000 * (40 - z) * 8 / (np.pi * 16**4 / 64)
    away = (z > 6) & (z < 34)
    assert np.all(r.von_mises[pin][away] < 1.25 * beam[away] + 20)
    assert z[np.argmax(r.von_mises[pin])] < 1.0


def test_pressure_and_convection_act_on_the_curved_area():
    """Cooling rod: Q = h · 2πrL · ΔT; pressure over a closed surface has no resultant."""
    from kstruct.fem.static import _load_vector
    from kstruct.geometry.tessellate import faces_of

    r, length, h = 10.0, 40.0, 100.0
    project = _project(_cylinder(0, 0, 0, r, length))
    side = _face(project, 0, (r, 0, 20))
    project.loads = [
        Load(LoadKind.CONVECTION, [side], magnitude=h, ambient=20.0),
        Load(LoadKind.FACE_TEMPERATURE, [side], magnitude=120.0),
    ]
    mesh = generate_mesh(project, "coarse")
    t = solve_thermal(project, mesh, {0: STEEL})
    assert t.heat_out == pytest.approx(h * 2 * np.pi * r * length * 1e-6 * 100.0, rel=2e-3)
    count = len(faces_of(project.parts[0].shape))
    project.loads = [Load(LoadKind.PRESSURE, [FaceRef(0, i) for i in range(count)], magnitude=10.0)]
    f = _load_vector(project, mesh, {0: STEEL}).reshape(-1, 3)
    assert np.abs(f.sum(axis=0)).max() < 1e-9 * np.abs(f).sum()


def test_a_bearing_presses_a_shaft_on_the_far_side():
    from kstruct.fem.loads import bearing_forces

    project = _project(_cylinder(0, 0, 0, 20, 30))
    side = _face(project, 0, (20, 0, 15))
    load = Load(LoadKind.BEARING, [side], vector=(1000.0, 0, 0))
    project.loads = [load]
    mesh = generate_mesh(project, "coarse")
    f = bearing_forces(project, mesh, load)
    assert f.sum(axis=0) == pytest.approx([1000.0, 0, 0], abs=1e-6)
    nodes = mesh.face_nodes([side])
    x = mesh.nodes[nodes, 0]
    assert f[nodes][x < -10, 0].sum() > 0.7 * 1000.0  # pushes inward from -x
    assert np.abs(f[nodes][x > 12]).max() == 0.0
    # a slightly tilted force keeps its axial part
    load.vector = (1000.0, 0.0, 60.0)
    assert bearing_forces(project, mesh, load).sum(axis=0) == pytest.approx(load.vector, abs=1e-6)


# --- heat ---------------------------------------------------------------------------


def test_heat_balance_with_films_and_joints_at_the_held_face():
    """A hot base whose convecting sides start at its edge, and a held face that is itself
    the joint: what goes in comes out."""
    project = _project(_box(0, 0, 0, 40, 40, 20))
    base = _face(project, 0, (20, 20, 0))
    sides = [_face(project, 0, p) for p in ((0, 20, 10), (40, 20, 10), (20, 0, 10), (20, 40, 10))]
    project.loads = [
        Load(LoadKind.FACE_TEMPERATURE, [base], magnitude=200.0),
        Load(LoadKind.CONVECTION, sides, magnitude=500.0, ambient=20.0),
    ]
    t = solve_thermal(project, generate_mesh(project, "coarse"), {0: STEEL})
    assert t.heat_in > 0 and t.heat_in == pytest.approx(t.heat_out, rel=1e-9)

    # two 20 mm steel blocks, 100 -> 20 °C film on top; the lower one is held at the joint
    project = _project(_box(0, 0, 0, 20, 20, 20), _box(0, 0, 20, 20, 20, 20))
    project.connections = find_touching_faces(project)
    joint, top = _face(project, 0, (10, 10, 20)), _face(project, 1, (10, 10, 40))
    project.loads = [
        Load(LoadKind.FACE_TEMPERATURE, [joint], magnitude=100.0),
        Load(LoadKind.CONVECTION, [top], magnitude=1000.0, ambient=20.0),
    ]
    t = solve_thermal(project, generate_mesh(project, "coarse"), _materials(project))
    q = 80.0 / (0.02 / 50.0 + 1 / 1000.0) * 4e-4  # W through conduction and film in series
    assert t.heat_in == pytest.approx(q, rel=1e-6)
    assert t.heat_out == pytest.approx(q, rel=1e-6)


def test_a_quenched_block_never_gets_hotter_than_it_was():
    project = _project(_box(0, 0, 0, 60, 60, 60))
    project.loads = [
        Load(LoadKind.FACE_TEMPERATURE, [_face(project, 0, (30, 30, 0))], magnitude=20.0)
    ]
    project.initial_temperature, project.thermal_duration = 200.0, 5.0
    t = solve_thermal(project, generate_mesh(project, "coarse"), {0: STEEL})
    assert t.peak() == (200.0, 0.0)
    assert t.history.min() >= 20.0


@pytest.mark.parametrize(
    "load",
    [
        Load(LoadKind.CONVECTION, magnitude=0.0),
        Load(LoadKind.CONVECTION, magnitude=-10.0),
        Load(LoadKind.RADIATION, magnitude=80.0),
        Load(LoadKind.FACE_TEMPERATURE, magnitude=-500.0),
    ],
)
def test_impossible_thermal_values_are_refused(load):
    project = _project(_box(0, 0, 0, 20, 20, 20))
    load.faces = [_face(project, 0, (10, 10, 0))]
    project.loads = [load, Load(LoadKind.HEAT_FLOW, [_face(project, 0, (10, 10, 20))], magnitude=1)]
    with pytest.raises(SolverError):
        solve_thermal(project, generate_mesh(project, "coarse"), {0: STEEL})


# --- nonlinear ----------------------------------------------------------------------


def _bar(length=100.0):
    project = _project(_box(0, 0, 0, length, 10, 10))
    project.plasticity = True
    root, tip = _face(project, 0, (0, 5, 5)), _face(project, 0, (length, 5, 5))
    return project, root, tip


def test_heating_alone_loads_a_nonlinear_model():
    """A bar between two walls heated by 50 K: -E α ΔT = -126 MPa. Without a mechanical
    load the Newton iteration had nothing to measure its residual against."""
    project, root, tip = _bar()
    project.fixtures = [
        Fixture(FixtureKind.ROLLER, [root, tip]),
        Fixture(FixtureKind.ROLLER, [_face(project, 0, (50, 0, 5))]),
        Fixture(FixtureKind.ROLLER, [_face(project, 0, (50, 5, 0))]),
    ]
    project.loads = [Load(LoadKind.TEMPERATURE, magnitude=50.0)]
    r = solve_nonlinear(project, generate_mesh(project, "coarse"), {0: STEEL})
    assert r.nonlinear.load_factor == 1.0
    assert r.stress[:, 0] == pytest.approx(-E * 12e-6 * 50.0, rel=1e-4)


def test_set_left_by_an_imposed_movement_is_that_of_the_same_force():
    """Bar pulled 1 mm and let go: 1 - F L / (E A) remains. Driving the end back to where
    it was instead of letting go left 0.003 mm."""
    project, root, tip = _bar()
    project.fixtures = [
        Fixture(FixtureKind.ROLLER, [root]),
        Fixture(FixtureKind.ROLLER, [_face(project, 0, (50, 0, 5))]),
        Fixture(FixtureKind.ROLLER, [_face(project, 0, (50, 5, 0))]),
        Fixture(FixtureKind.DISPLACEMENT, [tip], displacement=(1.0, None, None)),
    ]
    r = solve_nonlinear(project, generate_mesh(project, "coarse"), {0: STEEL})
    force = r.reactions[3][0]
    left = 1.0 - force * 100.0 / (E * 100.0)
    assert left > 0.8
    assert r.nonlinear.permanent[:, 0].max() == pytest.approx(left, rel=1e-3)


def test_a_hopeless_overload_is_called_one():
    project, root, tip = _bar()
    project.fixtures = [Fixture(FixtureKind.FIXED, [root])]
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(0, 0, -3e6))]
    with pytest.raises(SolverError, match="너무 큽니다"):
        solve_nonlinear(project, generate_mesh(project, "coarse"), {0: STEEL})


def test_weight_does_not_shake():
    from kstruct.fem.harmonic import solve_harmonic

    project, root, tip = _bar()
    project.plasticity = False
    project.fixtures = [Fixture(FixtureKind.FIXED, [root])]
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(0, 0, -5.0))]
    mesh = generate_mesh(project, "coarse")
    alone = solve_harmonic(project, mesh, {0: STEEL})
    project.loads.append(Load(LoadKind.GRAVITY, vector=(0, 0, -9810.0)))
    both = solve_harmonic(project, mesh, {0: STEEL})
    assert both.von_mises.max() == pytest.approx(alone.von_mises.max(), rel=1e-9)
    project.loads = project.loads[1:]
    with pytest.raises(SolverError):
        solve_harmonic(project, mesh, {0: STEEL})


# --- several load cases, notes --------------------------------------------------------


def test_an_error_names_its_load_case():
    from kstruct.fem.static import solve_cases
    from kstruct.model import LoadCase

    project, root, tip = _bar()
    project.fixtures = [Fixture(FixtureKind.FIXED, [root])]
    project.cases = [
        LoadCase("good", [Load(LoadKind.FORCE, [tip], vector=(0, 0, -10.0))]),
        LoadCase("empty", [Load(LoadKind.FORCE, [tip], vector=(0, 0, 0.0))]),
    ]
    mesh = generate_mesh(project, "coarse")
    for project.plasticity in (False, True):
        with pytest.raises(SolverError) as caught:
            solve_cases(project, mesh, {0: STEEL})
        assert caught.value.case == "empty"


def test_buckling_says_that_preload_and_heat_are_scaled_too():
    from kstruct import standards
    from kstruct.fem.buckling import solve_buckling
    from kstruct.report.summary import summarize_buckling

    project, root, tip = _bar(200.0)
    project.plasticity = False
    project.fixtures = [Fixture(FixtureKind.FIXED, [root])]
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(-1000.0, 0, 0))]
    mesh = generate_mesh(project, "coarse")
    pack = standards.effective_pack(project)

    def notes():
        return " ".join(
            summarize_buckling(project, solve_buckling(project, mesh, {0: STEEL}, 1), pack).notes
        )

    assert "열하중까지" not in notes()
    project.loads.append(Load(LoadKind.TEMPERATURE, magnitude=30.0))
    before = notes()
    project.loads[-1] = Load(LoadKind.FACE_TEMPERATURE, [root], magnitude=80.0)
    assert "열하중까지" in before and "열하중까지" in notes()
