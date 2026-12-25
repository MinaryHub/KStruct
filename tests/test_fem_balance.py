"""Cases where the solver used to give a wrong number without saying so."""

from dataclasses import replace

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

import kstruct.fem.static as static
from kstruct import standards
from kstruct.fem import SolverError, assembly, generate_mesh, solve_static
from kstruct.fem.bolts import build_bolts, recommended_preload
from kstruct.fem.buckling import solve_buckling
from kstruct.fem.modal import solve_modal
from kstruct.fem.thermal import solve_thermal
from kstruct.geometry.assembly import aligned_holes
from kstruct.geometry.contacts import find_touching_faces
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import (
    Bolt,
    Connection,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Floor,
    Load,
    LoadKind,
    Part,
    Project,
    Wall,
)
from kstruct.report.summary import summarize
from kstruct.whatif import swap_material

STEEL = standards.materials()["s235"]


def ref(project: Project, part: int, point) -> FaceRef:
    return FaceRef(part, face_at(project.part(part).shape, point))


def materials(project: Project):
    return standards.part_materials(project)


def cylinder(x, y, z, r, h, x_dir=(1, 0, 0), angle=2 * np.pi):
    axis = gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1), gp_Dir(*x_dir))
    return BRepPrimAPI_MakeCylinder(axis, r, h, angle).Shape()


# --- support reactions --------------------------------------------------------------------


def _arm_on_a_post() -> Project:
    """An arm bonded to the side of a post, both flush with the ground: the joint's lower
    edge lies on the fixed face."""
    p = Project(
        parts=[
            Part(0, "post", _box(0, 0, 0, 20, 20, 20), "s235"),
            Part(1, "arm", _box(20, 0, 0, 60, 20, 20), "s235"),
        ]
    )
    p.connections = find_touching_faces(p)
    p.loads = [Load(LoadKind.FORCE, [ref(p, 1, (80, 10, 10))], vector=(0, 0, -1000.0))]
    return p


@pytest.mark.parametrize("way", ["factorized", "multigrid", "large deformation"])
def test_reaction_balances_the_load_with_a_joint_on_the_fixed_edge(monkeypatch, way):
    p = _arm_on_a_post()
    p.fixtures = [Fixture(FixtureKind.FIXED, [ref(p, 0, (10, 10, 0))])]
    p.large_deformation = way == "large deformation"
    if way == "multigrid":
        monkeypatch.setattr(assembly, "PARDISO_PREFERRED_DOF", 0)
    mesh = generate_mesh(p, "coarse")
    r = static.solve_cases(p, mesh, materials(p))[0]
    assert r.reactions[0] == pytest.approx([0, 0, 1000.0], abs=0.5)


def test_reaction_of_an_attached_wall_with_a_joint_on_it():
    p = _arm_on_a_post()
    p.walls = [Wall(axis=0, position=0.0, side=1, attached=True)]
    p.fixtures = []
    r = solve_static(p, generate_mesh(p, "coarse"), materials(p))
    assert r.wall_reactions[0] == pytest.approx([0, 0, 1000.0], abs=0.5)


# --- contact ------------------------------------------------------------------------------


@pytest.mark.parametrize("friction", [0.0, 0.3])
def test_pin_in_a_hole_is_not_squeezed_by_the_mesh(friction):
    """A Ø20 pin that just fits, pushed sideways with 1000 N. On a coarse mesh the flat
    chords of the hole lie 0.5 mm inside the pin: taken as overlap they gave 10 000 MPa.
    The stress is a few times F / (d·t) = 2.5 MPa, whichever side is the master."""
    ring = BRepAlgoAPI_Cut(_box(-30, -30, 0, 60, 60, 20), cylinder(0, 0, -1, 10, 22)).Shape()
    p = Project(
        parts=[Part(0, "ring", ring, "s235"), Part(1, "pin", cylinder(0, 0, 0, 10, 20), "s235")]
    )
    p.fixtures = [
        Fixture(FixtureKind.FIXED, [ref(p, 0, (-30, 0, 10))]),
        Fixture(FixtureKind.FIXED, [ref(p, 1, (0, 0, 0))]),
    ]
    p.loads = [Load(LoadKind.FORCE, [ref(p, 1, (0, 0, 20))], vector=(1000.0, 0, 0))]
    found = find_touching_faces(p)[0]
    mesh = generate_mesh(p, "coarse")
    peaks = []
    for a, b in ((found.faces_a, found.faces_b), (found.faces_b, found.faces_a)):
        p.connections = [Connection(ConnectionKind.CONTACT, a, b, friction)]
        r = solve_static(p, mesh, materials(p))
        assert r.contact_converged
        # the pin is held where it sits in the hole: its fixed nodes are contact points too,
        # and the support's reaction must not be taken for their contact force
        assert sum(r.reactions)[0] == pytest.approx(-1000.0, abs=0.5)
        peaks.append(r.von_mises.max())
    assert 5 < min(peaks) and max(peaks) < 20
    assert peaks[0] == pytest.approx(peaks[1], rel=0.1)


@pytest.mark.parametrize("quality", ["coarse", "normal"])
def test_cantilever_that_comes_down_on_the_floor(quality):
    """A strip 0.05 mm above the floor, bent down by a uniform load: its tip lands and the
    floor carries R = 3EI/L³ · (qL⁴/8EI − gap). It used to end glued to the floor, pulled
    *down* with 156 N, and reported as converged."""
    L, b, h, gap, load = 100.0, 20.0, 4.0, 0.05, 60.0
    p = Project(parts=[Part(0, "strip", _box(0, 0, gap, L, b, h), "s235")])
    p.fixtures = [Fixture(FixtureKind.FIXED, [ref(p, 0, (0, b / 2, gap + h / 2))])]
    p.loads = [Load(LoadKind.FORCE, [ref(p, 0, (L / 2, b / 2, gap + h))], vector=(0, 0, -load))]
    p.floor = Floor(0.0, 0.0)
    r = solve_static(p, generate_mesh(p, quality), materials(p))
    EI = STEEL.youngs_modulus * b * h**3 / 12
    exact = 3 * EI / L**3 * (load / L * L**4 / (8 * EI) - gap)
    assert r.contact_converged and r.gap_closed
    assert r.floor_reaction[2] == pytest.approx(exact, rel=0.02)


# --- bolts --------------------------------------------------------------------------------


def _bolted_pair(split: bool) -> Project:
    def plate(z):
        body = _box(0, 0, z, 60, 60, 10)
        if not split:
            return BRepAlgoAPI_Cut(body, cylinder(30, 30, z - 1, 5.5, 12)).Shape()
        for side in (1, -1):  # the way CAD programs often write a hole: two half walls
            half = cylinder(30, 30, z - 1, 5.5, 12, (side, 0, 0), np.pi)
            body = BRepAlgoAPI_Cut(body, half).Shape()
        return body

    p = Project(parts=[Part(0, "lower", plate(0), "s235"), Part(1, "upper", plate(10), "s235")])
    p.connections = find_touching_faces(p)
    hole = aligned_holes(p)[0]
    p.bolts = [Bolt(hole.hole_a, hole.hole_b, "M10", "8.8", recommended_preload("M10", "8.8"))]
    return p


def test_bolt_in_a_split_hole_presses_all_the_way_round():
    p = _bolted_pair(split=True)
    mesh = generate_mesh(p, "coarse")
    bolt = build_bolts(p, mesh)[0]
    for nodes, w in (bolt.weights_a, bolt.weights_b):
        centre = (w[:, None] * mesh.nodes[nodes]).sum(axis=0)
        assert np.linalg.norm(centre[:2] - 30) < 1.0  # it was 3.5 mm beside the hole


@pytest.mark.parametrize("kind", [ConnectionKind.BONDED, ConnectionKind.CONTACT])
def test_even_heating_does_not_tighten_a_steel_bolt_in_steel(kind):
    """Bolt and plates of the same expansion warm up together: nothing changes. (The bolt
    used to stay cold: +100 K took it from 26 to 38 kN, 'overloaded'.)"""
    p = _bolted_pair(split=False)
    p.connections[0].kind = kind
    p.fixtures = [
        Fixture(FixtureKind.ROLLER, [ref(p, 0, (0, 30, 5)), ref(p, 1, (0, 30, 15))]),
        Fixture(FixtureKind.ROLLER, [ref(p, 0, (30, 0, 5)), ref(p, 1, (30, 0, 15))]),
        Fixture(FixtureKind.ROLLER, [ref(p, 0, (5, 5, 0))]),
    ]
    p.loads = [Load(LoadKind.TEMPERATURE, magnitude=100.0)]
    mesh = generate_mesh(p, "coarse")
    bolt = solve_static(p, mesh, materials(p)).bolts[0]
    assert bolt.axial == pytest.approx(bolt.preload, rel=1e-3)


# --- buckling, natural frequencies ----------------------------------------------------------


def test_buckling_factor_far_below_one():
    """λ·F is the critical load whatever F is; beyond 1000 times the critical load the
    second mode used to be reported as the first."""
    p = Project(parts=[Part(0, "strip", _box(0, 0, 0, 100, 5, 1), "s235")])
    p.fixtures = [Fixture(FixtureKind.FIXED, [ref(p, 0, (0, 2.5, 0.5))])]
    mesh = generate_mesh(p, "coarse")
    euler = np.pi**2 * STEEL.youngs_modulus * 5 / 12 / (4 * 100**2)
    for force in (1.0, 1e5, 1e6):
        p.loads = [Load(LoadKind.FORCE, [ref(p, 0, (100, 2.5, 0.5))], vector=(-force, 0, 0))]
        result = solve_buckling(p, mesh, materials(p), 2)
        assert result.factors[0] * force == pytest.approx(euler, rel=0.01)


@pytest.mark.parametrize("size", [100.0, 10.0, 1.0])
def test_free_part_of_any_size_has_six_rigid_motions(size):
    """f ∝ 1/size for the same shape. Small parts used to report 0.0 Hz (or a made-up
    2 kHz) as their lowest natural frequency."""
    p = Project(parts=[Part(0, "bar", _box(0, 0, 0, size, size / 4, size / 10), "s235")])
    r = solve_modal(p, generate_mesh(p, "coarse"), materials(p), 3)
    assert r.rigid_modes == 6
    assert r.frequencies[0] * size / 100 == pytest.approx(5163, rel=0.01)


# --- heat ---------------------------------------------------------------------------------


def test_heat_balance_of_a_cooled_fin():
    """Fin with an insulated tip: Q = √(hPkA)·θ·tanh(mL); what comes in goes out."""
    L, a, h, theta = 60.0, 20.0, 500.0, 80.0
    p = Project(parts=[Part(0, "fin", _box(0, 0, 0, L, a, a), "s235")])
    sides = [ref(p, 0, x) for x in ((30, 10, 20), (30, 0, 10), (30, 20, 10), (30, 10, 0))]
    p.loads = [
        Load(LoadKind.FACE_TEMPERATURE, [ref(p, 0, (0, 10, 10))], magnitude=100.0),
        Load(LoadKind.CONVECTION, sides, magnitude=h, ambient=20.0),
    ]
    r = solve_thermal(p, generate_mesh(p, "coarse"), materials(p))
    k, P, A = STEEL.thermal_conductivity, 4 * a * 1e-3, (a * 1e-3) ** 2
    exact = np.sqrt(h * P * k * A) * theta * np.tanh(np.sqrt(h * P / (k * A)) * L * 1e-3)
    assert r.heat_in == pytest.approx(r.heat_out, rel=1e-6)
    assert r.heat_in == pytest.approx(exact, rel=0.02)


@pytest.mark.parametrize(
    ("load", "says"),
    [
        (Load(LoadKind.CONVECTION, magnitude=0.0), "열전달 계수"),
        (Load(LoadKind.RADIATION, magnitude=0.0), "방사율"),
        (Load(LoadKind.RADIATION, magnitude=80.0), "방사율"),
        (Load(LoadKind.FACE_TEMPERATURE, magnitude=-400.0), "절대영도"),
    ],
)
def test_impossible_thermal_inputs_are_named(load, says):
    p = Project(parts=[Part(0, "bar", _box(0, 0, 0, 60, 20, 20), "s235")])
    load.faces = [ref(p, 0, (60, 10, 10))]
    p.loads = [Load(LoadKind.HEAT_FLOW, [ref(p, 0, (0, 10, 10))], magnitude=10.0), load]
    with pytest.raises(SolverError, match=says):
        solve_thermal(p, generate_mesh(p, "coarse"), materials(p))


# --- verdicts -----------------------------------------------------------------------------


def test_bonded_corner_is_judged_like_the_same_corner_in_one_piece():
    post, arm = _box(0, 0, 0, 10, 20, 60), _box(10, 0, 0, 50, 20, 10)
    whole = ShapeUpgrade_UnifySameDomain(BRepAlgoAPI_Fuse(post, arm).Shape(), True, True, False)
    whole.Build()
    one = Project(parts=[Part(0, "L", whole.Shape(), "s235")])
    two = Project(parts=[Part(0, "post", post, "s235"), Part(1, "arm", arm, "s235")])
    two.connections = find_touching_faces(two)
    judged = []
    for p, last in ((one, 0), (two, 1)):
        p.fixtures = [Fixture(FixtureKind.FIXED, [ref(p, 0, (5, 10, 60))])]
        p.loads = [Load(LoadKind.FORCE, [ref(p, last, (60, 10, 5))], vector=(0, 0, -400.0))]
        mesh = generate_mesh(p, "normal")
        r = solve_static(p, mesh, materials(p))
        judged.append(summarize(p, r, standards.effective_pack(p)).governing_fos)
    assert judged[1] == pytest.approx(judged[0], rel=0.03)


def test_material_swap_is_refused_where_it_is_not_exact():
    p = Project(parts=[Part(0, "bar", _box(0, 0, 0, 60, 10, 10), "s235")])
    p.fixtures = [
        Fixture(FixtureKind.FIXED, [ref(p, 0, (0, 5, 5))]),
        Fixture(FixtureKind.FIXED, [ref(p, 0, (60, 5, 5))]),
    ]
    p.loads = [Load(LoadKind.TEMPERATURE, magnitude=60.0)]
    other = replace(STEEL, id="other", yield_strength=500.0)
    r = solve_static(p, generate_mesh(p, "coarse"), materials(p))
    assert swap_material(p, r, other)[0] is None  # thermal stress goes with E and α


def test_material_swap_with_a_floor():
    """Resting flat on the floor the swap is exact; a strip that is (or would be) bent
    down onto it is not."""
    softer = replace(STEEL, id="soft", youngs_modulus=70_000.0)
    p = Project(parts=[Part(0, "block", _box(0, 0, 0, 40, 40, 20), "s235")])
    p.floor = Floor(0.0, 0.3)
    p.loads = [Load(LoadKind.FORCE, [ref(p, 0, (20, 20, 20))], vector=(0, 0, -5000.0))]
    r = solve_static(p, generate_mesh(p, "coarse"), materials(p))
    assert swap_material(p, r, softer)[0] is not None

    p = Project(parts=[Part(0, "strip", _box(0, 0, 0.05, 100, 20, 4), "s235")])
    p.fixtures = [Fixture(FixtureKind.FIXED, [ref(p, 0, (0, 10, 2.05))])]
    p.floor = Floor(0.0, 0.0)
    mesh = generate_mesh(p, "coarse")
    for load in (60.0, 8.0):  # already down on the floor; only down with the softer one
        p.loads = [Load(LoadKind.FORCE, [ref(p, 0, (50, 10, 4.05))], vector=(0, 0, -load))]
        r = solve_static(p, mesh, materials(p))
        assert r.gap_closed == (load > 50)
        assert swap_material(p, r, softer)[0] is None
