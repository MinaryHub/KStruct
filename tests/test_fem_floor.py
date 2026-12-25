"""The floor: parts rest on it, it pushes back and lets go, and it holds by friction.

Theory: a column standing on a rigid frictionless floor under its own weight carries
σ_z(z) = −ρ g (H − z) (zero at the top, ρ g H at the floor) with no other stress, and the
floor pushes up with the weight. A block on the floor pulled up at one end pivots about
the opposite bottom edge (statics of a rigid body on a support that only pushes).
"""

import numpy as np
import pytest

from kstruct.fem import SolverError, generate_mesh, solve_static
from kstruct.fem.assembly import TooLarge
from kstruct.fem.constraints import ConstraintError
from kstruct.fem.modal import solve_modal
from kstruct.fem.nonlinear import solve_nonlinear
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import (
    GRAVITY,
    Connection,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Floor,
    Load,
    LoadKind,
    Material,
    Part,
    Project,
)

STEEL = Material("s", "s", "steel", 210_000.0, 0.3, 7.85e-9, 250.0, 400.0)
# frictionless floor: the column may spread sideways under its weight (no extra stress);
# with friction the bottom is held back, as on a real floor
HEIGHT = 100.0


def _column(friction: float = 0.3) -> Project:
    project = Project(parts=[Part(0, "column", _box(0, 0, 0, 20, 20, HEIGHT))])
    project.floor = Floor(0.0, friction)
    project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
    return project


def _solve(project, quality="coarse"):
    mesh = generate_mesh(project, quality)
    return mesh, solve_static(project, mesh, {p.id: STEEL for p in project.parts})


def test_column_under_its_own_weight_rests_on_the_floor():
    project = _column(friction=0.3)
    mesh, result = _solve(project)
    weight = STEEL.density * GRAVITY * 20 * 20 * HEIGHT  # N
    assert result.floor_reaction[2] == pytest.approx(weight, rel=1e-3)
    assert abs(result.floor_reaction[0]) < 1e-6 * weight
    assert abs(result.floor_reaction[1]) < 1e-6 * weight
    assert result.applied_load[2] == pytest.approx(-weight, rel=1e-9)
    closed, _, _ = result.floor
    bottom = np.unique(mesh.tris)[np.isclose(mesh.nodes[np.unique(mesh.tris), 2], 0.0)]
    assert closed >= 0.8 * len(bottom)  # (side-wall nodes just above the floor stay open)
    # stress varies linearly with height: rho g (H - z) in compression; check the middle
    # (away from the bottom edge where the floor's friction holds the Poisson spread back)
    mid = np.isclose(mesh.nodes[:, 2], HEIGHT / 2) & (
        np.abs(mesh.nodes[:, :2] - 10).max(axis=1) < 6
    )
    expected = -STEEL.density * GRAVITY * HEIGHT / 2
    assert result.stress[mid, 2] == pytest.approx(expected, rel=0.05)
    # it does not move sideways and settles down by about the column's own shortening
    shortening = STEEL.density * GRAVITY * HEIGHT**2 / (2 * STEEL.youngs_modulus)
    top = np.isclose(mesh.nodes[:, 2], HEIGHT)
    assert result.displacement[top, 2].mean() == pytest.approx(-shortening, rel=0.05)


def test_block_lifted_at_one_end_tips_over_at_half_its_weight():
    """A 100 x 20 x 10 block on the floor, pulled up at its right end by P. It pivots about
    its left bottom edge once P · 100 > W · 50, i.e. P > W / 2; below that the floor
    carries W − P."""
    block = _box(0, 0, 0, 100, 20, 10)
    weight = STEEL.density * GRAVITY * 100 * 20 * 10
    right = FaceRef(0, face_at(block, (100, 10, 5)))

    def pulled(share):
        project = Project(parts=[Part(0, "block", block)])
        project.floor = Floor(0.0, 0.3)
        project.loads = [
            Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY)),
            Load(LoadKind.FORCE, [right], vector=(0.0, 0.0, share * weight)),
        ]
        return _solve(project)[1]

    for share in (0.3, 0.45):
        result = pulled(share)
        assert result.floor_reaction[2] == pytest.approx((1 - share) * weight, rel=1e-3)
    for share in (0.55, 2.0):  # tips over / lifts off: only the floor could hold it
        with pytest.raises(SolverError, match="contact unstable"):
            pulled(share)


def test_stacked_blocks_rest_on_each_other_and_on_the_floor():
    """Gravity attachment: an upper block lying on a lower one (contact with friction),
    the lower one on the floor. The floor carries both, nothing else holds them."""
    lower, upper = _box(0, 0, 0, 40, 40, 20), _box(5, 5, 20, 30, 30, 20)
    project = Project(parts=[Part(0, "lower", lower), Part(1, "upper", upper)])
    project.floor = Floor(0.0, 0.3)
    project.connections = [
        Connection(
            ConnectionKind.CONTACT,
            [FaceRef(0, face_at(lower, (20, 20, 20)))],
            [FaceRef(1, face_at(upper, (20, 20, 20)))],
            friction=0.3,
        )
    ]
    project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
    _, result = _solve(project)
    weight = STEEL.density * GRAVITY * (40 * 40 * 20 + 30 * 30 * 20)
    assert result.floor_reaction[2] == pytest.approx(weight, rel=1e-3)


def test_floor_is_needed_when_there_is_no_fixture():
    project = _column()
    project.floor.height = -5.0  # floating 5 mm above the floor
    with pytest.raises(ConstraintError):
        _solve(project)
    project.floor = None
    with pytest.raises(ConstraintError):
        _solve(project)


def test_part_through_the_floor_is_an_error():
    project = _column()
    project.floor.height = 10.0
    with pytest.raises(ConstraintError, match="바닥 아래"):
        _solve(project)


def test_floor_holds_a_resting_part_in_vibration():
    """The floor holds the touching nodes in a modal analysis (like a clamped base): the
    first bending frequency of the column is close to that of a cantilever,
    f = (1.875²/2π) √(EI/(ρA L⁴))."""
    project = _column(friction=0.3)
    project.n_modes = 2
    mesh = generate_mesh(project, "normal")
    result = solve_modal(project, mesh, {0: STEEL})
    a = 20.0
    inertia = a**4 / 12
    area = a * a
    f = (
        1.875**2
        / (2 * np.pi)
        * np.sqrt(STEEL.youngs_modulus * inertia / (STEEL.density * area * HEIGHT**4))
    )
    assert result.frequencies[0] == pytest.approx(f, rel=0.08)


def test_floor_in_the_nonlinear_analysis():
    """With yielding switched on (nothing yields here) the column on the floor carries the
    same weight and stress as in the linear analysis."""
    project = _column(friction=0.3)
    project.plasticity = True
    mesh = generate_mesh(project, "coarse")
    result = solve_nonlinear(project, mesh, {0: STEEL})
    weight = STEEL.density * GRAVITY * 20 * 20 * HEIGHT
    assert result.nonlinear.load_factor == pytest.approx(1.0)
    assert result.floor_reaction[2] == pytest.approx(weight, rel=1e-3)


def _small_direct_limit(monkeypatch, limit=100):
    for module in ("assembly", "static", "nonlinear"):
        monkeypatch.setattr(f"kstruct.fem.{module}.direct_limit", lambda: limit)


def test_a_floor_contact_too_large_to_factorize_is_refused_at_once(monkeypatch):
    """Contact needs a factorization; past the direct solvers' size the fallback CG does
    not converge (an hour, then "not converged" or out of memory), so the run stops before
    it starts and says how large it is. With the faces on the floor fixed nothing touches
    the floor that can move: it drops out and the same model solves."""
    _small_direct_limit(monkeypatch)
    project = _column(friction=0.3)
    mesh = generate_mesh(project, "coarse")
    with pytest.raises(TooLarge) as e:
        solve_static(project, mesh, {0: STEEL})
    assert e.value.limit == 100 and e.value.dof > 100
    project.plasticity = True
    with pytest.raises(TooLarge):
        solve_nonlinear(project, mesh, {0: STEEL})
    bottom = FaceRef(0, face_at(project.parts[0].shape, (10, 10, 0)))
    project.fixtures = [Fixture(FixtureKind.FIXED, [bottom])]
    weight = STEEL.density * GRAVITY * 20 * 20 * HEIGHT
    for solve in (solve_nonlinear, solve_static):
        project.plasticity = solve is solve_nonlinear
        result = solve(project, mesh, {0: STEEL})
        assert result.floor_reaction is None
        assert result.reactions[0][2] == pytest.approx(weight, rel=1e-3)


@pytest.mark.parametrize("push", [1.0, -1.0])
def test_a_large_model_just_above_the_floor_solves_unless_it_reaches_it(monkeypatch, push):
    """A cantilever 0.01 mm above the floor: bent up it never meets the floor and is solved
    without contact; bent down onto it the contact is needed after all, and refused."""
    _small_direct_limit(monkeypatch)
    bar = _box(0, 0, 0.01, 100, 10, 10.01)
    project = Project(parts=[Part(0, "bar", bar)])
    project.floor = Floor(0.0, 0.3)
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(bar, (0, 5, 5)))])]
    tip = FaceRef(0, face_at(bar, (100, 5, 5)))
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(0.0, 0.0, 200.0 * push))]  # elastic
    mesh = generate_mesh(project, "coarse")
    for solve in (solve_static, solve_nonlinear):
        project.plasticity = solve is solve_nonlinear
        if push > 0:
            result = solve(project, mesh, {0: STEEL})
            assert result.displacement[:, 2].max() > 0.2  # it bends well clear (0.38 mm)
        else:
            with pytest.raises(TooLarge):
                solve(project, mesh, {0: STEEL})


def test_a_pushed_block_loads_the_floor_with_its_friction_and_no_more():
    """Pushed with 60 N against a soft spring the block slides: the floor holds mu W, the
    spring the rest. The stabilising springs had been let go of but were still counted: the
    floor's share came out short, or pointing the other way."""
    project = Project(parts=[Part(0, "block", _box(0, 0, 0, 100, 100, 60))])
    block = project.parts[0].shape
    project.floor = Floor(0.0, 0.3)
    side = [FaceRef(0, face_at(block, (100, 50, 30)))]
    project.fixtures = [Fixture(FixtureKind.ELASTIC, side, stiffness=5.0)]
    push = Load(LoadKind.FORCE, [FaceRef(0, face_at(block, (0, 50, 30)))], vector=(60.0, 0.0, 0.0))
    project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY)), push]
    _, r = _solve(project)
    grip = 0.3 * STEEL.density * GRAVITY * 100 * 100 * 60
    assert r.floor_reaction[0] == pytest.approx(-grip, rel=2e-3)
    assert r.reactions[0][0] == pytest.approx(grip - 60.0, rel=2e-3)
    balance = r.floor_reaction + r.reactions[0] + r.applied_load
    assert np.abs(balance).max() < 2e-3 * grip


@pytest.mark.parametrize("distance", [0.1, 10.0])
def test_dragging_a_block_takes_its_friction(distance):
    """Nodes on the edge the fixture drags along rub on the floor too."""
    project = Project(parts=[Part(0, "block", _box(0, 0, 0, 100, 100, 60))])
    project.floor = Floor(0.0, 0.3)
    side = [FaceRef(0, face_at(project.parts[0].shape, (100, 50, 30)))]
    project.fixtures = [Fixture(FixtureKind.DISPLACEMENT, side, displacement=(distance, 0.0, None))]
    project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
    _, r = _solve(project)
    grip = 0.3 * STEEL.density * GRAVITY * 100 * 100 * 60
    assert r.reactions[0][0] == pytest.approx(grip, rel=2e-3)
    assert r.floor_reaction[0] == pytest.approx(-grip, rel=2e-3)


def test_vibration_notes_do_not_claim_a_resting_block_floats():
    from kstruct.report.summary import summarize_modal

    project = _column(friction=0.0)
    mesh = generate_mesh(project, "coarse")
    notes = summarize_modal(project, solve_modal(project, mesh, {0: STEEL})).notes
    assert any("붙잡히지 않은 움직임 3개" in note for note in notes)
    assert not any("공중에" in note for note in notes)
    project.floor = None
    notes = summarize_modal(project, solve_modal(project, mesh, {0: STEEL})).notes
    assert any("공중에 떠 있는" in note for note in notes)
