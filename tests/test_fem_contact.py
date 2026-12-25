"""Frictionless contact: transmits compression, never tension."""

import numpy as np
import pytest

from kstruct.fem import SolverError, generate_mesh, solve_static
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

STEEL = Material("s", "s", "steel", 210_000.0, 0.3, 7.85e-9, 250.0, 400.0)


def _stack(kind: ConnectionKind, force_z: float) -> Project:
    """Two 10x10x50 blocks stacked along z, lower one standing on rollers."""
    lower, upper = _box(0, 0, 0, 10, 10, 50), _box(0, 0, 50, 10, 10, 50)
    project = Project(parts=[Part(0, "lower", lower), Part(1, "upper", upper)])

    def face(pid, pt):
        return FaceRef(pid, face_at(project.part(pid).shape, pt))

    project.fixtures = [
        Fixture(FixtureKind.ROLLER, [face(0, (0, 5, 25)), face(1, (0, 5, 75))]),
        Fixture(FixtureKind.ROLLER, [face(0, (5, 0, 25)), face(1, (5, 0, 75))]),
        Fixture(FixtureKind.ROLLER, [face(0, (5, 5, 0))]),
    ]
    project.connections = [Connection(kind, [face(0, (5, 5, 50))], [face(1, (5, 5, 50))])]
    project.loads = [Load(LoadKind.FORCE, [face(1, (5, 5, 100))], vector=(0, 0, force_z))]
    return project


def _solve(project):
    mesh = generate_mesh(project, "coarse")
    return mesh, solve_static(project, mesh, {p.id: STEEL for p in project.parts})


def test_compression_is_transmitted_like_bonded():
    _, bonded = _solve(_stack(ConnectionKind.BONDED, -1000.0))
    mesh, contact = _solve(_stack(ConnectionKind.CONTACT, -1000.0))
    top = np.isclose(mesh.nodes[:, 2], 100)
    expected = -1000 * 100 / (100 * 210_000)
    assert contact.displacement[top, 2] == pytest.approx(expected, rel=1e-3)
    assert contact.stress[:, 2] == pytest.approx(-10.0, rel=1e-3)
    # nearly all pairs closed: quadratic faces carry ~no load at corner nodes, so a few
    # corner pairs may sit at zero force and open without affecting the result
    closed, total, _ = contact.contact[0]
    assert closed >= 0.8 * total
    assert bonded.displacement[top, 2] == pytest.approx(expected, rel=1e-3)


def test_pulling_apart_is_reported():
    with pytest.raises(SolverError, match="contact unstable"):
        _solve(_stack(ConnectionKind.CONTACT, +1000.0))


def test_lap_joint_opens_on_one_side():
    """A cantilever plate resting on a fixed block, pushed down at its free end beyond the
    block: it pivots on the block's edge, so the contact closes only near that edge."""
    base = _box(0, 0, 0, 40, 20, 10)
    plate = _box(0, 0, 10, 100, 20, 4)
    project = Project(parts=[Part(0, "base", base), Part(1, "plate", plate)])

    def face(pid, pt):
        return FaceRef(pid, face_at(project.part(pid).shape, pt))

    project.fixtures = [
        Fixture(FixtureKind.FIXED, [face(0, (20, 10, 0))]),
        # the plate's left end is clamped down so it can only lever about the block edge
        Fixture(FixtureKind.FIXED, [face(1, (0, 10, 12))]),
    ]
    project.connections = [
        Connection(ConnectionKind.CONTACT, [face(0, (20, 10, 10))], [face(1, (20, 10, 10))])
    ]
    project.loads = [Load(LoadKind.FORCE, [face(1, (100, 10, 12))], vector=(0, 0, -200.0))]
    mesh, r = _solve(project)
    closed, total, _ = r.contact[0]
    assert 0 < closed < total


def test_contact_solver_reuses_the_factorization():
    """The active-set loop must not refactorize on every iteration: a lap joint that opens
    on one side settles in a few iterations with at most two factorizations."""
    from kstruct.fem.assembly import make_solver, rigid_body_modes, stiffness_matrix
    from kstruct.fem.constraints import build_constraints
    from kstruct.fem.contact import ContactSolver, build_contact
    from kstruct.fem.static import _load_vector
    from kstruct.model import ConnectionKind

    project = _stack(ConnectionKind.CONTACT, -500.0)
    # pull one corner so part of the interface opens (several active-set changes)
    project.loads[0].vector = (0, 0, 500.0)
    mesh = generate_mesh(project, "coarse")
    materials = {0: STEEL, 1: STEEL}
    c = build_constraints(project, mesh, contacts_as_bonded=False)
    contacts = [build_contact(mesh, x) for x in project.connections]
    K = stiffness_matrix(mesh, materials)
    scale = K.diagonal().max()
    Kp = K + c.penalty_matrix(mesh.n_nodes * 3, scale)
    free = np.flatnonzero(~c.fixed)
    near_null = rigid_body_modes(mesh.nodes)[free]
    f = _load_vector(project, mesh, materials)
    solver = ContactSolver(Kp, free, contacts, lambda A: make_solver(A.tocsr(), near_null), scale)
    u, K_c = solver.solve(f)
    assert contacts[0].active.sum() < len(contacts[0].active)  # the interface opened
    rhs = f[free] + solver._penalty()[1]
    direct = make_solver(K_c.tocsr(), near_null)(rhs)
    assert np.abs(u[free] - direct).max() < 1e-6 * np.abs(direct).max()
    # small systems refactorize because that is cheaper; pretend factorizing is expensive
    # (as for a large model) and change the load: the loop must then reuse the old
    # factorization through a low-rank update and still return an exact solution
    before = solver.factorizations
    solver._breakeven = 1e9
    project.loads[0].vector = (0, 0, -500.0)
    u2, K_c2 = solver.solve(_load_vector(project, mesh, materials))
    assert solver.factorizations == before and solver.updates >= 1
    assert contacts[0].active.all()  # pressed together again
    # as accurate as a fresh factorization (the raw residual is not a usable measure:
    # the penalty rows amplify round-off far beyond what the displacements need)
    rhs = _load_vector(project, mesh, materials)[free] + solver._penalty()[1]
    direct = make_solver(K_c2.tocsr(), near_null)(rhs)
    assert np.abs(u2[free] - direct).max() < 1e-6 * np.abs(direct).max()


# --- Coulomb friction ----------------------------------------------------------------


def _sheared_stack(friction: float, shear: float, kind=ConnectionKind.CONTACT) -> Project:
    """Lower block fixed at its base; a flat upper block is pressed down by 1000 N and
    pushed sideways (x) by `shear` N on its top face. A roller on one side face keeps it
    from drifting or turning sideways; along x only contact (and friction) holds it. The
    block is thin so the overturning moment barely changes the pressure (2.5 MPa ± 0.45)."""
    lower, upper = _box(0, 0, 0, 20, 20, 10), _box(0, 0, 10, 20, 20, 3)
    project = Project(parts=[Part(0, "lower", lower), Part(1, "upper", upper)])

    def face(pid, pt):
        return FaceRef(pid, face_at(project.part(pid).shape, pt))

    project.fixtures = [
        Fixture(FixtureKind.FIXED, [face(0, (10, 10, 0))]),
        Fixture(FixtureKind.ROLLER, [face(1, (10, 0, 11.5))]),  # no sideways drift / yaw
    ]
    project.connections = [
        Connection(kind, [face(0, (10, 10, 10))], [face(1, (10, 10, 10))], friction=friction)
    ]
    project.loads = [
        Load(LoadKind.FORCE, [face(1, (10, 10, 20))], vector=(shear, 0, -1000.0)),
    ]
    return project


def _top_shift(mesh, result) -> float:
    top = np.isclose(mesh.nodes[:, 2], 13.0)
    return float(result.displacement[top, 0].mean())


def test_friction_holds_a_pushed_block_like_a_bond():
    """τ = 0.5 MPa < μ p = 0.4 × (2.05…2.95) MPa everywhere: every pair sticks and the
    joint behaves as if bonded."""
    bonded = _sheared_stack(0.0, 200.0, ConnectionKind.BONDED)
    mesh, ref = _solve(bonded)
    mesh2, r = _solve(_sheared_stack(0.4, 200.0))
    closed, total, slipping = r.contact[0]
    # the rim lifts a little and its last row of pairs, nearly unloaded, slips: the core holds
    assert closed > 0.9 * total and slipping < 0.15 * closed
    assert _top_shift(mesh2, r) == pytest.approx(_top_shift(mesh, ref), rel=0.05)
    # the base carries the full shear and the full normal load (the sideways reaction is
    # the Poisson expansion of the pressed blocks held back by the sticking interface)
    assert r.reactions[0][[0, 2]] == pytest.approx([-200.0, 1000.0], abs=1.0)


def test_block_pushed_beyond_the_friction_limit_slides_away():
    """F = 500 N > μ N = 400 N: the upper block has nothing else holding it."""
    with pytest.raises(SolverError, match="contact unstable"):
        _solve(_sheared_stack(0.4, 500.0))


def test_frictionless_contact_cannot_hold_shear():
    with pytest.raises(SolverError, match="contact unstable"):
        _solve(_sheared_stack(0.0, 50.0))


def _sprung_stack(friction: float, shear: float) -> Project:
    """The sheared stack of `_sheared_stack` plus a slender rod (2x2x40 mm, axial
    stiffness EA/L = 21 kN/mm) bonded to the side of the upper block and fixed at its far
    end: whatever the friction cannot hold goes through the rod."""
    project = _sheared_stack(friction, shear)
    rod = _box(20, 9, 10.5, 40, 2, 2)
    project.parts.append(Part(2, "rod", rod))
    upper = project.part(1).shape
    project.fixtures.append(Fixture(FixtureKind.FIXED, [FaceRef(2, face_at(rod, (60, 10, 11.5)))]))
    project.connections.append(
        Connection(
            ConnectionKind.BONDED,
            [FaceRef(1, face_at(upper, (20, 10, 11.5)))],
            [FaceRef(2, face_at(rod, (20, 10, 11.5)))],
        )
    )
    return project


def test_sliding_contact_transmits_exactly_mu_times_the_normal_force():
    """Coulomb: with F = 700 N > μ N = 400 N the block slides and the rod carries the
    excess F − μ N; with F = 200 N the friction holds and the rod carries nothing."""
    _, held = _solve(_sprung_stack(0.4, 200.0))
    closed, _, slipping = held.contact[0]
    assert slipping < 0.2 * closed  # only the lightly pressed rim
    assert abs(held.reactions[2][0]) < 0.03 * 200.0  # the rod
    _, slid = _solve(_sprung_stack(0.4, 700.0))
    closed, _, slipping = slid.contact[0]
    assert slipping == closed
    assert slid.reactions[2][0] == pytest.approx(-(700.0 - 0.4 * 1000.0), rel=0.05)
    assert slid.reactions[0][0] == pytest.approx(-0.4 * 1000.0, rel=0.05)


def _bolted_lap(friction: float, shear: float, preload: float) -> Project:
    """Two 40x30x5 plates joined by one M10 bolt (preload P) with friction between them;
    the lower plate is fixed at its base and the upper one pushed sideways by F."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.gp import gp_Dir

    from kstruct.geometry.samples import _hole
    from kstruct.model import Bolt

    def plate(z0):
        shape = _box(0, 0, z0, 40, 30, 5)
        return BRepAlgoAPI_Cut(shape, _hole(20, 15, z0 - 1, gp_Dir(0, 0, 1), 5.5, 7)).Shape()

    lower, upper = plate(0), plate(5)
    project = Project(parts=[Part(0, "lower", lower), Part(1, "upper", upper)])
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(lower, (20, 15, 0)))])]
    project.connections = [
        Connection(
            ConnectionKind.CONTACT,
            [FaceRef(0, face_at(lower, (5, 5, 5)))],
            [FaceRef(1, face_at(upper, (5, 5, 5)))],
            friction=friction,
        )
    ]
    project.bolts = [
        Bolt(
            FaceRef(0, face_at(lower, (25.5, 15, 2.5))),
            FaceRef(1, face_at(upper, (25.5, 15, 7.5))),
            "M10",
            "8.8",
            preload,
        )
    ]
    project.loads = [
        Load(LoadKind.FORCE, [FaceRef(1, face_at(upper, (0, 15, 7.5)))], vector=(shear, 0, 0))
    ]
    return project


def test_friction_relieves_the_bolt_of_part_of_the_shear():
    """Without friction the bolt carries the whole 1000 N; with μ = 0.2 the preloaded
    interface takes a good part of it. (The plates have no head bearing faces here, so the
    bolt pulls on the hole walls and the plates dish: the friction grip is well below μ·P.)"""
    _, plain = _solve(_bolted_lap(0.0, 1000.0, 10_000.0))
    project = _bolted_lap(0.2, 1000.0, 10_000.0)
    mesh, gripped = _solve(project)
    assert plain.bolts[0].shear == pytest.approx(1000.0, rel=0.05)
    assert gripped.contact_converged
    assert gripped.bolts[0].shear < 0.6 * plain.bolts[0].shear
    assert gripped.bolts[0].axial == pytest.approx(10_000.0, rel=0.05)
    # the same model gives the same answer (the solver path used to depend on timing)
    again = solve_static(project, mesh, {p.id: STEEL for p in project.parts})
    assert again.bolts[0].shear == pytest.approx(gripped.bolts[0].shear, rel=1e-9)


def test_unsettled_contact_iteration_is_flagged(monkeypatch):
    """A contact solve that runs out of iterations must say so instead of passing off an
    intermediate state as the answer, and the summary must warn about it."""
    import kstruct.fem.contact as contact
    from kstruct import standards
    from kstruct.report.summary import summarize

    project = _sheared_stack(0.4, 200.0)
    _, settled = _solve(project)
    assert settled.contact_converged
    monkeypatch.setattr(contact, "MAX_FRICTION_SWEEPS", 2)  # far too few anchor sweeps
    _, cut = _solve(project)
    assert not cut.contact_converged
    summary = summarize(project, cut, standards.effective_pack(project))
    assert "수렴하지 않았습니다" in summary.notes[0]


def test_rim_pairs_opening_during_friction_sweeps_do_not_exhaust_the_loop(monkeypatch):
    """Under a bolt preload with friction the clamped area shrinks while the anchors
    settle: rim pairs open one or two at a time between friction sweeps. Those openings
    follow the friction relaxation and must not use up the active-set iteration budget;
    they did, and the three-bolt sample at the normal mesh came back "not converged"
    (here the budget is cut to 5 so the coarse mesh shows it)."""
    import kstruct.fem.contact as contact
    from kstruct.fem.bolts import hole_axis, recommended_preload, suggest_size
    from kstruct.geometry.contacts import find_touching_faces
    from kstruct.geometry.samples import bolted_plates, write_step
    from kstruct.geometry.step_import import load_cad
    from kstruct.model import Bolt

    project = load_cad(write_step(bolted_plates(), _tmp_step()))
    lower, upper = (p.shape for p in project.parts)
    project.connections = find_touching_faces(project)
    project.connections[0].kind = ConnectionKind.CONTACT
    project.connections[0].friction = 0.2
    for x, y in ((10, 10), (70, 10), (40, 50)):
        a = FaceRef(0, face_at(lower, (x + 5.5, y, 2.5)))
        b = FaceRef(1, face_at(upper, (x + 5.5, y, 7.5)))
        size = suggest_size(min(hole_axis(project, r)[2] for r in (a, b)))
        project.bolts.append(Bolt(a, b, size, "8.8", recommended_preload(size, "8.8")))
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(lower, (40, 30, 0)))])]
    project.loads = [
        Load(LoadKind.FORCE, [FaceRef(1, face_at(upper, (40, 30, 10)))], vector=(1500.0, 0, 0))
    ]
    monkeypatch.setattr(contact, "MAX_ITERATIONS", 5)
    _, result = _solve(project)
    assert result.contact_converged
    assert result.applied_load[0] == pytest.approx(1500.0)


def _tmp_step():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp()) / "bolted.step"


def _soft_cantilever(kind: ConnectionKind) -> Project:
    """A soft 200x20x4 plastic strip fixed at x = 0 with a 30x20x20 steel block lying on
    its free end (connection `kind`), both under their own weight."""
    strip, block = _box(0, 0, 0, 200, 20, 4), _box(170, 0, 4, 30, 20, 20)
    project = Project(parts=[Part(0, "strip", strip), Part(1, "block", block)])
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(strip, (0, 10, 2)))])]
    project.connections = [
        Connection(
            kind,
            [FaceRef(0, face_at(strip, (185, 10, 4)))],
            [FaceRef(1, face_at(block, (185, 10, 4)))],
        )
    ]
    project.loads = [Load(LoadKind.GRAVITY, [], vector=(0.0, 0.0, -9810.0))]
    return project


def test_a_block_lying_on_a_soft_strip_weighs_on_it_in_full():
    """Contact solves keep parts held by contact alone from being singular with tiny
    springs to the ground. On a soft structure that deflects far those springs took a real
    share of the load (a plastic bracket handed them 40 % of its weight, deflecting a
    fifth as far): they must end up carrying nothing. The block then presses on the strip
    like a bonded one, and the fixture holds the whole weight."""
    plastic = Material("p", "p", "plastic", 2_800.0, 0.35, 1.4e-9, 60.0, 70.0)
    materials = {0: plastic, 1: STEEL}
    bonded_project = _soft_cantilever(ConnectionKind.BONDED)
    mesh = generate_mesh(bonded_project, "coarse")
    bonded = solve_static(bonded_project, mesh, materials)
    project = _soft_cantilever(ConnectionKind.CONTACT)
    lying = solve_static(project, generate_mesh(project, "coarse"), materials)
    weight = 9810.0 * (200 * 20 * 4 * 1.4e-9 + 30 * 20 * 20 * 7.85e-9)
    assert lying.reactions[0][2] == pytest.approx(weight, rel=1e-4)
    tip = lambda r: r.displacement.reshape(-1, 3)[:, 2].min()  # noqa: E731
    # beam theory for the strip alone, the block as a load at x = 185: about 8 mm
    assert tip(bonded) < -5.0
    # a block that only lies on the strip does not stiffen it: a little more than bonded
    assert tip(lying) == pytest.approx(tip(bonded), rel=0.1)
    assert tip(lying) <= tip(bonded)


def _on_rubber(below: ConnectionKind, above: ConnectionKind, friction: float) -> Project:
    """A soft strip fixed at one end with two steel blocks stacked on its free end."""
    strip, block = _box(0, 0, 0, 60, 20, 10), _box(35, 0, 10, 25, 20, 10)
    top = _box(40, 2, 20, 15, 15, 10)
    p = Project(parts=[Part(0, "strip", strip), Part(1, "block", block), Part(2, "top", top)])

    def on(part, point):
        return FaceRef(part, face_at(p.parts[part].shape, point))

    p.fixtures = [Fixture(FixtureKind.FIXED, [on(0, (0, 10, 5))])]
    p.connections = [
        Connection(below, [on(0, (37, 10, 10))], [on(1, (37, 10, 10))]),
        Connection(above, [on(1, (45, 10, 20))], [on(2, (45, 10, 20))]),
    ]
    for joint in p.connections:
        joint.friction = friction if joint.kind == ConnectionKind.CONTACT else 0.0
    p.loads = [Load(LoadKind.GRAVITY, [], vector=(0.0, 0.0, -9810.0))]
    return p


def test_steel_blocks_on_soft_rubber_weigh_what_they_weigh():
    """Rubber of 5 MPa under steel: with the joint between the blocks as springs of 1e6
    times the stiffness of steel round-off took 1 % of the weight, and stabilising springs
    sized by the steel held a quarter of it (or the friction solve ended "unstable")."""
    bonded, contact = ConnectionKind.BONDED, ConnectionKind.CONTACT
    rubber = Material("r", "r", "plastic", 5.0, 0.45, 1.2e-9, 20.0, 25.0)
    materials = {0: rubber, 1: STEEL, 2: STEEL}
    weight = 9810 * (60 * 20 * 10 * 1.2e-9 + (25 * 20 * 10 + 15 * 15 * 10) * 7.85e-9)
    mesh = generate_mesh(_on_rubber(bonded, bonded, 0.0), "coarse")
    glued = solve_static(_on_rubber(bonded, bonded, 0.0), mesh, materials)
    sag = {}
    for below, above, friction in (
        (contact, bonded, 0.0),
        (contact, bonded, 0.3),
        (bonded, contact, 0.3),
        (contact, contact, 0.3),
    ):
        r = solve_static(_on_rubber(below, above, friction), mesh, materials)
        assert r.reactions[0][2] == pytest.approx(weight, rel=2e-4)
        assert r.contact_converged
        sag[below, above, friction] = -r.displacement[:, 2].min()
    # steel resting on steel sinks with it like one glued piece; loose on the strip the
    # blocks stiffen it less, so it sags a little more
    glued_sag = -glued.displacement[:, 2].min()
    assert sag[bonded, contact, 0.3] == pytest.approx(glued_sag, rel=1e-3)
    assert glued_sag < sag[contact, bonded, 0.3] < 1.1 * glued_sag
    assert sag[contact, contact, 0.3] == pytest.approx(sag[contact, bonded, 0.3], rel=1e-3)
    assert sag[contact, bonded, 0.0] >= sag[contact, bonded, 0.3]


@pytest.mark.parametrize("thickness, modulus", [(12.0, 2_600.0), (6.0, 210_000.0)])
def test_a_box_on_a_sagging_shelf_does_not_slide_by_itself(thickness, modulus):
    """Nothing pushes the box sideways: as the shelf bends under it every pair slips a
    little, and cut back pair by pair those forces add up to the grip in a sweep that has
    not settled. That was taken for the whole box sliding off ("contact unstable")."""
    shelf, box = _box(0, 0, 0, 200, 60, thickness), _box(110, 5, thickness, 80, 50, 60)
    project = Project(parts=[Part(0, "shelf", shelf), Part(1, "box", box)])
    top = (150, 30, thickness)
    project.connections = [
        Connection(
            ConnectionKind.CONTACT,
            [FaceRef(0, face_at(shelf, top))],
            [FaceRef(1, face_at(box, top))],
            friction=0.3,
        )
    ]
    root = [FaceRef(0, face_at(shelf, (0, 30, thickness / 2)))]
    project.fixtures = [Fixture(FixtureKind.FIXED, root)]
    project.loads = [Load(LoadKind.GRAVITY, [], vector=(0.0, 0.0, -9810.0))]
    material = Material("m", "m", "steel", modulus, 0.3, 7.85e-9, 250.0, 400.0)
    mesh = generate_mesh(project, "coarse")
    rough = solve_static(project, mesh, {0: material, 1: STEEL})
    assert rough.contact_converged
    weight = 9810 * 7.85e-9 * (200 * 60 * thickness + 80 * 50 * 60)
    assert rough.reactions[0] == pytest.approx([0.0, 0.0, weight], abs=1e-3 * weight)
    # friction between them changes next to nothing
    project.connections[0].friction = 0.0
    smooth = solve_static(project, mesh, {0: material, 1: STEEL})
    sag = [-r.displacement[:, 2].min() for r in (rough, smooth)]
    assert sag[0] == pytest.approx(sag[1], rel=0.01)


# --- parts that slide as a whole, or hang over a gap ---------------------------------------


def _pushed_block(forces, stiffness) -> Project:
    """A 20 mm block pressed onto the floor with 1000 N (μ 0.3) and pushed along x and y,
    each way against a face on springs."""
    from kstruct.model import Floor

    shape = _box(0, 0, 0, 20, 20, 20)
    project = Project(parts=[Part(0, "block", shape)], floor=Floor(0.0, 0.3))

    def on(point):
        return [FaceRef(0, face_at(shape, point))]

    project.fixtures = [
        Fixture(FixtureKind.ELASTIC, on((20, 10, 10)), stiffness=stiffness[0]),
        Fixture(FixtureKind.ELASTIC, on((10, 20, 10)), stiffness=stiffness[1]),
    ]
    project.loads = [
        Load(LoadKind.FORCE, on((10, 10, 20)), vector=(0, 0, -1000.0)),
        Load(LoadKind.FORCE, on((0, 10, 10)), vector=(forces[0], 0, 0)),
        Load(LoadKind.FORCE, on((10, 0, 10)), vector=(0, forces[1], 0)),
    ]
    return project


@pytest.mark.parametrize(
    "forces, stiffness",
    [((400.0, 300.0), (1000.0, 100.0)), ((300.0, 100.0), (200.0, 2000.0))],
)
def test_friction_points_against_the_way_a_part_slides(forces, stiffness):
    """k u + μN u/|u| = F: the block goes where the springs are soft, not where it is
    pushed. The friction used to keep the direction of the push, and the springs of the
    first case got 160 and 120 N instead of 247 and 42 N."""
    from scipy.optimize import fsolve

    F, k, grip = np.array(forces), np.array(stiffness), 300.0
    u = fsolve(lambda u: k * u + grip * u / np.linalg.norm(u) - F, (1 - grip / 600.0) * F / k)
    project = _pushed_block(forces, stiffness)
    result = solve_static(project, generate_mesh(project, "coarse"), {0: STEEL})
    held = [-result.reactions[0][0], -result.reactions[1][1]]
    assert held == pytest.approx(k * u, abs=0.5)
    assert -result.floor_reaction[:2] == pytest.approx(grip * u / np.linalg.norm(u), abs=0.5)


def _clamped_plate(pull: float) -> Project:
    """A plate between two blocks pressed together with 1000 N (μ 0.3 on both sides: a grip
    of 600 N), pulled out against a spring of 50 N/mm."""
    shapes = [_box(0, 0, 0, 40, 40, 10), _box(5, 0, 10, 60, 40, 5), _box(0, 0, 15, 40, 40, 10)]
    project = Project(parts=[Part(i, f"p{i}", s) for i, s in enumerate(shapes)])

    def on(part, point):
        return [FaceRef(part, face_at(shapes[part], point))]

    project.connections = [
        Connection(ConnectionKind.CONTACT, on(0, (20, 20, 10)), on(1, (20, 20, 10)), friction=0.3),
        Connection(ConnectionKind.CONTACT, on(1, (20, 20, 15)), on(2, (20, 20, 15)), friction=0.3),
    ]
    project.fixtures = [
        Fixture(FixtureKind.FIXED, on(0, (20, 20, 0))),
        Fixture(FixtureKind.DISPLACEMENT, on(2, (20, 20, 25)), displacement=(0.0, 0.0, None)),
        Fixture(FixtureKind.ELASTIC, on(1, (65, 20, 12.5)), stiffness=50.0),
    ]
    project.loads = [
        Load(LoadKind.FORCE, on(2, (20, 20, 25)), vector=(0, 0, -1000.0)),
        Load(LoadKind.FORCE, on(1, (65, 20, 12.5)), vector=(pull, 0, 0)),
    ]
    return project


@pytest.mark.parametrize("pull", [612.0, 900.0])
def test_a_plate_pulled_out_of_a_clamp_is_held_by_the_grip_and_the_spring(pull):
    """Nothing but friction holds the plate sideways while it slides: it drifted for good,
    the stabilising springs could not be let go of and kept 1.5 % of the load."""
    project = _clamped_plate(pull)
    materials = {i: STEEL for i in range(3)}
    result = solve_static(project, generate_mesh(project, "coarse"), materials)
    assert -result.reactions[2][0] == pytest.approx(pull - 600.0, abs=0.1)
    assert sum(result.reactions) + result.applied_load == pytest.approx(np.zeros(3), abs=1e-3)
    assert result.contact_converged


def test_a_block_may_slide_far_on_the_floor():
    """The floor has no end: 100 N beyond the grip on a spring of 5 N/mm are 20 mm."""
    project = _pushed_block((400.0, 0.0), (5.0, 100.0))
    del project.loads[2]
    result = solve_static(project, generate_mesh(project, "coarse"), {0: STEEL})
    assert -result.reactions[0][0] == pytest.approx(100.0, abs=0.1)
    assert result.displacement[:, 0].mean() == pytest.approx(20.0, rel=0.005)


def test_a_part_that_slid_off_is_reported():
    project = _clamped_plate(3000.0)  # 48 mm on blocks 40 mm long
    with pytest.raises(SolverError, match="contact unstable"):
        solve_static(project, generate_mesh(project, "coarse"), {i: STEEL for i in range(3)})


def test_a_bolted_joint_that_slips_leaves_the_rest_to_the_bolt():
    """Beyond the grip μ N of the joint the bolt carries F − μ N in shear (the plates used
    to turn about it, "contact unstable")."""
    project = _bolted_lap(0.2, 6000.0, 5000.0)
    result = solve_static(project, generate_mesh(project, "coarse"), {0: STEEL, 1: STEEL})
    bolt = result.bolts[0]
    assert bolt.shear == pytest.approx(6000.0 - 0.2 * bolt.axial, rel=0.005)
    assert np.abs(result.displacement[:, 1]).max() < 0.5 * np.abs(result.displacement[:, 0]).max()


@pytest.mark.parametrize("push", [0.0, 150.0])
def test_a_block_over_a_gap_lands_below_and_not_beside(push):
    """Pressed down through a gap it lies there as one that touched from the start: the
    same stresses, g lower. The friction used to hold it where the first solves had thrown
    it, 1 mm aside of a gap of 0.02 mm."""
    results = {}
    for gap in (0.0, 0.02, 0.5):
        plate, block = _box(0, 0, 0, 60, 40, 8), _box(10, 10, 8 + gap, 30, 20, 20)
        project = Project(parts=[Part(0, "plate", plate), Part(1, "block", block)])
        top = [FaceRef(1, face_at(block, (25, 20, 28 + gap)))]
        project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(plate, (30, 20, 0)))])]
        project.connections = [
            Connection(
                ConnectionKind.CONTACT,
                [FaceRef(0, face_at(plate, (25, 20, 8)))],
                [FaceRef(1, face_at(block, (25, 20, 8 + gap)))],
                friction=0.3,
            )
        ]
        project.loads = [Load(LoadKind.FORCE, top, vector=(push, 0, -1000.0))]
        mesh = generate_mesh(project, "coarse")
        r = results[gap] = solve_static(project, mesh, {0: STEEL, 1: STEEL})
        assert r.contact_converged
        assert np.abs(r.displacement[:, :2]).max() < 0.02 * gap + 1e-3
        assert -r.displacement[:, 2].min() == pytest.approx(gap, abs=1e-3)
        assert r.von_mises.max() == pytest.approx(results[0.0].von_mises.max(), rel=0.02)
