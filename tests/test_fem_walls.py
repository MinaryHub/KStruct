"""Walls: a part leans on a wall (pushes, lets go, holds by friction) or is attached to it
(bolted / glued: the touching surface is held fixed).

Theory: a block pushed against a wall by P is pushed back by exactly P. A block pressed
against a wall by P, with no floor, hangs by friction while μ P ≥ W and slides down
otherwise (Coulomb). A bar attached to a wall at one end is a cantilever:
δ = F L³ / (3 E I) and f₁ = (1.875²/2π) √(E I / (ρ A L⁴)).
"""

import numpy as np
import pytest

from kstruct.fem import SolverError, generate_mesh, solve_static
from kstruct.fem.constraints import ConstraintError
from kstruct.fem.modal import solve_modal
from kstruct.fem.nonlinear import solve_nonlinear
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import (
    GRAVITY,
    FaceRef,
    Floor,
    Load,
    LoadKind,
    Material,
    Part,
    Project,
    Wall,
)

STEEL = Material("s", "s", "steel", 210_000.0, 0.3, 7.85e-9, 250.0, 400.0)


def _solve(project, quality="coarse"):
    mesh = generate_mesh(project, quality)
    return mesh, solve_static(project, mesh, {p.id: STEEL for p in project.parts})


def _pressed_block(push: float, floor: bool, friction: float = 0.3) -> Project:
    """A 20 x 20 x 20 block at x 0..20 against a wall x = 0 (facing +X), pushed toward the
    wall on its right face by `push` N, with its own weight."""
    block = _box(0, 0, 0, 20, 20, 20)
    project = Project(parts=[Part(0, "block", block)])
    project.walls = [Wall(axis=0, position=0.0, side=1, friction=friction)]
    if floor:
        project.floor = Floor(0.0, friction)
    right = FaceRef(0, face_at(block, (20, 10, 10)))
    project.loads = [
        Load(LoadKind.FORCE, [right], vector=(-push, 0.0, 0.0)),
        Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY)),
    ]
    return project


def test_a_wall_pushes_back_with_the_push_and_the_floor_carries_the_weight():
    weight = STEEL.density * GRAVITY * 20**3
    _, result = _solve(_pressed_block(500.0, floor=True, friction=0.0))
    (wall,) = result.wall_reactions
    assert wall == pytest.approx([500.0, 0.0, 0.0], abs=1e-3 * 500)
    assert result.floor_reaction == pytest.approx([0.0, 0.0, weight], abs=1e-3 * weight)
    assert result.walls[0][0] > 0  # pressed
    # with friction the shares depend on how the block sticks (its Poisson bulge is held
    # by the wall and the floor), but together they balance the loads exactly, also at
    # the nodes in the corner that belong to both
    _, result = _solve(_pressed_block(500.0, floor=True, friction=0.3))
    total = result.wall_reactions[0] + result.floor_reaction
    assert total == pytest.approx(-result.applied_load, abs=1e-3 * 500)


def test_a_block_hangs_on_a_wall_by_friction_only_while_mu_p_exceeds_its_weight():
    weight = STEEL.density * GRAVITY * 20**3  # 0.616 N; mu = 0.3
    held = _pressed_block(3.0 * weight / 0.3, floor=False)  # mu P = 3 W
    _, result = _solve(held)
    (wall,) = result.wall_reactions
    assert wall[2] == pytest.approx(weight, rel=1e-3)  # friction carries the weight
    assert wall[0] == pytest.approx(3.0 * weight / 0.3, rel=1e-3)
    slides = _pressed_block(0.5 * weight / 0.3, floor=False)  # mu P = W / 2
    with pytest.raises(SolverError, match="contact unstable"):
        _solve(slides)


def _wall_bar() -> tuple[Project, FaceRef]:
    """A 200 x 20 x 20 bar sticking out of a wall x = 0 (attached), loaded at its tip."""
    bar = _box(0, 0, 0, 200, 20, 20)
    project = Project(parts=[Part(0, "bar", bar)])
    project.walls = [Wall(axis=0, position=0.0, side=1, attached=True)]
    return project, FaceRef(0, face_at(bar, (200, 10, 10)))


def test_a_bar_attached_to_a_wall_is_a_cantilever():
    project, tip = _wall_bar()
    force = 1000.0
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(0.0, 0.0, -force))]
    mesh, result = _solve(project, "fine")
    inertia = 20 * 20**3 / 12
    expected = force * 200**3 / (3 * STEEL.youngs_modulus * inertia)
    end = np.isclose(mesh.nodes[:, 0], 200)
    # Timoshenko shear and the fully clamped root add a little on top of Euler-Bernoulli
    assert -result.displacement[end, 2].mean() == pytest.approx(expected, rel=0.06)
    (wall,) = result.wall_reactions
    assert wall[2] == pytest.approx(force, rel=1e-6)
    assert result.walls == [None]  # attached: no contact state
    assert not result.reactions  # no fixture at all


def test_a_bar_attached_to_a_wall_vibrates_like_a_cantilever():
    project, _ = _wall_bar()
    project.n_modes = 1
    mesh = generate_mesh(project, "fine")
    result = solve_modal(project, mesh, {0: STEEL})
    area, inertia = 20 * 20, 20 * 20**3 / 12
    f1 = (
        1.875**2
        / (2 * np.pi)
        * np.sqrt(STEEL.youngs_modulus * inertia / (STEEL.density * area * 200**4))
    )
    assert result.frequencies[0] == pytest.approx(f1, rel=0.04)


def test_attached_wall_in_the_nonlinear_analysis_matches_the_linear_one():
    project, tip = _wall_bar()
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(0.0, 0.0, -1000.0))]
    project.plasticity = True
    mesh = generate_mesh(project, "coarse")
    nonlinear = solve_nonlinear(project, mesh, {0: STEEL})
    project.plasticity = False
    linear = solve_static(project, mesh, {0: STEEL})
    assert nonlinear.wall_reactions[0][2] == pytest.approx(1000.0, rel=1e-6)
    assert nonlinear.displacement[:, 2].min() == pytest.approx(
        linear.displacement[:, 2].min(), rel=1e-4
    )


def test_a_part_inside_a_wall_or_touching_nothing_is_an_error():
    block = _box(0, 0, 0, 20, 20, 20)
    project = Project(parts=[Part(0, "block", block)])
    project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
    project.walls = [Wall(axis=0, position=5.0, side=1)]  # cuts through the block
    with pytest.raises(ConstraintError, match="벽 안"):
        _solve(project)
    project.walls = [Wall(axis=0, position=-5.0, side=1)]  # 5 mm away: holds nothing
    with pytest.raises(ConstraintError, match="벽"):
        _solve(project)
