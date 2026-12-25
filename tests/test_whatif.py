"""'재료 바꿔 보기': a one-material linear model gets the same answer as a new analysis
(stresses unchanged, displacements scaled by the modulus ratio), and the cases where that
is not exact are refused with a reason."""

from dataclasses import replace

import numpy as np
import pytest

from kstruct.fem import generate_mesh, solve_static
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind, Material, Part, Project
from kstruct.whatif import swap_material, why_not_exact

STEEL = Material("s", "s", "steel", 210_000.0, 0.3, 7.85e-9, 235.0, 360.0)
STRONG = replace(STEEL, id="h", name="h", youngs_modulus=190_000.0, yield_strength=600.0)


def _bar() -> Project:
    shape = _box(0, 0, 0, 60, 10, 10)
    project = Project(parts=[Part(0, "bar", shape, "s")])
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (0, 5, 5)))])]
    project.loads = [
        Load(LoadKind.FORCE, [FaceRef(0, face_at(shape, (60, 5, 5)))], vector=(0, 0, -300.0))
    ]
    return project


def test_swap_equals_a_new_analysis():
    project = _bar()
    mesh = generate_mesh(project, "coarse")
    steel = solve_static(project, mesh, {0: STEEL})
    tried, reason = swap_material(project, steel, STRONG)
    assert reason is None
    fresh = solve_static(project, mesh, {0: STRONG})
    peak = np.abs(fresh.stress).max()
    assert np.abs(tried.stress - fresh.stress).max() < 1e-6 * peak
    scale = np.abs(fresh.displacement).max()
    assert np.abs(tried.displacement - fresh.displacement).max() < 1e-6 * scale
    assert tried.displacement_magnitude.max() == pytest.approx(
        steel.displacement_magnitude.max() * 210 / 190, rel=1e-9
    )
    assert tried.safety_factor.min() == pytest.approx(fresh.safety_factor.min(), rel=1e-6)
    assert tried.safety_factor.min() == pytest.approx(
        steel.safety_factor.min() * 600 / 235, rel=1e-9
    )


def test_cases_that_need_a_new_analysis_are_refused():
    project = _bar()
    mesh = generate_mesh(project, "coarse")
    result = solve_static(project, mesh, {0: STEEL})
    aluminium = replace(STRONG, poisson_ratio=0.33)
    assert "푸아송비" in why_not_exact(project, result, aluminium)
    project.loads.append(Load(LoadKind.GRAVITY, vector=(0, 0, -9810.0)))
    assert "밀도" in why_not_exact(project, result, replace(STRONG, density=2.7e-9))
    assert why_not_exact(project, result, STRONG) is None  # same density: still exact
    project.loads.pop()
    project.fixtures.append(
        Fixture(FixtureKind.DISPLACEMENT, project.fixtures[0].faces, displacement=(0.1, 0, 0))
    )
    assert "강제 변위" in why_not_exact(project, result, STRONG)
    two = replace(result, materials={0: STEEL, 1: STRONG})
    assert "재료가 달라" in why_not_exact(_bar(), two, STRONG)


def test_a_uniform_temperature_and_the_envelope_need_a_new_analysis():
    from kstruct.fem.static import envelope, solve_cases
    from kstruct.model import LoadCase

    project = _bar()
    mesh = generate_mesh(project, "coarse")
    project.loads.append(Load(LoadKind.TEMPERATURE, magnitude=80.0))
    result = solve_static(project, mesh, {0: STEEL})
    assert "열응력" in why_not_exact(project, result, STRONG)

    # the envelope is only as exact as every case in it, not the one shown last
    project = _bar()
    hot = [*project.loads, Load(LoadKind.TEMPERATURE, magnitude=80.0)]
    project.cases = [LoadCase("a", list(project.loads)), LoadCase("b", hot)]
    env = envelope(solve_cases(project, mesh, {0: STEEL}))
    assert "열응력" in why_not_exact(project, env, STRONG)
