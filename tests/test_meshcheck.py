"""Mesh check: a bar in uniform tension (stress P/A everywhere, no singularity that
counts) gives the same safety factor and stretch on the next finer mesh; the check says
so, and the presets run coarse -> very fine."""

import pytest

from kstruct import standards
from kstruct.fem import generate_mesh, solve_static
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.meshcheck import ORDER, compare, finer
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind, Material, Part, Project
from kstruct.report.summary import summarize

STEEL = Material("s235", "s", "steel", 210_000.0, 0.3, 7.85e-9, 235.0, 360.0)


def test_finer_steps_through_the_presets():
    assert ORDER[0] == "coarse" and finer("coarse") == "normal"
    assert finer(ORDER[-1]) is None


def test_bar_in_tension_is_not_mesh_sensitive():
    shape = _box(0, 0, 0, 80, 10, 10)
    project = Project(parts=[Part(0, "bar", shape, "s235")])
    project.fixtures = [
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(shape, (0, 5, 5)))]),
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(shape, (40, 0, 5)))]),
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(shape, (40, 5, 0)))]),
    ]
    project.loads = [
        Load(LoadKind.PRESSURE, [FaceRef(0, face_at(shape, (80, 5, 5)))], magnitude=-100.0)
    ]
    pack = standards.effective_pack(project)
    runs = []
    for quality in ("coarse", "normal"):
        mesh = generate_mesh(project, quality)
        result = solve_static(project, mesh, {0: STEEL})
        runs.append((mesh, summarize(project, result, pack)))
    (m0, s0), (m1, s1) = runs
    check = compare("coarse", "normal", m0, m1, s0, s1)
    assert check.elements[1] > check.elements[0]
    assert check.fos[0] == pytest.approx(2.35, rel=0.02)  # 235 / 100 MPa
    assert abs(check.change(check.fos)) < 0.01
    assert abs(check.change(check.disp)) < 0.01
    assert not check.sensitive
