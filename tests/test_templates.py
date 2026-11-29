"""Condition templates and the plane-of-symmetry helper (UX-7)."""

import pytest

from kstruct import standards, templates
from kstruct.fem import generate_mesh, solve_static
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box, bolted_plates, l_bracket
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind, Part, Project
from kstruct.report.summary import summarize


def _project(shape) -> Project:
    return Project(parts=[Part(0, "p", shape, "s235")])


def test_hole_fixture_lands_on_every_hole_of_that_size(tmp_path):
    source = _project(l_bracket())
    holes = [
        FaceRef(0, i)
        for i in range(12)
        if templates.signature(source, FaceRef(0, i))["kind"] == "cylinder"
    ]
    fixture = Fixture(FixtureKind.FIXED, holes[:1])  # saved from one hole
    gravity = Load(LoadKind.GRAVITY, [], vector=(0, 0, -9810.0))
    template = templates.make_template(source, [fixture], [gravity])
    path = tmp_path / "templates.json"
    templates.save_library(path, {"holes": template})
    loaded = templates.load_library(path)["holes"]

    target = _project(l_bracket())
    fixtures, loads, missed = templates.apply_template(target, loaded)
    assert missed == 0 and len(fixtures) == 1 and loads[0].kind == LoadKind.GRAVITY
    radius = templates.signature(source, holes[0])["radius"]
    same = [r for r in holes if abs(templates.signature(source, r)["radius"] - radius) < 1e-9]
    assert sorted(fixtures[0].faces, key=lambda r: r.face_index) == same

    # a model without such holes: the fixture is left out and counted
    plain = _project(_box(0, 0, 0, 50, 50, 10))
    fixtures, loads, missed = templates.apply_template(plain, loaded)
    assert fixtures == [] and missed == 1 and len(loads) == 1


def test_plane_matches_by_direction_and_area():
    a = _project(_box(0, 0, 0, 40, 20, 10))
    top = FaceRef(0, face_at(a.parts[0].shape, (20, 10, 10)))
    load = Load(LoadKind.PRESSURE, [top], magnitude=1.0)
    template = templates.make_template(a, [], [load])
    moved = _project(_box(100, 0, 0, 40, 20, 10))  # same box elsewhere: still matches
    _, loads, missed = templates.apply_template(moved, template)
    assert missed == 0 and len(loads[0].faces) == 1
    other = _project(_box(0, 0, 0, 40, 30, 10))  # bigger top face: no match
    _, loads, missed = templates.apply_template(other, template)
    assert loads == [] and missed == 1


def test_bolted_plates_template_keeps_its_holes():
    project = Project(
        parts=[Part(i, f"p{i}", s, "s235") for i, s in enumerate(_solids(bolted_plates()))]
    )
    hole = next(
        FaceRef(0, i)
        for i in range(30)
        if templates.signature(project, FaceRef(0, i))["kind"] == "cylinder"
    )
    template = templates.make_template(project, [Fixture(FixtureKind.FIXED, [hole])], [])
    fixtures, _, _ = templates.apply_template(project, template)
    assert len(fixtures[0].faces) >= 6  # three holes in each plate


def _solids(shape):
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    out = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        out.append(explorer.Current())
        explorer.Next()
    return out


def test_half_model_with_a_plane_of_symmetry_gives_the_full_stress():
    """A bar pulled at both ends equals half of it pulled at one end with the cut plane
    on a symmetry roller; the summary explains what the reactions then mean."""
    half = _box(0, 0, 0, 50, 10, 10)
    project = _project(half)
    cut = FaceRef(0, face_at(half, (0, 5, 5)))
    project.fixtures = [
        Fixture(FixtureKind.ROLLER, [cut], symmetry=True),
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(half, (25, 0, 5)))]),
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(half, (25, 5, 0)))]),
    ]
    end = FaceRef(0, face_at(half, (50, 5, 5)))
    project.loads = [Load(LoadKind.FORCE, [end], vector=(10_000.0, 0, 0))]
    mats = standards.project_materials(project)
    mesh = generate_mesh(project, "coarse")
    result = solve_static(project, mesh, {0: mats["s235"]})
    assert result.von_mises.max() == pytest.approx(100.0, rel=1e-3)  # 10 kN / 100 mm²
    summary = summarize(project, result, standards.effective_pack(project))
    assert any(n.startswith("대칭면을 지정해") for n in summary.notes)

    from kstruct.report.describe import describe_fixture

    assert describe_fixture(project, project.fixtures[0]).startswith("대칭면")
