"""Design advice after a strength verdict (report/advice.py): what it says depends on
where the governing stress sits, and its numbers are the exact linear scalings."""

import math

import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.gp import gp_Dir

from kstruct import standards
from kstruct.fem import generate_mesh, solve_static
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box, _hole, l_bracket
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind, Part, Project
from kstruct.report.advice import linear_in_loads
from kstruct.report.summary import summarize


def _run(project, quality="normal"):
    mats = standards.project_materials(project)
    materials = {p.id: mats[p.material_id] for p in project.parts}
    mesh = generate_mesh(project, quality)
    result = solve_static(project, mesh, materials)
    return result, summarize(project, result, standards.effective_pack(project))


def _bracket(force):
    shape = l_bracket()
    project = Project(parts=[Part(0, "브래킷", shape, "s235")])
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (0, 30, 40)))])]
    top = [FaceRef(0, face_at(shape, (90, 30, 8)))]
    project.loads = [Load(LoadKind.FORCE, top, vector=(0, 0, -force))]
    return project


def test_nothing_to_say_when_the_margin_is_right():
    _, summary = _run(_bracket(2000.0))
    assert summary.parts[0].verdict.name == "OK" and summary.advice == []


def test_generous_bracket_gets_a_thinner_wall_only():
    """A part that is strong enough is not told to strengthen its corners as well."""
    _, summary = _run(_bracket(200.0))
    (thinner,) = summary.advice
    p = summary.parts[0]
    t = 8.0 * math.sqrt(p.target / p.governing_fos)  # bending: σ ∝ 1/t²
    assert "벽(8 mm)" in thinner and f"{t:.3g} mm" in thinner


def test_next_to_no_load_gets_no_thickness():
    """At the cap the safety factor is not known, so no thickness follows from it."""
    _, summary = _run(_bracket(1.0))
    (line,) = summary.advice
    assert "하중을 빠뜨리지 않았는지" in line and "mm" not in line


def test_load_factor_covers_every_part():
    """Two bars side by side, the brittle one with the larger recommended value: the load
    has to come down for the part that is furthest below its own."""
    steel, iron = _box(0, 0, 0, 100, 10, 10), _box(0, 50, 0, 100, 10, 10)
    project = Project(parts=[Part(0, "강철", steel, "s235"), Part(1, "주철", iron, "fc250")])
    project.fixtures = [
        Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(steel, (0, 5, 5)))]),
        Fixture(FixtureKind.FIXED, [FaceRef(1, face_at(iron, (0, 55, 5)))]),
    ]
    ends = [FaceRef(0, face_at(steel, (100, 5, 5)))], [FaceRef(1, face_at(iron, (100, 55, 5)))]

    def loads(k):
        return [
            Load(LoadKind.FORCE, ends[0], vector=(0, 0, -500.0 * k)),
            Load(LoadKind.FORCE, ends[1], vector=(0, 0, -300.0 * k)),
        ]

    project.loads = loads(1.0)
    _, summary = _run(project)
    k = min(p.governing_fos / p.target for p in summary.parts)
    line = next(a for a in summary.advice if "하중을 지금의" in a)
    shown = float(line.split("지금의 ")[1].split("배")[0])
    assert 0 <= k - shown < 0.01
    project.loads = loads(shown)
    _, scaled = _run(project)
    assert scaled.verdict.name == "OK"


def test_plate_with_a_hole_in_tension():
    plate = BRepAlgoAPI_Cut(
        _box(0, 0, 0, 200, 60, 5), _hole(100, 30, -1, gp_Dir(0, 0, 1), 10, 7)
    ).Shape()
    project = Project(parts=[Part(0, "판", plate, "s235")])
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(plate, (0, 30, 2.5)))])]
    end = [FaceRef(0, face_at(plate, (200, 30, 2.5)))]
    project.loads = [Load(LoadKind.FORCE, end, vector=(40_000.0, 0, 0))]
    result, summary = _run(project)
    hole, load, material = summary.advice
    assert "구멍(지름 20 mm)" in hole and "3배" in hole
    k = summary.parts[0].governing_fos / summary.parts[0].target
    assert f"{math.floor(k * 100) / 100:.2f}배" in load  # rounded down: it has to be enough
    assert "항복강도" in material

    # the load factor is exact: scaling the load by it lands on the target
    project.loads = [Load(LoadKind.FORCE, end, vector=(40_000.0 * k, 0, 0))]
    _, scaled = _run(project)
    assert scaled.parts[0].governing_fos == pytest.approx(summary.parts[0].target, rel=1e-6)


def test_thin_cantilever_gets_a_thickness_range_and_materials():
    plate = _box(0, 0, 0, 200, 40, 4)
    project = Project(parts=[Part(0, "판", plate, "s235")])
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(plate, (0, 20, 2)))])]
    end = [FaceRef(0, face_at(plate, (200, 20, 2)))]
    project.loads = [Load(LoadKind.FORCE, end, vector=(0, 0, -100.0))]
    _, summary = _run(project)
    p = summary.parts[0]
    r = p.target / p.governing_fos
    assert r > 1
    load, thickness, material = summary.advice
    assert "벽(4 mm)" in thickness
    assert f"{4 * math.sqrt(r):.3g} mm" in thickness and f"{4 * r:.3g} mm" in thickness
    # stronger steels with the same Poisson's ratio: an exact swap, named
    assert "후보:" in material


def test_scalings_are_only_claimed_for_linear_loads():
    project = _bracket(2000.0)
    project.loads.append(Load(LoadKind.TEMPERATURE, [], magnitude=50.0))

    class R:
        nonlinear = thermal = None

    assert not linear_in_loads(project, R())
    project.loads.pop()
    assert linear_in_loads(project, R())
