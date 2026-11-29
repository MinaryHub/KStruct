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


def test_generous_bracket_gets_fillet_and_thinner_wall():
    _, summary = _run(_bracket(200.0))
    fillet, thinner = summary.advice
    assert "필렛 없는 오목 모서리" in fillet
    p = summary.parts[0]
    t = 8.0 * math.sqrt(p.target / p.governing_fos)  # bending: σ ∝ 1/t²
    assert "두께 8 mm" in thinner and f"{t:.3g} mm" in thinner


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
    assert f"{k:.2f}배" in load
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
    assert "두께는 4 mm" in thickness
    assert f"×{math.sqrt(r):.2f}" in thickness and f"×{r:.2f}" in thickness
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
