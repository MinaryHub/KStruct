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
    assert f"{math.floor(k * 100) / 100:.2f}배" in load  # never more than the target allows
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
        nonlinear = thermal = cases = None

    assert not linear_in_loads(project, R())
    project.loads.pop()
    assert linear_in_loads(project, R())


def test_load_factor_covers_every_part_and_the_repeated_load():
    """Two bars in one pull: the brittle one is further below its (higher) target although
    the ductile one has the lower safety factor; with a repeated load fatigue decides."""
    from dataclasses import replace

    a, b = _box(0, 0, 0, 100, 10, 10), _box(0, 50, 0, 100, 10, 10)
    project = Project(parts=[Part(0, "강", a, "s235"), Part(1, "주철", b, "fc250")])
    ends = []
    for pid, shape, y in ((0, a, 5), (1, b, 55)):
        project.fixtures.append(
            Fixture(FixtureKind.ROLLER, [FaceRef(pid, face_at(shape, (0, y, 5)))])
        )
        for point in ((50, y - 5, 5), (50, y, 0)):
            project.fixtures.append(
                Fixture(FixtureKind.ROLLER, [FaceRef(pid, face_at(shape, point))])
            )
        ends.append([FaceRef(pid, face_at(shape, (100, y, 5)))])

    def loads(k=1.0):
        return [
            Load(LoadKind.FORCE, ends[0], vector=(k * 100 * 235 / 1.3, 0, 0)),  # 1.3 of 1.5
            Load(LoadKind.FORCE, ends[1], vector=(k * 100 * 250 / 1.57, 0, 0)),  # 1.57 of 3
        ]

    for cycle in ("none", "pulsating", "reversed"):
        project = replace(project, load_cycle=cycle)
        project.loads = loads()
        _, summary = _run(project, "coarse")
        ratios = [s.governing_fos / s.target for s in summary.parts]
        ratios += [s.fatigue_fos / s.target for s in summary.parts if s.fatigue_fos is not None]
        k = math.floor(min(ratios) * 100) / 100
        assert any(f"{k:.2f}배" in line for line in summary.advice)
        project.loads = loads(k)
        _, scaled = _run(project, "coarse")
        assert scaled.verdict.name == "OK"


def test_candidate_for_a_crushed_brittle_part_is_strong_enough_both_ways():
    """Grey iron squeezed: judged by its compressive strength, and so is what replaces it."""
    from kstruct.report.advice import _strength

    shape = _box(0, 0, 0, 20, 20, 20)
    project = Project(parts=[Part(0, "블록", shape, "fc250")])
    for point in ((0, 10, 10), (10, 0, 10), (10, 10, 0)):
        project.fixtures.append(Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(shape, point))]))
    top = [FaceRef(0, face_at(shape, (10, 10, 20)))]
    project.loads = [Load(LoadKind.PRESSURE, top, magnitude=500.0)]
    _, summary = _run(project, "coarse")
    (part,) = summary.parts
    assert part.crushing and part.governing_fos == pytest.approx(840 / 500, rel=1e-6)
    assert "압축 강도" in summary.advice[-1]
    for m in standards.materials().values():
        if not m.ductile and _strength(m, True) < part.target * 500:
            assert m.name not in summary.advice[-1]


def test_a_wall_is_not_thinned_below_what_the_repeated_load_needs():
    """Static factor 5.7, fatigue 3.1: thinned by the static one the plate would fail."""
    plate = _box(0, 0, 0, 100, 30, 4)
    project = Project(parts=[Part(0, "판", plate, "s235")], load_cycle="reversed")
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(plate, (0, 15, 2)))])]
    end = [FaceRef(0, face_at(plate, (100, 15, 2)))]
    project.loads = [Load(LoadKind.FORCE, end, vector=(0, 0, -36.0))]
    _, summary = _run(project, "coarse")
    part = summary.parts[0]
    assert part.governing_fos > 3 * part.target > part.fatigue_fos > part.target
    assert not any("줄여도" in line for line in summary.advice)
    # a fifth of the load: room to spare both ways, scaled by the fatigue factor
    project.loads = [Load(LoadKind.FORCE, end, vector=(0, 0, -7.2))]
    _, summary = _run(project, "coarse")
    part = summary.parts[0]
    (thinner,) = [line for line in summary.advice if "줄여도" in line]
    t = 4.0 * math.sqrt(part.target / part.fatigue_fos)
    assert f"{t:.3g} mm" in thinner


def test_a_swap_that_changes_the_stresses_is_not_called_missing():
    """Stronger steels are in the list; next to an elastic support the swap is just not
    exact, so they are named with the advice to run it again."""
    plate = _box(0, 0, 0, 200, 30, 5)
    project = Project(parts=[Part(0, "판", plate, "s235")])
    tip = [FaceRef(0, face_at(plate, (200, 15, 2.5)))]
    project.fixtures = [
        Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(plate, (0, 15, 2.5)))]),
        Fixture(FixtureKind.ELASTIC, tip, stiffness=1.0),
    ]
    project.loads = [Load(LoadKind.FORCE, tip, vector=(0, 0, -120.0))]
    _, summary = _run(project, "coarse")
    (material,) = [line for line in summary.advice if "재료만 바꾼다면" in line]
    assert "후보" in material and "다시 해석" in material and "목록에" not in material


def test_a_weak_bolt_is_named_beside_a_part_that_fails_under_preload():
    """With a preload no factors are given for the part, and the bolt went missing with
    them: its safety factor is as much the reader's concern as the part's."""
    from kstruct.fem.bolts import BoltResult
    from kstruct.model import Bolt
    from kstruct.report.advice import design_advice

    project = _bracket(20000.0)
    result, summary = _run(project, "coarse")
    assert summary.parts[0].governing_fos < summary.parts[0].target
    hole = project.loads[0].faces[0]
    project.bolts = [Bolt(hole, hole, "M10", "8.8", 5000.0)]
    summary.bolts = [BoltResult("볼트 7", "M10", "8.8", 5000.0, 4900.0, 30000.0, 900.0, 640.0, 0.7)]
    assert not linear_in_loads(project, result)
    assert any("볼트 7" in line for line in design_advice(project, result, summary))
