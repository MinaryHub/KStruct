"""What the report and the verdict say: load texts, the envelope of several load cases, a
yielding joint whose bolt is worse than the plates, estimated fatigue limits."""

from dataclasses import replace

import numpy as np
import pytest

from kstruct import standards
from kstruct.fem import generate_mesh
from kstruct.fem.bolts import BoltResult
from kstruct.fem.fatigue import estimated_fatigue_limit
from kstruct.fem.nonlinear import solve_nonlinear
from kstruct.fem.static import envelope, solve_cases
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import (
    FaceRef,
    Fixture,
    FixtureKind,
    Load,
    LoadCase,
    LoadKind,
    Part,
    Project,
)
from kstruct.report.describe import describe_load
from kstruct.report.pdf import build_html
from kstruct.report.summary import compare_cases, summarize
from kstruct.standards import Verdict

MATERIALS = standards.materials()


def _beam(material="s235"):
    shape = _box(0, 0, 0, 100, 20, 20)
    project = Project(parts=[Part(0, "beam", shape, material)])
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (0, 10, 10)))])]
    return project, FaceRef(0, face_at(shape, (100, 10, 10)))


def test_load_texts_keep_the_digits_of_small_loads():
    project, tip = _beam()

    def text(kind, vector, **more):
        return describe_load(project, Load(kind, [tip], vector=vector, **more))

    small = text(LoadKind.FORCE, (0.25, 0, -0.5))
    assert "0.559 N" in small and "X +0.45" in small and "Z -0.89" in small
    # turned with its part by 90°: what is left of the old direction is not "-0"
    turned = text(LoadKind.FORCE, (1.2e-13, -1500.0, 0.0))
    assert "1,500 N" in turned and "−Y" in turned and "비스듬히" not in turned
    assert "12.5 N" in text(LoadKind.REMOTE, (0, 0, 12.5), point=(100.0, 0, 0))


def test_report_of_an_envelope_lists_every_case():
    project, tip = _beam()
    project.cases = [
        LoadCase("down", [Load(LoadKind.FORCE, [tip], vector=(0, 0, -500.0))]),
        LoadCase("side", [Load(LoadKind.FORCE, [tip], vector=(0, 800.0, 0))]),
    ]
    mesh = generate_mesh(project, "coarse")
    results = solve_cases(project, mesh, {0: MATERIALS["s235"]})
    pack = standards.effective_pack(project)
    overview = compare_cases(["down", "side"], [summarize(project, r, pack) for r in results])
    env = envelope(results)
    html = build_html(project, env, summarize(project, env, pack), {}, overview=overview)
    assert "포락" in html and "반력은 싣지 않습니다" in html and "고정면이 부품을" not in html
    assert "500 N" in html and "800 N" in html  # the loads of both cases
    single = build_html(project, results[0], overview.summaries[0], {}, overview=overview)
    assert "포락" not in single and "800 N" not in single and "고정면이 부품을" in single


def test_a_failing_bolt_outranks_local_yielding():
    """The plates yield a little (a warning), the bolt is overloaded (a failure): the
    verdict used to stop at the plates."""
    project, tip = _beam()
    project.plasticity = True
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(0, 0, -4300.0))]
    mesh = generate_mesh(project, "coarse")
    result = solve_nonlinear(project, mesh, {0: MATERIALS["s235"]})
    assert 0 < result.nonlinear.plastic_strain.max()
    pack = standards.effective_pack(project)
    alone = summarize(project, result, pack)
    assert alone.verdict == Verdict.WARN
    bolt = BoltResult("B1", "M8", "8.8", 0.0, 30_000.0, 0.0, 820.0, 580.0, 580 / 820)
    joint = summarize(project, replace(result, bolts=[bolt]), pack)
    assert joint.verdict == Verdict.FAIL
    assert joint.governing_fos == pytest.approx(580 / 820)
    assert "B1" in joint.explanation
    assert "영구 변형" in joint.notes[0]  # the yielding is still told


def test_estimated_fatigue_limits_follow_the_kind_of_material():
    def limit(category, strength):
        steel = MATERIALS["s235"]
        return estimated_fatigue_limit(
            replace(steel, category=category, tensile_strength=strength, fatigue_limit=None)
        )

    assert limit("steel", 400.0) == pytest.approx(200.0)
    assert limit("steel", 2000.0) == pytest.approx(700.0)  # hard steels level off
    assert limit("aluminum", 300.0) == pytest.approx(120.0)
    assert limit("aluminum", 570.0) == pytest.approx(130.0)
    assert limit("cast_iron", 250.0) == pytest.approx(100.0)
    assert limit("plastic", 60.0) == pytest.approx(12.0)
    # no built-in material is given more than half its strength
    for m in MATERIALS.values():
        assert (m.fatigue_limit or estimated_fatigue_limit(m)) <= 0.62 * m.tensile_strength, m.id


def test_the_report_names_the_strength_a_crushed_brittle_part_is_judged_by():
    project, tip = _beam("fc250")
    project.loads = [Load(LoadKind.FORCE, [tip], vector=(-300_000.0, 0, 0))]
    mesh = generate_mesh(project, "coarse")
    result = solve_cases(project, mesh, {0: MATERIALS["fc250"]})[0]
    summary = summarize(project, result, standards.effective_pack(project))
    html = build_html(project, result, summary, {})
    assert summary.parts[0].crushing and "압축 강도" in html and "압축 응력" in html
    assert np.isfinite(summary.governing_fos)
