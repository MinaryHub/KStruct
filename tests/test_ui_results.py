"""v0.6 result tools in the window: max/min markers, custom deformation scale and colour
range, trying another material, the load-case envelope, the mesh check, the guided tour
and the next-step hints."""

import numpy as np
import pytest

from kstruct.geometry.face_info import face_at
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadCase, LoadKind


def _solved(qtbot, cases=False):
    from kstruct.ui.main_window import MainWindow

    window = MainWindow()
    window.ask_before_close = False
    window.warn = lambda text, *a, **k: pytest.fail(text)
    qtbot.addWidget(window)
    window.resize(1280, 720)
    window.show()
    window.open_sample("bracket")
    project = window.project
    shape = project.parts[0].shape
    project.parts[0].material_id = "s235"
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (0, 30, 40)))])]
    top = [FaceRef(0, face_at(shape, (90, 30, 8)))]
    project.loads = [Load(LoadKind.FORCE, top, vector=(0, 0, -2000.0))]
    if cases:
        project.cases.append(LoadCase("side", [Load(LoadKind.FORCE, top, vector=(0, 2000.0, 0))]))
    project.mesh_quality = "coarse"
    window._project_changed()
    window.solve()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    return window


def test_markers_scale_and_colour_range(qtbot):
    from kstruct.ui import main_window as mw

    window = _solved(qtbot)
    panel = window.panels[mw.STEP_RESULT]
    viewer = window.viewer
    ((label, _, value),) = viewer.markers  # von Mises: the maximum
    assert label == "최대" and value == pytest.approx(window.result.von_mises.max(), rel=1e-9)

    panel.field.setCurrentIndex(panel.field.findData("fos"))
    ((label, _, value),) = viewer.markers
    assert label == "최소" and value == pytest.approx(window.result.safety_factor.min(), rel=1e-6)
    panel.field.setCurrentIndex(panel.field.findData("uz"))
    assert [m[0] for m in viewer.markers] == ["최대", "최소"]
    panel.markers.setChecked(False)
    assert viewer.markers == []

    panel.scale.setCurrentIndex(panel.scale.findData("custom"))
    assert panel.scale_factor.isVisibleTo(panel)
    panel.scale_factor.setValue(250.0)
    assert window.deformation_scale("custom") == 250.0
    assert "250" in panel.scale_note.text()

    panel.range_manual.setChecked(True)
    assert panel.more.isVisibleTo(panel)  # the folded settings opened
    panel.range_min.setValue(-0.2)
    panel.range_max.setValue(0.05)
    assert tuple(viewer._result_actor.mapper.scalar_range) == pytest.approx((-0.2, 0.05))
    panel.field.setCurrentIndex(panel.field.findData("vm"))
    assert not panel.range_manual.isChecked()  # a typed range belongs to its field


def test_trying_a_material_and_the_envelope(qtbot):
    from kstruct.ui import main_window as mw

    window = _solved(qtbot, cases=True)
    panel = window.panels[mw.STEP_RESULT]
    assert panel.trial_box.isVisibleTo(panel)
    fos = [s.governing_fos for _, _, s in window.case_results]
    disp = window.summary.max_disp

    window.try_material("s355")  # same Poisson's ratio: exact without solving
    assert [s.governing_fos for _, _, s in window.case_results] == pytest.approx(
        [f * 355 / 235 for f in fos], rel=1e-6
    )
    assert window.summary.max_disp == pytest.approx(disp, rel=1e-9)  # same modulus
    assert window.summary.notes[0].startswith("재료를 ")  # says it is a trial
    window.keep_trial_material()
    assert window.project.parts[0].material_id == "s355" and window.result is not None

    asked = []
    window._confirm = lambda text: asked.append(text) or False
    window.try_material("al6061t6")  # Poisson's ratio 0.33: needs a new analysis
    assert asked and "푸아송비" in asked[0]
    assert window.project.parts[0].material_id == "s355"  # declined: nothing changed

    labels = [panel.case.itemText(i) for i in range(panel.case.count())]
    assert "포락" in labels[-1]
    panel.case.setCurrentIndex(len(labels) - 1)
    assert window.showing_envelope and window.summary.notes[0].startswith("포락")
    worst = np.maximum(*[r.von_mises for _, r, _ in window.case_results])
    assert window.result.von_mises == pytest.approx(worst)
    assert not panel.mesh_check_box.isVisibleTo(panel)  # not for the envelope
    panel.case.setCurrentIndex(0)
    assert not window.showing_envelope


def test_mesh_check_tour_and_next_step_hints(qtbot):
    from kstruct.ui import main_window as mw

    window = _solved(qtbot)
    panel = window.panels[mw.STEP_RESULT]
    window.check_mesh()
    qtbot.waitUntil(lambda: "메시 확인</b>" in panel.mesh_check_text.text(), timeout=120_000)
    assert "거침 → 보통" in panel.mesh_check_text.text()

    window.start_tour()
    tour = window._tour
    assert tour.isVisible()
    for i in range(len(tour.steps)):
        tour.go(i)
        assert tour.highlight.isVisible(), tour.title.text()
        assert window.rect().contains(tour.geometry())
    tour.finish()
    assert window._tour is None

    window.project.fixtures = []
    window._project_changed()
    window._go(mw.STEP_FIXTURE)
    assert "어디에 붙어 있나요" in window.guide.text.text()  # the strip says what to do


def test_vibration_response_in_the_window(qtbot, tmp_path):
    from PySide6.QtCore import QPointF, Qt

    from kstruct.model import AnalysisKind
    from kstruct.ui import main_window as mw

    window = _solved(qtbot)
    project = window.project
    project.analysis = AnalysisKind.HARMONIC
    project.damping_ratio = 0.02
    window._project_changed()
    solve = window.panels[mw.STEP_SOLVE]
    solve.refresh()
    assert solve.harmonic_box.isVisibleTo(solve) and solve.run.isEnabled()
    window.solve()
    qtbot.waitUntil(lambda: getattr(window.result, "harmonic", None) is not None, timeout=120_000)
    h = window.result.harmonic
    panel = window.panels[mw.STEP_RESULT]
    assert panel.freq_box.isVisibleTo(panel) and panel.curve_box.isVisibleTo(panel)
    assert panel.freq.itemText(0).startswith("가장 불리")
    assert window.result.harmonic_frequency == h.governing
    assert window.summary.notes[0].startswith("진동 응답")
    assert len(panel.curve.freqs) == len(h.frequencies) and panel.curve.selected == h.governing

    panel.freq.setCurrentIndex(1)  # the first resonance
    assert window.result.harmonic_frequency == pytest.approx(h.natural[0])
    # clicking the curve at its left end: close to 0 Hz, the static response
    rect = panel.curve._plot_rect()
    qtbot.mouseClick(
        panel.curve,
        Qt.MouseButton.LeftButton,
        pos=QPointF(rect.left(), rect.center().y()).toPoint(),
    )
    assert window.result.harmonic_frequency == pytest.approx(h.frequencies[0])
    assert panel.freq.currentText().startswith("고른 진동수")
    assert not panel.mesh_check_box.isVisibleTo(panel)

    from kstruct.report.pdf import build_html, write_pdf

    images = window.capture_result_images()
    assert images[0][0].startswith("응답 곡선") and images[0][1][:4] == b"\x89PNG"
    page = build_html(window.project, window.result, window.summary, images, window.materials)
    assert "진동수별 응답" in page and "1차 공진" in page and "모드 중첩" in page
    assert write_pdf(page, tmp_path / "vibration.pdf").stat().st_size > 10_000

    project.analysis = AnalysisKind.STATIC  # back to strength: the frequency tools go away
    window._project_changed()
    window.solve()
    qtbot.waitUntil(
        lambda: window.result is not None and window.result.harmonic is None, timeout=120_000
    )
    assert not panel.freq_box.isVisibleTo(panel)


def test_compare_with_a_reference_result(qtbot):
    from kstruct.report.summary import factor_text
    from kstruct.ui import main_window as mw

    window = _solved(qtbot)
    panel = window.panels[mw.STEP_RESULT]
    assert panel.compare_box.isVisibleTo(panel) and not panel.compare_diff.isVisibleTo(panel)
    window.pin_reference()
    assert window.reference is not None and panel.compare_diff.isEnabled()
    fos = window.summary.governing_fos

    window.solve()  # the same model again: the same mesh, the same answer
    qtbot.waitUntil(lambda: window.result is not window.reference[2], timeout=120_000)
    panel.compare_diff.setChecked(True)
    assert window.compare_view == "diff"
    assert window.compare_difference[0] == 0.0
    assert "차이 없음" in panel.compare_text.text()

    # twice the load: the difference map shows the change, the table the numbers
    window.project.loads[0].vector = (0, 0, -4000.0)
    window._project_changed()
    before = window.result
    window.solve()
    qtbot.waitUntil(
        lambda: window.result is not None and window.result is not before, timeout=120_000
    )
    assert window.same_mesh_as_reference()
    panel.compare_diff.setChecked(True)
    field = window.result_field("vm")
    ref = window._with_reference(lambda: window.result.von_mises)
    assert field.values == pytest.approx(window.result.von_mises - ref, abs=1e-9)
    assert factor_text(fos) in panel.compare_text.text()
    assert factor_text(window.summary.governing_fos) in panel.compare_text.text()
    panel.compare_ref.setChecked(True)
    assert window.compare_view == "ref" and not panel.compare_diff.isChecked()
    assert window.result_field("vm").title.startswith("기준")

    window.project.mesh_quality = "normal"  # another mesh: numbers only
    window.invalidate_mesh()
    before = window.result
    window.solve()
    qtbot.waitUntil(
        lambda: window.result is not None and window.result is not before, timeout=120_000
    )
    assert not window.same_mesh_as_reference() and not panel.compare_diff.isEnabled()
    assert "숫자만" in panel.compare_text.text()
