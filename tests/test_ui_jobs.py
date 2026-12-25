"""What the user does while a mesh or an analysis is being computed, what a result is
compared with, and other places where the window once showed one thing and meant another."""

import threading

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from kstruct.fem.static import solve_cases
from kstruct.geometry.face_info import face_at
from kstruct.model import (
    AnalysisKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Load,
    LoadCase,
    LoadKind,
)
from kstruct.report.summary import factor_text
from kstruct.ui import main_window as mw
from kstruct.ui import prefs


def _window(qtbot, sample="bracket"):
    window = mw.MainWindow()
    window.ask_before_close = False
    qtbot.addWidget(window)
    window.resize(1280, 800)
    window.show()
    window.open_sample(sample)
    project = window.project
    for part in project.parts:
        part.material_id = "s235"
    project.mesh_quality = "coarse"
    if sample == "bracket":
        shape = project.parts[0].shape
        project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (0, 30, 40)))])]
        top = [FaceRef(0, face_at(shape, (60, 30, 8)))]
        project.loads = [Load(LoadKind.FORCE, top, vector=(0.0, 0.0, -1000.0))]
    window._project_changed()
    return window


def _solve(window, qtbot):
    window._go(mw.STEP_SOLVE)
    window.solve()
    qtbot.waitUntil(lambda: not window._busy, timeout=120_000)
    assert window.result is not None
    return window.panels[mw.STEP_RESULT]


@pytest.fixture
def held(monkeypatch):
    """solve_cases that waits until the test lets it go on."""

    class Held:
        started, release = threading.Event(), threading.Event()

    def slow(project, mesh, materials, progress):
        Held.started.set()
        Held.release.wait(60)
        progress(0.5, "")
        return solve_cases(project, mesh, materials, progress)

    monkeypatch.setattr(mw, "solve_cases", slow)
    yield Held
    Held.release.set()


def _start_held(window, qtbot, held):
    window._go(mw.STEP_SOLVE)
    window.solve()
    qtbot.waitUntil(held.started.is_set, timeout=60_000)
    assert window._busy


def test_an_edit_stops_the_running_solve(qtbot, held):
    """The verdict of the 1 kN run was shown under a 40 kN load."""
    window = _window(qtbot)
    _start_held(window, qtbot, held)
    window._project_changed()  # nothing changed: goes on
    assert window._busy
    window.project.loads[0].vector = (0.0, 0.0, -40_000.0)
    window._project_changed()
    assert not window._busy and window.panels[mw.STEP_SOLVE].run.isEnabled()
    assert "멈췄습니다" in window.statusBar().currentMessage()
    held.release.set()
    # the next run waits for the thread given up and answers for the present load
    _solve(window, qtbot)
    assert window.result.reactions[0][2] == pytest.approx(40_000, rel=1e-6)


def test_looking_at_another_load_case_does_not_stop_a_strength_run(qtbot, held):
    window = _window(qtbot)
    window.project.cases.append(LoadCase("side", list(window.project.loads)))
    window._project_changed()
    _start_held(window, qtbot, held)
    window.project.active_case = 1
    window._project_changed()
    assert window._busy
    held.release.set()
    qtbot.waitUntil(lambda: not window._busy, timeout=120_000)
    assert len(window.case_results) == 2


def test_another_model_or_none_ends_the_running_solve(qtbot, held, monkeypatch):
    window = _window(qtbot)
    _start_held(window, qtbot, held)
    window.open_sample("two_plates")
    assert not window._busy and window._job is None
    held.release.set()
    qtbot.wait(300)
    assert window.result is None and len(window.project.parts) == 2
    held.started.clear()
    held.release.clear()
    project = window.project
    for part in project.parts:
        part.material_id = "s235"
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, 0)])]
    project.loads = [Load(LoadKind.GRAVITY, vector=(0, 0, -9810.0))]
    project.mesh_quality = "coarse"
    window._project_changed()
    _start_held(window, qtbot, held)
    monkeypatch.setattr(window, "_confirm", lambda _text: True)
    window.new_project()
    held.release.set()
    qtbot.wait(300)
    assert window.project is None and window.result is None and not window._busy


def test_the_mesh_of_an_older_quality_is_thrown_away(qtbot, monkeypatch):
    window = _window(qtbot)
    go = threading.Event()
    real = mw.generate_mesh

    def slow(project, *args, **kwargs):
        go.wait(60)
        return real(project, *args, **kwargs)

    monkeypatch.setattr(mw, "generate_mesh", slow)
    window._go(mw.STEP_MESH)
    window.build_mesh()
    panel = window.panels[mw.STEP_MESH]
    panel.quality.setCurrentIndex(panel.quality.findData("normal"))
    go.set()
    assert not window._busy and panel.run.isEnabled()
    qtbot.wait(300)
    assert window.mesh is None


def test_undo_after_solving_several_cases_takes_back_the_last_edit(qtbot):
    """Showing the worst case counted as an edit: the first undo only went back to the
    other case and threw the result away."""
    window = _window(qtbot)
    top = window.project.loads[0].faces
    worse = Load(LoadKind.FORCE, top, vector=(0.0, 0.0, -3000.0))
    window.project.cases.append(LoadCase("worse", [worse]))
    window._project_changed()
    _solve(window, qtbot)
    assert window.project.active_case == 1
    steps = len(window._history)
    window._record()
    assert len(window._history) == steps
    window.undo()
    assert len(window.project.cases) == 1


def test_typing_a_number_is_one_step_to_undo(qtbot):
    window = _window(qtbot)
    window.project.analysis = AnalysisKind.HARMONIC
    window._project_changed()
    window._go(mw.STEP_SOLVE)
    box = window.panels[mw.STEP_SOLVE].f_max
    window.activateWindow()
    box.setFocus()
    qtbot.waitUntil(box.hasFocus, timeout=5000)
    before = len(window._history)
    box.selectAll()
    qtbot.keyClicks(box, "1500")
    assert window.project.harmonic_range[1] == 1500.0
    assert len(window._history) == before + 1
    window.undo()
    assert window.project.harmonic_range[1] == 0.0


def test_a_deleted_parts_number_is_not_given_out_again(qtbot, monkeypatch):
    """The undo history knows shapes by part number: a new part with the number of the
    deleted one came back with the wrong shape, also into the saved file."""
    from kstruct.geometry.assembly import volume

    window = _window(qtbot, "two_plates")
    monkeypatch.setattr(window, "_confirm", lambda _text: True)
    old = window.project.parts[1]
    size = volume(old.shape)
    window.remove_part(old.id)
    new = window.add_primitive("box", {"width": 10, "depth": 10, "height": 10})
    assert new is not None and new != old.id
    window.undo()
    window.undo()
    assert volume(window.project.part(old.id).shape) == pytest.approx(size)


def test_delete_key_removes_what_is_selected(qtbot, monkeypatch):
    window = _window(qtbot, "two_plates")
    window.project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(1, 0)])]  # goes with it
    window._project_changed()
    asked = []
    monkeypatch.setattr(window, "_confirm", lambda text: asked.append(text) or True)
    panel = window.panels[mw.STEP_OPEN]
    window.activateWindow()
    panel.parts.setFocus()
    qtbot.waitUntil(panel.parts.hasFocus, timeout=5000)
    panel.parts.setCurrentRow(1)
    window.delete_shortcut()  # took the connection away without a word
    assert len(asked) == 1 and len(window.project.parts) == 1


def test_seconds_stay_seconds_while_typing(qtbot):
    """Typing 600 s turned into 10 min after the second digit, 12 h after more."""
    window = _window(qtbot)
    window.project.analysis = AnalysisKind.THERMAL
    window._project_changed()
    window._go(mw.STEP_SOLVE)
    panel = window.panels[mw.STEP_SOLVE]
    panel.transient.setChecked(True)
    panel.duration_unit.setCurrentIndex(0)
    window.activateWindow()
    panel.duration.setFocus()
    qtbot.waitUntil(panel.duration.hasFocus, timeout=5000)
    panel.duration.selectAll()
    qtbot.keyClicks(panel.duration, "3600")
    assert window.project.thermal_duration == 3600.0
    assert panel.duration_unit.currentIndex() == 0 and panel.duration.value() == 3600
    # a value from a file or from undo is shown in the unit that suits it
    window.project.thermal_duration = 7200.0
    panel.refresh()
    assert panel.duration_unit.currentIndex() == 2 and panel.duration.value() == 2


def test_checklist_finds_contradicting_conditions(qtbot):
    window = _window(qtbot)
    project = window.project
    assert all(ok for ok, _ in window.readiness())
    held = project.fixtures[0].faces
    project.fixtures.append(Fixture(FixtureKind.DISPLACEMENT, held, displacement=(1.0, None, None)))
    bad = [text for ok, text in window.readiness() if not ok]
    assert len(bad) == 1 and "강제 변위" in bad[0]
    project.fixtures.pop()
    project.analysis = AnalysisKind.HARMONIC
    project.harmonic_range = (500.0, 100.0)
    bad = [text for ok, text in window.readiness() if not ok]
    assert len(bad) == 1 and "500" in bad[0]


# --- results ----------------------------------------------------------------------------


def test_comparison_shows_what_both_results_have(qtbot):
    """The reference without heat, the new run with heat: choosing the temperature while
    the difference was shown raised an error. And the report shows this result, not the
    comparison on the screen."""
    window = _window(qtbot)
    panel = _solve(window, qtbot)
    window.pin_reference()
    assert "케이스" in window.reference[0]
    window.project.loads.append(Load(LoadKind.TEMPERATURE, magnitude=30.0))
    back = [FaceRef(0, face_at(window.project.parts[0].shape, (0, 30, 40)))]
    window.project.loads[-1] = Load(LoadKind.FACE_TEMPERATURE, back, magnitude=80.0)
    window._project_changed()
    panel = _solve(window, qtbot)
    assert window.same_mesh_as_reference()
    window.set_compare_view("diff")
    panel.field.setCurrentIndex(panel.field.findData("temp"))
    assert "기준 결과에는" in panel.compare_text.text()
    assert window.result_field("temp").values.max() == pytest.approx(80.0)
    window.set_compare_view("ref")
    drawn = []
    show = window.viewer.show_result

    def spy(mesh, displacement, field, *args, **kwargs):
        drawn.append(field.title)
        return show(mesh, displacement, field, *args, **kwargs)

    window.viewer.show_result = spy
    assert len(window.capture_result_images()) >= 3
    assert not any(t.startswith(("기준", "차이")) for t in drawn[:3])
    assert window.compare_view == "ref"  # the screen is as before


def test_run_comparison_is_by_load_case(qtbot):
    window = _window(qtbot)
    side = Load(LoadKind.FORCE, window.project.loads[0].faces, vector=(0.0, 3000.0, 0.0))
    window.project.cases.append(LoadCase("side", [side]))
    window._project_changed()
    panel = _solve(window, qtbot)
    first = {name: s.governing_fos for name, _, s in window.case_results}
    window.project.cases[0].loads[0].vector = (0.0, 0.0, -2000.0)
    window._project_changed()
    panel = _solve(window, qtbot)
    for i, (name, _, _s) in enumerate(window.case_results):
        window.select_case(i)
        assert f"{factor_text(first[name])} →" in panel.summary.text()
        assert f"'{name}'" in panel.summary.text()
    window.select_case(2)  # the envelope is no run of its own
    assert "이전 해석과 비교" not in panel.summary.text()
    window.pin_reference()
    assert "포락" in window.reference[0]


def test_typed_colour_range_belongs_to_its_quantity_and_unit(qtbot):
    window = _window(qtbot)
    panel = _solve(window, qtbot)
    panel.range_manual.setChecked(True)
    panel.range_max.setValue(60.0)
    assert window.viewer.plotter.scalar_bars  # drawn
    what = panel._range_for
    assert panel.manual_range(what) == (0.0, 60.0)
    window.project.units = "US"  # psi now
    window.show_result()
    assert not panel.range_manual.isChecked()


def test_heat_flow_follows_the_chosen_moment(qtbot):
    window = _window(qtbot)
    project = window.project
    project.analysis = AnalysisKind.THERMAL
    project.thermal_duration, project.initial_temperature = 600.0, 20.0
    wall = project.fixtures[0].faces
    project.loads = [Load(LoadKind.FACE_TEMPERATURE, wall, magnitude=100.0)]
    window._project_changed()
    panel = _solve(window, qtbot)
    panel.field.setCurrentIndex(panel.field.findData("flux"))
    end = window.result_field("flux").values
    panel.mode.setCurrentIndex(0)
    start = window.result_field("flux").values
    panel.mode.setCurrentIndex(1)
    early = window.result_field("flux").values
    assert np.abs(start - end).max() > 0 and early.max() > 2 * end.max()
    captions = [caption for caption, _ in window.capture_result_images()]
    assert all("(10분)" in c for c in captions), captions  # never hotter than at the end


def test_mesh_check_can_be_cancelled(qtbot, monkeypatch):
    window = _window(qtbot)
    panel = _solve(window, qtbot)
    go = threading.Event()
    real = mw.generate_mesh

    def slow(project, *args, **kwargs):
        go.wait(60)
        return real(project, *args, **kwargs)

    monkeypatch.setattr(mw, "generate_mesh", slow)
    panel.mesh_check_box.set_open(True)
    window.check_mesh()
    assert panel.cancel.isVisible() and not panel.mesh_check.isEnabled()
    window.solve()  # says why nothing happens
    assert "계산 중" in window.statusBar().currentMessage()
    window.cancel_job()
    go.set()
    qtbot.waitUntil(lambda: not window._busy, timeout=60_000)
    assert not panel.cancel.isVisible() and panel.mesh_check.isEnabled()
    assert "취소" in panel.mesh_check_text.text() and window.result is not None


# --- materials, recovery -----------------------------------------------------------------


def test_adding_a_material_keeps_the_one_it_started_from(qtbot, monkeypatch, tmp_path):
    from kstruct.ui.dialogs import MaterialDialog, load_user_library

    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path))
    window = _window(qtbot)
    window._go(mw.STEP_MATERIAL)
    panel = window.panels[mw.STEP_MATERIAL]

    def accept(name):
        def run(dialog):
            dialog.name.setText(name)
            return MaterialDialog.DialogCode.Accepted

        monkeypatch.setattr(MaterialDialog, "exec", run)

    accept("first")
    panel._edit_custom(new=True)
    accept("second")
    panel._edit_custom(new=True)  # starts from "first", which it used to replace
    assert sorted(m.name for m in load_user_library().values()) == ["first", "second"]
    # a second project offers both, and takes only what it uses into its file
    window.open_sample("bracket")
    window._go(mw.STEP_MATERIAL)
    ids = {m.name: mid for mid, m in load_user_library().items()}
    assert window.project.custom_materials == {}
    row = panel.material.findData(ids["first"])
    assert row >= 0
    panel.material.setCurrentIndex(row)
    panel._material_chosen()
    assert list(window.project.custom_materials) == [ids["first"]]


def test_unsaved_work_is_kept_until_the_user_decides(qtbot, monkeypatch, tmp_path):
    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path))
    window = _window(qtbot)
    window._autosave()
    kept = prefs.pending_autosave()["path"]

    def answer(role):
        def run(box):
            box.click_target = next(b for b in box.buttons() if box.buttonRole(b) == role)
            return 0

        monkeypatch.setattr(QMessageBox, "exec", run)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box.click_target)

    # Esc / "later": still there at the next start, and not written over meanwhile
    answer(QMessageBox.ButtonRole.RejectRole)
    assert not window.offer_recovery()
    assert kept.is_file() and prefs.autosave_path() != kept
    window._autosave()
    window.close()
    assert kept.is_file()
    # the next start (a new process) finds it again
    monkeypatch.setattr(prefs, "_lock", None)
    assert prefs.pending_autosave()["path"] == kept
    answer(QMessageBox.ButtonRole.DestructiveRole)
    other = mw.MainWindow()
    other.ask_before_close = False
    qtbot.addWidget(other)
    assert not other.offer_recovery() and not kept.is_file()


def test_two_running_programs_do_not_share_an_autosave(monkeypatch, tmp_path):
    from PySide6.QtCore import QLockFile

    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path))
    first = tmp_path / "autosave.kst"
    first.write_bytes(b"work of the other window")
    other = QLockFile(str(first.with_suffix(".lock")))
    assert other.tryLock(0)
    assert prefs.pending_autosave() is None
    prefs.clear_autosave()
    assert first.is_file()
    other.unlock()


def test_text_in_the_3d_view_is_not_hairline(qtbot):
    from fontTools.ttLib import TTFont

    from kstruct.ui.viewer import _font_file

    font = TTFont(_font_file())
    assert "fvar" not in font and font["OS/2"].usWeightClass == 500
    assert set(map(ord, "응력 (MPa) ≥ μ °C 뷁")) <= set(font.getBestCmap())


def test_language_menu_ticks_one(qtbot, monkeypatch, tmp_path):
    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path))
    window = _window(qtbot)
    monkeypatch.setattr(QMessageBox, "information", lambda *a: None)
    from PySide6.QtGui import QAction

    actions = {
        a.text(): a for a in window.findChildren(QAction) if a.text() in ("한국어", "English")
    }
    actions["English"].trigger()
    assert actions["English"].isChecked() and not actions["한국어"].isChecked()


def test_a_sample_shows_no_load_it_does_not_have(qtbot):
    """The arrow of the weight every opened model starts with stayed in the picture."""
    window = _window(qtbot)
    window.open_sample("bracket")
    assert not window.project.loads and not window.viewer._overlay
    window.ensure_gravity()
    assert window.viewer._overlay


def test_the_hint_of_a_step_goes_with_the_step(qtbot):
    window = _window(qtbot)
    window.open_sample("bracket")
    window._go(mw.STEP_LOAD)
    assert "힘을 받는 면" in window.guide.text.text()
    window.statusBar().showMessage("about the loads")
    window._go(mw.STEP_OPEN)
    assert "힘을 받는 면" not in window.guide.text.text()
    assert not window.statusBar().currentMessage()


def test_unsaved_work_is_written_down_before_a_long_run(qtbot, held, monkeypatch, tmp_path):
    """There is no autosave while a job runs, and a job that takes all the memory takes the
    program with it."""
    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path))
    window = _window(qtbot)
    assert prefs.pending_autosave() is None
    _start_held(window, qtbot, held)
    assert prefs.pending_autosave() is not None
    held.release.set()


def test_a_result_that_no_longer_holds_is_not_left_on_the_screen(qtbot):
    """A run that ended behind the dialog of an own material opened step 7; the new material
    then discarded the result, but its verdict and colours stayed."""
    window = _window(qtbot)
    _solve(window, qtbot)
    assert window.nav.currentRow() == mw.STEP_RESULT
    window.project.parts[0].material_id = "s355"
    window._project_changed()
    assert window.result is None and window.nav.currentRow() == mw.STEP_SOLVE


def test_cases_of_the_same_name_are_compared_each_with_its_own(qtbot):
    window = _window(qtbot)
    first = window.project.loads[0]
    twice = Load(LoadKind.FORCE, first.faces, vector=(0.0, 0.0, -2000.0))
    window.project.cases.append(LoadCase(window.project.cases[0].name, [twice]))
    window._project_changed()
    _solve(window, qtbot)
    _solve(window, qtbot)
    assert len(window.previous) == 2
    for i in range(2):
        window.select_case(i)
        assert "+0.0%" in window._comparison_line()


def test_every_abandoned_job_counts_as_running():
    """Only the last thread was looked at: a solve given up earlier went on beside the next
    one, and closing the window left the program running."""
    from kstruct.ui import worker

    release = threading.Event()
    order = []

    def slow(progress):
        release.wait(30)
        order.append("slow")

    worker.run_job(slow, lambda r: None, lambda e: None).detach()
    worker.run_job(lambda p: order.append("cancelled"), lambda r: None, lambda e: None).cancel()
    qt_wait = threading.Event()
    qt_wait.wait(0.5)  # the second one gives up waiting for the first
    third = worker.run_job(lambda p: order.append("third"), lambda r: None, lambda e: None)
    qt_wait.wait(0.3)
    assert worker.running() and order == []
    release.set()
    for thread in list(worker._threads):
        thread.join(10)
    assert order == ["slow", "third"] and not worker.running() and not third.cancelled
