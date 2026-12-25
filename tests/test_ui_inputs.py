"""Typing into the panels: every key pressed reports itself, and what a panel writes back into
its boxes must not change what is being typed, nor values nobody touched."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QPushButton

from kstruct.geometry.face_info import face_at
from kstruct.model import AnalysisKind, FaceRef, Fixture, FixtureKind, Floor, LoadKind, Wall
from kstruct.ui import main_window as mw


@pytest.fixture
def window(qtbot, monkeypatch, tmp_path):
    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path / "data"))
    w = mw.MainWindow()
    w.ask_before_close = False
    qtbot.addWidget(w)
    w.show()
    w.open_sample("bracket")
    project = w.project
    project.parts[0].material_id = "s235"
    face = face_at(project.parts[0].shape, (0, 30, 40))
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face)])]
    w._project_changed()
    w.warnings = []
    monkeypatch.setattr(w, "warn", lambda message, *a, **k: w.warnings.append(message))
    QApplication.setActiveWindow(w)
    return w


def _type(box, text):
    box.setFocus()
    QApplication.processEvents()
    assert box.hasFocus()
    box.selectAll()
    QTest.keyClicks(box, text)
    QTest.keyClick(box, Qt.Key.Key_Return)


def _analysis(window, kind):
    window._go(mw.STEP_SOLVE)
    panel = window.panels[mw.STEP_SOLVE]
    next(b for b in panel.kinds.buttons() if b.property("kind") == kind).click()
    return panel


def test_decimals_can_be_typed_into_the_solve_panel(window):
    """ "2.5" as the recommended safety factor became 2.0: the panel wrote "2.00" over the
    "2" just typed."""
    project = window.project
    panel = _analysis(window, AnalysisKind.STATIC)
    panel.target_default.setChecked(False)
    _type(panel.targets["ductile"], "2.5")
    assert project.target_overrides["ductile"] == 2.5
    panel = _analysis(window, AnalysisKind.THERMAL)
    panel.transient.setChecked(True)
    _type(panel.initial, "25.5")
    assert project.initial_temperature == pytest.approx(25.5)
    _type(panel.duration, "1.5")
    assert project.thermal_duration == pytest.approx(90.0)  # minutes
    assert panel.duration.text() == "1.5"


def test_the_start_button_follows_the_frequency_range(window):
    panel = _analysis(window, AnalysisKind.HARMONIC)
    top = face_at(window.project.parts[0].shape, (60, 30, 8))
    window._go(mw.STEP_LOAD)
    window.viewer.set_selection([FaceRef(0, top)])
    window.panels[mw.STEP_LOAD]._add()
    window._go(mw.STEP_SOLVE)
    assert panel.run.isEnabled()
    _type(panel.f_min, "50")
    _type(panel.f_max, "20")
    assert not panel.run.isEnabled()
    _type(panel.f_max, "200")
    assert panel.run.isEnabled()


def test_a_box_passed_through_does_not_round_the_value(window):
    """In inches -10 mm shows as -0.39: changing the friction beside it moved the floor to
    -9.906 mm, above the part's underside."""
    project = window.project
    project.unit_system = "us"
    project.floor = Floor(-10.0, 0.3)
    project.walls = [Wall(0, -10.0, 1, False, 0.3)]
    project.parts[0].mass = 0.123456
    window._project_changed()
    panel = window.panels[mw.STEP_OPEN]
    window._go(mw.STEP_OPEN)
    panel.refresh()
    _type(panel.floor_friction, "0.2")
    assert project.floor == Floor(-10.0, 0.2)
    panel.walls.setCurrentRow(0)
    _type(panel.wall_friction, "0.2")
    assert project.walls[0].position == -10.0 and project.walls[0].friction == 0.2
    window._go(mw.STEP_MATERIAL)
    materials = window.panels[mw.STEP_MATERIAL]
    materials.parts.setCurrentRow(0)
    history = len(window._history)
    materials.mass.setFocus()
    QTest.keyClick(materials.mass, Qt.Key.Key_Return)
    materials._mass_edited()
    assert project.parts[0].mass == 0.123456 and len(window._history) == history


def test_small_pressures_are_kept_and_a_load_of_zero_is_refused(window):
    window._go(mw.STEP_LOAD)
    panel = window.panels[mw.STEP_LOAD]
    panel.kind.setCurrentIndex(panel.kind.findData(LoadKind.PRESSURE))
    top = face_at(window.project.parts[0].shape, (60, 30, 8))
    window.viewer.set_selection([FaceRef(0, top)])
    _type(panel.value, "4 kPa")
    QTest.keyClick(panel.value, Qt.Key.Key_Return)
    before = len(window.project.loads)
    panel._add()
    assert window.project.loads[-1].magnitude == pytest.approx(0.004)
    window.viewer.set_selection([FaceRef(0, top)])
    _type(panel.value, "0")
    panel._add()
    assert len(window.project.loads) == before + 1 and "0" in window.warnings[-1]


def test_load_cases_have_names_of_their_own(window, monkeypatch):
    project = window.project
    window._go(mw.STEP_LOAD)
    panel = window.panels[mw.STEP_LOAD]
    # the button itself: Qt hands its slot a `checked` argument, which became the name
    panel.case_box.set_open(True)
    add = next(b for b in panel.case_box.findChildren(QPushButton) if b.text() == "추가")
    add.click()
    add.click()
    assert [c.name for c in project.cases] == [f"하중 케이스 {n}" for n in (1, 2, 3)]
    project.active_case = 1
    del project.cases[0]
    panel._add_case()
    names = [c.name for c in project.cases]
    assert len(set(names)) == 3
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: (names[0], True)))
    panel._rename_case()  # the last one is active
    assert [c.name for c in project.cases] == names and names[0] in window.warnings[-1]
