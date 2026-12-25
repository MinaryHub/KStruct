"""v0.4 usability tools: standard views, box / same-size / connected-face selection,
view-only hiding, list highlighting, keyboard shortcuts, drag and drop, and the red
marking of the parts an analysis error is about."""

import numpy as np
import pytest
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QAction, QDropEvent
from PySide6.QtWidgets import QDoubleSpinBox, QInputDialog, QPushButton

from kstruct import diagnose
from kstruct.fem import SolverError
from kstruct.geometry import faces_of
from kstruct.geometry.assembly import bounds
from kstruct.geometry.face_info import face_at, similar_faces, tangent_faces
from kstruct.geometry.samples import _box, bolted_plates, l_bracket, write_step
from kstruct.model import (
    Bolt,
    Connection,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Load,
    LoadKind,
    Part,
    Project,
)


def _window(qtbot):
    from kstruct.ui.main_window import MainWindow

    window = MainWindow()
    window.ask_before_close = False
    qtbot.addWidget(window)
    window.resize(1280, 720)
    window.show()
    return window


# --- geometry helpers -------------------------------------------------------------------


def _filleted_box():
    box = BRepPrimAPI_MakeBox(20, 20, 20).Shape()
    fillet = BRepFilletAPI_MakeFillet(box)
    fillet.Add(3.0, TopoDS.Edge(TopExp_Explorer(box, TopAbs_EDGE).Current()))
    return fillet.Shape()


def test_tangent_faces_follow_a_fillet_but_stop_at_corners():
    shape = _filleted_box()
    faces = faces_of(shape)
    from kstruct.geometry.face_info import face_info

    fillet = next(i for i, f in enumerate(faces) if face_info(f).radius is not None)
    chain = tangent_faces(shape, fillet)
    assert len(chain) == 3 and fillet in chain  # the fillet and the two faces it rounds
    # a face on the far side meets its neighbours at sharp edges only
    far = face_at(shape, (20, 10, 10)) if face_at(shape, (20, 10, 10)) not in chain else None
    if far is not None:
        assert tangent_faces(shape, far) == [far]


def test_similar_faces_find_every_hole_of_one_diameter():
    shape = l_bracket()
    faces = faces_of(shape)
    from kstruct.geometry.face_info import face_info

    holes = [i for i, f in enumerate(faces) if face_info(f).radius is not None]
    assert similar_faces(shape, holes[0]) == holes
    # a plate's top and bottom have the same area but face opposite ways
    lower = _box(0, 0, 0, 40, 20, 10)
    top = face_at(lower, (20, 10, 10))
    assert similar_faces(lower, top) == [top]


def test_tangent_lookup_does_not_change_the_shape(tmp_path):
    """The saved mesh is keyed on the brep bytes: the face tools must not write edge
    regularity into the shape."""
    from OCP.BRepTools import BRepTools

    def brep(shape, name):
        path = tmp_path / name
        BRepTools.Write_s(shape, str(path))
        return path.read_bytes()

    shape = _filleted_box()
    before = brep(shape, "before.brep")
    for i in range(len(faces_of(shape))):
        tangent_faces(shape, i)
        similar_faces(shape, i)
    assert brep(shape, "after.brep") == before


# --- diagnosis ----------------------------------------------------------------------------


def _stack(connected=True) -> Project:
    lower, upper = _box(0, 0, 0, 40, 20, 10), _box(0, 0, 10, 40, 20, 10)
    project = Project(parts=[Part(0, "a", lower, "s235"), Part(1, "b", upper, "s235")])
    if connected:
        project.connections = [
            Connection(
                ConnectionKind.CONTACT,
                [FaceRef(0, face_at(lower, (20, 10, 10)))],
                [FaceRef(1, face_at(upper, (20, 10, 10)))],
            )
        ]
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(lower, (20, 10, 0)))])]
    return project


def test_unheld_parts_follow_the_connections():
    assert diagnose.unheld_parts(_stack(connected=False)) == [1]
    contact = _stack()
    assert diagnose.unheld_parts(contact) == []  # held through the contact
    assert diagnose.unheld_parts(contact, bonded_only=True) == [1]  # ...but only by it
    assert diagnose.problem_parts(contact, SolverError("contact unstable")) == (
        [1],
        diagnose.FIX_FIXTURE,
    )
    assert diagnose.problem_parts(contact, SolverError("not converged")) == ([], None)
    assert diagnose.problem_parts(contact, ValueError("x")) == ([], None)


def test_bolt_without_contact_names_the_bolted_parts():
    project = _stack(connected=False)
    project.bolts = [Bolt(FaceRef(0, 0), FaceRef(1, 0), preload=5000.0)]
    assert diagnose.problem_parts(project, SolverError("bolt without contact")) == (
        [0, 1],
        diagnose.FIX_CONNECTION,
    )


def test_thermal_error_carries_the_part_without_a_reference():
    from kstruct.fem import generate_mesh
    from kstruct.fem.thermal import solve_thermal
    from kstruct.standards import project_materials

    project = _stack(connected=False)
    project.loads = [
        Load(
            LoadKind.FACE_TEMPERATURE,
            [FaceRef(0, face_at(project.parts[0].shape, (20, 10, 0)))],
            magnitude=50.0,
        )
    ]
    mesh = generate_mesh(project, "coarse")
    materials = {p.id: project_materials(project)[p.material_id] for p in project.parts}
    with pytest.raises(SolverError) as caught:
        solve_thermal(project, mesh, materials)
    assert caught.value.parts == (1,)
    assert diagnose.problem_parts(project, caught.value) == ([1], diagnose.FIX_LOAD)


# --- viewer ---------------------------------------------------------------------------------


def test_standard_views_look_along_the_axes(qtbot):
    window = _window(qtbot)
    window.open_sample("bracket")
    viewer = window.viewer
    for name, axis in (("front", (0, -1, 0)), ("right", (1, 0, 0)), ("top", (0, 0, 1))):
        viewer.set_view(name)
        cam = viewer.plotter.camera
        direction = np.subtract(cam.position, cam.focal_point)
        direction /= np.linalg.norm(direction)
        assert direction == pytest.approx(axis, abs=1e-6), name
    viewer.view_actions["back"].trigger()
    cam = viewer.plotter.camera
    assert np.subtract(cam.position, cam.focal_point)[1] > 0


def test_box_select_takes_only_visible_faces_and_isolate_is_view_only(qtbot):
    from kstruct.ui import main_window as mw

    window = _window(qtbot)
    window.open_sample("two_plates")
    window._go(mw.STEP_FIXTURE)
    viewer = window.viewer
    viewer.set_view("top")
    w, h = viewer.plotter.window_size
    seen = viewer.faces_in_box(0, 0, w, h)
    # from above: both plates' upward faces, nothing on the underside
    assert {r.part_id for r in seen} == {0, 1}
    bottom = FaceRef(0, face_at(window.project.parts[0].shape, (50, 20, 0)))
    assert bottom not in seen

    viewer.isolate_part(0)
    assert viewer.view_hidden == {1}
    assert {r.part_id for r in viewer.faces_in_box(0, 0, w, h)} == {0}
    assert all(p.visible for p in window.project.parts)  # still analysed

    viewer.show_all_parts()
    viewer.set_part_translucent(1, True)  # clicks pass through the upper plate
    ref = viewer._pick(w // 2, h // 2)
    assert ref is not None and ref.part_id == 0
    viewer.show_all_parts()

    # side faces seen edge-on from above are a pixel sliver that any render may or may not
    # hit, even twice in a row in the same state (CI): require the tops, never the bottom
    tops = {
        FaceRef(0, face_at(window.project.parts[0].shape, (10, 20, 5))),
        FaceRef(1, face_at(window.project.parts[1].shape, (50, 20, 10))),
    }
    assert tops <= set(seen)
    viewer.box_select(0, 0, w, h)
    picked = set(viewer.selection)
    assert tops <= picked and bottom not in picked
    assert {r.part_id for r in picked} == {0, 1}
    viewer.set_box_mode(True)
    assert viewer.box_action.isChecked()
    viewer.clear_selection()  # Esc: clears and leaves box mode
    assert viewer.selection == [] and not viewer.box_action.isChecked()
    window._go(mw.STEP_SOLVE)
    assert not viewer.box_action.isVisible()  # selection tools only where faces are picked


def test_same_size_and_context_menu(qtbot):
    from kstruct.ui import main_window as mw

    window = _window(qtbot)
    window.open_sample("bracket")
    window._go(mw.STEP_FIXTURE)
    viewer = window.viewer
    shape = window.project.parts[0].shape
    hole = FaceRef(0, face_at(shape, (75, 15, 4)))
    notices = []
    viewer.notice.connect(notices.append)
    viewer.select_similar()  # nothing selected yet: says what to do
    assert notices and viewer.selection == []
    viewer.set_selection([hole])
    viewer.select_similar()
    assert {r.face_index for r in viewer.selection} == set(similar_faces(shape, hole.face_index))
    labels = [label for label, _ in viewer.context_menu_actions(hole)]
    assert labels[0] == "이 부품만 보기" and "이어진 면 선택" in labels


def test_list_entry_highlights_its_faces(qtbot):
    from kstruct.ui import main_window as mw

    window = _window(qtbot)
    window.open_sample("bracket")
    shape = window.project.parts[0].shape
    face = FaceRef(0, face_at(shape, (0, 30, 40)))
    window.project.fixtures = [Fixture(FixtureKind.FIXED, [face])]
    window._go(mw.STEP_FIXTURE)
    panel = window.panels[mw.STEP_FIXTURE]
    panel.refresh()
    panel.items.setCurrentRow(0)
    assert window.viewer._highlight == [face]
    window._go(mw.STEP_LOAD)
    assert window.viewer._highlight == []


# --- shortcuts and files --------------------------------------------------------------------


def test_keyboard_shortcuts(qtbot):
    from kstruct.ui import main_window as mw

    window = _window(qtbot)
    window.open_sample("bracket")
    # key dispatch needs the active window, which other test windows may hold: trigger
    # the action that owns the key sequence instead
    by_key = {
        a.shortcut().toString(): a
        for a in window.findChildren(QAction)
        if not a.shortcut().isEmpty()
    }
    by_key["Alt+3"].trigger()
    assert window.nav.currentRow() == mw.STEP_FIXTURE
    by_key["7"].trigger()
    cam = window.viewer.plotter.camera
    assert np.subtract(cam.position, cam.focal_point)[2] > 0  # looking down from the top

    shape = window.project.parts[0].shape
    window.project.fixtures = [
        Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (0, 30, 40)))])
    ]
    window.panels[mw.STEP_FIXTURE].refresh()
    window.panels[mw.STEP_FIXTURE].items.setCurrentRow(0)
    window.delete_shortcut()
    assert window.project.fixtures == []

    # digits typed into an input box stay there instead of turning the view
    window._go(mw.STEP_LOAD)
    spin = window.panels[mw.STEP_LOAD].findChildren(QDoubleSpinBox)[0]
    spin.setFocus()
    spin.selectAll()
    before = window.viewer.plotter.camera.position
    qtbot.keyClick(spin, Qt.Key.Key_1)
    assert spin.text().startswith("1") and window.viewer.plotter.camera.position == before

    keys = dict(window.shortcut_entries())
    for key in ("F5", "Ctrl+M", "Alt+1", "Ctrl+/", "0", "Esc", "B", "S", "T"):
        assert key in keys, key

    window.solve_shortcut()  # no load yet: opens step 6 and leaves the run alone
    assert window.nav.currentRow() == mw.STEP_SOLVE and window.result is None


def test_dropping_a_file_opens_it(qtbot, tmp_path):
    window = _window(qtbot)
    path = write_step(bolted_plates(), tmp_path / "dropped.step")
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(path))])
    event = QDropEvent(
        QPointF(200, 200),
        Qt.DropAction.CopyAction,
        data,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dropEvent(event)
    qtbot.waitUntil(lambda: window.project is not None, timeout=10_000)
    assert len(window.project.parts) == 2

    other = QMimeData()
    other.setUrls([QUrl.fromLocalFile(str(tmp_path / "notes.txt"))])
    assert window._dropped_file(type("E", (), {"mimeData": lambda self: other})()) is None


def test_unheld_part_is_painted_and_the_fix_step_offered(qtbot):
    from kstruct.ui import main_window as mw

    window = _window(qtbot)
    window.open_sample("two_plates")
    lower, upper = (p.shape for p in window.project.parts)
    for part in window.project.parts:
        part.material_id = "s235"
    window.project.connections = []  # nothing holds the upper plate
    window.project.fixtures = [
        Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(lower, (50, 20, 0)))])
    ]
    window.project.loads = [
        Load(LoadKind.FORCE, [FaceRef(1, face_at(upper, (50, 20, 10)))], vector=(0, 0, -500.0))
    ]
    window.project.mesh_quality = "coarse"
    window._project_changed()
    warnings = []
    window.warn = lambda text, fix_step=None: warnings.append((text, fix_step))
    window.solve()
    qtbot.waitUntil(lambda: bool(warnings), timeout=120_000)
    text, step = warnings[0]
    assert step == mw.STEP_FIXTURE and "'위 판'" in text
    assert window.viewer._problem_parts == {1}
    window._project_changed()  # the next edit clears the marking
    assert window.viewer._problem_parts == set()


def test_symmetry_button_and_templates_in_the_window(qtbot, monkeypatch, tmp_path):
    from kstruct import paths
    from kstruct.geometry.face_info import face_at
    from kstruct.model import FaceRef, Fixture, FixtureKind
    from kstruct.ui import main_window as mw

    monkeypatch.setattr(paths, "templates_path", lambda: tmp_path / "templates.json")
    window = _window(qtbot)
    window.warn = lambda text, *a, **k: pytest.fail(text)
    window.open_sample("bracket")
    window._go(mw.STEP_FIXTURE)
    panel = window.panels[mw.STEP_FIXTURE]
    shape = window.project.parts[0].shape
    back = FaceRef(0, face_at(shape, (0, 30, 40)))
    window.viewer.set_selection([back])
    panel.symmetry_btn.click()
    (fx,) = window.project.fixtures
    assert fx.kind == FixtureKind.ROLLER and fx.symmetry and fx.faces == [back]
    assert panel.items.item(0).text().startswith("대칭면")

    window.project.fixtures = [Fixture(FixtureKind.FIXED, [back])]
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("뒷면 고정", True))
    save = [b for b in panel.findChildren(QPushButton) if b.text() == "조건 묶음 저장…"]
    save[0].click()
    assert "뒷면 고정" in window.template_names()
    window.project.fixtures = []
    assert window.apply_template("뒷면 고정") == (1, 0, 0)
    assert window.project.fixtures[0].faces == [back]
    assert window.apply_template("자중 (중력 −Z)") == (0, 1, 0)
    assert window.project.loads[-1].vector == (0, 0, -9810.0)
    window.undo()  # a template is one undoable edit
    assert not window.project.loads


def test_floor_and_walls_hold_parts():
    from kstruct.model import Floor, Wall

    project = _stack(connected=False)
    project.fixtures.clear()
    assert diagnose.unheld_parts(project) == [0, 1]
    lo, _ = bounds([project.parts[0].shape])
    project.floor = Floor(float(lo[2]))
    assert diagnose.unheld_parts(project) == [1]  # rests on the floor
    assert diagnose.unheld_parts(project, bonded_only=True) == [0, 1]  # ...by contact only
    project.walls = [Wall(axis=0, position=float(lo[0]), side=1, attached=True)]
    assert 0 not in diagnose.unheld_parts(project, bonded_only=True)
