"""The window's everyday conveniences: change what has been set, type a weight, keep a
result over changes that do not matter to it, larger text, own materials."""

import numpy as np
import pytest

from kstruct.geometry.face_info import face_at
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind
from kstruct.units import quantity, system_of


@pytest.fixture
def window(qtbot):
    from kstruct.ui.main_window import MainWindow

    w = MainWindow()
    w.ask_before_close = False
    w.warn = lambda text, *a, **k: pytest.fail(text)
    qtbot.addWidget(w)
    w.resize(1280, 800)
    w.show()
    w.open_sample("bracket")
    project = w.project
    shape = project.parts[0].shape
    project.parts[0].material_id = "s235"
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (0, 30, 40)))])]
    project.loads = [
        Load(LoadKind.FORCE, [FaceRef(0, face_at(shape, (90, 30, 8)))], vector=(0, 0, -1000.0))
    ]
    project.mesh_quality = "coarse"
    w._project_changed()
    return w


def test_a_load_can_be_changed_and_a_weight_typed_for_a_force(window):
    from kstruct.ui import main_window as mw

    window._go(mw.STEP_LOAD)
    panel = window.panels[mw.STEP_LOAD]
    faces = list(window.project.loads[0].faces)
    panel.start_edit(0)
    assert panel.guide()[0] == "todo"
    assert panel.add_btn.text() == "변경 저장" and panel.cancel_edit.isVisibleTo(window)
    assert window.viewer.selection == faces  # the faces it acts on are picked again
    assert panel.value.value() == pytest.approx(1000.0)
    panel._add()  # nothing touched: the same load
    assert len(window.project.loads) == 1
    assert window.project.loads[0].vector == (0.0, 0.0, -1000.0)
    assert window.project.loads[0].faces == faces

    panel.start_edit(0)
    panel.value.lineEdit().setText("100 kg")
    panel.value.interpretText()
    panel._add()
    assert len(window.project.loads) == 1
    assert window.project.loads[0].vector[2] == pytest.approx(-980.665, abs=0.01)
    assert panel.add_btn.text() != "변경 저장"

    panel.start_edit(0)
    panel._cancel_edit()
    assert window.project.loads[0].vector[2] == pytest.approx(-980.665, abs=0.01)
    assert window.viewer.selection == []


def test_a_fixture_can_be_changed_in_place(window):
    from kstruct.ui import main_window as mw

    window._go(mw.STEP_FIXTURE)
    panel = window.panels[mw.STEP_FIXTURE]
    fixtures = window.project.fixtures
    fixtures.append(Fixture(FixtureKind.ELASTIC, list(fixtures[0].faces), stiffness=1234.5))
    panel.refresh()
    panel.start_edit(1)
    assert panel._current_kind() == FixtureKind.ELASTIC
    assert panel.stiffness.value() == pytest.approx(1234.5)
    panel.stiffness.setValue(2000.0)
    panel._add()
    assert [f.kind for f in window.project.fixtures] == [FixtureKind.FIXED, FixtureKind.ELASTIC]
    assert window.project.fixtures[1].stiffness == pytest.approx(2000.0)


def test_a_second_weight_replaces_the_first(window):
    from kstruct.ui import main_window as mw

    window._go(mw.STEP_LOAD)
    panel = window.panels[mw.STEP_LOAD]
    for _ in range(2):
        panel.kind.setCurrentIndex(panel.kind.findData(LoadKind.GRAVITY))
        panel._add()
    kinds = [ld.kind for ld in window.project.loads]
    assert kinds.count(LoadKind.GRAVITY) == 1  # not twice the weight


def test_a_result_stays_until_something_it_depends_on_changes(window, qtbot):
    window.solve()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    stress = float(window.result.von_mises.max())
    verdict = window.summary.parts[0]

    window.project.target_overrides = {"ductile": 9.0}
    window._project_changed()
    assert window.result is not None  # judged again, not thrown away
    assert float(window.result.von_mises.max()) == stress
    assert window.summary.parts[0].verdict != verdict.verdict

    window.project.units = "US"
    window._project_changed()
    assert window.result is not None

    window.project.loads[0].vector = (0.0, 0.0, -2000.0)
    window._project_changed()
    assert window.result is None  # another load: the numbers would be wrong
    window.undo()
    assert window.result is not None  # back to what was solved
    assert float(window.result.von_mises.max()) == stress


def test_larger_text_and_high_contrast(window, qtbot):
    from PySide6.QtWidgets import QApplication

    from kstruct.ui import main_window as mw
    from kstruct.ui import theme

    normal = QApplication.font().pointSizeF()
    try:
        window.set_text_size("larger")
        window.set_contrast(True)
        qtbot.wait(50)
        assert QApplication.font().pointSizeF() == pytest.approx(
            normal * theme.TEXT_SIZES["larger"], rel=0.06
        )
        assert theme.current() is theme.CONTRAST["light"]
        for step in (mw.STEP_OPEN, mw.STEP_LOAD, mw.STEP_SOLVE):
            window._go(step)
            qtbot.wait(20)
            panel = window.panels[step]
            assert panel.minimumSizeHint().width() <= window.stack.widget(step).viewport().width()
    finally:
        window.set_text_size("normal")
        window.set_contrast(False)
    assert QApplication.font().pointSizeF() == pytest.approx(normal)


def test_a_copied_material_keeps_what_the_form_does_not_show(qtbot):
    import dataclasses

    from kstruct import standards
    from kstruct.model import Project
    from kstruct.ui.dialogs import MaterialDialog

    base = dataclasses.replace(
        standards.materials()["s235"],
        conductivity_table=((20.0, 50.0), (400.0, 40.0)),
        tangent_modulus=1450.0,
        compressive_strength=700.0,
    )
    system = system_of(Project())
    dialog = MaterialDialog(base, system)
    qtbot.addWidget(dialog)
    dialog.name.setText("사본")
    copy = dialog.material()
    assert copy.conductivity_table == base.conductivity_table
    assert (
        copy.yield_strength == base.yield_strength and copy.tangent_modulus == base.tangent_modulus
    )
    dialog.k.setValue(dialog.k.value() + 5)
    dialog.uts.setValue(dialog.uts.value() + 50)
    changed = dialog.material()
    # the curve over temperature follows the value typed, the plastic slope is not known
    ratio = changed.thermal_conductivity / base.thermal_conductivity
    assert changed.conductivity_table[1] == pytest.approx((400.0, 40.0 * ratio))
    assert changed.tangent_modulus is None and changed.compressive_strength == 700.0
    stress = quantity(system, "stress")
    assert stress.show(changed.tensile_strength) == pytest.approx(dialog.uts.value())


@pytest.mark.parametrize("language", ["ko", "en"])
@pytest.mark.parametrize("target", [1.0, 1.1, 1.5, 3.0, 8.0])
def test_the_captions_of_the_safety_scale_do_not_overlap(qtbot, language, target):
    from kstruct import i18n
    from kstruct.ui.widgets import SafetyGauge

    i18n.set_language(language)
    try:
        gauge = SafetyGauge()
        qtbot.addWidget(gauge)
        gauge.resize(260, gauge.sizeHint().height())
        gauge.set_data(1.2, target)
        metrics = gauge.fontMetrics()
        placed = gauge._captions(lambda v: 260 * min(v / gauge.span(), 1.0), metrics)
        end = -1.0
        for start, text in placed:
            assert start > end
            end = start + metrics.horizontalAdvance(text)
        assert end <= 260
        assert not gauge.grab().isNull()
    finally:
        i18n.set_language("ko")


def test_the_colour_bar_and_the_moved_model_stay_inside_the_view(window, qtbot):
    from kstruct.ui import main_window as mw

    window.solve()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    window._go(mw.STEP_RESULT)
    viewer, mesh, result = window.viewer, window.mesh, window.result
    panel = window.panels[mw.STEP_RESULT]
    for i in range(panel.field.count()):
        panel.field.setCurrentIndex(i)
        ((title, bar),) = viewer.plotter.scalar_bars.items()
        middle = bar.GetPosition()[0] + bar.GetWidth() / 2
        assert middle <= 0.93, title  # half the shortest title still fits

    camera = viewer.plotter.renderer.GetActiveCamera()
    field = viewer._result_field
    diagonal = float(np.linalg.norm(np.ptp(mesh.nodes, axis=0)))
    far = 0.6 * diagonal / float(np.abs(result.displacement).max())
    viewer.fit()
    before = camera.GetParallelScale(), camera.GetPosition()
    viewer.show_result(mesh, result.displacement, field, 0.0)
    assert (camera.GetParallelScale(), camera.GetPosition()) == before
    viewer.show_result(mesh, result.displacement, field, far)
    assert viewer._in_view(mesh.nodes + far * result.displacement)
    camera.Zoom(4.0)  # looking closely at something: the view is left alone
    near = camera.GetPosition(), camera.GetViewAngle()
    viewer.show_result(mesh, result.displacement, field, far)
    assert (camera.GetPosition(), camera.GetViewAngle()) == near
