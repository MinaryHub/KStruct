"""Nothing in the window is cut off at the smallest supported size (1280×720), in either
language: side-panel texts fit their widgets, the panels need no horizontal scrolling and
neither tool bar hides buttons behind its overflow arrow."""

import pytest
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QToolBar,
    QToolButton,
)

from kstruct import i18n

WIDTH, HEIGHT = 1280, 720


@pytest.fixture(params=["ko", "en"])
def language(request, monkeypatch, tmp_path):
    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path))  # no saved splitter position
    monkeypatch.setenv("KSTRUCT_LANG", request.param)
    i18n.set_language(request.param)
    yield request.param
    monkeypatch.delenv("KSTRUCT_LANG")
    i18n.set_language("ko")


def _solved_window(qtbot):
    from kstruct.geometry.face_info import face_at
    from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind
    from kstruct.ui.main_window import MainWindow

    window = MainWindow()
    window.ask_before_close = False
    window.warn = lambda text, *a, **k: pytest.fail(text)
    qtbot.addWidget(window)
    window.resize(WIDTH, HEIGHT)
    window.show()
    window.open_sample("two_plates")
    lower, upper = (p.shape for p in window.project.parts)
    for part in window.project.parts:
        part.material_id = "s235"
    window.project.fixtures = [
        Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(lower, (50, 20, 0)))])
    ]
    window.project.loads = [
        Load(LoadKind.FORCE, [FaceRef(1, face_at(upper, (50, 20, 10)))], vector=(0, 0, -500.0))
    ]
    window.project.mesh_quality = "coarse"
    window._project_changed()
    window.solve()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    return window


def _clipped(panel) -> list[str]:
    problems = []
    for w in panel.findChildren(QAbstractButton) + panel.findChildren(QLabel):
        if not w.isVisibleTo(panel) or w.width() == 0:
            continue
        if isinstance(w, QLabel) and (w.wordWrap() or not w.text() or w.pixmap() is not None):
            continue
        if isinstance(w, QToolButton) and w.property("role") == "help":
            continue
        if not isinstance(w, QLabel | QPushButton | QCheckBox | QRadioButton):
            continue
        need = w.sizeHint().width()
        if w.width() + 1 < need:
            problems.append(f"{type(w).__name__} {w.text()!r}: {w.width()} < {need}")
    return problems


def test_nothing_is_cut_off_at_1280x720(qtbot, language):
    window = _solved_window(qtbot)
    if window.width() < WIDTH:  # e.g. a CI desktop of 1024x768: the window cannot be 1280
        window.viewer.shutdown()
        pytest.skip(f"screen narrower than {WIDTH} px (window is {window.width()} px)")
    problems = []
    for step, panel in enumerate(window.panels):
        window._go(step)
        # the narrowest the user can drag the side bar to
        window.centralWidget().setSizes([1, WIDTH])
        qtbot.wait(50)
        scroll = panel.parentWidget().parentWidget()
        assert isinstance(scroll, QScrollArea)
        if panel.minimumSizeHint().width() > scroll.viewport().width():
            problems.append(
                f"step {step + 1} needs {panel.minimumSizeHint().width()} px, "
                f"has {scroll.viewport().width()}"
            )
        problems += [f"step {step + 1}: {p}" for p in _clipped(panel)]
    for bar in window.findChildren(QToolBar):
        overflow = bar.findChild(QToolButton, "qt_toolbar_ext_button")
        if overflow is not None and overflow.isVisible():
            problems.append(f"tool bar {bar.objectName() or bar.windowTitle()!r} overflows")
    window.viewer.shutdown()
    assert not problems, "\n".join(problems)


def test_the_start_page_is_not_cut_off(qtbot, language):
    from kstruct.ui.main_window import MainWindow

    window = MainWindow()
    window.ask_before_close = False
    qtbot.addWidget(window)
    window.resize(WIDTH, HEIGHT)
    window.show()
    qtbot.wait(50)
    problems = _clipped(window.pane.widget(0))
    window.viewer.shutdown()
    assert not problems, "\n".join(problems)
