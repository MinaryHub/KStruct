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


@pytest.mark.parametrize("size", ["normal", "larger"])
def test_nothing_is_cut_off_at_1280x720(qtbot, language, size):
    window = _solved_window(qtbot)
    if window.width() < WIDTH:  # e.g. a CI desktop of 1024x768: the window cannot be 1280
        window.viewer.shutdown()
        pytest.skip(f"screen narrower than {WIDTH} px (window is {window.width()} px)")
    if size != "normal":
        window.set_text_size(size)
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


def _contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two #rrggbb colours."""

    def luminance(c: str) -> float:
        v = [int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_text_is_readable_in_every_look():
    """4.5:1 for all text (WCAG AA), 7:1 (AAA) with high contrast."""
    from kstruct.ui import theme

    looks = [(t, 4.5) for t in theme.THEMES.values()] + [(t, 7.0) for t in theme.CONTRAST.values()]
    for t, least in looks:
        pairs = [
            (ink, back) for ink in (t.text, t.muted, t.accent) for back in (t.surface, t.window)
        ] + [
            (t.accent_text, t.accent),
            (t.ok, t.ok_soft),
            (t.warn, t.warn_soft),
            (t.fail, t.fail_soft),
            (t.accent, t.accent_soft),
            (t.viewer_text, t.viewer_top),
            (t.viewer_text, t.viewer_bottom),
        ]
        for ink, back in pairs:
            assert _contrast(ink, back) >= least, (t.name, ink, back, _contrast(ink, back))


def test_text_size_and_contrast_are_remembered(qtbot, language):
    from PySide6.QtWidgets import QApplication

    from kstruct.ui import prefs, theme
    from kstruct.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    height = window.nav.height()
    window.set_text_size("larger")
    window.contrast_action.setChecked(True)
    assert QApplication.font().pointSizeF() == pytest.approx(14.0)
    assert window.nav.height() > height and window.theme is theme.CONTRAST["light"]
    window.toggle_theme()
    assert window.theme is theme.CONTRAST["dark"]
    other = MainWindow()  # the next start
    qtbot.addWidget(other)
    assert (prefs.text_size(), prefs.contrast()) == ("larger", True)
    assert other.theme is theme.CONTRAST["dark"]
    theme.apply(QApplication.instance())
