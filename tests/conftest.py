"""Shared test set-up.

The UI tests open dozens of main windows, each with an OpenGL render window. Under
software OpenGL (Xvfb/Mesa, as in CI) the process crashed now and then deep into the run
with a segmentation fault in the Qt event loop. Closed windows are only destroyed when
their deferred-delete events are processed and the Python wrappers collected, so their
GL contexts piled up. After every test, release what the test left behind.
"""

import gc

import pytest


@pytest.fixture(autouse=True)
def _release_windows():
    # autouse fixtures are set up first and torn down last: this runs after pytest-qt
    # has closed the widgets the test registered with qtbot
    yield
    try:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return
    app = QApplication.instance()
    if app is None:
        return
    from kstruct.ui.main_window import MainWindow

    for widget in app.topLevelWidgets():
        if isinstance(widget, MainWindow):
            widget.ask_before_close = False
            widget.close()  # closeEvent releases the render window (viewer.shutdown)
            widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    gc.collect()


@pytest.fixture
def english(monkeypatch):
    """The program in English. The variable goes first on the way back: while it is set, it
    overrides set_language, and every later test would see English."""
    from kstruct import i18n

    monkeypatch.setenv("KSTRUCT_LANG", "en")
    i18n.set_language("en")
    yield
    monkeypatch.delenv("KSTRUCT_LANG")
    i18n.set_language("ko")
