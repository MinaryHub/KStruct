"""A short guided tour: one card at a time that points at a part of the window (the step
navigator, the side panel, the 3D view's tools, the next-step button, help)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from kstruct.i18n import tr

MARGIN = 6  # px between the highlight frame and its target


class Tour(QFrame):
    """Cards shown one after another over `window`; each step is (target getter, title,
    text). The highlight is a frame around the target (never over the 3D view itself:
    a native OpenGL child can hide widgets above it)."""

    finished = Signal()

    def __init__(self, window: QWidget, steps: list[tuple[Callable[[], QWidget], str, str]]):
        super().__init__(window)
        self.window_, self.steps = window, steps
        self.setObjectName("tourCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(316)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 12)
        self.title = QLabel()
        self.title.setProperty("role", "section")
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.counter = QLabel()
        self.counter.setProperty("role", "hint")
        layout.addWidget(self.title)
        layout.addWidget(self.text)
        buttons = QHBoxLayout()
        buttons.addWidget(self.counter, 1)
        self.back = QPushButton(tr("이전"))
        self.back.setProperty("compact", "true")
        self.back.clicked.connect(lambda: self.go(self.index - 1))
        self.next = QPushButton(tr("다음"))
        self.next.setProperty("primary", "true")
        self.next.setProperty("compact", "true")
        self.next.clicked.connect(self._next)
        close = QPushButton(tr("그만 보기"))
        close.setProperty("compact", "true")
        close.clicked.connect(self.finish)
        for b in (self.back, self.next, close):
            buttons.addWidget(b)
        layout.addLayout(buttons)

        self.highlight = QFrame(window)
        self.highlight.setObjectName("tourHighlight")
        self.highlight.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.highlight.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.index = 0
        window.installEventFilter(self)

    def start(self) -> None:
        self.show()
        self.go(0)

    def go(self, index: int) -> None:
        if not 0 <= index < len(self.steps):
            return
        self.index = index
        getter, title, text = self.steps[index]
        self.title.setText(title)
        self.text.setText(text)
        self.counter.setText(f"{index + 1} / {len(self.steps)}")
        self.back.setEnabled(index > 0)
        last = index == len(self.steps) - 1
        self.next.setText(tr("시작하기") if last else tr("다음"))
        self._place(getter())

    def _next(self) -> None:
        if self.index == len(self.steps) - 1:
            self.finish()
        else:
            self.go(self.index + 1)

    def target_rect(self, target: QWidget | None) -> QRect | None:
        if target is None or not target.isVisible():
            return None
        top_left = target.mapTo(self.window_, QPoint(0, 0))
        return QRect(top_left, target.size()).adjusted(-MARGIN, -MARGIN, MARGIN, MARGIN)

    def _place(self, target: QWidget | None) -> None:
        """Highlight the target; the card itself stays at the bottom left, over the side
        panel (a plain Qt area: over the 3D view a native OpenGL window could hide it)."""
        win = self.window_.rect()
        # wrapped text: the height follows from the fixed width
        self.layout().invalidate()
        self.resize(self.width(), self.layout().totalHeightForWidth(self.width()))
        rect = self.target_rect(target)
        if rect is None:
            self.highlight.hide()
        else:
            self.highlight.setGeometry(rect.intersected(win))
            self.highlight.show()
            self.highlight.raise_()
        self.move(12, max(8, win.height() - self.height() - 72))
        self.raise_()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt override)
        if obj is self.window_ and event.type() == QEvent.Type.Resize and self.isVisible():
            self.go(self.index)
        return False

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.key() == Qt.Key.Key_Escape:
            self.finish()
        else:
            super().keyPressEvent(event)

    def finish(self) -> None:
        self.window_.removeEventFilter(self)
        self.highlight.hide()
        self.highlight.deleteLater()
        self.hide()
        self.deleteLater()
        self.finished.emit()
