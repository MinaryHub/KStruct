"""Building blocks shared by the step panels: a foldable section, the "what to do now"
strip, a row of quick-choice chips and the safety gauge.

They exist for people who do not know structural analysis: everything that is rarely
needed folds away behind one line that still says what is set, and the one thing to do
next is always in the same place."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from kstruct.i18n import tr
from kstruct.ui import theme
from kstruct.ui.help import HelpButton


class Section(QWidget):
    """A titled block that folds away. The header line stays: title, what is set inside
    (`set_status`) and the "?" button."""

    toggled = Signal(bool)

    def __init__(self, title: str, key: str | None = None, opened: bool = False) -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QFrame()
        head.setObjectName("sectionHead")
        row = QHBoxLayout(head)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.header = QToolButton()
        self.header.setObjectName("sectionButton")
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setIconSize(QSize(12, 12))
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.toggled.connect(self._toggled)
        row.addWidget(self.header)
        self.status = _Elided()
        self.status.setProperty("role", "hint")
        self.status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.status, 1)
        if key is not None:
            row.addWidget(HelpButton(key))
        outer.addWidget(head)
        self.body = QWidget()
        self.content = QVBoxLayout(self.body)
        self.content.setContentsMargins(2, 6, 0, 8)
        self.content.setSpacing(8)
        outer.addWidget(self.body)
        self.header.setChecked(opened)
        self.body.setVisible(opened)
        self._paint_arrow()

    def _toggled(self, on: bool) -> None:
        self.body.setVisible(on)
        self._paint_arrow()
        self.toggled.emit(on)

    def _paint_arrow(self) -> None:
        name = "chevron_down" if self.header.isChecked() else "chevron_right"
        self.header.setIcon(theme.icon(name))

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            self._paint_arrow()
        super().changeEvent(event)

    def set_open(self, on: bool) -> None:
        self.header.setChecked(on)

    def is_open(self) -> bool:
        return self.header.isChecked()

    def setTitle(self, title: str) -> None:  # noqa: N802 (as QGroupBox)
        self.header.setText(title)

    def set_status(self, text: str) -> None:
        """What is set inside, shown while the section is folded too."""
        self.status.setText(text)

    def add(self, widget: QWidget) -> QWidget:
        self.content.addWidget(widget)
        return widget


class _Elided(QLabel):
    """One-line label that shortens its text with "…" instead of widening its parent."""

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt override)
        self._full = text
        self.setToolTip(text)
        super().setText(text)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return QSize(0, super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return QSize(0, super().sizeHint().height())

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        text = self.fontMetrics().elidedText(
            getattr(self, "_full", ""), Qt.TextElideMode.ElideRight, self.width()
        )
        painter.drawText(self.rect(), self.alignment(), text)


class StepGuide(QFrame):
    """The strip under the step navigator that always says what to do now: blue while
    something is to be done, green once the step is complete, amber for a warning."""

    MARKS = {"todo": "➜", "done": "✔", "warn": "!"}

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("stepGuide")
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 7, 12, 7)
        row.setSpacing(8)
        self.mark = QLabel()
        self.mark.setObjectName("guideMark")
        row.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignTop)
        self.text = QLabel()
        self.text.setWordWrap(True)
        row.addWidget(self.text, 1)
        self.state = ""
        self.show_state("todo", "")

    def show_state(self, state: str, text: str) -> None:
        if (state, text) == (self.state, self.text.text()):
            return
        self.text.setText(text)
        if state != self.state:
            self.state = state
            self.mark.setText(self.MARKS[state])
            for w in (self, self.mark):
                theme.mark(w, state=state)


class Chips(QWidget):
    """A row of buttons of which one is on: the choices people use most, one click away."""

    chosen = Signal(object)

    def __init__(self, options: list[tuple[str, object]] = (), columns: int = 0) -> None:
        super().__init__()
        self._columns = columns  # 0: all in one row
        self._row = QGridLayout(self)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(6)
        self._group = QButtonGroup(self)
        self._group.setExclusive(False)
        self._buttons: list[tuple[QPushButton, object]] = []
        self.set_options(list(options))

    def set_options(self, options: list[tuple[str, object]]) -> None:
        if [(b.text(), v) for b, v in self._buttons] == options:
            return
        for b, _ in self._buttons:
            self._group.removeButton(b)
            self._row.removeWidget(b)
            b.hide()
            b.deleteLater()
        self._buttons = []
        for text, value in options:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("chip", "true")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, v=value: self._clicked(v))
            self._group.addButton(b)
            i = len(self._buttons)
            self._row.addWidget(b, *(divmod(i, self._columns) if self._columns else (0, i)))
            self._buttons.append((b, value))

    def _clicked(self, value) -> None:
        self.set_current(value)
        self.chosen.emit(value)

    def set_current(self, value) -> None:
        for b, v in self._buttons:
            b.setChecked(v == value)

    def current(self):
        return next((v for b, v in self._buttons if b.isChecked()), None)

    def button(self, value) -> QPushButton | None:
        return next((b for b, v in self._buttons if v == value), None)


class SafetyGauge(QWidget):
    """Where the safety factor lies: red below 1 (does not hold), amber up to the
    recommended value, green above it. Reads without knowing what the number means."""

    HEIGHT = 62

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.fos, self.target, self.limit = 0.0, 1.5, 1.0

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return QSize(200, int(self.fontMetrics().height() * 2.4 + 18))

    minimumSizeHint = sizeHint  # noqa: N815 (Qt override)

    def set_data(self, fos: float, target: float, name: str = "") -> None:
        """name: what the number is, when it is not the safety factor."""
        self.fos, self.target = float(fos), float(target)
        text = tr(
            "{name} {fos} · 권장 {target:g} 이상",
            name=name or tr("안전율"),
            fos=self._number(),
            target=self.target,
        )
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.update()

    def _number(self) -> str:
        from kstruct.report.summary import factor_text

        return factor_text(self.fos)

    def span(self) -> float:
        """Safety factor at the right end of the scale."""
        return 2.0 * max(self.target, 1.0)

    def _captions(self, x, metrics) -> list[tuple[float, str]]:
        """(left edge, text) of the captions under the two limits: centred on their marks,
        moved apart where a recommendation close to 1 would write them over each other."""
        texts = [tr("한계 1.0"), tr("권장 {target:g}", target=self.target)]
        low, high = (metrics.horizontalAdvance(text) + 2 for text in texts)
        a, b = x(1.0) - low / 2, x(self.target) - high / 2
        if self.target <= 1.0:  # one and the same mark
            return [(min(max(b, 0.0), self.width() - high), texts[1])]
        overlap = a + low + 12 - b
        if overlap > 0:
            a, b = a - overlap / 2, b + overlap / 2
        a = max(a, 0.0)
        b = min(max(b, a + low + 12), self.width() - high)
        return [(a, texts[0]), (b, texts[1])]

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        line = self.fontMetrics().height()
        left, right = 2.0, self.width() - 2.0
        top, thick = line * 1.05 + 7, 10.0
        span = self.span()

        def x(value: float) -> float:
            return left + (right - left) * min(max(value / span, 0.0), 1.0)

        # the three zones, the outer ends rounded
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(left, top, right - left, thick), thick / 2, thick / 2)
        p.save()
        p.setClipPath(clip)
        for a, b, colour in (
            (0, 1.0, t.fail),
            (1.0, self.target, t.warn),
            (self.target, span, t.ok),
        ):
            p.fillRect(QRectF(x(a), top, x(b) - x(a), thick), QColor(colour))
        p.restore()

        # limits under the bar
        font = theme.weighted(QFont(self.font()), False)
        font.setPointSizeF(max(self.font().pointSizeF() - 1.5, 7))
        p.setFont(font)
        p.setPen(QColor(t.muted))
        below = QRectF(0, top + thick + 3, self.width(), line)
        metrics = p.fontMetrics()

        for value in (1.0, self.target):
            p.setPen(QPen(QColor(t.surface), 2))
            p.drawLine(QPointF(x(value), top), QPointF(x(value), top + thick))
        p.setPen(QColor(t.muted))
        for start, text in self._captions(x, metrics):
            width = metrics.horizontalAdvance(text) + 2
            p.drawText(QRectF(start, below.top(), width, line), Qt.AlignmentFlag.AlignCenter, text)

        # the marker with the number
        mx = min(max(x(self.fos), left + 5), right - 5)
        bold = theme.weighted(QFont(self.font()), True)
        p.setFont(bold)
        p.setPen(QColor(t.text))
        text = self._number() if self.fos <= span else f"{self._number()} ▸"
        w = p.fontMetrics().horizontalAdvance(text) + 4
        p.drawText(
            QRectF(min(max(mx - w / 2, 0.0), self.width() - w), 0, w, line),
            Qt.AlignmentFlag.AlignCenter,
            text,
        )
        tip = QPainterPath(QPointF(mx, top + 2))
        tip.lineTo(mx - 6, top - 6)
        tip.lineTo(mx + 6, top - 6)
        tip.closeSubpath()
        p.fillPath(tip, QColor(t.text))
