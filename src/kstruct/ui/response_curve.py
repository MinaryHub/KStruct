"""Frequency response curve of a vibration (harmonic) result: the largest stress in the
model against the excitation frequency, natural frequencies as dashed lines and the
frequency shown in the 3D view as a solid one. Clicking picks a frequency."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from kstruct.i18n import tr
from kstruct.ui import theme

PAD_LEFT, PAD_RIGHT, PAD_TOP, PAD_BOTTOM = 46, 10, 10, 30


class ResponseCurve(QWidget):
    picked = Signal(float)  # Hz

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.freqs = np.zeros(0)
        self.values = np.zeros(0)
        self.natural: list[float] = []
        self.selected: float | None = None
        self.unit = ""
        self.limit: float | None = None  # strength line (same unit as values)
        self.colours: theme.Theme | None = None  # None: the current theme

    def set_data(self, freqs, values, natural, unit: str, limit: float | None = None) -> None:
        self.freqs, self.values = np.asarray(freqs, float), np.asarray(values, float)
        self.natural, self.unit, self.limit = list(natural), unit, limit
        self.update()

    def set_selected(self, freq: float | None) -> None:
        self.selected = freq
        self.update()

    def sizeHint(self):  # noqa: N802 (Qt override)
        size = super().sizeHint()
        size.setHeight(170)
        return size

    # --- geometry -------------------------------------------------------------------

    def _plot_rect(self) -> QRectF:
        return QRectF(
            PAD_LEFT,
            PAD_TOP,
            max(10, self.width() - PAD_LEFT - PAD_RIGHT),
            max(10, self.height() - PAD_TOP - PAD_BOTTOM),
        )

    def _y_range(self) -> tuple[float, float]:
        """Log axis bounds (decades) around the data and the strength line."""
        values = self.values[self.values > 0]
        if len(values) == 0:
            return 0.0, 1.0
        lo, hi = np.log10(values.min()), np.log10(values.max())
        if self.limit:
            hi = max(hi, np.log10(self.limit))
        lo, hi = np.floor(lo), np.ceil(hi)
        return lo, max(hi, lo + 1)

    def _x(self, f: float, rect: QRectF) -> float:
        f0, f1 = self.freqs[0], self.freqs[-1]
        return rect.left() + (f - f0) / (f1 - f0 or 1.0) * rect.width()

    def _y(self, v: float, rect: QRectF, lo: float, hi: float) -> float:
        t = (np.log10(max(v, 10**lo)) - lo) / (hi - lo)
        return rect.bottom() - t * rect.height()

    # --- painting -------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        t = self.colours or theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(t.surface))
        rect = self._plot_rect()
        p.setPen(QPen(QColor(t.border), 1))
        p.drawRect(rect)
        if len(self.freqs) < 2:
            p.end()
            return
        lo, hi = self._y_range()
        font = theme.weighted(p.font(), False)
        font.setPointSizeF(max(7.0, font.pointSizeF() * 0.85))
        p.setFont(font)
        muted = QColor(t.muted)

        # decades on the stress axis
        for d in range(int(lo), int(hi) + 1):
            y = self._y(10.0**d, rect, lo, hi)
            p.setPen(QPen(QColor(t.border), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            p.setPen(muted)
            p.drawText(
                QRectF(0, y - 8, PAD_LEFT - 4, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{10.0**d:g}",
            )
        # frequency ticks at the ends and the middle
        # the end labels grow inwards so they are never cut off
        ticks = (
            (self.freqs[0], 0, Qt.AlignmentFlag.AlignLeft),
            ((self.freqs[0] + self.freqs[-1]) / 2, -40, Qt.AlignmentFlag.AlignHCenter),
            (self.freqs[-1], -80, Qt.AlignmentFlag.AlignRight),
        )
        for f, shift, align in ticks:
            x = self._x(f, rect)
            p.drawText(QRectF(x + shift, rect.bottom() + 2, 80, 14), align, f"{f:,.0f}")
        p.drawText(
            QRectF(rect.left(), rect.bottom() + 14, rect.width(), 14),
            Qt.AlignmentFlag.AlignHCenter,
            tr("진동수 (Hz) · 세로: 최대 응력 ({unit}, 로그)", unit=self.unit),
        )
        # natural frequencies
        p.setPen(QPen(muted, 1, Qt.PenStyle.DashLine))
        for f in self.natural:
            if self.freqs[0] <= f <= self.freqs[-1]:
                x = self._x(f, rect)
                p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        # strength
        if self.limit:
            y = self._y(self.limit, rect, lo, hi)
            p.setPen(QPen(QColor(t.fail), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        # the curve
        path = QPainterPath()
        for i, (f, v) in enumerate(zip(self.freqs, self.values, strict=True)):
            point = QPointF(self._x(f, rect), self._y(v, rect, lo, hi))
            path.moveTo(point) if i == 0 else path.lineTo(point)
        p.setPen(QPen(QColor(t.accent), 2))
        p.drawPath(path)
        # the frequency shown
        if self.selected is not None:
            x = self._x(self.selected, rect)
            v = float(np.interp(self.selected, self.freqs, self.values))
            p.setPen(QPen(QColor(t.text), 1))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            p.setBrush(QColor(t.accent))
            p.drawEllipse(QPointF(x, self._y(v, rect, lo, hi)), 4, 4)
        p.end()

    def to_png(self, width: int = 640, height: int = 260) -> bytes:
        """The curve drawn on its own in light colours, for the report."""
        from PySide6.QtCore import QBuffer, QIODevice

        copy = ResponseCurve()
        copy.colours = theme.LIGHT
        copy.set_data(self.freqs, self.values, self.natural, self.unit, self.limit)
        copy.set_selected(self.selected)
        copy.setFixedSize(width, height)
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        copy.grab().save(buffer, "PNG")
        copy.deleteLater()
        return bytes(buffer.data())

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if len(self.freqs) < 2:
            return
        rect = self._plot_rect()
        x = min(max(event.position().x(), rect.left()), rect.right())
        f = self.freqs[0] + (x - rect.left()) / rect.width() * (self.freqs[-1] - self.freqs[0])
        # snap to a natural frequency close by (a resonance is what one aims at)
        for fn in self.natural:
            if abs(self._x(fn, rect) - x) <= 4:
                f = fn
        self.picked.emit(float(f))
