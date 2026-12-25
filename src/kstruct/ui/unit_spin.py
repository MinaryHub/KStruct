"""Number box that also takes arithmetic and units: "10 kN" into a box in N, "2 in" into
one in mm, "=1500*9.81" anywhere (kstruct/unitparse.py). Anything it cannot read, a unit
of another kind or a number out of range leaves the value from before the editing, and
says so.

The box keeps the exact value and only shows a rounded one: a QDoubleSpinBox reads its own
text back whenever the editing ends, so that "4 kPa" in a box in MPa became 0.00, and a
floor at -10 mm moved to -9.906 mm when someone passed through its box in inches."""

from __future__ import annotations

import math

from PySide6.QtCore import QLocale, QPoint
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QToolTip

from kstruct.i18n import tr
from kstruct.unitparse import parse

EXACT_DECIMALS = 12  # what Qt rounds the value itself to
NOISE = 5e-7  # what a CAD kernel leaves where a zero is meant: shown as one
DIGITS = 4  # significant digits shown at least (a small value is not shown as 0.00)


def same(a: float, b: float) -> bool:
    """Whether two values differ by no more than a conversion there and back does."""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


class UnitSpinBox(QDoubleSpinBox):
    def __init__(self, parent=None) -> None:
        self._shown_decimals = 2
        super().__init__(parent)
        super().setDecimals(EXACT_DECIMALS)
        self._unit: str | None = None  # None: the unit is the suffix
        self.difference = False  # the box holds a temperature change (18 °F = 10 °C)
        # the box follows every key typed, so "10 parsec" passes through 10: what cannot
        # be read must return to the value from before, not to the digits typed so far
        self._kept = QDoubleSpinBox.value(self)
        self._exact: tuple[float, float] | None = None  # see show_exact
        self.editingFinished.connect(self._keep)
        # the same digits on every PC ("1.5", never "1,5" as a German Windows writes it)
        self.setLocale(QLocale.c())
        self.setToolTip(tr("단위나 수식도 입력할 수 있습니다 (예: 10 kN, 2 in, =1500*9.81)"))

    def set_unit(self, unit: str, *, shown: bool = True, difference: bool = False) -> None:
        """The unit of the number. `shown=False` when it stands beside the box (a combo
        box); `difference` for a temperature change, which converts without the offset."""
        self._unit = unit
        self.difference = difference
        self.setSuffix(f" {unit}" if shown and unit else "")

    def show_exact(self, value: float, q=None) -> None:
        """Show an internal value (as `units.Quantity` q) and remember it: a height of
        3.175 mm must not become 3.1749999 because the friction beside it changed."""
        self.setValue(q.show(value) if q is not None else value)
        self._exact = (float(value), QDoubleSpinBox.value(self))

    def exact(self, q=None) -> float:
        """The internal value: the remembered one while the box still shows it."""
        shown = self.value()
        if self._exact is not None and shown == self._exact[1]:
            return self._exact[0]
        return q.parse(shown) if q is not None else shown

    def focusInEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self._kept = QDoubleSpinBox.value(self)
        super().focusInEvent(event)

    def interpretText(self) -> None:  # noqa: N802 (Qt override)
        super().interpretText()
        self._keep()

    def _keep(self) -> None:
        self._kept = self.value()

    def value(self) -> float:
        """The value; the one from before the editing while what is typed is no value."""
        return QDoubleSpinBox.value(self) if self._acceptable() else self._kept

    def _acceptable(self) -> bool:
        try:
            value = self._read(self.lineEdit().text())
        except ValueError:
            return False
        return self.minimum() <= value <= self.maximum()

    def unit(self) -> str:
        return self.suffix().strip() if self._unit is None else self._unit

    def setDecimals(self, decimals: int) -> None:  # noqa: N802 (Qt name)
        """Decimals shown (more for a small value); the value itself keeps them all."""
        if decimals != self._shown_decimals:
            self._shown_decimals = decimals
            super().setDecimals(EXACT_DECIMALS)  # (writes the text again)

    # Each of these writes the text again, also when nothing changes: not while a number is
    # being typed (every key makes the panel set up its boxes again).

    def setSuffix(self, suffix: str) -> None:  # noqa: N802 (Qt name)
        if suffix != self.suffix():
            super().setSuffix(suffix)

    def setRange(self, low: float, high: float) -> None:  # noqa: N802 (Qt name)
        if (low, high) != (self.minimum(), self.maximum()):
            super().setRange(low, high)

    def decimals(self) -> int:
        return self._shown_decimals

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt override)
        decimals = self._shown_decimals
        text = f"{value:.{decimals}f}"
        if abs(value) > NOISE and float(text) != value:
            wanted = DIGITS - 1 - math.floor(math.log10(abs(value)))
            if wanted > decimals:
                text = f"{value:.{min(wanted, EXACT_DECIMALS)}f}".rstrip("0")
                missing = decimals - len(text.partition(".")[2])
                text = text + "0" * missing if missing > 0 else text.rstrip(".")
        return text[1:] if text.startswith("-") and float(text) == 0 else text

    def setValue(self, value: float) -> None:  # noqa: N802 (Qt name)
        """Nothing happens when the box holds that value: a panel that writes its boxes
        again on every key press used to rewrite a number while it was typed ("2" became
        "2.00", and the rest of "2.5" was lost)."""
        if self.hasFocus() and same(value, self.value()):
            return
        super().setValue(value)
        self._exact = None
        self._kept = QDoubleSpinBox.value(self)

    def _body(self, text: str) -> str:
        prefix, suffix = self.prefix(), self.suffix()
        if prefix and text.startswith(prefix):
            text = text[len(prefix) :]
        if suffix and text.endswith(suffix):
            text = text[: -len(suffix)]
        return text.strip()

    def _read(self, text: str) -> float:
        special = self.specialValueText()
        if special and text.strip() == special:
            return self.minimum()
        value = QDoubleSpinBox.value(self)
        if self._body(text) == self.textFromValue(value):
            return value  # not typed over: the exact value, not the rounded text
        return parse(self._body(text), self.unit(), self.difference)

    def validate(self, text: str, pos: int):  # noqa: D102 (Qt override)
        try:
            value = self._read(text)
        except ValueError:
            return (QValidator.State.Intermediate, text, pos)
        if self.minimum() <= value <= self.maximum():
            return (QValidator.State.Acceptable, text, pos)
        return (QValidator.State.Intermediate, text, pos)

    def valueFromText(self, text: str) -> float:  # noqa: N802 (Qt override)
        try:
            return self._read(text)
        except ValueError:
            return self._kept

    def rejection(self, text: str) -> str | None:
        """Why what was typed is not taken over, or None when it is."""
        body = self._body(text)
        if not body:
            return None
        try:
            value = self._read(text)
        except ValueError:
            return tr("'{text}'은(는) 이 칸에 넣을 수 없어 이전 값을 그대로 둡니다.", text=body)
        if self.minimum() <= value <= self.maximum():
            return None
        return tr(
            "{low}~{high} 사이만 넣을 수 있어 이전 값을 그대로 둡니다.",
            low=self.textFromValue(self.minimum()),
            high=self.textFromValue(self.maximum()),
        )

    def fixup(self, text: str) -> str:  # noqa: D102 (Qt override: editing ended on this)
        reason = self.rejection(text)
        if reason is None:
            return super().fixup(text)
        if self.isVisible():
            QToolTip.showText(self.mapToGlobal(QPoint(0, self.height())), reason, self)
        # (Qt itself would go back to the digits typed so far: 5 after "5 kN" in a box in mm)
        return f"{self.prefix()}{self.textFromValue(self._kept)}{self.suffix()}"
