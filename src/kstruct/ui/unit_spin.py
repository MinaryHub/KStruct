"""Number box that also takes arithmetic and units: "10 kN" into a box in N, "2 in" into
one in mm, "=1500*9.81" anywhere (kstruct/unitparse.py). Anything it cannot read, or a
unit of another kind, leaves the value from before the editing and says so."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QMainWindow

from kstruct.i18n import tr
from kstruct.unitparse import parse


class UnitSpinBox(QDoubleSpinBox):
    rejected = Signal(str)  # what was typed and could not be read

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.difference = False  # the box holds a temperature change (18 °F = 10 °C)
        # the box follows every key typed, so "10 parsec" passes through 10: what cannot
        # be read must return to the value from before, not to the digits typed so far
        self._kept = QDoubleSpinBox.value(self)
        self._exact: tuple[float, float] | None = None  # see show_exact
        self.editingFinished.connect(self._keep)
        self.setToolTip(tr("단위나 수식도 입력할 수 있습니다 (예: 10 kN, 2 in, =1500*9.81)"))

    def focusInEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self._kept = QDoubleSpinBox.value(self)
        super().focusInEvent(event)

    def setValue(self, value: float) -> None:  # noqa: N802 (Qt override)
        super().setValue(value)
        self._exact = None
        self._kept = QDoubleSpinBox.value(self)

    def show_exact(self, value: float, q=None) -> None:
        """Show an internal value (as `units.Quantity` q) and remember it unrounded: a
        height of 3.175 mm must not become 3.17 because the friction beside it changed."""
        self.setValue(q.show(value) if q is not None else value)
        self._exact = (float(value), QDoubleSpinBox.value(self))

    def exact(self, q=None) -> float:
        """The internal value: the remembered one while the box still shows it."""
        shown = self.value()
        if self._exact is not None and shown == self._exact[1]:
            return self._exact[0]
        return q.parse(shown) if q is not None else shown

    def interpretText(self) -> None:  # noqa: N802 (Qt override)
        super().interpretText()
        self._keep()

    def _keep(self) -> None:
        self._kept = self.value()

    def _readable(self) -> bool:
        try:
            self._read(self.lineEdit().text())
        except ValueError:
            return False
        return True

    def value(self) -> float:
        return super().value() if self._readable() else self._kept

    def fixup(self, text: str) -> str:
        """Called on leaving the box with a text that is no valid value."""
        try:
            value = self._read(text)
        except ValueError:
            value = self._kept
            self._say(text)
        else:  # readable, only out of range: the nearest value the box takes
            value = min(max(value, self.minimum()), self.maximum())
        return f"{self.prefix()}{self.textFromValue(value)}{self.suffix()}"

    def _say(self, text: str) -> None:
        self.rejected.emit(text)
        window = self.window()
        if isinstance(window, QMainWindow):
            window.statusBar().showMessage(
                tr("'{text}'은(는) 읽을 수 없는 값이라 이전 값을 유지했습니다.", text=text.strip()),
                6000,
            )

    def unit(self) -> str:
        return self.suffix().strip()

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
