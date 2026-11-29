"""Number box that also takes arithmetic and units: "10 kN" into a box in N, "2 in" into
one in mm, "=1500*9.81" anywhere (kstruct/unitparse.py). Anything it cannot read, or a
unit of another kind, leaves the previous value."""

from __future__ import annotations

from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox

from kstruct.i18n import tr
from kstruct.unitparse import parse


class UnitSpinBox(QDoubleSpinBox):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setToolTip(tr("단위나 수식도 입력할 수 있습니다 (예: 10 kN, 2 in, =1500*9.81)"))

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
        return parse(self._body(text), self.unit())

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
            return self.value()
