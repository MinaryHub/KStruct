"""Number box that also takes arithmetic and units: "10 kN" into a box in N, "2 in" into
one in mm, "=1500*9.81" anywhere (kstruct/unitparse.py). Anything it cannot read, a unit
of another kind or a number out of range leaves the previous value, and says so."""

from __future__ import annotations

from PySide6.QtCore import QLocale, QPoint
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QToolTip

from kstruct.i18n import tr
from kstruct.unitparse import parse


class UnitSpinBox(QDoubleSpinBox):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._unit: str | None = None  # None: the unit is the suffix
        self._difference = False
        # the same digits on every PC ("1.5", never "1,5" as a German Windows writes it)
        self.setLocale(QLocale.c())
        self.setToolTip(tr("단위나 수식도 입력할 수 있습니다 (예: 10 kN, 2 in, =1500*9.81)"))

    def set_unit(self, unit: str, *, shown: bool = True, difference: bool = False) -> None:
        """The unit of the number. `shown=False` when it stands beside the box (a combo
        box); `difference` for a temperature change, which converts without the offset."""
        self._unit = unit
        self._difference = difference
        self.setSuffix(f" {unit}" if shown and unit else "")

    def unit(self) -> str:
        return self.suffix().strip() if self._unit is None else self._unit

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
        return parse(self._body(text), self.unit(), self._difference)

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
        if reason is not None and self.isVisible():
            QToolTip.showText(self.mapToGlobal(QPoint(0, self.height())), reason, self)
        return super().fixup(text)
