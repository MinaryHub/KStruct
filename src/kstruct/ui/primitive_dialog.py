"""Dialog for putting a basic solid (box, round bar, pipe) into the assembly: its size, its
material and, if wanted, its mass entered by hand (a box standing in for a 20 kg load)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from kstruct import standards
from kstruct.geometry.primitives import DEFAULTS, PRIMITIVES
from kstruct.i18n import tr, tr_data
from kstruct.ui.help import with_help
from kstruct.ui.unit_spin import UnitSpinBox
from kstruct.units import quantity, system_of


class PrimitiveDialog(QDialog):
    def __init__(self, app, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("기본 도형 추가"))
        self.setMinimumWidth(380)
        project = app.project
        system = system_of(project) if project is not None else "SI"
        self._length = quantity(system, "length")
        self._mass = quantity(system, "mass")
        layout = QVBoxLayout(self)
        hint = QLabel(
            tr(
                "상자·원기둥·파이프를 바닥 위에 놓습니다. 무게를 직접 넣으면 그 무게의 물건(짐, "
                "장비)으로 계산합니다."
            )
        )
        hint.setWordWrap(True)
        hint.setProperty("role", "hint")
        layout.addWidget(hint)
        form = QFormLayout()
        self.kind = QComboBox()
        for key, (label, _) in PRIMITIVES.items():
            self.kind.addItem(tr(label), key)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        form.addRow(tr("모양"), with_help(self.kind, "assembly.shape"))
        self.spins: dict[str, UnitSpinBox] = {}
        self._rows: dict[str, QLabel] = {}
        keys = dict.fromkeys(k for _, dims in PRIMITIVES.values() for k, _ in dims)
        for key in keys:
            spin = UnitSpinBox()
            spin.setRange(0.0, 1e6)
            spin.setDecimals(2)
            spin.setSuffix(f" {self._length.unit}")
            label = QLabel()
            form.addRow(label, spin)
            self.spins[key] = spin
            self._rows[key] = label
        self.material = QComboBox()
        self.material.addItem(tr("나중에 지정 (2단계)"), None)
        for mid, m in standards.project_materials(project).items():
            self.material.addItem(tr_data(m.name), mid)
        form.addRow(tr("재료"), self.material)
        self.use_mass = QCheckBox(tr("무게 직접 입력"))
        self.mass = UnitSpinBox()
        self.mass.setRange(0.0, 1e7)
        self.mass.setDecimals(2)
        self.mass.setSuffix(f" {self._mass.unit}")
        self.mass.setEnabled(False)
        self.use_mass.toggled.connect(self.mass.setEnabled)
        form.addRow(with_help(self.use_mass, "part.mass"), self.mass)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._kind_changed()

    def _kind_changed(self) -> None:
        kind = self.kind.currentData()
        dims = dict(PRIMITIVES[kind][1])
        for key, spin in self.spins.items():
            shown = key in dims
            spin.setVisible(shown)
            self._rows[key].setVisible(shown)
            if shown:
                self._rows[key].setText(tr(dims[key]))
                spin.setValue(self._length.show(DEFAULTS[kind][key]))

    def values(self) -> tuple:
        """(kind, dimensions in mm, material id or None, mass in kg or None)."""
        kind = self.kind.currentData()
        dims = {key: self._length.parse(self.spins[key].value()) for key, _ in PRIMITIVES[kind][1]}
        mass = self._mass.parse(self.mass.value()) if self.use_mass.isChecked() else None
        return kind, dims, self.material.currentData(), mass
