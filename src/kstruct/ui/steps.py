"""The seven wizard step panels. Each panel edits the shared Project through the
MainWindow (passed in as `app`) and emits `changed` when the project was modified."""

from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from kstruct import standards
from kstruct.fem.bolts import grades as bolt_grades
from kstruct.fem.bolts import hole_axis, recommended_preload, suggest_size
from kstruct.fem.bolts import sizes as bolt_sizes
from kstruct.fem.carried import part_mass
from kstruct.fem.constraints import ConstraintError
from kstruct.fem.fatigue import RELIABILITY_FACTORS, SURFACE_FACTORS
from kstruct.fem.thermal import thermal_value_error
from kstruct.geometry import faces_of
from kstruct.geometry.assembly import (
    RESTING_FRICTION,
    aligned_holes,
    bounds,
    default_floor,
    default_wall,
    drop_distance,
    lowest_point,
    matrix,
    move_part,
    planes_support,
    quick_faces,
    rotation,
    set_placement,
    support_faces,
    translation,
    volume,
)
from kstruct.geometry.face_info import common_axis, face_info, faces_centroid, outward_normal
from kstruct.i18n import N_, tr, tr_data
from kstruct.model import (
    AXIS_LOADS,
    GRAVITY,
    THERMAL_LOADS,
    AnalysisKind,
    Bolt,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Floor,
    Load,
    LoadCase,
    LoadKind,
    MeshRefinement,
    Project,
    Wall,
    active_project,
)
from kstruct.report.describe import (
    describe_connection,
    describe_fixture,
    describe_load,
    describe_wall,
    load_label,
)
from kstruct.ui import theme
from kstruct.ui.dialogs import (
    MaterialDialog,
    adopt_material,
    load_user_library,
    offered_materials,
    save_user_library,
)
from kstruct.ui.help import HelpButton, HelpDialog, topic, with_help
from kstruct.ui.response_curve import ResponseCurve
from kstruct.ui.shelf import ItemShelf
from kstruct.ui.unit_spin import UnitSpinBox, same
from kstruct.ui.widgets import Chips, SafetyGauge, Section
from kstruct.unitparse import convert
from kstruct.units import fmt, quantity, system_of

if TYPE_CHECKING:
    from kstruct.ui.main_window import MainWindow

# where a new wall stands: (label, axis, side the parts are on)
WALL_SIDES = (
    (N_("왼쪽 (−X 쪽)"), 0, 1),
    (N_("오른쪽 (+X 쪽)"), 0, -1),
    (N_("앞 (−Y 쪽)"), 1, 1),
    (N_("뒤 (+Y 쪽)"), 1, -1),
)
CONNECTION_LABELS = {
    ConnectionKind.BONDED: N_("접합 (붙어 있음 — 용접·접착)"),
    ConnectionKind.CONTACT: N_("얹힘·접촉 (무게로 눌려 붙음, 당기면 떨어짐·미끄러짐)"),
}
DEFAULT_FRICTION = RESTING_FRICTION  # a resting contact holds by friction: dry steel on steel
UNIT_LABELS = [
    (None, N_("기준에 따름")),
    ("SI", N_("SI (mm · N · MPa · °C)")),
    ("US", N_("미국 (in · lbf · psi · °F)")),
]
# which physical quantity each load's value is, for unit conversion (None: no unit change)
LOAD_QUANTITY = {
    LoadKind.FORCE: "force",
    LoadKind.PRESSURE: "stress",
    LoadKind.GRAVITY: None,
    LoadKind.TEMPERATURE: "temperature_change",
    LoadKind.FACE_TEMPERATURE: "temperature",
    LoadKind.HEAT_FLOW: None,
    LoadKind.CONVECTION: None,
    LoadKind.RADIATION: None,
    LoadKind.TORQUE: "torque",
    LoadKind.BEARING: "force",
    LoadKind.CENTRIFUGAL: "speed",
    LoadKind.REMOTE: "force",
    LoadKind.MOMENT: "torque",
}
DURATION_UNITS = ("s", "min", "h")
PLAIN_LOAD_UNITS = {LoadKind.HEAT_FLOW: "W", LoadKind.CONVECTION: "W/m²·K"}
FIXTURE_LABELS = {
    FixtureKind.FIXED: (N_("완전 고정 — 볼트·용접으로 붙어 꼼짝 못 함"), "fixture.fixed"),
    FixtureKind.ROLLER: (N_("미끄럼 지지 — 얹혀 있어 옆으로는 미끄러짐"), "fixture.roller"),
    FixtureKind.PIN: (N_("핀 지지 — 구멍에 끼운 축, 돌 수는 있음"), "fixture.pin"),
    FixtureKind.DISPLACEMENT: (N_("강제 변위 (정해진 만큼 움직임)"), "fixture.displacement"),
    FixtureKind.ELASTIC: (N_("탄성 지지 (고무·스프링 받침)"), "fixture.elastic"),
}
LOAD_LABELS = {
    LoadKind.FORCE: (N_("힘"), "load.force"),
    LoadKind.PRESSURE: (N_("압력"), "load.pressure"),
    LoadKind.GRAVITY: (N_("자중 (중력)"), "load.gravity"),
    LoadKind.TEMPERATURE: (N_("온도 변화 (전체)"), "load.temperature"),
    LoadKind.FACE_TEMPERATURE: (N_("고정 온도 (면)"), "load.face_temperature"),
    LoadKind.HEAT_FLOW: (N_("열 입력 (면)"), "load.heat_flow"),
    LoadKind.CONVECTION: (N_("대류 냉각 (면)"), "load.convection"),
    LoadKind.RADIATION: (N_("복사 냉각 (면)"), "load.radiation"),
    LoadKind.TORQUE: (N_("토크 (비틀림)"), "load.torque"),
    LoadKind.BEARING: (N_("베어링 하중 (구멍에 끼운 축·핀)"), "load.bearing"),
    LoadKind.CENTRIFUGAL: (N_("원심력 (회전)"), "load.centrifugal"),
    LoadKind.REMOTE: (N_("원격 하중 (떨어진 곳에서 미는 힘)"), "load.remote"),
    LoadKind.MOMENT: (N_("모멘트 (굽히거나 비트는 힘)"), "load.moment"),
}
FACE_LOADS = (
    LoadKind.FORCE,
    LoadKind.PRESSURE,
    LoadKind.FACE_TEMPERATURE,
    LoadKind.HEAT_FLOW,
    LoadKind.CONVECTION,
    LoadKind.RADIATION,
    LoadKind.TORQUE,
    LoadKind.BEARING,
    LoadKind.REMOTE,
    LoadKind.MOMENT,
)
# loads whose direction must be a global axis (no "normal to the face" choices)
AXIS_DIRECTION_LOADS = (LoadKind.BEARING, LoadKind.REMOTE, LoadKind.MOMENT)
AXES = [
    (N_("선택한 원통면의 축"), None),
    (N_("X 축"), (1.0, 0.0, 0.0)),
    (N_("Y 축"), (0.0, 1.0, 0.0)),
    (N_("Z 축"), (0.0, 0.0, 1.0)),
]
DIRECTIONS = [
    (N_("면을 수직으로 누르기"), None, 1.0),
    (N_("면을 수직으로 당기기"), None, -1.0),
    (N_("+X 방향"), (1, 0, 0), 1.0),
    (N_("−X 방향"), (-1, 0, 0), 1.0),
    (N_("+Y 방향"), (0, 1, 0), 1.0),
    (N_("−Y 방향"), (0, -1, 0), 1.0),
    (N_("+Z 방향"), (0, 0, 1), 1.0),
    (N_("−Z 방향 (아래)"), (0, 0, -1), 1.0),
    (N_("비스듬히 (X·Y·Z 직접)"), "custom", 1.0),
]
DOWN = 7  # DIRECTIONS index of −Z
CUSTOM = 8  # ... of the slanted direction
# load kinds as the list shows them: the everyday ones first, the rest under headings
LOAD_GROUPS = (
    (None, (LoadKind.FORCE, LoadKind.PRESSURE, LoadKind.GRAVITY)),
    (
        N_("축·구멍·회전"),
        (LoadKind.BEARING, LoadKind.TORQUE, LoadKind.CENTRIFUGAL),
    ),
    (N_("떨어진 곳에서 미는 힘"), (LoadKind.REMOTE, LoadKind.MOMENT)),
    (
        N_("온도와 열"),
        (
            LoadKind.TEMPERATURE,
            LoadKind.FACE_TEMPERATURE,
            LoadKind.HEAT_FLOW,
            LoadKind.CONVECTION,
            LoadKind.RADIATION,
        ),
    ),
)
# only one of these per load case: a new one takes the old one's place
SINGLE_LOADS = (LoadKind.GRAVITY, LoadKind.TEMPERATURE, LoadKind.CENTRIFUGAL)
# fixtures most parts need; the others fold away
BASIC_FIXTURES = (FixtureKind.FIXED, FixtureKind.ROLLER, FixtureKind.PIN)


def _title(text: str, key: str) -> QWidget:
    label = QLabel(text)
    label.setObjectName("stepTitle")  # styled by ui/theme.py, like the roles below
    return with_help(label, key)


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("role", "hint")
    return label


def _section(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "section")
    return label


def _primary(button: QPushButton) -> QPushButton:
    """The one main action of a panel (filled with the accent colour)."""
    button.setProperty("primary", "true")
    button.setMinimumHeight(34)
    return button


def _row(*widgets: QWidget) -> QWidget:
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        row.addWidget(w)
    return box


def _fit_list(widget: QListWidget, most: int) -> None:
    """Height for the rows a list has (up to `most`, then it scrolls); an empty list
    takes no room at all."""
    rows = min(widget.count(), most)
    widget.setVisible(rows > 0)
    if rows:
        row = max(widget.sizeHintForRow(i) for i in range(min(widget.count(), 8)))
        widget.setFixedHeight(row * rows + 2 * widget.frameWidth() + 6)


class FacePicker(QFrame):
    """What is picked in the 3D view, and buttons for the faces people pick most: the
    bottom, the top and every hole."""

    CHOICES = (
        ("bottom", N_("아랫면")),
        ("top", N_("윗면")),
        ("holes", N_("구멍 모두")),
    )

    def __init__(self, app: MainWindow) -> None:
        super().__init__()
        self.app = app
        self.setObjectName("facePicker")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        self.label = QLabel()
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        row = QHBoxLayout()
        row.setSpacing(6)
        for what, text in self.CHOICES:
            b = QPushButton(tr(text))
            b.setProperty("compact", "true")
            b.clicked.connect(lambda _=False, w=what: self.pick(w))
            row.addWidget(b)
        self.clear = QPushButton(tr("해제"))
        self.clear.setProperty("compact", "true")
        self.clear.clicked.connect(app.viewer.clear_selection)
        row.addWidget(self.clear)
        row.addWidget(HelpButton("fixture.quick_pick"))
        layout.addLayout(row)

    def pick(self, what: str) -> None:
        refs = quick_faces(self.app.project, what) if self.app.project is not None else []
        if not refs:
            self.app.statusBar().showMessage(
                tr("이 모델에는 그런 면이 없습니다. 3D 화면에서 직접 클릭하세요."), 6000
            )
            return
        self.app.viewer.set_selection(refs)

    def show_selection(self, faces: str, count: int) -> None:
        if count:
            self.label.setText(tr("✔ 면 {n}개 선택: {faces}", n=count, faces=faces))
        else:
            self.label.setText(
                tr("3D 화면에서 면을 클릭하세요. 여러 면은 Ctrl을 누른 채 클릭합니다.")
            )
        self.clear.setEnabled(count > 0)
        theme.mark(self, picked="true" if count else "false")


class FaceHighlighter(QObject):
    """Paints the faces of the list entry under the mouse (else the one that was chosen) in
    the 3D view, so it is clear which faces an entry like "고정: 면#3, 면#7" is about."""

    def __init__(self, app: MainWindow, widget: QListWidget, faces_for_row) -> None:
        super().__init__(widget)
        self.app, self.widget, self.faces_for_row = app, widget, faces_for_row
        widget.setMouseTracking(True)
        widget.itemEntered.connect(lambda item: self.show(widget.row(item)))
        self.chosen = False  # the row a refresh makes current was not chosen by anyone
        widget.currentRowChanged.connect(self._choose)
        widget.viewport().installEventFilter(self)

    def _choose(self, row: int) -> None:
        self.chosen = row >= 0
        self.show(row)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt override)
        if event.type() == QEvent.Type.Leave:
            self.show(self.widget.currentRow() if self.chosen else -1)
        return False

    def show(self, row: int) -> None:
        if self.app.project is None:
            return
        try:
            faces = list(self.faces_for_row(row)) if row >= 0 else []
        except IndexError:
            faces = []
        self.app.viewer.set_highlight(faces)


class StepPanel(QWidget):
    changed = Signal()

    def __init__(self, app: MainWindow, title: str, key: str) -> None:
        super().__init__()
        self.app = app
        self.layout_ = QVBoxLayout(self)
        self.layout_.addWidget(_title(title, key))

    def event(self, event: QEvent) -> bool:
        # what appears, unfolds or gets a longer text may need a wider side bar: known
        # only once the layout has been asked again, after the step was opened
        if event.type() == QEvent.Type.LayoutRequest and self.isVisible():
            QTimer.singleShot(0, self, self.app.fit_side)
        return super().event(event)

    def add(self, widget: QWidget, stretch: int = 0) -> QWidget:
        self.layout_.addWidget(widget, stretch)
        return widget

    def refresh(self) -> None:
        """Re-read the project into the widgets."""

    def point_at(self, target: QWidget) -> None:
        """A frame around one of the panel's widgets for a moment: look here."""
        frame = QFrame(target)
        frame.setObjectName("tourHighlight")
        frame.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        frame.setGeometry(target.rect())
        frame.show()
        frame.raise_()
        QTimer.singleShot(2500, frame, frame.deleteLater)

    def guide(self) -> tuple[str, str]:
        """What to do now, for the strip above the panel: (widgets.StepGuide state, text)."""
        return "todo", topic(f"step.{self.STEP}").short

    STEP = ""

    def describe_faces(self, refs: list[FaceRef]) -> str:
        project = self.app.project
        names = []
        for ref in refs:
            part = project.part(ref.part_id)
            kind = tr_data(face_info(faces_of(part.shape)[ref.face_index]).kind)
            prefix = f"{tr_data(part.name)} " if len(project.parts) > 1 else ""
            names.append(
                tr("{prefix}면#{n}({kind})", prefix=prefix, n=ref.face_index + 1, kind=kind)
            )
        return ", ".join(names)


# --- 1. open ----------------------------------------------------------------------


class BoltBox(Section):
    """Bolts from the standard size table between two parts' holes: chosen by hand (two
    hole faces) or for every pair of holes that line up (geometry.assembly.aligned_holes)."""

    def __init__(self, panel: StepPanel) -> None:
        super().__init__(tr("볼트 체결"), "bolt.joint")
        self.panel = panel
        self.app = panel.app
        layout = self.content
        self.aligned_btn = QPushButton(tr("줄 맞은 구멍 모두 볼트로 연결"))
        self.aligned_btn.clicked.connect(self.add_aligned)
        layout.addWidget(with_help(self.aligned_btn, "assembly.aligned_bolts"))
        layout.addWidget(
            _hint(
                tr(
                    "볼트 크기는 구멍에 맞춰 자동으로 정합니다. 구멍을 직접 고르려면 '구멍 고르기'를 "
                    "켜고 두 부품의 구멍을 Ctrl+클릭으로 하나씩 고르세요."
                )
            )
        )
        form = QFormLayout()
        self.size = QComboBox()
        for name in bolt_sizes():
            self.size.addItem(name, name)
        self.grade = QComboBox()
        for name in bolt_grades():
            self.grade.addItem(name, name)
        self.grade.setCurrentIndex(self.grade.findData("8.8"))
        self.preload = UnitSpinBox()
        self.preload.setRange(0, 1e7)
        self.preload.setDecimals(0)
        self.preload.set_unit("N")
        self.auto = QCheckBox(tr("권장 체결력 자동"))
        self.auto.setChecked(True)
        for w in (self.size, self.grade):
            w.currentIndexChanged.connect(self._update_preload)
        self.auto.toggled.connect(self._update_preload)
        form.addRow(tr("크기"), with_help(self.size, "bolt.size"))
        form.addRow(tr("강도 등급"), with_help(self.grade, "bolt.grade"))
        form.addRow(tr("체결력"), with_help(_row(self.preload, self.auto), "bolt.preload"))
        layout.addLayout(form)
        self.pick_btn = QPushButton(tr("구멍 고르기"))
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip(topic("bolt.pick").short)
        self.pick_btn.toggled.connect(self._picking)
        self.add_btn = QPushButton(tr("선택한 두 구멍을 볼트로 연결"))
        self.add_btn.clicked.connect(self.add_bolt)
        layout.addWidget(with_help(self.pick_btn, "bolt.pick"))
        layout.addWidget(self.add_btn)
        self.list = QListWidget()
        FaceHighlighter(
            self.app,
            self.list,
            lambda row: [self.app.project.bolts[row].hole_a, self.app.project.bolts[row].hole_b],
        )
        layout.addWidget(self.list)
        self.remove_btn = QPushButton(tr("선택한 볼트 삭제"))
        self.remove_btn.clicked.connect(self.remove_bolt)
        layout.addWidget(self.remove_btn)
        self._update_preload()

    def _picking(self, on: bool) -> None:
        """Bolt holes are faces: while this is on, clicks in the 3D view pick faces instead
        of whole parts (step 1 otherwise works with parts)."""
        self.app.viewer.pick_mode = "face" if on else "part"
        self.update_selection([])
        if on:
            self.app.statusBar().showMessage(
                tr("볼트를 넣을 두 구멍을 Ctrl+클릭으로 고르세요."), 8000
            )

    def stop_picking(self) -> None:
        if self.pick_btn.isChecked():
            self.pick_btn.setChecked(False)

    def _force(self):
        project = self.app.project
        return quantity(system_of(project) if project is not None else "SI", "force")

    def _update_preload(self) -> None:
        self.preload.setEnabled(not self.auto.isChecked())
        force = self._force()
        if self.preload.unit() != force.unit:  # another project, or its units were changed
            typed = convert(self.preload.value(), self.preload.unit(), force.unit)
            self.preload.set_unit(force.unit)
            self.preload.setValue(typed)
        if self.auto.isChecked():
            self.preload.setValue(
                force.show(recommended_preload(self.size.currentData(), self.grade.currentData()))
            )

    def _preload(self) -> float:
        """Newtons: the recommended value exactly, or what was typed."""
        if self.auto.isChecked():
            return recommended_preload(self.size.currentData(), self.grade.currentData())
        return self._force().parse(self.preload.value())

    def hole_pair(self, refs: list[FaceRef]):
        if len(refs) != 2 or refs[0].part_id == refs[1].part_id:
            return None
        try:
            return [hole_axis(self.app.project, r) for r in refs]
        except ConstraintError:
            return None

    def _bolt(self, a: FaceRef, b: FaceRef, size: str, preload: float) -> Bolt:
        bolts = self.app.project.bolts
        return Bolt(a, b, size, self.grade.currentData(), preload, tr("볼트 {n}", n=len(bolts) + 1))

    def add_bolt(self) -> None:
        refs = self.app.viewer.selection
        if self.hole_pair(refs) is None:
            self.app.warn(
                tr(
                    "서로 다른 두 부품의 구멍(원통면)을 하나씩, 모두 두 개 골라 주세요. "
                    "Ctrl을 누른 채 클릭하면 여러 면을 고를 수 있습니다."
                )
            )
            return
        self.app.project.bolts.append(
            self._bolt(refs[0], refs[1], self.size.currentData(), self._preload())
        )
        self.app.viewer.set_selection([])
        self.stop_picking()
        self.panel.changed.emit()
        self.refresh()

    def add_aligned(self) -> None:
        """A bolt (sized to the hole) through every pair of holes that line up."""
        pairs = aligned_holes(active_project(self.app.project))
        if not pairs:
            self.app.warn(
                tr(
                    "서로 다른 부품에서 같은 축으로 이어지는 구멍을 찾지 못했습니다. 3D 화면에서 "
                    "부품을 끌어 구멍끼리 가까이 대면 축이 맞춰집니다."
                )
            )
            return
        for pair in pairs:
            size = suggest_size(pair.diameter)
            preload = (
                recommended_preload(size, self.grade.currentData())
                if self.auto.isChecked()
                else self._preload()
            )
            self.app.project.bolts.append(self._bolt(pair.hole_a, pair.hole_b, size, preload))
        self.panel.changed.emit()
        self.refresh()
        self.app.statusBar().showMessage(tr("볼트 {n}개를 넣었습니다.", n=len(pairs)))

    def remove_bolt(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            del self.app.project.bolts[row]
            self.panel.changed.emit()
            self.refresh()

    def refresh(self) -> None:
        project = self.app.project
        self._update_preload()
        self.list.clear()
        bolts = project.bolts if project else []
        for b in bolts:
            self.list.addItem(
                tr(
                    "{name}: {size} {grade}, 체결력 {preload} — {faces}",
                    name=b.name,
                    size=b.size,
                    grade=b.grade,
                    preload=fmt(system_of(project), "force", b.preload, ",.0f"),
                    faces=self.panel.describe_faces([b.hole_a, b.hole_b]),
                )
            )
        _fit_list(self.list, 5)
        self.remove_btn.setVisible(bool(bolts))
        self.set_status(tr("{n}개", n=len(bolts)) if bolts else tr("없음"))

    def update_selection(self, refs: list[FaceRef]) -> None:
        holes = self.hole_pair(refs)
        self.add_btn.setEnabled(holes is not None)
        if holes is not None:
            # suggest the bolt that fits the smaller hole
            name = suggest_size(min(d for _, _, d in holes))
            self.size.setCurrentIndex(self.size.findData(name))


FIX_SIDES = (
    ("bottom", N_("아래쪽을 바닥에 고정")),
    ("-x", N_("왼쪽(−X)을 벽에 고정")),
    ("+x", N_("오른쪽(+X)을 벽에 고정")),
    ("-y", N_("앞쪽(−Y)을 벽에 고정")),
    ("+y", N_("뒤쪽(+Y)을 벽에 고정")),
    ("holes", N_("구멍을 볼트로 고정")),
    ("floor", N_("바닥에 닿은 부품을 모두 바닥에 고정")),
)


class PartBox(Section):
    """What can be done with the chosen part: hold it still, copy it, say what it weighs and
    whether it is part of the structure or just something put on it."""

    def __init__(self, panel: OpenStep) -> None:
        super().__init__(tr("선택한 부품"), "part.selected", opened=True)
        self.panel = panel
        self.app = panel.app
        self.part_id: int | None = None
        box = self.content
        self.role = QComboBox()
        self.role.addItem(tr("튼튼한지 계산할 부품"), False)
        self.role.addItem(tr("무게만 주는 물건 (사람·짐)"), True)
        self.role.activated.connect(self._role_chosen)
        box.addWidget(with_help(self.role, "part.role"))
        self.own_mass = QCheckBox(tr("무게 직접 입력"))
        self.own_mass.toggled.connect(self._mass_edited)
        self.mass = UnitSpinBox()
        self.mass.setRange(0.0, 1e7)
        self.mass.setDecimals(2)
        self.mass.editingFinished.connect(self._mass_edited)
        box.addWidget(_row(self.own_mass, with_help(self.mass, "part.mass")))
        self.fix = QPushButton(tr("고정하기"))
        menu = QMenu(self.fix)
        for where, label in FIX_SIDES:
            menu.addAction(tr(label), lambda w=where: self.app.fix_part(self.part_id, w))
        menu.addSeparator()
        self.release = menu.addAction(
            tr("이 부품의 고정 풀기"), lambda: self.app.unfix_part(self.part_id)
        )
        self.fix.setMenu(menu)
        self.fix_row = with_help(self.fix, "part.fix")
        box.addWidget(self.fix_row)

    def show_part(self, part) -> None:
        self.setVisible(part is not None)
        self.part_id = part.id if part is not None else None
        if part is None:
            return
        project = self.app.project
        fixed = any(r.part_id == part.id for f in project.fixtures for r in f.faces)
        words = [tr_data(part.name)]
        if fixed:
            words.append(tr("고정됨"))
        self.set_status(" · ".join(words))
        mass = quantity(system_of(project), "mass")
        for w in (self.role, self.own_mass, self.mass):
            w.blockSignals(True)
        self.role.setCurrentIndex(int(part.weight_only))
        self.own_mass.setChecked(part.mass is not None)
        # a thing without a material has no other weight than the one typed in
        self.own_mass.setEnabled(not (part.weight_only and part.material_id is None))
        self.mass.setSuffix(f" {mass.unit}")
        self.mass.show_exact(part_mass(project, part) or 0.0, mass)
        self.mass.setEnabled(part.mass is not None or part.weight_only)
        for w in (self.role, self.own_mass, self.mass):
            w.blockSignals(False)
        self.fix_row.setVisible(not part.weight_only)
        self.release.setEnabled(fixed)

    def _role_chosen(self) -> None:
        self.app.set_part_role(self.part_id, bool(self.role.currentData()))

    def _mass_edited(self) -> None:
        project = self.app.project
        if project is None or self.part_id is None:
            return
        part = project.part(self.part_id)
        q = quantity(system_of(project), "mass")
        only = part.weight_only and part.material_id is None
        typed = self.mass.exact(q) if self.own_mass.isChecked() or only else None
        if typed is not None and part.mass is None and typed == (part_mass(project, part) or 0.0):
            if not self.own_mass.isChecked():
                return  # nothing was changed
        self.app.set_part_mass(self.part_id, typed if typed else None)


class OpenStep(StepPanel):
    def __init__(self, app: MainWindow) -> None:
        super().__init__(app, tr("1. 모델·조립"), "step.open")
        self.open_btn = QPushButton(tr("파일 열기…"))
        self.open_btn.clicked.connect(app.open_file)
        self.open_row = self.add(with_help(self.open_btn, "step.open"))
        self.add_part_btn = QPushButton(tr("부품 추가…"))
        self.add_part_btn.clicked.connect(app.add_part_file)
        self.add_part_box = with_help(self.add_part_btn, "assembly.add")
        self.shape_btn = QPushButton(tr("기본 도형…"))
        self.shape_btn.clicked.connect(self._add_shape)
        self.add(_row(self.add_part_box, with_help(self.shape_btn, "assembly.shape")))

        self.shelf_box = Section(tr("물건 꺼내기"), "assembly.shelf", opened=True)
        self.shelf = ItemShelf()
        self.shelf.chosen.connect(lambda item_id: app.add_item(item_id))
        self.shelf_box.content.addWidget(self.shelf)
        self.add(self.shelf_box)

        # before a model is open: which files work, and nothing else to wade through
        self.start_box = QWidget()
        start = QVBoxLayout(self.start_box)
        start.setContentsMargins(0, 6, 0, 0)
        start.addWidget(
            _hint(
                tr(
                    "CAD 파일은 이 창에 끌어다 놓아도 열립니다. 어떻게 하는지 먼저 보려면 "
                    "오른쪽의 예제를 눌러 보세요."
                )
            )
        )
        for text, key in (
            (tr("SolidWorks·Inventor·CATIA 파일은?"), "file.export_step"),
            (tr("STL·FBX 등 메시 파일은?"), "file.mesh_formats"),
        ):
            link = QPushButton(text)
            link.setFlat(True)
            link.setCursor(Qt.CursorShape.PointingHandCursor)
            link.clicked.connect(lambda _=False, k=key: HelpDialog(k, self.window()).exec())
            start.addWidget(link)
        self.add(self.start_box)

        self.parts_title = with_help(_section(tr("부품")), "view.parts")
        self.add(self.parts_title)
        self.parts = QListWidget()
        self.parts.itemChanged.connect(self._toggled)
        self.parts.currentRowChanged.connect(self._part_row)
        self.parts.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.parts.customContextMenuRequested.connect(self._parts_menu)
        self.add(self.parts)
        self.part_box = self.add(PartBox(self))

        self._build_connection_box()
        self.bolt_box = self.add(BoltBox(self))
        self._build_assembly_box()
        self._build_floor_box()
        self._build_wall_box()
        self.layout_.addStretch(1)
        self._was_multi = False

    def guide(self) -> tuple[str, str]:
        project = self.app.project
        if project is None:
            return "todo", tr(
                "아래 '물건 꺼내기'에서 자재를 골라 조립을 시작하거나, CAD 파일을 여세요."
            )
        parts = project.visible_parts()
        if not parts:
            return "warn", tr("모든 부품이 꺼져 있습니다. 목록에서 해석할 부품을 체크하세요.")
        if len(parts) > 1:
            joined = {ref.part_id for c in project.connections for ref in [*c.faces_a, *c.faces_b]}
            joined |= {ref.part_id for b in project.bolts for ref in (b.hole_a, b.hole_b)}
            joined |= {ref.part_id for ref, _ in support_faces(project)}
            loose = [p for p in parts if p.id not in joined]
            if loose:
                return "warn", tr(
                    "'{name}'이(가) 다른 부품이나 바닥에 닿아 있지 않습니다. 3D 화면에서 끌어 "
                    "붙이세요. (따로 고정할 부품이면 그대로 두세요)",
                    name=tr_data(loose[0].name),
                )
            if not project.connections and not project.bolts:
                return "todo", tr(
                    "부품이 아직 서로 떨어져 있습니다. 3D 화면에서 끌어 붙이거나 다른 부품 위에 "
                    "올려놓으세요."
                )
            return "done", tr(
                "닿은 곳을 찾아 연결했습니다. '부품 사이 연결'이 실제와 같은지 확인하고 '바로 "
                "시뮬레이션'을 누르세요. 힘을 직접 주려면 다음 단계로 가세요."
            )
        if parts[0].material_id is not None:
            return "done", tr(
                "위에 물건을 올리거나 고정한 뒤 '바로 시뮬레이션'을 누르세요. 힘을 직접 주려면 "
                "다음 단계로 가세요."
            )
        return "done", tr("모델이 준비됐습니다. 다음 단계에서 재료를 고르세요.")

    def _build_connection_box(self) -> None:
        self.conn_box = Section(tr("부품 사이 연결"), "connection.bonded", opened=True)
        conn = self.conn_box.content
        self.connections = QListWidget()
        FaceHighlighter(
            self.app,
            self.connections,
            lambda row: (
                self.app.project.connections[row].faces_a
                + self.app.project.connections[row].faces_b
            ),
        )
        conn.addWidget(self.connections)
        self.connection_hint = _hint(
            tr("목록에서 연결을 고르고, 붙어 있는지(용접·접착) 얹혀만 있는지 정하세요.")
        )
        conn.addWidget(self.connection_hint)
        self.conn_kind = QComboBox()
        for kind, label in CONNECTION_LABELS.items():
            self.conn_kind.addItem(tr(label), kind)
        self.conn_kind.activated.connect(self._kind_chosen)
        self.connections.currentRowChanged.connect(self._connection_selected)
        self.conn_kind_box = with_help(self.conn_kind, "connection.contact")
        conn.addWidget(self.conn_kind_box)
        self.friction = UnitSpinBox()
        self.friction.setRange(0.0, 2.0)
        self.friction.setSingleStep(0.05)
        self.friction.setDecimals(2)
        self.friction.setToolTip(topic("connection.friction").short)
        self.friction.valueChanged.connect(self._friction_changed)
        self.friction_row = QWidget()
        row = QHBoxLayout(self.friction_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel(tr("마찰계수 μ")))
        row.addWidget(with_help(self.friction, "connection.friction"), 1)
        conn.addWidget(self.friction_row)
        detect = QPushButton(tr("맞닿은 면 다시 찾기"))
        detect.clicked.connect(lambda: self.app.detect_connections())
        self.connection_remove = QPushButton(tr("연결 삭제"))
        self.connection_remove.clicked.connect(self._remove_connection)
        conn.addWidget(_row(detect, self.connection_remove))
        self.add(self.conn_box)

    # --- assembly ----------------------------------------------------------------------

    def _build_assembly_box(self) -> None:
        self.assembly_box = Section(tr("부품 위치 맞추기"), "assembly.snap")
        layout = self.assembly_box.content
        layout.addWidget(
            _hint(
                tr(
                    "3D 화면에서 부품을 끌면 바닥과 나란히 움직이고(Shift: 위아래로), 다른 부품 "
                    "가까이 가면 맞춰 붙습니다. 부품을 클릭하면 나오는 화살표로 한 방향씩, "
                    "고리로 돌릴 수 있습니다."
                )
            )
        )
        self.snap = QCheckBox(tr("스냅 (면·구멍·바닥·벽에 맞춰 붙기)"))
        self.snap.setChecked(True)
        self.snap.toggled.connect(lambda on: setattr(self.app.viewer, "snapping", on))
        self.no_overlap = QCheckBox(tr("부품끼리 겹치지 않게"))
        self.no_overlap.setChecked(True)
        self.no_overlap.toggled.connect(lambda on: setattr(self.app.viewer, "collisions", on))
        self.landing = QCheckBox(tr("다른 부품 위로 끌면 그 위에 올려놓기"))
        self.landing.setChecked(True)
        self.landing.toggled.connect(lambda on: setattr(self.app.viewer, "landing", on))
        layout.addWidget(with_help(self.landing, "assembly.landing"))
        layout.addWidget(with_help(self.snap, "assembly.snap"))
        layout.addWidget(with_help(self.no_overlap, "assembly.no_overlap"))
        self.drop_btn = QPushButton(tr("아래로 내려놓기"))
        self.drop_btn.clicked.connect(self._drop)
        layout.addWidget(with_help(self.drop_btn, "assembly.drop"))
        self.move_spins = []
        move_row = []
        for axis in "XYZ":
            spin = UnitSpinBox()
            spin.setRange(-99_999, 99_999)
            spin.setDecimals(1)
            spin.setToolTip(tr("{axis} 방향으로 옮길 거리", axis=axis))
            self.move_spins.append(spin)
            move_row += [QLabel(axis), spin]
        layout.addWidget(with_help(_row(*move_row), "assembly.move"))
        move = QPushButton(tr("옮기기"))
        move.clicked.connect(self._move)
        reset = QPushButton(tr("처음 위치"))
        reset.clicked.connect(self._reset_placement)
        layout.addWidget(_row(move, reset))
        turns = []
        for i, axis in enumerate("XYZ"):
            b = QPushButton(tr("{axis}축 90°", axis=axis))
            b.clicked.connect(lambda _=False, a=i: self._turn(a))
            turns.append(b)
        layout.addWidget(with_help(_row(*turns), "assembly.turn"))
        self.target_label = _hint("")
        layout.addWidget(self.target_label)
        self.add(self.assembly_box)

    def _build_floor_box(self) -> None:
        self.floor_box = Section(tr("바닥"), "assembly.floor")
        form = QFormLayout()
        self.floor_box.content.addLayout(form)
        self.floor_on = QCheckBox(tr("바닥 위에 놓기 (닿은 곳을 바닥이 받침)"))
        self.floor_on.toggled.connect(self._floor_toggled)
        form.addRow(self.floor_on)
        self.floor_height = UnitSpinBox()
        self.floor_height.setRange(-99_999, 99_999)
        self.floor_height.setDecimals(2)
        self.floor_height.editingFinished.connect(self._floor_changed)
        form.addRow(tr("높이 (Z)"), self.floor_height)
        lowest = QPushButton(tr("가장 낮은 점에 맞추기"))
        lowest.clicked.connect(self._floor_to_lowest)
        form.addRow(lowest)
        self.floor_friction = UnitSpinBox()
        self.floor_friction.setRange(0.0, 2.0)
        self.floor_friction.setSingleStep(0.05)
        self.floor_friction.setDecimals(2)
        self.floor_friction.editingFinished.connect(self._floor_changed)
        form.addRow(tr("마찰계수 μ"), with_help(self.floor_friction, "assembly.floor_friction"))
        self.add(self.floor_box)

    def _build_wall_box(self) -> None:
        self.wall_box = Section(tr("벽"), "assembly.wall")
        layout = self.wall_box.content
        layout.addWidget(
            _hint(
                tr(
                    "부품 바로 옆에 벽을 세웁니다. '기댐'은 누르면 받치고 떨어지면 놓아 주며, "
                    "'붙임'은 볼트·앵커로 벽에 고정한 것처럼 닿은 면을 붙잡습니다."
                )
            )
        )
        self.wall_side = QComboBox()
        for label, axis, side in WALL_SIDES:
            self.wall_side.addItem(tr(label), (axis, side))
        add = QPushButton(tr("벽 세우기"))
        add.clicked.connect(self._add_wall)
        layout.addWidget(_row(self.wall_side, add))
        self.walls = QListWidget()
        self.walls.currentRowChanged.connect(self._wall_selected)
        layout.addWidget(self.walls)
        self.wall_form = QWidget()  # only with a wall to set up
        form = QFormLayout(self.wall_form)
        form.setContentsMargins(0, 0, 0, 0)
        self.wall_mode = QComboBox()
        self.wall_mode.addItem(tr("기댐 (누르면 받침, 떨어지면 놓음)"), False)
        self.wall_mode.addItem(tr("붙임 (볼트·앵커로 고정)"), True)
        self.wall_mode.activated.connect(self._wall_edited)
        form.addRow(tr("부착"), with_help(self.wall_mode, "assembly.wall_mode"))
        self.wall_position = UnitSpinBox()
        self.wall_position.setRange(-99_999, 99_999)
        self.wall_position.setDecimals(2)
        self.wall_position.editingFinished.connect(self._wall_edited)
        form.addRow(tr("위치"), self.wall_position)
        self.wall_friction = UnitSpinBox()
        self.wall_friction.setRange(0.0, 2.0)
        self.wall_friction.setSingleStep(0.05)
        self.wall_friction.setDecimals(2)
        self.wall_friction.editingFinished.connect(self._wall_edited)
        form.addRow(tr("마찰계수 μ"), self.wall_friction)
        remove = QPushButton(tr("선택한 벽 삭제"))
        remove.clicked.connect(self._remove_wall)
        form.addRow(remove)
        layout.addWidget(self.wall_form)
        self.add(self.wall_box)

    def _add_wall(self) -> None:
        project = self.app.project
        if project is None:
            return
        axis, side = self.wall_side.currentData()
        project.walls.append(default_wall(project, axis, side))
        self.app.floor_changed()
        self.walls.setCurrentRow(len(project.walls) - 1)

    def _wall_selected(self) -> None:
        row = self.walls.currentRow()
        project = self.app.project
        wall = project.walls[row] if project is not None and 0 <= row < len(project.walls) else None
        for w in (self.wall_mode, self.wall_position, self.wall_friction):
            w.setEnabled(wall is not None)
            w.blockSignals(True)
        if wall is not None:
            length = quantity(system_of(project), "length")
            self.wall_mode.setCurrentIndex(self.wall_mode.findData(wall.attached))
            self.wall_position.setSuffix(f" {length.unit}")
            self.wall_position.show_exact(wall.position, length)
            self.wall_friction.setValue(wall.friction)
            self.wall_friction.setEnabled(not wall.attached)
        for w in (self.wall_mode, self.wall_position, self.wall_friction):
            w.blockSignals(False)

    def _wall_edited(self) -> None:
        project = self.app.project
        row = self.walls.currentRow()
        if project is None or not 0 <= row < len(project.walls):
            return
        wall = project.walls[row]
        length = quantity(system_of(project), "length")
        new = Wall(
            wall.axis,
            self.wall_position.exact(length),
            wall.side,
            bool(self.wall_mode.currentData()),
            float(self.wall_friction.value()),
        )
        if new == wall:
            return
        project.walls[row] = new
        self.app.floor_changed()
        self.walls.setCurrentRow(row)

    def _remove_wall(self) -> None:
        project = self.app.project
        row = self.walls.currentRow()
        if project is None or not 0 <= row < len(project.walls):
            return
        del project.walls[row]
        self.app.floor_changed()

    def _add_shape(self) -> None:
        from kstruct.ui.primitive_dialog import PrimitiveDialog

        dialog = PrimitiveDialog(self.app, self.window())
        if dialog.exec():
            self.app.add_primitive(*dialog.values())

    def _part_row(self, row: int) -> None:
        """A part chosen in the list is the part the assembly tools move (shown in 3D)."""
        project = self.app.project
        if project is None or not 0 <= row < len(project.parts):
            return
        if self.app.viewer.pick_mode == "part":
            self.app.viewer.select_parts([project.parts[row].id])
        self.update_parts(self.app.viewer.selected_parts)

    def update_parts(self, ids: list[int]) -> None:
        """Parts picked in the 3D view: the first is the one the tools move."""
        project = self.app.project
        if project is not None and ids:
            row = next((i for i, p in enumerate(project.parts) if p.id == ids[0]), -1)
            if row >= 0 and row != self.parts.currentRow():
                self.parts.blockSignals(True)
                self.parts.setCurrentRow(row)
                self.parts.blockSignals(False)
        part = self._target_part()
        self.part_box.show_part(part)
        self.target_label.setText(
            tr("움직일 부품: {name}", name=tr_data(part.name)) if part is not None else ""
        )

    def _target_part(self):
        """The part to move: the part picked in 3D, else the part chosen in the list."""
        project = self.app.project
        if project is None:
            return None
        picked = self.app.viewer.selected_parts
        if picked:
            return project.part(picked[0])
        refs = self.app.viewer.selection
        if refs:
            return project.part(refs[0].part_id)
        item = self.parts.currentItem()
        return project.part(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None

    def _need_part(self):
        part = self._target_part()
        if part is None:
            self.app.warn(tr("움직일 부품을 목록에서 고르거나 3D 화면에서 그 부품을 클릭하세요."))
        return part

    def _move(self) -> None:
        part = self._need_part()
        if part is None:
            return
        length = quantity(system_of(self.app.project), "length")
        d = [length.parse(s.value()) for s in self.move_spins]
        if not any(d):
            self.app.warn(tr("옮길 거리를 X·Y·Z 중 하나 이상 입력하세요."))
            return
        if self.no_overlap.isChecked():
            from kstruct.geometry.collide import body, limit
            from kstruct.geometry.snap import support_planes

            project = self.app.project
            moving = body(part.shape)
            others = [body(p.shape) for p in project.parts if p.id != part.id and p.visible]
            gap = 1e-6 * max(1.0, float(np.max(moving.hi - moving.lo)))
            wanted = np.array(d, dtype=float)
            d = limit(moving, others, np.zeros(3), wanted, gap, support_planes(project))
            if np.linalg.norm(d - wanted) > 10 * gap:
                self.app.statusBar().showMessage(
                    tr("다른 부품이나 바닥·벽에 닿아 그 앞까지만 옮겼습니다 (서로 겹칠 수 없음)."),
                    8000,
                )
            if not np.any(np.abs(d) > gap):
                return
        self.app.move_part(part.id, translation(d))

    def turn_part(self, axis: int = 2) -> None:
        """A quarter turn of the part the tools move."""
        self._turn(axis)

    def drop_part(self) -> None:
        self._drop()

    def _turn(self, axis: int) -> None:
        part = self._need_part()
        if part is None:
            return
        lo, hi = bounds([part.shape])
        direction = np.eye(3)[axis]
        turn = rotation(direction, np.pi / 2, 0.5 * (lo + hi))
        if self.no_overlap.isChecked():
            from kstruct.geometry.collide import overlapping

            before = part.placement
            move_part(part, turn)
            hit = overlapping(self.app.project, part.id)
            set_placement(part, before)
            if hit:
                names = ", ".join(tr_data(self.app.project.part(i).name) for i in hit)
                self.app.warn(
                    tr(
                        "돌리면 다른 부품과 겹칩니다: {names}. 부품을 먼저 떨어뜨려 놓고 돌리세요.",
                        names=names,
                    )
                )
                return
        self.app.move_part(part.id, turn)

    def _reset_placement(self) -> None:
        part = self._need_part()
        if part is None:
            return
        self.app.move_part(part.id, np.linalg.inv(matrix(part.placement)))

    def _drop(self) -> None:
        part = self._need_part()
        if part is None:
            return
        distance = drop_distance(self.app.project, part.id)
        if distance is None:
            self.app.warn(
                tr(
                    "이 부품 아래에는 받쳐 줄 부품이나 바닥이 없습니다. 바닥을 켜거나 부품을 옮기세요."
                )
            )
            return
        if distance <= 0:
            self.app.statusBar().showMessage(tr("이미 아래 부품이나 바닥에 닿아 있습니다."))
            return
        self.app.move_part(part.id, translation([0.0, 0.0, -distance]))

    def _floor_toggled(self, on: bool) -> None:
        project = self.app.project
        if project is None or on == (project.floor is not None):
            return
        project.floor = default_floor(project) if on else None
        self.app.floor_changed()

    def _floor_changed(self) -> None:
        project = self.app.project
        if project is None or project.floor is None:
            return
        length = quantity(system_of(project), "length")
        height = self.floor_height.exact(length)
        friction = float(self.floor_friction.value())
        if (height, friction) == (project.floor.height, project.floor.friction):
            return
        project.floor = Floor(height, friction)
        self.app.floor_changed()

    def _floor_to_lowest(self) -> None:
        project = self.app.project
        if project is None:
            return
        friction = project.floor.friction if project.floor is not None else Floor().friction
        project.floor = Floor(lowest_point(project), friction)
        self.app.floor_changed()

    # --- refresh -----------------------------------------------------------------------

    def refresh(self) -> None:
        project = self.app.project
        self.parts.blockSignals(True)
        current = self.parts.currentRow()
        self.parts.clear()
        for part in project.parts if project else []:
            item = QListWidgetItem(self._part_line(project, part))
            item.setData(Qt.ItemDataRole.UserRole, part.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if part.visible else Qt.CheckState.Unchecked)
            self.parts.addItem(item)
        if project and project.parts:
            self.parts.setCurrentRow(min(max(current, 0), len(project.parts) - 1))
        self.parts.blockSignals(False)
        opened = project is not None
        self.start_box.setVisible(not opened)
        self.parts_title.setVisible(opened)
        _fit_list(self.parts, 8)
        self.open_row.setVisible(not opened)  # the tool bar opens other files
        self.add_part_btn.setEnabled(opened)
        self.add_part_box.setVisible(opened)
        self.assembly_box.setVisible(opened)
        self.floor_box.setVisible(project is not None)
        self.wall_box.setVisible(project is not None)
        wall_row = self.walls.currentRow()
        self.walls.blockSignals(True)
        self.walls.clear()
        for i in range(len(project.walls) if project else 0):
            self.walls.addItem(describe_wall(project, i))
        self.walls.blockSignals(False)
        if project and project.walls:
            self.walls.setCurrentRow(min(max(wall_row, 0), len(project.walls) - 1))
        _fit_list(self.walls, 4)
        self.wall_form.setVisible(bool(project and project.walls))
        self.wall_box.set_status(
            tr("{n}개", n=len(project.walls)) if project and project.walls else tr("없음")
        )
        self._wall_selected()
        if project is not None:
            length = quantity(system_of(project), "length")
            for spin in (*self.move_spins, self.floor_height):
                spin.setSuffix(f" {length.unit}")
            floor = project.floor
            for w in (self.floor_on, self.floor_height, self.floor_friction):
                w.blockSignals(True)
            self.floor_on.setChecked(floor is not None)
            self.floor_height.setEnabled(floor is not None)
            self.floor_friction.setEnabled(floor is not None)
            if floor is not None:
                self.floor_height.show_exact(floor.height, length)
                self.floor_friction.setValue(floor.friction)
            for w in (self.floor_on, self.floor_height, self.floor_friction):
                w.blockSignals(False)
            self.floor_box.set_status(
                tr("켜짐 · 높이 {z}", z=fmt(system_of(project), "length", floor.height, ".4g"))
                if floor is not None
                else tr("없음")
            )
        multi = bool(project and len(project.parts) > 1)
        self.conn_box.setVisible(multi)
        self.bolt_box.setVisible(multi)
        if multi and not self._was_multi:  # an assembly: placing the parts comes first
            self.assembly_box.set_open(True)
        self._was_multi = multi
        row = self.connections.currentRow()
        self.connections.blockSignals(True)
        self.connections.clear()
        for c in project.connections if project else []:
            self.connections.addItem(describe_connection(project, c))
        if project and project.connections:
            self.connections.setCurrentRow(min(max(row, 0), len(project.connections) - 1))
        self.connections.blockSignals(False)
        _fit_list(self.connections, 5)
        self._show_connection_status()
        self._connection_selected()
        self.bolt_box.refresh()
        self.update_selection(self.app.viewer.selection if project else [])

    @staticmethod
    def _part_line(project: Project, part) -> str:
        """One line of the part list: its name and what it weighs."""
        kg = part_mass(project, part)
        name = tr_data(part.name)
        if kg is None:
            return tr("{name}  (재료를 고르세요)", name=name)
        mass = fmt(system_of(project), "mass", kg, ".3g")
        if part.weight_only:
            return tr("{name}  ({mass}, 올려놓은 물건)", name=name, mass=mass)
        return f"{name}  ({mass})"

    def update_selection(self, refs: list[FaceRef]) -> None:
        self.update_parts(self.app.viewer.selected_parts)
        self.bolt_box.update_selection(refs)

    def _show_connection_status(self) -> None:
        connections = self.app.project.connections if self.app.project else []
        resting = sum(c.kind == ConnectionKind.CONTACT for c in connections)
        bonded = len(connections) - resting
        words = []
        if bonded:
            words.append(tr("접합 {n}", n=bonded))
        if resting:
            words.append(tr("얹힘 {n}", n=resting))
        self.conn_box.set_status(" · ".join(words) if words else tr("없음"))
        self.connection_hint.setText(
            tr("목록에서 연결을 고르고, 붙어 있는지(용접·접착) 얹혀만 있는지 정하세요.")
            if connections
            else tr("맞닿은 면이 없습니다. 부품을 끌어 서로 붙이면 자동으로 연결됩니다.")
        )
        self.conn_kind_box.setVisible(bool(connections))
        self.connection_remove.setEnabled(bool(connections))

    def _connection_selected(self) -> None:
        row = self.connections.currentRow()
        self.conn_kind.setEnabled(row >= 0)
        c = self.app.project.connections[row] if row >= 0 else None
        if c is not None:
            self.conn_kind.setCurrentIndex(self.conn_kind.findData(c.kind))
            self.friction.blockSignals(True)
            self.friction.setValue(c.friction)
            self.friction.blockSignals(False)
        self.friction_row.setVisible(c is not None and c.kind == ConnectionKind.CONTACT)

    def _kind_chosen(self) -> None:
        row = self.connections.currentRow()
        if row < 0:
            return
        connection = self.app.project.connections[row]
        connection.kind = self.conn_kind.currentData()
        if connection.kind == ConnectionKind.CONTACT:
            if connection.friction == 0:
                connection.friction = DEFAULT_FRICTION  # resting parts hold by friction
            if self.app.ensure_gravity():
                self.app.statusBar().showMessage(
                    tr(
                        "얹힌 부품은 무게로 눌려 붙어 있으므로 모든 하중 케이스에 자중(중력 −Z)을 "
                        "넣었습니다."
                    ),
                    10000,
                )
        self.changed.emit()
        self.refresh()

    def _friction_changed(self, value: float) -> None:
        row = self.connections.currentRow()
        if row < 0:
            return
        self.app.project.connections[row].friction = float(value)
        self.changed.emit()
        self.connections.item(row).setText(
            describe_connection(self.app.project, self.app.project.connections[row])
        )

    def _toggled(self, item: QListWidgetItem) -> None:
        part = self.app.project.part(item.data(Qt.ItemDataRole.UserRole))
        part.visible = item.checkState() == Qt.CheckState.Checked
        self.app.viewer.set_part_visible(part.id, part.visible)
        self.app.invalidate_mesh()

    def _remove_connection(self) -> None:
        row = self.connections.currentRow()
        if row >= 0:
            del self.app.project.connections[row]
            self.app.invalidate_mesh()
            self.refresh()

    def delete_selected(self) -> None:
        """The Del key: an entry of the list that has the keyboard focus. Otherwise the
        part picked in the 3D view (which asks first)."""
        if self.bolt_box.list.hasFocus():
            self.bolt_box.remove_bolt()
        elif self.connections.hasFocus():
            self._remove_connection()
        elif self.walls.hasFocus():
            self._remove_wall()
        elif self.parts.hasFocus() and self.parts.currentItem() is not None:
            self.app.remove_part(self.parts.currentItem().data(Qt.ItemDataRole.UserRole))
        elif len(self.app.viewer.selected_parts) == 1:
            self.app.remove_part(self.app.viewer.selected_parts[0])
        else:
            self.app.statusBar().showMessage(
                tr("지울 항목을 목록에서 고르거나 지울 부품 하나를 클릭한 뒤 Del을 누르세요."), 8000
            )

    def _parts_menu(self, pos) -> None:
        """Right-click on the part list: the 3D view's show / hide commands (screen only;
        the check box is what takes a part out of the analysis), and removing a part."""
        item = self.parts.itemAt(pos)
        if item is None:
            return
        pid = item.data(Qt.ItemDataRole.UserRole)
        viewer = self.app.viewer
        menu = QMenu(self)
        menu.addAction(tr("이 부품만 보기"), lambda: viewer.isolate_part(pid))
        menu.addAction(tr("이 부품 숨기기 (화면에서만)"), lambda: viewer.hide_part_view(pid))
        menu.addAction(tr("반투명 (클릭이 통과)"), lambda: viewer.set_part_translucent(pid, True))
        menu.addAction(tr("모든 부품 다시 보이기"), viewer.show_all_parts)
        menu.addSeparator()
        if not self.app.project.part(pid).weight_only:
            fix = menu.addMenu(tr("고정하기"))
            for where, label in FIX_SIDES:
                fix.addAction(tr(label), lambda w=where: self.app.fix_part(pid, w))
        menu.addAction(tr("복제"), lambda: self.app.duplicate_part(pid))
        menu.addAction(tr("아래로 내려놓기"), lambda: self._drop_part(pid))
        if len(self.app.project.parts) > 1:
            menu.addAction(tr("이 부품 삭제"), lambda: self.app.remove_part(pid))
        menu.exec(self.parts.viewport().mapToGlobal(pos))

    def _drop_part(self, pid: int) -> None:
        self.app.viewer.set_selection([])
        row = next(
            i
            for i in range(self.parts.count())
            if self.parts.item(i).data(Qt.ItemDataRole.UserRole) == pid
        )
        self.parts.setCurrentRow(row)
        self._drop()


# --- 2. material --------------------------------------------------------------------


class MaterialStep(StepPanel):
    MATCHES = 6  # rows of search results shown at once

    def __init__(self, app: MainWindow) -> None:
        super().__init__(app, tr("2. 재료"), "step.material")
        self.parts_title = self.add(_section(tr("부품을 고르고 재료를 지정하세요")))
        self.parts = QListWidget()
        self.parts.currentRowChanged.connect(lambda _: self._show_part())
        FaceHighlighter(app, self.parts, self._part_faces)
        self.add(self.parts)

        # the quick way: an everyday name, or a click on a common material
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("이름으로 찾기: 철, 스텐, SS400, 6061, 플라스틱…"))
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._search)
        self.search.returnPressed.connect(self._take_first_match)
        self.add(with_help(self.search, "material.search"))
        self.matches = QListWidget()
        self.matches.itemClicked.connect(self._match_chosen)
        self.matches.setVisible(False)
        self.add(self.matches)
        self.common = Chips(
            [(tr_data(label), mid) for mid, label in standards.common_materials()], columns=3
        )
        self.common.chosen.connect(self._assign)
        self.add(self.common)
        self.material = QComboBox()
        self.material.setMaxVisibleItems(25)
        self.material.activated.connect(self._material_chosen)
        self.add(with_help(self.material, "material.choose"))
        self.apply_all = QPushButton(tr("모든 부품에 같은 재료 적용"))
        self.apply_all.clicked.connect(self._apply_all)
        self.add(self.apply_all)
        self.props = QLabel()
        self.props.setWordWrap(True)
        self.props.setTextFormat(Qt.TextFormat.RichText)
        self.props_box = with_help(self.props, "material.properties")
        self.add(self.props_box)

        self.mass_box = Section(tr("무게"), "part.mass")
        self.use_mass = QCheckBox(tr("무게 직접 입력"))
        self.use_mass.toggled.connect(self._mass_toggled)
        self.mass = UnitSpinBox()
        self.mass.setRange(0.0, 1e7)
        self.mass.setDecimals(2)
        self.mass.editingFinished.connect(self._mass_edited)
        self.mass_box.add(_row(self.use_mass, self.mass))
        self.add(self.mass_box)

        self.custom_box = Section(tr("목록에 없는 재료 만들기"), "material.custom")
        self.custom_add = QPushButton(tr("추가…"))
        self.custom_add.clicked.connect(lambda: self._edit_custom(new=True))
        self.custom_edit = QPushButton(tr("편집…"))
        self.custom_edit.clicked.connect(lambda: self._edit_custom(new=False))
        self.custom_remove = QPushButton(tr("삭제"))
        self.custom_remove.clicked.connect(self._remove_custom)
        self.custom_box.add(_row(self.custom_add, self.custom_edit, self.custom_remove))
        self.add(self.custom_box)

        self.standard_box = Section(tr("적용 기준·단위"), "material.standard")
        self.standard = QComboBox()
        for p in standards.packs().values():
            self.standard.addItem(tr_data(p.label), p.id)
        self.standard.currentIndexChanged.connect(self._standard_changed)
        form = QFormLayout()
        form.addRow(tr("적용 기준"), with_help(self.standard, "material.standard"))
        self.units = QComboBox()
        for key, label in UNIT_LABELS:
            self.units.addItem(tr(label), key)
        self.units.currentIndexChanged.connect(self._units_changed)
        form.addRow(tr("표시 단위"), with_help(self.units, "material.units"))
        self.standard_box.content.addLayout(form)
        self.add(self.standard_box)
        self.layout_.addStretch(1)

    def guide(self) -> tuple[str, str]:
        parts = self.app.project.structural_parts()
        missing = [p for p in parts if p.material_id is None]
        if not missing:
            return "done", tr("재료를 정했습니다. 다음 단계에서 붙잡힌 곳을 고르세요.")
        if len(parts) == 1:
            return "todo", tr("무엇으로 만들었나요? 단추를 누르거나 이름으로 찾으세요.")
        return "todo", tr(
            "재료를 정하지 않은 부품이 {n}개 있습니다. 다음은 '{name}'입니다.",
            n=len(missing),
            name=tr_data(missing[0].name),
        )

    def _part_faces(self, row: int) -> list[FaceRef]:
        part = self.app.project.parts[row]
        return [FaceRef(part.id, i) for i in range(len(faces_of(part.shape)))]

    def _search(self, text: str) -> None:
        self.matches.clear()
        pack = self._pack() if self.app.project is not None else None
        found = standards.search_materials(self.app.project, text) if pack is not None else []
        for m in found:
            item = QListWidgetItem(f"{tr_data(pack.material_name(m))} — {tr_data(m.name)}")
            item.setData(Qt.ItemDataRole.UserRole, m.id)
            self.matches.addItem(item)
        if text.strip() and not found:
            item = QListWidgetItem(
                tr("찾는 재료가 없습니다. 아래 '목록에 없는 재료 만들기'를 쓰세요.")
            )
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.matches.addItem(item)
        _fit_list(self.matches, self.MATCHES)
        self.common.setVisible(not text.strip())

    def _match_chosen(self, item: QListWidgetItem) -> None:
        mid = item.data(Qt.ItemDataRole.UserRole)
        if mid is not None:
            self.search.clear()
            self._assign(mid)

    def _take_first_match(self) -> None:
        if self.matches.count():
            self._match_chosen(self.matches.item(0))

    def _assign(self, material_id: str) -> None:
        """Give the current part a material; in an assembly go on to the next part that
        still needs one."""
        part = self._current_part()
        if part is None:
            return
        adopt_material(self.app.project, material_id)
        part.material_id = material_id
        self.changed.emit()
        self.refresh()
        parts = self.app.project.parts
        row = parts.index(part)
        for i in [*range(row + 1, len(parts)), *range(row)]:
            p = parts[i]
            if p.material_id is None and p.visible and not p.weight_only:
                self.parts.setCurrentRow(i)
                return

    def _pack(self):
        return standards.effective_pack(self.app.project)

    def _materials(self) -> dict:
        return offered_materials(self.app.project)

    def refresh(self) -> None:
        project = self.app.project
        self.standard.blockSignals(True)
        self.standard.setCurrentIndex(max(0, self.standard.findData(project.standard)))
        self.standard.blockSignals(False)
        self.units.blockSignals(True)
        self.units.setCurrentIndex(max(0, self.units.findData(project.units)))
        self.units.blockSignals(False)
        self._fill_materials()
        row = max(0, self.parts.currentRow())
        self.parts.blockSignals(True)
        self.parts.clear()
        mats = self._materials()
        for part in project.parts:
            m = mats.get(part.material_id)
            status = tr_data(self._pack().material_name(m)) if m else tr("⚠ 재료 미지정")
            if part.weight_only:
                status = tr("올려놓은 물건 (재료가 필요 없음)")
            self.parts.addItem(f"{tr_data(part.name)} — {status}")
        self.parts.blockSignals(False)
        self.parts.setCurrentRow(min(row, len(project.parts) - 1))
        several = len(project.parts) > 1
        _fit_list(self.parts, 6)
        self.parts.setVisible(several)
        self.parts_title.setVisible(several)
        self.apply_all.setVisible(several)
        self.standard_box.set_status(
            f"{tr_data(self._pack().label)} · {quantity(system_of(project), 'length').unit}"
        )
        own = sum(self._own(mid) for mid in mats)
        self.custom_box.set_status(tr("{n}개", n=own) if own else "")
        self._show_part()

    def _fill_materials(self) -> None:
        pack = self._pack()
        self.material.clear()
        self.material.addItem(tr("— 재료를 선택하세요 —"), None)
        by_cat: dict[str, list] = {}
        for m in standards.materials().values():
            by_cat.setdefault(m.category, []).append(m)
        custom = [m for m in self._materials().values() if self._own(m.id)]
        if custom:
            by_cat["custom"] = custom
        for cat, mats in by_cat.items():
            label = tr("사용자 재료") if cat == "custom" else tr_data(standards.CATEGORY_NAMES[cat])
            self.material.addItem(f"[{label}]", None)
            idx = self.material.count() - 1
            self.material.model().item(idx).setEnabled(False)
            for m in mats:
                self.material.addItem(
                    f"   {tr_data(pack.material_name(m))} — {tr_data(m.name)}", m.id
                )

    def _own(self, mid: str | None) -> bool:
        """Whether a material was defined by the user (here or in the library)."""
        return mid is not None and mid not in standards.materials()

    def _edit_custom(self, new: bool) -> None:
        project = self.app.project
        current = self._materials().get(self.material.currentData())
        if not new and (current is None or not self._own(current.id)):
            self.app.warn(tr("편집할 사용자 재료를 목록에서 먼저 고르세요."))
            return
        dialog = MaterialDialog(current, system_of(project), self.window(), new=new)
        if new and current is not None:
            dialog.name.setText(tr("{name} (수정)", name=current.name))
        if dialog.exec() != MaterialDialog.DialogCode.Accepted:
            return
        m = dialog.material()
        project.custom_materials[m.id] = m
        library = load_user_library()
        library[m.id] = m
        save_user_library(library)
        part = self._current_part()
        if part is not None:
            part.material_id = m.id
        self.changed.emit()
        self.refresh()

    def _remove_custom(self) -> None:
        project = self.app.project
        mid = self.material.currentData()
        if not self._own(mid):
            self.app.warn(tr("삭제할 사용자 재료를 목록에서 먼저 고르세요."))
            return
        project.custom_materials.pop(mid, None)
        library = load_user_library()
        library.pop(mid, None)
        save_user_library(library)
        for part in project.parts:
            if part.material_id == mid:
                part.material_id = None
        self.changed.emit()
        self.refresh()

    def _current_part(self):
        row = self.parts.currentRow()
        return self.app.project.parts[row] if row >= 0 else None

    def _show_mass(self, part) -> None:
        """The part's mass: entered by hand, or density x volume shown greyed out."""
        mass_unit = quantity(system_of(self.app.project), "mass")
        m = self._materials().get(part.material_id)
        for w in (self.use_mass, self.mass):
            w.blockSignals(True)
        self.mass.setSuffix(f" {mass_unit.unit}")
        self.use_mass.setChecked(part.mass is not None)
        self.mass.setEnabled(part.mass is not None)
        if part.mass is not None:
            self.mass.show_exact(part.mass, mass_unit)
        elif m is not None:
            self.mass.show_exact(m.density * volume(part.shape) * 1e3, mass_unit)  # t -> kg
        else:
            self.mass.setValue(0.0)
        for w in (self.use_mass, self.mass):
            w.blockSignals(False)
        shown = f"{self.mass.value():,.2f} {mass_unit.unit}" if self.mass.value() else ""
        self.mass_box.set_status(
            tr("{mass} (직접 입력)", mass=shown) if part.mass is not None else shown
        )

    def _mass_toggled(self, on: bool) -> None:
        part = self._current_part()
        if part is None:
            return
        part.mass = self.mass.exact(quantity(system_of(self.app.project), "mass")) if on else None
        if part.mass is not None and part.mass <= 0:
            part.mass = None
        self.changed.emit()
        self._show_mass(part)

    def _mass_edited(self) -> None:
        part = self._current_part()
        if part is None or not self.use_mass.isChecked():
            return
        mass = self.mass.exact(quantity(system_of(self.app.project), "mass"))
        new = mass if mass > 0 else None
        if new != part.mass and not (new and part.mass and same(new, part.mass)):
            part.mass = new
            self.changed.emit()
            self._show_mass(part)

    def _show_part(self) -> None:
        part = self._current_part()
        if part is None:
            return
        self.material.setCurrentIndex(max(0, self.material.findData(part.material_id)))
        self._show_mass(part)
        self.common.set_current(part.material_id)
        m = self._materials().get(part.material_id)
        self.props_box.setVisible(m is not None)
        if m is None:
            self.props.setText("")
            return
        pack = self._pack()
        us = system_of(self.app.project)
        kind = tr("연성재 (휘다가 파손)") if m.ductile else tr("취성재 (갑자기 깨짐)")
        names = " · ".join(
            f"{k.upper()} {tr_data(v)}" for k, v in m.designations.items() if k != "iso"
        )
        if self._own(m.id):
            names = tr("사용자 정의 재료")
        # what the strength means: the weight a bar of 1 cm² (1 in²) holds
        if us == "US":
            meaning = tr(
                "굵기 1 in²(엄지손가락 정도)인 막대가 약 {load:,.0f} lbf를 넘으면 늘어난 채 남음",
                load=quantity(us, "stress").show(m.yield_strength),
            )
        else:
            meaning = tr(
                "굵기 1 cm²(손가락 정도)인 막대가 약 {load:.1f}톤을 넘으면 늘어난 채 남음",
                load=m.yield_strength * 100 / 9806.65,
            )
        modulus = (
            f"{m.youngs_modulus * 145.03773773e-6:,.1f} Msi"
            if us == "US"
            else f"{m.youngs_modulus / 1000:,.0f} GPa"
        )
        rows = [
            (tr("항복강도"), fmt(us, "stress", m.yield_strength, ",.0f"), meaning),
            (
                tr("인장강도"),
                fmt(us, "stress", m.tensile_strength, ",.0f"),
                tr("이 이상이면 끊어짐"),
            ),
            (tr("단단함"), modulus, tr("탄성계수: 클수록 덜 휨")),
            (tr("밀도"), f"{m.density * 1e9:.2f} g/cm³", tr("물은 1")),
            (
                tr("권장 안전율"),
                tr("{target:g} 이상", target=pack.target(m)),
                tr_data(pack.label),
            ),
        ]
        muted = theme.current().muted
        table = "".join(
            f"<tr><td style='padding:2px 10px 2px 0'>{name}</td>"
            f"<td style='padding:2px 0'><b>{value}</b>"
            f"<br><span style='color:{muted}'>{note}</span></td></tr>"
            for name, value, note in rows
        )
        self.props.setText(
            f"<b>{html.escape(tr_data(pack.material_name(m)))}</b> — "
            f"{html.escape(tr_data(m.name))}<br>{kind}"
            f"<br><span style='color:{muted}'>{html.escape(names)}</span>"
            f"<table cellspacing='0'>{table}</table>"
        )

    def _material_chosen(self) -> None:
        part = self._current_part()
        mid = self.material.currentData()
        if part is None or mid is None:
            return
        self._assign(mid)

    def _apply_all(self) -> None:
        mid = self.material.currentData()
        if mid is None:
            return
        adopt_material(self.app.project, mid)
        for part in self.app.project.parts:
            part.material_id = mid
        self.changed.emit()
        self.refresh()

    def _units_changed(self) -> None:
        self.app.project.units = self.units.currentData()
        self.changed.emit()
        self.refresh()

    def _standard_changed(self) -> None:
        self.app.project.standard = self.standard.currentData()
        self.changed.emit()
        self.refresh()


# --- 3. fixtures ----------------------------------------------------------------------


class _FaceListStep(StepPanel):
    """Shared layout for steps that attach things to selected faces: pick faces, say
    what happens there, and a list of what has been set (which can be edited again)."""

    ADD_TEXT = ""  # caption of the main button while adding

    def __init__(self, app: MainWindow, title: str, key: str) -> None:
        super().__init__(app, title, key)
        self.editing: int | None = None  # list row being changed
        self.picker = FacePicker(app)
        self.selection_label = self.picker.label
        self.add_btn = _primary(QPushButton())
        self.add_btn.clicked.connect(self._add)
        self.cancel_edit = QPushButton(tr("편집 취소"))
        self.cancel_edit.clicked.connect(self._cancel_edit)
        self.items = QListWidget()
        self.items.itemDoubleClicked.connect(lambda item: self.start_edit(self.items.row(item)))
        FaceHighlighter(app, self.items, lambda row: self.entries()[row].faces)
        self.edit_btn = QPushButton(tr("편집"))
        self.edit_btn.clicked.connect(lambda: self.start_edit(self.items.currentRow()))
        self.remove = QPushButton(tr("삭제"))
        self.remove.clicked.connect(self._remove)
        self.items.currentRowChanged.connect(lambda _row: self._update_list_buttons())

    def finish_layout(self) -> None:
        self.add(_row(self.add_btn, self.cancel_edit))
        self.items_title = self.add(_section(tr("지정된 항목")))
        self.add(self.items)
        self.items_empty = self.add(_hint(tr("아직 없습니다.")))
        self.items_row = self.add(_row(self.edit_btn, self.remove))
        self._show_editing()

    def update_selection(self, refs: list[FaceRef]) -> None:
        self.picker.show_selection(self.describe_faces(refs) if refs else "", len(refs))

    def entries(self) -> list:
        raise NotImplementedError

    def describe(self, entry) -> str:
        raise NotImplementedError

    def load_entry(self, entry) -> None:
        """Put an entry's kind and values back into the inputs."""
        raise NotImplementedError

    def refresh(self) -> None:
        self.editing = None
        self._show_editing()
        self.items.clear()
        for e in self.entries():
            text = self.describe(e)
            self.items.addItem(text)
            self.items.item(self.items.count() - 1).setToolTip(text)  # long ones are cut off
        _fit_list(self.items, 6)
        some = self.items.count() > 0
        self.items_empty.setVisible(not some)
        self.items_row.setVisible(some)
        self._update_list_buttons()
        self.update_selection(self.app.viewer.selection)

    def _update_list_buttons(self) -> None:
        chosen = self.items.currentRow() >= 0
        self.edit_btn.setEnabled(chosen)
        self.remove.setEnabled(chosen)

    def _show_editing(self) -> None:
        on = self.editing is not None
        self.add_btn.setText(tr("변경 저장") if on else tr(self.ADD_TEXT))
        self.cancel_edit.setVisible(on)

    def start_edit(self, row: int) -> None:
        """Load a list entry into the inputs (its faces become the selection); the main
        button then replaces it instead of adding another."""
        entries = self.entries()
        if not 0 <= row < len(entries):
            return
        self.editing = row
        self.load_entry(entries[row])
        self._show_editing()
        self.app.viewer.set_selection(list(entries[row].faces))
        self.app.update_guide()
        self.app.statusBar().showMessage(tr("값이나 면을 바꾸고 '변경 저장'을 누르세요."), 8000)

    def _cancel_edit(self) -> None:
        self.app.viewer.set_selection([])
        self.refresh()
        self.app.update_guide()

    def _add(self) -> None:
        raise NotImplementedError

    def _store(self, entry) -> None:
        """Add a finished entry, or put it in the place of the one being edited."""
        entries = self.entries()
        if self.editing is not None and self.editing < len(entries):
            entries[self.editing] = entry
        else:
            entries.append(entry)
        self.app.viewer.set_selection([])
        self.changed.emit()
        self.refresh()
        self.app.update_guide()

    def _remove(self) -> None:
        row = self.items.currentRow()
        if row >= 0:
            del self.entries()[row]
            self.changed.emit()
            self.refresh()

    def delete_selected(self) -> None:
        self._remove()


def _template_box(app: MainWindow) -> Section:
    """Save the fixtures and loads as a template / put a template on this model."""
    box = Section(tr("자주 쓰는 조건 묶음"), "fixture.template")
    save = QPushButton(tr("저장…"))
    save.clicked.connect(lambda: app.save_template())  # (not with `checked` as its name)
    use = QPushButton(tr("불러오기…"))
    use.clicked.connect(app.choose_template)
    box.add(_hint(tr("지금의 고정·하중을 이름 붙여 저장해 두고, 비슷한 모델에 한 번에 넣습니다.")))
    box.add(_row(use, save))
    return box


class FixtureStep(_FaceListStep):
    ADD_TEXT = N_("선택한 면을 고정")

    def __init__(self, app: MainWindow) -> None:
        super().__init__(app, tr("3. 고정"), "step.fixture")
        self.add(_section(tr("① 붙잡힌 면 고르기")))
        self.add(self.picker)
        self.add(_section(tr("② 어떻게 붙잡혀 있나요?")))
        self.special = Section(tr("특수한 고정"))
        self.kinds = QButtonGroup(self)
        for i, (kind, (label, key)) in enumerate(FIXTURE_LABELS.items()):
            radio = QRadioButton(tr(label))
            radio.setChecked(i == 0)
            self.kinds.addButton(radio, i)
            radio.setProperty("kind", kind)
            row = with_help(radio, key)
            if kind in BASIC_FIXTURES:
                self.add(row)
            else:
                self.special.add(row)
        self.symmetry_btn = QPushButton(tr("선택한 평면을 대칭면으로"))
        self.symmetry_btn.clicked.connect(self._add_symmetry)
        self.special.add(with_help(self.symmetry_btn, "fixture.symmetry"))
        self.add(self.special)
        self.kinds.buttonToggled.connect(lambda *_: self._kind_changed())
        self._build_value_box()
        self.finish_layout()
        self.add(_template_box(app))
        self.add(_hint(tr("볼트 체결은 1단계(모델·조립)에서 합니다.")))
        self.layout_.addStretch(1)
        self._kind_changed()

    def guide(self) -> tuple[str, str]:
        project = self.app.project
        if self.editing is not None:
            return "todo", tr("값이나 면을 바꾸고 '변경 저장'을 누르세요.")
        if self.app.viewer.selection:
            return "todo", tr("어떻게 붙잡혀 있는지 고르고 '선택한 면을 고정'을 누르세요.")
        if project.fixtures:
            return "done", tr(
                "고정 {n}개를 정했습니다. 더 붙잡힌 곳이 있으면 면을 클릭하세요.",
                n=len(project.fixtures),
            )
        if planes_support(project):
            return "done", tr(
                "바닥이나 벽이 받치고 있어 고정 없이도 계산할 수 있습니다. 볼트나 용접으로 "
                "붙은 곳이 있으면 그 면을 클릭하세요."
            )
        return "todo", tr(
            "부품이 어디에 붙어 있나요? 3D 화면에서 볼트 구멍이나 바닥처럼 붙잡힌 면을 클릭하세요."
        )

    def load_entry(self, fx: Fixture) -> None:
        for radio in self.kinds.buttons():
            if radio.property("kind") == fx.kind:
                radio.setChecked(True)
        if fx.kind not in BASIC_FIXTURES:
            self.special.set_open(True)
        system = system_of(self.app.project)
        if fx.kind == FixtureKind.DISPLACEMENT:
            length = quantity(system, "length")
            for (check, spin), d in zip(self.move_axes, fx.displacement, strict=True):
                check.setChecked(d is not None)
                spin.show_exact(d or 0.0, length)
        elif fx.kind == FixtureKind.ELASTIC:
            self.stiffness.show_exact(fx.stiffness, quantity(system, "stiffness"))

    def _add_symmetry(self) -> None:
        """A plane of symmetry: the faces may slide in their plane but not move through
        it (a roller), flagged so the summary explains what the results then mean."""
        refs = self.app.viewer.selection
        if not refs:
            self.app.warn(tr("3D 화면에서 대칭면(잘린 평면)을 먼저 고르세요."))
            return
        project = self.app.project
        if any(
            outward_normal(faces_of(project.part(r.part_id).shape)[r.face_index]) is None
            for r in refs
        ):
            self.app.warn(tr("대칭면은 평면이어야 합니다."))
            return
        project.fixtures.append(Fixture(FixtureKind.ROLLER, list(refs), symmetry=True))
        self.app.viewer.clear_selection()
        self.changed.emit()
        self.refresh()

    def _build_value_box(self) -> None:
        """Inputs of the two fixtures that carry a value: the movement of a prescribed
        displacement (per axis, unticked = free) and the stiffness of an elastic support."""
        self.value_box = QGroupBox(tr("값"))
        form = QFormLayout(self.value_box)
        self.move_axes: list[tuple[QCheckBox, QDoubleSpinBox]] = []
        for axis in "XYZ":
            check = QCheckBox(tr("{axis} 방향", axis=axis))
            spin = UnitSpinBox()
            spin.setRange(-1e4, 1e4)
            spin.setDecimals(4)
            spin.setSingleStep(0.01)
            check.toggled.connect(spin.setEnabled)
            check.setChecked(axis == "Z")
            spin.setEnabled(axis == "Z")
            self.move_axes.append((check, spin))
            form.addRow(check, spin)
        self.move_hint = _hint(
            tr(
                "체크한 방향만 그 값만큼 움직이고, 체크하지 않은 방향은 자유롭게 움직입니다. "
                "0을 넣으면 그 방향으로 고정됩니다."
            )
        )
        form.addRow(self.move_hint)
        self.stiffness = UnitSpinBox()
        self.stiffness.setRange(1e-6, 1e12)
        self.stiffness.setDecimals(1)
        self.stiffness.setValue(10_000.0)
        self.stiffness_label = QLabel(tr("강성"))
        form.addRow(self.stiffness_label, self.stiffness)
        self.stiffness_hint = _hint(
            tr("고른 면 전체를 1만큼 누르는 데 드는 힘입니다. 면에 수직인 방향으로만 받칩니다.")
        )
        form.addRow(self.stiffness_hint)
        self.add(self.value_box)

    def _current_kind(self) -> FixtureKind:
        return self.kinds.checkedButton().property("kind")

    def _kind_changed(self) -> None:
        kind = self._current_kind()
        moving, elastic = kind == FixtureKind.DISPLACEMENT, kind == FixtureKind.ELASTIC
        self.value_box.setVisible(moving or elastic)
        for check, spin in self.move_axes:
            check.setVisible(moving)
            spin.setVisible(moving)
        self.move_hint.setVisible(moving)
        for w in (self.stiffness, self.stiffness_label, self.stiffness_hint):
            w.setVisible(elastic)
        self._update_units()

    def _update_units(self) -> None:
        if self.app.project is None:
            return
        system = system_of(self.app.project)
        length, stiffness = quantity(system, "length"), quantity(system, "stiffness")
        for _, spin in self.move_axes:
            spin.setSuffix(f" {length.unit}")
        self.stiffness.setSuffix(f" {stiffness.unit}")

    def refresh(self) -> None:
        super().refresh()
        self._update_units()

    def entries(self) -> list:
        return self.app.project.fixtures

    def describe(self, fx: Fixture) -> str:
        return describe_fixture(self.app.project, fx, self.describe_faces)

    def update_selection(self, refs: list[FaceRef]) -> None:
        super().update_selection(refs)
        self.add_btn.setEnabled(bool(refs))

    def _add(self) -> None:
        refs = self.app.viewer.selection
        kind = self.kinds.checkedButton().property("kind")
        if kind == FixtureKind.PIN:
            for ref in refs:
                if (
                    face_info(
                        faces_of(self.app.project.part(ref.part_id).shape)[ref.face_index]
                    ).radius
                    is None
                ):
                    self.app.warn(
                        tr("핀 지지는 원통면(구멍 안쪽이나 축 바깥면)에만 지정할 수 있습니다.")
                    )
                    return
        if not refs:
            self.app.warn(tr("3D 화면에서 면을 먼저 고르세요."))
            return
        system = system_of(self.app.project)
        fixture = Fixture(kind, refs)
        if kind == FixtureKind.DISPLACEMENT:
            length = quantity(system, "length")
            fixture.displacement = tuple(
                spin.exact(length) if check.isChecked() else None for check, spin in self.move_axes
            )
            if all(d is None for d in fixture.displacement):
                self.app.warn(tr("움직일 방향을 하나 이상 체크하세요."))
                return
        elif kind == FixtureKind.ELASTIC:
            fixture.stiffness = self.stiffness.exact(quantity(system, "stiffness"))
        if self.editing is not None and self.editing < len(self.entries()):
            old = self.entries()[self.editing]
            fixture.symmetry = old.symmetry and kind == FixtureKind.ROLLER
        self._store(fixture)


# --- 4. loads -------------------------------------------------------------------------


class LoadStep(_FaceListStep):
    ADD_TEXT = N_("하중 추가")

    def __init__(self, app: MainWindow) -> None:
        super().__init__(app, tr("4. 하중"), "step.load")
        self._kept_axis = None  # axis of the load being edited: (choice, faces, axis)
        self.case = QComboBox()
        self.case.currentIndexChanged.connect(self._case_chosen)
        self.case.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        case_add = QPushButton(tr("추가"))
        case_add.clicked.connect(lambda: self._add_case())
        case_rename = QPushButton(tr("이름"))
        case_rename.clicked.connect(self._rename_case)
        self.case_remove = QPushButton(tr("삭제"))
        self.case_remove.clicked.connect(self._remove_case)
        for button in (case_add, case_rename, self.case_remove):
            button.setProperty("compact", "true")
        self.kind = QComboBox()
        self.kind.setMaxVisibleItems(20)
        for title, kinds in LOAD_GROUPS:
            if title is not None:
                self.kind.addItem(f"— {tr(title)} —", None)
                self.kind.model().item(self.kind.count() - 1).setEnabled(False)
            for kind in kinds:
                self.kind.addItem(tr(LOAD_LABELS[kind][0]), kind)
        self.kind.currentIndexChanged.connect(lambda _index: self._kind_changed())
        self.kind_help = HelpButton("load.force")
        self.add(_section(tr("① 어떤 하중인가요?")))
        self.add(_row(self.kind, self.kind_help))
        self.faces_title = self.add(_section(tr("② 하중을 받는 면 고르기")))
        self.add(self.picker)
        self.value_title = self.add(_section(""))

        form = QFormLayout()
        self.value = UnitSpinBox()
        self.value.setRange(-1e9, 1e9)
        self.value.setDecimals(2)
        self.value.setValue(1000)
        self.value.valueChanged.connect(self._update_hint)
        self.value.valueChanged.connect(lambda _v: self._preview())
        self.value_label = QLabel(tr("크기"))
        form.addRow(self.value_label, self.value)
        self.direction = QComboBox()
        for label, _, _ in DIRECTIONS:
            self.direction.addItem(tr(label))
        self.direction_label = QLabel(tr("방향"))
        form.addRow(self.direction_label, with_help(self.direction, "load.direction"))
        self.direction.currentIndexChanged.connect(self._direction_changed)
        self.components = [UnitSpinBox() for _ in range(3)]
        boxes = []
        for axis, spin in zip("XYZ", self.components, strict=True):
            spin.setRange(-99.99, 99.99)
            spin.setSingleStep(0.1)
            spin.setDecimals(2)
            spin.setPrefix(f"{axis} ")
            spin.valueChanged.connect(lambda _v: self._preview())
            boxes.append(spin)
        self.components[0].setValue(1.0)
        self.components[2].setValue(-1.0)
        self.components_row = _row(*boxes)
        self.components_row.setToolTip(topic("load.direction_custom").short)
        self.components_label = QLabel(tr("X·Y·Z 비율"))
        form.addRow(self.components_label, with_help(self.components_row, "load.direction_custom"))
        self.axis = QComboBox()
        for label, _ in AXES:
            self.axis.addItem(tr(label))
        self.axis.currentIndexChanged.connect(lambda _i: self._preview())
        self.axis_label = QLabel(tr("회전축"))
        form.addRow(self.axis_label, with_help(self.axis, "load.axis"))
        self.ambient = UnitSpinBox()
        self.ambient.setRange(-100, 2000)
        self.ambient.setValue(20)
        self.ambient_label = QLabel(tr("주변 공기 온도"))
        form.addRow(self.ambient_label, self.ambient)
        self.offset = [UnitSpinBox() for _ in range(3)]
        for spin in self.offset:
            spin.setRange(-1e6, 1e6)
            spin.setDecimals(2)
            spin.valueChanged.connect(lambda _v: self._preview())
        self.offset[0].setValue(100.0)
        # one row per axis: three spin boxes side by side made the panel wider than the
        # side bar and cut off its buttons
        self.offset_labels = [QLabel(tr("작용점 {axis}", axis=axis)) for axis in "XYZ"]
        self.offset_rows = [
            with_help(spin, "load.remote_offset") if i == 0 else spin
            for i, spin in enumerate(self.offset)
        ]
        for label, row in zip(self.offset_labels, self.offset_rows, strict=True):
            form.addRow(label, row)
        self.offset_row = self.offset_rows[0]  # (tests and visibility)
        box = QWidget()
        box.setLayout(form)
        self.add(box)
        self.value_hint = _hint("")
        self.add(self.value_hint)

        self.finish_layout()
        self.case_box = Section(tr("하중 케이스 (여러 상황 비교)"), "load.cases")
        self.case_box.add(
            _hint(
                tr(
                    "'평소'와 '최대'처럼 따로 일어나는 상황을 나눠 넣으면 모두 계산해 가장 "
                    "불리한 것을 알려 줍니다."
                )
            )
        )
        self.case_box.add(self.case)
        self.case_box.add(_row(case_add, case_rename, self.case_remove))
        self.add(self.case_box)
        self.add(_template_box(app))
        self.layout_.addStretch(1)
        self._shown_system = None
        self._kind_changed()

    def _current_kind(self) -> LoadKind:
        return self.kind.currentData()

    def guide(self) -> tuple[str, str]:
        project = self.app.project
        if self.editing is not None:
            return "todo", tr("값이나 면을 바꾸고 '변경 저장'을 누르세요.")
        if self.app.viewer.selection:
            return "todo", tr("크기와 방향을 정하고 '하중 추가'를 누르세요.")
        loads = project.loads
        if loads and all(ld.kind == LoadKind.GRAVITY for ld in loads):
            return "warn", tr(
                "지금은 부품의 무게만 들어 있습니다. 누르거나 당기는 힘이 있으면 그 면을 "
                "클릭해 추가하세요."
            )
        if loads:
            return "done", tr(
                "하중 {n}개를 정했습니다. 힘을 받는 곳이 더 있으면 면을 클릭하세요.",
                n=len(loads),
            )
        if any(b.preload for b in project.bolts):
            return "done", tr("볼트 체결력이 걸려 있습니다. 다른 힘이 있으면 면을 클릭하세요.")
        return "todo", tr("어디에 힘이 걸리나요? 3D 화면에서 힘을 받는 면을 클릭하세요.")

    def _direction_changed(self) -> None:
        on = self.direction.isVisibleTo(self) and self.direction.currentIndex() == CUSTOM
        for w in (self.components_row, self.components_row.parentWidget(), self.components_label):
            w.setVisible(on)
        self._preview()

    def _direction_vector(self) -> tuple[float, float, float] | None:
        """Unit vector of the chosen direction; None for "normal to the face" or when no
        component has been typed."""
        _, axis, _ = DIRECTIONS[self.direction.currentIndex()]
        if axis != "custom":
            return axis
        v = np.array([spin.value() for spin in self.components])
        norm = float(np.linalg.norm(v))
        return tuple(float(c) for c in v / norm) if norm > 0 else None

    def _show_direction(self, vector, faces: list | None = None) -> None:
        """Set the direction inputs to a load's vector (`faces`: B-rep faces that make
        "push / pull the face" possible)."""
        v = np.asarray(vector, dtype=float)
        norm = float(np.linalg.norm(v))
        if norm == 0:
            return
        unit = v / norm
        for i, (_, axis, _) in enumerate(DIRECTIONS):
            if isinstance(axis, tuple) and float(np.dot(axis, unit)) > 1 - 1e-9:
                self.direction.setCurrentIndex(i)
                return
        normals = [outward_normal(f) for f in faces or []]
        if normals and all(n is not None for n in normals):
            along = [float(np.dot(n, unit)) for n in normals]
            if min(along) > 1 - 1e-9 or max(along) < -1 + 1e-9:
                self.direction.setCurrentIndex(1 if along[0] > 0 else 0)
                return
        for spin, c in zip(self.components, unit / np.abs(unit).max(), strict=True):
            spin.setDecimals(4)  # the direction comes back as it was
            spin.setValue(float(c))
        self.direction.setCurrentIndex(CUSTOM)

    def load_entry(self, ld: Load) -> None:
        self.kind.setCurrentIndex(self.kind.findData(ld.kind))
        faces = self._selected_faces(ld.faces)
        size = float(np.linalg.norm(ld.vector))
        value = {
            LoadKind.FORCE: size,
            LoadKind.BEARING: size,
            LoadKind.REMOTE: size,
            LoadKind.MOMENT: size,
            LoadKind.GRAVITY: size / GRAVITY,
        }.get(ld.kind, ld.magnitude)
        q = self._quantity(ld.kind)
        self.value.show_exact(value, q)
        system = system_of(self.app.project)
        if ld.kind in (LoadKind.FORCE, LoadKind.GRAVITY) + AXIS_DIRECTION_LOADS:
            self._show_direction(ld.vector, faces if ld.kind == LoadKind.FORCE else None)
        if ld.kind == LoadKind.REMOTE and ld.point is not None:
            length = quantity(system, "length")
            offset = np.asarray(ld.point) - np.asarray(faces_centroid(faces))
            for spin, d in zip(self.offset, offset, strict=True):
                spin.show_exact(float(d), length)
        if ld.kind in AXIS_LOADS and ld.point is not None:
            choice = next(
                (
                    i
                    for i, (_, axis) in enumerate(AXES)
                    if axis is not None and float(np.dot(axis, ld.vector)) > 1 - 1e-9
                ),
                0,
            )
            self.axis.setCurrentIndex(choice)
            # an axis picked from faces, or through a point, comes back exactly
            self._kept_axis = (choice, list(ld.faces), (tuple(ld.point), tuple(ld.vector)))
        if ld.kind in (LoadKind.CONVECTION, LoadKind.RADIATION):
            self.ambient.show_exact(ld.ambient, quantity(system, "temperature"))

    def _kind_changed(self, reset: bool = True) -> None:
        kind = self._current_kind()
        self.kind_help.key = LOAD_LABELS[kind][1]
        self.kind_help.setToolTip(topic(self.kind_help.key).short)
        self._kept_axis = None
        picks = kind in FACE_LOADS or kind in AXIS_LOADS
        self.picker.setVisible(picks)
        self.faces_title.setVisible(picks)
        self.faces_title.setText(
            tr("② 하중을 받는 면 고르기")
            if kind in FACE_LOADS
            else tr("② 회전축인 원통면 고르기 (X·Y·Z 축이면 생략)")
        )
        self.value_title.setText(tr("③ 크기와 방향") if picks else tr("② 크기와 방향"))
        # each control sits in a wrapper with its "?" button: hide the wrapper too, or the
        # button of a hidden row stays behind on its own
        show_direction = kind in (LoadKind.FORCE, LoadKind.GRAVITY) + AXIS_DIRECTION_LOADS
        for widget in (*self.offset_labels, *self.offset_rows, *self.offset):
            widget.setVisible(kind == LoadKind.REMOTE)
        if self.app.project is not None:
            unit = quantity(system_of(self.app.project), "length").unit
            for spin in self.offset:
                spin.set_unit(unit)
        for widget in (self.direction, self.direction.parentWidget(), self.direction_label):
            widget.setVisible(show_direction)
        for widget in (self.axis, self.axis.parentWidget(), self.axis_label):
            widget.setVisible(kind in AXIS_LOADS)
        if kind in AXIS_DIRECTION_LOADS:
            # along a fixed global direction only: no "normal to the face" choices
            for i in range(2):
                self.direction.model().item(i).setEnabled(False)
            if self.direction.currentIndex() < 2:
                self.direction.setCurrentIndex(DOWN)
        else:
            for i in range(2):  # gravity has no face to be normal to
                self.direction.model().item(i).setEnabled(kind != LoadKind.GRAVITY)
        show_ambient = kind in (LoadKind.CONVECTION, LoadKind.RADIATION)
        self.ambient.setVisible(show_ambient)
        self.ambient_label.setVisible(show_ambient)
        defaults = {  # internal units
            LoadKind.FORCE: (tr("크기"), 1000.0),
            LoadKind.PRESSURE: (tr("압력"), 1.0),
            LoadKind.GRAVITY: (tr("배수 (g)"), 1.0),
            LoadKind.TEMPERATURE: (tr("온도 변화"), 50.0),
            LoadKind.FACE_TEMPERATURE: (tr("온도"), 100.0),
            LoadKind.HEAT_FLOW: (tr("열량"), 10.0),
            LoadKind.CONVECTION: (tr("열전달계수 h"), 10.0),
            LoadKind.RADIATION: (tr("방사율 ε (0~1)"), 0.8),
            LoadKind.TORQUE: (tr("토크"), 10_000.0),  # N·mm = 10 N·m
            LoadKind.BEARING: (tr("힘"), 1000.0),
            LoadKind.CENTRIFUGAL: (tr("회전 속도"), 3000 * 2 * 3.141592653589793 / 60),  # rad/s
            LoadKind.REMOTE: (tr("힘"), 1000.0),
            LoadKind.MOMENT: (tr("모멘트"), 100_000.0),  # N·mm = 100 N·m
        }
        label, default = defaults[kind]
        q = self._quantity(kind)
        if q is not None:
            default = round(q.show(default), 3)
        # in the box, not in the label: that is what makes "10 kN" or "100 kg" typed there work
        self.value.set_unit(
            q.unit if q is not None else PLAIN_LOAD_UNITS.get(kind, ""),
            difference=kind == LoadKind.TEMPERATURE,
        )
        self.value_label.setText(label)
        system = system_of(self.app.project) if self.app.project else "SI"
        if system != self._shown_system:
            reset = True  # the typed number would mean something else in the new units
        self._shown_system = system
        t = quantity(system, "temperature")
        self.ambient.set_unit(t.unit)
        self.ambient_label.setText(
            tr("주변 온도") if kind == LoadKind.RADIATION else tr("주변 공기 온도")
        )
        if reset:
            self.value.setValue(default)
            self.ambient.setValue(round(t.show(20.0), 1))
        if kind == LoadKind.GRAVITY and (reset or self.direction.currentIndex() < 2):
            self.direction.setCurrentIndex(DOWN)
        self._direction_changed()
        self._update_hint()
        self.update_selection(self.app.viewer.selection)

    def _quantity(self, kind: LoadKind):
        name = LOAD_QUANTITY[kind]
        if name is None or self.app.project is None:
            return None
        return quantity(system_of(self.app.project), name)

    def _internal_value(self, kind: LoadKind) -> float:
        return self.value.exact(self._quantity(kind))

    def refresh(self) -> None:
        project = self.app.project
        self.case.blockSignals(True)
        self.case.clear()
        for c in project.cases:
            self.case.addItem(tr("{name} ({n}개)", name=c.name, n=len(c.loads)))
        self.case.setCurrentIndex(project.active_case)
        self.case.blockSignals(False)
        several = len(project.cases) > 1
        self.case_remove.setEnabled(several)
        self.case_box.set_status(tr("지금: {name}", name=project.case.name) if several else "")
        self.items_title.setText(
            tr("지정된 항목 — '{name}'", name=project.case.name) if several else tr("지정된 항목")
        )
        self._kind_changed(reset=False)
        super().refresh()

    def _case_chosen(self, index: int) -> None:
        if index >= 0:
            self.app.project.active_case = index
            self.changed.emit()  # the viewer shows this case's arrows, results are stale
            self.refresh()

    def _add_case(self, name: str | None = None) -> None:
        project = self.app.project
        if name is None:  # (a case may have been removed: the next free number)
            taken = {case.name for case in project.cases}
            n = len(project.cases) + 1
            while (name := tr("하중 케이스 {n}", n=n)) in taken:
                n += 1
        project.cases.append(LoadCase(name))
        project.active_case = len(project.cases) - 1
        self.changed.emit()
        self.refresh()

    def _rename_case(self) -> None:
        case = self.app.project.case
        name, ok = QInputDialog.getText(
            self.window(), tr("케이스 이름"), tr("이름"), text=case.name
        )
        name = name.strip()
        if ok and name:
            if any(c.name == name for c in self.app.project.cases if c is not case):
                self.app.warn(tr("'{name}' 케이스가 이미 있습니다. 다른 이름을 쓰세요.", name=name))
                return
            case.name = name
            self.changed.emit()
            self.refresh()

    def _remove_case(self) -> None:
        project = self.app.project
        if len(project.cases) < 2:
            return
        if project.case.loads and not self.app._confirm(
            tr(
                "'{name}' 케이스와 그 하중 {n}개를 지울까요?",
                name=project.case.name,
                n=len(project.case.loads),
            )
        ):
            return
        del project.cases[project.active_case]
        project.active_case = max(0, project.active_case - 1)
        self.changed.emit()
        self.refresh()

    def _mass(self, force: float) -> str:
        """The mass (kg or lb) whose weight is `force` newtons."""
        system = system_of(self.app.project) if self.app.project is not None else "SI"
        return fmt(system, "mass", abs(force) / 9.80665, ",.4g" if abs(force) < 9e4 else ",.0f")

    def _update_hint(self) -> None:
        kind = self._current_kind()
        v = self._internal_value(kind)
        hints = {
            LoadKind.FORCE: tr(
                "≈ {mass}의 물체를 올려놓은 무게와 같습니다. '100 kg'처럼 무게로 입력해도 됩니다.",
                mass=self._mass(v),
            ),
            LoadKind.PRESSURE: tr("= {bar:,.2f} bar (자동차 타이어는 약 2.4 bar)", bar=v * 10),
            LoadKind.GRAVITY: tr("1 g = 지구 중력. 충격·가속을 고려하려면 2~3 g를 입력하세요."),
            LoadKind.TEMPERATURE: tr(
                "모든 부품이 고르게 이만큼 데워진(+) 또는 식은(−) 경우입니다."
            ),
            LoadKind.FACE_TEMPERATURE: tr(
                "선택한 면이 항상 이 온도로 유지됩니다 (예: 히터·냉각수에 닿은 면)."
            ),
            LoadKind.HEAT_FLOW: tr("선택한 면으로 들어오는 열입니다 (예: 모터·전자부품의 발열량)."),
            LoadKind.CONVECTION: tr(
                "자연 공랭 5~10, 선풍기 바람 20~50, 강제 송풍 50~200, 수랭 500 이상"
            ),
            LoadKind.RADIATION: tr(
                "검은 도장·산화 표면 0.8~0.95, 양극산화 알루미늄 0.8, 거친 강 0.5~0.7, 광택 금속 0.05~0.2"
            ),
            LoadKind.TORQUE: tr(
                "≈ 반지름 100 mm 끝에서 {mass} 무게로 돌리는 힘. "
                "양수는 회전축 방향으로 오른나사가 나아가는 방향(반시계)입니다.",
                mass=self._mass(v / 100),
            ),
            LoadKind.BEARING: tr(
                "구멍 벽의 하중 방향 절반에 코사인 분포로 눌러 줍니다(핀·축이 미는 모양)."
            ),
            LoadKind.CENTRIFUGAL: tr(
                "= {v:,.1f} rad/s. 모든 부품에 회전축에서 바깥쪽으로 ρω²r의 힘이 걸립니다.", v=v
            ),
            LoadKind.REMOTE: (
                tr(
                    "작용점까지 떨어진 거리만큼 굽히는 힘이 함께 걸립니다. 고른 면은 단단한 "
                    "연결판에 묶인 것처럼 하중을 나눠 받습니다."
                )
            ),
            LoadKind.MOMENT: (
                tr(
                    "방향은 회전축입니다(오른손 법칙). 면 중심에서 멀수록 크게, 직선으로 나뉘어 "
                    "걸립니다."
                )
            ),
        }
        self.value_hint.setText(hints[kind])

    def update_selection(self, refs: list[FaceRef]) -> None:
        super().update_selection(refs)
        needs_faces = self._current_kind() in FACE_LOADS
        self.add_btn.setEnabled(bool(refs) or not needs_faces)
        self._preview()

    def _selected_faces(self, refs: list[FaceRef]) -> list:
        project = self.app.project
        return [faces_of(project.part(r.part_id).shape)[r.face_index] for r in refs]

    def _axis_for(self, kind: LoadKind, refs: list[FaceRef]):
        """(point, direction) for torque / centrifugal loads, or None with a message."""
        choice = self.axis.currentIndex()
        if self._kept_axis is not None and self._kept_axis[:2] == (choice, list(refs)):
            return self._kept_axis[2]  # editing: neither the axis nor the faces changed
        _, chosen = AXES[choice]
        faces = self._selected_faces(refs)
        from_faces = common_axis(faces) if faces else None
        if chosen is None:
            if from_faces is None:
                return None
            point, direction = from_faces
            return tuple(float(c) for c in point), tuple(float(c) for c in direction)
        if faces:
            point = faces_centroid(faces)
        else:  # centrifugal without faces: the axis passes through the model's centre
            parts = self.app.project.visible_parts()
            point = sum(
                (np.asarray(faces_centroid(faces_of(p.shape))) for p in parts), np.zeros(3)
            ) / max(len(parts), 1)
        return tuple(float(c) for c in point), chosen

    def entries(self) -> list:
        return self.app.project.loads

    def describe(self, ld: Load) -> str:
        return describe_load(self.app.project, ld, self.describe_faces)

    def _preview(self) -> None:
        """Show the load being set up as a pale arrow in the 3D view."""
        app = self.app
        if app.project is None or app.stage() is not self or not hasattr(self, "items"):
            return
        kind = self._current_kind()
        refs = app.viewer.selection
        load = None
        if refs or (kind not in FACE_LOADS and self.editing is not None):
            load, _ = self._build(refs)
        app.viewer.preview_load(load, load_label(app.project, load) if load else "")

    def _build(self, refs: list[FaceRef]) -> tuple[Load | None, str | None]:
        """The load the inputs describe, or None and what is wrong with them."""
        kind = self._current_kind()
        v = self._internal_value(kind)
        project = self.app.project
        if kind in FACE_LOADS and not refs:
            return None, tr("하중을 전달할 면을 3D 화면에서 먼저 고르세요.")
        if v == 0 and kind not in (LoadKind.TEMPERATURE, *THERMAL_LOADS):
            return None, tr("크기가 0인 하중은 아무 작용도 하지 않습니다. 크기를 입력하세요.")
        axis = self._direction_vector()
        slanted = self.direction.currentIndex() == CUSTOM
        if slanted and axis is None and self.direction.isVisibleTo(self):
            return None, tr("방향의 X·Y·Z 가운데 하나 이상에 0이 아닌 값을 넣으세요.")
        if kind == LoadKind.FORCE:
            if axis is not None:
                return Load(kind, refs, vector=tuple(v * c + 0.0 for c in axis)), None
            sign = DIRECTIONS[self.direction.currentIndex()][2]
            faces = self._selected_faces(refs)
            normals = [outward_normal(f) for f in faces]
            if any(n is None for n in normals) or len(set(normals)) > 1:
                # curved or differently oriented faces: push/pull as an equivalent pressure
                area = sum(face_info(f).area for f in faces)
                return Load(LoadKind.PRESSURE, refs, magnitude=sign * v / area), None
            return Load(kind, refs, vector=tuple(-sign * v * c + 0.0 for c in normals[0])), None
        if kind == LoadKind.PRESSURE:
            return Load(kind, refs, magnitude=v), None
        if kind == LoadKind.TORQUE:
            line = self._axis_for(kind, refs)
            if line is None:
                return None, tr(
                    "토크의 회전축을 정할 수 없습니다. 축이나 구멍의 원통면을 고르거나, "
                    "'회전축'에서 X·Y·Z 축을 지정하세요."
                )
            return Load(kind, refs, vector=line[1], magnitude=v, point=line[0]), None
        if kind == LoadKind.BEARING:
            if common_axis(self._selected_faces(refs)) is None:
                return None, tr(
                    "베어링 하중은 구멍(원통면)에만 줄 수 있습니다. 구멍 안쪽 면을 선택하세요. "
                    "여러 면을 고르면 같은 축의 구멍이어야 합니다."
                )
            return Load(kind, refs, vector=tuple(v * c + 0.0 for c in axis)), None
        if kind == LoadKind.MOMENT:
            return Load(kind, refs, vector=tuple(v * c + 0.0 for c in axis)), None
        if kind == LoadKind.REMOTE:
            length = quantity(system_of(project), "length")
            center = np.asarray(faces_centroid(self._selected_faces(refs)), dtype=float)
            offset = np.array([spin.exact(length) for spin in self.offset])
            point = tuple(float(c) for c in center + offset)
            return Load(kind, refs, vector=tuple(v * c + 0.0 for c in axis), point=point), None
        if kind == LoadKind.CENTRIFUGAL:
            line = self._axis_for(kind, refs)
            if line is None:
                return None, tr(
                    "회전축을 정할 수 없습니다. 축이나 구멍의 원통면을 고르거나 '회전축'에서 "
                    "X·Y·Z 축을 지정하세요."
                )
            return Load(kind, vector=line[1], magnitude=v, point=line[0]), None
        if kind == LoadKind.GRAVITY:
            return Load(kind, vector=tuple(v * GRAVITY * c for c in axis or (0, 0, -1))), None
        if kind == LoadKind.TEMPERATURE:
            return Load(kind, magnitude=v), None
        ambient = self.ambient.exact(quantity(system_of(project), "temperature"))
        reason = thermal_value_error(kind, v, ambient)
        if reason is not None:
            return None, reason
        return Load(kind, refs, magnitude=v, ambient=ambient), None

    def _add(self) -> None:
        kind = self._current_kind()
        load, problem = self._build(self.app.viewer.selection)
        if load is None:
            self.app.warn(problem)
            return
        if kind in SINGLE_LOADS:
            loads = self.app.project.loads
            others = [i for i, ld in enumerate(loads) if ld.kind == kind and i != self.editing]
            if self.editing is None and others:
                self.editing = others.pop(0)  # it takes the old one's place
            for i in reversed(others):
                del loads[i]
                if self.editing is not None and i < self.editing:
                    self.editing -= 1
        self._store(load)


# --- 5. mesh --------------------------------------------------------------------------


QUALITY_NAMES = {
    "coarse": N_("거침"),
    "normal": N_("보통"),
    "fine": N_("세밀"),
    "very_fine": N_("매우 세밀"),
}
QUALITY_LABELS = [
    ("coarse", N_("거침 (빠름, 대략적인 결과)")),
    ("normal", N_("보통 (권장)")),
    ("fine", N_("세밀 (정확, 느림)")),
    ("very_fine", N_("매우 세밀 (작은 구멍·모서리 집중 확인)")),
]


class MeshStep(StepPanel):
    def __init__(self, app: MainWindow) -> None:
        super().__init__(app, tr("5. 메시"), "step.mesh")
        self.quality = QComboBox()
        for key, label in QUALITY_LABELS:
            self.quality.addItem(tr(label), key)
        self.quality.currentIndexChanged.connect(self._quality_changed)
        self.add(with_help(self.quality, "mesh.quality"))
        self.run = _primary(QPushButton(tr("메시 만들기")))
        self.run.clicked.connect(app.build_mesh)
        self.add(self.run)
        self.cancel = QPushButton(tr("취소"))
        self.cancel.setVisible(False)
        self.cancel.clicked.connect(app.cancel_job)
        self.add(self.cancel)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setRange(0, 0)
        self.add(self.progress)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.add(self.info)
        self.show_mesh = QCheckBox(tr("메시 선 보기"))
        self.show_mesh.setChecked(True)
        self.show_mesh.toggled.connect(lambda on: app.viewer.show_mesh(app.mesh if on else None))
        self.add(self.show_mesh)

        self.refine_box = Section(tr("특정 면만 더 세밀하게"), "mesh.refine")
        layout = self.refine_box.content
        layout.addWidget(_hint(topic("mesh.refine").short))
        self.selection_label = _hint("")
        layout.addWidget(self.selection_label)
        form = QFormLayout()
        self.refine_size = UnitSpinBox()
        self.refine_size.setRange(1e-4, 1e4)
        self.refine_size.setDecimals(2)
        self._sized_for = None  # what the suggested size was worked out for
        form.addRow(tr("요소 크기"), self.refine_size)
        layout.addLayout(form)
        self.refine_add = QPushButton(tr("선택한 면 세밀하게"))
        self.refine_add.clicked.connect(self._add_refinement)
        layout.addWidget(self.refine_add)
        self.refinements = QListWidget()
        FaceHighlighter(
            app, self.refinements, lambda row: self.app.project.mesh_refinements[row].faces
        )
        layout.addWidget(self.refinements)
        self.refine_remove = QPushButton(tr("선택한 항목 삭제"))
        self.refine_remove.clicked.connect(self._remove_refinement)
        layout.addWidget(self.refine_remove)
        self.add(self.refine_box)
        self.layout_.addStretch(1)

    def guide(self) -> tuple[str, str]:
        if self.app.mesh is not None:
            return "done", tr("메시가 준비됐습니다. 다음 단계에서 해석하세요.")
        return "todo", tr(
            "계산을 위해 부품을 작은 조각으로 나눕니다. '보통'이면 충분하고, 건너뛰어도 해석할 "
            "때 자동으로 만들어집니다."
        )

    def _length(self):
        return quantity(system_of(self.app.project), "length")

    def _suggest_size(self) -> None:
        """A third of the preset's element size, unless the user typed something."""
        length = self._length()
        key = (self.app.project.mesh_quality, length.unit, id(self.app.project.parts[0].base_shape))
        if key != self._sized_for:
            self._sized_for = key
            self.refine_size.set_unit(length.unit)
            self.refine_size.setDecimals(2 if length.unit == "mm" else 3)
            self.refine_size.setValue(float(f"{length.show(self._suggested_size()):.3g}"))

    def _suggested_size(self) -> float:
        """mm"""
        from kstruct.fem.mesh import MESH_PRESETS
        from kstruct.geometry.tessellate import bounding_diagonal

        project = self.app.project
        parts = project.structural_parts() or project.parts
        diag = max(bounding_diagonal(p.shape) for p in parts) if parts else 100.0
        return diag / MESH_PRESETS[project.mesh_quality].divisions / 3

    def update_selection(self, refs: list[FaceRef]) -> None:
        if refs:
            self.selection_label.setText(tr("선택한 면: {faces}", faces=self.describe_faces(refs)))
        else:
            self.selection_label.setText(
                tr("3D 화면에서 면을 클릭하세요. Ctrl+클릭으로 여러 면 선택.")
            )
        self.refine_add.setEnabled(bool(refs))

    def _add_refinement(self) -> None:
        refs = self.app.viewer.selection
        if not refs:
            return
        size = self._length().parse(self.refine_size.value())
        self.app.project.mesh_refinements.append(MeshRefinement(refs, size))
        self.app.viewer.set_selection([])
        self.app.invalidate_mesh()
        self.refresh()

    def _remove_refinement(self) -> None:
        row = self.refinements.currentRow()
        if row >= 0:
            del self.app.project.mesh_refinements[row]
            self.app.invalidate_mesh()
            self.refresh()

    def delete_selected(self) -> None:
        self._remove_refinement()

    def refresh(self) -> None:
        project = self.app.project
        self.quality.blockSignals(True)
        self.quality.setCurrentIndex(max(0, self.quality.findData(project.mesh_quality)))
        self.quality.blockSignals(False)
        self._suggest_size()
        self.refinements.clear()
        for r in project.mesh_refinements:
            size = fmt(system_of(project), "length", r.size)
            self.refinements.addItem(f"{size}: {self.describe_faces(r.faces)}")
        _fit_list(self.refinements, 4)
        some = bool(project.mesh_refinements)
        self.refine_remove.setVisible(some)
        self.refine_box.set_status(tr("{n}개", n=len(project.mesh_refinements)) if some else "")
        self.update_selection(self.app.viewer.selection)
        mesh = self.app.mesh
        # the main action until there is a mesh; then "next" is
        theme.mark(self.run, primary="true" if mesh is None else "false")
        self.show_mesh.setEnabled(mesh is not None)
        if mesh is None:
            self.info.setText(tr("아직 메시가 없습니다. '메시 만들기'를 누르세요."))
        else:
            lines = [
                tr(
                    "✔ 메시 완료: 요소 {tets:,}개, 절점 {nodes:,}개 (계산할 미지수 {dof:,}개)",
                    tets=len(mesh.tets),
                    nodes=mesh.n_nodes,
                    dof=mesh.n_nodes * 3,
                )
            ] + [f"• {n}" for n in mesh.notes]
            self.info.setText("\n".join(lines))

    def _quality_changed(self) -> None:
        self.app.project.mesh_quality = self.quality.currentData()
        self.app.invalidate_mesh()
        self.refresh()

    def set_busy(self, busy: bool) -> None:
        self.run.setEnabled(not busy)
        self.cancel.setVisible(busy)
        self.progress.setVisible(busy)


# --- 6. solve -------------------------------------------------------------------------

CYCLE_LABELS = [
    ("none", N_("아니오 — 한 번 또는 가끔 걸림")),
    ("pulsating", N_("한 방향 반복 — 0 → 최대 → 0 (예: 누름, 들어올림)")),
    ("reversed", N_("양방향 반복 — +최대 ↔ −최대 (예: 회전축의 굽힘)")),
]

ANALYSIS_LABELS = [
    (AnalysisKind.STATIC, N_("강도 — 부러지거나 휘지 않을까?"), "analysis.static"),
    (AnalysisKind.MODAL, N_("진동 — 어떤 진동수에서 흔들릴까? (공진)"), "analysis.modal"),
    (AnalysisKind.THERMAL, N_("열 — 온도가 몇 도까지 오를까?"), "analysis.thermal"),
    (AnalysisKind.BUCKLING, N_("좌굴 — 눌리면 옆으로 휘며 무너지지 않을까?"), "analysis.buckling"),
    (
        AnalysisKind.HARMONIC,
        N_("진동 응답 — 흔들리는 하중에 얼마나 떨리고 버틸까?"),
        "analysis.harmonic",
    ),
]


class SolveStep(StepPanel):
    def __init__(self, app: MainWindow) -> None:
        super().__init__(app, tr("6. 해석"), "step.solve")
        self.add(_section(tr("무엇을 알고 싶나요?")))
        self.kinds = QButtonGroup(self)
        for i, (kind, label, key) in enumerate(ANALYSIS_LABELS):
            radio = QRadioButton(tr(label))
            radio.setProperty("kind", kind)
            self.kinds.addButton(radio, i)
            self.add(with_help(radio, key))
        self.kinds.buttonClicked.connect(self._kind_changed)

        self.modal_box = QGroupBox(tr("진동 해석 설정"))
        form = QFormLayout(self.modal_box)
        self.n_modes = QSpinBox()
        self.n_modes.setRange(1, 30)
        self.n_modes.valueChanged.connect(self._modal_changed)
        form.addRow(tr("구할 진동수 개수"), with_help(self.n_modes, "modal.count"))
        self.speed = UnitSpinBox()
        self.speed.setRange(0, 1e6)
        self.speed.setDecimals(1)
        self.speed_unit = QComboBox()
        self.speed_unit.addItems(["rpm", "Hz"])
        self.speed.valueChanged.connect(self._modal_changed)
        self.speed_unit.currentIndexChanged.connect(self._modal_changed)
        self.speed_row = with_help(_row(self.speed, self.speed_unit), "modal.operating")
        self.speed_label = QLabel(tr("운전 속도 (0=없음)"))
        form.addRow(self.speed_label, self.speed_row)
        self.add(self.modal_box)

        self.harmonic_box = QGroupBox(tr("진동 응답 설정"))
        vform = QFormLayout(self.harmonic_box)
        self.damping = UnitSpinBox()
        self.damping.setRange(0.1, 20.0)
        self.damping.setDecimals(1)
        self.damping.setSingleStep(0.5)
        self.damping.setSuffix(" %")
        self.damping.valueChanged.connect(self._harmonic_changed)
        vform.addRow(tr("감쇠비"), with_help(self.damping, "harmonic.damping"))
        self.f_min, self.f_max = UnitSpinBox(), UnitSpinBox()
        for spin in (self.f_min, self.f_max):
            spin.setRange(0, 1e6)
            spin.setDecimals(1)
            spin.setSuffix(" Hz")
            spin.valueChanged.connect(self._harmonic_changed)
        self.f_max.setSpecialValueText(tr("자동"))
        vform.addRow(
            tr("흔들리는 진동수"),
            with_help(_row(self.f_min, QLabel("~"), self.f_max), "harmonic.range"),
        )
        self.add(self.harmonic_box)

        self.thermal_box = QGroupBox(tr("열 해석 설정"))
        hform = QFormLayout(self.thermal_box)
        self.transient = QCheckBox(tr("시간에 따른 변화 보기 (데워지고 식는 과정)"))
        self.transient.toggled.connect(self._thermal_changed)
        hform.addRow(with_help(self.transient, "analysis.transient"))
        self.duration = UnitSpinBox()
        self.duration.setRange(0.01, 1e7)
        self.duration.setDecimals(0)
        self.duration_unit = QComboBox()
        self.duration_unit.addItem(tr("초"), 1.0)
        self.duration_unit.addItem(tr("분"), 60.0)
        self.duration_unit.addItem(tr("시간"), 3600.0)
        self.duration.valueChanged.connect(self._thermal_changed)
        self.duration_unit.currentIndexChanged.connect(self._thermal_changed)
        self.duration_label = QLabel(tr("계산할 시간"))
        self.duration_row = _row(self.duration, self.duration_unit)
        hform.addRow(self.duration_label, self.duration_row)
        self.initial = UnitSpinBox()
        self.initial.setRange(-200, 3000)
        self.initial.setDecimals(1)
        self.initial.valueChanged.connect(self._thermal_changed)
        self.initial_label = QLabel(tr("처음 온도"))
        hform.addRow(self.initial_label, self.initial)
        self.add(self.thermal_box)

        self._build_check_card()
        self.static_box = Section(tr("자세한 설정"))
        sform = QFormLayout()
        self.static_box.content.addLayout(sform)
        self._static_form = sform
        self.cycle = QComboBox()
        for key, label in CYCLE_LABELS:
            self.cycle.addItem(tr(label), key)
        self.cycle.currentIndexChanged.connect(self._cycle_changed)
        self.cycle_box = with_help(self.cycle, "fatigue.cycle")
        sform.addRow(tr("하중이 반복되나요?"), self.cycle_box)
        self.surface = QComboBox()
        for key, (label, _a, _b) in SURFACE_FACTORS.items():
            self.surface.addItem(tr_data(label), key)
        self.surface.currentIndexChanged.connect(self._fatigue_changed)
        self.surface_label = QLabel(tr("표면 상태"))
        self.surface_box = with_help(self.surface, "fatigue.surface")
        sform.addRow(self.surface_label, self.surface_box)
        self.reliability = QComboBox()
        for key in RELIABILITY_FACTORS:
            self.reliability.addItem(f"{key} %", key)
        self.reliability.currentIndexChanged.connect(self._fatigue_changed)
        self.reliability_label = QLabel(tr("신뢰도"))
        self.reliability_box = with_help(self.reliability, "fatigue.reliability")
        sform.addRow(self.reliability_label, self.reliability_box)
        self.plasticity = QCheckBox(tr("항복한 뒤까지 계산 (영구 변형·붕괴 하중)"))
        self.plasticity.toggled.connect(self._nonlinear_changed)
        self.plasticity_box = with_help(self.plasticity, "analysis.plasticity")
        sform.addRow(self.plasticity_box)
        self.large = QCheckBox(tr("큰 변형 고려 (얇고 많이 휘는 부품)"))
        self.large.toggled.connect(self._nonlinear_changed)
        self.large_box = with_help(self.large, "analysis.large_deformation")
        sform.addRow(self.large_box)
        self.add(self.static_box)

        self.target_box = Section(tr("권장 안전율"), "analysis.target")
        tform = QFormLayout()
        self.target_box.content.addLayout(tform)
        self._target_form = tform
        self.target_default = QCheckBox(tr("적용 기준의 값 사용 (권장)"))
        self.target_default.setChecked(True)
        self.target_default.toggled.connect(self._targets_changed)
        tform.addRow(self.target_default)
        self.targets: dict[str, QDoubleSpinBox] = {}
        for key, label in (
            ("ductile", tr("연성재 (강·알루미늄 등)")),
            ("brittle", tr("취성재 (주철 등)")),
            ("buckling", tr("좌굴 하중 배수")),
        ):
            spin = UnitSpinBox()
            spin.setRange(1.0, 20.0)
            spin.setSingleStep(0.1)
            spin.setDecimals(2)
            spin.valueChanged.connect(self._targets_changed)
            self.targets[key] = spin
            tform.addRow(label, spin)
        self.add(self.target_box)

        self._build_actions()
        self.layout_.addStretch(1)

    def _build_check_card(self) -> None:
        """What is ready and what is missing; a missing item is a link to its step."""
        self.check_card = QFrame()
        self.check_card.setObjectName("checkCard")
        layout = QVBoxLayout(self.check_card)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)
        layout.addWidget(_section(tr("해석 전 확인")))
        self.checklist = QLabel()
        self.checklist.setTextFormat(Qt.TextFormat.RichText)
        self.checklist.setWordWrap(True)
        self.checklist.linkActivated.connect(lambda link: self.app.go(int(link)))
        layout.addWidget(self.checklist)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.estimate.setTextFormat(Qt.TextFormat.RichText)
        self.estimate.setVisible(False)
        estimate = with_help(self.estimate, "analysis.estimate")
        estimate.setVisible(False)
        layout.addWidget(estimate)
        self.add(self.check_card)

    def _build_actions(self) -> None:
        """The start button and the progress of a run. They stand in the window's footer
        (MainWindow puts them there), always in sight however long the settings are."""
        self.run = _primary(QPushButton(tr("해석 시작")))
        self.run.setToolTip(tr("단축키 F5"))
        self.run.clicked.connect(self.app.solve)
        self.job_row = QWidget()
        row = QVBoxLayout(self.job_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.status = _hint("")
        row.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        row.addWidget(self.progress)
        self.cancel = QPushButton(tr("취소"))
        self.cancel.setVisible(False)
        self.cancel.clicked.connect(self.app.cancel_job)

    def refresh(self) -> None:
        project = self.app.project
        for b in self.kinds.buttons():
            b.setChecked(b.property("kind") == project.analysis)
        self.modal_box.setVisible(project.analysis == AnalysisKind.MODAL)
        # a vibration response is always a reversed load: only the fatigue corrections
        harmonic = project.analysis == AnalysisKind.HARMONIC
        self.static_box.setVisible(project.analysis == AnalysisKind.STATIC or harmonic)
        self.static_box.setTitle(
            tr("피로 검토 설정") if harmonic else tr("자세한 설정 (반복 하중·항복·큰 변형)")
        )
        for w in (self.cycle_box, self.plasticity_box, self.large_box):
            w.setVisible(not harmonic)
        self._static_form.labelForField(self.cycle_box).setVisible(not harmonic)
        self._show_thermal(project)
        self.modal_box.setTitle(
            tr("좌굴 해석 설정")
            if project.analysis == AnalysisKind.BUCKLING
            else tr("진동 해석 설정")
        )
        self.modal_box.setVisible(project.analysis in (AnalysisKind.MODAL, AnalysisKind.BUCKLING))
        self.speed_row.setVisible(project.analysis == AnalysisKind.MODAL)
        self.speed_label.setVisible(project.analysis == AnalysisKind.MODAL)
        self.cycle.blockSignals(True)
        self.cycle.setCurrentIndex(max(0, self.cycle.findData(project.load_cycle)))
        self.cycle.blockSignals(False)
        for box, value in (
            (self.plasticity, project.plasticity),
            (self.large, project.large_deformation),
        ):
            box.blockSignals(True)
            box.setChecked(value)
            box.blockSignals(False)
        repeated = project.load_cycle != "none" or harmonic
        for w in (
            self.surface_label,
            self.surface_box,
            self.reliability_label,
            self.reliability_box,
        ):
            w.setVisible(repeated)
        for combo, value in (
            (self.surface, project.fatigue_surface),
            (self.reliability, project.fatigue_reliability),
        ):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, combo.findData(value)))
            combo.blockSignals(False)
        for w in (self.n_modes, self.speed, self.speed_unit):
            w.blockSignals(True)
        self.n_modes.setValue(project.n_modes)
        hz = project.operating_frequency
        self.speed.set_unit(self.speed_unit.currentText(), shown=False)
        self.speed.setValue(hz * 60 if self.speed_unit.currentText() == "rpm" else hz)
        for w in (self.n_modes, self.speed, self.speed_unit):
            w.blockSignals(False)
        self.harmonic_box.setVisible(project.analysis == AnalysisKind.HARMONIC)
        for w in (self.damping, self.f_min, self.f_max):
            w.blockSignals(True)
        self.damping.setValue(project.damping_ratio * 100)
        self.f_min.setValue(project.harmonic_range[0])
        self.f_max.setValue(project.harmonic_range[1])
        for w in (self.damping, self.f_min, self.f_max):
            w.blockSignals(False)
        self.target_box.setVisible(
            project.analysis in (AnalysisKind.STATIC, AnalysisKind.BUCKLING, AnalysisKind.HARMONIC)
        )
        pack = standards.effective_pack(project)
        values = {
            "ductile": pack.target_ductile,
            "brittle": pack.target_brittle,
            "buckling": pack.target_buckling,
        }
        self.target_default.blockSignals(True)
        self.target_default.setChecked(not project.target_overrides)
        self.target_default.blockSignals(False)
        for key, spin in self.targets.items():
            spin.blockSignals(True)
            spin.setValue(values[key])
            spin.setEnabled(bool(project.target_overrides))
            shown = (key == "buckling") == (project.analysis == AnalysisKind.BUCKLING)
            spin.setVisible(shown)
            self._target_form.labelForField(spin).setVisible(shown)
            spin.blockSignals(False)
        self._show_status(project, pack)
        t = theme.current()
        lines = []
        checks = self.app.checks()
        for ok, text, step in checks:
            if ok:
                lines.append(f"<span style='color:{t.ok}'>✔</span> {html.escape(text)}")
                continue
            link = (
                f" <a href='{step}' style='color:{t.accent}'>{tr('고치러 가기')}</a>"
                if step is not None
                else ""
            )
            lines.append(f"<span style='color:{t.fail}'>✘</span> <b>{html.escape(text)}</b>{link}")
        self.checklist.setText("<br>".join(lines))
        self.run.setEnabled(all(ok for ok, _, _ in checks))
        # how big the run is, once there is a mesh to tell from
        mesh = self.app.mesh
        self.estimate.parentWidget().setVisible(mesh is not None and project is not None)
        if mesh is None or project is None:
            self.estimate.setVisible(False)
        else:
            from kstruct.fem.carried import analysis_project
            from kstruct.fem.estimate import solve_estimate

            text, warning = solve_estimate(analysis_project(project), mesh)
            colour = t.warn if warning else t.muted
            self.estimate.setText(f"<span style='color:{colour}'>{text}</span>")
            self.estimate.setVisible(True)

    def _show_status(self, project, pack) -> None:
        """What the folded settings are, beside their titles."""
        words = []
        if project.load_cycle != "none" and project.analysis == AnalysisKind.STATIC:
            words.append(tr("반복 하중"))
        if project.plasticity:
            words.append(tr("항복 뒤까지"))
        if project.large_deformation:
            words.append(tr("큰 변형"))
        strength = project.analysis == AnalysisKind.STATIC
        self.static_box.set_status(" · ".join(words) if words and strength else tr("쓰지 않음"))
        if project.analysis == AnalysisKind.BUCKLING:
            shown = f"{pack.target_buckling:g}"
        else:
            mats = standards.project_materials(project)
            used = [mats[p.material_id] for p in project.parts if p.material_id in mats]
            values = sorted({pack.target(m) for m in used} or {pack.target_ductile})
            shown = " / ".join(f"{v:g}" for v in values)
        self.target_box.set_status(
            shown
            if project.target_overrides
            else tr("{value} ({pack})", value=shown, pack=tr_data(pack.label))
        )

    def _kind_changed(self) -> None:
        self.app.project.analysis = self.kinds.checkedButton().property("kind")
        self.changed.emit()
        self.refresh()

    def _nonlinear_changed(self) -> None:
        project = self.app.project
        project.plasticity = self.plasticity.isChecked()
        project.large_deformation = self.large.isChecked()
        self.changed.emit()
        self.refresh()

    def _cycle_changed(self) -> None:
        self.app.project.load_cycle = self.cycle.currentData()
        self.changed.emit()
        self.refresh()

    def _fatigue_changed(self) -> None:
        project = self.app.project
        project.fatigue_surface = self.surface.currentData()
        project.fatigue_reliability = self.reliability.currentData()
        self.changed.emit()

    def _targets_changed(self) -> None:
        project = self.app.project
        if self.target_default.isChecked():
            project.target_overrides = {}
        else:
            project.target_overrides = {k: spin.value() for k, spin in self.targets.items()}
        self.changed.emit()
        self.refresh()

    def _show_thermal(self, project) -> None:
        self.thermal_box.setVisible(project.analysis == AnalysisKind.THERMAL)
        over_time = project.thermal_duration > 0
        temperature = quantity(system_of(project), "temperature")
        widgets = (self.transient, self.duration, self.duration_unit, self.initial)
        for w in widgets:
            w.blockSignals(True)
        self.transient.setChecked(over_time)
        shown = self.duration.value() * self.duration_unit.currentData()
        if over_time and not math.isclose(shown, project.thermal_duration, rel_tol=1e-9):
            # (another value than the boxes hold: do not change the unit under the typing)
            seconds = project.thermal_duration
            unit = 2 if seconds >= 3600 and seconds % 3600 == 0 else 1 if seconds >= 60 else 0
            self.duration_unit.setCurrentIndex(unit)
            self.duration.setValue(seconds / self.duration_unit.currentData())
        elif not over_time and self.duration.value() <= 1:
            self.duration_unit.setCurrentIndex(1)
            self.duration.setValue(10)  # a sensible start: 10 minutes
        self.duration.set_unit(DURATION_UNITS[self.duration_unit.currentIndex()], shown=False)
        self.initial.setSuffix(f" {temperature.unit}")
        self.initial.show_exact(project.initial_temperature, temperature)
        for w in widgets:
            w.blockSignals(False)
        for w in (self.duration_label, self.duration_row, self.initial_label, self.initial):
            w.setVisible(over_time)

    def _thermal_changed(self) -> None:
        project = self.app.project
        temperature = quantity(system_of(project), "temperature")
        duration = (
            self.duration.value() * self.duration_unit.currentData()
            if self.transient.isChecked()
            else 0.0
        )
        if not same(duration, project.thermal_duration):
            project.thermal_duration = duration
        project.initial_temperature = self.initial.exact(temperature)
        self._show_thermal(project)
        self.changed.emit()
        self.refresh()

    def _harmonic_changed(self) -> None:
        project = self.app.project
        project.damping_ratio = self.damping.value() / 100
        project.harmonic_range = (self.f_min.value(), self.f_max.value())
        self.changed.emit()
        self.refresh()  # the checklist looks at the range

    def _modal_changed(self) -> None:
        project = self.app.project
        project.n_modes = self.n_modes.value()
        v = self.speed.value()
        project.operating_frequency = v / 60 if self.speed_unit.currentText() == "rpm" else v
        self.changed.emit()

    def guide(self) -> tuple[str, str]:
        if self.progress.isVisibleTo(self.job_row):
            return "todo", tr("계산하고 있습니다. 끝나면 결과가 자동으로 열립니다.")
        if self.app.result is not None:
            return "done", tr("해석이 끝났습니다. '결과 보기'를 누르세요.")
        missing = sum(not ok for ok, _, _ in self.app.checks())
        if missing:
            return "warn", tr(
                "아직 채울 것이 {n}가지 있습니다. ✘ 표시 옆의 '고치러 가기'를 누르세요.",
                n=missing,
            )
        return "todo", tr("준비가 끝났습니다. '해석 시작'(F5)을 누르세요.")

    def show_message(self, text: str) -> None:
        """Progress or outcome of a run, beside the start button."""
        self.status.setText(text)
        self.app.update_footer()

    def set_progress(self, frac: float | None, msg: str = "") -> None:
        busy = frac is not None
        self.progress.setVisible(busy)
        self.run.setEnabled(not busy)
        self.cancel.setVisible(busy)
        if busy:
            self.progress.setValue(int(frac * 100))
        self.show_message(msg)


# --- 7. results -----------------------------------------------------------------------


FIELD_LABELS = [
    ("vm", N_("응력 (폰 미세스)")),
    ("fos", N_("안전율")),
    ("disp", N_("변형량 (합계)")),
    ("ux", N_("변형량 X")),
    ("uy", N_("변형량 Y")),
    ("uz", N_("변형량 Z")),
    ("p1", N_("최대 주응력 (인장)")),
]
# one-click buttons above the list of everything that can be shown
QUICK_FIELDS = [
    ("fos", N_("안전율")),
    ("vm", N_("응력")),
    ("disp", N_("변형")),
    ("temp", N_("온도")),
]
SCALE_LABELS = [
    ("auto", N_("자동 확대")),
    ("true", N_("실제 크기")),
    ("custom", N_("배율 직접")),
    ("none", N_("변형 안 보기")),
]


class ResultStep(StepPanel):
    def __init__(self, app: MainWindow) -> None:
        super().__init__(app, tr("7. 결과"), "step.result")
        self.card = QFrame()
        self.card.setObjectName("verdictCard")
        card = QVBoxLayout(self.card)
        self.card_title = QLabel()
        self.card_title.setTextFormat(Qt.TextFormat.RichText)
        self.card_title.setWordWrap(True)
        self.gauge = SafetyGauge()
        self.card_body = QLabel()
        self.card_body.setWordWrap(True)
        card.addWidget(self.card_title)
        card.addWidget(self.gauge)
        card.addWidget(self.card_body)
        self.add(with_help(self.card, "result.verdict"))
        # what to change (report.advice), right under the verdict
        self.advice = QLabel()
        self.advice.setWordWrap(True)
        self.advice.setTextFormat(Qt.TextFormat.RichText)
        self.add(self.advice)

        self.quick_fields = Chips()
        self.quick_fields.chosen.connect(
            lambda key: self.field.setCurrentIndex(self.field.findData(key))
        )
        self.add(self.quick_fields)
        form = QFormLayout()
        self.case = QComboBox()
        self.case.currentIndexChanged.connect(app.select_case)
        self.case_label = QLabel(tr("하중 케이스"))
        self.case_box = with_help(self.case, "result.case")
        form.addRow(self.case_label, self.case_box)
        self.field = QComboBox()
        for key, label in FIELD_LABELS:
            self.field.addItem(tr(label), key)
        self.field.currentIndexChanged.connect(self._field_changed)
        form.addRow(tr("보기"), with_help(self.field, "result.field"))
        self.scale = QComboBox()
        for key, label in SCALE_LABELS:
            self.scale.addItem(tr(label), key)
        self.scale.currentIndexChanged.connect(self._scale_changed)
        form.addRow(tr("변형"), with_help(self.scale, "result.scale"))
        self.scale_factor = UnitSpinBox()
        self.scale_factor.setRange(0.1, 1e7)
        self.scale_factor.setDecimals(1)
        self.scale_factor.setPrefix("× ")
        self.scale_factor.setValue(100.0)
        self.scale_factor.valueChanged.connect(lambda _v: app.show_result())
        self.scale_factor_row = with_help(self.scale_factor, "result.scale")
        form.addRow("", self.scale_factor_row)
        self.scale_factor_row.setVisible(False)
        self.mode = QComboBox()
        self.mode.currentIndexChanged.connect(app.show_result)
        self.mode_label = QLabel(tr("진동 모드"))
        self.mode_box = with_help(self.mode, "result.mode")
        form.addRow(self.mode_label, self.mode_box)
        self.freq = QComboBox()
        self.freq.currentIndexChanged.connect(self._frequency_chosen)
        self.freq_label = QLabel(tr("진동수"))
        self.freq_box = with_help(self.freq, "result.frequency")
        form.addRow(self.freq_label, self.freq_box)
        self.scale_note = _hint("")
        form.addRow("", self.scale_note)
        # the finer display settings fold away: the verdict and its reasons come first
        more = QFormLayout()
        self.animate = QCheckBox(tr("움직임 보기 (애니메이션)"))
        self.animate.toggled.connect(app.viewer.set_animated)
        more.addRow("", self.animate)
        self.markers = QCheckBox(tr("최대·최소 위치 표시"))
        self.markers.setChecked(True)
        self.markers.toggled.connect(lambda _on: app.show_result())
        more.addRow("", with_help(self.markers, "result.markers"))
        self.range_manual = QCheckBox(tr("색 범위 직접 정하기"))
        self.range_manual.toggled.connect(self._range_toggled)
        more.addRow("", with_help(self.range_manual, "result.range"))
        self._range_for: tuple | None = None  # what the typed range belongs to
        self.range_min, self.range_max = UnitSpinBox(), UnitSpinBox()
        for spin in (self.range_min, self.range_max):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(3)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda _v: app.show_result())
        self.range_row = _row(
            QLabel(tr("최소")), self.range_min, QLabel(tr("최대")), self.range_max
        )
        more.addRow("", self.range_row)
        self.range_row.setVisible(False)
        self.colorblind = QCheckBox(tr("색각 이상에도 잘 보이는 색"))
        self.colorblind.setChecked(app.viewer.colorblind)
        self.colorblind.toggled.connect(app.set_colorblind)
        more.addRow("", with_help(self.colorblind, "result.colorblind"))
        self.clip = QCheckBox(tr("단면 보기 (안쪽 값)"))
        self.clip.toggled.connect(self._clip_changed)
        self.clip_axis = QComboBox()
        for label in (tr("X 방향으로 자르기"), tr("Y 방향으로 자르기"), tr("Z 방향으로 자르기")):
            self.clip_axis.addItem(label)
        self.clip_axis.currentIndexChanged.connect(lambda _i: app.show_result())
        self.clip_pos = QSlider(Qt.Orientation.Horizontal)
        self.clip_pos.setRange(1, 99)
        self.clip_pos.setValue(50)
        self.clip_pos.valueChanged.connect(lambda _v: app.show_result())
        more.addRow("", with_help(self.clip, "result.clip"))
        self.clip_row = _row(self.clip_axis, self.clip_pos)
        more.addRow("", self.clip_row)
        self.clip_row.setVisible(False)
        box = QWidget()
        box.setLayout(form)
        self.add(box)
        self.curve = ResponseCurve()
        self.curve.picked.connect(app.select_frequency)
        self.curve_box = with_help(self.curve, "result.response")
        self.add(self.curve_box)
        self.set_frequencies(None)
        self.probe = _hint(tr("결과 위를 클릭하면 그 위치의 값을 보여줍니다."))
        self.add(self.probe)

        self.summary_box = Section(tr("부품별 결과"), "result.details", opened=True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary_box.add(self.summary)
        self.add(self.summary_box)
        self.notes_box = Section(tr("알아둘 점"), "result.notes", opened=True)
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setTextFormat(Qt.TextFormat.RichText)
        self.notes_box.add(self.notes)
        self.hotspot = QPushButton(tr("응력 특이점·'특이점 제외' 값이란?"))
        self.hotspot.setFlat(True)
        self.hotspot.clicked.connect(lambda: HelpDialog("result.hotspot", self.window()).exec())
        self.notes_box.add(self.hotspot)
        self.add(self.notes_box)

        display = Section(tr("표시 설정 더 보기"), "result.display")
        self.more_toggle, self.more = display.header, display.body
        display.content.addLayout(more)
        self.add(display)

        # is the mesh fine enough? (solve once more on the next finer one and compare)
        self.mesh_check_box = Section(tr("이 결과를 믿어도 될까? (메시 확인)"), "result.mesh_check")
        self.mesh_check_box.add(
            _hint(
                tr(
                    "한 단계 세밀한 메시로 다시 풀어, 안전율과 변형이 거의 같은지 비교합니다. "
                    "거의 같으면 메시는 충분합니다."
                )
            )
        )
        self.mesh_check = QPushButton(tr("다시 풀어 비교하기"))
        self.mesh_check.clicked.connect(app.check_mesh)
        self.mesh_check_box.add(self.mesh_check)
        self.mesh_check_text = _hint("")
        self.mesh_check_text.setTextFormat(Qt.TextFormat.RichText)
        self.mesh_check_box.add(self.mesh_check_text)
        self.cancel = QPushButton(tr("취소"))
        self.cancel.setVisible(False)
        self.cancel.clicked.connect(app.cancel_job)
        self.mesh_check_box.add(self.cancel)
        self.add(self.mesh_check_box)

        # compare with a result kept as the reference (before / after a design change)
        self.compare_box = Section(tr("바꾸기 전과 비교"), "result.compare")
        compare = self.compare_box.content
        self.pin = QPushButton(tr("이 결과를 비교 기준으로"))
        self.pin.clicked.connect(app.pin_reference)
        compare.addWidget(self.pin)
        self.compare_text = QLabel()
        self.compare_text.setWordWrap(True)
        self.compare_text.setTextFormat(Qt.TextFormat.RichText)
        compare.addWidget(self.compare_text)
        self.compare_diff = QCheckBox(tr("기준과의 차이를 색으로 보기"))
        self.compare_diff.toggled.connect(lambda on: app.set_compare_view("diff" if on else None))
        compare.addWidget(self.compare_diff)
        self.compare_ref = QCheckBox(tr("기준 결과를 화면에 보기"))
        self.compare_ref.toggled.connect(lambda on: app.set_compare_view("ref" if on else None))
        compare.addWidget(self.compare_ref)
        self.add(self.compare_box)

        # what if the part were made of another material (no new analysis when exact)
        self.trial_box = Section(tr("다른 재료라면?"), "result.material_trial")
        trial = self.trial_box.content
        self.trial_material = QComboBox()
        trial.addWidget(self.trial_material)
        self.trial_run = QPushButton(tr("이 재료로 판정해 보기"))
        self.trial_run.clicked.connect(lambda: app.try_material(self.trial_material.currentData()))
        self.trial_keep = QPushButton(tr("이 재료로 확정"))
        self.trial_keep.clicked.connect(app.keep_trial_material)
        trial.addWidget(_row(self.trial_run, self.trial_keep))
        self.add(self.trial_box)

        # (the report button stands in the window's footer, MainWindow._build_side)
        self.report = _primary(QPushButton(tr("보고서 저장 (PDF)")))
        self.report.setToolTip(topic("result.report").short)
        self.report.clicked.connect(app.save_report)
        export = QPushButton(tr("표·ParaView로 내보내기…"))
        export.clicked.connect(app.export_result)
        self.add(with_help(export, "result.export"))
        self.layout_.addStretch(1)
        disclaimer = _hint(topic("result.disclaimer").short)
        disclaimer.setProperty("role", "disclaimer")
        self.add(with_help(disclaimer, "result.disclaimer"))

    def set_checking(self, on: bool) -> None:
        """While the mesh check runs."""
        self.mesh_check.setEnabled(not on)
        self.cancel.setVisible(on)

    def set_fields(self, fields: list[tuple[str, str]]) -> None:
        """Repopulate the field selector for the current result type, keeping the choice."""
        current = self.field.currentData()
        self.field.blockSignals(True)
        self.field.clear()
        for key, label in fields:
            self.field.addItem(tr_data(label), key)  # N_ texts, or already translated
        self.field.setCurrentIndex(max(0, self.field.findData(current)))
        self.field.blockSignals(False)
        keys = [key for key, _ in fields]
        self.quick_fields.set_options([(tr(t), k) for k, t in QUICK_FIELDS if k in keys])
        self.quick_fields.setVisible(len(keys) > 1 and any(k in keys for k, _ in QUICK_FIELDS))
        self.quick_fields.set_current(self.field.currentData())

    def set_cases(self, labels: list[str] | None, current: int = 0) -> None:
        visible = bool(labels) and len(labels) > 1
        self.case_box.setVisible(visible)
        self.case_label.setVisible(visible)
        self.case.blockSignals(True)
        self.case.clear()
        for text in labels or []:
            self.case.addItem(text)
        if labels:
            self.case.setCurrentIndex(min(current, len(labels) - 1))
        self.case.blockSignals(False)

    def set_frequencies(self, options: list[tuple[str, float]] | None, current: int = 0) -> None:
        """Vibration response: the frequencies to look at (label, Hz) and the response
        curve; None hides both."""
        visible = bool(options)
        for w in (self.freq_box, self.freq_label, self.curve_box):
            w.setVisible(visible)
        self.freq.blockSignals(True)
        self.freq.clear()
        for label, hz in options or []:
            self.freq.addItem(label, hz)
        if options:
            self.freq.setCurrentIndex(min(current, len(options) - 1))
        self.freq.blockSignals(False)

    def _frequency_chosen(self, index: int) -> None:
        if index >= 0:
            self.app.select_frequency(self.freq.itemData(index))

    def set_modes(self, frequencies, labels: list[str] | None = None, title=None) -> None:
        """Fill the mode selector (vibration / buckling modes, or the moments of a
        transient heat run); None hides it."""
        visible = frequencies is not None
        self.mode_box.setVisible(visible)
        self.mode_label.setVisible(visible)
        self.mode_label.setText(tr("진동 모드") if title is None else tr_data(title))
        if not visible:
            return
        current = max(0, self.mode.currentIndex())
        self.mode.blockSignals(True)
        self.mode.clear()
        for i, f in enumerate(frequencies):
            text = (
                labels[i]
                if labels
                else tr("{i}차: {f:,.1f} Hz ({rpm:,.0f} rpm)", i=i + 1, f=f, rpm=f * 60)
            )
            self.mode.addItem(text, i)
        self.mode.setCurrentIndex(min(current, len(frequencies) - 1))
        self.mode.blockSignals(False)

    def _field_changed(self) -> None:
        self.quick_fields.set_current(self.field.currentData())
        self.app.show_result()  # drops a typed colour range (manual_range)

    def _scale_changed(self) -> None:
        custom = self.scale.currentData() == "custom"
        if custom and not self.scale_factor_row.isVisible():
            # start from what the automatic scale showed
            auto = self.app.deformation_scale("auto")
            if auto > 0:
                self.scale_factor.blockSignals(True)
                self.scale_factor.setValue(float(f"{auto:.2g}"))
                self.scale_factor.blockSignals(False)
        self.scale_factor_row.setVisible(custom)
        self.app.show_result()

    def _range_toggled(self, on: bool) -> None:
        if on:
            self.more_toggle.setChecked(True)
        self.range_row.setVisible(on)
        self.app.show_result()

    def manual_range(self, what: tuple) -> tuple[float, float] | None:
        """(min, max) of the colour scale typed by the user, in display units. `what` is
        shown now (field, unit, …): a range typed for something else is dropped, or 60 MPa
        would go on as 60 psi or 60 °C."""
        if self.range_manual.isChecked() and what != self._range_for:
            self.range_manual.blockSignals(True)
            self.range_manual.setChecked(False)
            self.range_manual.blockSignals(False)
            self.range_row.setVisible(False)
        self._range_for = what
        if not self.range_manual.isChecked():
            return None
        lo, hi = self.range_min.value(), self.range_max.value()
        return (lo, hi) if hi > lo else None

    def guide(self) -> tuple[str, str]:
        verdict = getattr(self.app.summary, "verdict", None)
        if verdict in (standards.Verdict.WARN, standards.Verdict.FAIL):
            return "warn", tr(
                "빨간 곳이 가장 약합니다. '개선 방법'을 보고 앞 단계로 돌아가 바꾼 뒤 다시 "
                "해석해 보세요."
            )
        return "done", tr("결과를 확인하고, 필요하면 아래 단추로 보고서를 저장하세요.")

    def show_notes(self, notes: list[str], singular: bool) -> None:
        """What to know when reading the result; `singular`: offer the explanation of
        stress singularities, which one of the notes is about."""
        self.notes.setText("<br>".join(f"• {html.escape(n)}" for n in notes))
        self.notes_box.set_status(tr("{n}개", n=len(notes)))
        self.hotspot.setVisible(singular)
        self.notes_box.setVisible(bool(notes))

    def show_range(self, lo: float, hi: float) -> None:
        """Put the automatic colour range into the boxes (as the starting point)."""
        for spin, v in ((self.range_min, lo), (self.range_max, hi)):
            spin.blockSignals(True)
            spin.setValue(v)
            spin.blockSignals(False)

    def _clip_changed(self, on: bool) -> None:
        if on:
            self.more_toggle.setChecked(True)  # the section controls are in there
        self.clip_row.setVisible(on)
        self.animate.setEnabled(not on)
        if on:
            self.animate.setChecked(False)
        self.app.show_result()

    def clip_fraction(self) -> tuple[int, float] | None:
        """(axis index, 0..1 position along it) when the section view is on."""
        if not self.clip.isChecked():
            return None
        return self.clip_axis.currentIndex(), self.clip_pos.value() / 100.0

    def field_key(self) -> str:
        return self.field.currentData()

    def scale_key(self) -> str:
        return self.scale.currentData()
