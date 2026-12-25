"""Step 1's shelf of real things: stock of standard sizes and objects with their usual
weight (geometry/catalog.py), as pictures to click or to drag into the 3D view."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QMimeData, QPointF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from kstruct import standards
from kstruct.geometry import catalog
from kstruct.geometry.catalog import Stock, Thing
from kstruct.i18n import N_, tr, tr_data
from kstruct.ui import theme
from kstruct.ui.help import with_help
from kstruct.ui.unit_spin import UnitSpinBox
from kstruct.ui.widgets import Chips
from kstruct.units import fmt, quantity, system_of

MIME = "application/x-kstruct-item"  # what a picture dragged off the shelf carries
ICON = 56  # px
DRAW_SHARE = 0.06  # s of drawing pictures at a stretch
CELL_WIDTH, CELL_HEIGHT = 90, 100  # px, at least; the columns share the width of the panel

LEG_LENGTH = 700.0  # mm: a table's

DIRECTION_LABELS = {
    "x": N_("눕혀서, X 방향으로"),
    "y": N_("눕혀서, Y 방향으로"),
    "z": N_("세워서 (기둥)"),
}
PLATE_LABELS = {
    "x": N_("눕혀서 (선반·상판)"),
    "y": N_("세워서, 앞을 보게"),
    "z": N_("세워서, 옆을 보게"),
}


def picture(shape, colour: str, line: str, size: int = ICON) -> QPixmap:
    """A small shaded picture of a solid, seen from above and to the side."""
    from kstruct.geometry.tessellate import tessellate

    mesh = tessellate(shape, 1e-2)
    points = np.asarray(mesh.points, dtype=float)
    cells = mesh.faces.reshape(-1, 4)[:, 1:]
    a, b = np.deg2rad(35.0), np.deg2rad(28.0)
    right = np.array([np.cos(a), np.sin(a), 0.0])
    toward = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])  # to the eye
    up = np.cross(toward, right)
    u, v, depth = points @ right, points @ up, points @ toward
    normals = np.cross(
        points[cells[:, 1]] - points[cells[:, 0]], points[cells[:, 2]] - points[cells[:, 0]]
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
    front = normals @ toward > 0
    light = np.clip(normals @ np.array([0.25, -0.45, 0.86]), 0.0, 1.0)

    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    extent = max(float(np.ptp(u)), float(np.ptp(v)), 1e-9)
    k = size * scale * 0.9 / extent
    cu, cv = 0.5 * (u.min() + u.max()), 0.5 * (v.min() + v.max())
    x = size * scale / 2 + (u - cu) * k
    y = size * scale / 2 - (v - cv) * k
    base = QColor(colour)
    order = np.argsort(depth[cells].mean(axis=1))
    for i in order[front[order]]:
        shade = 0.55 + 0.45 * float(light[i])
        fill = QColor.fromRgbF(base.redF() * shade, base.greenF() * shade, base.blueF() * shade)
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(fill, 1.0))  # no hairlines between the triangles
        painter.drawPolygon(QPolygonF([QPointF(x[j], y[j]) for j in cells[i]]))
    # outlines: edges of the faces that are seen from the front
    painter.setPen(QPen(QColor(line), 1.6))
    keys = np.sort(np.stack([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]], 1), axis=2)
    flat = keys.reshape(-1, 2)
    _, inverse, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    border = (counts[inverse.ravel()] == 1).reshape(-1, 3)
    hidden = _covered(points, cells, keys, front, u, v, depth)
    for i in np.flatnonzero(front):
        for e in np.flatnonzero(border[i]):
            if not hidden[i, e]:
                p, q = keys[i, e]
                painter.drawLine(QPointF(x[p], y[p]), QPointF(x[q], y[q]))
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def _covered(points, cells, keys, front, u, v, depth) -> np.ndarray:
    """(n, 3) bool: the middle of the edge lies behind another front triangle."""
    out = np.zeros(keys.shape[:2], dtype=bool)
    t = cells[front]
    ax, ay = u[t[:, 0]], v[t[:, 0]]
    bx, by = u[t[:, 1]] - ax, v[t[:, 1]] - ay
    cx, cy = u[t[:, 2]] - ax, v[t[:, 2]] - ay
    det = bx * cy - by * cx
    good = np.abs(det) > 1e-9
    t, ax, ay, bx, by, cx, cy, det = (z[good] for z in (t, ax, ay, bx, by, cx, cy, det))
    size = max(float(np.ptp(u)), float(np.ptp(v)), 1e-9)
    for i in np.flatnonzero(front):
        for e in range(3):
            p, q = keys[i, e]
            mu, mv, md = 0.5 * (u[p] + u[q]), 0.5 * (v[p] + v[q]), 0.5 * (depth[p] + depth[q])
            s = ((mu - ax) * cy - (mv - ay) * cx) / det
            r = (bx * (mv - ay) - by * (mu - ax)) / det
            inside = (s > 1e-3) & (r > 1e-3) & (s + r < 1 - 1e-3)
            d = depth[t[:, 0]]
            z = d + s * (depth[t[:, 1]] - d) + r * (depth[t[:, 2]] - d)
            out[i, e] = bool(np.any(inside & (z > md + 1e-3 * size)))
    return out


def sample_shape(item: Stock | Thing):
    """What the picture shows: the thing itself, or a short length of the stock."""
    if isinstance(item, Thing):
        return catalog.make_thing(item)
    _, dims = item.sizes[item.default]
    if item.flat:
        return catalog.make_stock(item, (dims[0] * 2.5,), width=item.width, depth=item.depth)
    across = max(dims[:2]) if len(dims) > 1 else dims[0]
    return catalog.make_stock(item, dims, 2.2 * across if item.section != "round" else 6 * across)


class ItemShelf(QWidget):
    """Groups to choose from and the pictures of the chosen one."""

    chosen = Signal(str)  # item id: clicked (or Enter)

    def __init__(self) -> None:
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(6)
        self.groups = Chips([(tr_data(name), gid) for gid, name in catalog.groups()])
        self.groups.chosen.connect(self.show_group)
        box.addWidget(self.groups)
        self.list = _Pictures()
        self.list.itemClicked.connect(
            lambda it: self.chosen.emit(it.data(Qt.ItemDataRole.UserRole))
        )
        box.addWidget(self.list)
        self._icons: dict[tuple[str, str], QIcon] = {}
        blank = QPixmap(ICON, ICON)
        blank.fill(Qt.GlobalColor.transparent)
        self._blank = QIcon(blank)
        self._todo: list[QListWidgetItem] = []
        self._timer = QTimer(self)  # the pictures are drawn after the panel shows
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._draw_next)
        self.show_group(catalog.groups()[0][0])

    def show_group(self, group: str) -> None:
        self.groups.set_current(group)
        items = (
            list(catalog.stock().values())
            if group == "stock"
            else [t for t in catalog.things().values() if t.group == group]
        )
        self.list.clear()
        self._todo = []
        for item in items:
            text = tr_data(item.name)
            if isinstance(item, Thing):
                text = f"{text.split(' (')[0]}\n{item.mass:g} kg"
                tip = tr(
                    "{name}, {mass:g} kg. 클릭하면 놓이고, 3D 화면으로 끌면 원하는 자리에 놓입니다.",
                    name=tr_data(item.name),
                    mass=item.mass,
                )
            else:
                text = text.split(" (")[0]
                tip = tr(
                    "{name}. 클릭하거나 3D 화면으로 끌어 놓은 뒤 규격과 길이를 고릅니다.",
                    name=tr_data(item.name),
                )
            entry = QListWidgetItem(text)
            entry.setData(Qt.ItemDataRole.UserRole, item.id)
            entry.setToolTip(tip)
            entry.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            self.list.addItem(entry)
            icon = self._icons.get((item.id, theme.current().name))
            if icon is not None:
                entry.setIcon(icon)
            else:
                entry.setIcon(self._blank)  # keeps its place: the names do not jump
                self._todo.append(entry)
        self.list.fit()
        if self._todo:
            self._timer.start()

    def _draw_next(self) -> None:
        if not self._todo or not self.isVisible():
            self._timer.stop()
            return
        # a few at a time: one per turn of the event loop waited for a redraw of the 3D
        # view each, and the shelf filled up over seconds
        start = time.perf_counter()
        while self._todo and time.perf_counter() - start < DRAW_SHARE:
            entry = self._todo.pop(0)
            entry.setIcon(self._icon(entry.data(Qt.ItemDataRole.UserRole)))

    def _icon(self, item_id: str) -> QIcon:
        t = theme.current()
        key = (item_id, t.name)
        if key not in self._icons:
            item = catalog.find(item_id)
            if isinstance(item, Thing):
                colour = t.shelf_thing
            else:
                wood = standards.materials()[item.material].category == "wood"
                colour = t.shelf_wood if wood else t.shelf_stock
            self._icons[key] = QIcon(picture(sample_shape(item), colour, t.text))
        return self._icons[key]

    def showEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().showEvent(event)
        if self._todo:
            self._timer.start()

    def refresh_theme(self) -> None:
        self.show_group(self.groups.current())


class _Pictures(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setIconSize(QSize(ICON, ICON))
        self.setUniformItemSizes(True)
        self.setWordWrap(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        # always as high as its rows (fit): the panel around it scrolls, not the list
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mimeData(self, items) -> QMimeData:  # noqa: N802 (Qt override)
        data = QMimeData()
        if items:
            data.setData(MIME, items[0].data(Qt.ItemDataRole.UserRole).encode())
        return data

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self.fit()

    def fit(self) -> None:
        """Columns that fill the width, and as high as the rows."""
        margin = 4  # what the icon view keeps free at the right
        width = max(self.viewport().width() - margin, CELL_WIDTH)
        columns = max(1, width // CELL_WIDTH)
        cell = QSize(width // columns, CELL_HEIGHT)
        self.setGridSize(cell)
        for i in range(self.count()):
            self.item(i).setSizeHint(cell)
        rows = -(-self.count() // columns)
        self.setFixedHeight(rows * cell.height() + 2 * self.frameWidth() + 2)


class StockDialog(QDialog):
    """Size, length, how it lies, material and how many of a piece of stock."""

    def __init__(
        self, app, item: Stock, parent: QWidget | None = None, legs: str | None = None
    ) -> None:
        """legs: name of the board that four pieces, upright, are to carry."""
        super().__init__(parent)
        self.item = item
        self.setWindowTitle(
            tr_data(item.name) if legs is None else tr("다리 달기 — {name}", name=legs)
        )
        self.setMinimumWidth(400)
        self._system = system_of(app.project) if app.project is not None else "SI"
        self._length = quantity(self._system, "length")
        self._materials = standards.project_materials(app.project)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.size = QComboBox()
        for name, dims in item.sizes:
            self.size.addItem(name, dims)
        self.size.setCurrentIndex(item.default)
        form.addRow(
            tr("두께") if item.flat else tr("규격 (mm)"), with_help(self.size, "stock.size")
        )
        self.length = self._spin(item.length)
        self.width_ = self._spin(item.width)
        self.depth = self._spin(item.depth)
        if item.flat:
            form.addRow(tr("가로"), self.width_)
            form.addRow(tr("세로"), self.depth)
        else:
            form.addRow(tr("길이") if legs is None else tr("다리 길이"), self.length)
        self.direction = QComboBox()
        for key, label in (PLATE_LABELS if item.flat else DIRECTION_LABELS).items():
            self.direction.addItem(tr(label), key)
        if legs is None:
            form.addRow(tr("놓는 방향"), with_help(self.direction, "stock.direction"))
        else:
            self.direction.setCurrentIndex(self.direction.findData("z"))
            self.length.show_exact(LEG_LENGTH, self._length)
        self.material = QComboBox()
        for mid, m in self._materials.items():
            self.material.addItem(tr_data(m.name), mid)
        self.material.setCurrentIndex(max(0, self.material.findData(item.material)))
        form.addRow(tr("재료"), self.material)
        self.count = QSpinBox()
        self.count.setRange(1, 20)
        if legs is None:
            form.addRow(tr("개수"), self.count)
        else:
            self.count.setValue(4)
        layout.addLayout(form)
        self.weight = QLabel()
        self.weight.setProperty("role", "hint")
        layout.addWidget(self.weight)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            tr("놓기") if legs is None else tr("네 모서리에 달기")
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for combo in (self.size, self.material):
            combo.currentIndexChanged.connect(self._weigh)
        for spin in (self.length, self.width_, self.depth):
            spin.valueChanged.connect(self._weigh)
        self._weigh()

    def _spin(self, value: float) -> UnitSpinBox:
        spin = UnitSpinBox()
        spin.setRange(0.0, 1e6)
        spin.setDecimals(2)
        spin.setSuffix(f" {self._length.unit}")
        spin.show_exact(value, self._length)
        return spin

    def shape(self):
        return catalog.make_stock(
            self.item,
            self.size.currentData(),
            self.length.exact(self._length),
            self.direction.currentData(),
            self.width_.exact(self._length),
            self.depth.exact(self._length),
        )

    def _weigh(self) -> None:
        from kstruct.geometry.assembly import volume
        from kstruct.geometry.primitives import PrimitiveError

        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        try:
            v = volume(self.shape())
        except PrimitiveError:
            ok.setEnabled(False)
            self.weight.setText(tr("이 크기로는 만들 수 없습니다. 치수를 확인하세요."))
            return
        ok.setEnabled(True)
        mass = v * self._materials[self.material.currentData()].density * 1e3
        self.weight.setText(
            tr("한 개의 무게: 약 {mass}", mass=fmt(self._system, "mass", mass, ".3g"))
        )

    def name(self) -> str:
        """What the part is called: "각관 50×50×2.3"."""
        size = self.size.currentText()
        return f"{tr_data(self.item.name).split(' (')[0]} {size}"
