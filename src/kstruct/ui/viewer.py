"""3D viewer: CAD faces (pick / multi-select / annotate), FE mesh, and result contours."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCursor, QKeySequence
from PySide6.QtWidgets import QMenu, QToolBar, QToolButton, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from scipy.spatial import cKDTree
from vtkmodules.vtkCommonCore import VTK_FONT_FILE
from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkSelectionNode
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkHardwareSelector

from kstruct.fem.mesh import FEMesh
from kstruct.geometry import tessellate
from kstruct.geometry.face_info import similar_faces, tangent_faces
from kstruct.geometry.tessellate import bounding_diagonal
from kstruct.i18n import N_, tr
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind, Project

PART_COLORS = ["#9fb4c7", "#c7b29f", "#a8c79f", "#c79fbf", "#9fc7c3", "#c7c39f"]
SELECT_COLOR = "#ffd23f"
HIGHLIGHT_COLOR = "#38c6f4"  # faces of the list entry under the mouse
PROBLEM_COLOR = "#e5484d"  # parts / faces an error message is about
TRANSLUCENT_OPACITY = 0.3
FIXTURE_COLORS = {
    FixtureKind.FIXED: "#2e9e5b",
    FixtureKind.ROLLER: "#2aa1b3",
    FixtureKind.PIN: "#7b5cc4",
    FixtureKind.DISPLACEMENT: "#3c6fd6",
    FixtureKind.ELASTIC: "#8bb04a",
}
LOAD_COLOR = "#e8743b"
BOLT_COLOR = "#4a4f57"
CLICK_TOLERANCE_PX = 4  # press/release further apart than this is a rotate, not a click

# standard views: (name, label, shortcut); the shortcuts follow the numeric keypad habit of
# CAD programs (1 front, 3 right, 7 top, Ctrl for the opposite side, 0 isometric)
VIEWS = [
    ("iso", N_("등각 보기"), "0"),
    ("front", N_("앞에서 보기"), "1"),
    ("back", N_("뒤에서 보기"), "Ctrl+1"),
    ("right", N_("오른쪽에서 보기"), "3"),
    ("left", N_("왼쪽에서 보기"), "Ctrl+3"),
    ("top", N_("위에서 보기"), "7"),
    ("bottom", N_("아래에서 보기"), "Ctrl+7"),
]

# Netgen TRI6 (mid nodes on edges 12, 02, 01) -> VTK quadratic triangle (01, 12, 20)
_TRI6_TO_VTK = [0, 1, 2, 5, 3, 4]
# Netgen TET10 mid nodes 4..9 on edges 01 02 03 12 13 23 -> VTK quadratic tetra 01 12 20 03 13 23
_TET10_TO_VTK = [0, 1, 2, 3, 4, 7, 5, 6, 8, 9]
# a TET10 split into 8 linear tets (corners + mid nodes m01=4 m02=5 m03=6 m12=7 m13=8 m23=9):
# four corner tets and the central octahedron cut along the m02-m13 diagonal
_TET10_SUBTETS = [
    (0, 4, 5, 6),
    (4, 1, 7, 8),
    (5, 7, 2, 9),
    (6, 8, 9, 3),
    (5, 8, 4, 6),
    (5, 8, 6, 9),
    (5, 8, 9, 7),
    (5, 8, 7, 4),
]


# colour maps readable with red-green colour blindness (prefs.colorblind)
COLORBLIND_MAPS = {
    "turbo": "cividis",
    "inferno": "cividis",
    "magma": "cividis",
    "YlOrRd": "cividis",
    "RdYlGn": "RdYlBu",
}


@dataclass
class ResultField:
    values: np.ndarray  # (N,) per node
    title: str  # scalar bar title, with unit
    cmap: str = "turbo"
    clim: tuple[float, float] | None = None
    unit: str = ""
    extreme: str = "max"  # which end to mark: "max", "min", "both" or "none"


class ModelViewer(QWidget):
    selection_changed = Signal(list)  # list[FaceRef]
    probed = Signal(str)  # text describing the value under the cursor in result mode
    notice = Signal(str)  # one-line message for the status bar

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # Always interactive: PYVISTA_OFF_SCREEN=true (set by headless CI actions) would
        # otherwise leave plotter.iren as None and break picking.
        self.plotter = QtInteractor(self, off_screen=False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_strip())
        layout.addWidget(self.plotter, 1)

        from kstruct.ui import theme

        self._theme = theme.current()
        self.plotter.set_background(self._theme.viewer_bottom, top=self._theme.viewer_top)
        self.plotter.add_axes()
        self.plotter.enable_anti_aliasing("ssaa")

        self._project: Project | None = None
        self._meshes: dict[int, pv.PolyData] = {}
        self._actors: dict[int, list] = {}
        self._actor_part: dict[str, int] = {}  # vtk actor address -> part id
        self._hidden: set[int] = set()  # parts left out of the analysis (step 1)
        self._view_hidden: set[int] = set()  # parts only hidden on screen (isolate / hide)
        self._translucent: set[int] = set()  # see-through parts, clicks pass through them
        self._see_through = False  # every part see-through (clicks still hit them)
        self._selection: list[FaceRef] = []
        self._face_colors: dict[FaceRef, str] = {}
        self._highlight: list[FaceRef] = []
        self._problem_parts: set[int] = set()
        self._problem_faces: list[FaceRef] = []
        self._box_mode = False
        self._measure_mode = False
        self._measure_points: list[np.ndarray] = []
        self._measure_actors: list = []
        self.measure_message = ""  # what the last measuring click found
        self._overlay: list = []  # arrows etc.
        self._mesh_actor = None
        self._result_actor = None
        self._result_extras: list = []
        self._result_points: np.ndarray | None = None
        self._result_tree: cKDTree | None = None
        self._result_field: ResultField | None = None
        self._probe_actor = None
        self.colorblind = False  # use COLORBLIND_MAPS for results
        self.markers: list = []  # (label, position, value) shown on the current result
        self._selection_enabled = True
        self._press_pos: tuple[int, int] | None = None
        self._right_pos: tuple[int, int] | None = None

        # deformation animation: surface points = base + factor(t) * delta
        self._anim_surface: pv.PolyData | None = None
        self._anim_base: np.ndarray | None = None
        self._anim_delta: np.ndarray | None = None
        self._anim_symmetric = False  # modes swing both ways, static loads go 0 -> 1
        self._anim_phase = 0.0
        self._animated = False
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(40)
        self._anim_timer.timeout.connect(self._anim_step)

        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.0005)
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        self.plotter.iren.add_observer("RightButtonPressEvent", self._on_right_press)
        self.plotter.iren.add_observer("RightButtonReleaseEvent", self._on_right_release)

    # --- view strip ----------------------------------------------------------------

    def _build_strip(self) -> QToolBar:
        """Thin bar above the 3D view: standard views, see-through, selection helpers."""
        from kstruct.ui.help import topic

        strip = QToolBar()
        strip.setObjectName("viewStrip")
        strip.setMovable(False)
        strip.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        strip.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

        def act(text, slot, key, shortcut=None, checkable=False) -> QAction:
            a = QAction(text, self)
            a.setToolTip(topic(key).short)
            a.setCheckable(checkable)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
                a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
                self.addAction(a)  # shortcuts work while the menu is closed
            a.triggered.connect(slot)
            return a

        self.view_actions: dict[str, QAction] = {}
        views = QMenu(self)
        for name, label, shortcut in VIEWS:
            a = act(tr(label), lambda _=False, n=name: self.set_view(n), "view.views", shortcut)
            views.addAction(a)
            self.view_actions[name] = a
        views.addSeparator()
        self.show_all_action = act(tr("모든 부품 다시 보이기"), self.show_all_parts, "view.isolate")
        views.addAction(self.show_all_action)
        button = QToolButton()
        button.setText(tr("보기 ▾"))
        button.setToolTip(topic("view.views").short)
        button.setMenu(views)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        strip.addWidget(button)
        # (here rather than in the window's tool bar, which overflowed at 1280 px on Windows)
        self.fit_action = act(tr("화면 맞춤"), self.fit, "view.fit", "F")
        strip.addAction(self.fit_action)
        self.see_through_action = act(
            tr("반투명"), self.set_see_through, "view.see_through", checkable=True
        )
        strip.addAction(self.see_through_action)
        self.measure_action = act(
            tr("측정"), self.set_measure_mode, "view.measure", "M", checkable=True
        )
        strip.addAction(self.measure_action)
        self._select_separator = strip.addSeparator()
        self.box_action = act(
            tr("영역 선택"), self.set_box_mode, "view.box_select", "B", checkable=True
        )
        self.similar_action = act(tr("같은 크기 모두"), self.select_similar, "view.similar", "S")
        self.tangent_action = act(tr("이어진 면"), self.select_tangent, "view.tangent", "T")
        self.clear_action = act(
            tr("선택 해제"), self.clear_selection, "view.clear_selection", "Esc"
        )
        self._select_actions = [
            self.box_action,
            self.similar_action,
            self.tangent_action,
            self.clear_action,
        ]
        for a in self._select_actions:
            strip.addAction(a)
        self.strip = strip
        return strip

    @property
    def selection_enabled(self) -> bool:
        return self._selection_enabled

    @selection_enabled.setter
    def selection_enabled(self, on: bool) -> None:
        """Face picking is on in the steps that attach things to faces (3, 4, 5)."""
        self._selection_enabled = on
        self._select_separator.setVisible(on)
        for a in self._select_actions:
            a.setVisible(on)
            a.setEnabled(on)
        if not on and self._box_mode:
            self.set_box_mode(False)

    def set_view(self, name: str) -> None:
        p = self.plotter
        {
            "iso": p.view_isometric,
            "front": p.view_xz,
            "back": lambda: p.view_xz(negative=True),
            "right": p.view_yz,
            "left": lambda: p.view_yz(negative=True),
            "top": p.view_xy,
            "bottom": lambda: p.view_xy(negative=True),
        }[name]()
        p.render()

    def set_see_through(self, on: bool) -> None:
        self._see_through = bool(on)
        self.see_through_action.setChecked(self._see_through)
        self._apply_visibility()
        self.plotter.render()

    def isolate_part(self, part_id: int) -> None:
        """Show only this part (on screen only: the analysis still uses every part)."""
        self._view_hidden = set(self._actors) - {part_id}
        self._apply_visibility()
        self.plotter.render()

    def hide_part_view(self, part_id: int) -> None:
        self._view_hidden.add(part_id)
        self._apply_visibility()
        self.plotter.render()

    def set_part_translucent(self, part_id: int, on: bool) -> None:
        (self._translucent.add if on else self._translucent.discard)(part_id)
        self._apply_visibility()
        self.plotter.render()

    def show_all_parts(self) -> None:
        self._view_hidden.clear()
        self._translucent.clear()
        self._apply_visibility()
        self.plotter.render()

    @property
    def view_hidden(self) -> set[int]:
        return set(self._view_hidden)

    def _apply_visibility(self) -> None:
        # see-through parts use plain alpha blending: depth peeling looks slightly better
        # but leaves the renderer in a state where box selection returns hidden faces
        cad = self._result_actor is None
        for part_id, actors in self._actors.items():
            visible = cad and part_id not in self._hidden and part_id not in self._view_hidden
            for actor in actors:
                actor.SetVisibility(visible)
            body = actors[0]
            translucent = self._see_through or part_id in self._translucent
            body.prop.opacity = TRANSLUCENT_OPACITY if translucent else 1.0
            body.SetPickable(part_id not in self._translucent)
        self.show_all_action.setEnabled(bool(self._view_hidden or self._translucent))

    # --- CAD model -----------------------------------------------------------------

    def apply_theme(self, t) -> None:
        """Recolour the background, the part edges and the scalar bar text (ui.theme.Theme)."""
        self._theme = t
        self.plotter.set_background(t.viewer_bottom, top=t.viewer_top)
        for actors in self._actors.values():
            if len(actors) > 1:
                actors[1].prop.color = t.viewer_text
        for bar in self.plotter.scalar_bars.values():
            for prop in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty()):
                prop.SetColor(*pv.Color(t.viewer_text).float_rgb)
        self.plotter.render()

    def set_project(self, project: Project) -> None:
        """Swap in another project object with the same parts (undo/redo) without
        rebuilding the scene."""
        self._project = project

    def load_project(self, project: Project) -> None:
        self.plotter.clear_actors()
        self._measure_actors = []  # cleared with the scene
        self._measure_points = []
        self._project = project
        self._meshes.clear()
        self._actors.clear()
        self._actor_part.clear()
        self._hidden.clear()
        self._view_hidden.clear()
        self._translucent.clear()
        self._selection.clear()
        self._face_colors.clear()
        self._highlight.clear()
        self._problem_parts.clear()
        self._problem_faces.clear()
        self._overlay.clear()
        self._result_extras.clear()
        self._mesh_actor = self._result_actor = self._probe_actor = None
        for part in project.parts:
            mesh = tessellate(part.shape)
            # per-cell colors, so highlighting recolors cells instead of overlaying a
            # coincident mesh (which z-fights)
            mesh.cell_data["rgb"] = np.zeros((mesh.n_cells, 3), dtype=np.uint8)
            body = self.plotter.add_mesh(
                mesh, scalars="rgb", rgb=True, ambient=0.35, diffuse=0.7, specular=0.2
            )
            edges = self.plotter.add_mesh(
                # faces are tessellated separately, so their boundaries are exactly the B-rep edges
                mesh.extract_feature_edges(
                    boundary_edges=True,
                    feature_edges=False,
                    manifold_edges=False,
                    non_manifold_edges=False,
                ),
                color=self._theme.viewer_text,
                line_width=1.5,
                pickable=False,
            )
            self._meshes[part.id] = mesh
            self._actors[part.id] = [body, edges]
            self._actor_part[_address(body)] = part.id
        self._apply_visibility()
        self._repaint()
        self.plotter.reset_camera()
        self.plotter.view_isometric()

    def set_part_visible(self, part_id: int, visible: bool) -> None:
        (self._hidden.discard if visible else self._hidden.add)(part_id)
        self._apply_visibility()
        self.plotter.render()

    def fit(self) -> None:
        self.plotter.reset_camera()
        self.plotter.render()

    @property
    def selection(self) -> list[FaceRef]:
        return list(self._selection)

    def set_selection(self, refs: list[FaceRef]) -> None:
        self._selection = list(dict.fromkeys(refs))
        self._repaint()
        self.selection_changed.emit(self.selection)

    def clear_selection(self) -> None:
        if self._box_mode:
            self.set_box_mode(False)
        if self._selection:
            self.set_selection([])

    def set_highlight(self, refs: list[FaceRef]) -> None:
        """Show which faces a list entry is about (painted under the selection)."""
        refs = list(refs)
        if refs != self._highlight:
            self._highlight = refs
            self._repaint()

    def mark_problem(self, parts=(), faces=()) -> None:
        """Paint the parts / faces an error message is about; cleared by clear_problem."""
        self._problem_parts = set(parts)
        self._problem_faces = list(faces)
        self._repaint()

    def clear_problem(self) -> None:
        if self._problem_parts or self._problem_faces:
            self._problem_parts.clear()
            self._problem_faces.clear()
            self._repaint()

    def _expand_selection(self, finder, empty_message: str) -> None:
        if not self._selection:
            self.notice.emit(empty_message)
            return
        found = list(self._selection)
        for ref in self._selection:
            shape = self._project.part(ref.part_id).shape
            found += [FaceRef(ref.part_id, i) for i in finder(shape, ref.face_index)]
        added = len(dict.fromkeys(found)) - len(self._selection)
        self.set_selection(found)
        self.notice.emit(tr("면 {n}개를 더 선택했습니다.", n=added))

    def select_similar(self) -> None:
        """Add every face of the same kind and size (all holes of one diameter)."""
        self._expand_selection(
            similar_faces, tr("먼저 면을 하나 클릭한 다음 '같은 크기 모두'를 누르세요.")
        )

    def select_tangent(self) -> None:
        """Add the faces joined smoothly to the selection (fillets, split holes)."""
        self._expand_selection(
            tangent_faces, tr("먼저 면을 하나 클릭한 다음 '이어진 면'을 누르세요.")
        )

    def annotate(self, fixtures: list[Fixture], loads: list[Load], bolts=()) -> None:
        """Color fixture/load/bolt faces and draw load arrows."""
        self._face_colors.clear()
        for b in bolts:
            self._face_colors[b.hole_a] = BOLT_COLOR
            self._face_colors[b.hole_b] = BOLT_COLOR
        for fx in fixtures:
            for ref in fx.faces:
                self._face_colors[ref] = FIXTURE_COLORS[fx.kind]
        for ld in loads:
            for ref in ld.faces:
                self._face_colors[ref] = LOAD_COLOR
        for actor in self._overlay:
            self.plotter.remove_actor(actor)
        self._overlay.clear()
        if self._project is not None:
            for ld in loads:
                self._draw_load_arrow(ld)
        self._repaint()

    def _face_center_normal(self, refs: list[FaceRef]) -> tuple[np.ndarray, np.ndarray]:
        centers, normals, areas = [], [], []
        for ref in refs:
            mesh = self._meshes[ref.part_id]
            cells = mesh.extract_cells(mesh.cell_data["face_id"] == ref.face_index)
            surf = cells.extract_surface(algorithm="dataset_surface").compute_normals(
                cell_normals=True, point_normals=False, auto_orient_normals=False
            )
            sizes = surf.compute_cell_sizes(length=False, volume=False)["Area"]
            centers.append((surf.cell_centers().points * sizes[:, None]).sum(0))
            normals.append((surf.cell_data["Normals"] * sizes[:, None]).sum(0))
            areas.append(sizes.sum())
        c = np.sum(centers, axis=0) / sum(areas)
        n = np.sum(normals, axis=0)
        return c, n / (np.linalg.norm(n) or 1.0)

    def _draw_load_arrow(self, load: Load) -> None:
        diag = max(bounding_diagonal(p.shape) for p in self._project.parts)
        length = 0.15 * diag
        if load.kind == LoadKind.GRAVITY:
            center = np.mean([m.center for m in self._meshes.values()], axis=0)
            direction = np.asarray(load.vector, dtype=float)
        elif load.kind == LoadKind.REMOTE and load.faces and load.point is not None:
            # the arrow at the point the force acts on, and a line to the faces
            face_center, _ = self._face_center_normal(load.faces)
            center = np.asarray(load.point, dtype=float)
            direction = np.asarray(load.vector, dtype=float)
            link = pv.Line(face_center, center)
            self._overlay.append(
                self.plotter.add_mesh(link, color=LOAD_COLOR, line_width=2, pickable=False)
            )
        elif load.kind == LoadKind.MOMENT and load.faces:
            # moment vector as a double-headed arrow (engineering convention)
            center, _ = self._face_center_normal(load.faces)
            direction = np.asarray(load.vector, dtype=float)
            norm = np.linalg.norm(direction)
            if norm == 0:
                return
            direction = direction / norm
            for back in (0.0, 0.25):
                tip = pv.Arrow(
                    start=center + direction * length * back,
                    direction=direction,
                    scale=0.75 * length,
                )
                self._overlay.append(self.plotter.add_mesh(tip, color=LOAD_COLOR, pickable=False))
            return
        elif load.kind in (LoadKind.FORCE, LoadKind.PRESSURE, LoadKind.BEARING) and load.faces:
            center, normal = self._face_center_normal(load.faces)
            if load.kind == LoadKind.PRESSURE:
                direction = -normal * np.sign(load.magnitude or 1)
            else:
                direction = np.asarray(load.vector, dtype=float)
        elif load.kind in (LoadKind.TORQUE, LoadKind.CENTRIFUGAL) and load.point is not None:
            # the rotation axis, drawn through the stored point
            center = np.asarray(load.point, dtype=float)
            direction = np.asarray(load.vector, dtype=float) * np.sign(load.magnitude or 1)
            norm = np.linalg.norm(direction)
            if norm == 0:
                return
            direction = direction / norm
            line = pv.Line(center - direction * length, center + direction * length)
            self._overlay.append(
                self.plotter.add_mesh(line, color=LOAD_COLOR, line_width=3, pickable=False)
            )
        else:
            return
        norm = np.linalg.norm(direction)
        if norm == 0:
            return
        direction = direction / norm
        arrow = pv.Arrow(start=center - direction * length, direction=direction, scale=length)
        self._overlay.append(self.plotter.add_mesh(arrow, color=LOAD_COLOR, pickable=False))

    def _repaint(self) -> None:
        selected = set(self._selection)
        for part_id, mesh in self._meshes.items():
            rgb = mesh.cell_data["rgb"]
            base = PROBLEM_COLOR if part_id in self._problem_parts else None
            rgb[:] = pv.Color(base or PART_COLORS[part_id % len(PART_COLORS)]).int_rgb
            face_id = mesh.cell_data["face_id"]
            layers = [
                (self._face_colors.items()),
                ((ref, PROBLEM_COLOR) for ref in self._problem_faces),
                ((ref, HIGHLIGHT_COLOR) for ref in self._highlight),
                ((ref, SELECT_COLOR) for ref in selected),
            ]
            for layer in layers:
                for ref, color in layer:
                    if ref.part_id == part_id:
                        rgb[face_id == ref.face_index] = pv.Color(color).int_rgb
            rgb.VTKObject.Modified()
        self.plotter.render()

    # --- FE mesh -------------------------------------------------------------------

    def show_mesh(self, mesh: FEMesh | None) -> None:
        if self._mesh_actor is not None:
            self.plotter.remove_actor(self._mesh_actor)
            self._mesh_actor = None
        if mesh is not None:
            surf = _surface_grid(mesh, mesh.nodes).extract_surface(
                algorithm="dataset_surface", nonlinear_subdivision=0
            )
            self._mesh_actor = self.plotter.add_mesh(
                surf,
                style="wireframe",
                color=self._theme.viewer_text,
                line_width=0.6,
                pickable=False,
            )
        self.plotter.render()

    # --- results -------------------------------------------------------------------

    def show_result(
        self,
        mesh: FEMesh,
        displacement: np.ndarray,
        field: ResultField,
        scale: float,
        symmetric: bool = False,
        clip: tuple | None = None,
        markers: bool = True,
    ):
        """clip: (normal, origin) keeps the half of the model on the normal's side and
        shows the interior values on the cut face (no deformation animation).
        markers: label where the field is largest / smallest (field.extreme)."""
        self.clear_result(render=False)
        points = mesh.nodes + scale * displacement
        if clip is not None:
            surf = section_surface(mesh, points, field.values, *clip)
            self._anim_surface = None
        else:
            grid = _surface_grid(mesh, points)
            grid.point_data["value"] = field.values
            surf = grid.extract_surface(algorithm="dataset_surface", nonlinear_subdivision=2)
            # subdivision is linear in the node coordinates, so the undeformed surface has
            # the same topology and animation can interpolate point positions directly
            base = _surface_grid(mesh, mesh.nodes).extract_surface(
                algorithm="dataset_surface", nonlinear_subdivision=2
            )
            self._anim_surface = surf
            self._anim_base = np.array(base.points)
            self._anim_delta = np.array(surf.points) - self._anim_base
        self._anim_symmetric = symmetric
        self._anim_phase = 0.0
        cmap = COLORBLIND_MAPS.get(field.cmap, field.cmap) if self.colorblind else field.cmap
        self._result_actor = self.plotter.add_mesh(
            surf,
            scalars="value",
            cmap=cmap,
            clim=field.clim,
            smooth_shading=True,
            scalar_bar_args={
                "title": field.title,
                "vertical": True,
                "position_x": 0.88,
                "position_y": 0.15,
                "height": 0.7,
                "fmt": "%.3g",
                "color": self._theme.viewer_text,
            },
        )
        _use_korean_font(self.plotter.scalar_bars[field.title])
        # undeformed outline for reference
        outline = (
            _surface_grid(mesh, mesh.nodes)
            .extract_surface(algorithm="dataset_surface")
            .extract_feature_edges(45)
        )
        self._result_extras.append(
            self.plotter.add_mesh(outline, color="#8894a2", line_width=1, pickable=False)
        )
        boundary = np.arange(mesh.n_nodes) if clip is not None else np.unique(mesh.tris)
        self._result_points = boundary
        self._result_tree = cKDTree(points[boundary])
        self._result_field = field
        if markers and field.extreme != "none":
            if clip is not None:  # what is on screen: the kept half and its cut face
                where, values = np.asarray(surf.points), np.asarray(surf.point_data["value"])
            else:  # nodal values (the subdivided surface can overshoot them)
                where, values = points[boundary], field.values[boundary]
            self._add_extremes(where, values, field)
        self._apply_visibility()
        for actor in self._overlay:
            actor.SetVisibility(False)
        if self._animated and self._anim_surface is not None:
            self._anim_timer.start()
        self.plotter.render()

    def extremes(self, where: np.ndarray, values: np.ndarray, field: ResultField) -> list:
        """[(label, position, value)] of the marked ends of the field."""
        out = []
        if len(values) == 0:
            return out
        if field.extreme in ("max", "both"):
            i = int(np.argmax(values))
            out.append((tr("최대"), where[i], float(values[i])))
        if field.extreme in ("min", "both"):
            i = int(np.argmin(values))
            out.append((tr("최소"), where[i], float(values[i])))
        return out

    def _add_extremes(self, where: np.ndarray, values: np.ndarray, field: ResultField) -> None:
        marks = self.extremes(where, values, field)
        self.markers = marks
        if not marks:
            return
        actor = self.plotter.add_point_labels(
            [m[1] for m in marks],
            [f"{label} {value:.4g} {field.unit}".rstrip() for label, _, value in marks],
            point_size=14,
            point_color=self._theme.viewer_text,
            font_size=13,
            shape_opacity=0.8,
            always_visible=True,
            pickable=False,
        )
        _label_font(actor)
        self._result_extras.append(actor)

    def shutdown(self) -> None:
        """Release the OpenGL render window (the main window is closing).

        Without this every closed window keeps its GL context alive; under software
        OpenGL (Xvfb / Mesa in CI) a test run that opens dozens of windows crashes in
        render().
        """
        self._anim_timer.stop()
        self.plotter.close()

    def set_animated(self, on: bool) -> None:
        self._animated = on
        if on and self._result_actor is not None and self._anim_surface is not None:
            self._anim_timer.start()
        else:
            self._anim_timer.stop()
            if self._anim_surface is not None:
                self._anim_surface.points = self._anim_base + self._anim_delta
                self.plotter.render()

    def _anim_step(self) -> None:
        if self._anim_surface is None:
            return
        self._anim_phase += 0.2
        if self._anim_symmetric:
            factor = np.sin(self._anim_phase)
        else:
            factor = 0.5 * (1 - np.cos(self._anim_phase))
        self._anim_surface.points = self._anim_base + factor * self._anim_delta
        self.plotter.render()

    def clear_result(self, render: bool = True) -> None:
        self._anim_timer.stop()
        self._anim_surface = None
        if self._result_actor is not None:
            self.plotter.remove_actor(self._result_actor)
            self.plotter.remove_scalar_bar()
            self._result_actor = None
        for actor in self._result_extras:
            self.plotter.remove_actor(actor)
        self._result_extras.clear()
        if self._probe_actor is not None:
            self.plotter.remove_actor(self._probe_actor)
            self._probe_actor = None
        self._result_field = None
        self.markers = []
        self._apply_visibility()
        for actor in self._overlay:
            actor.SetVisibility(True)
        if render:
            self.plotter.render()

    def _probe(self, x: int, y: int) -> None:
        if not self._picker.Pick(x, y, 0, self.plotter.renderer):
            return
        if self._picker.GetActor() is None or _address(self._picker.GetActor()) != _address(
            self._result_actor
        ):
            return
        pos = np.array(self._picker.GetPickPosition())
        _, i = self._result_tree.query(pos)
        node = self._result_points[i]
        value = self._result_field.values[node]
        if self._probe_actor is not None:
            self.plotter.remove_actor(self._probe_actor)
        self._probe_actor = self.plotter.add_point_labels(
            [pos],
            [f"{value:.4g} {self._result_field.unit}"],
            point_size=12,
            point_color="#e8743b",
            font_size=14,
            shape_opacity=0.85,
            always_visible=True,
            pickable=False,
        )
        self.probed.emit(f"{self._result_field.title}: {value:.4g} {self._result_field.unit}")
        self.plotter.render()

    # --- mouse ---------------------------------------------------------------------

    def _on_press(self, *_args) -> None:
        self._press_pos = self.plotter.iren.get_event_position()

    def _on_release(self, *_args) -> None:
        pos = self.plotter.iren.get_event_position()
        if self._press_pos is None:
            return
        moved = np.hypot(pos[0] - self._press_pos[0], pos[1] - self._press_pos[1])
        self._press_pos = None
        if moved > CLICK_TOLERANCE_PX:
            return
        if self._result_actor is not None:
            self._probe(*pos)
            return
        if self._measure_mode:
            self._measure_click(*pos)
            return
        if not self.selection_enabled:
            return
        ref = self._pick(*pos)
        additive = bool(self.plotter.iren.interactor.GetControlKey())
        if additive and ref is not None:
            if ref in self._selection:
                self._selection.remove(ref)
            else:
                self._selection.append(ref)
            self.set_selection(self._selection)
        else:
            self.set_selection([ref] if ref is not None else [])

    def _on_right_press(self, *_args) -> None:
        self._right_pos = self.plotter.iren.get_event_position()

    def _on_right_release(self, *_args) -> None:
        pos = self.plotter.iren.get_event_position()
        start, self._right_pos = self._right_pos, None
        if start is None or np.hypot(pos[0] - start[0], pos[1] - start[1]) > CLICK_TOLERANCE_PX:
            return  # a right-drag zooms
        if self._result_actor is not None or self._project is None:
            return
        ref = self._pick(*pos)
        # after VTK has finished with the event: a modal menu inside its callback can
        # leave the interactor style mid-gesture
        QTimer.singleShot(0, lambda: self._context_menu(ref))

    def context_menu_actions(self, ref: FaceRef | None) -> list[tuple[str, object]]:
        """(label, callback) pairs of the right-click menu over a part (None: empty spot)."""
        items: list[tuple[str, object]] = []
        if ref is not None:
            pid = ref.part_id
            items.append((tr("이 부품만 보기"), lambda: self.isolate_part(pid)))
            items.append((tr("이 부품 숨기기 (화면에서만)"), lambda: self.hide_part_view(pid)))
            items.append((tr("반투명 (클릭이 통과)"), lambda: self.set_part_translucent(pid, True)))
            if self._selection_enabled:
                if ref not in self._selection:
                    items.append((tr("이 면 선택"), lambda: self.set_selection([ref])))
                items.append((tr("같은 크기 면 모두 선택"), self._menu_select(ref, True)))
                items.append((tr("이어진 면 선택"), self._menu_select(ref, False)))
        if self._view_hidden or self._translucent:
            items.append((tr("모든 부품 다시 보이기"), self.show_all_parts))
        return items

    def _menu_select(self, ref: FaceRef, similar: bool):
        def run():
            if ref not in self._selection:
                self.set_selection([ref])
            (self.select_similar if similar else self.select_tangent)()

        return run

    def _context_menu(self, ref: FaceRef | None) -> None:
        items = self.context_menu_actions(ref)
        if not items:
            return
        menu = QMenu(self)
        for label, callback in items:
            menu.addAction(label, callback)
        menu.exec(QCursor.pos())

    # --- measuring -------------------------------------------------------------------

    def set_measure_mode(self, on: bool) -> None:
        """Clicks measure instead of selecting: the face under the cursor (area, hole
        diameter and axis) and, from the second click, the distance between the last two
        points."""
        on = bool(on)
        self.measure_action.setChecked(on)
        if on == self._measure_mode:
            return
        self._measure_mode = on
        if on and self._box_mode:
            self.set_box_mode(False)
        self._clear_measure()
        if on:
            self.notice.emit(
                tr("측정: 면을 클릭하면 면적·지름을, 두 점을 차례로 클릭하면 거리를 알려 줍니다.")
            )
        self.plotter.render()

    def _clear_measure(self) -> None:
        for actor in self._measure_actors:
            self.plotter.remove_actor(actor)
        self._measure_actors = []
        self._measure_points = []
        self.measure_message = ""

    def measure_at(self, ref: FaceRef, point) -> str:
        """One measuring click at `point` on face `ref`: describe the face, and the
        distance from the previous point (a third click starts over)."""
        from kstruct.geometry.measure import distance_text, face_text
        from kstruct.geometry.tessellate import faces_of
        from kstruct.units import system_of

        system = system_of(self._project)
        point = np.asarray(point, dtype=float)
        if len(self._measure_points) >= 2:
            self._clear_measure()
        self._measure_points.append(point)
        face = faces_of(self._project.part(ref.part_id).shape)[ref.face_index]
        n = len(self._measure_points)
        text = tr("점 {n}: {face}", n=n, face=face_text(face, system, point))
        self._measure_actors.append(
            self.plotter.add_point_labels(
                [point],
                [str(n)],
                point_size=10,
                point_color="#e8743b",
                font_size=13,
                shape_opacity=0.85,
                always_visible=True,
                pickable=False,
            )
        )
        if n == 2:
            first = self._measure_points[0]
            self._measure_actors.append(
                self.plotter.add_mesh(
                    pv.Line(first, point), color="#e8743b", line_width=3, pickable=False
                )
            )
            text = distance_text(first, point, system) + " · " + text
        self.measure_message = text
        self.notice.emit(text)
        self.plotter.render()
        return text

    def _measure_click(self, x: int, y: int) -> None:
        ref = self._pick(x, y)
        if ref is None:
            return
        self.measure_at(ref, self._picker.GetPickPosition())

    # --- box selection ---------------------------------------------------------------

    def set_box_mode(self, on: bool) -> None:
        """Left-drag draws a rectangle and selects the visible faces inside it (Ctrl adds
        to the selection); rotating is off meanwhile (middle button pans, wheel zooms)."""
        on = bool(on) and self._selection_enabled
        if on and self._measure_mode:
            self.set_measure_mode(False)
        if on == self._box_mode:
            self.box_action.setChecked(on)
            return
        self._box_mode = on
        self.box_action.setChecked(on)
        iren = self.plotter.iren
        if on:
            self.plotter.enable_rubber_band_2d_style()
            style = iren.interactor.GetInteractorStyle()
            style.AddObserver("SelectionChangedEvent", self._box_selected)
            self.notice.emit(
                tr("영역 선택: 끌어서 사각형을 그리면 보이는 면이 선택됩니다. Ctrl을 누르면 추가.")
            )
        else:
            self.plotter.enable_trackball_style()

    def _box_selected(self, style, _event) -> None:
        (x0, y0), (x1, y1) = style.GetStartPosition(), style.GetEndPosition()
        if abs(x1 - x0) <= CLICK_TOLERANCE_PX and abs(y1 - y0) <= CLICK_TOLERANCE_PX:
            return  # a click: handled by _on_release like any other
        additive = bool(self.plotter.iren.interactor.GetControlKey())
        self.box_select(x0, y0, x1, y1, additive)

    def faces_in_box(self, x0: int, y0: int, x1: int, y1: int) -> list[FaceRef]:
        """Faces with a visible (not hidden behind others) bit inside the rectangle in
        display coordinates (origin bottom left)."""
        selector = vtkHardwareSelector()
        selector.SetRenderer(self.plotter.renderer)
        selector.SetFieldAssociation(vtkDataObject.FIELD_ASSOCIATION_CELLS)
        selector.SetArea(int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)), int(max(y0, y1)))
        # the SSAA render pass garbles the selection colour buffer ("too many props")
        self.plotter.disable_anti_aliasing()
        # render the current state first: an opacity changed since the last frame (parts
        # made see-through and back) otherwise left stale depth, and faces behind showed up
        self.plotter.render()
        try:
            result = selector.Select()
        finally:
            self.plotter.enable_anti_aliasing("ssaa")
        found: list[FaceRef] = []
        if result is None:
            return found
        for i in range(result.GetNumberOfNodes()):
            node = result.GetNode(i)
            prop = node.GetProperties().Get(vtkSelectionNode.PROP())
            part_id = self._actor_part.get(_address(prop)) if prop is not None else None
            ids = node.GetSelectionList()
            if part_id is None or ids is None:
                continue
            cells = np.array([ids.GetValue(j) for j in range(ids.GetNumberOfTuples())], dtype=int)
            face_id = self._meshes[part_id].cell_data["face_id"]
            cells = cells[(cells >= 0) & (cells < len(face_id))]
            found += [FaceRef(part_id, int(f)) for f in np.unique(face_id[cells])]
        return list(dict.fromkeys(found))

    def box_select(self, x0: int, y0: int, x1: int, y1: int, additive: bool = False) -> None:
        found = self.faces_in_box(x0, y0, x1, y1)
        self.set_selection((self._selection if additive else []) + found)
        self.notice.emit(tr("면 {n}개를 선택했습니다.", n=len(self._selection)))

    def _pick(self, x: int, y: int) -> FaceRef | None:
        if not self._picker.Pick(x, y, 0, self.plotter.renderer):
            return None
        actor = self._picker.GetActor()
        part_id = self._actor_part.get(_address(actor)) if actor else None
        cell = self._picker.GetCellId()
        if part_id is None or cell < 0:
            return None
        return FaceRef(part_id, int(self._meshes[part_id].cell_data["face_id"][cell]))


def _surface_grid(mesh: FEMesh, points: np.ndarray) -> pv.UnstructuredGrid:
    tris = mesh.tris[:, _TRI6_TO_VTK]
    cells = np.hstack([np.full((len(tris), 1), 6), tris]).ravel()
    types = np.full(len(tris), pv.CellType.QUADRATIC_TRIANGLE, dtype=np.uint8)
    return pv.UnstructuredGrid(cells, types, points)


def _right_handed(mesh: FEMesh) -> np.ndarray:
    """TET10 connectivity with a positive Jacobian (VTK's convention); Netgen numbers its
    corners the other way round. Swapping corners 1 and 2 also swaps mid nodes 01<->02
    and 13<->23."""
    tets = mesh.tets
    X = mesh.nodes[tets[:, :4]]
    det = np.einsum("ei,ei->e", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))
    flipped = tets[:, [0, 2, 1, 3, 5, 4, 6, 7, 9, 8]]
    return np.where((det < 0)[:, None], flipped, tets)


def volume_grid(mesh: FEMesh, points: np.ndarray) -> pv.UnstructuredGrid:
    """Quadratic tetrahedra in VTK order (for VTU export)."""
    tets = _right_handed(mesh)[:, _TET10_TO_VTK]
    cells = np.hstack([np.full((len(tets), 1), 10), tets]).ravel()
    types = np.full(len(tets), pv.CellType.QUADRATIC_TETRA, dtype=np.uint8)
    return pv.UnstructuredGrid(cells, types, points)


def linear_volume_grid(mesh: FEMesh, points: np.ndarray) -> pv.UnstructuredGrid:
    """Each TET10 as 8 linear tetrahedra: VTK's clip filters handle linear cells
    reliably, and the mid-side node values are kept as vertices."""
    tets = _right_handed(mesh)
    sub = np.concatenate([tets[:, list(t)] for t in _TET10_SUBTETS])
    X = points[sub]
    det = np.einsum("ei,ei->e", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))
    sub = np.where((det < 0)[:, None], sub[:, [0, 2, 1, 3]], sub)
    cells = np.hstack([np.full((len(sub), 1), 4), sub]).ravel()
    types = np.full(len(sub), pv.CellType.TETRA, dtype=np.uint8)
    return pv.UnstructuredGrid(cells, types, points)


def section_surface(
    mesh: FEMesh, points: np.ndarray, values: np.ndarray, normal, origin
) -> pv.PolyData:
    """Surface of the part cut away at a plane (the kept half's outer skin plus the cut
    face), with the nodal field interpolated onto it."""
    grid = linear_volume_grid(mesh, points)
    grid.point_data["value"] = values
    clipped = grid.clip(normal=normal, origin=origin, invert=False)
    return clipped.extract_surface(algorithm="dataset_surface")


def _label_font(actor) -> None:
    """Point labels (add_point_labels) in the bundled font: VTK's own has no Hangul."""
    font = str(resources.files("kstruct.resources").joinpath("fonts/NotoSansKR.ttf"))
    try:
        hierarchy = actor.GetMapper().GetInputAlgorithm()
        prop = hierarchy.GetTextProperty()
        prop.SetFontFamily(VTK_FONT_FILE)
        prop.SetFontFile(font)
    except AttributeError:  # another pyvista layout: keep its font
        pass


def _use_korean_font(scalar_bar) -> None:
    """VTK's built-in fonts have no Hangul; render scalar bar text with the bundled font."""
    font = str(resources.files("kstruct.resources").joinpath("fonts/NotoSansKR.ttf"))
    for prop in (scalar_bar.GetTitleTextProperty(), scalar_bar.GetLabelTextProperty()):
        prop.SetFontFamily(VTK_FONT_FILE)
        prop.SetFontFile(font)


def _address(actor) -> str:
    return actor.GetAddressAsString("vtkActor")
