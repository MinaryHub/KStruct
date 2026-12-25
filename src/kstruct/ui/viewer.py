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
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkHardwareSelector, vtkTextActor

from kstruct.fem.mesh import FEMesh
from kstruct.geometry import tessellate
from kstruct.geometry.assembly import bounds
from kstruct.geometry.face_info import similar_faces, tangent_faces
from kstruct.geometry.tessellate import bounding_diagonal
from kstruct.i18n import N_, tr, tr_data
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind, Project
from kstruct.report.describe import fixture_label, load_label
from kstruct.standards import project_materials
from kstruct.ui import theme

WOOD_COLORS = ["#d8b88a", "#cda976", "#e0c59c"]
PART_COLORS = ["#9fb4c7", "#c7b29f", "#a8c79f", "#c79fbf", "#9fc7c3", "#c7c39f"]
SELECT_COLOR = "#ffd23f"
HIGHLIGHT_COLOR = "#38c6f4"  # faces of the list entry under the mouse
THING_COLOR = "#9aa8d8"  # parts that are only a load (people, boxes)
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
# tags beside loads and fixtures: white text, so darker than the colours they belong to
LOAD_TAG = "#b0451a"
FIXTURE_TAG = "#1d7343"
MARKER_TAG = "#22272e"  # values written on a result
PREVIEW_OPACITY = 0.45  # arrow of a load that has not been added yet
BOLT_COLOR = "#4a4f57"
CLICK_TOLERANCE_PX = 4  # press/release further apart than this is a rotate, not a click
SNAP_PX = 12  # a dragged part snaps to faces / holes / planes within this many pixels
BAR_LEFT = 0.88  # left edge of the colour bar, as a share of the view
GIZMO_PX = 90  # length of the move gizmo's arrows on screen
GIZMO_COLORS = ("#e5484d", "#30a46c", "#3e63dd")  # X, Y, Z (the usual red, green, blue)
RING_RADIUS = 0.72  # turn rings of the gizmo, as a share of the arrow length
TURN_STEP = 15.0  # degrees a ring turns in with snapping on
TURN_PER_PX = 0.5  # degrees per pixel when the ring is seen edge-on
WALL_COLOR = "#c98a4b"  # a wall the parts are attached to (leaning walls: the floor colour)
SUPPORT_COLOR = "#c2459a"  # faces resting on the floor or leaning on a wall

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
    parts_selected = Signal(list)  # list[int]: parts clicked in part mode (step 1)
    part_dragged = Signal(int, object)  # part id, (3,) translation the user dragged it by
    part_turned = Signal(int, object)  # part id, 4x4 world matrix the user turned it by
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

        self._theme = theme.current()
        self.plotter.set_background(self._theme.viewer_bottom, top=self._theme.viewer_top)
        self._axes = self.plotter.add_axes()
        self.plotter.enable_anti_aliasing("ssaa")

        self._project: Project | None = None
        self._meshes: dict[int, pv.PolyData] = {}
        self._actors: dict[int, list] = {}
        self._actor_part: dict[str, int] = {}  # vtk actor address -> part id
        self._shapes: dict[int, object] = {}  # the shape each part's actors were made from
        self._floor_actors: list = []  # the floor and the walls
        self._hidden: set[int] = set()  # parts left out of the analysis (step 1)
        self._view_hidden: set[int] = set()  # parts only hidden on screen (isolate / hide)
        self._translucent: set[int] = set()  # see-through parts, clicks pass through them
        self._see_through = False  # every part see-through (clicks still hit them)
        self._selection: list[FaceRef] = []
        self._face_colors: dict[FaceRef, str] = {}
        # faces on the floor / against a wall (painted, outlined), hidden while dragging
        self._support: dict[FaceRef, str] = {}
        self._support_actors: dict[int, object] = {}  # part id -> outline
        self._support_hidden = False
        self._highlight: list[FaceRef] = []
        self._problem_parts: set[int] = set()
        self._problem_faces: list[FaceRef] = []
        self._box_mode = False
        self._measure_mode = False
        self._measure_points: list[np.ndarray] = []
        self._measure_actors: list = []
        self.measure_message = ""  # what the last measuring click found
        self._overlay: list = []  # arrows, tags etc. of the loads and fixtures
        self._preview: list = []  # the load being set up
        self._mesh_actor = None
        self._result_actor = None
        self._result_extras: list = []
        self._riders: list = []  # (actor, displacement) of the things standing on the result
        self._result_points: np.ndarray | None = None
        self._result_tree: cKDTree | None = None
        self._result_field: ResultField | None = None
        self._probe_actor = None
        self.colorblind = False  # use COLORBLIND_MAPS for results
        self.markers: list = []  # (label, position, value) shown on the current result
        self._selection_enabled = True
        self._pick_mode = "face"  # "part": clicks pick whole parts and drag them (step 1)
        self._part_selection: list[int] = []
        self._looks: tuple[set[int], set[int]] = (set(), set())
        self.snapping = True  # a dragged part snaps to faces, holes, the floor and walls
        self.collisions = True  # a moved part stops where it touches another
        self.landing = True  # a part dragged over another one is put on top of it
        self._bodies: dict[int, tuple] = {}  # part id -> (shape, collide.Body)
        self._gizmo_centre: np.ndarray | None = None
        self._drag: dict | None = None
        self._features: dict[int, tuple] = {}  # part id -> (shape, snap.Features)
        self._press_pos: tuple[int, int] | None = None
        self._right_pos: tuple[int, int] | None = None

        # deformation animation: surface points = base + factor(t) * delta
        self._anim_surface: pv.PolyData | None = None
        self._anim_base: np.ndarray | None = None
        self._anim_delta: np.ndarray | None = None
        self._anim_symmetric = False  # modes swing both ways, static loads go 0 -> 1
        self._anim_phase = 0.0
        self._animated = False
        self._bar_timer = QTimer(self, singleShot=True, interval=0)
        self._bar_timer.timeout.connect(self._place_bar)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(40)
        self._anim_timer.timeout.connect(self._anim_step)

        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.0005)
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        self.plotter.iren.add_observer("RightButtonPressEvent", self._on_right_press)
        self.plotter.iren.add_observer("RightButtonReleaseEvent", self._on_right_release)
        self._build_gizmo()
        # dragging a part (part mode): ahead of the camera style, which then never sees
        # the press (the abort flag stops the remaining observers)
        interactor = self.plotter.iren.interactor
        self._drag_tags = {}
        for event, callback in (
            ("LeftButtonPressEvent", self._drag_press),
            ("MouseMoveEvent", self._drag_move),
            ("LeftButtonReleaseEvent", self._drag_release),
        ):
            self._drag_tags[event] = interactor.AddObserver(event, callback, 10.0)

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
        self._part_tools: list[tuple] = []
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
        self._update_select_actions()
        self._update_gizmo()
        if not on and self._box_mode:
            self.set_box_mode(False)

    @property
    def measuring_enabled(self) -> bool:
        return self.measure_action.isEnabled()

    @measuring_enabled.setter
    def measuring_enabled(self, on: bool) -> None:
        """Off on the result view, where the marks would stand beside the deformed shape."""
        if not on:
            self.set_measure_mode(False)
        self.measure_action.setEnabled(on)

    def _update_select_actions(self) -> None:
        on = self._selection_enabled
        faces = on and self._pick_mode == "face"
        self._select_separator.setVisible(on)
        for a in self._select_actions:
            shown = on if a is self.clear_action else faces
            a.setVisible(shown)
            a.setEnabled(shown)
        self._update_part_tools()
        if not faces and self._box_mode:
            self.set_box_mode(False)

    def add_part_tools(self, tools: list[tuple]) -> None:
        """Commands for the picked part (MainWindow's), in the bar right above the model:
        [(action or button, fits(part) or None)], shown while one part is picked."""
        for tool, fits in tools:
            if isinstance(tool, QAction):
                self.strip.insertAction(self.clear_action, tool)
            else:
                tool = self.strip.insertWidget(self.clear_action, tool)
            self._part_tools.append((tool, fits))
        self._update_part_tools()

    def _update_part_tools(self) -> None:
        on = self._selection_enabled and self._pick_mode == "part"
        on = on and len(self._part_selection) == 1
        part = None
        if on and self._project is not None:
            part = next((p for p in self._project.parts if p.id == self._part_selection[0]), None)
        for a, fits in self._part_tools:
            a.setVisible(part is not None and (fits is None or fits(part)))

    @property
    def pick_mode(self) -> str:
        return self._pick_mode

    @pick_mode.setter
    def pick_mode(self, mode: str) -> None:
        """ "part": a click picks a whole part and a drag moves it (step 1, assembling);
        "face": clicks pick faces (fixtures, loads, mesh refinement, bolt holes)."""
        if mode == self._pick_mode:
            return
        self._pick_mode = mode
        self._part_selection = []
        self._selection = []
        self._update_select_actions()
        self._update_gizmo()
        self._repaint()

    @property
    def selected_parts(self) -> list[int]:
        return list(self._part_selection)

    def select_parts(self, ids: list[int]) -> None:
        ids = [i for i in dict.fromkeys(ids) if i in self._actors]
        if ids == self._part_selection:
            return
        self._part_selection = ids
        self._update_gizmo()
        self._repaint()
        self.parts_selected.emit(list(ids))

    def reveal(self, ids: list[int]) -> None:
        """Show everything when some of these parts lie outside the picture."""
        w, h = self.plotter.render_window.GetSize()
        renderer = self.plotter.renderer
        for i in ids:
            if i not in self._actors:
                continue
            (x0, y0, z0), (x1, y1, z1) = bounds([self._project.part(i).shape])
            for corner in ((x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)):
                renderer.SetWorldPoint(*corner, 1.0)
                renderer.WorldToDisplay()
                x, y, _ = renderer.GetDisplayPoint()
                if not (0 <= x <= w and 0 <= y <= h):
                    self.fit()
                    return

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
            outline = self._support_actors.get(part_id)
            if outline is not None:
                outline.SetVisibility(visible and not self._support_hidden)
            body = actors[0]
            translucent = self._see_through or part_id in self._translucent
            body.prop.opacity = TRANSLUCENT_OPACITY if translucent else 1.0
            body.SetPickable(part_id not in self._translucent)
        self.show_all_action.setEnabled(bool(self._view_hidden or self._translucent))
        if hasattr(self, "_gizmo"):
            self._update_gizmo()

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
        for axis in "XYZ":  # the letters of the small axes: black by default
            caption = getattr(self._axes, f"Get{axis}AxisCaptionActor2D")()
            caption.GetCaptionTextProperty().SetColor(*pv.Color(t.viewer_text).float_rgb)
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
        self._shapes.clear()
        self._hidden.clear()
        self._view_hidden.clear()
        self._translucent.clear()
        self._selection.clear()
        self._part_selection = []
        self._features.clear()
        self._bodies.clear()
        self._gizmo_centre = None
        self._face_colors.clear()
        self._support.clear()
        self._support_actors.clear()
        self._highlight.clear()
        self._problem_parts.clear()
        self._problem_faces.clear()
        self._overlay.clear()
        self._preview.clear()
        self._result_extras.clear()
        self._mesh_actor = self._result_actor = self._probe_actor = None
        self._floor_actors = []
        for part in project.parts:
            self._add_part(part)
        self._apply_visibility()
        self._repaint()
        self.plotter.reset_camera()
        self.plotter.view_isometric()
        # from here on the view is the user's: adding actors (a moved part, arrows, a
        # result) must not reset it (pyvista does until a camera has been "set")
        self.plotter.camera_set = True

    def _add_part(self, part) -> None:
        mesh = tessellate(part.shape)
        # per-cell colors, so highlighting recolors cells instead of overlaying a
        # coincident mesh (which z-fights)
        mesh.cell_data["rgb"] = np.zeros((mesh.n_cells, 3), dtype=np.uint8)
        # (reset_camera=False: a part moved while assembling must not move the view)
        body = self.plotter.add_mesh(
            mesh,
            scalars="rgb",
            rgb=True,
            ambient=0.35,
            diffuse=0.7,
            specular=0.2,
            reset_camera=False,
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
            reset_camera=False,
        )
        self._meshes[part.id] = mesh
        self._actors[part.id] = [body, edges]
        self._actor_part[_address(body)] = part.id
        self._shapes[part.id] = part.shape

    def _remove_part(self, part_id: int) -> None:
        for actor in self._actors.pop(part_id, []):
            self._actor_part.pop(_address(actor), None)
            self.plotter.remove_actor(actor, render=False)
        self._meshes.pop(part_id, None)
        self._shapes.pop(part_id, None)

    def sync_parts(self, project: Project) -> None:
        """Bring the scene in line with the project's parts after parts were moved, added
        or removed (assembly, undo), keeping the camera, colours and visibility."""
        self._project = project
        ids = {p.id for p in project.parts}
        for pid in list(self._actors):
            if pid not in ids:
                self._remove_part(pid)
        for part in project.parts:
            shape = self._shapes.get(part.id)
            if shape is not None and shape.IsEqual(part.shape):
                continue
            self._remove_part(part.id)
            self._add_part(part)
        self._hidden = {p.id for p in project.parts if not p.visible}
        self._selection = [r for r in self._selection if r.part_id in ids]
        self._part_selection = [i for i in self._part_selection if i in ids]
        self._apply_visibility()
        self._update_gizmo()
        self._repaint()

    def set_floor(self, height: float | None, lo=None, hi=None, walls=()) -> None:
        """Draw the floor (a grid on z = height under the parts; None: no floor) and the
        walls (model.Wall: upright grids beside the parts, attached walls in WALL_COLOR)."""
        for actor in self._floor_actors:
            self.plotter.remove_actor(actor, render=False)
        self._floor_actors = []
        colour = self._theme.viewer_text
        if lo is not None:
            lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
            span = max(float(np.max(hi - lo)), 1e-3)
            centre = 0.5 * (lo + hi)
            if height is not None:
                size = 2.0 * max(float(np.max(hi[:2] - lo[:2])), 1e-3)
                plane = pv.Plane(
                    center=(centre[0], centre[1], height),
                    direction=(0, 0, 1),
                    i_size=size,
                    j_size=size,
                    i_resolution=10,
                    j_resolution=10,
                )
                self._add_plane(plane, colour)
            bottom = height if height is not None else lo[2]
            top = max(hi[2], bottom) + 0.5 * span
            for wall in walls:
                other = 1 - wall.axis
                width = 2.0 * max(hi[other] - lo[other], 0.5 * span)
                c = centre.copy()
                c[wall.axis] = wall.position
                c[2] = 0.5 * (bottom + top)
                normal = np.zeros(3)
                normal[wall.axis] = 1.0
                plane = pv.Plane(
                    center=c,
                    direction=normal,
                    i_size=top - bottom,
                    j_size=width,
                    i_resolution=6,
                    j_resolution=10,
                )
                self._add_plane(plane, WALL_COLOR if wall.attached else colour, strong=True)
        self.plotter.render()

    def _add_plane(self, plane, colour, strong: bool = False) -> None:
        self._floor_actors += [
            self.plotter.add_mesh(
                plane,
                color=colour,
                opacity=0.14 if strong else 0.08,
                pickable=False,
                lighting=False,
            ),
            self.plotter.add_mesh(
                plane.extract_all_edges(),
                color=colour,
                opacity=0.35 if strong else 0.25,
                pickable=False,
                lighting=False,
                reset_camera=False,
            ),
        ]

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
        if self._part_selection:
            self.select_parts([])

    def set_support_faces(self, faces) -> None:
        """Show the faces the parts rest with on the floor or against a wall: painted
        and outlined (faces: [(FaceRef, attached wall)])."""
        for actor in self._support_actors.values():
            self.plotter.remove_actor(actor, render=False)
        self._support_actors.clear()
        self._support = {ref: WALL_COLOR if attached else SUPPORT_COLOR for ref, attached in faces}
        self._support_hidden = False
        by_part: dict[int, list] = {}
        for ref, attached in faces:
            by_part.setdefault(ref.part_id, []).append((ref.face_index, attached))
        for part_id, entries in by_part.items():
            mesh = self._meshes.get(part_id)
            if mesh is None:
                continue
            face_id = mesh.cell_data["face_id"]
            edges = []
            for attached in (False, True):
                ids = [i for i, a in entries if a == attached]
                if not ids:
                    continue
                patch = mesh.extract_cells(np.flatnonzero(np.isin(face_id, ids)))
                lines = patch.extract_surface(algorithm="dataset_surface").extract_feature_edges(
                    boundary_edges=True,
                    feature_edges=False,
                    manifold_edges=False,
                    non_manifold_edges=False,
                )
                lines.cell_data["rgb"] = np.tile(
                    pv.Color(WALL_COLOR if attached else SUPPORT_COLOR).int_rgb, (lines.n_cells, 1)
                ).astype(np.uint8)
                edges.append(lines)
            if not edges:
                continue
            merged = edges[0] if len(edges) == 1 else edges[0].merge(edges[1:])
            self._support_actors[part_id] = self.plotter.add_mesh(
                merged,
                scalars="rgb",
                rgb=True,
                line_width=4,
                pickable=False,
                reset_camera=False,
                lighting=False,
                render=False,
            )
        self._apply_visibility()
        self._repaint()

    def _hide_support(self, hidden: bool) -> None:
        if hidden != self._support_hidden:
            self._support_hidden = hidden
            self._apply_visibility()
            self._repaint()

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
        """Color fixture/load/bolt faces, draw load arrows and say what each one is."""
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
        self.preview_load(None)
        if self._project is not None:
            labels = []
            for ld in loads:
                actors, where = self._load_arrow(ld)
                self._overlay += actors
                if where is not None:
                    labels.append((where, load_label(self._project, ld)))
            self._overlay += self._labels(labels, LOAD_TAG)
            labels = []
            for fx in fixtures:
                if fx.faces:  # one word per fixture, on its first face
                    where, _ = self._face_center_normal(fx.faces[:1])
                    labels.append((where, fixture_label(fx)))
            self._overlay += self._labels(labels, FIXTURE_TAG)
        self._repaint()

    def preview_load(self, load: Load | None, label: str = "") -> None:
        """A pale arrow for the load being set up in step 4 (None: nothing)."""
        had = bool(self._preview)
        for actor in self._preview:
            self.plotter.remove_actor(actor)
        self._preview.clear()
        if load is not None and self._project is not None and self._meshes:
            actors, where = self._load_arrow(load, opacity=PREVIEW_OPACITY)
            self._preview += actors
            if where is not None and label:
                self._preview += self._labels([(where, label)], LOAD_TAG)
        if had or self._preview:
            self.plotter.render()

    def _labels(self, items: list[tuple[np.ndarray, str]], colour: str) -> list:
        """Text tags beside points of the model; returns their actors."""
        items = [(where, text) for where, text in items if text]
        if not items:
            return []
        actor = self.plotter.add_point_labels(
            np.array([where for where, _ in items], dtype=float),
            [text for _, text in items],
            font_size=round(13 * theme.text_scale()),
            text_color="white",
            shape_color=colour,
            shape_opacity=0.9,
            margin=4,
            show_points=False,
            always_visible=True,
            pickable=False,
            reset_camera=False,
        )
        _label_font(actor)
        return [actor]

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

    def _load_arrow(self, load: Load, opacity: float = 1.0) -> tuple[list, np.ndarray | None]:
        """Draw a load: (its actors, the point its label belongs to or None)."""
        diag = max(bounding_diagonal(p.shape) for p in self._project.parts)
        length = 0.15 * diag
        actors: list = []

        def draw(mesh, **options) -> None:
            actors.append(
                self.plotter.add_mesh(
                    mesh, color=LOAD_COLOR, opacity=opacity, pickable=False, **options
                )
            )

        if load.kind == LoadKind.GRAVITY:
            # above the middle of what is there, clear of the model
            boxes = np.array([m.bounds for m in self._meshes.values()])
            lo, hi = boxes[:, ::2].min(axis=0), boxes[:, 1::2].max(axis=0)
            center = 0.5 * (lo + hi)
            direction = np.asarray(load.vector, dtype=float)
            norm = np.linalg.norm(direction)
            if norm > 0:
                reach = 0.5 * float(np.abs(direction / norm) @ (hi - lo))
                center = center - direction / norm * (reach + 0.3 * length)
        elif load.kind == LoadKind.REMOTE and load.faces and load.point is not None:
            # the arrow at the point the force acts on, and a line to the faces
            face_center, _ = self._face_center_normal(load.faces)
            center = np.asarray(load.point, dtype=float)
            direction = np.asarray(load.vector, dtype=float)
            draw(pv.Line(face_center, center), line_width=2)
        elif load.kind == LoadKind.MOMENT and load.faces:
            # moment vector as a double-headed arrow (engineering convention)
            center, _ = self._face_center_normal(load.faces)
            direction = np.asarray(load.vector, dtype=float)
            norm = np.linalg.norm(direction)
            if norm == 0:
                return actors, None
            direction = direction / norm
            for back in (0.0, 0.25):
                start = center + direction * length * back
                draw(pv.Arrow(start=start, direction=direction, scale=0.75 * length))
            return actors, center + direction * 1.05 * length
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
                return actors, None
            direction = direction / norm
            draw(pv.Line(center - direction * length, center + direction * length), line_width=3)
        elif load.faces:  # heat conditions: no direction, only the label on the face
            return actors, self._face_center_normal(load.faces[:1])[0]
        else:
            return actors, None
        norm = np.linalg.norm(direction)
        if norm == 0:
            return actors, None
        direction = direction / norm
        draw(pv.Arrow(start=center - direction * length, direction=direction, scale=length))
        return actors, center - direction * 1.05 * length

    def _part_looks(self) -> tuple[set[int], set[int]]:
        """(ids of the parts that are only a load, ids of the wooden parts)."""
        if self._project is None:
            return set(), set()
        table = project_materials(self._project)
        parts = self._project.parts
        wood = {i for i, m in table.items() if m.category == "wood"}
        wooden = {p.id for p in parts if p.material_id in wood}
        return {p.id for p in parts if p.weight_only}, wooden

    def update_looks(self) -> None:
        """After an edit: the colours of the parts follow their material."""
        if self._looks != self._part_looks():
            self._repaint()

    def _repaint(self) -> None:
        selected = set(self._selection)
        things, wooden = self._looks = self._part_looks()
        for part_id, mesh in self._meshes.items():
            rgb = mesh.cell_data["rgb"]
            base = PROBLEM_COLOR if part_id in self._problem_parts else None
            if base is None and part_id in self._part_selection:
                base = SELECT_COLOR
            palette = WOOD_COLORS if part_id in wooden else PART_COLORS
            own = THING_COLOR if part_id in things else palette[part_id % len(palette)]
            rgb[:] = pv.Color(base or own).int_rgb
            face_id = mesh.cell_data["face_id"]
            support = {} if self._support_hidden else self._support
            layers = [
                (support.items()),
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
        riders: list = (),
    ):
        """clip: (normal, origin) keeps the half of the model on the normal's side and
        shows the interior values on the cut face (no deformation animation).
        markers: label where the field is largest / smallest (field.extreme).
        riders: [(part ids, (3,) displacement)] things standing on the model, shown see-through
        and moved along with what they stand on."""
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
                "position_x": BAR_LEFT,
                "position_y": 0.15,
                "height": 0.7,
                "fmt": "%.3g",
                "color": self._theme.viewer_text,
            },
        )
        _use_korean_font(self.plotter.scalar_bars[field.title])
        self._place_bar()
        self._keep_in_view(mesh.nodes, points, 2 * mesh.nodes - points if symmetric else points)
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
        self._riders = []
        for ids, moved in riders if clip is None else ():
            for part_id in ids:
                if part_id not in self._meshes:
                    continue
                actor = self.plotter.add_mesh(
                    self._meshes[part_id].copy(),
                    color=THING_COLOR,
                    opacity=0.45,
                    pickable=False,
                    reset_camera=False,
                )
                actor.SetPosition(*(scale * np.asarray(moved)))
                self._riders.append((actor, scale * np.asarray(moved)))
                self._result_extras.append(actor)
        self._apply_visibility()
        for actor in self._overlay:
            actor.SetVisibility(False)
        if self._animated and self._anim_surface is not None:
            self._anim_timer.start()
        self.plotter.render()

    def _place_bar(self) -> None:
        """The colour bar at the right edge, further in when its title needs the room: the
        title is centred over it, and "Plastic strain (%)" ran out of the view."""
        renderer = self.plotter.renderer
        width = max(renderer.GetSize()[0], 1)
        for title, bar in self.plotter.scalar_bars.items():
            text = vtkTextActor()
            text.SetInput(title)
            text.GetTextProperty().ShallowCopy(bar.GetTitleTextProperty())
            size = [0, 0]
            text.GetSize(renderer, size)
            half = (0.5 * size[0] + 8) / width
            _, bottom = bar.GetPosition()
            bar.SetPosition(max(min(BAR_LEFT, 1.0 - half - 0.5 * bar.GetWidth()), 0.0), bottom)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        if self._result_actor is not None:
            self._bar_timer.start()

    def _in_view(self, points: np.ndarray) -> bool:
        renderer = self.plotter.renderer
        m = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1.0, 1.0
        )
        m = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
        p = np.column_stack([points, np.ones(len(points))]) @ m.T
        ahead = p[:, 3] > 0
        return bool(ahead.all() and (np.abs(p[:, :2]) <= p[:, 3:]).all())

    def _keep_in_view(self, shape: np.ndarray, *reached: np.ndarray) -> None:
        """Step back when the (magnified) movement leaves a view that shows the whole
        model. A view closer than that is the user's: it stays."""
        if self._in_view(shape) and not all(self._in_view(p) for p in reached):
            every = np.vstack([shape, *reached])
            lo, hi = every.min(axis=0), every.max(axis=0)
            self.plotter.renderer.ResetCamera(*np.column_stack([lo, hi]).ravel())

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
            font_size=round(14 * theme.text_scale()),
            text_color="white",
            shape_color=MARKER_TAG,
            shape_opacity=0.9,
            margin=4,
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
        self._bar_timer.stop()
        self.plotter.close()

    def set_animated(self, on: bool) -> None:
        self._animated = on
        if on and self._result_actor is not None and self._anim_surface is not None:
            self._anim_timer.start()
        else:
            self._anim_timer.stop()
            if self._anim_surface is not None:
                self._anim_surface.points = self._anim_base + self._anim_delta
                for actor, moved in self._riders:
                    actor.SetPosition(*moved)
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
        for actor, moved in self._riders:
            actor.SetPosition(*(factor * moved))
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
        self._riders = []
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
            font_size=round(14 * theme.text_scale()),
            text_color="white",
            shape_color=MARKER_TAG,
            shape_opacity=0.9,
            margin=4,
            always_visible=True,
            pickable=False,
        )
        _label_font(self._probe_actor)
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
        if self._pick_mode == "part":
            hit = self._pick_part(*pos)
            self._click_part(hit[0] if hit else None)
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
            if self._selection_enabled and self._pick_mode == "face":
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
        # the SSAA render pass garbles the selection colour buffer ("too many props"),
        # and so may the overlay layer of the gizmo
        self.plotter.disable_anti_aliasing()
        drew = bool(self._gizmo_ren.GetDraw())
        self._gizmo_ren.DrawOff()
        # render the current state first: an opacity changed since the last frame (parts
        # made see-through and back) otherwise left stale depth, and faces behind showed up
        self.plotter.render()
        try:
            result = selector.Select()
        finally:
            self._gizmo_ren.SetDraw(drew)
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

    # --- move gizmo (step 1) ---------------------------------------------------------

    def _build_gizmo(self) -> None:
        """Three arrows on the chosen part, drawn over everything (their own renderer layer
        sharing the camera) and kept the same size on screen."""
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer

        self._gizmo_ren = vtkRenderer()
        self._gizmo_ren.SetLayer(1)
        self._gizmo_ren.InteractiveOff()
        self._gizmo_ren.DrawOff()  # only while the gizmo shows (see _update_gizmo)
        window = self.plotter.ren_win
        window.SetNumberOfLayers(2)
        window.AddRenderer(self._gizmo_ren)
        # ("move", k): arrow along axis k; ("turn", k): ring about axis k
        self._gizmo: dict[tuple[str, int], object] = {}
        for k, colour in enumerate(GIZMO_COLORS):
            arrow = pv.Arrow(
                start=(0.0, 0.0, 0.0),
                direction=np.eye(3)[k],
                tip_length=0.28,
                tip_radius=0.1,
                shaft_radius=0.035,
                scale=1.0,
            )
            ring = pv.ParametricTorus(
                ringradius=RING_RADIUS, crosssectionradius=0.03, u_res=72, v_res=10, w_res=10
            )  # about Z
            if k == 0:
                ring = ring.rotate_y(90.0, inplace=False)
            elif k == 1:
                ring = ring.rotate_x(90.0, inplace=False)
            for kind, shape in (("move", arrow), ("turn", ring)):
                mapper = vtkPolyDataMapper()
                mapper.SetInputData(shape)
                actor = vtkActor()
                actor.SetMapper(mapper)
                actor.GetProperty().SetColor(pv.Color(colour).float_rgb)
                actor.GetProperty().SetAmbient(0.45)
                actor.VisibilityOff()
                self._gizmo_ren.AddActor(actor)
                self._gizmo[kind, k] = actor
        self.plotter.renderer.AddObserver("StartEvent", self._gizmo_follow)

    def _gizmo_follow(self, *_args) -> None:
        """Before every frame: same camera as the scene, same size on screen."""
        self._gizmo_ren.SetActiveCamera(self.plotter.renderer.GetActiveCamera())
        if self._gizmo_centre is None:
            return
        drag = self._drag
        dragging = drag is not None and self._part_selection[:1] == [drag["part"]]
        offset = drag.get("delta", np.zeros(3)) if dragging else np.zeros(3)
        centre = self._gizmo_centre + offset
        size = GIZMO_PX * self.world_per_pixel(centre)
        for actor in self._gizmo.values():
            actor.SetPosition(*centre)
            actor.SetScale(size)

    @property
    def gizmo_visible(self) -> bool:
        return self._gizmo_centre is not None

    def _update_gizmo(self) -> None:
        self._update_part_tools()
        part = None
        if (
            self._pick_mode == "part"
            and self._selection_enabled
            and self._result_actor is None
            and self._project is not None
            and len(self._part_selection) == 1
            and self._part_selection[0] not in self._hidden | self._view_hidden
        ):
            part = next((p for p in self._project.parts if p.id == self._part_selection[0]), None)
        if part is None:
            self._gizmo_centre = None
        else:
            lo, hi = bounds([part.shape])
            self._gizmo_centre = 0.5 * (lo + hi)
        for actor in self._gizmo.values():
            actor.SetVisibility(part is not None)
        # an idle overlay layer still clears the depth buffer every frame, which garbled
        # the box selection's buffers after parts went see-through and back (software GL)
        self._gizmo_ren.SetDraw(part is not None)

    def _pick_gizmo(self, x: int, y: int) -> tuple[str, int] | None:
        """("move", axis) for an arrow, ("turn", axis) for a ring under the position."""
        if self._gizmo_centre is None or not self._picker.Pick(x, y, 0, self._gizmo_ren):
            return None
        actor = self._picker.GetActor()
        return next((k for k, a in self._gizmo.items() if a is actor), None)

    @staticmethod
    def _along(a: np.ndarray, d: np.ndarray, c: np.ndarray, e: np.ndarray) -> float | None:
        """Parameter t of the point c + t e of a line nearest to the ray a + s d."""
        w = c - a
        b, dd = float(d @ e), float(d @ d)
        denom = dd - b * b
        if abs(denom) < 1e-12 * dd:
            return None  # looking along the axis
        return (b * float(d @ w) - dd * float(e @ w)) / denom

    # --- dragging parts (step 1) -----------------------------------------------------

    def _abort(self, event: str) -> None:
        command = self.plotter.iren.interactor.GetCommand(self._drag_tags[event])
        if command is not None:
            command.SetAbortFlag(1)

    def _pick_part(self, x: int, y: int):
        """(part id, picked point) under the display position, or None."""
        if not self._picker.Pick(x, y, 0, self.plotter.renderer):
            return None
        actor = self._picker.GetActor()
        part_id = self._actor_part.get(_address(actor)) if actor else None
        if part_id is None:
            return None
        return part_id, np.array(self._picker.GetPickPosition())

    def _click_part(self, part_id: int | None) -> None:
        additive = bool(self.plotter.iren.interactor.GetControlKey())
        if part_id is None:
            if not additive:
                self.select_parts([])
            return
        if additive:
            ids = [i for i in self._part_selection if i != part_id]
            if part_id not in self._part_selection:
                ids.append(part_id)
            self.select_parts(ids)
        else:
            self.select_parts([part_id])

    def _display_to_world(self, x: float, y: float, z: float) -> np.ndarray:
        ren = self.plotter.renderer
        ren.SetDisplayPoint(x, y, z)
        ren.DisplayToWorld()
        w = np.array(ren.GetWorldPoint())
        return w[:3] / w[3]

    def _world_to_display(self, point) -> np.ndarray:
        """(x, y) in display pixels."""
        ren = self.plotter.renderer
        ren.SetWorldPoint(*np.asarray(point, dtype=float), 1.0)
        ren.WorldToDisplay()
        return np.array(ren.GetDisplayPoint()[:2])

    def _ray(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        a = self._display_to_world(x, y, 0.0)
        b = self._display_to_world(x, y, 1.0)
        return a, b - a

    def world_per_pixel(self, point) -> float:
        ren = self.plotter.renderer
        ren.SetWorldPoint(*np.asarray(point, dtype=float), 1.0)
        ren.WorldToDisplay()
        dx, dy, dz = ren.GetDisplayPoint()
        a = self._display_to_world(dx, dy, dz)
        b = self._display_to_world(dx + 1.0, dy, dz)
        return float(np.linalg.norm(b - a))

    def ground_point(self, x: float, y: float, height: float) -> np.ndarray | None:
        """Where the line of sight through widget position (x, y) (Qt, logical pixels)
        meets the plane z = height; None when it does not (looking away from it)."""
        ratio = self.plotter.devicePixelRatioF()
        a, d = self._ray(x * ratio, (self.plotter.height() - y) * ratio)
        if abs(d[2]) < 1e-9 * max(np.linalg.norm(d), 1e-300):
            return None
        t = (height - a[2]) / d[2]
        return a + t * d if t > 0 else None

    def _part_features(self, part):
        from kstruct.geometry.snap import features

        cached = self._features.get(part.id)
        if cached is not None and cached[0].IsEqual(part.shape):
            return cached[1]
        f = features(part.shape)
        self._features[part.id] = (part.shape, f)
        return f

    def _drag_press(self, *_args) -> None:
        if (
            self._pick_mode != "part"
            or not self._selection_enabled
            or self._project is None
            or self._result_actor is not None
            or self._measure_mode
            or self._box_mode
        ):
            return
        x, y = self.plotter.iren.get_event_position()
        handle = self._pick_gizmo(x, y)
        if handle is not None and handle[0] == "turn":
            self._abort("LeftButtonPressEvent")
            self._start_turn(handle[1], x, y)
            return
        if handle is not None:  # along one arrow of the gizmo
            axis = handle[1]
            a, d = self._ray(x, y)
            e = np.eye(3)[axis]
            t0 = self._along(a, d, self._gizmo_centre, e)
            if t0 is not None:
                self._abort("LeftButtonPressEvent")
                self._drag = {
                    "part": self._part_selection[0],
                    "start": (x, y),
                    "point": self._gizmo_centre.copy(),
                    "axis": e,
                    "t0": t0,
                    "delta": np.zeros(3),
                    "moved": False,
                    "snaps": [],
                    "blocked": False,
                }
                return
        hit = self._pick_part(x, y)
        if hit is None:
            return  # the camera turns
        self._abort("LeftButtonPressEvent")
        part_id, point = hit
        additive = bool(self.plotter.iren.interactor.GetControlKey())
        if not additive and part_id not in self._part_selection:
            self.select_parts([part_id])  # what is dragged is what is chosen (gizmo on it)
        _, d = self._ray(x, y)
        d /= max(np.linalg.norm(d), 1e-300)
        shift = bool(self.plotter.iren.interactor.GetShiftKey())
        # across the floor by default; up and down with Shift (or when looking along the
        # floor, where a horizontal plane would race off to the horizon)
        if shift or abs(d[2]) < 0.2:
            normal = np.array([d[0], d[1], 0.0])
            normal = normal / np.linalg.norm(normal) if np.linalg.norm(normal) > 1e-9 else -d
        else:
            normal = np.array([0.0, 0.0, 1.0])
        lo, hi = bounds([self._project.part(part_id).shape])
        base = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
        self._drag = {
            "part": part_id,
            # its underside follows the cursor over what it can stand on: `reach` is where
            # the middle of the underside shows, seen from the cursor (in pixels)
            "base": base,
            "reach": self._world_to_display(base) - np.array([x, y], dtype=float),
            "start": (x, y),
            "point": point,
            "normal": normal,
            "vertical_only": shift,
            "axis": None,
            "delta": np.zeros(3),
            "moved": False,
            "snaps": [],
            "blocked": False,
        }

    def _drag_move(self, *_args) -> None:
        drag = self._drag
        if drag is None:
            return
        self._abort("MouseMoveEvent")
        x, y = self.plotter.iren.get_event_position()
        if not drag["moved"]:
            sx, sy = drag["start"]
            if np.hypot(x - sx, y - sy) <= CLICK_TOLERANCE_PX:
                return
            drag["moved"] = True
            self._hide_support(True)  # what the part rests on changes as it moves
            if "turn" in drag:
                self._prepare_turn(drag)
            else:
                self._prepare_snap(drag)
        if "turn" in drag:
            self._turn_move(drag, x, y)
            return
        a, d = self._ray(x, y)
        free = None
        if drag["axis"] is not None:
            t = self._along(a, d, drag["point"], drag["axis"])
            if t is None:
                return
            delta = (t - drag["t0"]) * drag["axis"]
            free = [drag["axis"]]
        else:
            n, p0 = drag["normal"], drag["point"]
            denom = float(d @ n)
            if abs(denom) < 1e-12:
                return
            hit = a + ((p0 - a) @ n) / denom * d
            delta = hit - p0
            if drag["vertical_only"]:
                delta = np.array([0.0, 0.0, delta[2]])
            elif self.landing and self._land(drag, x, y):
                return
        snaps = []
        if self.snapping and drag.get("features") is not None:
            from kstruct.geometry.snap import snap

            delta, snaps = snap(
                drag["features"], drag["targets"], drag["planes"], delta, drag["tol"], free
            )
        if self.collisions and drag.get("body") is not None:
            from kstruct.geometry.collide import limit

            wanted = delta
            delta = limit(
                drag["body"], drag["obstacles"], drag["delta"], wanted, drag["gap"], drag["planes"]
            )
            drag["blocked"] = bool(np.linalg.norm(delta - wanted) > drag["gap"] * 10)
        drag["delta"], drag["snaps"], drag["on"] = delta, snaps, None
        for actor in self._actors.get(drag["part"], []):
            actor.SetPosition(*delta)
        self.plotter.render()

    def _land(self, drag: dict, x: float, y: float) -> bool:
        """The part is dragged over something it can stand on: show it there. False when
        it is not (it then moves along at its height). A thing (a box, a person) also comes
        down to the floor; a part of the structure stays up where it was."""
        from kstruct.geometry.collide import intersects
        from kstruct.geometry.landing import UP, land, sight
        from kstruct.geometry.snap import snap

        project = self._project
        part = project.part(drag["part"])
        a, d = self._ray(x + drag["reach"][0], y + drag["reach"][1])
        seen = sight(a, d, drag["obstacles"])
        moving, others = drag["body"], drag["obstacles"]
        if seen is not None:
            point, normal, k = seen
            if normal[2] < UP:
                return False  # the side of something: it stops there or goes behind
            on = drag["other_parts"][k]
        elif part.weight_only and project.floor is not None and d[2] < 0:
            point, on = a + (project.floor.height - a[2]) / d[2] * d, None
        else:
            return False
        # the grabbed point stays under the cursor, at the height it has up (or down) there
        up = point[2] - drag["base"][2]
        a, d = self._ray(x, y)
        if abs(d[2]) > 1e-9:
            grabbed = drag["point"]
            at = a + (grabbed[2] + up - a[2]) / d[2] * d
            point = drag["base"] + [at[0] - grabbed[0], at[1] - grabbed[1], up]
        delta = land(moving, others, drag["base"], point, drag["gap"])
        if delta is None:
            return False
        snaps = []
        if self.snapping:  # in line with edges and holes, at the height it stands
            level = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
            nudged, snaps = snap(
                drag["features"], drag["targets"], drag["planes"], delta, drag["tol"], level
            )
            here = moving.moved(nudged)
            if any(intersects(here, b, drag["gap"]) for b in others):
                snaps = []
            else:
                delta = nudged
        drag["delta"], drag["snaps"], drag["on"] = delta, snaps, on
        drag["blocked"] = False
        for actor in self._actors.get(drag["part"], []):
            actor.SetPosition(*delta)
        self.plotter.render()
        return True

    def standing_point(self, x: float, y: float):
        """What is under widget position (x, y) (Qt, logical pixels) to put something on:
        (point, id of the part or None for the floor); None when there is nothing."""
        from kstruct.geometry.landing import UP, sight

        project = self._project
        if project is None:
            return None
        ratio = self.plotter.devicePixelRatioF()
        a, d = self._ray(x * ratio, (self.plotter.height() - y) * ratio)
        parts = [p for p in project.parts if p.visible and p.id not in self._view_hidden]
        seen = sight(a, d, [self._part_body(p) for p in parts])
        if seen is not None and seen[1][2] >= UP:
            return seen[0], parts[seen[2]].id
        if project.floor is not None and d[2] < 0:
            return a + (project.floor.height - a[2]) / d[2] * d, None
        return None

    def _prepare_snap(self, drag: dict) -> None:
        from kstruct.geometry.snap import support_planes

        project = self._project
        others = [
            p
            for p in project.parts
            if p.id != drag["part"] and p.visible and p.id not in self._view_hidden
        ]
        drag["features"] = self._part_features(project.part(drag["part"]))
        drag["targets"] = [self._part_features(p) for p in others]
        drag["planes"] = support_planes(project)
        drag["tol"] = SNAP_PX * self.world_per_pixel(drag["point"])
        moving = self._part_body(project.part(drag["part"]))
        drag["body"] = moving
        drag["obstacles"] = [self._part_body(p) for p in others]
        drag["other_parts"] = [p.id for p in others]
        drag["gap"] = 1e-6 * max(1.0, float(np.max(moving.hi - moving.lo)))

    def _part_body(self, part):
        from kstruct.geometry.collide import body

        cached = self._bodies.get(part.id)
        if cached is not None and cached[0].IsEqual(part.shape):
            return cached[1]
        b = body(part.shape)
        self._bodies[part.id] = (part.shape, b)
        return b

    def _drag_release(self, *_args) -> None:
        drag, self._drag = self._drag, None
        if drag is None:
            return
        self._abort("LeftButtonReleaseEvent")
        self._press_pos = None
        self._hide_support(False)  # back as it was; redrawn when the move is applied
        if "turn" in drag:
            self._turn_release(drag)
            return
        for actor in self._actors.get(drag["part"], []):
            actor.SetPosition(0.0, 0.0, 0.0)
        if not drag["moved"]:
            self._click_part(drag["part"])
            return
        if drag["part"] not in self._part_selection:
            self.select_parts([drag["part"]])
        delta = drag["delta"]
        if np.linalg.norm(delta) > 0:
            kinds = {s.kind for s in drag["snaps"]}
            if drag.get("on") is not None:
                name = tr_data(self._project.part(drag["on"]).name)
                self.notice.emit(tr("'{name}' 위에 올려놓았습니다.", name=name))
            elif drag["blocked"]:
                self.notice.emit(
                    tr("다른 부품이나 바닥·벽에 닿아 그 앞에서 멈췄습니다 (서로 겹칠 수 없음).")
                )
            elif kinds:
                from kstruct.geometry.snap import AXIS, FACE, FLUSH, SUPPORT

                names = {
                    FACE: tr("면 맞붙음"),
                    SUPPORT: tr("바닥·벽에 닿음"),
                    AXIS: tr("구멍 축 맞춤"),
                    FLUSH: tr("옆면 나란히"),
                }
                order = [FACE, SUPPORT, AXIS, FLUSH]
                self.notice.emit(
                    tr("스냅: {what}", what=", ".join(names[k] for k in order if k in kinds))
                )
            self.part_dragged.emit(drag["part"], delta)
        else:
            self.plotter.render()

    # --- turning parts with the gizmo rings (step 1) -----------------------------------

    def _ring_vector(self, drag: dict, x: float, y: float) -> np.ndarray | None:
        """Unit vector from the ring's centre toward where the line of sight meets the
        ring's plane; None when the ring is seen (nearly) edge-on."""
        a, d = self._ray(x, y)
        d = d / max(np.linalg.norm(d), 1e-300)
        e, c = drag["turn"], drag["centre"]
        denom = float(d @ e)
        if abs(denom) < 0.15:
            return None
        v = a + ((c - a) @ e) / denom * d - c
        v -= (v @ e) * e
        n = np.linalg.norm(v)
        return v / n if n > 1e-12 else None

    def _start_turn(self, axis: int, x: int, y: int) -> None:
        e = np.eye(3)[axis]
        drag = {
            "part": self._part_selection[0],
            "start": (x, y),
            "turn": e,
            "axis_index": axis,
            "centre": self._gizmo_centre.copy(),
            "angle": 0.0,  # degrees, the free angle shown
            "moved": False,
            "blocked": False,
        }
        drag["v0"] = self._ring_vector(drag, x, y)
        self._drag = drag

    def _prepare_turn(self, drag: dict) -> None:
        if not self.collisions:
            return
        project = self._project
        others = [
            p
            for p in project.parts
            if p.id != drag["part"] and p.visible and p.id not in self._view_hidden
        ]
        moving = self._part_body(project.part(drag["part"]))
        drag["body"] = moving
        drag["obstacles"] = [self._part_body(p) for p in others]
        drag["gap"] = 1e-6 * max(1.0, float(np.max(moving.hi - moving.lo)))

    def _turn_matrix(self, drag: dict, degrees: float) -> np.ndarray:
        from kstruct.geometry.assembly import rotation

        return rotation(drag["turn"], np.radians(degrees), drag["centre"])

    def _turn_free(self, drag: dict, degrees: float) -> bool:
        if drag.get("body") is None:
            return True
        from kstruct.geometry.collide import intersects, turned

        b = turned(drag["body"], self._turn_matrix(drag, degrees))
        return not any(intersects(b, o, drag["gap"]) for o in drag["obstacles"])

    def _turn_move(self, drag: dict, x: float, y: float) -> None:
        v = self._ring_vector(drag, x, y) if drag["v0"] is not None else None
        if v is not None:
            e, v0 = drag["turn"], drag["v0"]
            wanted = np.degrees(np.arctan2(float(e @ np.cross(v0, v)), float(v0 @ v)))
            # keep counting past half a turn: the nearest equivalent of the last angle
            wanted += 360.0 * np.round((drag.get("wanted", 0.0) - wanted) / 360.0)
        else:  # seen edge-on: sideways mouse movement turns it
            wanted = (x - drag["start"][0]) * TURN_PER_PX
        drag["wanted"] = wanted
        if self.snapping:
            wanted = TURN_STEP * np.round(wanted / TURN_STEP)
        # go toward the wanted angle in small steps, stopping before another part
        angle = drag["angle"]
        steps = max(1, int(np.ceil(abs(wanted - angle) / 5.0)))
        drag["blocked"] = False
        for k in range(1, steps + 1):
            trial = angle + (wanted - angle) * k / steps
            if not self._turn_free(drag, trial):
                drag["blocked"] = True
                break
            drag["angle"] = trial
        m = self._turn_matrix(drag, drag["angle"])
        from vtkmodules.vtkCommonMath import vtkMatrix4x4

        vm = vtkMatrix4x4()
        vm.DeepCopy(m.ravel().tolist())
        for actor in self._actors.get(drag["part"], []):
            actor.SetUserMatrix(vm)
        self.notice.emit(
            tr(
                "{axis}축으로 {deg}° 돌리는 중",
                axis="XYZ"[drag["axis_index"]],
                deg=f"{drag['angle']:.0f}",
            )
        )
        self.plotter.render()

    def _turn_release(self, drag: dict) -> None:
        for actor in self._actors.get(drag["part"], []):
            actor.SetUserMatrix(None)
        if not drag["moved"] or abs(drag["angle"]) < 1e-9:
            self.plotter.render()
            return
        m = self._turn_matrix(drag, drag["angle"])
        project = self._project
        from kstruct.geometry.snap import support_planes

        planes = support_planes(project)
        if planes:  # a corner turned into the floor or a wall: put it back onto it
            from OCP.TopLoc import TopLoc_Location

            from kstruct.geometry.assembly import _trsf, bounds

            part = project.part(drag["part"])
            before = bounds([part.shape])
            placement = tuple(float(v) for v in m[:3, :].ravel())
            after = bounds([part.shape.Moved(TopLoc_Location(_trsf(placement)))])
            tol = 1e-6 * max(1.0, float(np.max(before[1] - before[0])))
            m = m.copy()
            for point, normal in planes:
                k = int(np.argmax(np.abs(normal)))
                side = np.sign(normal[k])

                def gap(box, k=k, side=side, point=point):
                    return ((box[0] if side > 0 else box[1])[k] - point[k]) * side

                if gap(before) >= -tol and gap(after) < -tol:
                    m[k, 3] -= gap(after) * side
        if drag["blocked"]:
            self.notice.emit(
                tr(
                    "다른 부품에 닿아 {deg}°에서 멈췄습니다 (부품끼리는 겹칠 수 없음).",
                    deg=f"{drag['angle']:.0f}",
                )
            )
        else:
            self.notice.emit(
                tr(
                    "{axis}축으로 {deg}° 돌렸습니다.",
                    axis="XYZ"[drag["axis_index"]],
                    deg=f"{drag['angle']:.0f}",
                )
            )
        self.part_turned.emit(drag["part"], m)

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


def _font_file() -> str:
    """The bundled font for text in the 3D view: VTK's own has no Hangul, and VTK reads the
    variable NotoSansKR.ttf as hairlines (packaging/make_label_font.py)."""
    return str(resources.files("kstruct.resources").joinpath("fonts/NotoSansKR-Label.ttf"))


def _label_font(actor) -> None:
    """Point labels (add_point_labels) in the bundled font."""
    font = _font_file()
    try:
        hierarchy = actor.GetMapper().GetInputAlgorithm()
        prop = hierarchy.GetTextProperty()
        prop.SetFontFamily(VTK_FONT_FILE)
        prop.SetFontFile(font)
    except AttributeError:  # another pyvista layout: keep its font
        pass


def _use_korean_font(scalar_bar) -> None:
    font = _font_file()
    for prop in (scalar_bar.GetTitleTextProperty(), scalar_bar.GetLabelTextProperty()):
        prop.SetFontFamily(VTK_FONT_FILE)
        prop.SetFontFile(font)


def _address(actor) -> str:
    return actor.GetAddressAsString("vtkActor")
