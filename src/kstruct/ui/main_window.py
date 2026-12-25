"""Main window: wizard (left), 3D viewer (center). Owns the Project, mesh and result."""

from __future__ import annotations

import html
import json
import logging
import re
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QLibraryInfo, QSize, Qt, QTimer, QTranslator, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from kstruct import diagnose, i18n, meshcheck, standards, whatif
from kstruct.fem import ConstraintError, MeshingError, SolverError, generate_mesh
from kstruct.fem.assembly import TooLarge
from kstruct.fem.buckling import BucklingResult, solve_buckling
from kstruct.fem.carried import analysis_project, misused, riding
from kstruct.fem.harmonic import solve_harmonic
from kstruct.fem.mesh import FEMesh
from kstruct.fem.modal import ModalResult, solve_modal
from kstruct.fem.nonlinear import unsupported as nonlinear_unsupported
from kstruct.fem.static import StaticResult, envelope, solve_cases, solve_static
from kstruct.fem.thermal import ThermalResult, solve_thermal
from kstruct.geometry import GeometryImportError, load_cad
from kstruct.geometry.assembly import (
    RESTING_FRICTION,
    bounds,
    default_floor,
    matrix,
    move_conditions,
    move_part,
    place_beside,
    planes_support,
    quick_faces,
    reconnect,
    set_placement,
    support_faces,
    translation,
)
from kstruct.geometry.collide import body
from kstruct.geometry.face_info import face_at
from kstruct.geometry.landing import is_board, land, place_next_to, place_on, put_on_legs
from kstruct.geometry.mesh_import import MESH_SUFFIXES, suspicious_size
from kstruct.geometry.samples import bolted_plates, l_bracket, two_plates, write_step
from kstruct.geometry.step_import import IGES_SUFFIXES, STEP_SUFFIXES
from kstruct.i18n import N_, tr, tr_data
from kstruct.model import (
    GRAVITY,
    TEMPERATURE_REFERENCES,
    THERMAL_LOADS,
    AnalysisKind,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Floor,
    Load,
    LoadKind,
    Project,
    active_project,
    excluded_by_hidden_parts,
    with_case,
)
from kstruct.paths import with_extension
from kstruct.project_io import (
    SUFFIX,
    ProjectFileError,
    from_document,
    load_project,
    load_project_mesh,
    save_project,
    to_document,
)
from kstruct.report.summary import (
    BOLT_TARGET,
    VERDICT_STYLE,
    CaseOverview,
    Summary,
    compare_cases,
    factor_text,
    format_duration,
    net_load,
    summarize,
    summarize_buckling,
    summarize_modal,
    summarize_thermal,
)
from kstruct.solved import Run, SolvedRuns, result_key
from kstruct.ui import prefs, steps, theme
from kstruct.ui.dialogs import (
    AboutDialog,
    adopt_material,
    offered_materials,
    save_bug_report,
)
from kstruct.ui.help import HelpDialog, topic
from kstruct.ui.shelf import MIME
from kstruct.ui.updates import (
    UpdateChecker,
    UpdateDialog,
    open_contact,
    open_discussion,
)
from kstruct.ui.viewer import ModelViewer, ResultField
from kstruct.ui.widgets import StepGuide
from kstruct.ui.worker import Cancelled, JobHandle, run_job
from kstruct.units import fmt, quantity, system_of

PLAIN_STEEL = "s235"  # what 'simulate now' takes for parts without a material
CAD_FILTER = N_(
    "모든 3D 파일 (*.step *.stp *.iges *.igs *.stl *.obj *.fbx *.gltf *.glb *.3mf *.kst);;"
    "CAD 파일 (*.step *.stp *.iges *.igs);;"
    "메시 파일 (*.stl *.obj *.fbx *.gltf *.glb *.3mf);;"
    "모든 파일 (*)"
)
PROJECT_FILTER = N_("KStruct 프로젝트 (*{suffix})")  # tr(PROJECT_FILTER, suffix=SUFFIX)
OPENABLE = STEP_SUFFIXES | IGES_SUFFIXES | MESH_SUFFIXES | {SUFFIX}  # drag and drop
# mouse operations listed in the shortcut window next to the keyboard shortcuts
MOUSE_HELP = [
    (N_("왼쪽 끌기"), N_("돌려 보기")),
    (N_("휠"), N_("확대·축소")),
    (N_("가운데 끌기 / Shift+왼쪽 끌기"), N_("옮겨 보기")),
    (N_("클릭 / Ctrl+클릭"), N_("면 선택 / 여러 면 선택")),
    (N_("오른쪽 클릭"), N_("부품 보기·선택 메뉴")),
    (N_("파일 끌어다 놓기"), N_("모델·프로젝트 열기")),
]
LOOK_LABELS = [("light", N_("밝은 화면")), ("dark", N_("어두운 화면"))]  # keys of theme.THEMES
TEXT_SIZE_LABELS = [  # keys of theme.TEXT_SIZES
    ("normal", N_("글자 크기: 보통")),
    ("large", N_("글자 크기: 크게")),
    ("larger", N_("글자 크기: 아주 크게")),
]
MAX_UNDO = 50  # steps kept in the undo history
TYPING_PAUSE = 2.0  # s; keys typed into a number box closer together are one step
SIDE_MIN_WIDTH = 340  # px; widened when a step's panel needs more (see fit_side)
SAMPLES = {"bracket": l_bracket, "two_plates": two_plates, "bolted": bolted_plates}
SAMPLE_PART_NAMES = {
    "bracket": [N_("브래킷")],
    "two_plates": [N_("아래 판"), N_("위 판")],
    "bolted": [N_("아래 판"), N_("위 판")],
}

log = logging.getLogger("kstruct.ui")
STEP_OPEN, STEP_MATERIAL, STEP_FIXTURE, STEP_LOAD, STEP_MESH, STEP_SOLVE, STEP_RESULT = range(7)
STEP_NAMES = [
    N_("1. 모델·조립"),
    N_("2. 재료"),
    N_("3. 고정"),
    N_("4. 하중"),
    N_("5. 메시"),
    N_("6. 해석"),
    N_("7. 결과"),
]
NEGLIGIBLE_FORCE = 1e-3  # N, a total below this is loads in balance
THERMAL_FIELDS = [("temp", N_("온도")), ("flux", N_("열 흐름 (열유속)"))]
STEP_KEYS = [
    "step.open",
    "step.material",
    "step.fixture",
    "step.load",
    "step.mesh",
    "step.solve",
    "step.result",
]


def friendly_error(e: Exception) -> str:
    if isinstance(e, TooLarge):
        return tr(
            "모델이 너무 커서 이 해석을 할 수 없습니다: 미지수 {dof:,}개 (접촉·바닥·벽이나 "
            "볼트 계산이 들어가면 {limit:,}개까지).\n\n"
            "• 부품이 바닥·벽에서 들리거나 미끄러지지 않는다면, 바닥·벽에 닿은 면을 3단계에서 "
            "'완전 고정'하세요. 접촉 계산이 빠져 큰 모델도 풀 수 있습니다.\n"
            "• 얹힘·접촉 연결은 1단계에서 '접합'으로 바꿀 수 있습니다.\n"
            "• 5단계에서 메시 품질을 낮추세요. 얇은 벽(두께 몇 mm)이 많은 부품은 요소가 "
            "작아져 미지수가 크게 늘어납니다.",
            dof=e.dof,
            limit=e.limit,
        )
    if isinstance(e, MemoryError):
        return tr(
            "컴퓨터 메모리(RAM)가 부족해 계산을 마치지 못했습니다.\n\n"
            "• 5단계에서 메시 품질을 낮추세요. 얇은 벽(두께 몇 mm)이 많은 부품은 요소가 "
            "작아져 미지수가 크게 늘어납니다.\n"
            "• 접촉·항복·큰 변형 계산은 같은 메시의 선형 해석보다 메모리를 훨씬 많이 씁니다.\n"
            "• 다른 프로그램을 닫고 다시 해 보세요."
        )
    if isinstance(e, SolverError):
        if str(e) == "unstable":
            return tr(
                "부품이 충분히 고정되지 않아 공중에서 움직이거나 돌 수 있습니다.\n\n"
                "• 고정을 추가하세요 (예: 볼트 구멍이나 바닥면을 '완전 고정').\n"
                "• 여러 부품이면 각 부품이 고정되어 있거나, 다른 부품과 '접합'되어 있어야 합니다."
            )
        if str(e) == "bolt without contact":
            return tr(
                "볼트로 조인 두 부품 사이에 맞닿은 면(접촉 또는 접합)이 없습니다. 체결력은 부품끼리 "
                "서로 눌러 줄 때만 생기므로, 1단계에서 '맞닿은 면 자동으로 찾기'를 누르고 연결 종류를 "
                "'접촉'으로 지정하세요. (체결력을 0으로 하면 연결 없이도 계산할 수 있습니다.)"
            )
        if str(e) == "contact unstable":
            return tr(
                "고정하거나 접합한 부품이 아니라, 접촉으로 얹히거나 바닥·벽에 기대어만 있는 "
                "부품이 미끄러지거나, 들리거나, 넘어집니다 (그 부품을 붙잡아 주는 것이 "
                "없습니다).\n\n"
                "• 하중이 무게보다 커서 들리거나 넘어진다면 그 부품을 고정하거나(바닥 앵커 볼트 "
                "등) 받침면을 넓히세요.\n"
                "• 실제로 볼트·용접으로 붙어 있다면 1단계에서 연결 종류를 '접합'으로 바꾸거나 "
                "볼트를 넣으세요.\n"
                "• 마찰계수가 0이면 옆으로 미는 힘은 전혀 버티지 못합니다."
            )
        if str(e) == "not converged":
            return tr(
                "계산이 수렴하지 않았습니다.\n\n"
                "• 고정·연결 조건을 확인하세요. 제대로 붙잡히지 않은 부품이 있으면 수렴하지 "
                "않습니다.\n"
                "• 모델이 아주 크면(미지수 수십만 개 이상) 5단계에서 메시 품질을 낮추세요."
            )
        return str(e)
    if isinstance(e, (MeshingError, ConstraintError, GeometryImportError, ProjectFileError)):
        return str(e)
    return tr("예상하지 못한 오류가 발생했습니다:\n{kind}: {error}", kind=type(e).__name__, error=e)


def translate_qt(app: QApplication, language: str) -> None:
    """Qt's own texts (예/아니요, 취소, the copy / paste menus) in the UI language."""
    old = getattr(app, "_kstruct_qt_text", None)
    if old is not None:
        app.removeTranslator(old)
        app._kstruct_qt_text = None
    if language == "en":  # what Qt says without a translation
        return
    text = QTranslator(app)
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if text.load(f"qtbase_{language}", folder):
        app.installTranslator(text)
        app._kstruct_qt_text = text  # Qt keeps no reference of its own


def mesh_inputs(p: Project) -> tuple:
    """What a mesh of the project depends on."""
    return (
        p.mesh_quality,
        [(r.faces, r.size) for r in p.mesh_refinements],
        [(part.id, part.placement) for part in p.structural_parts()],
    )


# "active_case" is the first key of a project document (its keys are sorted)
_ACTIVE_CASE = re.compile(r'"active_case": \d+')


def _conditions(doc: str) -> str:
    """A project document without the load case being looked at."""
    return _ACTIVE_CASE.sub("", doc, count=1)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        i18n.set_language(prefs.language())  # before any widget text is made
        self.setWindowTitle(tr("KStruct — 부품 강도 해석"))
        self.resize(1440, 900)
        self.project: Project | None = None
        self.project_path: Path | None = None
        self.mesh: FEMesh | None = None
        self.result: StaticResult | ModalResult | ThermalResult | None = None
        self.summary: Summary | None = None
        # strength runs: one result/summary per load case; result/summary follow the
        # case chosen in the result panel
        self.case_results: list[tuple[str, StaticResult, Summary]] | None = None
        self.overview: CaseOverview | None = None
        # key numbers (by load case) of the run being shown and of the one before it, for
        # the "compared with last time" line
        self._solved_numbers: dict[tuple[str, int], dict] | None = None
        self.previous: dict[tuple[str, int], dict] | None = None
        # result kept for comparison: (label, mesh, result, summary) and what is shown
        self.reference: tuple | None = None
        self.compare_view: str | None = None  # None, "diff" (now − reference) or "ref"
        self.compare_difference = (0.0, "")  # largest |now − reference| shown, unit
        self._trial_material: str | None = None  # material the result now shows, if tried
        self._envelope: tuple | None = None  # (result, summary) of the worst-of-all-cases view
        self._mesh_check_line: str | None = None  # outcome of the last mesh check
        self.showing_envelope = False
        self._solved_quality: str | None = None  # mesh preset the current result used
        self._runs = SolvedRuns()  # results that come back when the project does
        self._run: Run | None = None  # the one shown now
        self._dirty = False  # unsaved changes (drives autosave and the close prompt)
        self.ask_before_close = True  # tests switch the "save changes?" prompt off
        self._sample_files: set[Path] = set()
        self.materials: dict = {}
        self._temp: tempfile.TemporaryDirectory | None = None
        self._busy = False
        self._base_shapes: dict = {}  # part id -> shape as imported (undo of added parts)
        self._job: JobHandle | None = None  # the running mesh / solve job
        self._job_state: tuple | None = None  # (inputs, inputs at the start, idle, message)
        # undo history: project documents (project_io.to_document as JSON text; the part
        # shapes never change and stay with the parts). _baseline is the current state.
        self._history: list[str] = []
        self._one_step = 0  # inside _as_one_step
        self._typed: tuple = (None, 0.0)  # number box last typed into, and when
        self._future: list[str] = []
        self._baseline: str | None = None
        self._restoring = False

        app = QApplication.instance()
        self.theme = theme.current()
        if app is not None:
            self.theme = theme.apply(app, prefs.theme(), prefs.text_size(), prefs.contrast())
        self.setWindowIcon(theme.app_icon())
        if app is not None:
            app.setWindowIcon(self.windowIcon())
            translate_qt(app, i18n.language())
        self.viewer = ModelViewer()
        self.viewer.apply_theme(self.theme)
        self.viewer.colorblind = prefs.colorblind()
        self.viewer.selection_changed.connect(self._selection_changed)
        self.viewer.parts_selected.connect(self._parts_selected)
        self.viewer.part_dragged.connect(
            lambda pid, delta: self.move_part(pid, translation(delta), keep_selection=True)
        )
        self.viewer.part_turned.connect(lambda pid, m: self.move_part(pid, m, keep_selection=True))
        self.viewer.probed.connect(lambda text: self.panels[STEP_RESULT].probe.setText(text))
        self.viewer.notice.connect(lambda text: self.statusBar().showMessage(text, 8000))
        self.setAcceptDrops(True)

        self.panels: list[steps.StepPanel] = [
            steps.OpenStep(self),
            steps.MaterialStep(self),
            steps.FixtureStep(self),
            steps.LoadStep(self),
            steps.MeshStep(self),
            steps.SolveStep(self),
            steps.ResultStep(self),
        ]
        for panel in self.panels:
            panel.changed.connect(self._project_changed)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_side())
        # right pane: a welcome page until a model is open, then the 3D view
        self.pane = QStackedWidget()
        self.pane.addWidget(self._build_welcome())
        self.pane.addWidget(self.viewer)
        splitter.addWidget(self.pane)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([420, 1020])
        splitter.setHandleWidth(1)
        self.setCentralWidget(splitter)
        self._build_toolbar()
        self._build_shortcuts()
        self._build_part_tools()
        self._restore_window_state(splitter)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(prefs.AUTOSAVE_MINUTES * 60 * 1000)
        self._autosave_timer.timeout.connect(self._autosave)
        self._autosave_timer.start()
        self._go(STEP_OPEN)
        self.panels[STEP_OPEN].refresh()

    # --- layout ----------------------------------------------------------------------

    def _build_side(self) -> QWidget:
        side = QWidget()
        side.setObjectName("sidePanel")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        side.setMinimumWidth(SIDE_MIN_WIDTH)
        self._side = side
        layout = QVBoxLayout(side)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(0)

        # the seven steps in a row: number badge, tick when done (theme.StepNav)
        self.nav = theme.StepNav()
        for name, key in zip(STEP_NAMES, STEP_KEYS, strict=True):
            item = QListWidgetItem(tr(name))
            item.setToolTip(f"{tr(name)} — {topic(key).short}")
            self.nav.addItem(item)
        self.nav.currentRowChanged.connect(self._nav_changed)
        nav_box = QWidget()
        nav_layout = QHBoxLayout(nav_box)
        nav_layout.setContentsMargins(6, 0, 6, 4)
        nav_layout.addWidget(self.nav)
        layout.addWidget(nav_box)
        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        rule.setStyleSheet(f"color: {self.theme.border};")
        self._rule = rule
        layout.addWidget(rule)
        self.guide = StepGuide()  # what to do now
        layout.addWidget(self.guide)

        self.stack = QStackedWidget()
        self._fit_timer = QTimer(self, singleShot=True, interval=0)
        self._fit_timer.timeout.connect(self.fit_side)
        for panel in self.panels:
            panel.installEventFilter(self)
            panel.layout_.setContentsMargins(16, 14, 12, 12)
            panel.layout_.setSpacing(8)
            # long option texts must not push the panel wider than the side bar
            for combo in panel.findChildren(QComboBox):
                combo.setSizeAdjustPolicy(
                    QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
                )
                combo.setMinimumContentsLength(6)
            scroll = QScrollArea()
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(panel)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            self.stack.addWidget(scroll)
        layout.addWidget(self.stack, 1)

        footer = QWidget()
        footer.setObjectName("stepFooter")
        footer.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        box = QVBoxLayout(footer)
        box.setContentsMargins(16, 10, 16, 10)
        box.setSpacing(8)
        # the action of the step stands here too, so it never scrolls out of sight
        solve, result = self.panels[STEP_SOLVE], self.panels[STEP_RESULT]
        box.addWidget(solve.job_row)
        buttons = QHBoxLayout()
        self.prev_btn = QPushButton(tr("이전"))
        self.next_btn = QPushButton(tr("다음 단계"))
        self.prev_btn.clicked.connect(lambda: self._go(self.nav.currentRow() - 1))
        self.next_btn.clicked.connect(self._next)
        # from any step straight to the answer, with defaults for what was not chosen
        self.sim_btn = QPushButton(theme.icon("play"), tr("바로 시뮬레이션"))
        self.sim_btn.setToolTip(topic("view.simulate").short)
        self.sim_btn.clicked.connect(self.simulate)
        buttons.addWidget(self.prev_btn)
        buttons.addWidget(self.sim_btn)
        buttons.addWidget(solve.cancel)
        buttons.addWidget(solve.run, 1)
        buttons.addWidget(result.report, 1)
        buttons.addWidget(self.next_btn, 1)
        box.addLayout(buttons)
        layout.addWidget(footer)
        return side

    def _build_welcome(self) -> QWidget:
        """Shown instead of an empty 3D view: what the program does and how to start."""
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card = QFrame()
        card.setObjectName("welcomeCard")
        card.setFixedWidth(560)
        box = QVBoxLayout(card)
        box.setContentsMargins(36, 32, 36, 28)
        box.setSpacing(10)
        title = QLabel(tr("만든 물건이 버티는지 확인해 보세요"))
        title.setObjectName("welcomeTitle")
        box.addWidget(title)
        intro = QLabel(
            tr(
                "각관·나무 판 같은 자재로 조립하고 그 위에 사람이나 물건을 올려 보세요. 안전한지와 "
                "얼마나 휘는지를 색과 쉬운 말로 알려 드립니다. CAD 파일도 열 수 있습니다."
            )
        )
        intro.setWordWrap(True)
        intro.setProperty("role", "hint")
        box.addWidget(intro)
        box.addSpacing(8)
        row = QHBoxLayout()
        build = QPushButton(tr("실제 물건으로 조립하기"))
        theme.mark(build, primary="true")
        build.setMinimumHeight(44)
        build.clicked.connect(self.start_building)
        box.addWidget(build)
        open_model = QPushButton(tr("CAD 파일 열기…"))
        open_model.setMinimumHeight(36)
        open_model.clicked.connect(self.open_file)
        open_project = QPushButton(tr("프로젝트 열기…"))
        open_project.setMinimumHeight(36)
        open_project.clicked.connect(self.open_project)
        row.addWidget(open_model, 1)
        row.addWidget(open_project, 1)
        box.addLayout(row)
        formats = QLabel(tr("STEP · IGES · STL · OBJ · FBX · glTF · 3MF 파일을 열 수 있습니다."))
        formats.setProperty("role", "hint")
        box.addWidget(formats)

        first = QHBoxLayout()
        tour = QPushButton(tr("처음이라면: 1분 둘러보기"))
        tour.clicked.connect(self.start_tour)
        first.addWidget(tour, 1)
        finished = QPushButton(tr("완성 예제의 결과 먼저 보기"))
        finished.setToolTip(tr("재료·고정·하중이 다 들어 있는 브래킷을 바로 해석해 보여 줍니다."))
        finished.clicked.connect(self.open_finished_sample)
        first.addWidget(finished, 1)
        box.addLayout(first)

        box.addSpacing(10)
        section = QLabel(tr("예제로 시작하기"))
        section.setProperty("role", "section")
        box.addWidget(section)
        samples = QHBoxLayout()
        for label, name, tip in (
            (tr("작업대"), "bench", tr("실제 물건: 다리 네 개 위의 판에 사람과 상자가 올라갑니다")),
            (tr("브래킷"), "bracket", tr("부품 하나의 강도 확인")),
            (tr("판 2장"), "two_plates", tr("여러 부품: 접합과 접촉")),
            (tr("볼트 체결"), "bolted", tr("볼트 체결력과 안전율")),
        ):
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, n=name: self.open_sample(n))
            samples.addWidget(b)
        box.addLayout(samples)

        self._welcome_recent_title = QLabel(tr("최근 파일"))
        self._welcome_recent_title.setProperty("role", "section")
        box.addWidget(self._welcome_recent_title)
        self._welcome_recent = QVBoxLayout()
        self._welcome_recent.setSpacing(0)
        box.addLayout(self._welcome_recent)
        outer.addWidget(card)
        self._fill_welcome_recent()
        return page

    def _fill_welcome_recent(self) -> None:
        while self._welcome_recent.count():
            item = self._welcome_recent.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        files = prefs.recent_files()[:5]
        self._welcome_recent_title.setVisible(bool(files))
        for path in files:
            link = QPushButton(path.name)
            link.setFlat(True)
            link.setToolTip(str(path))
            link.setCursor(Qt.CursorShape.PointingHandCursor)
            link.clicked.connect(lambda _=False, p=path: self.load(p))
            self._welcome_recent.addWidget(link)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt override)
        # the contents of a panel changed size (a longer text, a row that appeared)
        if event.type() == QEvent.Type.LayoutRequest and watched in self.panels:
            self._fit_timer.start()
        return super().eventFilter(watched, event)

    def fit_side(self) -> None:
        """Keep the side bar at least as wide as the current step's panel needs: it does
        not scroll sideways, so a bar dragged narrower would cut the panel's right edge
        off (rows of buttons need up to ~400 px, more in English)."""
        row = self.stack.currentIndex()
        scroll = self.stack.widget(row)
        need = (
            self.panels[row].minimumSizeHint().width()
            + scroll.verticalScrollBar().sizeHint().width()
            + 2
        )
        self._side.setMinimumWidth(max(SIDE_MIN_WIDTH, need))

    # what the step panels may use
    def go(self, step: int) -> None:
        self._go(step)

    def stage(self) -> steps.StepPanel:
        """The panel of the step that is open."""
        return self.panels[max(0, self.nav.currentRow())]

    def _show_pane(self) -> None:
        """Welcome page without a project, the 3D view with one."""
        if self.project is None:
            self._fill_welcome_recent()
        self.pane.setCurrentIndex(0 if self.project is None else 1)

    def _build_toolbar(self) -> None:
        bar = self.addToolBar(tr("기본"))
        self.toolbar = bar
        bar.setMovable(False)
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        bar.setIconSize(QSize(18, 18))
        logo = QLabel()
        logo.setPixmap(self.windowIcon().pixmap(QSize(26, 26)))
        logo.setContentsMargins(4, 0, 6, 0)
        bar.addWidget(logo)
        name = QLabel("KStruct")
        name.setObjectName("appName")
        bar.addWidget(name)
        self._icons: list[tuple[object, str]] = []  # (action or button, icon name)

        def action(text, slot, key=None, shortcut=None, icon=None, icon_only=False):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(shortcut)
            if key:
                a.setToolTip(topic(key).short)
            if icon:
                a.setIcon(theme.icon(icon))
                self._icons.append((a, icon))
            a.triggered.connect(lambda: slot())  # without the `checked` Qt sends
            bar.addAction(a)
            if icon_only:
                bar.widgetForAction(a).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            return a

        action(tr("새로 시작"), self.new_project, "project.new", icon="new")
        action(tr("모델 열기"), self.open_file, "step.open", QKeySequence.StandardKey.Open, "open")
        action(tr("프로젝트 열기"), self.open_project, "project.open", icon="project")
        save = action(
            tr("저장"), self.save_project, "project.save", QKeySequence.StandardKey.Save, "save"
        )
        self.save_menu = QMenu(self)
        save.setMenu(self.save_menu)  # the arrow beside the button
        self.undo_action = action(
            tr("실행 취소"), self.undo, "project.undo", QKeySequence.StandardKey.Undo, "undo", True
        )
        self.redo_action = action(
            tr("다시 실행"), self.redo, "project.undo", QKeySequence.StandardKey.Redo, "redo", True
        )
        self._update_undo_actions()
        self.recent_button = QToolButton()
        self.recent_button.setText(tr("최근 파일"))
        self.recent_button.setIcon(theme.icon("recent"))
        self.recent_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._icons.append((self.recent_button, "recent"))
        self.recent_button.setToolTip(topic("project.recent").short)
        self.recent_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.recent_menu = QMenu(self.recent_button)
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self.recent_button.setMenu(self.recent_menu)
        bar.addWidget(self.recent_button)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        # shown only when the start-up check found a newer release
        self.update_action = action(tr("업데이트"), self.show_update, "help.update", icon="update")
        self.update_action.setVisible(False)
        self._pending_release = None
        action(
            tr("사용 안내"),
            lambda: HelpDialog("help.mode", self).exec(),
            "help.mode",
            "F1",
            "help",
            True,
        )
        # 문의하기: bug reports go to GitHub Issues (version and environment filled in),
        # questions and ideas to GitHub Discussions
        self.contact_menu = QMenu(self)
        self.contact_menu.addAction(tr("오류 신고 (GitHub 이슈)"), lambda: open_contact(self))
        self.contact_menu.addAction(
            tr("질문·아이디어 (GitHub 토론)"), lambda: open_discussion(self)
        )
        contact = action(
            tr("문의하기"),
            lambda: self.contact_menu.exec(
                bar.widgetForAction(contact).mapToGlobal(
                    bar.widgetForAction(contact).rect().bottomLeft()
                )
            ),
            "help.contact",
            icon="contact",
            icon_only=True,
        )
        contact.setMenu(self.contact_menu)
        bar.widgetForAction(contact).setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        action(tr("문제 보고"), self.report_problem, "help.report", icon="report", icon_only=True)
        self.theme_button = QToolButton()
        self.theme_button.setIcon(theme.icon("theme"))
        self._icons.append((self.theme_button, "theme"))
        self.theme_button.setToolTip(topic("view.theme").short)
        self.theme_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.theme_button.setMenu(self._build_appearance_menu(self.theme_button))
        bar.addWidget(self.theme_button)
        self.info_button = QToolButton()
        self.info_button.setIcon(theme.icon("info"))
        self._icons.append((self.info_button, "info"))
        self.info_button.setToolTip(topic("help.about").short)
        self.info_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        info_menu = QMenu(self.info_button)
        info_menu.addAction(tr("KStruct 정보"), lambda: AboutDialog(self).exec())
        info_menu.addAction(tr("사용 안내"), lambda: HelpDialog("help.mode", self).exec())
        info_menu.addAction(tr("단축키 목록"), self.show_shortcuts)
        info_menu.addAction(tr("둘러보기 (화면 안내)"), self.start_tour)
        info_menu.addAction(tr("업데이트 확인…"), self.show_update)
        info_menu.addSeparator()
        info_menu.addAction(tr("오류 신고 (GitHub 이슈)"), lambda: open_contact(self))
        info_menu.addAction(tr("질문·아이디어 (GitHub 토론)"), lambda: open_discussion(self))
        info_menu.addAction(tr("문제 보고 (로그·프로젝트 묶기)"), self.report_problem)
        info_menu.addSeparator()
        language_menu = info_menu.addMenu("언어 / Language")
        languages = QActionGroup(language_menu)  # one of them, not a tick each
        for code, name in i18n.LANGUAGES.items():
            item = language_menu.addAction(name, lambda c=code: self.choose_language(c))
            item.setCheckable(True)
            languages.addAction(item)
            item.setChecked(code == prefs.language())
        self.info_button.setMenu(info_menu)
        bar.addWidget(self.info_button)
        self._fit_toolbar()

    def _build_appearance_menu(self, parent: QWidget) -> QMenu:
        """Colours, contrast and text size, the current choice ticked."""
        menu = QMenu(parent)
        self._look: dict[str, QAction] = {}  # "light", "dark", and the text sizes
        for names, choose in (
            (LOOK_LABELS, self.set_theme),
            (TEXT_SIZE_LABELS, self.set_text_size),
        ):
            group = QActionGroup(menu)
            for key, label in names:
                a = menu.addAction(tr(label), lambda k=key, f=choose: f(k))
                a.setCheckable(True)
                group.addAction(a)
                self._look[key] = a
            menu.addSeparator()
        self.contrast_action = menu.addAction(tr("고대비 (진한 글자와 테두리)"))
        self.contrast_action.setCheckable(True)
        self._tick_look()
        self.contrast_action.toggled.connect(self.set_contrast)
        return menu

    def _tick_look(self) -> None:
        for key in (self.theme.name, prefs.text_size()):
            self._look[key].setChecked(True)
        self.contrast_action.setChecked(prefs.contrast())

    def _fit_toolbar(self) -> None:
        """Large text does not fit beside every icon: the icons and their tooltips do."""
        style = (
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            if theme.text_scale() < 1.1
            else Qt.ToolButtonStyle.ToolButtonIconOnly
        )
        self.toolbar.setToolButtonStyle(style)
        self.recent_button.setToolButtonStyle(style)

    def start_building(self) -> None:
        """The start page's first button: point at the shelf of real things."""
        self._go(STEP_OPEN)
        panel = self.panels[STEP_OPEN]
        panel.shelf_box.set_open(True)
        panel.point_at(panel.shelf)
        self.statusBar().showMessage(
            tr("'물건 꺼내기'에서 고르거나, 그림을 오른쪽 화면으로 끌어 놓으세요."), 15000
        )

    def start_tour(self) -> None:
        """A one-minute guided tour of the window (opens the sample bracket first when
        nothing is open, so there is something to point at)."""
        from kstruct.ui.tour import Tour

        if self.project is None:
            self.open_sample("bracket")
        if self.project is None:
            return
        self._go(STEP_OPEN)
        steps_ = [
            (
                lambda: self.nav,
                tr("1~7단계"),
                tr(
                    "위쪽의 단계를 차례로 따라가면 됩니다. 입력이 끝난 단계에는 체크가 붙고, "
                    "단계 이름을 눌러 언제든 돌아갈 수 있습니다 (Alt+1~7)."
                ),
            ),
            (
                lambda: self.stack,
                tr("입력 패널"),
                tr(
                    "지금 단계의 입력을 여기서 합니다. 항목 옆의 ? 를 누르면 쉬운 설명이 "
                    "나오고, 단계 아래의 색 띠가 지금 할 일을 알려 줍니다."
                ),
            ),
            (
                lambda: self.viewer.strip,
                tr("3D 화면"),
                tr(
                    "왼쪽 끌기로 돌리고, 휠로 확대하고, 면을 클릭해 고릅니다. 위쪽 막대에 "
                    "보는 방향(0·1·3·7 키), 반투명, 여러 면을 한 번에 고르는 도구가 있습니다. "
                    "부품을 오른쪽 클릭하면 그 부품만 볼 수 있습니다."
                ),
            ),
            (
                lambda: self.next_btn,
                tr("다음 단계"),
                tr(
                    "입력이 끝나면 '다음 단계'를 누르세요. 6단계의 '해석 시작'도 이 자리에 있고, 끝나면 "
                    "7단계에 판정과 색 지도가 나옵니다."
                ),
            ),
            (
                lambda: self.info_button,
                tr("도움말과 저장"),
                tr(
                    "막히면 F1(사용 안내), Ctrl+/(단축키 목록), 이 정보 메뉴의 '질문·아이디어'를 "
                    "쓰세요. 저장은 Ctrl+S, 되돌리기는 Ctrl+Z입니다. 이제 예제 브래킷으로 "
                    "2단계(재료)부터 해 보세요."
                ),
            ),
        ]
        self._tour = Tour(self, steps_)
        self._tour.finished.connect(lambda: setattr(self, "_tour", None))
        self._tour.start()

    def _build_part_tools(self) -> None:
        """What can be done with the part picked in step 1, right above the 3D view."""
        from kstruct.geometry import catalog

        panel = self.panels[STEP_OPEN]

        def picked(command):
            def run(*_):
                ids = self.viewer.selected_parts
                if self.project is not None and ids and not self._still_running():
                    command(ids[0])

            return run

        fix = QToolButton()
        fix.setText(tr("고정하기 ▾"))
        fix.setToolTip(topic("part.fix").short)
        menu = QMenu(fix)
        for where, label in steps.FIX_SIDES:
            menu.addAction(tr(label), picked(lambda pid, w=where: self.fix_part(pid, w)))
        menu.addSeparator()
        menu.addAction(tr("이 부품의 고정 풀기"), picked(self.unfix_part))
        fix.setMenu(menu)
        fix.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        legs = QToolButton()
        legs.setText(tr("다리 달기 ▾"))
        legs.setToolTip(topic("part.legs").short)
        menu = QMenu(legs)
        for item in ("wood_bar", "square_tube", "round_pipe"):
            label = tr_data(catalog.find(item).name)
            menu.addAction(label, picked(lambda pid, i=item: self.add_legs(pid, i)))
        legs.setMenu(menu)
        legs.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.legs_tool = legs
        tools = [(fix, lambda part: not part.weight_only), (legs, is_board)]
        for text, tip, command, keys in (
            (tr("돌리기"), tr("위에서 보아 90° 돌립니다."), lambda _: panel.turn_part(2), "R"),
            (
                tr("복제"),
                tr("같은 부품을 바로 옆에 하나 더 놓습니다."),
                self.duplicate_part,
                "Ctrl+D",
            ),
            (tr("삭제"), tr("이 부품을 뺍니다."), self.remove_part, None),
        ):
            a = QAction(text, self)
            a.setToolTip(tip)
            if keys:
                a.setShortcut(QKeySequence(keys))
                a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
                self.addAction(a)
            a.triggered.connect(picked(command))
            tools.append((a, None))
        self.fix_tool = fix
        self.viewer.add_part_tools(tools)

    def _build_shortcuts(self) -> None:
        """Keyboard shortcuts without a button of their own (the toolbar's and the 3D
        view's actions carry theirs)."""

        def shortcut(text, keys, slot) -> QAction:
            a = QAction(text, self)
            a.setShortcut(QKeySequence(keys))
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            a.triggered.connect(lambda: slot())  # without the `checked` Qt sends
            self.addAction(a)
            return a

        for i, name in enumerate(STEP_NAMES):
            shortcut(
                tr("{step} 단계로 이동", step=tr(name)),
                f"Alt+{i + 1}",
                lambda _=False, step=i: self._go(step),
            )
        self.save_menu.addAction(
            shortcut(tr("다른 이름으로 저장…"), "Ctrl+Shift+S", self.save_project_as)
        )
        shortcut(tr("메시 만들기"), "Ctrl+M", self.mesh_shortcut)
        shortcut(tr("해석 시작"), "F5", self.solve_shortcut)
        shortcut(
            tr("목록에서 고른 항목 삭제"), QKeySequence.StandardKey.Delete, self.delete_shortcut
        )
        shortcut(tr("단축키 목록"), "Ctrl+/", self.show_shortcuts)

    def mesh_shortcut(self) -> None:
        if self.project is None or self._still_running():
            return
        self._go(STEP_MESH)
        if self.panels[STEP_MESH].run.isEnabled():
            self.build_mesh()

    def solve_shortcut(self) -> None:
        """F5: open step 6 and start if the checklist is complete (else the checklist shows
        what is missing)."""
        if self.project is None or self._still_running():
            return
        self._go(STEP_SOLVE)
        if self.panels[STEP_SOLVE].run.isEnabled():
            self.solve()
        else:
            self.statusBar().showMessage(
                tr("해석 전 확인 목록에서 ✘ 표시된 항목을 먼저 채우세요."), 8000
            )

    def delete_shortcut(self) -> None:
        if self.project is None or self._still_running():
            return
        panel = self.panels[self.nav.currentRow()]
        if hasattr(panel, "delete_selected"):
            panel.delete_selected()

    def shortcut_entries(self) -> list[tuple[str, str]]:
        """(keys, what it does) for every action with a shortcut, as they really are."""
        entries: list[tuple[str, str]] = []
        seen: set[str] = set()
        for a in self.findChildren(QAction):
            keys = a.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            if not keys or keys in seen:
                continue
            seen.add(keys)
            entries.append((keys, a.text().replace("&", "")))
        return entries

    def show_shortcuts(self) -> None:
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser

        def table(rows) -> str:
            cells = "".join(
                f"<tr><td style='padding:3px 16px 3px 0'><b>{k}</b></td><td>{v}</td></tr>"
                for k, v in rows
            )
            return f"<table>{cells}</table>"

        html = (
            f"<h3>{tr('키보드')}</h3>"
            + table(self.shortcut_entries())
            + f"<h3>{tr('마우스')}</h3>"
            + table([(tr(k), tr(v)) for k, v in MOUSE_HELP])
        )
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("단축키 목록"))
        dialog.resize(560, 640)
        layout = QVBoxLayout(dialog)
        text = QTextBrowser()
        text.setHtml(html)
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    # --- drag and drop ---------------------------------------------------------------

    @staticmethod
    def _dropped_file(event) -> Path | None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        paths = [Path(u.toLocalFile()) for u in urls if u.isLocalFile()]
        if len(paths) == 1 and paths[0].suffix.lower() in OPENABLE:
            return paths[0]
        return None

    @staticmethod
    def _dropped_item(event) -> str | None:
        """The shelf item (step 1) being dragged."""
        data = event.mimeData()
        return bytes(data.data(MIME)).decode() if data.hasFormat(MIME) else None

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._dropped_item(event) is not None and not self._busy:
            event.acceptProposedAction()
            return
        if self._dropped_file(event) is not None and not self._busy:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt override)
        item = self._dropped_item(event)
        if item is not None:
            pos = self.viewer.plotter.mapFrom(self, event.position().toPoint())
            if self._busy or not self.pane.geometry().contains(
                self.pane.parentWidget().mapFrom(self, event.position().toPoint())
            ):
                event.ignore()  # let go over the shelf again: put back
                return
            event.acceptProposedAction()
            at = (pos.x(), pos.y()) if self.project is not None else None
            QTimer.singleShot(0, lambda: self.add_item(item, at=at))
            return
        path = self._dropped_file(event)
        if path is None or self._still_running():
            event.ignore()
            return
        event.acceptProposedAction()
        # in step 1 a model dropped on an open assembly joins it, where it was dropped
        if (
            self.project is not None
            and self.nav.currentRow() == STEP_OPEN
            and path.suffix.lower() != SUFFIX
        ):
            pos = self.viewer.plotter.mapFrom(self, event.position().toPoint())
            QTimer.singleShot(0, lambda: self.add_parts_from(path, at=(pos.x(), pos.y())))
            return
        # after the drop has finished: a dialog inside the drop handler freezes the
        # drag source on some platforms
        QTimer.singleShot(0, lambda: self.open_path(path))

    def open_path(self, path: Path) -> None:
        """Open a model or project file the user handed over (drop, recent files)."""
        if self.may_discard():
            self.load(path)

    def may_discard(self) -> bool:
        """Before something replaces or closes the current project: offer to save unsaved
        changes. False when the user wants to stay."""
        if self.project is None or not self._dirty or not self.ask_before_close:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(tr("저장하지 않은 변경"))
        box.setText(tr("저장하지 않은 변경이 있습니다. 프로젝트를 저장할까요?"))
        save = box.addButton(tr("저장"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(tr("저장 안 함"), QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(tr("취소"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is cancel:
            return False
        if box.clickedButton() is save:
            self.save_project()
            return not self._dirty  # still unsaved: the save dialog was cancelled or failed
        return True

    def choose_language(self, lang: str) -> None:
        """Saved now, applied at the next start (widgets are built with their texts)."""
        if lang == prefs.language():
            return
        prefs.set_language(lang)
        QMessageBox.information(
            self,
            "언어 / Language",
            "KStruct를 다시 시작하면 바뀐 언어로 표시됩니다.\n"
            "Restart KStruct to switch the language.",
        )

    # --- updates ---------------------------------------------------------------------

    def check_updates_quietly(self) -> None:
        """Start-up check (once a day, can be turned off in the update dialog)."""
        self._update_checker = UpdateChecker(self)
        self._update_checker.available.connect(self._update_available)
        self._update_checker.start()

    def _update_available(self, release) -> None:
        self._pending_release = release
        self.update_action.setText(tr("업데이트 {version}", version=release.version))
        self.update_action.setVisible(True)
        self.statusBar().showMessage(
            tr(
                "새 버전 {version}이 있습니다. 툴바의 '업데이트'를 누르세요.",
                version=release.version,
            ),
            15000,
        )

    def show_update(self) -> None:
        UpdateDialog(self, self._pending_release).exec()

    def set_colorblind(self, on: bool) -> None:
        """Result colour maps readable with red-green colour blindness (remembered)."""
        prefs.set_colorblind(on)
        self.viewer.colorblind = bool(on)
        self.show_result()

    def toggle_theme(self) -> None:
        """Switch between the light and the dark look and remember the choice."""
        self.set_theme("dark" if self.theme.name == "light" else "light")

    def set_theme(self, name: str) -> None:
        """The light or the dark look, a key of theme.THEMES (remembered)."""
        prefs.set_theme(name)
        self._apply_look()

    def set_text_size(self, size: str) -> None:
        """Text size of the whole window, a key of theme.TEXT_SIZES (remembered)."""
        prefs.set_text_size(size)
        self._apply_look()

    def set_contrast(self, on: bool) -> None:
        """High-contrast colours (remembered)."""
        prefs.set_contrast(on)
        self._apply_look()

    def _apply_look(self) -> None:
        app = QApplication.instance()
        self.theme = theme.apply(app, prefs.theme(), prefs.text_size(), prefs.contrast())
        self._tick_look()
        for holder, icon_name in self._icons:
            holder.setIcon(theme.icon(icon_name))
        self._rule.setStyleSheet(f"color: {self.theme.border};")
        self.viewer.apply_theme(self.theme)
        self.panels[STEP_OPEN].shelf.refresh_theme()
        self.sim_btn.setIcon(theme.icon("play"))
        self.nav.fit_text()
        self.nav.viewport().update()
        self._fit_toolbar()
        if self.project is not None:
            self.panels[self.nav.currentRow()].refresh()
        if self.result is not None and self.nav.currentRow() == STEP_RESULT:
            self.show_result()
        QTimer.singleShot(0, self.fit_side)

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        files = prefs.recent_files()
        if not files:
            self.recent_menu.addAction(tr("(최근에 연 파일이 없습니다)")).setEnabled(False)
        for path in files:
            self.recent_menu.addAction(path.name, lambda p=path: self.open_path(p)).setToolTip(
                str(path)
            )

    def _restore_window_state(self, splitter: QSplitter) -> None:
        geometry, sizes = prefs.window_state()
        if geometry:
            self.restoreGeometry(geometry)
        if sizes and len(sizes) == 2:
            splitter.setSizes(sizes)
        self._splitter = splitter

    def _save_window_state(self) -> None:
        prefs.set_window_state(bytes(self.saveGeometry().data()), self._splitter.sizes())

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if not self.may_discard():
            event.ignore()
            return
        self._drop_job()  # don't leave a solve running behind a closed window
        self._autosave_timer.stop()
        prefs.clear_autosave()
        self._save_window_state()
        self.viewer.shutdown()
        super().closeEvent(event)

    # --- autosave / recovery ----------------------------------------------------------

    def _autosave(self) -> None:
        if self.project is None or not self._dirty or self._busy:
            return
        try:
            prefs.write_autosave(self.project, self.project_path or self.project.source_path)
            log.info("autosaved")
        except Exception:  # never let the timer kill the app
            log.exception("autosave failed")

    def offer_recovery(self) -> bool:
        """At start-up: load the autosave left by an unclean exit if the user wants it."""
        pending = prefs.pending_autosave()
        if pending is None:
            return False
        source = pending["source"] or tr("이름 없는 프로젝트")
        when = pending["time"][:16].replace("T", " ")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(tr("작업 복구"))
        box.setText(
            tr(
                "지난번에 저장하지 않은 작업이 있습니다({when}, {source}).\n복구할까요?",
                when=when,
                source=source,
            )
        )
        restore = box.addButton(tr("복구"), QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton(tr("버리기"), QMessageBox.ButtonRole.DestructiveRole)
        later = box.addButton(tr("나중에"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(restore)
        box.setEscapeButton(later)
        box.exec()
        if box.clickedButton() is restore:
            return self.recover()
        if box.clickedButton() is discard:
            prefs.clear_autosave()
        else:
            prefs.set_autosave_aside()  # asked again at the next start
        return False

    def recover(self) -> bool:
        pending = prefs.pending_autosave()
        if pending is None:
            return False
        try:
            project = load_project(pending["path"])
        except (ProjectFileError, KeyError, ValueError) as e:
            self.warn(tr("복구 파일을 읽을 수 없습니다: {error}", error=e))
            prefs.discard_damaged_autosave()
            return False
        source = Path(pending["source"]) if pending["source"] else None
        self._set_project(project, source if source and source.suffix.lower() == SUFFIX else None)
        if source and source.suffix.lower() != SUFFIX:
            project.source_path = source
        self._dirty = True
        self.statusBar().showMessage(
            tr("저장하지 않았던 작업을 복구했습니다. 프로젝트를 저장해 두세요.")
        )
        return True

    def install_crash_dialog(self) -> None:
        """Unhandled exceptions in Qt slots: log (paths.install_excepthook) and tell the user
        instead of dying silently in a windowed build."""
        previous = sys.excepthook

        def hook(exc_type, exc, tb):
            previous(exc_type, exc, tb)
            detail = "".join(traceback.format_exception(exc_type, exc, tb))[-1500:]
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Critical)
            box.setWindowTitle(tr("예상하지 못한 오류"))
            box.setText(
                tr(
                    "프로그램 안에서 오류가 났습니다. 작업 내용은 '프로젝트 저장'으로 보관할 수 "
                    "있습니다.\n\n'문제 보고'를 누르면 로그와 프로젝트를 묶어 저장할 수 있고, "
                    "'문의하기'를 누르면 오류 내용을 채운 문의(GitHub 이슈)를 엽니다."
                )
            )
            box.setDetailedText(detail)
            report = box.addButton(tr("문제 보고"), QMessageBox.ButtonRole.ActionRole)
            contact = box.addButton(tr("문의하기"), QMessageBox.ButtonRole.ActionRole)
            box.addButton(tr("닫기"), QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is report:
                self.report_problem(detail)
            elif box.clickedButton() is contact:
                open_contact(self, detail)

        sys.excepthook = hook

    def report_problem(self, detail: str = "") -> None:
        project_file = None
        if self.project is not None:
            project_file = self._temp_folder() / "kstruct_problem.kst"
            try:
                save_project(self.project, project_file)
            except Exception:  # the report must still be produced
                log.exception("could not save the project for the bug report")
                project_file = None
        extra = {"error.txt": detail} if detail else {}
        self._write(tr("문제 보고 파일"), lambda: save_bug_report(self, project_file, extra))

    # --- navigation ------------------------------------------------------------------

    def _step_available(self, step: int) -> bool:
        if step == STEP_OPEN:
            return True
        if self.project is None:
            return False
        if step == STEP_RESULT:
            return self.result is not None
        return True

    def _step_done(self, step: int) -> bool:
        """Whether the step's input is complete (ticked in the navigator)."""
        p = self.project
        if p is None:
            return False
        if step == STEP_OPEN:
            return bool(p.parts)
        if step == STEP_MATERIAL:
            parts = p.structural_parts()
            return bool(parts) and all(part.material_id for part in parts)
        if step == STEP_FIXTURE:
            return bool(p.fixtures) or planes_support(analysis_project(p))
        if step == STEP_LOAD:
            return bool(p.loads) or any(b.preload for b in p.bolts)
        if step == STEP_MESH:
            return self.mesh is not None
        return self.result is not None

    def _update_nav(self) -> None:
        for i in range(self.nav.count()):
            item = self.nav.item(i)
            flags = item.flags()
            if self._step_available(i):
                item.setFlags(flags | Qt.ItemFlag.ItemIsEnabled)
            else:
                item.setFlags(flags & ~Qt.ItemFlag.ItemIsEnabled)
            item.setData(theme.STEP_DONE, self._step_done(i))
        self.update_footer()

    def update_footer(self) -> None:
        """The buttons under the panel: always the one thing to do next, in the accent
        colour, and nothing that does not apply. Also the guide strip above it."""
        row = max(0, self.nav.currentRow())
        solve = self.panels[STEP_SOLVE]
        solving = solve.progress.isVisibleTo(solve.job_row)
        on_solve = row == STEP_SOLVE
        missing = self._first_missing() if on_solve and self.project is not None else None
        solved = self.result is not None
        self.prev_btn.setEnabled(row > 0)
        self.sim_btn.setVisible(self.project is not None and row < STEP_SOLVE and not solving)
        solve.job_row.setVisible(solving or (on_solve and bool(solve.status.text())))
        solve.run.setVisible(on_solve and not solving)
        solve.run.setText(tr("다시 해석") if solved else tr("해석 시작"))
        theme.mark(solve.run, primary="false" if solved or missing is not None else "true")
        self.panels[STEP_RESULT].report.setVisible(row == STEP_RESULT and solved)
        if on_solve:
            self.next_btn.setVisible(not solving and (solved or missing is not None))
            self.next_btn.setText(
                tr("{step} 단계로 가기", step=tr(STEP_NAMES[missing]))
                if missing is not None
                else tr("결과 보기")
            )
            self.next_btn.setEnabled(True)
            theme.mark(self.next_btn, primary="true")
        else:
            self.next_btn.setVisible(row != STEP_RESULT)
            self.next_btn.setText(tr("다음 단계"))
            self.next_btn.setEnabled(row < STEP_RESULT and self._step_available(row + 1))
            theme.mark(self.next_btn, primary="true" if self._step_done(row) else "false")
        self.update_guide()

    def update_guide(self) -> None:
        self.guide.show_state(*self.stage().guide())

    def _first_missing(self) -> int | None:
        """The first step whose input the analysis still needs."""
        return next((step for ok, _, step in self.checks() if not ok and step is not None), None)

    def _next(self) -> None:
        row = self.nav.currentRow()
        missing = self._first_missing() if row == STEP_SOLVE else None
        self._go(row + 1 if missing is None else missing)

    def _go(self, step: int) -> None:
        if 0 <= step < len(self.panels) and self._step_available(step):
            self.nav.setCurrentRow(step)

    def _nav_changed(self, step: int) -> None:
        if step < 0:
            return
        if not self._step_available(step):
            self._go(STEP_OPEN)
            return
        if self.stack.currentIndex() != step:
            self.statusBar().clearMessage()  # it was about the step left behind
        self.stack.setCurrentIndex(step)
        if self.project is not None:
            self.panels[step].refresh()
        self.panels[STEP_OPEN].bolt_box.stop_picking()
        self.viewer.pick_mode = "part" if step == STEP_OPEN else "face"
        self.viewer.selection_enabled = step in (STEP_OPEN, STEP_FIXTURE, STEP_LOAD, STEP_MESH)
        if step != STEP_RESULT:
            self.viewer.clear_result()
        self.viewer.set_highlight([])
        self.viewer.preview_load(None)
        self.viewer.measuring_enabled = step != STEP_RESULT  # the deformed shape is drawn
        if step in (STEP_OPEN, STEP_FIXTURE, STEP_LOAD, STEP_MESH):
            self.viewer.set_selection([])
        self.viewer.show_mesh(self.mesh if step == STEP_MESH else None)
        if step == STEP_RESULT and self.result is not None:
            self.show_result()
        self._update_nav()
        self.fit_side()

    # --- project lifecycle -----------------------------------------------------------

    def _set_project(self, project: Project, path: Path | None = None) -> None:
        self._forget_results()
        self.project = project
        self.project_path = path
        self.viewer.load_project(project)
        for part in project.parts:
            if not part.visible:
                self.viewer.set_part_visible(part.id, False)
        self._base_shapes = {p.id: p.base_shape for p in project.parts}
        self._show_floor()
        self._annotate()
        self.panels[STEP_OPEN].refresh()
        self._update_nav()
        # a new model starts at step 1: staying on step 7 left the previous model's verdict
        # card on screen while the navigator had already disabled the result step
        if self.nav.currentRow() != STEP_OPEN:
            self._go(STEP_OPEN)
        self.stack.setCurrentIndex(STEP_OPEN)
        self._show_pane()
        self.fit_side()  # the assembly boxes appear with a model
        self._reset_history()
        name = path.name if path else (project.source_path.name if project.source_path else "")
        self.setWindowTitle(f"KStruct — {name}" if name else tr("KStruct — 부품 강도 해석"))

    def _forget_results(self) -> None:
        """Another project: nothing solved before has to do with it."""
        self._drop_job()  # its answer would be shown as the next project's
        self._runs.clear()
        self._run = None
        self.mesh = self.result = self.summary = None
        self.case_results = self.overview = None
        self.previous = self._solved_numbers = None
        self.reference, self.compare_view = None, None
        self._trial_material = self._mesh_check_line = self._envelope = None
        self.showing_envelope = False
        self._solved_quality = None

    def new_project(self) -> None:
        if not self.may_discard():
            return
        self._forget_results()
        self.project = None
        self.project_path = None
        self._dirty = False
        prefs.clear_autosave()  # given up on purpose
        self.viewer.set_floor(None)
        self.viewer.annotate([], [])
        self.viewer.plotter.clear_actors()
        self.viewer.plotter.render()
        self.panels[STEP_OPEN].refresh()
        self._go(STEP_OPEN)
        self._update_nav()
        self._show_pane()
        self._reset_history()
        self.setWindowTitle(tr("KStruct — 부품 강도 해석"))

    def open_file(self) -> None:
        if not self.may_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("모델 열기"), prefs.last_dir(), tr(CAD_FILTER)
        )
        if path:
            self.load(Path(path))

    def _temp_folder(self) -> Path:
        """This window's own: two running programs wrote the same sample file."""
        if self._temp is None:
            self._temp = tempfile.TemporaryDirectory(prefix="kstruct-", ignore_cleanup_errors=True)
        return Path(self._temp.name)

    def open_sample(self, name: str) -> None:
        if name == "bench":  # a scene of real things, complete with floor and weight
            from kstruct.scenes import bench

            if self._still_running() or not self.may_discard():
                return
            self._set_project(bench())
            self._reset_history()
            return
        path = write_step(SAMPLES[name](), self._temp_folder() / f"kstruct_{name}.step")
        self._sample_files.add(path)
        self.load(path)
        if self.project is not None and self.project.floor is not None:
            # A sample is a set scenario (a wall-mounted bracket…): a floor under it would
            # carry the load straight away, and its loads are chosen in step 4. The floor
            # checkbox turns the floor back on.
            self.project.floor = None
            for case in self.project.cases:
                case.loads = []
            self._show_floor()
            self._annotate()  # the arrow of the weight just taken out
            self.panels[STEP_OPEN].refresh()
            self._reset_history()
        names = SAMPLE_PART_NAMES.get(name, [])
        if self.project is not None and len(names) == len(self.project.parts):
            for part, label in zip(self.project.parts, names, strict=True):
                part.name = tr(label)  # not the temporary file's name "kstruct_bracket"
            self.panels[STEP_OPEN].refresh()
            self._reset_history()
        if self.project is not None:  # what was changed after loading
            self._annotate()
            self._update_nav()

    def open_finished_sample(self) -> None:
        """The bracket with everything filled in, solved right away: shows what the program
        gives before anyone has to learn the steps."""
        self.open_sample("bracket")
        project = self.project
        if project is None:
            return
        part = project.parts[0]
        part.material_id = "s235"

        def face(point) -> FaceRef:
            return FaceRef(part.id, face_at(part.shape, point))

        project.fixtures = [Fixture(FixtureKind.FIXED, [face((0, 30, 40))])]
        project.loads = [Load(LoadKind.FORCE, [face((90, 30, 8))], vector=(0.0, 0.0, -2000.0))]
        self._annotate()
        self._reset_history()
        self._go(STEP_SOLVE)
        self._update_nav()
        self.solve()

    def load(self, path: Path) -> None:
        if path.suffix.lower() == SUFFIX:
            self._load_project_file(path)
            return
        read = self._read_model(path)
        if read is None:
            return
        project, notes = read
        project.floor = default_floor(project)  # a fresh model stands on the floor
        # and is loaded by its own weight to begin with (more loads are added in step 4)
        project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
        self._set_project(project)
        if len(project.parts) > 1:
            self.detect_connections(quiet=True)
        self._reset_history()  # the automatic connections are part of the opened state
        self._dirty = True  # a fresh import has no project file yet
        if path not in self._sample_files:  # built-in samples are not "recent files"
            prefs.remember_file(path)
        self.statusBar().showMessage(
            " ".join(
                [tr("{file}: 부품 {n}개를 불러왔습니다.", file=path.name, n=len(project.parts))]
                + notes
            )
        )
        if project.import_notes:
            self.warn("\n\n".join(project.import_notes))

    def _read_model(self, path: Path) -> tuple[Project, list[str]] | None:
        """Read a CAD or mesh file: the project and what to tell the user about it, or
        None (after saying why) when it cannot be opened."""
        log.info("open %s", path)
        notes: list[str] = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            project = load_cad(path, notes)
        except GeometryImportError as e:
            log.warning("import failed: %s", e)
            QApplication.restoreOverrideCursor()
            self.warn(str(e))
            return None
        except BaseException:
            QApplication.restoreOverrideCursor()
            raise
        QApplication.restoreOverrideCursor()
        size = suspicious_size(project)
        if size is not None:
            scale = self._ask_scale(path, size)
            if scale != 1.0:
                project = load_cad(path, notes, scale)
        return project, notes

    def _ask_scale(self, path: Path, size: float) -> float:
        """Mesh files do not say their unit: a part of 0.02 mm was drawn in metres. Returns
        the factor to millimetres the user picks."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(tr("모델의 단위 확인"))
        box.setText(
            tr(
                "'{file}'에는 단위가 적혀 있지 않아 mm로 읽었더니, 가장 긴 쪽이 {size}입니다. "
                "원래 어떤 단위로 만든 모델인가요?",
                file=path.name,
                size=f"{size:,.4g} mm",
            )
        )
        choices = {}
        for text, scale in (
            (tr("mm (그대로)"), 1.0),
            (tr("m (1000배)"), 1000.0),
            (tr("인치 (25.4배)"), 25.4),
        ):
            button = QPushButton(text)
            choices[button] = scale
            box.addButton(button, QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        return choices.get(box.clickedButton(), 1.0)

    def open_project(self) -> None:
        if not self.may_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("프로젝트 열기"), prefs.last_dir(), tr(PROJECT_FILTER, suffix=SUFFIX)
        )
        if path:
            self._load_project_file(Path(path))

    def _load_project_file(self, path: Path) -> None:
        try:
            project = load_project(path)
        except ProjectFileError as e:
            self.warn(str(e))
            return
        except (KeyError, ValueError) as e:
            self.warn(tr("프로젝트 파일이 손상되었습니다: {error}", error=e))
            return
        self._set_project(project, path)
        self.mesh = load_project_mesh(path, project)
        self._update_nav()  # step 5 is done when the mesh came with the file
        self._dirty = False
        self._update_nav()
        prefs.remember_file(path)
        extra = tr(" (저장된 메시 포함)") if self.mesh is not None else ""
        self.statusBar().showMessage(
            tr("{file} 프로젝트를 열었습니다.{extra}", file=path.name, extra=extra)
        )

    def save_project(self) -> bool:
        """Save (asking for a file name the first time). False when nothing was written."""
        return self._save(self.project_path)

    def save_project_as(self) -> bool:
        """Save under another name and go on with that file."""
        return self._save(None)

    def _save(self, path: Path | None) -> bool:
        if self.project is None:
            return False
        path = path or self._ask_project_file()
        while path is not None:
            try:
                save_project(self.project, path, self.mesh)
                break
            except Exception as e:  # noqa: BLE001 (OSError, or OCP failing to write a shape)
                log.exception("saving %s failed", path)
                # its folder may be gone (a USB stick, a network drive): the work must
                # still find a place
                path = self._ask_project_file() if self._save_elsewhere(path, e) else None
        if path is None:
            return False
        self.project_path = path
        self._dirty = False
        prefs.clear_autosave()
        prefs.remember_file(path)
        self.statusBar().showMessage(tr("{file}에 저장했습니다.", file=path.name))
        return True

    def _ask_project_file(self) -> Path | None:
        source = self.project_path or self.project.source_path
        default = source.with_suffix(SUFFIX).name if source else ""
        start = str(Path(prefs.last_dir() or ".") / default) if default else prefs.last_dir()
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("프로젝트 저장"), start, tr(PROJECT_FILTER, suffix=SUFFIX)
        )
        return self._target(chosen, SUFFIX) if chosen else None

    def _save_elsewhere(self, path: Path, error: Exception) -> bool:
        """The project could not be written: say so, and whether to try another place."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("확인이 필요합니다"))
        box.setText(self._not_written(path, error))
        elsewhere = box.addButton(tr("다른 곳에 저장…"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(tr("닫기"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(elsewhere)
        box.exec()
        return box.clickedButton() is elsewhere

    def _target(self, chosen: str | Path, extension: str) -> Path | None:
        """The file to write for a name chosen in a file dialog. The dialog asked about
        replacing the name typed, not about the one with the extension added: ask here."""
        path = with_extension(chosen, extension)
        if (
            path != Path(chosen)
            and path.exists()
            and not self._confirm(tr("'{file}' 파일이 이미 있습니다. 바꿔 쓸까요?", file=path.name))
        ):
            return None
        return path

    @staticmethod
    def _not_written(path: Path, error: Exception) -> str:
        return tr(
            "'{file}' 파일을 쓰지 못했습니다. 다른 프로그램에서 열려 있지 않은지, 폴더에 쓸 수 "
            "있는지, 디스크에 빈 공간이 있는지 확인한 뒤 다시 저장하세요.\n({error})",
            file=path.name,
            error=error,
        )

    def _write(self, path: Path | str, action) -> bool:
        """Run something that writes a file; say why when it cannot be written."""
        try:
            action()
        except (OSError, ProjectFileError) as e:
            log.warning("could not write %s: %s", path, e)
            self.warn(self._not_written(Path(path), e))
            return False
        return True

    def detect_connections(self, quiet: bool = False) -> None:
        if self.project is None:
            return
        self.project.connections = reconnect(self.project)
        self.invalidate_mesh()
        self.panels[STEP_OPEN].refresh()
        if not quiet:
            n = len(self.project.connections)
            self.statusBar().showMessage(tr("맞닿은 면 {n}쌍을 찾아 연결했습니다.", n=n))

    # --- assembly --------------------------------------------------------------------

    def add_part_file(self) -> None:
        """Add the parts of another file to the assembly (placed beside the others)."""
        if self.project is None or self._still_running():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("부품 추가"), prefs.last_dir(), tr(CAD_FILTER).replace(" *.kst", "")
        )
        if path:
            self.add_parts_from(Path(path))

    def add_parts_from(self, path: Path, at=None) -> list[int]:
        """Read a CAD / mesh file and append its parts (new ids, same order) to the project,
        beside the others (or where it was dropped: `at`, the 3D view's widget position)
        and on the floor. Returns the new part ids."""
        read = self._read_model(path)
        if read is None:
            return []
        extra, notes = read
        ids = self._add_parts(extra.parts, at)
        prefs.remember_file(path)
        self.statusBar().showMessage(
            " ".join(
                [
                    tr(
                        "{file}: 부품 {n}개를 추가했습니다. 3D 화면에서 끌어 옮기면 다른 "
                        "부품·바닥·벽에 맞춰 붙습니다.",
                        file=path.name,
                        n=len(ids),
                    )
                ]
                + notes
            )
        )
        if extra.import_notes:
            self.warn("\n\n".join(extra.import_notes))
        return ids

    def add_primitive(
        self, kind: str, dims: dict, material_id: str | None = None, mass: float | None = None
    ) -> int | None:
        """Put a basic solid (geometry/primitives.py) into the assembly, or start a new
        assembly with it (on a floor) when nothing is open. Returns its part id."""
        from kstruct.geometry.primitives import PRIMITIVES, PrimitiveError, make_primitive
        from kstruct.model import Part

        if self._still_running():
            return None
        try:
            shape = make_primitive(kind, dims)
        except PrimitiveError:
            self.warn(tr("이 크기로는 도형을 만들 수 없습니다. 치수를 확인하세요."))
            return None
        name = tr(PRIMITIVES[kind][0])
        ids = self.put_parts([Part(0, name, shape, material_id, mass=mass)])
        return ids[0] if ids else None

    def put_parts(self, parts: list, at=None) -> list[int]:
        """Put new parts into the assembly (at: where they were dropped in the 3D view), or
        start a new assembly with them, on a floor and with their own weight, when nothing
        is open. Returns their ids."""
        if not parts or self._still_running():
            return []
        name = parts[0].name
        first = self.project is None
        if first:
            if not self.may_discard():
                return []
            parts[0].id = 0
            project = Project(parts=[parts[0]])
            project.floor = Floor(0.0)
            project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
            self._set_project(project)
            self._reset_history()
            self._dirty = True
            ids = [0]
            for part in parts[1:]:
                ids += self._add_parts([part], None)
            self.viewer.select_parts(ids[-1:])  # what can be done with it is offered above
            self.viewer.fit()
            return ids
        ids = []
        with self._as_one_step():
            for part in parts:  # one after the other: each finds its own free place
                ids += self._add_parts([part], at)
                at = None
            self.ensure_gravity()
        self.viewer.reveal(ids)
        on = self._standing_on(ids[-1])
        self.statusBar().showMessage(
            tr("{name}을(를) '{on}' 위에 놓았습니다. 끌어서 옮길 수 있습니다.", name=name, on=on)
            if on
            else tr("{name}을(를) 추가했습니다. 3D 화면에서 끌어 자리를 잡으세요.", name=name)
        )
        return ids

    def _standing_on(self, part_id: int) -> str | None:
        """Name of a part that the part touches from above, if any."""
        for c in self.project.connections:
            pair = {c.faces_a[0].part_id, c.faces_b[0].part_id}
            if part_id in pair:
                (other,) = pair - {part_id}
                mine, its = self.project.part(part_id), self.project.part(other)
                if bounds([mine.shape])[0][2] >= bounds([its.shape])[0][2]:
                    return tr_data(its.name)
        return None

    # --- real things (the shelf of step 1) -----------------------------------------------

    def add_item(self, item_id: str, at=None) -> list[int]:
        """Take something off the shelf (geometry/catalog.py): an object that is only a
        load goes right in, stock asks for its size first. `at`: where it was dropped."""
        from kstruct.geometry import catalog
        from kstruct.model import Part
        from kstruct.ui.shelf import StockDialog

        if self._still_running():
            return []
        item = catalog.find(item_id)
        if isinstance(item, catalog.Thing):
            name = tr_data(item.name).split(" (")[0]
            shape = catalog.make_thing(item)
            return self.put_parts([Part(0, name, shape, mass=item.mass, weight_only=True)], at)
        dialog = StockDialog(self, item, self)
        if not dialog.exec():
            return []
        shape, name = dialog.shape(), dialog.name()
        material = dialog.material.currentData()
        return self.put_parts(
            [Part(0, name, shape, material) for _ in range(dialog.count.value())], at
        )

    def add_legs(self, board_id: int, item_id: str) -> list[int]:
        """Four pieces of stock upright under the corners of a board, which goes up onto
        them: a table in one step."""
        from kstruct.geometry import catalog
        from kstruct.model import Part
        from kstruct.ui.shelf import StockDialog

        if self.project is None or self._still_running():
            return []
        board = self.project.part(board_id)
        dialog = StockDialog(self, catalog.find(item_id), self, legs=tr_data(board.name))
        if not dialog.exec():
            return []
        shape, material = dialog.shape(), dialog.material.currentData()
        legs = [Part(0, tr("다리 {n}", n=i + 1), shape, material) for i in range(4)]
        with self._as_one_step():
            before = {p.id: p.placement for p in self.project.parts}
            if not put_on_legs(self.project, board, legs):
                self.warn(tr("다리가 판에 비해 너무 굵습니다. 더 가는 규격을 고르세요."))
                return []
            moved = {p.id for p in self.project.parts if p.placement != before[p.id]}
            ids = self._add_parts(legs, None, placed=True)
            self.project.connections = reconnect(self.project, moved | set(ids))
            self.ensure_gravity()
            self.panels[STEP_OPEN].refresh()
        self.viewer.select_parts([board_id])
        self.viewer.reveal([board_id, *ids])
        self.statusBar().showMessage(
            tr(
                "'{name}'에 다리 4개를 달았습니다. 이제 위에 물건을 올려 보세요.",
                name=tr_data(board.name),
            )
        )
        return ids

    def duplicate_part(self, part_id: int) -> int | None:
        """A copy of the part right next to it."""
        from kstruct.model import Part

        if self.project is None or self._still_running():
            return None
        p = self.project.part(part_id)
        copy = Part(0, p.name, p.base_shape, p.material_id, mass=p.mass, weight_only=p.weight_only)
        if p.base is not None:
            set_placement(copy, p.placement)
        (pid,) = self._add_parts([copy], None, beside=p)
        self.viewer.reveal([pid])
        return pid

    def set_part_role(self, part_id: int, weight_only: bool) -> None:
        """Only a load (its weight goes into what it stands on), or a part whose strength
        is calculated."""
        part = self.project.part(part_id)
        if part.weight_only == weight_only:
            return
        part.weight_only = weight_only
        for c in self.project.connections:
            ids = {r.part_id for r in (*c.faces_a, *c.faces_b)}
            if weight_only and part_id in ids and c.kind == ConnectionKind.BONDED:
                c.kind, c.friction = ConnectionKind.CONTACT, RESTING_FRICTION
        self.ensure_gravity()
        self._part_edited()

    def set_part_mass(self, part_id: int, mass: float | None) -> None:
        part = self.project.part(part_id)
        if part.mass != mass:
            part.mass = mass
            self._part_edited()

    def _part_edited(self) -> None:
        self.invalidate_mesh()
        self.viewer.sync_parts(self.project)
        self.panels[STEP_OPEN].refresh()
        self._annotate()
        self._update_nav()

    def fix_part(self, part_id: int, where: str) -> bool:
        """Hold a part still by one of its sides: "bottom" (anchored to the floor), "-x",
        "+x", "-y", "+y" (screwed to a wall on that side) or "holes" (bolted through
        them). "floor": the undersides of everything that stands on the floor."""
        from kstruct.geometry.face_info import end_faces, hole_faces

        part = self.project.part(part_id)
        if where == "floor":
            refs = quick_faces(self.project, "bottom")
            faces = [r.face_index for r in refs]
        elif where == "holes":
            faces = hole_faces(part.shape)
        else:
            axis, side = {"bottom": (2, -1)}.get(where) or (
                "xy".index(where[1]),
                1 if where[0] == "+" else -1,
            )
            faces = end_faces(part.shape, axis, side)
        if not faces:
            self.warn(
                tr("이 부품에는 뚫린 구멍이 없습니다.")
                if where == "holes"
                else tr("그쪽에 평평한 면이 없습니다. 3단계에서 고정할 면을 직접 클릭해 고르세요.")
            )
            return False
        if where != "floor":
            refs = [FaceRef(part_id, i) for i in faces]
        taken = {r for f in self.project.fixtures if f.kind == FixtureKind.FIXED for r in f.faces}
        if not set(refs) <= taken:
            self.project.fixtures.append(Fixture(FixtureKind.FIXED, refs))
            self._conditions_edited()
        self.statusBar().showMessage(
            tr("바닥에 닿은 곳을 모두 고정했습니다. 3단계에서 바꿀 수 있습니다.")
            if where == "floor"
            else tr(
                "'{name}'을(를) 고정했습니다. 3단계에서 바꿀 수 있습니다.", name=tr_data(part.name)
            )
        )
        return True

    def unfix_part(self, part_id: int) -> None:
        """Take away every fixture of the part."""
        before = len(self.project.fixtures)
        for f in self.project.fixtures:
            f.faces = [r for r in f.faces if r.part_id != part_id]
        self.project.fixtures = [f for f in self.project.fixtures if f.faces]
        if len(self.project.fixtures) != before:
            self._conditions_edited()

    def _conditions_edited(self) -> None:
        self._project_changed()
        self.panels[STEP_OPEN].refresh()

    def simulate(self) -> None:
        """One click from a built scene to its result: what has an obvious default is
        filled in (and named), then the model is solved. Anything only the user can know
        takes them to the step that asks for it."""
        project = self.project
        if project is None or self._still_running():
            return
        filled = []
        plain = standards.project_materials(project).get(PLAIN_STEEL)
        bare = [p for p in analysis_project(project).parts if p.material_id is None]
        if bare and plain is not None:
            for part in bare:
                part.material_id = PLAIN_STEEL
            filled.append(tr("재료 = {name}", name=tr_data(plain.name)))
        if project.analysis == AnalysisKind.STATIC and not all(c.loads for c in project.cases):
            self.ensure_gravity()
            filled.append(tr("하중 = 자기 무게"))
        if not project.fixtures and project.floor is None and not project.walls:
            project.floor = default_floor(project)
            filled.append(tr("받침 = 바닥"))
        if filled:
            self._show_floor()
            self._project_changed()
            for panel in self.panels:
                panel.refresh()
        missing = self._first_missing()
        if missing is not None:
            text = next(t for ok, t, _ in self.checks() if not ok)
            self._go(missing)
            self.statusBar().showMessage(text, 10_000)
            return
        self._go(STEP_SOLVE)
        if self.result is not None:  # nothing changed since the last run
            self._go(STEP_RESULT)
            return
        self.solve()
        if filled:
            self.statusBar().showMessage(
                tr("정하지 않은 값은 이렇게 정했습니다: {values}", values=", ".join(filled)), 20_000
            )

    def _add_parts(self, parts: list, at, beside=None, placed: bool = False) -> list[int]:
        """beside: the part a copy is put next to. placed: they are where they belong."""
        project = self.project
        support = self._place_for(parts, beside) if at is None and not placed else None
        # never the id of a removed part: undoing the removal looks its shape up by id
        next_id = max([-1, *self._base_shapes, *(p.id for p in project.parts)]) + 1
        names = {p.name for p in project.parts}
        added = []
        # parts of one file keep their relative position: move them together
        for i, part in enumerate(parts):
            part.id = next_id + i
            if part.name in names:
                n = 2
                while f"{part.name} ({n})" in names:
                    n += 1
                part.name = f"{part.name} ({n})"
            names.add(part.name)
            project.parts.append(part)
            added.append(part)
            self._base_shapes[part.id] = part.base_shape
        placed = (
            placed
            or len(added) == 1
            and (
                (support is not None and place_on(project, added[0], support))
                or (beside is not None and place_next_to(project, added[0], beside))
            )
        )
        if added and not placed:
            delta = self._new_parts_place(added, at)
            for part in added:
                move_part(part, delta)
        self.viewer.sync_parts(project)
        self.viewer.select_parts([p.id for p in added])
        self._show_floor()
        if len(project.parts) > 1:
            project.connections = reconnect(project, {p.id for p in added})
        self.invalidate_mesh()
        self.panels[STEP_OPEN].refresh()
        self._annotate()
        self._update_nav()
        return [p.id for p in added]

    def _place_for(self, parts: list, beside):
        """The part a new thing goes on top of: the chosen one, or what the chosen thing
        (or the original of a copy) stands on. None: on the floor, beside the others."""
        if len(parts) != 1 or not parts[0].weight_only:
            return None
        project = self.project
        chosen = beside.id if beside is not None else next(iter(self.viewer.selected_parts), None)
        if chosen is None:
            return None
        part = project.part(chosen)
        if beside is None and not part.weight_only:
            return part
        for c in project.connections:
            pair = [c.faces_a[0].part_id, c.faces_b[0].part_id]
            if chosen in pair:
                other = project.part(pair[1 - pair.index(chosen)])
                if not other.weight_only:
                    return other
        return None

    def _new_parts_place(self, added: list, at) -> np.ndarray:
        """Movement (4x4) for newly added parts: beside the others, or standing on the
        floor where the user dropped the file (`at`: widget position in the 3D view)."""
        project = self.project
        lo, hi = bounds([p.shape for p in added])
        others = [p for p in project.parts if p.visible and p not in added]
        floor = (
            project.floor.height
            if project.floor is not None
            else (bounds([p.shape for p in others])[0][2] if others else lo[2])
        )
        if at is not None:
            under = self.viewer.standing_point(at[0], at[1])
            if under is not None and under[1] is not None and len(added) == 1:
                moving = body(added[0].shape)  # dropped onto a part: it goes on top
                base = np.array([*(0.5 * (moving.lo + moving.hi))[:2], moving.lo[2]])
                tol = 1e-6 * max(1.0, float(np.max(moving.hi - moving.lo)))
                delta = land(moving, [body(p.shape) for p in others], base, under[0], tol)
                if delta is not None:
                    return translation(delta)
            point = self.viewer.ground_point(at[0], at[1], floor)
            if point is not None:
                centre = 0.5 * (lo + hi)
                return translation([point[0] - centre[0], point[1] - centre[1], floor - lo[2]])
        probe = added[0]
        before = probe.placement
        place_beside(project, probe)  # works out where the first one goes...
        delta = matrix(probe.placement) @ np.linalg.inv(matrix(before))
        set_placement(probe, before)  # ...and the caller moves them all as a group
        return delta

    def move_part(self, part_id: int, m: np.ndarray, keep_selection: bool = False) -> None:
        """Move a part rigidly (4x4 world matrix), then find the touching faces again
        (keeping the connection kinds the user chose) and redraw."""
        if self.project is None or self._still_running():
            self.viewer.plotter.render()  # back where it was dragged from
            return
        move_part(self.project.part(part_id), m)
        move_conditions(self.project, part_id, m)
        if not keep_selection:
            self.viewer.set_selection([])
        self.viewer.sync_parts(self.project)
        self._show_floor()
        if len(self.project.parts) > 1:
            self.project.connections = reconnect(self.project, {part_id})
        self.invalidate_mesh()
        self.panels[STEP_OPEN].refresh()
        self._annotate()
        self._update_nav()

    def remove_part(self, part_id: int) -> None:
        """Delete a part and everything that refers to it."""
        project = self.project
        if project is None or len(project.parts) < 2 or self._still_running():
            return
        name = tr_data(project.part(part_id).name)

        def keep(refs) -> bool:
            return all(r.part_id != part_id for r in refs)

        # undo brings the part back; ask only when work put into it would go as well
        conditions = [f.faces for f in project.fixtures]
        conditions += [ld.faces for case in project.cases for ld in case.loads]
        conditions += [[b.hole_a, b.hole_b] for b in project.bolts]
        if not all(keep(refs) for refs in conditions) and not self._confirm(
            tr("'{name}' 부품과 그 부품에 지정한 조건을 지울까요?", name=name)
        ):
            return

        project.parts = [p for p in project.parts if p.id != part_id]
        project.fixtures = [f for f in project.fixtures if keep(f.faces)]
        for case in project.cases:
            case.loads = [ld for ld in case.loads if keep(ld.faces)]
        project.connections = [
            c for c in project.connections if keep(c.faces_a) and keep(c.faces_b)
        ]
        project.bolts = [b for b in project.bolts if keep([b.hole_a, b.hole_b])]
        project.mesh_refinements = [r for r in project.mesh_refinements if keep(r.faces)]
        self.viewer.sync_parts(project)
        self._show_floor()
        self.invalidate_mesh()
        self.panels[STEP_OPEN].refresh()
        self._annotate()
        self._update_nav()

    def floor_changed(self) -> None:
        self._show_floor()
        self.invalidate_mesh()  # the mesh stays valid, but results do not
        self.panels[STEP_OPEN].refresh()
        self._update_nav()

    def _show_floor(self) -> None:
        """Draw the floor and the walls, and mark the faces resting on them."""
        project = self.project
        if project is None or not project.parts or (project.floor is None and not project.walls):
            self.viewer.set_support_faces([])
            self.viewer.set_floor(None)
            return
        lo, hi = bounds([p.shape for p in project.parts])
        height = project.floor.height if project.floor is not None else None
        self.viewer.set_support_faces(support_faces(project))
        self.viewer.set_floor(height, lo, hi, project.walls)

    def ensure_gravity(self) -> bool:
        """Put the parts' own weight (−Z) into every load case that has no gravity yet.
        Returns True when something was added."""
        added = False
        for case in self.project.cases:
            if not any(ld.kind == LoadKind.GRAVITY for ld in case.loads):
                case.loads.append(Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY)))
                added = True
        if added:
            self._annotate()
        return added

    # --- changes ---------------------------------------------------------------------

    def invalidate_mesh(self) -> None:
        self._dirty = True
        self.mesh = None
        self.viewer.clear_problem()
        self._refresh_result()
        if self.nav.currentRow() == STEP_MESH:
            self.viewer.show_mesh(self.mesh)  # not the lines of the mesh just given up
        self._record()

    def _refresh_result(self) -> None:
        """After an edit: keep the result when nothing it depends on changed (judged
        again), bring back one solved earlier for exactly this state, else drop it."""
        run = self._runs.get(self.project)
        if run is None:
            self._invalidate_result()
            return
        if run is not self._run:
            self.previous = run.previous
        self._adopt(run)
        self._update_nav()

    def _invalidate_result(self) -> None:
        self._run = None
        self._trial_material = None
        self._mesh_check_line = None
        self._envelope = None
        self.showing_envelope = False
        if self._solved_numbers is not None:  # what the run being discarded came to
            self.previous, self._solved_numbers = self._solved_numbers, None
        self.result = self.summary = None
        self.case_results = self.overview = None
        self._update_nav()
        if self.nav.currentRow() == STEP_RESULT and not self._restoring:
            self._go(STEP_SOLVE)  # its verdict and colours are of what is no more

    def _project_changed(self) -> None:
        self._dirty = True
        self.viewer.clear_problem()
        self.viewer.update_looks()
        self.fit_side()
        self._refresh_result()
        self._annotate()
        self._record()

    # --- undo / redo -----------------------------------------------------------------

    def _document(self) -> str:
        return json.dumps(to_document(self.project), ensure_ascii=False, sort_keys=True)

    def _reset_history(self) -> None:
        """A project was opened or closed: nothing to undo yet."""
        self._history.clear()
        self._future.clear()
        self._baseline = self._document() if self.project is not None else None
        self._update_undo_actions()

    def _record(self) -> None:
        """Remember the state before the change that just happened (called after every
        edit; edits that did not change the project document are ignored)."""
        if self.project is None or self._restoring:
            return
        self._stop_outdated_job()
        if self._one_step:
            return  # recorded when the whole action is done
        doc = self._document()
        if doc == self._baseline:
            return
        if self._baseline is not None and _conditions(doc) == _conditions(self._baseline):
            self._baseline = doc  # only another load case is being looked at
            return
        if self._baseline is not None and not self._still_typing():
            self._history.append(self._baseline)
            del self._history[:-MAX_UNDO]
        self._future.clear()
        self._baseline = doc
        self._update_undo_actions()

    @contextmanager
    def _as_one_step(self):
        """Several changes made by one click are undone by one click."""
        self._one_step += 1
        try:
            yield
        finally:
            self._one_step -= 1
        self._record()

    def _still_typing(self) -> bool:
        """Whether this change continues the last one: every key typed into a number box
        reports itself (1, 15, 150, 1500), which is one step to undo."""
        box = QApplication.focusWidget()
        box = box if isinstance(box, QAbstractSpinBox) else None
        now = time.monotonic()
        same = box is not None and box is self._typed[0] and now - self._typed[1] < TYPING_PAUSE
        self._typed = (box, now)
        return same and bool(self._history)

    def _update_undo_actions(self) -> None:
        if hasattr(self, "undo_action"):
            self.undo_action.setEnabled(bool(self._history))
            self.redo_action.setEnabled(bool(self._future))

    def undo(self) -> None:
        self._step_history(self._history, self._future, tr("실행 취소했습니다."))

    def redo(self) -> None:
        self._step_history(self._future, self._history, tr("다시 실행했습니다."))

    def _step_history(self, source: list[str], target: list[str], message: str) -> None:
        if self.project is None or self._still_running():
            return
        self._record()  # an edit that has not reported itself yet
        if not source:
            return
        target.append(self._baseline)
        self._restore(source.pop())
        self.statusBar().showMessage(message)

    def _restore(self, doc: str) -> None:
        """Make the project what the document says (fixtures, loads, materials, settings,
        hidden parts); the mesh survives when nothing it depends on changed."""
        old = self.project
        shapes = {**self._base_shapes, **{p.id: p.base_shape for p in old.parts}}
        self._base_shapes = shapes
        project = from_document(json.loads(doc), shapes)
        self._typed = (None, 0.0)
        self._restoring = True
        try:
            self.project = project
            self.viewer.sync_parts(project)  # parts moved, added or removed
            for part in project.parts:
                self.viewer.set_part_visible(part.id, part.visible)
            self._show_floor()
            if mesh_inputs(old) != mesh_inputs(project):
                self.mesh = None
            self._dirty = True
            self.viewer.clear_problem()
            self._refresh_result()
            self._annotate()
            self.panels[STEP_OPEN].refresh()
            row = self.nav.currentRow()
            if row == STEP_RESULT and self.result is not None:
                self._nav_changed(row)  # another result, or the same judged anew
            elif row == STEP_RESULT:
                self._go(STEP_SOLVE)  # the result is gone
            elif row != STEP_OPEN:
                self.panels[row].refresh()
            if self.nav.currentRow() == STEP_MESH:
                self.viewer.show_mesh(self.mesh)
            self._update_nav()
        finally:
            self._restoring = False
        self._baseline = self._document()  # a panel may normalise a value while refreshing
        self._update_undo_actions()

    def _annotate(self) -> None:
        if self.project is not None:
            self.viewer.annotate(self.project.fixtures, self.project.loads, self.project.bolts)

    def _parts_selected(self, ids: list) -> None:
        panel = self.panels[self.nav.currentRow()]
        if hasattr(panel, "update_parts"):
            panel.update_parts(ids)

    def _selection_changed(self, refs: list) -> None:
        panel = self.panels[self.nav.currentRow()]
        if hasattr(panel, "update_selection"):
            panel.update_selection(refs)
        self.update_guide()

    def readiness(self) -> list[tuple[bool, str]]:
        """(ready, text) of every item of the check before solving."""
        return [(ok, text) for ok, text, _ in self.checks()]

    def checks(self) -> list[tuple[bool, str, int | None]]:
        """The check before solving: (ready, text, step that fixes it)."""
        out = []
        for ok, text, *step in self._check_items():
            out.append((ok, text, step[0] if step else None))
        return out

    def _check_items(self) -> list[tuple]:
        if self.project is None:
            return [(False, tr("모델을 여세요"), STEP_OPEN)]
        everything = active_project(self.project)
        p = analysis_project(everything)
        visible = p.parts
        if everything.parts and not visible:
            return [
                (
                    False,
                    tr(
                        "무게만 주는 물건뿐입니다. 1단계에서 물건을 받칠 구조물(각관·판·CAD 부품)을 "
                        "놓으세요"
                    ),
                    STEP_OPEN,
                )
            ]
        if not visible:
            return [
                (
                    False,
                    tr("모든 부품이 숨겨져 있습니다. 1단계에서 부품을 체크하세요"),
                    STEP_OPEN,
                )
            ]
        missing = [tr_data(x.name) for x in visible if x.material_id is None]
        checks = [
            (True, tr("모델: 부품 {n}개", n=len(visible)), STEP_OPEN),
            (
                not missing,
                tr("재료: 모든 부품 지정됨")
                if not missing
                else tr("재료 미지정: {names}", names=", ".join(missing)),
                STEP_MATERIAL,
            ),
        ]
        if len(everything.parts) > len(visible):
            checks += self._thing_checks(everything, p)
        thermal_bcs = [ld for ld in p.loads if ld.kind in THERMAL_LOADS]
        if p.analysis in (AnalysisKind.STATIC, AnalysisKind.BUCKLING, AnalysisKind.HARMONIC):
            on_floor = planes_support(p)
            if p.fixtures:
                text = tr("고정: {n}개", n=len(p.fixtures))
                if on_floor:
                    text += tr(" + 바닥·벽")
            elif on_floor:
                text = tr("고정: 바닥·벽이 받침") if p.walls else tr("고정: 바닥이 받침")
            elif p.floor is not None or p.walls:
                text = tr(
                    "고정이 없고 바닥이나 벽에 닿은 부품도 없습니다 (1단계 '아래로 내려놓기')"
                )
            else:
                text = tr("고정이 없습니다")
            floating = (p.floor is not None or p.walls) and not on_floor
            checks.append(
                (
                    bool(p.fixtures) or on_floor,
                    text,
                    STEP_OPEN if floating else STEP_FIXTURE,
                )
            )
            if p.analysis == AnalysisKind.STATIC and len(p.cases) > 1:
                empty = [c.name for c in p.cases if not c.loads]
                checks.append(
                    (
                        not empty,
                        tr(
                            "하중: 케이스 {cases}개 모두 계산 ({loads}개)",
                            cases=len(p.cases),
                            loads=len(p.all_loads()),
                        )
                        if not empty
                        else tr("하중이 없는 케이스: {names}", names=", ".join(empty)),
                        STEP_LOAD,
                    )
                )
            else:
                mech = [ld for ld in p.loads if ld.kind not in THERMAL_LOADS]
                text = tr("하중: {n}개", n=len(p.loads)) if p.loads else tr("하중이 없습니다")
                if len(p.cases) > 1:
                    text += tr(" ('{case}' 케이스만 사용)", case=p.case.name)
                if p.analysis == AnalysisKind.HARMONIC:
                    if not mech:
                        text = tr("흔들릴 하중이 없습니다 (열 조건은 진동시키지 않습니다)")
                    checks.append((bool(mech), text, STEP_LOAD))
                else:
                    checks.append((bool(mech or thermal_bcs), text, STEP_LOAD))
        elif p.analysis == AnalysisKind.MODAL:
            checks.append(
                (
                    True,
                    tr("고정: {n}개", n=len(p.fixtures))
                    if p.fixtures
                    else tr("고정 없음: 공중에 떠 있는 상태의 진동수를 구합니다"),
                )
            )
        elif p.thermal_duration > 0:  # over time: any heat condition will do
            checks.append(
                (
                    bool(thermal_bcs),
                    tr(
                        "열 조건: {n}개 · {duration} 동안",
                        n=len(thermal_bcs),
                        duration=format_duration(p.thermal_duration),
                    )
                    if thermal_bcs
                    else tr("4단계에서 열 입력·고정 온도·대류·복사 중 하나 이상을 지정하세요"),
                    STEP_LOAD,
                )
            )
        else:
            has_ref = any(ld.kind in TEMPERATURE_REFERENCES for ld in thermal_bcs)
            checks.append(
                (
                    has_ref,
                    tr("열 조건: {n}개", n=len(thermal_bcs))
                    if has_ref
                    else tr(
                        "4단계에서 '고정 온도', '대류 냉각', '복사 냉각' 중 하나 이상을 지정하세요"
                    ),
                    STEP_LOAD,
                )
            )
        if p.analysis == AnalysisKind.HARMONIC and 0 < p.harmonic_range[1] <= p.harmonic_range[0]:
            text = tr(
                "흔들리는 진동수: 끝({hi:g} Hz)이 시작({lo:g} Hz)보다 커야 합니다",
                lo=p.harmonic_range[0],
                hi=p.harmonic_range[1],
            )
            checks.append((False, text, STEP_SOLVE))
        if p.analysis != AnalysisKind.THERMAL:
            clash = diagnose.conflicting_fixtures(p)
            if clash:
                checks.append(
                    (
                        False,
                        tr(
                            "같은 면에 '완전 고정'과 '강제 변위'가 함께 있습니다: {faces}. "
                            "3단계에서 하나를 지우세요",
                            faces=self.panels[STEP_FIXTURE].describe_faces(clash),
                        ),
                        STEP_FIXTURE,
                    )
                )
        if p.analysis == AnalysisKind.STATIC and (p.plasticity or p.large_deformation):
            reason = nonlinear_unsupported(p)
            checks.append(
                (
                    reason is None,
                    reason or tr("비선형 계산: 하중을 나눠 걸며 반복합니다(더 오래 걸림)"),
                )
            )
        excluded = excluded_by_hidden_parts(self.project)
        if excluded:
            checks.append(
                (
                    True,
                    tr(
                        "숨긴 부품에 지정된 {items}는 해석에서 제외합니다",
                        items=", ".join(excluded),
                    ),
                )
            )
        checks.append(
            (True, tr("메시: 준비됨") if self.mesh else tr("메시: 해석할 때 자동으로 만듭니다"))
        )
        return checks

    @staticmethod
    def _thing_checks(everything: Project, p: Project) -> list[tuple]:
        """What is only a load: does it stand on something, and is it asked for no more."""
        words = {
            "fixed": N_(
                "'{name}'은(는) 무게만 주는 물건이라 고정하거나 볼트로 조일 수 없습니다. 1단계의 "
                "'선택한 부품'에서 '튼튼한지 계산할 부품'으로 바꾸거나 고정을 지우세요"
            ),
            "holds": N_(
                "'{name}'이(가) 다른 부품을 받치고 있습니다. 1단계의 '선택한 부품'에서 '튼튼한지 "
                "계산할 부품'으로 바꾸세요"
            ),
            "mass": N_("'{name}'의 무게를 1단계의 '선택한 부품'에서 입력하세요"),
        }
        bad = [
            (False, tr(words[what], name=tr_data(part.name)), STEP_OPEN)
            for what, part in misused(everything)
        ]
        bad += [
            (
                False,
                tr("'{name}'이(가) 공중에 떠 있습니다. 1단계에서 끌어 올려놓으세요", name=b.name),
                STEP_OPEN,
            )
            for b in p.carried
            if not b.connections and not b.planes
        ]
        mass = fmt(system_of(p), "mass", sum(b.mass for b in p.carried) * 1e3, ",.4g")
        n = sum(len(b.parts) for b in p.carried)
        return bad or [(True, tr("올려놓은 물건: {n}개 · 모두 {mass}", n=n, mass=mass), STEP_OPEN)]

    # --- meshing & solving -----------------------------------------------------------

    def _snapshot(self) -> Project:
        """The project as it is now, for a background job: the user may go on editing."""
        shapes = {p.id: p.base_shape for p in self.project.parts}
        return from_document(json.loads(self._document()), shapes)

    def _start_job(self, job, done, failed, inputs, idle, changed: str, on_progress=None) -> None:
        """Run job(progress) in the background, one at a time. `idle()` puts its panel back
        whatever happens. An edit that changes `inputs()` stops the job with the message
        `changed`: its answer would belong to a model that is no longer there."""

        def ending(then):
            def call(value):
                self._end_job()
                then(value)

            return call

        self._autosave()  # there is none during the job, which may run out of memory
        self._busy = True
        self._job_state = (inputs, inputs(), idle, changed)
        self._job = run_job(job, ending(done), ending(failed), on_progress)

    def _end_job(self) -> None:
        idle = self._job_state[2] if self._job_state is not None else None
        self._busy, self._job, self._job_state = False, None, None
        if idle is not None:
            idle()

    def _drop_job(self) -> None:
        """Stop the running job and forget it; nothing of it comes back."""
        if self._job is not None:
            log.info("job dropped")
            self._job.detach()
            self._end_job()

    def _stop_outdated_job(self) -> None:
        if self._job is None:
            return
        inputs, before, _, message = self._job_state
        if inputs() == before:
            return
        self._drop_job()
        self.statusBar().showMessage(message, 15000)

    def _solve_inputs(self) -> str | None:
        """What the results depend on: another display unit, or another load case looked at
        during a strength run, does not stop it."""
        return result_key(self.project)

    def _still_running(self) -> bool:
        """Say why an action that has to wait for the running job does nothing."""
        if self._busy:
            self.statusBar().showMessage(
                tr("계산 중에는 할 수 없습니다. 끝날 때까지 기다리거나 '취소'를 누르세요."), 8000
            )
        return self._busy

    def build_mesh(self) -> None:
        if self.project is None or self._still_running():
            return
        panel: steps.MeshStep = self.panels[STEP_MESH]
        panel.set_busy(True)
        project = analysis_project(self._snapshot())

        def done(mesh):
            self.mesh = mesh
            self._refresh_result()
            panel.refresh()
            if self.nav.currentRow() == STEP_MESH:
                self.viewer.show_mesh(mesh if panel.show_mesh.isChecked() else None)

        def failed(e):
            if isinstance(e, Cancelled):
                panel.info.setText(tr("메시 만들기를 취소했습니다."))
                return
            self.warn(friendly_error(e))

        self._start_job(
            lambda progress: generate_mesh(project, check=progress.check),
            done,
            failed,
            inputs=lambda: mesh_inputs(self.project),
            idle=lambda: panel.set_busy(False),
            changed=tr("메시 조건이 바뀌어 만들던 메시를 버렸습니다. 다시 만드세요."),
        )

    def cancel_job(self) -> None:
        """Stop the running mesh / solve job at its next checkpoint."""
        if self._job is not None and not self._job.cancelled:
            log.info("job cancel requested")
            self._job.cancel()
            text = tr("취소하는 중… 지금 계산 중인 단계가 끝나면 멈춥니다.")
            # the panel of the job is the one whose cancel button is out
            for step, show in (
                (STEP_SOLVE, self.panels[STEP_SOLVE].show_message),
                (STEP_MESH, self.panels[STEP_MESH].info.setText),
                (STEP_RESULT, self.panels[STEP_RESULT].mesh_check_text.setText),
            ):
                if not self.panels[step].cancel.isHidden():
                    show(text)

    def solve(self) -> None:
        if self.project is None or self._still_running():
            return
        panel: steps.SolveStep = self.panels[STEP_SOLVE]
        self._record()  # an edit that has not reported itself yet
        project, mesh = analysis_project(self._snapshot()), self.mesh
        materials = standards.part_materials(project)
        kind = project.analysis
        key = result_key(self.project)
        log.info(
            "solve %s: parts=%d fixtures=%d loads=%d mesh=%s",
            kind.value,
            len(project.parts),
            len(project.fixtures),
            len(project.loads),
            project.mesh_quality,
        )
        panel.set_progress(0.0, tr("시작"))
        started = time.perf_counter()

        def show_progress(fraction: float, message: str) -> None:
            seconds = time.perf_counter() - started
            clock = tr(" · {seconds:.0f}초", seconds=seconds) if seconds >= 3 else ""
            panel.set_progress(fraction, f"{message}{clock}")

        def job(progress):
            m = mesh
            if m is None:
                progress(0.02, tr("메시 만드는 중 (잠시 걸릴 수 있습니다)"))
                m = generate_mesh(project, check=progress.check)
            if kind == AnalysisKind.MODAL:
                return m, solve_modal(project, m, materials, project.n_modes, progress)
            if kind == AnalysisKind.THERMAL:
                return m, solve_thermal(project, m, materials, progress)
            if kind == AnalysisKind.BUCKLING:
                return m, solve_buckling(project, m, materials, project.n_modes, progress)
            if kind == AnalysisKind.HARMONIC:
                return m, solve_harmonic(project, m, materials, progress)
            return m, solve_cases(project, m, materials, progress)

        def done(value):
            # solved again unchanged: the run being replaced is the one to compare with
            before = self._solved_numbers or self.previous
            new_mesh, raw = value
            run = Run(new_mesh, project.mesh_quality, raw, materials, before)
            self._adopt(run, worst=True)
            self._runs.put(key, run)
            self.previous = before
            self._record()  # the case shown may have changed
            self._update_nav()
            self._go(STEP_RESULT)
            seconds = time.perf_counter() - started
            log.info("solve finished in %.1f s", seconds)
            self.statusBar().showMessage(
                tr("해석을 마쳤습니다 ({seconds:.1f}초).", seconds=seconds)
            )

        def failed(e):
            if isinstance(e, Cancelled):
                panel.show_message(tr("해석을 취소했습니다."))
                return
            log.warning("solve failed: %s: %s", type(e).__name__, e)
            self.report_failure(e, project)

        self._start_job(
            job,
            done,
            failed,
            inputs=self._solve_inputs,
            idle=lambda: panel.set_progress(None, ""),
            changed=tr("조건을 바꿔서 진행 중이던 해석을 멈췄습니다. 다 바꾼 뒤 다시 시작하세요."),
            on_progress=show_progress,
        )

    # --- results ---------------------------------------------------------------------

    def _adopt(self, run: Run, worst: bool = False) -> None:
        """Make a solved run the current result, judged by the project as it is now
        (standard, recommended factors, fatigue settings, names). worst: show the most
        unfavourable load case instead of the active one."""
        project = analysis_project(self.project)
        pack = standards.effective_pack(project)
        # work everything out before anything of the last run is replaced
        result, shown = run.raw, self.project.active_case
        case_results = overview = None
        if isinstance(result, list):  # strength: one result per load case
            names = [c.name for c in project.cases]
            case_results = [
                (name, r, summarize(with_case(project, i), r, pack))
                for i, (name, r) in enumerate(zip(names, result, strict=True))
            ]
            summaries = [s for _, _, s in case_results]
            overview = compare_cases(names, summaries) if len(names) > 1 else None
            if worst:
                shown = overview.worst if overview else 0
            shown = min(shown, len(case_results) - 1)
            result, summary = case_results[shown][1:]
        elif isinstance(result, ModalResult):
            summary = summarize_modal(project, result)
        elif isinstance(result, ThermalResult):
            summary = summarize_thermal(project, result, run.materials)
        elif isinstance(result, BucklingResult):
            summary = summarize_buckling(project, result, pack)
        else:  # vibration response: the worst state over the sweep
            summary = summarize(project, result, pack)
        self._run = run
        self._trial_material = self._envelope = None
        self._mesh_check_line = run.mesh_check
        self.showing_envelope = False
        self._solved_quality = run.quality
        self.mesh, self.materials = run.mesh, run.materials
        self.result, self.summary = result, summary
        self.case_results, self.overview = case_results, overview
        self.project.active_case = shown
        self._solved_numbers = self._key_numbers()
        self._configure_result_panel()

    def _configure_result_panel(self) -> None:
        panel: steps.ResultStep = self.panels[STEP_RESULT]
        r = self.result
        if isinstance(r, ModalResult):
            panel.set_fields([("mode", tr("진동 모양 (상대 크기)"))])
            panel.set_modes(r.frequencies)
            panel.animate.setChecked(True)
        elif isinstance(r, ThermalResult):
            panel.set_fields(_translated(THERMAL_FIELDS))
            if r.transient:  # the "mode" selector picks the moment to show
                labels = [format_duration(t) for t in r.times]
                panel.set_modes(r.times, labels, tr("시각"))
                panel.mode.setCurrentIndex(len(labels) - 1)
            else:
                panel.set_modes(None)
            panel.animate.setChecked(False)
        elif isinstance(r, BucklingResult):
            panel.set_fields([("mode", tr("좌굴 모양 (상대 크기)"))])
            panel.set_modes(
                r.factors,
                [tr("{n}차: 하중 ×{f:,.2f}", n=i + 1, f=f) for i, f in enumerate(r.factors)],
            )
            panel.animate.setChecked(True)
        else:
            fields = list(steps.FIELD_LABELS)
            if r.thermal is not None:
                fields += THERMAL_FIELDS
            if self.summary.fatigue is not None:
                fields += [("ffos", N_("피로 안전율")), ("life", N_("예상 수명 (반복 횟수)"))]
            if r.nonlinear is not None and r.nonlinear.plasticity:
                fields += [("peeq", N_("소성 변형률 (영구 변형 정도)"))]
            if r.nonlinear is not None and r.nonlinear.permanent is not None:
                fields += [("perm", N_("하중을 뺀 뒤 남는 변형"))]
            panel.set_fields(_translated(fields))
            panel.set_modes(None)
            panel.animate.setChecked(False)
        self._configure_frequencies(panel)
        self._configure_compare(panel)
        if self.case_results and len(self.case_results) > 1:
            labels = [
                f"{tr_data(name)} — {VERDICT_STYLE[s.verdict][0]} {factor_text(s.governing_fos)}"
                + (tr(" ◀ 가장 불리") if self.overview and i == self.overview.worst else "")
                for i, (name, _, s) in enumerate(self.case_results)
            ]
            if self._envelope_makes_sense():
                labels.append(tr("모든 케이스에서 가장 나쁜 값 (포락)"))
            current = len(self.case_results) if self.showing_envelope else self.project.active_case
            panel.set_cases(labels, current)
        else:
            panel.set_cases(None)
        has_shape = not isinstance(r, ThermalResult)
        panel.scale.setEnabled(has_shape)
        cut = panel.clip.isChecked()  # a section does not move
        panel.animate.setEnabled(has_shape and not cut)
        if cut:
            panel.animate.setChecked(False)
        self._fill_material_trial(panel)
        linear = isinstance(r, StaticResult) and r.nonlinear is None and r.harmonic is None
        panel.mesh_check_box.setVisible(linear and not self.showing_envelope)
        panel.set_checking(self._busy)
        if not self._busy:
            panel.mesh_check_text.setText(self._mesh_check_line or "")

    def _configure_frequencies(self, panel) -> None:
        """Vibration response: the frequency selector and the response curve."""
        r = self.result
        h = r.harmonic if isinstance(r, StaticResult) else None
        if h is None:
            panel.set_frequencies(None)
            return
        lo, hi = h.range
        options = [(tr("가장 불리: {f:,.1f} Hz", f=h.governing), h.governing)]
        for i, fn in enumerate(h.natural):
            if lo <= fn <= hi:
                options.append((tr("{i}차 공진: {f:,.1f} Hz", i=i + 1, f=fn), float(fn)))
        op = self.project.operating_frequency
        if op > 0 and lo <= op <= hi:
            options.append((tr("운전 진동수: {f:,.1f} Hz", f=op), op))
        shown = r.harmonic_frequency
        current = next((i for i, (_, f) in enumerate(options) if abs(f - shown) < 1e-9), None)
        if current is None:
            options.append((tr("고른 진동수: {f:,.1f} Hz", f=shown), shown))
            current = len(options) - 1
        panel.set_frequencies(options, current)
        stress = quantity(system_of(self.project), "stress")
        capacity = min(
            m.yield_strength if m.ductile else m.tensile_strength for m in r.materials.values()
        )
        panel.curve.set_data(
            h.frequencies,
            stress.show(h.stress),
            h.peaks(),
            stress.unit,
            stress.show(capacity),
        )
        panel.curve.set_selected(shown)

    def select_frequency(self, freq: float) -> None:
        """Result panel: show the vibration response at another frequency."""
        r = self.result
        h = r.harmonic if isinstance(r, StaticResult) else None
        if h is None or self._busy:
            return
        lo, hi = h.range
        freq = min(max(float(freq), lo), hi)
        if abs(freq - r.harmonic_frequency) < 1e-9:
            return
        project = analysis_project(self.project)
        self.result = h.state(freq)
        self.summary = summarize(project, self.result, standards.effective_pack(project))
        self._configure_result_panel()
        self.show_result()

    # --- condition templates -------------------------------------------------------------

    def save_template(self, name: str | None = None) -> None:
        """Keep the fixtures and the active case's loads as a named template."""
        from kstruct import paths, templates

        p = self.project
        if p is None or not (p.fixtures or p.loads):
            self.warn(tr("저장할 고정이나 하중이 없습니다."))
            return
        if name is None:
            name, ok = QInputDialog.getText(
                self, tr("조건 묶음 저장"), tr("묶음 이름 (예: 볼트 구멍 고정)")
            )
            if not ok or not name.strip():
                return
        library = templates.load_library(paths.templates_path())
        library[name.strip()] = templates.make_template(p, p.fixtures, p.loads)
        where = paths.templates_path()
        if not self._write(where, lambda: templates.save_library(where, library)):
            return
        self.statusBar().showMessage(
            tr("조건 묶음 '{name}'을 저장했습니다.", name=name.strip()), 5000
        )

    def template_names(self) -> dict[str, dict]:
        """Shown name -> template: the built-in ones first, then the saved ones."""
        from kstruct import paths, templates

        out = {tr(k): v for k, v in templates.BUILT_IN.items()}
        out.update(templates.load_library(paths.templates_path()))
        return out

    def choose_template(self) -> None:
        if self.project is None:
            return
        names = list(self.template_names())
        name, ok = QInputDialog.getItem(
            self, tr("조건 묶음 불러오기"), tr("이 모델에 넣을 묶음"), names, 0, False
        )
        if ok and name:
            self.apply_template(name)

    def apply_template(self, name: str) -> tuple[int, int, int]:
        """Add a template's fixtures and loads on this model's matching faces."""
        from kstruct import templates

        template = self.template_names().get(name)
        if template is None or self.project is None:
            return 0, 0, 0
        fixtures, loads, missed = templates.apply_template(self.project, template)
        # one per model (as in step 4): a second gravity would double the weight
        single = {ld.kind for ld in loads} & {
            LoadKind.GRAVITY,
            LoadKind.TEMPERATURE,
            LoadKind.CENTRIFUGAL,
        }
        self.project.loads[:] = [ld for ld in self.project.loads if ld.kind not in single]
        self.project.fixtures.extend(fixtures)
        self.project.loads.extend(loads)
        self._project_changed()
        for step in (STEP_FIXTURE, STEP_LOAD):
            self.panels[step].refresh()
        text = tr(
            "'{name}': 고정 {f}개, 하중 {n}개를 넣었습니다.",
            name=name,
            f=len(fixtures),
            n=len(loads),
        )
        if missed:
            text += tr(" 맞는 면을 찾지 못한 {m}개는 뺐습니다.", m=missed)
        self.statusBar().showMessage(text, 8000)
        return len(fixtures), len(loads), missed

    # --- comparing with a reference result ----------------------------------------------

    def pin_reference(self) -> None:
        """Keep the shown strength result as the reference the next ones are compared
        with (side by side numbers; colours of the difference on the same mesh)."""
        r = self.result
        if not isinstance(r, StaticResult) or not isinstance(self.summary, Summary):
            return
        label = self._run_label(tr("포락") if self.showing_envelope else self._shown_case())
        if r.harmonic is not None:
            label += f", {r.harmonic_frequency:,.1f} Hz"
        if self._trial_material is not None:
            tried = next(iter(r.materials.values()))
            label += tr(", 재료 '{material}'(으)로 바꿔 봄", material=tr_data(tried.name))
        self.reference = (label, self.mesh, r, self.summary)
        self.compare_view = None
        self._configure_compare(self.panels[STEP_RESULT])
        self.show_result()
        self.statusBar().showMessage(tr("이 결과를 비교 기준으로 정했습니다."), 5000)

    def same_mesh_as_reference(self) -> bool:
        if self.reference is None or self.mesh is None:
            return False
        ref = self.reference[1]
        return (
            ref is self.mesh
            or ref.nodes.shape == self.mesh.nodes.shape
            and ref.tets.shape == self.mesh.tets.shape
            and np.array_equal(ref.nodes, self.mesh.nodes)
            and np.array_equal(ref.tets, self.mesh.tets)
        )

    def set_compare_view(self, view: str | None) -> None:
        if view == "diff" and not self.same_mesh_as_reference():
            view = None
        if view == "ref" and self.reference is None:
            view = None
        self.compare_view = view
        self._configure_compare(self.panels[STEP_RESULT])
        self.show_result()

    def _configure_compare(self, panel) -> None:
        r = self.result
        strength = isinstance(r, StaticResult) and isinstance(self.summary, Summary)
        panel.compare_box.setVisible(strength)
        has_ref = self.reference is not None and strength
        same = has_ref and self.same_mesh_as_reference()
        if not same and self.compare_view == "diff" or not has_ref:
            self.compare_view = None
        for box, view, enabled in (
            (panel.compare_diff, "diff", same),
            (panel.compare_ref, "ref", has_ref),
        ):
            box.blockSignals(True)
            box.setChecked(self.compare_view == view)
            box.setEnabled(enabled)
            box.setVisible(has_ref)
            box.blockSignals(False)
        panel.compare_text.setText(self._compare_html(same) if has_ref else "")

    def _compare_html(self, same_mesh: bool) -> str:
        """Reference and current key numbers side by side."""
        label, _, _, ref = self.reference
        now = self.summary
        us = system_of(self.project)

        def change(a, b):
            return f"{(b - a) / a * 100:+.1f}%" if a else ""

        rows = [
            (
                tr("판정 안전율"),
                factor_text(ref.governing_fos),
                factor_text(now.governing_fos),
                change(ref.governing_fos, now.governing_fos),
            ),
            (
                tr("최대 응력"),
                fmt(us, "stress", max(p.max_stress for p in ref.parts), ",.1f"),
                fmt(us, "stress", max(p.max_stress for p in now.parts), ",.1f"),
                change(max(p.max_stress for p in ref.parts), max(p.max_stress for p in now.parts)),
            ),
            (
                tr("최대 변형"),
                fmt(us, "length", ref.max_disp),
                fmt(us, "length", now.max_disp),
                change(ref.max_disp, now.max_disp),
            ),
        ]
        cells = "".join(
            f"<tr><td>{name}</td><td align='right'>{a}</td><td align='right'><b>{b}</b></td>"
            f"<td align='right'>{d}</td></tr>"
            for name, a, b, d in rows
        )
        note = (
            tr("같은 메시라 차이를 색으로 볼 수 있습니다.")
            if same_mesh
            else tr("메시가 달라(형상·메시 변경) 숫자만 비교합니다.")
        )
        return (
            tr("기준: {label}", label=html.escape(label))
            + "<table cellspacing='0' cellpadding='2' width='100%'>"
            + f"<tr><th></th><th align='right'>{tr('기준')}</th>"
            + f"<th align='right'>{tr('지금')}</th><th align='right'>{tr('변화')}</th></tr>"
            + cells
            + "</table>"
            + note
        )

    def _reference_has(self, key: str) -> bool:
        """Whether the reference holds the field shown (no temperature without heat, no
        life without a repeated load…)."""
        if self.reference is None:
            return False
        _, _, r, s = self.reference
        nonlinear = r.nonlinear
        return {
            "temp": r.thermal is not None,
            "flux": r.thermal is not None,
            "ffos": s.fatigue is not None,
            "life": s.fatigue is not None,
            "peeq": nonlinear is not None and nonlinear.plasticity,
            "perm": nonlinear is not None and nonlinear.permanent is not None,
        }.get(key, True)

    def _with_reference(self, fn):
        """Run fn with the reference result standing in for the current one."""
        _, mesh, result, summary = self.reference
        saved = self.mesh, self.result, self.summary
        self.mesh, self.result, self.summary = mesh, result, summary
        try:
            return fn()
        finally:
            self.mesh, self.result, self.summary = saved

    def check_mesh(self) -> None:
        """Solve the shown load case once more on the next finer mesh and report how much
        the governing safety factor and the largest displacement moved (meshcheck.py)."""
        r = self.result
        if not isinstance(r, StaticResult) or r.nonlinear is not None or self._still_running():
            return
        panel: steps.ResultStep = self.panels[STEP_RESULT]
        quality = self._solved_quality or self.project.mesh_quality
        target = meshcheck.finer(quality)
        if target is None:
            panel.mesh_check_text.setText(
                tr(
                    "이미 가장 세밀한 메시입니다. 5단계에서 응력이 큰 면만 더 세밀하게 할 수 있습니다."
                )
            )
            return
        project = analysis_project(self._snapshot())
        case = with_case(project, project.active_case)
        materials, mesh, summary = r.materials, self.mesh, self.summary
        pack = standards.effective_pack(project)
        panel.set_checking(True)
        self._mesh_check_line = None

        def job(progress):
            progress(0.05, tr("더 세밀한 메시 만드는 중"))
            finer_mesh = generate_mesh(project, target, check=progress.check)
            progress(0.5, tr("다시 계산 중"))
            finer = solve_static(case, finer_mesh, materials)
            return finer_mesh, summarize(case, finer, pack)

        def show_progress(fraction: float, message: str) -> None:
            panel.mesh_check_text.setText(tr("메시 확인 중: {message}", message=message))

        def done(value):
            finer_mesh, finer_summary = value
            check = meshcheck.compare(quality, target, mesh, finer_mesh, summary, finer_summary)
            text = self._mesh_check_text(check)
            if len(project.cases) > 1:  # it says nothing about the other cases
                name = html.escape(tr_data(case.case.name))
                text = tr("케이스 '{case}' — ", case=name) + text
            self._mesh_check_line = text
            if self._run is not None:
                self._run.mesh_check = text
            panel.mesh_check_text.setText(text)

        def failed(e):
            if isinstance(e, Cancelled):
                panel.mesh_check_text.setText(tr("메시 확인을 취소했습니다."))
                return
            panel.mesh_check_text.setText("")
            self.warn(friendly_error(e))

        self._start_job(
            job,
            done,
            failed,
            inputs=self._solve_inputs,
            idle=lambda: panel.set_checking(False),
            changed=tr("조건이 바뀌어 메시 확인을 멈췄습니다."),
            on_progress=show_progress,
        )

    def _mesh_check_text(self, c: meshcheck.MeshCheck) -> str:
        us = system_of(self.project)
        text = tr(
            "<b>메시 확인</b> ({q0} → {q1}, 요소 {n0:,} → {n1:,}개): 안전율 {f0:.2f} → "
            "{f1:.2f} ({df:+.1f}%), 최대 변형 {d0} → {d1} ({dd:+.1f}%).",
            q0=tr(steps.QUALITY_NAMES[c.quality]),
            q1=tr(steps.QUALITY_NAMES[c.finer]),
            n0=c.elements[0],
            n1=c.elements[1],
            f0=c.fos[0],
            f1=c.fos[1],
            df=c.change(c.fos) * 100,
            d0=fmt(us, "length", c.disp[0]),
            d1=fmt(us, "length", c.disp[1]),
            dd=c.change(c.disp) * 100,
        )
        if c.sensitive:
            text += " " + tr(
                "<b>5% 넘게 달라졌습니다: 메시에 따라 달라지는 결과입니다.</b> 5단계에서 더 "
                "세밀한 메시를 고르거나 응력이 큰 면을 세밀하게 해서 다시 풀어 보세요."
            )
        else:
            text += " " + tr("변화가 5% 이내라 지금 메시로 충분합니다.")
        if c.singular_peak is not None:
            text += " " + tr(
                "특이점의 최대 응력({p0} → {p1})은 메시를 바꿀 때마다 계속 커지는 값이라 "
                "판정에 쓰지 않습니다.",
                p0=fmt(us, "stress", c.singular_peak[0], ",.0f"),
                p1=fmt(us, "stress", c.singular_peak[1], ",.0f"),
            )
        return text

    def _fill_material_trial(self, panel: steps.ResultStep) -> None:
        """'재료 바꿔 보기': strength results of a model made of one material."""
        r = self.result
        ok = bool(self.case_results) and len({m.id for m in r.materials.values()}) == 1
        panel.trial_box.setVisible(ok)
        if not ok:
            return
        current = next(iter(r.materials.values())).id
        panel.trial_material.blockSignals(True)
        panel.trial_material.clear()
        for mid, m in offered_materials(self.project).items():
            panel.trial_material.addItem(tr_data(m.name), mid)
        panel.trial_material.setCurrentIndex(max(0, panel.trial_material.findData(current)))
        panel.trial_material.blockSignals(False)
        panel.trial_keep.setEnabled(self._trial_material is not None)

    def try_material(self, material_id: str | None) -> None:
        """Show the strength result as if every part were made of another material.
        Exact without a new analysis for a linear one-material model (whatif.py);
        otherwise say why and leave the result alone."""
        if material_id is None or not self.case_results:
            return
        project = analysis_project(self.project)
        new = offered_materials(self.project)[material_id]
        pack = standards.effective_pack(project)
        back_to_own = {p.material_id for p in project.parts} == {material_id}
        swapped = []
        for i, (name, r, _) in enumerate(self.case_results):
            tried, reason = whatif.swap_material(with_case(project, i), r, new)
            if tried is None:
                if self._confirm(
                    tr(
                        "이 모델은 재료만 바꿔 다시 판정할 수 없습니다: {reason}\n\n"
                        "'{material}'(으)로 바꿔 다시 해석할까요?",
                        reason=reason,
                        material=tr_data(new.name),
                    )
                ):
                    adopt_material(self.project, material_id)
                    for part in project.parts:
                        part.material_id = material_id
                    self._project_changed()
                    self._go(STEP_SOLVE)
                    self.solve()
                return
            summary = summarize(with_case(project, i), tried, pack)
            if back_to_own:
                swapped.append((name, tried, summary))
                continue
            summary.notes.insert(
                0,
                tr(
                    "재료를 '{material}'(으)로 바꿔 본 결과입니다. 응력 분포는 그대로이고 "
                    "변형은 탄성계수 비율만큼 달라집니다(다시 해석하지 않음). 프로젝트에 "
                    "반영하려면 '이 재료로 확정'을 누르세요.",
                    material=tr_data(new.name),
                ),
            )
            swapped.append((name, tried, summary))
        self._trial_material = None if back_to_own else material_id
        self.case_results = swapped
        self._envelope = None
        self.showing_envelope = False
        names = [name for name, _, _ in swapped]
        summaries = [s for _, _, s in swapped]
        self.overview = compare_cases(names, summaries) if len(names) > 1 else None
        index = min(self.project.active_case, len(swapped) - 1)
        _, self.result, self.summary = swapped[index]
        self.materials = self.result.materials
        self._configure_result_panel()
        self.show_result()
        self.statusBar().showMessage(
            tr("'{material}' 기준으로 다시 판정했습니다.", material=tr_data(new.name)), 8000
        )

    def _envelope_makes_sense(self) -> bool:
        """Not after yielding: the strain and the load reached belong to one case."""
        return all(r.nonlinear is None for _, r, _ in self.case_results or [])

    def envelope_result(self) -> tuple[StaticResult, Summary]:
        """(result, summary) of the worst value of every load case at every node."""
        if self._envelope is None:
            project = analysis_project(self.project)
            result = envelope([r for _, r, _ in self.case_results])
            summary = summarize(project, result, standards.effective_pack(project))
            summary.notes.insert(
                0,
                tr(
                    "포락: 케이스 {n}개 중 절점마다 가장 불리한 응력과 가장 큰 변형을 모아 "
                    "보여 줍니다(볼트도 가장 불리한 케이스의 값). 반력은 케이스별로 보세요.",
                    n=len(self.case_results),
                ),
            )
            self._envelope = (result, summary)
        return self._envelope

    def keep_trial_material(self) -> None:
        """Make the tried material the parts' material; the result already shows it."""
        if self._trial_material is None or self.project is None:
            return
        adopt_material(self.project, self._trial_material)
        for part in analysis_project(self.project).parts:
            part.material_id = self._trial_material
        self._trial_material = None
        for _, _, summary in self.case_results or []:
            if summary.notes:
                summary.notes.pop(0)  # no longer a trial
        self.previous, self._solved_numbers = self._solved_numbers, self._key_numbers()
        # the converted results are this project's results from now on
        raw = [r for _, r, _ in self.case_results or []]
        self._run = Run(self.mesh, self._solved_quality or "", raw, self.materials, self.previous)
        self._runs.put(result_key(self.project), self._run)
        self._dirty = True
        self._record()
        self._configure_result_panel()
        self.show_result()
        self.statusBar().showMessage(tr("재료를 바꿨습니다. 결과는 그대로 유효합니다."), 8000)

    def _shown_case(self) -> str:
        """Name of the load case of the strength result being shown."""
        for name, r, _ in self.case_results or []:
            if r is self.result:
                return name
        return self.project.case.name

    def _run_label(self, case: str) -> str:
        """The run a result comes from, in words."""
        quality = self._solved_quality or self.project.mesh_quality
        return tr(
            "{quality} 메시, 요소 {n:,}개, 케이스 '{case}'",
            quality=tr(steps.QUALITY_NAMES.get(quality, quality)),
            n=len(self.result.mesh.tets),
            case=tr_data(case),
        )

    def _case_keys(self) -> list[tuple[str, int]]:
        """(name, how many cases before it have that name) of the cases solved: two may
        bear the same name."""
        names = [name for name, _, _ in self.case_results or []]
        return [(name, names[:i].count(name)) for i, name in enumerate(names)]

    def _shown_key(self) -> tuple[str, int]:
        for key, (_, r, _) in zip(self._case_keys(), self.case_results or [], strict=True):
            if r is self.result:
                return key
        return self._shown_case(), 0

    def _key_numbers(self) -> dict[tuple[str, int], dict] | None:
        """What this strength run came to in each load case, for the comparison with the
        next one."""
        if not isinstance(self.summary, Summary):
            return None
        swept = self.result.harmonic is not None
        cases = self.case_results or [(self._shown_case(), self.result, self.summary)]
        return {
            key: {
                "label": self._run_label(name),
                "swept": swept,  # a vibration response is no load that stands still
                "fos": s.governing_fos,
                "disp": s.max_disp,
                "stress": max(x.max_stress for x in s.parts),
            }
            for key, (name, _, s) in zip(
                self._case_keys() or [self._shown_key()], cases, strict=True
            )
        }

    def _comparison_line(self) -> str | None:
        """This load case against the same one in the run before; not for what is no run
        of its own (the envelope, another material tried, another frequency)."""
        s, r = self.summary, self.result
        if not isinstance(s, Summary) or self.showing_envelope or self._trial_material:
            return None
        prev = (self.previous or {}).get(self._shown_key())
        if prev is None or prev["swept"] != (r.harmonic is not None):
            return None
        if r.harmonic is not None and r.harmonic_frequency != r.harmonic.governing:
            return None

        def delta(a, b):
            return f" ({(b - a) / a * 100:+.1f}%)" if a else ""

        us = system_of(self.project)
        stress = max(x.max_stress for x in s.parts)
        text = tr(
            "<b>이전 해석과 비교</b> ({label}): 안전율 {fos0} → "
            "<b>{fos1}</b>{dfos}, 최대 응력 {stress0} → {stress1}{dstress}, "
            "최대 변형 {disp0} → {disp1}{ddisp}",
            label=prev["label"],
            fos0=factor_text(prev["fos"]),
            fos1=factor_text(s.governing_fos),
            dfos=delta(prev["fos"], s.governing_fos),
            stress0=fmt(us, "stress", prev["stress"], ",.1f"),
            stress1=fmt(us, "stress", stress, ",.1f"),
            dstress=delta(prev["stress"], stress),
            disp0=fmt(us, "length", prev["disp"]),
            disp1=fmt(us, "length", s.max_disp),
            ddisp=delta(prev["disp"], s.max_disp),
        )
        if prev["fos"] and abs(s.governing_fos - prev["fos"]) / prev["fos"] > 0.1:
            text += tr(". 10% 넘게 달라졌으니 무엇이 바뀌었는지 확인하세요.")
        return text

    def select_case(self, index: int) -> None:
        """Result panel: show another load case of the last strength run (the last entry
        is the envelope of all cases)."""
        if not self.case_results or not 0 <= index <= len(self.case_results):
            return
        if index == len(self.case_results):
            if not self._envelope_makes_sense():
                return
            self.result, self.summary = self.envelope_result()
            self.showing_envelope = True
            self._configure_result_panel()
            self.show_result()
            return
        self.showing_envelope = False
        _, self.result, self.summary = self.case_results[index]
        self.project.active_case = index
        self._configure_result_panel()
        self.show_result()

    def _displacement(self) -> np.ndarray:
        r = self.result
        if isinstance(r, (ModalResult, BucklingResult)):
            return r.shapes[max(0, self.panels[STEP_RESULT].mode.currentIndex())]
        if isinstance(r, ThermalResult):
            return np.zeros_like(r.mesh.nodes)
        return r.displacement

    def result_field(self, key: str) -> ResultField:
        """The field to show, in display units; with a reference result pinned, the
        reference's field or the difference (now − reference) on the same mesh."""
        if self.compare_view is not None and not self._reference_has(key):
            return self._display_field(key)
        if self.compare_view == "diff" and self.same_mesh_as_reference():
            now = self._display_field(key)
            ref = self._with_reference(lambda: self._display_field(key))
            diff = now.values - ref.values  # in display units: a °F offset cancels
            lim = float(np.abs(diff).max())
            field = ResultField(
                diff,
                tr("차이 (지금 − 기준): {title}", title=now.title),
                "coolwarm",
                (-lim, lim) if lim > 0 else (-1.0, 1.0),
                now.unit,
            )
            field.extreme = "both" if lim > 0 else "none"
            self.compare_difference = (lim, now.unit)
            return field
        if self.compare_view == "ref" and self.reference is not None:
            field = self._with_reference(lambda: self._display_field(key))
            field.title = tr("기준: {title}", title=field.title)
            return field
        return self._display_field(key)

    def _display_field(self, key: str) -> ResultField:
        field = self._result_field_internal(key)
        # the end worth pointing at: the weakest spot for safety factors and life, both
        # ends for signed values, else the largest
        field.extreme = (
            "min"
            if key in ("fos", "ffos", "life")
            else "both"
            if key in ("ux", "uy", "uz", "p1")
            else "max"
        )
        kind = {
            "vm": "stress",
            "p1": "stress",
            "disp": "length",
            "ux": "length",
            "uy": "length",
            "uz": "length",
            "temp": "temperature",
            "perm": "length",
        }.get(key)
        if kind is None:
            return field
        q = quantity(system_of(self.project), kind)
        field.values = q.show(field.values)
        if field.clim is not None:
            field.clim = (q.show(field.clim[0]), q.show(field.clim[1]))
        field.title = field.title.replace(f"({field.unit})", f"({q.unit})")
        field.unit = q.unit
        return field

    def _result_field_internal(self, key: str) -> ResultField:
        r = self.result
        if key == "mode":
            mag = np.linalg.norm(self._displacement(), axis=1)
            title = (
                tr("좌굴 모양 (상대값)")
                if isinstance(r, BucklingResult)
                else tr("진동 모양 (상대값)")
            )
            return ResultField(mag / (mag.max() or 1.0), title, clim=(0, 1))
        if key in ("temp", "flux"):
            thermal = r if isinstance(r, ThermalResult) else r.thermal
            if key == "temp":
                values = thermal.temperature
                clim = None
                if isinstance(r, ThermalResult) and r.transient:
                    frame = self.panels[STEP_RESULT].mode.currentIndex()
                    values = r.history[frame if frame >= 0 else -1]
                    clim = (float(r.history.min()), float(r.history.max()))  # one scale
                return ResultField(values, tr("온도 (°C)"), "inferno", clim, "°C")
            flux = thermal.heat_flux_magnitude
            if isinstance(r, ThermalResult) and r.transient:
                frame = self.panels[STEP_RESULT].mode.currentIndex()
                if 0 <= frame < len(r.times) - 1:
                    flux = r.flux_magnitude_at(frame)
            return ResultField(flux, tr("열 흐름 (W/m²)"), "magma", None, "W/m²")
        if key == "peeq":
            values = r.nonlinear.plastic_strain * 100
            # scale to the peak so a small yielded spot still stands out
            top = float(values.max()) if values.max() > 0 else 0.2
            return ResultField(values, tr("소성 변형률 (%)"), "YlOrRd", (0, top), "%")
        if key == "perm":
            return ResultField(
                np.linalg.norm(r.nonlinear.permanent, axis=1), tr("남는 변형 (mm)"), unit="mm"
            )
        if key in ("ffos", "life"):
            fatigue = self.summary.fatigue
            target = max(
                standards.effective_pack(self.project).target(m) for m in r.materials.values()
            )
            if key == "ffos":
                values = np.minimum(fatigue.safety_factor, 2 * target)
                return ResultField(values, tr("피로 안전율"), cmap="RdYlGn", clim=(0, 2 * target))
            # log scale: 10^3 (red) ... 10^9 = infinite (green)
            return ResultField(
                np.log10(fatigue.life),
                tr("수명 (10의 거듭제곱 회)"),
                "RdYlGn",
                (3, 9),
                tr("(log10 회)"),
            )
        if key == "vm":
            # non-negative by definition: pin the colour scale at 0 so quadratic
            # interpolation overshoot does not show as a negative minimum
            vm = r.von_mises
            return ResultField(vm, tr("응력 (MPa)"), clim=(0.0, float(vm.max())), unit="MPa")
        if key == "fos":
            pack = standards.effective_pack(self.project)
            target = max(pack.target(m) for m in r.materials.values())
            # clip before display: quadratic interpolation between a capped 100 and a small
            # neighbour would otherwise undershoot and paint false red spots
            values = np.minimum(r.safety_factor, 2 * target)
            return ResultField(values, tr("안전율"), cmap="RdYlGn", clim=(0, 2 * target))
        if key == "disp":
            d = r.displacement_magnitude
            return ResultField(d, tr("변형량 (mm)"), clim=(0.0, float(d.max())), unit="mm")
        if key in ("ux", "uy", "uz"):
            comp = r.displacement[:, "xyz".index(key[1])]
            lim = float(np.abs(comp).max()) or 1.0
            title = tr("변형량 {axis} (mm)", axis=key[1].upper())
            return ResultField(comp, title, "coolwarm", (-lim, lim), "mm")
        p1 = r.principal[:, 0]
        lim = float(np.abs(p1).max()) or 1.0
        return ResultField(p1, tr("최대 주응력 (MPa)"), "coolwarm", (-lim, lim), "MPa")

    def deformation_scale(self, key: str) -> float:
        if isinstance(self.result, ThermalResult) or key == "none":
            return 0.0
        shape_only = isinstance(self.result, (ModalResult, BucklingResult))
        if key == "true" and not shape_only:
            return 1.0  # mode shapes have no physical size
        if key == "custom":
            return float(self.panels[STEP_RESULT].scale_factor.value())
        size = float(np.ptp(self.mesh.nodes, axis=0).max())
        peak = float(np.linalg.norm(self._displacement(), axis=1).max())
        fraction = 0.1 if shape_only else 0.05
        return fraction * size / peak if peak > 0 else 0.0

    def show_result(self) -> None:
        if self.result is None or self.nav.currentRow() != STEP_RESULT:
            return
        panel: steps.ResultStep = self.panels[STEP_RESULT]
        field = self.result_field(panel.field_key())
        manual = panel.manual_range(
            (type(self.result).__name__, panel.field_key(), field.unit, self.compare_view)
        )
        if manual is not None:
            field.clim = manual
        else:
            lo, hi = field.clim or (float(field.values.min()), float(field.values.max()))
            panel.show_range(lo, hi)
        scale = self.deformation_scale(panel.scale_key())
        if isinstance(self.result, (ModalResult, BucklingResult)) or scale == 0.0:
            panel.scale_note.setText("")
        elif scale == 1.0:
            panel.scale_note.setText(tr("변형을 실제 크기로 보여줍니다."))
        else:
            panel.scale_note.setText(
                tr(
                    "변형을 {scale:,.0f}배 확대해서 보여줍니다. 회색 선은 변형 전 모양입니다.",
                    scale=scale,
                )
            )
        clip = None
        section = panel.clip_fraction()
        if section is not None:
            axis, frac = section
            lo, hi = self.mesh.nodes.min(axis=0), self.mesh.nodes.max(axis=0)
            origin = (lo + hi) / 2
            origin[axis] = lo[axis] + frac * (hi[axis] - lo[axis])
            normal = np.zeros(3)
            normal[axis] = -1.0  # keep the lower side, look at the cut face
            clip = (normal, origin)
        has_field = self._reference_has(panel.field_key())
        if self.compare_view is not None and not has_field:
            panel.compare_text.setText(
                self._compare_html(self.same_mesh_as_reference())
                + "<br>"
                + tr("기준 결과에는 이 항목이 없어 지금 결과를 그대로 보여 줍니다.")
            )
        elif self.compare_view == "diff":
            lim, unit = self.compare_difference
            panel.compare_text.setText(
                self._compare_html(True)
                + "<br>"
                + (
                    tr("색으로 본 차이: 최대 {d:.4g} {unit}", d=lim, unit=unit)
                    if lim > 0
                    else tr("<b>차이 없음</b>: 두 결과가 같습니다(최대 차이 0).")
                )
            )
        mesh, displacement = self.mesh, self._displacement()
        if self.compare_view == "ref" and has_field:
            mesh, displacement, scale = self._with_reference(
                lambda: (
                    self.mesh,
                    self._displacement(),
                    self.deformation_scale(panel.scale_key()),
                )
            )
        panel.probe.setText(tr("결과 위를 클릭하면 그 위치의 값을 보여줍니다."))
        self.viewer.show_result(
            mesh,
            displacement,
            field,
            scale,
            symmetric=isinstance(self.result, (ModalResult, BucklingResult)),
            clip=clip,
            markers=panel.markers.isChecked(),
            riders=self._riders(mesh, displacement),
        )
        self._fill_summary(panel)

    def _riders(self, mesh, displacement) -> list:
        """The things standing on the model, moved along with it, for the result view."""
        project = analysis_project(self.project)
        return riding(project, mesh, displacement) if project.carried else []

    def _fill_summary(self, panel: steps.ResultStep) -> None:
        s = self.summary
        color, bg = self.theme.verdict(s.verdict)
        panel.card.setStyleSheet(
            f"QFrame#verdictCard {{ background: {bg}; border: 1px solid {color}; "
            f"border-left: 5px solid {color}; border-radius: 8px; }}"
        )
        panel.card_title.setText(
            f"<span style='font-size:{theme.pt(14)}pt; color:{color}'><b>{s.headline}</b></span>"
        )
        panel.card_body.setTextFormat(Qt.TextFormat.PlainText)  # part names stand in it
        panel.card_body.setText(s.explanation)
        self._fill_gauge(panel)
        lines = []
        r = self.result
        us = system_of(self.project)
        if isinstance(r, ModalResult):
            rows = []
            for i, f in enumerate(r.frequencies):
                px, py, pz = r.participation[i] * 100
                rows.append(
                    tr(
                        "{n}차 <b>{f:,.1f} Hz</b> ({rpm:,.0f} rpm)"
                        " · 주 방향 질량 X {px:.0f}% Y {py:.0f}% Z {pz:.0f}%",
                        n=i + 1,
                        f=f,
                        rpm=f * 60,
                        px=px,
                        py=py,
                        pz=pz,
                    )
                )
            lines.append("<br>".join(rows))
        elif isinstance(r, BucklingResult):
            applied = net_load(analysis_project(self.project), r.static)
            rows = [
                tr("{n}차 하중 배수 <b>{f:,.2f}</b>", n=i + 1, f=f)
                + (
                    tr(" (약 {load}에서 좌굴)", load=fmt(us, "force", f * applied, ",.0f"))
                    if applied > NEGLIGIBLE_FORCE
                    else ""  # loads in balance (a clamp): the multiplier says it all
                )
                for i, f in enumerate(r.factors)
            ]
            lines.append("<br>".join(rows))
        elif isinstance(r, ThermalResult):
            for pid, m in self.materials.items():
                nodes = r.mesh.part_nodes(pid)
                limit = (
                    tr(
                        " (권장 최고 {t})",
                        t=fmt(us, "temperature", m.max_service_temperature, ".0f"),
                    )
                    if m.max_service_temperature
                    else ""
                )
                lines.append(
                    f"<b>{html.escape(tr_data(self.project.part(pid).name))}</b>: "
                    f"{fmt(us, 'temperature', r.temperature[nodes].min(), '.1f')}"
                    f" ~ <b>{fmt(us, 'temperature', r.temperature[nodes].max(), '.1f')}</b>{limit}"
                )
            if r.heat_in:
                lines.append(
                    tr(
                        "들어온 열 {heat_in} · 빠져나간 열 {heat_out}",
                        heat_in=fmt("SI", "power", r.heat_in),
                        heat_out=fmt("SI", "power", r.heat_out),
                    )
                )
        else:
            if self.overview is not None:
                o = self.overview
                lines.append(
                    tr(
                        "<b>{headline}</b> ({worst}). 지금 보는 케이스: {case}",
                        headline=html.escape(o.headline),
                        worst=o.summaries[o.worst].headline,
                        case=tr("모두 (가장 나쁜 값)")
                        if self.showing_envelope
                        else html.escape(tr_data(self._shown_case())),
                    )
                )
            comparison = self._comparison_line()
            if comparison:
                lines.append(comparison)
            for p in s.parts:
                # the number the verdict rests on comes first; a peak at a sharp corner that
                # was set aside is named as such
                aside = p.forgiving and p.hotspot_fos is not None
                stress = p.hotspot_stress if aside else p.max_stress
                lines.append(
                    tr(
                        "<b>{name}</b> ({material})<br>"
                        "&nbsp;안전율 <b>{fos}</b> (권장 {target:g} 이상) · 최대 변형 {disp}<br>"
                        "&nbsp;최대 응력 {stress} / 강도 {capacity}",
                        name=html.escape(tr_data(p.name)),
                        material=html.escape(tr_data(p.material)),
                        stress=fmt(us, "stress", stress, ",.1f"),
                        capacity=fmt(us, "stress", p.capacity, ",.0f"),
                        fos=factor_text(p.governing_fos),
                        target=p.target,
                        disp=fmt(us, "length", p.max_disp),
                    )
                )
                if aside:
                    lines[-1] += tr(
                        "<br>&nbsp;{kind} 한 점의 응력 {stress}(특이점)은 판정에서 뺐습니다",
                        kind=tr(p.singular_kind),
                        stress=fmt(us, "stress", p.max_stress, ",.1f"),
                    )
                if p.plastic_strain is not None:
                    lines[-1] += tr(
                        "<br>&nbsp;영구 변형된 정도(소성 변형률) <b>{strain:.2g}%</b>",
                        strain=p.plastic_strain * 100,
                    )
                if p.fatigue_fos is not None:
                    life = (
                        tr("무한") if p.fatigue_life >= 1e9 else tr("{n:,.0f}회", n=p.fatigue_life)
                    )
                    lines[-1] += tr(
                        "<br>&nbsp;피로 안전율 <b>{fos}</b> · 예상 수명 {life}",
                        fos=factor_text(p.fatigue_fos),
                        life=life,
                    )
            for b in r.bolts or []:
                lines.append(
                    tr(
                        "<b>{name}</b> ({size} {grade}) 당기는 힘 {axial} · 옆으로 미는 힘 {shear}"
                        " · 안전율 <b>{fos}</b> (권장 {target:g} 이상)",
                        name=html.escape(tr_data(b.name)),
                        size=b.size,
                        grade=b.grade,
                        axial=fmt(us, "force", b.axial, ",.0f"),
                        shear=fmt(us, "force", b.shear, ",.0f"),
                        fos=factor_text(b.safety_factor),
                        target=BOLT_TARGET,
                    )
                )
            if r.thermal is not None:
                lines.append(
                    tr(
                        "열응력 포함: 온도 {tmin} ~ {tmax} (응력 없는 기준 온도 {tref})",
                        tmin=fmt(us, "temperature", r.thermal.temperature.min(), ".1f"),
                        tmax=fmt(us, "temperature", r.thermal.temperature.max(), ".1f"),
                        tref=fmt(us, "temperature", self.project.reference_temperature, ".0f"),
                    )
                )
        panel.summary.setText("<br><br>".join(lines))
        panel.summary_box.setVisible(bool(lines))
        advice = getattr(s, "advice", None) or []
        panel.advice.setText(
            tr("<b>개선 방법</b>") + "".join(f"<br>• {html.escape(a)}" for a in advice)
        )
        panel.advice.setVisible(bool(advice))
        panel.show_notes(s.notes, any(p.singular_kind for p in getattr(s, "parts", ())))

    def _fill_gauge(self, panel: steps.ResultStep) -> None:
        """The safety factor on its scale, where one number says it."""
        s, r = self.summary, self.result
        number = None
        if isinstance(r, BucklingResult):
            number = (float(r.factors[0]), standards.effective_pack(self.project).target_buckling)
        elif isinstance(s, Summary) and r.nonlinear is None:
            number = (s.governing_fos, s.governing_target)
        panel.gauge.setVisible(number is not None)
        if number is not None:
            panel.gauge.set_data(*number)

    def save_report(self) -> None:
        if self.result is None:
            return
        from kstruct.report.pdf import build_html, write_pdf

        stem = self.project.source_path.stem if self.project.source_path else "kstruct"
        path, _ = QFileDialog.getSaveFileName(
            self, tr("보고서 저장"), tr("{stem}_보고서.pdf", stem=stem), "PDF (*.pdf)"
        )
        if not path:
            return
        path = self._target(path, ".pdf")
        if path is None:
            return
        images = self.capture_result_images()
        html_text = build_html(
            self.project,
            self.result,
            self.summary,
            images,
            self.materials,
            self.overview,
        )
        if self._write(path, lambda: write_pdf(html_text, path)):
            self._saved(tr("보고서를 저장했습니다: {path}", path=path), path)

    def _saved(self, message: str, path: str | Path) -> None:
        """Say where a file went, with a button that opens it for a while."""
        self.statusBar().showMessage(message, 30_000)
        if not hasattr(self, "_open_saved"):
            self._open_saved = QPushButton(tr("파일 열기"))
            self._open_saved.setProperty("compact", "true")
            self.statusBar().addPermanentWidget(self._open_saved)
            self._open_saved.clicked.connect(
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self._saved_path))
            )
            self._hide_saved = QTimer(self)
            self._hide_saved.setSingleShot(True)
            self._hide_saved.timeout.connect(self._open_saved.hide)
        self._saved_path = str(path)
        self._open_saved.show()
        self._hide_saved.start(30_000)

    def export_result(self) -> None:
        if self.result is None:
            return
        from kstruct.report.export import export_csv, export_vtu

        stem = self.project.source_path.stem if self.project.source_path else "kstruct"
        path, chosen = QFileDialog.getSaveFileName(
            self,
            tr("결과 내보내기"),
            tr("{stem}_결과.csv", stem=stem),
            tr("CSV 표 (*.csv);;VTK 파일, ParaView용 (*.vtu)"),
        )
        if not path:
            return
        extension = Path(path).suffix.lower()
        if extension not in (".csv", ".vtu"):
            extension = ".vtu" if "vtu" in chosen else ".csv"
        elif "vtu" in chosen and extension == ".csv":
            # the suggested name ends with .csv: the format chosen in the list counts
            extension = ".vtu"
            path = path[: -len(".csv")]
        path = self._target(path, extension)
        if path is None:
            return
        export = export_vtu if extension == ".vtu" else export_csv
        out = []
        if self._write(
            path, lambda: out.append(export(path, self.project, self.result, self.summary))
        ):
            self._saved(tr("결과를 내보냈습니다: {path}", path=out[0]), out[0])

    def capture_result_images(self) -> list[tuple[str, bytes]]:
        """Render the main result fields to PNG for the report, then restore the view."""
        r = self.result
        panel: steps.ResultStep = self.panels[STEP_RESULT]
        animated = panel.animate.isChecked()
        self.viewer.set_animated(False)
        # the report is about this result, not about the reference on the screen
        compared, self.compare_view = self.compare_view, None
        shots: list[tuple[str, str, int | None]]
        if isinstance(r, ModalResult):
            shots = [
                ("mode", tr("{n}차 진동 모양 ({f:,.1f} Hz)", n=i + 1, f=f), i)
                for i, f in enumerate(r.frequencies[:4])
            ]
        elif isinstance(r, BucklingResult):
            shots = [
                ("mode", tr("{n}차 좌굴 모양 (하중 ×{f:,.2f})", n=i + 1, f=f), i)
                for i, f in enumerate(r.factors[:3])
            ]
        elif isinstance(r, ThermalResult):
            shots = [("temp", tr("온도 분포"), None), ("flux", tr("열 흐름"), None)]
            if r.transient:  # the end, and the hottest moment the verdict is about
                last = len(r.times) - 1
                top = r.history.max(axis=1)
                moments = [last]
                if top.max() > top[last] + 0.5:
                    moments.insert(0, int(np.argmax(top)))
                shots = [
                    (key, f"{caption} ({format_duration(r.times[i])})", i)
                    for key, caption, _ in shots
                    for i in moments
                ]
        else:
            shots = [
                ("vm", tr("응력 분포"), None),
                ("fos", tr("안전율 분포"), None),
                ("disp", tr("변형량"), None),
            ]
            if r.thermal is not None:
                shots.append(("temp", tr("온도 분포"), None))
            if self.summary.fatigue is not None:
                shots.append(("ffos", tr("피로 안전율 분포"), None))
        images = []
        current_mode = panel.mode.currentIndex()
        for key, caption, mode in shots:
            if mode is not None:
                panel.mode.blockSignals(True)
                panel.mode.setCurrentIndex(mode)
                panel.mode.blockSignals(False)
            field = self.result_field(key)
            self.viewer.show_result(
                self.mesh,
                self._displacement(),
                field,
                self.deformation_scale("auto"),
                riders=self._riders(self.mesh, self._displacement()),
            )
            images.append((caption, _png(self.viewer.plotter.screenshot(return_img=True))))
        section = panel.clip_fraction()
        if section is not None:  # the cut the user is looking at goes into the report too
            self.show_result()
            name = "XYZ"[section[0]]
            images.append(
                (
                    tr("단면 ({axis} 방향 {pos:.0f}% 위치)", axis=name, pos=section[1] * 100),
                    _png(self.viewer.plotter.screenshot(return_img=True)),
                )
            )
        panel.mode.blockSignals(True)
        panel.mode.setCurrentIndex(current_mode)
        panel.mode.blockSignals(False)
        self.compare_view = compared
        self.show_result()
        self.viewer.set_animated(animated)
        if isinstance(r, StaticResult) and r.harmonic is not None:
            images.insert(0, (tr("응답 곡선 (진동수별 최대 응력)"), panel.curve.to_png()))
        return images

    # --- dialogs ---------------------------------------------------------------------

    def report_failure(self, e: Exception, project: Project) -> None:
        """Error message for a failed run. Paints the parts it is about in the 3D view
        (until the next edit) and offers to open the step that fixes it."""
        parts, fix = diagnose.problem_parts(project, e)
        message = friendly_error(e)
        if getattr(e, "case", None):
            message = tr("하중 케이스 '{case}':", case=tr_data(e.case)) + "\n" + message
        if parts:
            self.viewer.mark_problem(parts=parts)
            names = ", ".join(f"'{tr_data(project.part(pid).name)}'" for pid in parts)
            message += "\n\n" + tr(
                "해당 부품을 3D 화면에 빨갛게 표시했습니다: {names}", names=names
            )
        step = {
            diagnose.FIX_FIXTURE: STEP_FIXTURE,
            diagnose.FIX_CONNECTION: STEP_OPEN,
            diagnose.FIX_LOAD: STEP_LOAD,
        }.get(fix)
        if step is None:
            self.warn(message)
        else:
            self.warn(message, fix_step=step)

    def warn(self, message: str, fix_step: int | None = None) -> None:
        """Warning box; with fix_step it also has a button that opens that step."""
        if fix_step is None:
            QMessageBox.warning(self, tr("확인이 필요합니다"), message)
            return
        box = QMessageBox(QMessageBox.Icon.Warning, tr("확인이 필요합니다"), message, parent=self)
        go = box.addButton(
            tr("{step} 단계로 가기", step=tr(STEP_NAMES[fix_step])),
            QMessageBox.ButtonRole.AcceptRole,
        )
        box.addButton(tr("닫기"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(go)
        box.exec()
        if box.clickedButton() is go:
            self._go(fix_step)

    def _confirm(self, message: str) -> bool:
        answer = QMessageBox.question(self, tr("확인"), message)
        return answer == QMessageBox.StandardButton.Yes


def _translated(fields: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """(key, Korean label) pairs from N_ tables -> labels in the UI language."""
    return [(key, tr(label)) for key, label in fields]


def _png(image: np.ndarray) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImage

    h, w, _ = image.shape
    rgb = np.ascontiguousarray(image[:, :, :3])
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.copy().save(buf, "PNG")
    return bytes(buf.data())
