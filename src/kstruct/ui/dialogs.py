"""Secondary dialogs: user-defined material editor, About box, bug-report bundle."""

from __future__ import annotations

import datetime as dt
import html
import json
import logging
import shutil
import zipfile
from importlib import resources
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kstruct import __version__, standards
from kstruct.i18n import tr
from kstruct.model import Material, Project
from kstruct.paths import (
    environment_summary,
    log_path,
    notices_text,
    replacing,
    user_materials_path,
    with_extension,
)
from kstruct.ui.help import with_help
from kstruct.ui.unit_spin import UnitSpinBox
from kstruct.units import quantity

log = logging.getLogger(__name__)


class MaterialDialog(QDialog):
    """Create or edit a user-defined material. Values are entered in the project's display
    units for stress and temperature; everything else in everyday units (kg/m³, J/kg·K)."""

    def __init__(
        self,
        base: Material | None,
        system: str,
        parent: QWidget | None = None,
        new: bool = False,
    ) -> None:
        """`base` is edited, or (new) only fills in the form of another material."""
        super().__init__(parent)
        self.setWindowTitle(tr("사용자 재료"))
        self.setMinimumWidth(460)
        self._system = system
        self._base = base
        stress, temp = quantity(system, "stress"), quantity(system, "temperature")
        self._stress, self._temp = stress, temp
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                tr(
                    "재료 성적서(mill sheet)나 제조사 데이터시트의 값을 넣으세요. 항복강도는 "
                    "실제보다 높게 넣지 않는 것이 안전합니다."
                )
            )
        )
        form = QFormLayout()
        self.name = QLineEdit(base.name if base else "")
        form.addRow(tr("이름"), with_help(self.name, "material.custom_name"))
        self.category = QComboBox()
        for key, label in standards.CATEGORY_NAMES.items():
            self.category.addItem(tr(label), key)
        if base:
            self.category.setCurrentIndex(max(0, self.category.findData(base.category)))
        form.addRow(tr("종류"), self.category)

        def spin(value, lo, hi, decimals, suffix, q=None):
            box = UnitSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(decimals)
            box.setSuffix(f" {suffix}")
            box.show_exact(value, q)
            return box

        b = base
        self.E = spin((b.youngs_modulus if b else 200_000) / 1000, 0.01, 2000, 1, "GPa")
        self.nu = spin(b.poisson_ratio if b else 0.3, 0.0, 0.499, 3, "")
        self.density = spin(b.density * 1e12 if b else 7850, 1, 30000, 0, "kg/m³")
        self.yield_ = spin(b.yield_strength if b else 250, 0.1, 1e7, 1, stress.unit, stress)
        self.uts = spin(b.tensile_strength if b else 400, 0.1, 1e7, 1, stress.unit, stress)
        self.alpha = spin((b.thermal_expansion if b else 12e-6) * 1e6, 0, 1000, 2, "×10⁻⁶/K")
        self.k = spin(b.thermal_conductivity if b else 50, 0, 2000, 2, "W/(m·K)")
        self.cp = spin((b.specific_heat * 1e-6) if b else 460, 0, 20000, 0, "J/(kg·K)")
        self.fatigue = spin((b.fatigue_limit or 0) if b else 0, 0, 1e7, 1, stress.unit, stress)
        self.tmax = spin(
            temp.show(b.max_service_temperature) if b and b.max_service_temperature else 0,
            -300,
            5000,
            0,
            temp.unit,
        )
        self.ductile = QCheckBox(tr("연성재 (휘다가 파손; 주철·다이캐스팅·세라믹은 해제)"))
        self.ductile.setChecked(b.ductile if b else True)
        form.addRow(tr("탄성계수 E"), with_help(self.E, "material.custom_props"))
        form.addRow(tr("포아송비 ν"), self.nu)
        form.addRow(tr("밀도"), self.density)
        form.addRow(tr("항복강도"), self.yield_)
        form.addRow(tr("인장강도"), self.uts)
        form.addRow(tr("열팽창계수"), self.alpha)
        form.addRow(tr("열전도율"), self.k)
        form.addRow(tr("비열"), self.cp)
        form.addRow(tr("피로 한도 (0 = 인장강도로 추정)"), self.fatigue)
        form.addRow(tr("최고 사용온도 (0 = 판정 안 함)"), self.tmax)
        form.addRow("", self.ductile)
        layout.addLayout(form)
        # buttons made here, not looked up with button(): PySide can hand back a stale
        # wrapper of another (deleted) object for that lookup (CI: QOffscreenSurface)
        buttons = QDialogButtonBox()
        buttons.addButton(tr("저장"), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(tr("취소"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        own = b is not None and b.id.startswith("user_") and not new
        self._id = b.id if own else standards.new_material_id()

    def _accept(self) -> None:
        if not self.name.text().strip():
            QMessageBox.warning(self, tr("확인이 필요합니다"), tr("재료 이름을 입력하세요."))
            return
        if self.uts.value() < self.yield_.value():
            QMessageBox.warning(
                self,
                tr("확인이 필요합니다"),
                tr("인장강도는 항복강도보다 작을 수 없습니다."),
            )
            return
        if self.fatigue.value() > self.uts.value():
            QMessageBox.warning(
                self,
                tr("확인이 필요합니다"),
                tr("피로 한도는 인장강도보다 클 수 없습니다. (강은 보통 인장강도의 절반)"),
            )
            return
        self.accept()

    def material(self) -> Material:
        s, t = self._stress, self._temp
        old = self._base
        uts, k = self.uts.exact(s), self.k.exact()
        yield_ = self.yield_.exact(s)
        # what the form does not show comes from the material it started from, as far as
        # the numbers it belongs to are still the same
        same = old is not None and np.allclose(
            (uts, yield_), (old.tensile_strength, old.yield_strength), rtol=1e-3
        )
        ucs = old.compressive_strength if old is not None else None
        if ucs is not None:  # never better than before unless entered as such
            ucs *= min(1.0, uts / old.tensile_strength)
        table = old.conductivity_table if old is not None else None
        if table is not None and old.thermal_conductivity > 0:
            table = tuple((at, v * k / old.thermal_conductivity) for at, v in table)
        return Material(
            id=self._id,
            name=self.name.text().strip(),
            category=self.category.currentData(),
            youngs_modulus=self.E.exact() * 1000,
            poisson_ratio=self.nu.exact(),
            density=self.density.exact() * 1e-12,
            yield_strength=yield_,
            tensile_strength=uts,
            compressive_strength=ucs,
            tangent_modulus=old.tangent_modulus if same else None,
            thermal_expansion=self.alpha.exact() * 1e-6,
            thermal_conductivity=k,
            conductivity_table=table,
            specific_heat=self.cp.exact() * 1e6,
            fatigue_limit=self.fatigue.exact(s) if self.fatigue.value() > 0 else None,
            max_service_temperature=t.parse(self.tmax.value()) if self.tmax.value() != 0 else None,
            ductile=self.ductile.isChecked(),
            designations={},
        )


# --- user material library (persists across projects) -------------------------------


def load_user_library() -> dict[str, Material]:
    """The materials in the library file. One damaged record costs only itself."""
    return _read_user_library()[0]


def _read_user_library() -> tuple[dict[str, Material], list]:
    """(readable materials, records that are not)."""
    path = user_materials_path()
    if not path.is_file():
        return {}, []
    try:
        records = json.loads(path.read_text("utf-8"))
        if not isinstance(records, list):
            raise ValueError("not a list")
    except (OSError, ValueError) as e:
        log.warning("user material library unreadable (%s): %s", path, e)
        return {}, []
    good, bad = {}, []
    for record in records:
        try:
            m = standards.material_from_record(record)
            good[m.id] = m
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            log.warning("user material record unreadable (%r): %s", e, record)
            bad.append(record)
    return good, bad


def save_user_library(materials: dict[str, Material]) -> None:
    """Write the library. Records that could not be read stay in the file, and a file that
    could not be read at all is kept beside the new one (.bak)."""
    path = user_materials_path()
    try:
        readable, bad = _read_user_library()
        if path.is_file() and not readable and not bad and path.stat().st_size > 4:
            shutil.copyfile(path, path.with_suffix(".bak"))
        records = [standards.material_record(m) for m in materials.values()] + bad
        with replacing(path) as tmp:
            tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf-8")
    except OSError as e:
        log.warning("cannot write user material library (%s): %s", path, e)


def offered_materials(project: Project) -> dict[str, Material]:
    """What the material lists show: the project's materials, and those of the user's
    library, which enter the project when a part is made of them (adopt_material)."""
    own = standards.project_materials(project)
    return {**{mid: m for mid, m in load_user_library().items() if mid not in own}, **own}


def adopt_material(project: Project, mid: str) -> None:
    """Take a library material into the project, whose file must be complete by itself."""
    if mid not in standards.project_materials(project):
        project.custom_materials[mid] = offered_materials(project)[mid]


# --- about / bug report -----------------------------------------------------------------


class AboutDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("KStruct 정보"))
        self.resize(640, 480)
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        about = QWidget()
        box = QVBoxLayout(about)
        text = QLabel(
            f"<h2>KStruct {__version__}</h2>"
            + tr(
                "<p>기계 부품용 3D 유한요소해석 — 비전문가를 위한 7단계 강도·진동·열·좌굴 검토</p>"
            )
            + f"<pre>{environment_summary()}</pre>"
            + tr(
                "<p>해석 결과는 설계 검토를 돕는 참고 자료입니다. 실제 제작·사용 여부는 자격을 "
                "갖춘 기술자가 최종 판단해야 합니다.</p>"
            )
        )
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(text)
        box.addStretch(1)
        tabs.addTab(about, tr("정보"))
        notices = QPlainTextEdit(notices_text())
        notices.setReadOnly(True)
        tabs.addTab(notices, tr("오픈소스 고지"))
        layout.addWidget(tabs)
        buttons = QDialogButtonBox()
        buttons.addButton(tr("닫기"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class PhoneDialog(QDialog):
    """How a result saved for the phone gets there and what opens it."""

    def __init__(self, path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle(tr("휴대폰에서 보기"))
        layout = QVBoxLayout(self)
        title = QLabel(tr("<b>저장했습니다. 이제 휴대폰에서 이렇게 여세요 (안드로이드)</b>"))
        title.setWordWrap(True)
        layout.addWidget(title)
        row = QHBoxLayout()
        row.setSpacing(16)
        code = QLabel()
        picture = resources.files("kstruct").joinpath("resources/icons/phone_app_qr.png")
        pixmap = QPixmap()
        pixmap.loadFromData(picture.read_bytes())
        code.setPixmap(pixmap)
        code.setAccessibleName(tr("앱 받는 곳의 QR 코드"))
        row.addWidget(code, 0, Qt.AlignmentFlag.AlignTop)
        text = QLabel(
            "<ol style='margin-left: -20px'><li>"
            + "</li><li>".join(
                [
                    tr(
                        "처음 한 번만: 휴대폰 카메라로 이 그림을 비추면 받는 곳이 열립니다. "
                        "목록에서 이름이 <b>android.apk</b>로 끝나는 파일을 받아 설치하세요. "
                        "'알 수 없는 앱'을 허용할지 물으면 허용합니다."
                    ),
                    tr(
                        "<b>{file}</b> 파일을 메신저·메일·USB로 휴대폰에 보냅니다.",
                        file=html.escape(self.path.name),
                    ),
                    tr("KStruct 앱에서 '결과 파일 열기'를 눌러 받은 파일을 고릅니다."),
                ]
            )
            + "</li></ol>"
            + tr("앱은 인터넷 없이 동작하고, 받은 결과를 어디로도 보내지 않습니다.")
        )
        text.setWordWrap(True)
        text.setMinimumWidth(300)
        row.addWidget(text, 1)
        layout.addLayout(row)
        buttons = QDialogButtonBox()
        folder = buttons.addButton(
            tr("파일이 있는 폴더 열기"), QDialogButtonBox.ButtonRole.ActionRole
        )
        folder.clicked.connect(self.open_folder)
        buttons.addButton(tr("닫기"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def open_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent)))


def write_bug_report(path: Path, project_file: Path | None, extra: dict[str, str]) -> Path:
    """Zip the log, environment info, and (if given) the project file for support."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("environment.txt", environment_summary())
        for key, value in extra.items():
            z.writestr(key, value)
        lp = log_path()
        for p in sorted(lp.parent.glob(lp.name + "*")):
            if p.is_file():
                z.write(p, p.name)
        if project_file is not None and project_file.is_file():
            z.write(project_file, project_file.name)
    return path


def save_bug_report(parent: QWidget, project_file: Path | None, extra: dict[str, str]) -> None:
    default = tr("kstruct_문제보고_{stamp}.zip", stamp=f"{dt.datetime.now():%Y%m%d_%H%M}")
    chosen, _ = QFileDialog.getSaveFileName(
        parent, tr("문제 보고 파일 저장"), default, "ZIP (*.zip)"
    )
    if not chosen:
        return
    chosen = with_extension(chosen, ".zip")
    try:
        with replacing(chosen) as part:
            write_bug_report(part, project_file, extra)
    except OSError as e:
        QMessageBox.warning(
            parent,
            tr("확인이 필요합니다"),
            tr("'{file}' 파일을 쓰지 못했습니다: {error}", file=chosen.name, error=e),
        )
        return
    QMessageBox.information(
        parent,
        tr("문제 보고 파일"),
        tr(
            "저장했습니다:\n{path}\n\n이 파일을 지원 담당자에게 보내 주세요. "
            "로그와 프로젝트 파일(입력 조건·형상)이 들어 있습니다.",
            path=chosen,
        ),
    )
