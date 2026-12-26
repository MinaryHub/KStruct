"""What can be shown of a result as colours on the model, in display units.

One place for the 3D view, the report's pictures and the file for the phone (phone.py), so
that all of them show the same numbers with the same colours. No Qt in here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kstruct import standards
from kstruct.fem.buckling import BucklingResult
from kstruct.fem.modal import ModalResult
from kstruct.fem.thermal import ThermalResult
from kstruct.i18n import N_, tr
from kstruct.model import Project
from kstruct.report.summary import Summary, format_duration
from kstruct.units import quantity, system_of

FIELD_LABELS = [
    ("vm", N_("응력 (폰 미세스)")),
    ("fos", N_("안전율")),
    ("disp", N_("변형량 (합계)")),
    ("ux", N_("변형량 X")),
    ("uy", N_("변형량 Y")),
    ("uz", N_("변형량 Z")),
    ("p1", N_("최대 주응력 (인장)")),
]
THERMAL_FIELDS = [("temp", N_("온도")), ("flux", N_("열 흐름 (열유속)"))]

# colour maps readable with red-green colour blindness (prefs.colorblind)
COLORBLIND_MAPS = {
    "turbo": "cividis",
    "inferno": "cividis",
    "magma": "cividis",
    "YlOrRd": "cividis",
    "RdYlGn": "RdYlBu",
}

_QUANTITY = {
    "vm": "stress",
    "p1": "stress",
    "disp": "length",
    "ux": "length",
    "uy": "length",
    "uz": "length",
    "temp": "temperature",
    "perm": "length",
}


@dataclass
class ResultField:
    values: np.ndarray  # (N,) per node
    title: str  # scalar bar title, with unit
    cmap: str = "turbo"
    clim: tuple[float, float] | None = None
    unit: str = ""
    extreme: str = "max"  # which end to mark: "max", "min", "both" or "none"
    cap: float | None = None  # larger values are cut off here

    def range(self) -> tuple[float, float]:
        return self.clim or (float(self.values.min()), float(self.values.max()))

    def text(self, value: float) -> str:
        """A value of this field as shown at a place on the model."""
        out = f"{value:.4g} {self.unit}".rstrip()
        # a hair below the top: values come back from the screen in single precision
        if self.cap is not None and value >= self.cap * (1 - 1e-6):
            return tr("{value} 이상", value=out)
        return out


def available(result, summary) -> list[tuple[str, str]]:
    """[(key, label)] of what this result can show, in the UI language."""
    if isinstance(result, ModalResult):
        return [("mode", tr("진동 모양 (상대 크기)"))]
    if isinstance(result, BucklingResult):
        return [("mode", tr("좌굴 모양 (상대 크기)"))]
    if isinstance(result, ThermalResult):
        return [(key, tr(label)) for key, label in THERMAL_FIELDS]
    fields = list(FIELD_LABELS)
    if result.thermal is not None:
        fields += THERMAL_FIELDS
    if summary.fatigue is not None:
        fields += [("ffos", N_("피로 안전율")), ("life", N_("예상 수명 (반복 횟수)"))]
    if result.nonlinear is not None and result.nonlinear.plasticity:
        fields += [("peeq", N_("소성 변형률 (영구 변형 정도)"))]
    if result.nonlinear is not None and result.nonlinear.permanent is not None:
        fields += [("perm", N_("하중을 뺀 뒤 남는 변형"))]
    return [(key, tr(label)) for key, label in fields]


def states(result) -> list[str]:
    """The shapes or moments one result holds (modes, times of a heating run); [] when it
    is a single one. Their index is the `state` of the functions below."""
    if isinstance(result, ModalResult):
        return [
            tr("{i}차: {f:,.1f} Hz ({rpm:,.0f} rpm)", i=i + 1, f=f, rpm=f * 60)
            for i, f in enumerate(result.frequencies)
        ]
    if isinstance(result, BucklingResult):
        return [tr("{n}차: 하중 ×{f:,.2f}", n=i + 1, f=f) for i, f in enumerate(result.factors)]
    if isinstance(result, ThermalResult) and result.transient:
        return [format_duration(t) for t in result.times]
    return []


def state_title(result) -> str:
    """What `states` lists."""
    if isinstance(result, ThermalResult):
        return tr("시각")
    return tr("좌굴 모양") if isinstance(result, BucklingResult) else tr("진동 모드")


def displacement(result, state: int = 0) -> np.ndarray:
    """(N, 3) movement of the nodes: mm, or the relative size of a mode's shape."""
    if isinstance(result, (ModalResult, BucklingResult)):
        return result.shapes[max(0, state)]
    if isinstance(result, ThermalResult):
        return np.zeros_like(result.mesh.nodes)
    return result.displacement


def automatic_scale(result, nodes: np.ndarray, state: int = 0) -> float:
    """How many times the movement is enlarged so that it can be seen."""
    if isinstance(result, ThermalResult):
        return 0.0
    size = float(np.ptp(nodes, axis=0).max())
    peak = float(np.linalg.norm(displacement(result, state), axis=1).max())
    fraction = 0.1 if isinstance(result, (ModalResult, BucklingResult)) else 0.05
    return fraction * size / peak if peak > 0 else 0.0


def field(project: Project, result, summary, key: str, state: int = -1) -> ResultField:
    """The values of one field at every node, in the project's display units."""
    out = _internal(project, result, summary, key, state)
    # the end worth pointing at: the weakest spot for safety factors and life, both
    # ends for signed values, else the largest
    out.extreme = (
        "min"
        if key in ("fos", "ffos", "life")
        else "both"
        if key in ("ux", "uy", "uz", "p1")
        else "max"
    )
    kind = _QUANTITY.get(key)
    if kind is None:
        return out
    q = quantity(system_of(project), kind)
    out.values = q.show(out.values)
    if out.clim is not None:
        out.clim = (q.show(out.clim[0]), q.show(out.clim[1]))
    out.title = out.title.replace(f"({out.unit})", f"({q.unit})")
    out.unit = q.unit
    return out


def _internal(project: Project, r, summary, key: str, state: int) -> ResultField:
    if key == "mode":
        mag = np.linalg.norm(displacement(r, state), axis=1)
        title = (
            tr("좌굴 모양 (상대값)") if isinstance(r, BucklingResult) else tr("진동 모양 (상대값)")
        )
        return ResultField(mag / (mag.max() or 1.0), title, clim=(0, 1))
    if key in ("temp", "flux"):
        thermal = r if isinstance(r, ThermalResult) else r.thermal
        moments = isinstance(r, ThermalResult) and r.transient
        if key == "temp":
            values = thermal.temperature
            clim = None
            if moments:
                values = r.history[state if state >= 0 else -1]
                clim = (float(r.history.min()), float(r.history.max()))  # one scale
            return ResultField(values, tr("온도 (°C)"), "inferno", clim, "°C")
        flux = thermal.heat_flux_magnitude
        if moments and 0 <= state < len(r.times) - 1:
            flux = r.flux_magnitude_at(state)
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
        fatigue = summary.fatigue
        if key == "ffos":
            target = _target(project, r)
            values = np.minimum(fatigue.safety_factor, 2 * target)
            scale = (0, 2 * target)
            return ResultField(values, tr("피로 안전율"), "RdYlGn", scale, cap=2 * target)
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
        target = _target(project, r)
        # clip before display: quadratic interpolation between a capped 100 and a small
        # neighbour would otherwise undershoot and paint false red spots
        values = np.minimum(r.safety_factor, 2 * target)
        return ResultField(values, tr("안전율"), "RdYlGn", (0, 2 * target), cap=2 * target)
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


def _target(project: Project, result) -> float:
    pack = standards.effective_pack(project)
    return max(pack.target(m) for m in result.materials.values())


def gauge(project: Project, result, summary) -> tuple[float, float, str] | None:
    """(factor, recommended value, what it is) where one number says it, else None."""
    if isinstance(result, BucklingResult):
        target = standards.effective_pack(project).target_buckling
        return float(result.factors[0]), target, tr("좌굴 배수")
    if isinstance(summary, Summary) and result.nonlinear is None:
        return summary.governing_fos, summary.governing_target, tr("안전율")
    return None
