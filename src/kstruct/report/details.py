"""What a result says in numbers, part by part: the texts under the verdict in the result
panel and in the phone app. Lines of simple HTML (<b>, <br>, &nbsp;), names escaped."""

from __future__ import annotations

import html

from kstruct.fem.buckling import BucklingResult
from kstruct.fem.carried import analysis_project
from kstruct.fem.modal import ModalResult
from kstruct.fem.thermal import ThermalResult
from kstruct.i18n import tr, tr_data
from kstruct.model import Project
from kstruct.report.summary import BOLT_TARGET, CaseOverview, factor_text, net_load
from kstruct.units import fmt, system_of

NEGLIGIBLE_FORCE = 1e-3  # N, a total below this is loads in balance


def overview_line(overview: CaseOverview, shown: str) -> str:
    """Which load case governs, and which one is on the screen."""
    return tr(
        "<b>{headline}</b> ({worst}). 지금 보는 케이스: {case}",
        headline=html.escape(overview.headline),
        worst=overview.summaries[overview.worst].headline,
        case=html.escape(shown),
    )


def detail_lines(project: Project, r, summary, materials: dict) -> list[str]:
    """One paragraph per part (strength, heat), or the modes of a vibration or buckling
    run. `materials`: {part id: Material} the result was solved with."""
    lines = []
    us = system_of(project)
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
        applied = net_load(analysis_project(project), r.static)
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
        for pid, m in materials.items():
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
                f"<b>{html.escape(tr_data(project.part(pid).name))}</b>: "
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
        for p in summary.parts:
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
                life = tr("무한") if p.fatigue_life >= 1e9 else tr("{n:,.0f}회", n=p.fatigue_life)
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
                    tref=fmt(us, "temperature", project.reference_temperature, ".0f"),
                )
            )
    return lines
