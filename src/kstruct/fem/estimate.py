"""Rough size and duration of a solve, shown before the user starts it.

The times are orders of magnitude measured on a four-core desktop (see the table in
fem/multigrid.py); they are worded as ranges on purpose.
"""

from __future__ import annotations

from kstruct.fem.assembly import direct_limit
from kstruct.fem.mesh import FEMesh
from kstruct.i18n import N_, tr
from kstruct.model import AnalysisKind, ConnectionKind, Project

# degrees of freedom up to which a run takes "seconds", "tens of seconds", "minutes"
_PLAIN_STATIC = (150_000, 600_000, 2_000_000)  # p-multigrid: time grows linearly
_FACTORIZED = (40_000, 120_000, 300_000)  # contact, modal, buckling: factorizations
_LABELS = (N_("몇 초"), N_("수십 초"), N_("몇 분"))


def solve_estimate(project: Project, mesh: FEMesh) -> tuple[str, bool]:
    """(sentence for the solve panel, whether it is a warning)."""
    dof = mesh.n_nodes * 3
    size = tr("요소 {elements:,}개 · 미지수 {dof:,}개", elements=len(mesh.tets), dof=dof)
    contact = project.analysis == AnalysisKind.STATIC and (
        any(c.kind == ConnectionKind.CONTACT for c in project.connections)
        or project.floor is not None
        or any(not w.attached for w in project.walls)
    )
    nonlinear = project.analysis == AnalysisKind.STATIC and (
        project.plasticity or project.large_deformation
    )
    heavy = (
        contact
        or nonlinear
        or project.analysis in (AnalysisKind.MODAL, AnalysisKind.BUCKLING, AnalysisKind.HARMONIC)
    )
    # contact and bolt springs need a factorization: past the direct solvers' size the
    # run cannot finish at all (fem.assembly.require_direct refuses it)
    if project.analysis == AnalysisKind.STATIC and dof > direct_limit():
        linked = any(c.kind == ConnectionKind.CONTACT for c in project.connections) or (
            nonlinear and project.bolts
        )
        planes = project.floor is not None or any(not w.attached for w in project.walls)
        if linked:
            return (
                tr(
                    "{size} — 얹힘·접촉 연결(비선형 해석에서는 볼트도)이 있으면 미지수 "
                    "{limit:,}개까지만 풀 수 있어 이 메시로는 계산할 수 없습니다. 5단계에서 "
                    "메시 품질을 낮추거나, 1단계에서 연결을 '접합'으로 바꾸세요.",
                    size=size,
                    limit=direct_limit(),
                ),
                True,
            )
        if planes:
            # the floor drops out when every node on it is held already
            return (
                tr(
                    "{size} — 바닥·벽에 얹히거나 기댄 부품의 접촉 계산은 미지수 {limit:,}개까지만 "
                    "됩니다. 바닥·벽에 닿은 면을 모두 '완전 고정'하지 않으면 이 메시로는 "
                    "계산할 수 없습니다. 5단계에서 메시 품질을 낮추는 방법도 있습니다.",
                    size=size,
                    limit=direct_limit(),
                ),
                True,
            )
    if project.analysis == AnalysisKind.THERMAL:
        dof //= 3  # one unknown per node
    limits = _FACTORIZED if heavy else _PLAIN_STATIC
    cases = len(project.cases) if project.analysis == AnalysisKind.STATIC else 1
    for limit, label in zip(limits, _LABELS, strict=True):
        if dof <= limit:
            extra = ""
            if nonlinear:
                extra = tr(
                    " 항복·큰 변형 계산은 하중을 나눠 걸며 반복하므로 선형보다 5~20배 걸립니다."
                )
            elif contact:
                extra = tr(" 접촉 계산은 반복이 필요해 더 걸릴 수 있습니다.")
            elif cases > 1 and label != _LABELS[0]:
                extra = tr(" 하중 케이스 {cases}개는 한 번의 준비 계산을 함께 씁니다.", cases=cases)
            return (
                tr(
                    "{size} — 보통 {label} 안에 끝납니다.{extra}",
                    size=size,
                    label=tr(label),
                    extra=extra,
                ),
                False,
            )
    reason = tr("접촉·비선형·진동·좌굴 해석은 큰 모델에서 오래 걸립니다. ") if heavy else ""
    return (
        tr(
            "{size} — 모델이 커서 오래 걸리고 메모리가 부족할 수 있습니다. {reason}"
            "5단계에서 메시 품질을 한 단계 낮추는 것을 권장합니다. (해석 중 '취소'로 멈출 수 있습니다.)",
            size=size,
            reason=reason,
        ),
        True,
    )
