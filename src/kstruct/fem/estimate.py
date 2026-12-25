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


def _smaller(project: Project) -> str:
    """What makes the mesh smaller, given how it is set now."""
    if project.mesh_quality != "coarse":
        return tr("5단계에서 메시 품질을 한 단계 낮추세요.")
    if project.mesh_refinements:
        return tr("5단계에서 세밀하게 나눈 면을 줄이세요.")
    return tr("1단계에서 결과에 영향이 작은 부품을 꺼 보세요(메시는 이미 가장 거친 단계입니다).")


def solve_estimate(project: Project, mesh: FEMesh) -> tuple[str, bool]:
    """(sentence for the solve panel, whether it is a warning). `project`: what is solved
    (fem.carried.analysis_project)."""
    kind = project.analysis
    dof = mesh.n_nodes * (1 if kind == AnalysisKind.THERMAL else 3)
    size = tr("요소 {elements:,}개 · 미지수 {dof:,}개", elements=len(mesh.tets), dof=dof)
    static = kind == AnalysisKind.STATIC
    linked = static and any(c.kind == ConnectionKind.CONTACT for c in project.connections)
    planes = static and (project.floor is not None or any(not w.attached for w in project.walls))
    contact = linked or planes
    nonlinear = static and (project.plasticity or project.large_deformation)
    # contact and bolt springs need a factorization: past the direct solvers' size the
    # run cannot finish at all (fem.assembly.require_direct refuses it)
    if dof > direct_limit():
        if linked or (nonlinear and project.bolts):
            return (
                tr(
                    "이 메시로는 계산할 수 없습니다({size}). 얹힘·접촉 연결(항복·큰 변형 "
                    "계산에서는 볼트도)이 있으면 미지수 {limit:,}개까지만 풀 수 있습니다. "
                    "{smaller} 실제로 붙어 있는 부품이면 1단계에서 연결을 '접합'으로 바꾸는 "
                    "방법도 있습니다.",
                    size=size,
                    limit=direct_limit(),
                    smaller=_smaller(project),
                ),
                True,
            )
        if planes:
            # the floor drops out when every node on it is held already
            return (
                tr(
                    "이대로는 계산할 수 없습니다({size}). 바닥·벽에 얹히거나 기댄 부품은 "
                    "미지수 {limit:,}개까지만 풀 수 있습니다. 바닥·벽에 닿은 면을 모두 '완전 "
                    "고정'하면 풀 수 있습니다. 아니면 {smaller}",
                    size=size,
                    limit=direct_limit(),
                    smaller=_smaller(project),
                ),
                True,
            )
    vibration = kind in (AnalysisKind.MODAL, AnalysisKind.BUCKLING, AnalysisKind.HARMONIC)
    limits = _FACTORIZED if contact or nonlinear or vibration else _PLAIN_STATIC
    for limit, label in zip(limits, _LABELS, strict=True):
        if dof <= limit:
            if nonlinear:
                extra = tr(
                    " 항복·큰 변형 계산은 하중을 조금씩 늘리며 반복하므로 보통 해석보다 5~20배 "
                    "걸립니다."
                )
            elif contact:
                extra = tr(" 부품이 얹히거나 닿은 곳은 접촉을 반복 계산해 더 걸릴 수 있습니다.")
            else:
                extra = ""
            return (
                tr(
                    "보통 {label} 안에 끝납니다({size}).{extra}",
                    size=size,
                    label=tr(label),
                    extra=extra,
                ),
                False,
            )
    return (
        tr(
            "모델이 커서 오래 걸리거나 메모리가 부족할 수 있습니다({size}). {smaller} "
            "해석 중에는 '취소'로 멈출 수 있습니다.",
            size=size,
            smaller=_smaller(project),
        ),
        True,
    )
