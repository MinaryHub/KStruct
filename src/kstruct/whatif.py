"""'What if it were made of …': a strength result for another material without solving
again, where that is exact.

For a linear static model whose every part has the same material, scaling Young's
modulus E scales the stiffness matrix as a whole: the stresses stay exactly the same and
the displacements scale by E_old / E_new. Only the verdict (yield / tensile strength,
fatigue limit) changes. That stops being exact as soon as something in the model does not
scale with E, so those cases are refused with the reason and the user re-runs the
analysis instead.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from kstruct.fem.static import StaticResult
from kstruct.i18n import tr
from kstruct.model import FixtureKind, LoadKind, Material, Project, with_case

NU_TOLERANCE = 1e-3  # Poisson's ratios closer than this give the same stress field


def why_not_exact(project: Project, result: StaticResult, new: Material) -> str | None:
    """The reason the swap needs a new analysis, or None when it is exact."""
    if result.cases is not None:  # the envelope is exact when every case in it is
        reasons = (why_not_exact(with_case(project, i), r, new) for i, r in enumerate(result.cases))
        return next((r for r in reasons if r is not None), None)
    if result.nonlinear is not None:
        return tr("항복·대변형 해석은 재료에 따라 응력 분포가 달라집니다.")
    if result.harmonic is not None:
        return tr("진동 응답은 탄성계수와 밀도로 정해지는 고유진동수에 따라 달라집니다.")
    if len({m.id for m in result.materials.values()}) != 1:
        return tr("부품마다 재료가 달라 강성 비율이 바뀝니다.")
    current = next(iter(result.materials.values()))
    if abs(current.poisson_ratio - new.poisson_ratio) > NU_TOLERANCE:
        return tr(
            "푸아송비가 달라({old:.2f} → {new:.2f}) 응력 분포가 조금 바뀝니다.",
            old=current.poisson_ratio,
            new=new.poisson_ratio,
        )
    uniform = any(ld.kind == LoadKind.TEMPERATURE and ld.magnitude for ld in project.loads)
    if result.thermal is not None or uniform:
        return tr("열응력은 탄성계수와 열팽창계수에 따라 달라집니다.")
    body = {LoadKind.GRAVITY, LoadKind.CENTRIFUGAL}
    if any(ld.kind in body for ld in project.loads) and current.density != new.density:
        return tr("자중·원심력은 밀도에 비례합니다.")
    for fx in project.fixtures:
        if fx.kind == FixtureKind.ELASTIC:
            return tr("탄성 지지는 부품 강성과의 비율로 힘을 나눕니다.")
        if fx.kind == FixtureKind.DISPLACEMENT and any(v for v in fx.displacement or () if v):
            return tr("강제 변위로 생기는 응력은 탄성계수에 비례합니다.")
    if project.bolts:
        return tr("볼트와 부품의 강성 비율이 바뀝니다.")
    if result.gap_closed or _reaches_support(project, result, current, new):
        # with a gap, what touches depends on how far the parts give: a strip that comes
        # down on the floor in steel would carry more there when it is softer
        return tr("벌어져 있던 틈이 닿는 정도가 재료에 따라 달라집니다.")
    return None


def _reaches_support(
    project: Project, result: StaticResult, current: Material, new: Material
) -> bool:
    """Whether the displacements scaled to the new material go through the floor or a wall
    somewhere: contact that the solved result does not have."""
    from kstruct.fem.floor import planes

    u = result.displacement * (current.youngs_modulus / new.youngs_modulus)
    slack = 1e-3 * float(np.abs(u).max())
    for plane in planes(project):
        x = (result.mesh.nodes + u)[:, plane.axis]
        if (plane.sign * (x - plane.level)).min() < -slack:
            return True
    return False


def swap_material(
    project: Project, result: StaticResult, new: Material
) -> tuple[StaticResult | None, str | None]:
    """(result with every part made of `new`, None) or (None, reason it is not exact)."""
    reason = why_not_exact(project, result, new)
    if reason is not None:
        return None, reason
    current = next(iter(result.materials.values()))
    ratio = current.youngs_modulus / new.youngs_modulus
    return (
        replace(
            result,
            materials={pid: new for pid in result.materials},
            displacement=result.displacement * ratio,
        ),
        None,
    )
