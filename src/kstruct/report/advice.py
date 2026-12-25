"""What to change after a strength verdict, from where the governing stress sits.

The location is classified from the B-rep faces through the governing node: a sharp
concave corner (a stress singularity), a hole, a fillet, a thin wall. The numbers come
only from scaling laws that hold exactly for a linear analysis:

- load: stress is proportional to load, so the load the target allows is fos / target
  times the present one;
- material: with one material and the same Poisson's ratio the stresses do not change
  (kstruct/whatif.py), so the strength needed is target / fos times the present one;
- wall thickness: a wall that bends carries σ ∝ 1/t², one pulled or pushed σ ∝ 1/t, so
  the thickness needed lies between √r and r times the present one, r = target / fos.
  Which of the two applies is not known here and both are stated.

Nothing else gets a number (no "a fillet of R lowers the stress by x %").
"""

from __future__ import annotations

import math

import numpy as np

from kstruct import standards
from kstruct.fem.singularity import CONCAVE_EDGE, KIND_NAMES
from kstruct.i18n import tr, tr_data
from kstruct.model import (
    THERMAL_LOADS,
    ConnectionKind,
    FixtureKind,
    LoadKind,
    Project,
    with_case,
)
from kstruct.report.summary import BOLT_TARGET
from kstruct.standards import Verdict
from kstruct.units import fmt, system_of

THIN = 0.15  # a wall thinner than this times the part's largest extent counts as thin
HOLE_SPAN = 0.6 * math.pi  # a concave cylinder spanning more than this is (part of) a hole
GENEROUS = 3.0  # safety factor above this times the target: room to save material


def linear_in_loads(project: Project, result) -> bool:
    """True when every stress scales with the loads (and with nothing else)."""
    if result.cases is not None:  # an envelope: every case in it has to
        return all(linear_in_loads(with_case(project, i), r) for i, r in enumerate(result.cases))
    if result.nonlinear is not None or result.thermal is not None:
        return False
    if any(c.kind == ConnectionKind.CONTACT for c in project.connections):
        return False
    if getattr(result, "floor", None) is not None:  # resting on the floor is a contact
        return False
    if any(w is not None for w in getattr(result, "walls", None) or []):  # leaning on a wall
        return False
    if any(b.preload for b in project.bolts):
        return False
    if any(ld.kind in THERMAL_LOADS or ld.kind == LoadKind.TEMPERATURE for ld in project.loads):
        return False
    return not any(
        fx.kind == FixtureKind.DISPLACEMENT and any(fx.displacement or ())
        for fx in project.fixtures
    )


def _faces_at(mesh, node: int) -> list[int]:
    """B-rep faces (of the node's part) whose surface triangles hold the node; for an
    interior node those at the closest surface node."""
    hit = np.flatnonzero((mesh.tris == node).any(axis=1))
    if len(hit) == 0:
        surface = np.unique(mesh.tris)
        nearest = surface[np.argmin(np.linalg.norm(mesh.nodes[surface] - mesh.nodes[node], axis=1))]
        hit = np.flatnonzero((mesh.tris == nearest).any(axis=1))
    return sorted({int(f) for f in mesh.tri_face[hit]})


def _cylinder(face):
    """(radius, concave, angular span) of a cylindrical face, else None."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_REVERSED

    surface = BRepAdaptor_Surface(face)
    if surface.GetType() != GeomAbs_Cylinder:
        return None
    u0, u1, _v0, _v1 = BRepTools.UVBounds_s(face)
    # the surface normal points away from the axis; a reversed face has the material
    # outside the cylinder: a hole or a fillet in a concave corner
    concave = face.Orientation() == TopAbs_REVERSED
    return surface.Cylinder().Radius(), concave, u1 - u0


def _location(project: Project, mesh, part_summary, node: int) -> dict:
    """What the node sits on: hole / fillet radius, wall thickness."""
    from kstruct.geometry.tessellate import faces_of
    from kstruct.geometry.thickness import face_thickness

    part = project.part(part_summary.part_id)
    faces = faces_of(part.shape)
    out = {"hole": None, "fillet": None, "thickness": None}
    indices = _faces_at(mesh, node)
    for i in indices:
        cyl = _cylinder(faces[i])
        if cyl is None or not cyl[1]:
            continue
        radius, _, span = cyl
        if span > HOLE_SPAN:
            out["hole"] = radius
        else:
            out["fillet"] = radius
    nodes = mesh.part_nodes(part_summary.part_id)
    extent = float(np.ptp(mesh.nodes[nodes], axis=0).max())
    walls = face_thickness(part.shape)
    thick = [walls[i] for i in indices if i in walls]
    if thick and min(thick) < THIN * extent:
        out["thickness"] = min(thick)
    return out


def design_advice(project: Project, result, summary) -> list[str]:
    """Plain-language suggestions for the weakest part (empty when there is nothing
    useful to say)."""
    if not summary.parts or result.nonlinear is not None:
        return []
    us = system_of(project)
    # the check furthest below its target, over every part and the repeated load: that is
    # the one a smaller load has to satisfy (parts may have different targets)
    worst = min(summary.parts, key=_margin)
    fos, target = worst.governing_fos, worst.target
    fatigue = (
        worst.fatigue_fos is not None
        and worst.fatigue_fos < fos
        and worst.fatigue_verdict != Verdict.OK
    )
    weak_bolts = [b for b in summary.bolts if b.safety_factor < BOLT_TARGET]
    if fatigue:
        fos = worst.fatigue_fos
    harmonic = getattr(result, "harmonic", None) is not None
    # room to spare under the repeated load as well: thinned by the static factor alone a
    # plate with a fatigue factor of 3.1 came out at 0.8
    generous = not (fatigue or weak_bolts) and all(
        _margin(s) >= GENEROUS and s.verdict == Verdict.OK for s in summary.parts
    )
    if worst.verdict == Verdict.OK and not generous and not fatigue:
        return _bolts(weak_bolts)
    node = worst.fatigue_node if fatigue else worst.governing_node
    if node < 0:
        return _bolts(weak_bolts)
    where = _location(project, result.mesh, worst, node)
    name = tr_data(worst.name)
    lines = []

    # where the stress gathers and what to do about it there
    if worst.singular_kind == KIND_NAMES[CONCAVE_EDGE]:
        lines.append(
            tr(
                "{name}: 응력이 가장 큰 곳은 필렛 없는 오목 모서리입니다. 모서리에 필렛(둥글림)을 "
                "주는 것이 가장 효과적입니다. 반지름이 클수록 응력이 낮아지며, 필렛을 넣은 뒤 다시 "
                "해석하면 그 자리의 실제 응력을 볼 수 있습니다.",
                name=name,
            )
        )
    if where["hole"] is not None:
        lines.append(
            tr(
                "{name}: 판정 위치가 구멍(지름 {d}) 가장자리입니다. 구멍 둘레에는 응력이 몰립니다"
                "(넓은 판을 당길 때 이론적으로 평균의 3배). 구멍을 응력이 낮은 곳으로 옮기거나, "
                "가장자리까지의 거리를 늘리거나, 구멍 둘레를 두껍게(보스) 하세요.",
                name=name,
                d=fmt(us, "length", 2 * where["hole"], ".3g"),
            )
        )
    elif where["fillet"] is not None:
        lines.append(
            tr(
                "{name}: 판정 위치가 필렛(반지름 {r})입니다. 반지름을 키우면 응력이 낮아집니다.",
                name=name,
                r=fmt(us, "length", where["fillet"], ".3g"),
            )
        )
    if generous:
        if where["thickness"] is not None and not harmonic and linear_in_loads(project, result):
            repeated = worst.fatigue_fos is not None and worst.fatigue_fos < fos
            if repeated:
                fos = worst.fatigue_fos
            r = target / fos
            lines.append(
                tr(
                    "여유가 큽니다({kind} {fos:.1f}, 권장 {target:.1f}). 하중이 확실하다면 가장 약한 "
                    "곳의 벽(두께 {t})을 약 {b}까지 줄여도 권장값을 만족합니다(굽힘을 받는 벽 기준의 "
                    "선형 비례 추정이며, 당김·누름을 받는 벽이면 더 얇아도 됩니다). 줄인 뒤 다시 "
                    "해석해 확인하세요.",
                    kind=tr("피로 안전율") if repeated else tr("안전율"),
                    fos=fos,
                    target=target,
                    t=fmt(us, "length", where["thickness"], ".3g"),
                    b=fmt(us, "length", where["thickness"] * math.sqrt(r), ".3g"),
                )
            )
        return lines

    if not linear_in_loads(project, result):
        lines.append(
            tr(
                "접촉·예압·열응력·강제 변위가 있어 응력이 하중에 정비례하지 않으므로, 두께·하중을 "
                "몇 배 바꿀지는 바꾼 뒤 다시 해석해 확인하세요."
            )
        )
        return lines + _bolts(weak_bolts)
    r = target / fos
    kind = tr("피로 안전율") if fatigue else tr("안전율")
    # rounded down: at the load factor as printed the target is met, not just missed
    allowed = _floor(1 / r)
    lines.append(
        tr(
            "하중을 지금의 {k}배 이하로 줄이면 권장 {kind}({target:.1f})을 만족합니다"
            "(선형 해석이라 응력은 하중에 정비례).",
            k=allowed,
            kind=kind,
            target=target,
        )
        if not harmonic
        else tr(
            "흔들리는 하중의 크기를 지금의 {k}배 이하로 줄이면 권장 {kind}({target:.1f})을 "
            "만족합니다(응답은 하중 크기에 정비례).",
            k=allowed,
            kind=kind,
            target=target,
        )
    )
    lines += _bolts(weak_bolts)
    if harmonic:
        return lines  # thickness or material also move the natural frequencies
    if where["thickness"] is not None:
        t = where["thickness"]
        lines.append(
            tr(
                "판정 위치의 벽 두께는 {t}입니다. 그 벽이 굽힘을 받는다면 약 {b}(×{fb:.2f}), "
                "당김·누름을 받는다면 약 {m}(×{fm:.2f})로 두껍게 하면 권장값을 만족합니다(선형 비례 "
                "추정, 두께 외 형상은 그대로일 때). 리브를 더하는 것도 방법입니다.",
                t=fmt(us, "length", t, ".3g"),
                b=fmt(us, "length", t * math.sqrt(r), ".3g"),
                fb=math.sqrt(r),
                m=fmt(us, "length", t * r, ".3g"),
                fm=r,
            )
        )
    if not fatigue:
        lines += _materials(project, result, worst, r)
    return lines


def _bolts(weak: list) -> list[str]:
    if not weak:
        return []
    b = min(weak, key=lambda b: b.safety_factor)
    return [
        tr(
            "볼트 {name}은(는) 따로 봐야 합니다(안전율 {fos:.2f}, 권장 {target:.1f}): 더 굵거나 "
            "등급이 높은 볼트를 쓰거나 볼트를 더하세요.",
            name=tr_data(b.name),
            fos=b.safety_factor,
            target=BOLT_TARGET,
        )
    ]


def _materials(project: Project, result, worst, r: float) -> list[str]:
    """Materials strong enough for the same stresses (exact swaps only)."""
    from kstruct.whatif import why_not_exact

    pack = standards.effective_pack(project)
    us = system_of(project)
    current = result.materials.get(worst.part_id)
    if current is None:
        return []
    needed = worst.capacity * r
    fits, near = [], []  # near: strong enough, but the stresses change with the swap
    for m in standards.project_materials(project).values():
        if m.ductile != current.ductile or m.id == current.id:
            continue
        capacity = _capacity(m, worst.crushing)
        if capacity < needed or (not m.ductile and not _holds(result, worst, m)):
            continue
        exact = why_not_exact(project, result, m) is None
        (fits if exact else near).append((capacity, tr_data(pack.material_name(m))))
    strength = (
        tr("항복강도") if current.ductile else tr("압축강도") if worst.crushing else tr("인장강도")
    )
    if near and not fits:
        near.sort()
        return [
            tr(
                "재료만 바꾼다면 {strength} {need} 이상이 필요합니다(지금 {now}). 후보: {names}. "
                "이 모델은 재료를 바꾸면 응력 분포도 달라질 수 있으니 바꾼 뒤 다시 해석해 확인하세요.",
                strength=strength,
                need=fmt(us, "stress", needed, ",.0f"),
                now=fmt(us, "stress", worst.capacity, ",.0f"),
                names=", ".join(n for _, n in near[:3]),
            )
        ]
    if not fits:
        return [
            tr(
                "재료만 바꾼다면 {strength} {need} 이상이 필요합니다(지금 {now}). 목록에 그런 "
                "재료가 없어 형상 변경을 권합니다.",
                strength=strength,
                need=fmt(us, "stress", needed, ",.0f"),
                now=fmt(us, "stress", worst.capacity, ",.0f"),
            )
        ]
    fits.sort()
    return [
        tr(
            "재료만 바꾼다면 {strength} {need} 이상이 필요합니다(지금 {now}). 같은 응력 분포로 "
            "바로 쓸 수 있는 후보: {names}. 결과 화면의 '재료 바꿔 보기'로 바로 확인할 수 있습니다.",
            strength=strength,
            need=fmt(us, "stress", needed, ",.0f"),
            now=fmt(us, "stress", worst.capacity, ",.0f"),
            names=", ".join(n for _, n in fits[:3]),
        )
    ]


def _capacity(m, crushing: bool) -> float:
    """The strength a part of this material is judged by where it is weakest."""
    if m.ductile:
        return m.yield_strength
    return (m.compressive_strength or m.tensile_strength) if crushing else m.tensile_strength


def _holds(result, worst, m) -> bool:
    """A brittle part has two limits: the candidate must meet the target where it is
    pulled as well as where it is squeezed (the stresses stay the same)."""
    p = result.principal[result.mesh.part_nodes(worst.part_id)]
    pull = max(float(p[:, 0].max()), 0.0)
    push = max(float(-p[:, 2].min()), 0.0)
    return m.tensile_strength >= worst.target * pull and _capacity(m, True) >= worst.target * push


def _floor(x: float) -> str:
    """Two decimals (three significant digits below 0.1), rounded down."""
    digits = 2 if x >= 0.1 else 2 - math.floor(math.log10(x))
    return f"{math.floor(x * 10**digits + 1e-9) / 10**digits:.{digits}f}"


def _margin(s) -> float:
    """How far a part is from its target: below 1 it misses it."""
    fos = s.governing_fos
    if s.fatigue_fos is not None:
        fos = min(fos, s.fatigue_fos)
    return fos / s.target
