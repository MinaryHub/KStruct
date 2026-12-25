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
from kstruct.fem.singularity import CONCAVE_EDGE, JOINT_EDGE, KIND_NAMES
from kstruct.fem.static import FOS_CAP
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


def nonlinear_causes(project: Project, result) -> list[str]:
    """What in the model makes the stresses not proportional to the loads."""
    if result.cases is not None:  # an envelope: every case in it has to be proportional
        found = [nonlinear_causes(with_case(project, i), c) for i, c in enumerate(result.cases)]
        return list(dict.fromkeys(cause for causes in found for cause in causes))
    causes = []
    if result.nonlinear is not None:
        causes.append(tr("항복·큰 변형"))
    # resting on the floor or leaning on a wall is a contact as well
    if getattr(result, "floor", None) is not None or any(
        w is not None for w in getattr(result, "walls", None) or []
    ):
        causes.append(tr("바닥·벽에 닿음"))
    if any(c.kind == ConnectionKind.CONTACT for c in project.connections):
        causes.append(tr("부품끼리 얹힘·접촉"))
    if any(b.preload for b in project.bolts):
        causes.append(tr("볼트 체결력"))
    if result.thermal is not None or any(
        ld.kind in THERMAL_LOADS or ld.kind == LoadKind.TEMPERATURE for ld in project.loads
    ):
        causes.append(tr("열"))
    if any(
        fx.kind == FixtureKind.DISPLACEMENT and any(fx.displacement or ())
        for fx in project.fixtures
    ):
        causes.append(tr("강제 변위"))
    return causes


def linear_in_loads(project: Project, result) -> bool:
    """True when every stress scales with the loads (and with nothing else)."""
    return not nonlinear_causes(project, result)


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


def _margin(part) -> float:
    """How far a part is from its target, over the static and the repeated load: below 1
    it misses it."""
    fos = part.governing_fos
    if part.fatigue_fos is not None:
        fos = min(fos, part.fatigue_fos)
    return fos / part.target


def _floor(x: float) -> str:
    """Two decimals (three significant digits below 0.1), rounded down."""
    digits = 2 if x >= 0.1 else 2 - math.floor(math.log10(x))
    return f"{math.floor(x * 10**digits + 1e-9) / 10**digits:.{digits}f}"


def design_advice(project: Project, result, summary) -> list[str]:
    """Plain-language suggestions for the weakest part (empty when there is nothing
    useful to say)."""
    if not summary.parts or result.nonlinear is not None:
        return []
    weak_bolts = [b for b in summary.bolts if b.safety_factor < BOLT_TARGET]
    if summary.verdict == Verdict.OK and not weak_bolts:
        return _save_material(project, result, summary)
    us = system_of(project)
    # the check furthest below its target, over every part and the repeated load: that is
    # the one a smaller load has to satisfy (parts may have different targets)
    worst = min(summary.parts, key=_margin)
    r = 1 / _margin(worst)
    fatigue = worst.fatigue_fos is not None and worst.fatigue_fos < worst.governing_fos
    node = worst.fatigue_node if fatigue else worst.governing_node
    if r <= 1 or node < 0:
        return _bolts(weak_bolts)
    harmonic = getattr(result, "harmonic", None) is not None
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
    elif worst.singular_kind == KIND_NAMES[JOINT_EDGE]:
        lines.append(
            tr(
                "{name}: 응력이 가장 큰 곳은 다른 부품과 붙인 자리의 가장자리입니다. 붙는 면을 "
                "넓히거나, 보강판(리브)을 대거나, 용접 살을 크게 하면 응력이 낮아집니다.",
                name=name,
            )
        )
    if where["hole"] is not None:
        lines.append(
            tr(
                "{name}: 가장 약한 곳이 구멍(지름 {d}) 가장자리입니다. 구멍 둘레에는 응력이 몰립니다"
                "(넓은 판을 당길 때 이론적으로 평균의 3배). 구멍을 응력이 낮은 곳으로 옮기거나, "
                "가장자리까지의 거리를 늘리거나, 구멍 둘레를 두껍게(보스) 하세요.",
                name=name,
                d=fmt(us, "length", 2 * where["hole"], ".3g"),
            )
        )
    elif where["fillet"] is not None:
        lines.append(
            tr(
                "{name}: 가장 약한 곳이 필렛(반지름 {r})입니다. 반지름을 키우면 응력이 낮아집니다.",
                name=name,
                r=fmt(us, "length", where["fillet"], ".3g"),
            )
        )
    causes = nonlinear_causes(project, result)
    if causes:
        lines.append(
            tr(
                "이 모델은 하중을 절반으로 줄여도 응력이 꼭 절반이 되지는 않습니다({causes} 때문). "
                "하중이나 두께를 바꾼 뒤 다시 해석해 확인하세요.",
                causes=", ".join(causes),
            )
        )
        return lines + _bolts(weak_bolts)
    k = _floor(1 / r)  # rounded down: at the factor as printed the target is met
    lines.append(
        tr("하중을 지금의 {k}배 이하로 줄이면 모든 부품이 권장 안전율을 만족합니다.", k=k)
        if not harmonic
        else tr(
            "흔들리는 하중의 크기를 지금의 {k}배 이하로 줄이면 모든 부품이 권장 안전율을 "
            "만족합니다.",
            k=k,
        )
    )
    lines += _bolts(weak_bolts)
    if harmonic:
        return lines  # thickness or material also move the natural frequencies
    if where["thickness"] is not None:
        t = where["thickness"]
        lines.append(
            tr(
                "가장 약한 곳의 벽({t})을 두껍게 하세요: 휘는 벽이면 약 {b}, 당기거나 눌리는 "
                "벽이면 약 {m}이면 권장값을 만족합니다. 어림값이니 바꾼 뒤 다시 해석하세요. "
                "리브를 더해도 됩니다.",
                t=fmt(us, "length", t, ".3g"),
                b=fmt(us, "length", t * math.sqrt(r), ".3g"),
                m=fmt(us, "length", t * r, ".3g"),
            )
        )
    if not fatigue:
        lines += _materials(project, result, worst, r)
    return lines


def _save_material(project: Project, result, summary) -> list[str]:
    """Everything holds with a wide margin: how much thinner the governing wall may be."""
    worst = min(summary.parts, key=_margin)
    r = 1 / _margin(worst)
    # the wall where the smaller factor is, under the repeated load as well: thinned by the
    # static one alone a plate with a fatigue factor of 3.1 came out at 0.8
    fatigue = worst.fatigue_fos is not None and worst.fatigue_fos < worst.governing_fos
    node = worst.fatigue_node if fatigue else worst.governing_node
    if r > 1 / GENEROUS or node < 0:
        return []
    if any(b.safety_factor < GENEROUS for b in summary.bolts):
        return []
    us = system_of(project)
    if worst.governing_fos >= FOS_CAP:
        return [
            tr(
                "여유가 아주 큽니다. 하중을 빠뜨리지 않았는지 확인하고, 맞다면 더 얇거나 가벼운 "
                "형상을 검토해도 됩니다."
            )
        ]
    if getattr(result, "harmonic", None) is not None or not linear_in_loads(project, result):
        return []
    t = _location(project, result.mesh, worst, node)["thickness"]
    if t is None:
        return []
    return [
        tr(
            "여유가 큽니다. 하중이 확실하다면 {name}의 가장 약한 벽({t})을 약 {b}까지 줄여도 "
            "권장값을 만족합니다. 어림값이니 줄인 뒤 다시 해석해 확인하세요.",
            name=tr_data(worst.name),
            t=fmt(us, "length", t, ".3g"),
            b=fmt(us, "length", t * math.sqrt(r), ".3g"),
        )
    ]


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


def _strength(m, compression: bool) -> float:
    """The strength a material is judged against (MPa)."""
    if m.ductile:
        return m.yield_strength
    return (m.compressive_strength or m.tensile_strength) if compression else m.tensile_strength


def _materials(project: Project, result, worst, r: float) -> list[str]:
    """Materials strong enough for the same stresses; when the swap changes the stresses
    they are named with the advice to run it again."""
    from kstruct.whatif import why_not_exact

    pack = standards.effective_pack(project)
    us = system_of(project)
    current = result.materials.get(worst.part_id)
    if current is None:
        return []
    needed = worst.capacity * r
    fits, near = [], []  # near: strong enough, but the stresses change with the swap
    nodes = result.mesh.part_nodes(worst.part_id)
    pull = max(float(result.principal[nodes, 0].max()), 0.0)
    push = max(float(-result.principal[nodes, 2].min()), 0.0)
    for m in standards.project_materials(project).values():
        if m.ductile != current.ductile or m.id == current.id:
            continue
        if _strength(m, worst.crushing) < needed:
            continue
        # a brittle part breaks where it is pulled or crushed, whichever comes first
        target = pack.target(m)
        if not m.ductile and (
            _strength(m, False) < target * pull or _strength(m, True) < target * push
        ):
            continue
        exact = why_not_exact(project, result, m) is None
        found = fits if exact else near
        found.append((_strength(m, worst.crushing), tr_data(pack.material_name(m))))
    strength = (
        tr("항복강도") if current.ductile else tr("압축 강도") if worst.crushing else tr("인장강도")
    )
    values = dict(
        name=tr_data(worst.name),
        strength=strength,
        need=fmt(us, "stress", needed, ",.0f"),
        now=fmt(us, "stress", worst.capacity, ",.0f"),
    )
    if near and not fits:
        near.sort()
        return [
            tr(
                "{name}의 재료만 바꾼다면 {strength} {need} 이상이 필요합니다(지금 {now}). 후보: "
                "{names}. 이 모델은 재료를 바꾸면 응력도 달라질 수 있으니 바꾼 뒤 다시 해석해 "
                "확인하세요.",
                names=", ".join(n for _, n in near[:3]),
                **values,
            )
        ]
    if not fits:
        return [
            tr(
                "{name}의 재료만 바꾼다면 {strength} {need} 이상이 필요합니다(지금 {now}). 목록에 "
                "바로 바꿀 수 있는 재료가 없어 형상 변경을 권합니다.",
                **values,
            )
        ]
    fits.sort()
    return [
        tr(
            "{name}의 재료만 바꾼다면 {strength} {need} 이상이 필요합니다(지금 {now}). 후보: "
            "{names}. '재료 바꿔 보기'로 바로 확인할 수 있습니다.",
            names=", ".join(n for _, n in fits[:3]),
            **values,
        )
    ]
