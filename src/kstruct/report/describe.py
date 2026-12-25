"""Plain-language, unit-aware descriptions of fixtures, loads and connections.

Shared by the wizard panels and the PDF report so both always say the same thing.
"""

from __future__ import annotations

from collections.abc import Callable

from kstruct.i18n import N_, tr, tr_data
from kstruct.model import (
    GRAVITY,
    Connection,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Load,
    LoadKind,
    Project,
)
from kstruct.units import fmt, quantity, system_of

FIXTURE_NAMES = {
    FixtureKind.FIXED: N_("완전 고정"),
    FixtureKind.ROLLER: N_("미끄럼 지지"),
    FixtureKind.PIN: N_("핀 지지"),
    FixtureKind.DISPLACEMENT: N_("강제 변위"),
    FixtureKind.ELASTIC: N_("탄성 지지"),
}
# whole sentences per kind ({a}, {b}: the two face lists)
CONNECTION_TEXTS = {
    ConnectionKind.BONDED: N_("접합: {a} ↔ {b}"),
    ConnectionKind.CONTACT: N_("접촉: {a} ↔ {b}"),
    ConnectionKind.BOLT: N_("볼트: {a} ↔ {b}"),
}

FaceNamer = Callable[[list[FaceRef]], str]


def plain_faces(project: Project) -> FaceNamer:
    """Face names without geometry lookups (used by the report)."""
    multi = len(project.parts) > 1

    def name(refs: list[FaceRef]) -> str:
        return ", ".join(
            tr("{part} 면#{n}", part=tr_data(project.part(r.part_id).name), n=r.face_index + 1)
            if multi
            else tr("면#{n}", n=r.face_index + 1)
            for r in refs
        )

    return name


def _vector(values: list[float]) -> tuple[str, str, str, str]:
    """(size, x, y, z) in words. Small ones keep their digits: a load of 0.3 lbf used to
    read "0.3 lbf (+0, +0, -0)"."""
    size = sum(v * v for v in values) ** 0.5

    def component(v: float) -> str:
        if abs(v) <= 1e-9 * size:  # left over from turning the load with its part
            return "0"
        return f"{v:+,.0f}" if abs(v) >= 1000 else f"{v:+.4g}"

    text = f"{size:,.1f}" if size >= 10 or size == 0 else f"{size:.4g}"
    return text, *(component(v) for v in values)


def describe_fixture(project: Project, fx: Fixture, faces: FaceNamer | None = None) -> str:
    faces = faces or plain_faces(project)
    system = system_of(project)
    detail = ""
    if fx.kind == FixtureKind.DISPLACEMENT:
        parts = [
            f"{axis} {fmt(system, 'length', d, '+.4g')}"
            for axis, d in zip("XYZ", fx.displacement, strict=True)
            if d is not None
        ]
        detail = f" ({', '.join(parts)})" if parts else ""
    elif fx.kind == FixtureKind.ELASTIC:
        detail = f" ({fmt(system, 'stiffness', fx.stiffness)})"
    if fx.symmetry:
        return tr("대칭면 (미끄럼 지지): {faces}", faces=faces(fx.faces))
    return f"{tr(FIXTURE_NAMES[fx.kind])}{detail}: {faces(fx.faces)}"


def describe_floor(project: Project) -> str | None:
    """The floor as a support (None without a floor)."""
    if project.floor is None:
        return None
    return tr(
        "바닥 (닿은 곳을 받침, 들리면 떨어짐): 높이 Z {height}, 마찰계수 μ={mu:g}",
        height=fmt(system_of(project), "length", project.floor.height, ".4g"),
        mu=project.floor.friction,
    )


def describe_wall(project: Project, index: int) -> str:
    """A wall as a support: where it stands, and whether the parts lean on it or are
    fastened to it."""
    w = project.walls[index]
    axis = "XY"[w.axis]
    where = fmt(system_of(project), "length", w.position, ".4g")
    face = f"{'+' if w.side >= 0 else '-'}{axis}"
    if w.attached:
        return tr(
            "벽 {n} (붙임: 닿은 면을 고정): {axis} = {where}, {face} 쪽을 향함",
            n=index + 1,
            axis=axis,
            where=where,
            face=face,
        )
    return tr(
        "벽 {n} (기댐: 누르면 받침, 떨어지면 놓음): {axis} = {where}, {face} 쪽을 향함, "
        "마찰계수 μ={mu:g}",
        n=index + 1,
        axis=axis,
        where=where,
        face=face,
        mu=w.friction,
    )


def supports(project: Project) -> list[str]:
    """Every support in words: the fixtures, then the floor and the walls."""
    out = [describe_fixture(project, f) for f in project.fixtures]
    floor = describe_floor(project)
    walls = [describe_wall(project, i) for i in range(len(getattr(project, "walls", [])))]
    return out + ([floor] if floor else []) + walls


def describe_connection(project: Project, c: Connection, faces: FaceNamer | None = None) -> str:
    faces = faces or plain_faces(project)
    a, b = faces(c.faces_a), faces(c.faces_b)
    if c.kind == ConnectionKind.CONTACT and c.friction > 0:
        return tr("접촉 (마찰 μ={mu:g}): {a} ↔ {b}", mu=c.friction, a=a, b=b)
    if c.kind == ConnectionKind.CONTACT:
        return tr("접촉 (마찰 없음): {a} ↔ {b}", a=a, b=b)
    return tr(CONNECTION_TEXTS[c.kind], a=a, b=b)


def describe_load(project: Project, ld: Load, faces: FaceNamer | None = None) -> str:
    faces = faces or plain_faces(project)
    system = system_of(project)
    if ld.kind == LoadKind.FORCE:
        fq = quantity(system, "force")
        mag, fx, fy, fz = _vector([fq.show(c) for c in ld.vector])
        return tr(
            "힘 {mag} {unit} ({fx}, {fy}, {fz}): {faces}",
            mag=mag,
            unit=fq.unit,
            fx=fx,
            fy=fy,
            fz=fz,
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.PRESSURE:
        return tr(
            "압력 {value}: {faces}",
            value=fmt(system, "stress", ld.magnitude),
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.GRAVITY:
        g = (sum(c * c for c in ld.vector) ** 0.5) / GRAVITY
        return tr("자중 {g:.2g} g", g=g)
    if ld.kind == LoadKind.TORQUE:
        return tr(
            "토크 {value}{axis}: {faces}",
            value=fmt(system, "torque", ld.magnitude),
            axis=_axis(ld),
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.BEARING:
        fq = quantity(system, "force")
        mag, fx, fy, fz = _vector([fq.show(c) for c in ld.vector])
        return tr(
            "베어링 하중 {mag} {unit} ({fx}, {fy}, {fz}): {faces}",
            mag=mag,
            unit=fq.unit,
            fx=fx,
            fy=fy,
            fz=fz,
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.REMOTE:
        fq = quantity(system, "force")
        mag, fx, fy, fz = _vector([fq.show(c) for c in ld.vector])
        lq = quantity(system, "length")
        px, py, pz = (lq.show(c) for c in (ld.point or (0.0, 0.0, 0.0)))
        return tr(
            "원격 하중 {mag} {unit} ({fx}, {fy}, {fz}), "
            "작용점 ({px:.4g}, {py:.4g}, {pz:.4g}) {length}: {faces}",
            mag=mag,
            unit=fq.unit,
            fx=fx,
            fy=fy,
            fz=fz,
            px=px,
            py=py,
            pz=pz,
            length=lq.unit,
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.MOMENT:
        mq = quantity(system, "torque")
        mag, mx, my, mz = _vector([mq.show(c) for c in ld.vector])
        return tr(
            "모멘트 {mag} {unit} ({mx}, {my}, {mz}): {faces}",
            mag=mag,
            unit=mq.unit,
            mx=mx,
            my=my,
            mz=mz,
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.CENTRIFUGAL:
        return tr(
            "원심력 {value}{axis}",
            value=fmt(system, "speed", ld.magnitude, ",.0f"),
            axis=_axis(ld),
        )
    if ld.kind == LoadKind.FACE_TEMPERATURE:
        return tr(
            "고정 온도 {value}: {faces}",
            value=fmt(system, "temperature", ld.magnitude, ".1f"),
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.HEAT_FLOW:
        return tr(
            "열 입력 {value}: {faces}",
            value=fmt(system, "power", ld.magnitude),
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.CONVECTION:
        air = fmt(system, "temperature", ld.ambient, ".0f")
        return tr(
            "대류 h={h:.3g} W/m²K, 공기 {air}: {faces}",
            h=ld.magnitude,
            air=air,
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.RADIATION:
        around = fmt(system, "temperature", ld.ambient, ".0f")
        return tr(
            "복사 ε={e:.2g}, 주변 {around}: {faces}",
            e=ld.magnitude,
            around=around,
            faces=faces(ld.faces),
        )
    return tr(
        "온도 변화 {value}",
        value=fmt(system, "temperature_change", ld.magnitude, "+.1f"),
    )


def _axis(ld: Load) -> str:
    norm = sum(c * c for c in ld.vector) ** 0.5
    if norm == 0:
        return tr(", 원통면의 축")
    for i, name in enumerate("XYZ"):
        c = ld.vector[i] / norm
        if abs(c) > 1 - 1e-6:  # rounding the components called (0.9, 0.44, 0) "X"
            return tr(", {name} 축", name=name) if c > 0 else tr(", −{name} 축", name=name)
    x, y, z = (c / norm for c in ld.vector)
    return tr(", 축 방향 ({x:+.2f}, {y:+.2f}, {z:+.2f})", x=x, y=y, z=z)
