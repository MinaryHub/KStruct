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
    ConnectionKind.BONDED: N_("붙음: {a} ↔ {b}"),
    ConnectionKind.CONTACT: N_("얹힘: {a} ↔ {b}"),
    ConnectionKind.BOLT: N_("볼트: {a} ↔ {b}"),
}

# directions people name; anything else is given as components
DIRECTION_WORDS = (
    ((1, 0, 0), N_("+X 방향")),
    ((-1, 0, 0), N_("−X 방향")),
    ((0, 1, 0), N_("+Y 방향")),
    ((0, -1, 0), N_("−Y 방향")),
    ((0, 0, 1), N_("+Z 방향 (위)")),
    ((0, 0, -1), N_("−Z 방향 (아래)")),
)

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


def describe_connection(project: Project, c: Connection) -> str:
    """The two parts and how they hold together. Without face numbers: the panel lights
    the faces up in the 3D view, and which faces touch follows from where the parts are."""

    def names(refs: list[FaceRef]) -> str:
        ids = dict.fromkeys(r.part_id for r in refs)
        return ", ".join(tr_data(project.part(i).name) for i in ids)

    a, b = names(c.faces_a), names(c.faces_b)
    if c.kind == ConnectionKind.CONTACT and c.friction > 0:
        return tr("얹힘 (마찰 μ={mu:g}): {a} ↔ {b}", mu=c.friction, a=a, b=b)
    if c.kind == ConnectionKind.CONTACT:
        return tr("얹힘 (마찰 없음): {a} ↔ {b}", a=a, b=b)
    return tr(CONNECTION_TEXTS[c.kind], a=a, b=b)


def direction_words(vector) -> str:
    """ "아래(−Z)" for a vector along an axis, else its components as shares of the whole."""
    norm = sum(c * c for c in vector) ** 0.5
    if norm == 0:
        return "–"
    unit = [c / norm for c in vector]
    for axis, words in DIRECTION_WORDS:
        if sum(a * b for a, b in zip(axis, unit, strict=True)) > 1 - 1e-9:
            return tr(words)
    x, y, z = unit
    return tr("비스듬히 (X {x:+.2f}, Y {y:+.2f}, Z {z:+.2f})", x=x, y=y, z=z)


def describe_load(project: Project, ld: Load, faces: FaceNamer | None = None) -> str:
    faces = faces or plain_faces(project)
    system = system_of(project)
    if ld.kind == LoadKind.FORCE:
        return tr(
            "힘 {value} {direction}: {faces}",
            value=_size(system, "force", ld.vector),
            direction=direction_words(ld.vector),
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
        return tr("자중 {g:.3g} g, {direction}", g=g, direction=direction_words(ld.vector))
    if ld.kind == LoadKind.TORQUE:
        return tr(
            "토크 {value}{axis}: {faces}",
            value=fmt(system, "torque", ld.magnitude),
            axis=_axis(ld),
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.BEARING:
        return tr(
            "베어링 하중 {value} {direction}: {faces}",
            value=_size(system, "force", ld.vector),
            direction=direction_words(ld.vector),
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.REMOTE:
        lq = quantity(system, "length")
        px, py, pz = (lq.show(c) for c in (ld.point or (0.0, 0.0, 0.0)))
        return tr(
            "원격 하중 {value} {direction}, 작용점 ({px:.4g}, {py:.4g}, {pz:.4g}) {length}: {faces}",
            value=_size(system, "force", ld.vector),
            direction=direction_words(ld.vector),
            px=px,
            py=py,
            pz=pz,
            length=lq.unit,
            faces=faces(ld.faces),
        )
    if ld.kind == LoadKind.MOMENT:
        return tr(
            "모멘트 {value}{axis}: {faces}",
            value=_size(system, "torque", ld.vector),
            axis=_axis(ld),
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


def _size(system: str, kind: str, vector) -> str:
    """Length of a load vector with its unit: whole numbers as they were typed (1000 N),
    one decimal otherwise."""
    norm = sum(c * c for c in vector) ** 0.5
    shown = quantity(system, kind).show(norm)
    if shown >= 100 and abs(shown - round(shown)) < 1e-6 * shown:
        return fmt(system, kind, norm, ",.0f")
    return fmt(system, kind, norm, ",.1f" if shown >= 100 else ",.4g")


def fixture_label(fx: Fixture) -> str:
    """Short text on a fixture's face in the 3D view."""
    return tr("대칭면") if fx.symmetry else tr(FIXTURE_NAMES[fx.kind])


def load_label(project: Project, ld: Load) -> str:
    """Short text beside a load's arrow in the 3D view ("" when the arrow says it all)."""
    system = system_of(project)
    if ld.kind in (LoadKind.FORCE, LoadKind.BEARING, LoadKind.REMOTE):
        return _size(system, "force", ld.vector)
    if ld.kind == LoadKind.MOMENT:
        return _size(system, "torque", ld.vector)
    if ld.kind == LoadKind.TORQUE:
        return fmt(system, "torque", ld.magnitude)
    if ld.kind == LoadKind.PRESSURE:
        return fmt(system, "stress", ld.magnitude)
    if ld.kind == LoadKind.CENTRIFUGAL:
        return fmt(system, "speed", ld.magnitude, ",.0f")
    if ld.kind == LoadKind.GRAVITY:
        g = (sum(c * c for c in ld.vector) ** 0.5) / GRAVITY
        return tr("자중") if abs(g - 1) < 1e-3 else tr("자중 {g:.3g} g", g=g)
    if ld.kind == LoadKind.FACE_TEMPERATURE:
        return fmt(system, "temperature", ld.magnitude, ".4g")
    if ld.kind == LoadKind.HEAT_FLOW:
        return fmt(system, "power", ld.magnitude)
    if ld.kind == LoadKind.CONVECTION:
        return tr("대류")
    if ld.kind == LoadKind.RADIATION:
        return tr("복사")
    return ""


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
