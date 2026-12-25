"""Which parts an analysis error is about, so the UI can paint them red and open the step
that fixes it. Plain data in, plain data out (no Qt)."""

from __future__ import annotations

from kstruct.fem.assembly import SolverError
from kstruct.geometry.assembly import bounds
from kstruct.model import ConnectionKind, FaceRef, FixtureKind, Project

# the wizard step to open for each kind of problem (main_window.STEP_*)
FIX_FIXTURE, FIX_CONNECTION, FIX_LOAD = "fixture", "connection", "load"


def _groups(part_ids: list[int], joins: list[tuple[int, int]]) -> list[set[int]]:
    group = {pid: {pid} for pid in part_ids}
    for a, b in joins:
        if a in group and b in group and group[a] is not group[b]:
            merged = group[a] | group[b]
            for pid in merged:
                group[pid] = merged
    seen, out = set(), []
    for g in group.values():
        if id(g) not in seen:
            seen.add(id(g))
            out.append(g)
    return out


def conflicting_fixtures(project: Project) -> list[FaceRef]:
    """Faces held completely by one fixture and moved by another."""
    held = {
        (r.part_id, r.face_index)
        for f in project.fixtures
        if f.kind == FixtureKind.FIXED
        for r in f.faces
    }
    moved = {}
    for f in project.fixtures:
        if f.kind == FixtureKind.DISPLACEMENT and any(f.displacement):  # None or 0: no clash
            moved.update({(r.part_id, r.face_index): r for r in f.faces})
    return [r for key, r in moved.items() if key in held]


def _joins(project: Project, bonded_only: bool) -> list[tuple[int, int]]:
    pairs = [
        (c.faces_a[0].part_id, c.faces_b[0].part_id)
        for c in project.connections
        if c.faces_a and c.faces_b and (not bonded_only or c.kind == ConnectionKind.BONDED)
    ]
    return pairs + [(b.hole_a.part_id, b.hole_b.part_id) for b in project.bolts]


def _resting(project: Project) -> list[tuple[int, bool]]:
    """(part, attached) for the parts that touch the floor or a wall."""
    planes = [(w.axis, w.position, w.side, w.attached) for w in project.walls]
    if project.floor is not None:
        planes.append((2, project.floor.height, 1, False))
    if not planes or not project.parts:
        return []
    boxes = [bounds([p.shape]) for p in project.parts]
    tol = 1e-4 * max(1.0, *(float((hi - lo).max()) for lo, hi in boxes))
    return [
        (part.id, attached)
        for axis, level, side, attached in planes
        for part, (lo, hi) in zip(project.parts, boxes, strict=True)
        if abs((lo if side >= 0 else hi)[axis] - level) <= tol
    ]


def unheld_parts(project: Project, bonded_only: bool = False) -> list[int]:
    """Parts that no fixture, floor or wall reaches through the connections (bonded_only:
    no fixture or attached wall through bonded connections and bolts only, i.e. the parts
    that only contact keeps in place)."""
    held = {ref.part_id for fx in project.fixtures for ref in fx.faces}
    held |= {pid for pid, attached in _resting(project) if attached or not bonded_only}
    ids = [p.id for p in project.parts]
    out: set[int] = set()
    for group in _groups(ids, _joins(project, bonded_only)):
        if not group & held:
            out |= group
    return sorted(out)


def problem_parts(project: Project, error: Exception) -> tuple[list[int], str | None]:
    """(parts to show, the step that fixes it) for an analysis error; ([], None) when the
    error is not about particular parts. `project` is the analysed (active) project."""
    if not isinstance(error, SolverError):
        return [], None
    if error.parts:
        return sorted(error.parts), FIX_LOAD  # thermal: no temperature reference
    reason = str(error)
    if reason == "unstable":
        return unheld_parts(project), FIX_FIXTURE
    if reason == "contact unstable":
        return unheld_parts(project, bonded_only=True), FIX_FIXTURE
    if reason == "bolt without contact":
        joined = {
            frozenset((c.faces_a[0].part_id, c.faces_b[0].part_id))
            for c in project.connections
            if c.faces_a and c.faces_b
        }
        parts: set[int] = set()
        for b in project.bolts:
            pair = frozenset((b.hole_a.part_id, b.hole_b.part_id))
            if b.preload and pair not in joined:
                parts |= pair
        return sorted(parts), FIX_CONNECTION
    return [], None
