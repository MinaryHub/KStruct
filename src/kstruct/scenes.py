"""Ready-made scenes of real things (geometry/catalog.py): a structure of standard stock
standing on the floor with people and goods on it, ready to simulate."""

from __future__ import annotations

from kstruct.geometry import catalog
from kstruct.geometry.assembly import move_part, reconnect, translation
from kstruct.i18n import tr, tr_data
from kstruct.model import GRAVITY, Floor, Load, LoadKind, Part, Project


def _thing(project: Project, item_id: str, at) -> Part:
    item = catalog.things()[item_id]
    name = tr_data(item.name).split(" (")[0]
    return _put(
        project, Part(0, name, catalog.make_thing(item), mass=item.mass, weight_only=True), at
    )


def _put(project: Project, part: Part, at) -> Part:
    part.id = len(project.parts)
    move_part(part, translation(at))
    project.parts.append(part)
    return part


def bench() -> Project:
    """A work bench: four wooden legs, a plywood top, a person standing on it and a box
    beside them. Will it hold?"""
    project = Project()
    timber, board = catalog.stock()["wood_bar"], catalog.stock()["wood_board"]
    dims = dict(timber.sizes)["60×60"]
    height, width, depth, thick = 700.0, 1200.0, 600.0, 24.0
    x, y = width / 2 - dims[0] / 2, depth / 2 - dims[1] / 2
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        leg = catalog.make_stock(timber, dims, height, "z")
        _put(project, Part(0, tr("다리 {n}", n=i + 1), leg, timber.material), (sx * x, sy * y, 0.0))
    top = catalog.make_stock(board, (thick,), width=width, depth=depth)
    _put(project, Part(0, tr("상판"), top, board.material), (0.0, 0.0, height))
    _thing(project, "person", (-150.0, 0.0, height + thick))
    _thing(project, "carton", (350.0, 0.0, height + thick))
    project.connections = reconnect(project)
    project.floor = Floor(0.0)
    project.loads = [Load(LoadKind.GRAVITY, vector=(0.0, 0.0, -GRAVITY))]
    return project
