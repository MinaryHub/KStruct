"""Real things off the shelf (geometry/catalog.py) and putting them on top of each other
(geometry/landing.py)."""

import numpy as np
import pytest

from kstruct import standards
from kstruct.geometry import catalog
from kstruct.geometry.assembly import bounds, move_part, reconnect, translation, volume
from kstruct.geometry.collide import body, intersects
from kstruct.geometry.landing import (
    is_board,
    land,
    level_top,
    place_next_to,
    place_on,
    put_on_legs,
    resting_on,
    sight,
)
from kstruct.geometry.primitives import PrimitiveError
from kstruct.geometry.samples import _box, l_bracket
from kstruct.model import Floor, Part, Project


def _section_area(section, d):
    if section == "tube":
        b, h, t = d
        return b * h - (b - 2 * t) * (h - 2 * t)
    if section in ("bar", "flat"):
        return d[0] * d[1]
    if section == "round":
        return np.pi / 4 * d[0] ** 2
    if section == "pipe":
        return np.pi / 4 * (d[0] ** 2 - (d[0] - 2 * d[1]) ** 2)
    if section == "angle":
        b, h, t = d
        return t * (b + h - t)
    if section == "channel":
        h, b, tw, tf = d
        return 2 * b * tf + (h - 2 * tf) * tw
    if section == "lipped":
        h, b, c, t = d
        return t * (h + 2 * (b - 2 * t) + 2 * c)
    if section == "h":
        h, b, tw, tf = d
        return 2 * b * tf + (h - 2 * tf) * tw
    raise AssertionError(section)


@pytest.mark.parametrize("item", catalog.stock().values(), ids=lambda s: s.id)
def test_stock_has_the_right_section_and_stands_on_the_ground(item):
    materials = standards.materials()
    assert item.material in materials
    assert 0 <= item.default < len(item.sizes)
    for name, dims in item.sizes:
        for direction in catalog.DIRECTIONS:
            shape = catalog.make_stock(item, dims, 700.0, direction, 400.0, 300.0)
            lo, hi = bounds([shape])
            size = hi - lo
            assert lo[2] == pytest.approx(0.0, abs=1e-6), name
            assert 0.5 * (lo + hi)[:2] == pytest.approx([0.0, 0.0], abs=1e-6), name
            if item.flat:
                assert volume(shape) == pytest.approx(400 * 300 * dims[0], rel=1e-9)
                assert sorted(size) == pytest.approx(sorted([400.0, 300.0, dims[0]]), abs=1e-6)
            else:
                assert volume(shape) == pytest.approx(
                    700 * _section_area(item.section, dims), rel=1e-6
                ), name
                assert size["xyz".index(direction)] == pytest.approx(700.0, abs=1e-6)


def test_stock_sizes_that_make_nothing_are_refused():
    tube = catalog.stock()["square_tube"]
    with pytest.raises(PrimitiveError):
        catalog.make_stock(tube, (20.0, 20.0, 12.0), 500.0)  # walls thicker than the tube
    with pytest.raises(PrimitiveError):
        catalog.make_stock(tube, tube.sizes[0][1], 0.0)


@pytest.mark.parametrize("item", catalog.things().values(), ids=lambda s: s.id)
def test_things_are_solid_and_have_a_believable_density(item):
    shape = catalog.make_thing(item)
    lo, hi = bounds([shape])
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert 0.5 * (lo + hi)[:2] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert item.group in dict(catalog.groups())
    density = item.mass / (volume(shape) * 1e-9)  # kg/m³ of what is drawn
    assert 5 < density < 8000, density
    assert (hi - lo).max() < 2500


def _part(project, shape, at=(0.0, 0.0, 0.0), **kwargs):
    part = Part(len(project.parts), f"p{len(project.parts)}", shape, "s235", **kwargs)
    move_part(part, translation(at))
    project.parts.append(part)
    return part


def _free(project, part):
    here = body(part.shape)
    return not any(intersects(here, body(p.shape), 1e-3) for p in project.parts if p is not part)


def test_things_are_put_on_top_side_by_side_and_turned_when_they_only_fit_that_way():
    project = Project(floor=Floor(0.0))
    table = _part(project, _box(0, 0, 0, 100, 300, 20), at=(50.0, 40.0, 100.0))
    first = Part(1, "a", _box(0, 0, 0, 80, 60, 30))
    assert place_on(project, first, table)
    lo, hi = bounds([first.shape])
    assert lo[2] == pytest.approx(120.0)
    assert 0.5 * (lo + hi)[:2] == pytest.approx([100.0, 190.0], abs=1e-6)  # in the middle
    project.parts.append(first)
    second = Part(2, "b", _box(0, 0, 0, 80, 60, 30))
    assert place_on(project, second, table)
    project.parts.append(second)
    assert bounds([second.shape])[0][2] == pytest.approx(120.0)
    assert _free(project, second)
    # 160 long: only along the table, so it turns
    long_box = Part(3, "c", _box(0, 0, 0, 160, 50, 10))
    bare = Project(parts=[table])
    assert place_on(bare, long_box, table)
    size = np.subtract(*bounds([long_box.shape])[::-1])
    assert size[:2] == pytest.approx([50.0, 160.0], abs=1e-6)
    # what is larger either way stands over the edges, in balance
    big = Part(4, "d", _box(0, 0, 0, 400, 400, 10))
    assert place_on(bare, big, table)
    lo, hi = bounds([big.shape])
    assert 0.5 * (lo + hi)[:2] == pytest.approx([100.0, 190.0], abs=1e-6)
    # nowhere to put it: no level face, or the only place is taken
    pipe = catalog.make_stock(catalog.stock()["round_bar"], (30.0,), 300.0, "x")
    small = Part(5, "e", _box(0, 0, 0, 20, 20, 10))
    before = small.placement
    assert not place_on(bare, small, Part(6, "pipe", pipe))
    taken = Project(parts=[table, big])
    assert not place_on(taken, small, table)
    assert small.placement == before


def test_landing_under_the_cursor_goes_on_top_of_what_stands_there():
    table = body(_box(0, 0, 0, 200, 200, 20))
    crate = body(_box(80, 80, 20, 40, 40, 50))
    down = np.array([0.0, 0.0, -1.0])
    point, normal, which = sight((30.0, 30.0, 500.0), down, [table, crate])
    assert which == 0 and point == pytest.approx([30.0, 30.0, 20.0])
    assert normal == pytest.approx([0.0, 0.0, 1.0])
    assert sight((100.0, 100.0, 500.0), down, [table, crate])[2] == 1
    assert sight((500.0, 0.0, 500.0), down, [table, crate]) is None
    box = body(_box(0, 0, 0, 40, 40, 10))
    base = (20.0, 20.0, 0.0)
    assert land(box, [table, crate], base, (30.0, 30.0, 20.0), 1e-3) == pytest.approx(
        [10.0, 10.0, 20.0]
    )
    # half in the crate: on top of it instead
    up = land(box, [table, crate], base, (70.0, 100.0, 20.0), 1e-3)
    assert up == pytest.approx([50.0, 80.0, 70.0], abs=1e-2)


def test_the_plate_of_a_bracket_is_its_top_and_a_copy_goes_beside_it():
    height, lo, hi = level_top(l_bracket())
    assert height == pytest.approx(8.0)  # the plate, not the edge of the upright
    project = Project(floor=Floor(0.0))
    one = _part(project, _box(0, 0, 0, 50, 20, 20))
    copies = []
    for _ in range(3):
        copy = Part(len(project.parts), "copy", _box(0, 0, 0, 50, 20, 20))
        assert place_next_to(project, copy, one)
        project.parts.append(copy)
        copies.append(copy)
        assert _free(project, copy)
        assert bounds([copy.shape])[0][2] == pytest.approx(0.0)


def test_legs_go_under_the_corners_and_lift_what_is_on_the_board():
    project = Project(floor=Floor(0.0))
    board = _part(project, _box(0, 0, 0, 400, 300, 18))
    crate = _part(project, _box(150, 100, 18, 100, 100, 80), weight_only=True, mass=5.0)
    lid = _part(project, _box(150, 100, 98, 100, 100, 10), weight_only=True, mass=1.0)
    other = _part(project, _box(600, 0, 0, 100, 100, 50))
    assert is_board(board) and not is_board(other) and not is_board(crate)
    assert not is_board(Part(9, "bracket", l_bracket()))
    project.connections = reconnect(project)
    assert resting_on(project, board.id) == {crate.id, lid.id}
    legs = [Part(10 + i, "leg", _box(0, 0, 0, 40, 40, 300)) for i in range(4)]
    assert put_on_legs(project, board, legs)
    assert bounds([board.shape])[0][2] == pytest.approx(300.0)
    assert bounds([crate.shape])[0][2] == pytest.approx(318.0)
    assert bounds([lid.shape])[0][2] == pytest.approx(398.0)
    assert bounds([other.shape])[0][2] == pytest.approx(0.0)
    corners = {tuple(np.round(bounds([leg.shape])[0], 6)) for leg in legs}
    assert corners == {(0, 0, 0), (360, 0, 0), (0, 260, 0), (360, 260, 0)}
    project.parts += legs
    project.connections = reconnect(project)
    held = [
        c for c in project.connections if c.faces_a[0].part_id >= 10 or c.faces_b[0].part_id >= 10
    ]
    assert len(held) == 4  # every leg touches the board
    thick = [Part(20 + i, "leg", _box(0, 0, 0, 220, 40, 300)) for i in range(4)]
    assert not put_on_legs(project, board, thick)
