"""Parts may not pass through each other while being moved (step 1)."""

import numpy as np
import pytest

from kstruct.geometry.assembly import drop_distance, rotation
from kstruct.geometry.collide import body, intersects, limit, overlapping, travel, turned
from kstruct.geometry.samples import _box
from kstruct.model import Floor, Part, Project

TOL = 1e-6


def test_a_part_stops_where_it_touches_another():
    big = body(_box(0, 0, 0, 50, 50, 50))
    cube = body(_box(60, 10, 10, 20, 20, 20))  # 10 mm to the right
    assert travel(cube, [big], [-1, 0, 0], 100.0, TOL) == pytest.approx(10.0)
    assert travel(cube, [big], [1, 0, 0], 100.0, TOL) == pytest.approx(100.0)  # free
    # pushed 30 mm left and 5 mm along Y: stops at contact, the Y move goes on
    end = limit(cube, [big], np.zeros(3), [-30.0, 5.0, 0.0], TOL)
    assert end == pytest.approx([-10.0, 5.0, 0.0])


def test_a_part_in_contact_slides_along_the_other():
    big = body(_box(0, 0, 0, 50, 50, 50))
    touching = body(_box(50, 10, 10, 20, 20, 20))  # against its right face
    assert travel(touching, [big], [-1, 0, 0], 10.0, TOL) == 0.0  # pushing in: no way
    assert travel(touching, [big], [0, 1, 0], 15.0, TOL) == pytest.approx(15.0)  # along it
    resting = body(_box(10, 10, 50, 20, 20, 20))  # on its top
    assert travel(resting, [big], [0, 0, -1], 10.0, TOL) == 0.0
    assert travel(resting, [big], [1, 0, 0], 100.0, TOL) == pytest.approx(100.0)


def test_crossing_edges_and_corners_on_inner_triangle_edges_are_caught():
    bar = body(_box(0, 20, 0, 100, 10, 10))
    across = body(_box(45, -40, 12, 10, 100, 10))  # crosses above it, 2 mm up
    assert travel(across, [bar], [0, 0, -1], 50.0, TOL) == pytest.approx(2.0)
    big = body(_box(0, 0, 0, 50, 50, 50))
    small = body(_box(20, 20, 60, 10, 10, 10))  # over the middle of its top face
    assert travel(small, [big], [0, 0, -1], 50.0, TOL) == pytest.approx(10.0)


def test_parts_that_already_overlap_can_be_moved_apart():
    a = body(_box(0, 0, 0, 50, 50, 50))
    b = body(_box(45, 10, 10, 20, 20, 20))  # 5 mm into it
    assert travel(b, [a], [1, 0, 0], 20.0, TOL) == pytest.approx(20.0)


def test_overlapping_parts_are_found_touching_ones_are_not():
    project = Project(
        parts=[
            Part(0, "a", _box(0, 0, 0, 50, 50, 50)),
            Part(1, "b", _box(50, 0, 0, 20, 20, 20)),  # touching
            Part(2, "c", _box(40, 30, 0, 20, 20, 20)),  # 10 mm into a
        ]
    )
    assert overlapping(project, 1) == []
    assert overlapping(project, 2) == [0]


def test_a_turned_part_overlaps_only_once_it_reaches_another():
    # a 100 x 20 bar turning about its middle (vertical axis), a block 30 mm to its side:
    # the bar's long side reaches the block's corner at 50.5 degrees
    bar = body(_box(-50, -10, 0, 100, 20, 20))
    block = body(_box(-10, 30, 0, 20, 20, 20))
    for degrees, hit in ((0, False), (30, False), (45, False), (60, True), (90, True)):
        m = rotation([0, 0, 1], np.radians(degrees), (0, 0, 10))
        assert intersects(turned(bar, m), block, 1e-4) is hit, degrees
    # touching is not overlapping: stacked, side by side, turned on top of another
    cube = body(_box(0, 0, 0, 20, 20, 20))
    on_top = body(_box(0, 0, 20, 20, 20, 20))
    assert not intersects(on_top, cube, 1e-4)
    assert not intersects(body(_box(20, 0, 0, 20, 20, 20)), cube, 1e-4)
    m = rotation([0, 0, 1], np.radians(30), (10, 10, 30))
    assert not intersects(turned(on_top, m), cube, 1e-4)
    # tipped about a horizontal axis, its corner dips into the one below
    m = rotation([1, 0, 0], np.radians(20), (10, 10, 30))
    assert intersects(turned(on_top, m), cube, 1e-4)
    # crossed like a plus sign, no corner inside the other: the edges are seen
    assert intersects(body(_box(-50, 5, 5, 120, 10, 10)), body(_box(5, -50, 0, 10, 120, 20)), 1e-4)


def test_the_floor_and_walls_stop_a_part_like_another_part():
    cube = body(_box(0, 0, 5, 20, 20, 20))  # 5 mm above the floor, 10 mm from the wall
    planes = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([-10.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
    ]
    end = limit(cube, [], np.zeros(3), [-30.0, 7.0, -12.0], TOL, planes)
    assert end == pytest.approx([-10.0, 7.0, -5.0])  # flush on both, free along Y
    assert limit(cube, [], np.zeros(3), [30.0, 0.0, 12.0], TOL, planes) == pytest.approx(
        [30.0, 0.0, 12.0]
    )  # away from them: free
    # a part already through the floor (placed with the check off) can come out
    sunk = body(_box(0, 0, -3, 20, 20, 20))
    assert limit(sunk, [], np.zeros(3), [0.0, 0.0, 5.0], TOL, planes) == pytest.approx([0, 0, 5])


@pytest.mark.parametrize("offset", [0.0, 3.7, 12.5])
def test_long_bars_that_cross_stop_exactly_where_their_edges_meet(offset):
    """No corner of either is near the other, and points sampled along the edges miss."""
    a = _box(-500 + offset, -2.5, 150, 1000, 5, 5)
    b = _box(-2.5, -487, 0, 5, 1000, 5)
    down = np.array([0.0, 0.0, -1.0])
    assert travel(body(a), [body(b)], down, 400.0, 1e-3) == pytest.approx(145.0)
    project = Project(parts=[Part(0, "a", a), Part(1, "b", b)], floor=Floor(0.0))
    assert drop_distance(project, 0) == pytest.approx(145.0)
    for lower, overlap in ((145.0, False), (147.0, True)):
        assert intersects(body(a).moved(lower * down), body(b), 1e-3) is overlap
