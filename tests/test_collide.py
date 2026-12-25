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


@pytest.fixture(scope="module")
def pin_and_plate():
    """A pin and a plate with a hole of exactly the pin's size."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    def cylinder(z, length, reference):
        axes = gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1), gp_Dir(*reference))
        return BRepPrimAPI_MakeCylinder(axes, 10.0, length).Shape()

    # (the seam of the pin is elsewhere: its polygon is turned against the hole's)
    hole = cylinder(-1, 22, (1, 0, 0))
    plate = BRepAlgoAPI_Cut(_box(-50, -50, 0, 100, 100, 20), hole).Shape()
    return body(cylinder(30, 40, (1.0, 0.3, 0.0))), body(plate)


def test_a_pin_goes_into_a_hole_of_its_own_size(pin_and_plate):
    pin, plate = pin_and_plate
    down, tol = np.array([0.0, 0.0, -1.0]), 1e-4
    assert travel(pin, [plate], down, 100.0, tol) == pytest.approx(100.0)
    assert travel(plate, [pin], -down, 100.0, tol) == pytest.approx(100.0)
    # off the hole's axis it stands on the plate, and inside the hole it does not go sideways
    aside = pin.moved(np.array([0.5, 0.0, 0.0]))
    assert travel(aside, [plate], down, 100.0, tol) == pytest.approx(10.0, abs=1e-6)
    inside = pin.moved(35.0 * down)
    assert travel(inside, [plate], [1.0, 0.0, 0.0], 100.0, tol) < 0.1


def test_a_pin_in_its_hole_can_be_turned_about_its_axis_only(pin_and_plate):
    pin, plate = pin_and_plate
    inside = pin.moved(np.array([0.0, 0.0, -35.0]))
    # (the last one turns its polygon exactly onto the hole's)
    for degrees in (*range(0, 95, 5), -np.degrees(np.arctan(0.3))):
        about = turned(inside, rotation((0, 0, 1), np.radians(degrees)))
        assert not intersects(about, plate, 1e-4), degrees
    assert intersects(turned(inside, rotation((1, 0, 0), np.radians(5))), plate, 1e-4)
    assert intersects(inside.moved(np.array([0.5, 0.0, 0.0])), plate, 1e-4)


def test_a_square_peg_in_its_hole_only_touches():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

    plate = body(
        BRepAlgoAPI_Cut(_box(-50, -50, 0, 100, 100, 20), _box(0, 0, -1, 20, 20, 22)).Shape()
    )
    peg = body(_box(0, 0, -5, 20, 20, 40))
    assert not intersects(peg, plate, 1e-4)
    assert intersects(turned(peg, rotation((0, 0, 1), np.radians(3), (10, 10, 0))), plate, 1e-4)
    assert travel(peg, [plate], [0.0, 0.0, 1.0], 100.0, 1e-4) == pytest.approx(100.0)


def test_equal_parts_in_the_same_place_overlap(pin_and_plate):
    for b in (*pin_and_plate, body(_box(0, 0, 0, 20, 20, 20))):
        assert intersects(b, b, 1e-4)
        beside = b.moved(np.array([b.hi[0] - b.lo[0], 0.0, 0.0]))
        assert not intersects(b, beside, 1e-4)


def test_a_round_bar_lying_on_a_block_rolls_off_its_edge():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    axes = gp_Ax2(gp_Pnt(-20, 0, 30), gp_Dir(1, 0, 0))
    bar = body(BRepPrimAPI_MakeCylinder(axes, 10.0, 40.0).Shape())
    block = body(_box(-10, -10, 0, 20, 20, 20))
    for side in (-1.0, 1.0):  # it comes over one edge and leaves over the other
        coming = bar.moved(np.array([0.0, -20.0 * side, 0.0]))
        assert travel(coming, [block], [0.0, side, 0.0], 100.0, 1e-4) == pytest.approx(100.0)
    assert travel(bar, [block], [0.0, 0.0, -1.0], 100.0, 1e-4) == pytest.approx(0.0, abs=1e-6)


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


@pytest.mark.parametrize(
    ("moving", "still", "gap"),
    [
        ((0, 0, 30, 50, 50, 20), (0, 0, 0, 50, 50, 20), 10.0),  # the same outline
        ((0, 0, 30, 6, 1, 5), (4, 0, 0, 6, 1, 5), 25.0),  # two sides flush, half over it
        ((-10, 0, 30, 40, 5, 5), (0, 0, 0, 20, 5, 5), 25.0),  # a bar across, as deep
        ((0, 0, 30, 6, 6, 5), (6, 0, 0, 6, 6, 5), np.inf),  # alongside, side by side
        ((0, 0, 30, 6, 6, 5), (6, 6, 0, 6, 6, 5), np.inf),  # corner to corner
    ],
)
def test_parts_with_flush_sides_do_not_pass_through_each_other(moving, still, gap):
    a, b = body(_box(*moving)), body(_box(*still))
    assert travel(a, [b], [0, 0, -1], 200.0, TOL) == pytest.approx(min(gap, 200.0))
    assert travel(b, [a], [0, 0, 1], 200.0, TOL) == pytest.approx(min(gap, 200.0))


def test_travel_of_random_boxes_is_exact():
    """Corners on a coarse grid: flush sides, common corners and overlaps all occur."""
    rng = np.random.default_rng(1)
    for _ in range(60):
        lo, hi = (np.sort(rng.integers(0, 6, (2, 2, 3)), axis=1)[:, k] for k in range(2))
        hi = np.maximum(hi, lo + 1)
        a, b = (
            body(_box(*map(float, low), *map(float, high - low)))
            for low, high in zip(lo, hi, strict=True)
        )
        for axis in range(3):
            for sign in (1, -1):
                over = all(
                    lo[0][k] < hi[1][k] and lo[1][k] < hi[0][k] for k in range(3) if k != axis
                )
                gap = lo[1][axis] - hi[0][axis] if sign > 0 else lo[0][axis] - hi[1][axis]
                expected = float(gap) if over and gap >= 0 else 20.0
                u = np.eye(3)[axis] * sign
                assert travel(a, [b], u, 20.0, TOL) == pytest.approx(expected, abs=1e-6)
