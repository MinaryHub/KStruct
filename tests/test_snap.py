"""Snapping a dragged part: flush faces, the floor and walls, coaxial holes, flush sides."""

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.gp import gp_Dir

from kstruct.geometry.samples import _box, _hole
from kstruct.geometry.snap import AXIS, FACE, FLUSH, SUPPORT, features, snap


def _plate_with_hole(z0: float):
    plate = _box(0, 0, z0, 80, 60, 5)
    return BRepAlgoAPI_Cut(plate, _hole(40, 30, z0 - 1, gp_Dir(0, 0, 1), 5.5, 7)).Shape()


def test_a_face_snaps_flush_onto_the_face_it_nears():
    big = features(_box(0, 0, 0, 50, 50, 50))
    cube = features(_box(52, 10, 10, 20, 20, 20))  # 2 mm right of the big box
    delta, snaps = snap(cube, [big], [], [0.0, 0.0, 0.0], tol=5.0)
    assert delta == pytest.approx([-2.0, 0.0, 0.0], abs=1e-9)
    assert snaps[0].kind == FACE
    # beyond the snap distance nothing happens
    delta, snaps = snap(cube, [big], [], [0.0, 0.0, 0.0], tol=1.0)
    assert delta == pytest.approx([0.0, 0.0, 0.0]) and not snaps
    # the faces must face each other with some overlap: far to the side, no face snap
    aside = features(_box(52, 80, 10, 20, 20, 20))
    _, snaps = snap(aside, [big], [], [0.0, 0.0, 0.0], tol=5.0)
    assert FACE not in [s.kind for s in snaps]


def test_the_drag_is_kept_along_the_free_directions():
    big = features(_box(0, 0, 0, 50, 50, 50))
    cube = features(_box(60, 10, 10, 20, 20, 20))
    # dragged 7 mm left and 3 mm along Y: the X move snaps to touch, the Y move stays
    delta, _ = snap(cube, [big], [], [-7.0, 3.0, 0.0], tol=5.0)
    assert delta[0] == pytest.approx(-10.0, abs=1e-9)
    assert delta[1] == pytest.approx(3.0, abs=1e-9)


def test_the_floor_and_a_wall_catch_a_part():
    cube = features(_box(3, 0, 4, 20, 20, 20))  # 4 mm above the floor, 3 mm off the wall
    floor = (np.zeros(3), np.array([0.0, 0.0, 1.0]))
    wall = (np.zeros(3), np.array([1.0, 0.0, 0.0]))  # x = 0 facing +X
    delta, snaps = snap(cube, [], [floor, wall], [0.0, 0.0, 0.0], tol=5.0)
    assert delta == pytest.approx([-3.0, 0.0, -4.0], abs=1e-9)
    assert [s.kind for s in snaps] == [SUPPORT, SUPPORT]


def test_holes_line_up_while_the_plate_rests_on_the_other():
    lower = features(_plate_with_hole(0.0))
    upper = features(_plate_with_hole(5.0))
    # the upper plate dragged 1.5 mm in X and 0.8 mm in Y off the lower one, resting on it
    delta, snaps = snap(upper, [lower], [], [1.5, -0.8, 0.0], tol=2.0)
    assert delta == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    kinds = [s.kind for s in snaps]
    assert AXIS in kinds and FACE in kinds


def test_sides_line_up_with_a_neighbour():
    left = features(_box(0, 0, 0, 50, 50, 20))
    right = features(_box(50, 2, 0, 30, 30, 20))  # touching, its front 2 mm behind
    delta, snaps = snap(right, [left], [], [0.0, 0.0, 0.0], tol=3.0)
    assert delta[1] == pytest.approx(-2.0, abs=1e-9)  # fronts in line
    assert FLUSH in [s.kind for s in snaps]


def test_any_shape_snaps_onto_the_floor_and_a_wall():
    """Not only flat faces: a round bar lying on its side and a turned block settle on the
    floor and against a wall by their lowest / outermost point."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Pnt
    from OCP.TopLoc import TopLoc_Location

    from kstruct.geometry.assembly import _trsf, rotation

    planes = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),  # floor z = 0
        (np.array([-50.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),  # wall x = -50
    ]
    # a bar along Y, radius 10, its axis at z = 13: 3 mm above the floor
    bar = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 13), gp_Dir(0, 1, 0)), 10.0, 80.0).Shape()
    delta, snaps = snap(features(bar), [], planes, [0.0, 0.0, 0.0], tol=5.0)
    assert delta == pytest.approx([0.0, 0.0, -3.0], abs=1e-6)
    assert [s.kind for s in snaps] == [SUPPORT]
    # a cube turned 30 degrees about Z, its corner 2 mm off the wall, 1 mm above the floor
    m = rotation([0, 0, 1], np.radians(30.0), (0, 0, 0))
    cube = _box(-10, -10, 1, 20, 20, 20).Moved(
        TopLoc_Location(_trsf(tuple(float(v) for v in m[:3, :].ravel())))
    )
    f = features(cube)
    shift = -50.0 + 2.0 - f.box[0][0]
    f = features(cube.Moved(TopLoc_Location(_trsf((1, 0, 0, shift, 0, 1, 0, 0, 0, 0, 1, 0)))))
    delta, snaps = snap(f, [], planes, [0.0, 0.0, 0.0], tol=5.0)
    assert delta == pytest.approx([-2.0, 0.0, -1.0], abs=1e-6)
