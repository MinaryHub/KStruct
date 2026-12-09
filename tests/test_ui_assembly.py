"""Step 1 as an assembly bench: add a part from another file, mate and drop it, undo,
the floor, and a strength analysis of parts that only rest on the floor."""

import numpy as np
import pytest

from kstruct.geometry.assembly import bounds, translation
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box, write_step
from kstruct.model import GRAVITY, IDENTITY_PLACEMENT, LoadKind


def _window(qtbot):
    from kstruct.ui.main_window import MainWindow

    window = MainWindow()
    window.ask_before_close = False
    window.warn = lambda text, *a, **k: pytest.fail(text)
    qtbot.addWidget(window)
    window.show()
    return window


def _mouse(viewer, start, end, shift=False):
    """Press at the screen position of world point `start`, move to `end`'s, release:
    through the interactor, so the observers run in their real order."""
    ren = viewer.plotter.renderer
    viewer.plotter.render()

    def display(point):
        ren.SetWorldPoint(*point, 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        return int(round(x)), int(round(y))

    it = viewer.plotter.iren.interactor
    a, b = display(start), display(end)
    steps = [("LeftButtonPressEvent", a)]
    if a != b:
        steps += [("MouseMoveEvent", ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2))]
        steps += [("MouseMoveEvent", b)]
    steps += [("LeftButtonReleaseEvent", b)]
    for event, (x, y) in steps:
        it.SetEventInformation(x, y, 0, int(shift))
        it.InvokeEvent(event)


def _open_own(window, tmp_path, name):
    """Open a sample's shape as the user's own STEP file (a sample opens without a floor)."""
    from kstruct.ui.main_window import SAMPLES

    window.load(write_step(SAMPLES[name](), tmp_path / f"{name}.step"))


def test_a_new_model_stands_on_a_floor(qtbot, tmp_path):
    window = _window(qtbot)
    window.open_sample("bracket")
    assert window.project.floor is None  # a sample keeps its own scenario: no floor
    _open_own(window, tmp_path, "bracket")
    project = window.project
    assert project.floor is not None
    assert project.floor.height == pytest.approx(0.0, abs=1e-9)
    panel = window.panels[0]
    assert panel.floor_on.isChecked()
    assert any("바닥" in text for _, text in window.readiness())
    panel.floor_on.setChecked(False)
    assert project.floor is None
    window.undo()
    assert window.project.floor is not None
    assert window.panels[0].floor_on.isChecked()


def test_add_mate_drop_and_undo(qtbot, tmp_path):
    window = _window(qtbot)
    _open_own(window, tmp_path, "two_plates")
    assert len(window.project.parts) == 2
    block_file = write_step(_box(0, 0, 0, 20, 20, 10), tmp_path / "block.step")
    (new_id,) = window.add_parts_from(block_file)
    project = window.project
    block = project.part(new_id)
    assert block.placement != IDENTITY_PLACEMENT  # placed beside the plates
    lo, _ = bounds([block.shape])
    others_hi = bounds([p.shape for p in project.parts if p.id != new_id])[1]
    assert lo[0] > others_hi[0]  # to the right of them
    assert lo[2] == pytest.approx(project.floor.height, abs=1e-9)  # on the floor
    assert new_id in window.viewer._actors

    # drag the block (lifted onto the plates' height) over the upper plate's middle with
    # the mouse: the camera stays put, the part follows the pointer across the floor
    panel = window.panels[0]
    window._go(0)
    window.move_part(new_id, translation([0.0, 0.0, 10.0]))
    lo, hi = bounds([window.project.part(new_id).shape])
    viewer = window.viewer
    camera = viewer.plotter.camera_position
    # on its top face near a corner (the middle is under the gizmo once it is chosen)
    start = np.array([lo[0] + 3.0, lo[1] + 3.0, hi[2]])
    _mouse(viewer, start, start)  # a click picks the whole part
    assert viewer.selected_parts == [new_id]
    assert panel.parts.currentRow() == 2
    centre = 0.5 * (lo + hi)
    _mouse(viewer, start, start + [50.0 - centre[0], 20.0 - centre[1], 0.0])
    assert viewer.plotter.camera_position == camera
    lo, hi = bounds([window.project.part(new_id).shape])
    assert lo[2] == pytest.approx(10.0, abs=1e-6)  # still resting on the plate's top
    tol = 2 * viewer.world_per_pixel([50.0, 20.0, 20.0])
    np.testing.assert_allclose(0.5 * (lo + hi)[:2], [50, 20], atol=tol)
    # the touching faces are found again: plate/plate and plate/block
    assert len(window.project.connections) == 2

    # lift it and drop it again
    window.move_part(new_id, np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 25], [0, 0, 0, 1.0]]))
    assert bounds([window.project.part(new_id).shape])[0][2] == pytest.approx(35.0, abs=1e-6)
    window.viewer.set_selection([])
    panel.parts.setCurrentRow(2)
    panel._drop()
    assert bounds([window.project.part(new_id).shape])[0][2] == pytest.approx(10.0, abs=1e-6)

    # undo goes back through the moves, then removes the added part; redo brings it back
    window.undo()
    assert bounds([window.project.part(new_id).shape])[0][2] == pytest.approx(35.0, abs=1e-6)
    shape_actor = window.viewer._shapes[new_id]
    assert shape_actor.IsEqual(window.project.part(new_id).shape)  # redrawn where it is
    while window._history:
        window.undo()
    assert [p.id for p in window.project.parts] == [0, 1]
    assert new_id not in window.viewer._actors
    window.redo()
    assert new_id in [p.id for p in window.project.parts]
    assert new_id in window.viewer._actors


def test_parts_resting_on_the_floor_need_no_fixture(qtbot, tmp_path):
    """A block resting on a plate (a gravity contact), the plate on the floor, loaded by
    their weight only: no fixture at all, and the floor carries the weight."""
    from kstruct.model import ConnectionKind

    window = _window(qtbot)
    _open_own(window, tmp_path, "two_plates")
    project = window.project
    for part in project.parts:
        part.material_id = "s235"
    panel = window.panels[0]
    panel.refresh()
    panel.conn_kind.setCurrentIndex(panel.conn_kind.findData(ConnectionKind.CONTACT))
    panel._kind_chosen()  # resting: friction + the weight in every load case
    assert [ld.kind for ld in project.loads] == [LoadKind.GRAVITY]
    assert not project.fixtures
    project.mesh_quality = "coarse"
    window._project_changed()
    assert all(ok for ok, _ in window.readiness()), window.readiness()
    window.solve()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    density = 7.85e-9
    weight = density * 9810.0 * (100 * 40 * 5 + 60 * 40 * 5)  # lower + upper plate
    assert window.result.floor_reaction[2] == pytest.approx(weight, rel=2e-3)
    notes = " ".join(window.summary.notes)
    assert "바닥이 부품을 받치는 힘" in notes


def test_basic_shapes_weigh_what_they_are_given(qtbot):
    """A box put in from scratch starts an assembly on a floor, loaded by its weight; with
    its mass entered by hand the floor carries exactly that weight."""
    window = _window(qtbot)
    pid = window.add_primitive(
        "box", {"width": 100.0, "depth": 100.0, "height": 50.0}, "s235", mass=20.0
    )
    project = window.project
    assert pid == 0 and project.floor is not None
    assert [ld.kind for ld in project.loads] == [LoadKind.GRAVITY]
    second = window.add_primitive("cylinder", {"diameter": 40.0, "height": 60.0}, "s235", 5.0)
    assert second == 1
    lo, _ = bounds([project.part(second).shape])
    assert lo[2] == pytest.approx(project.floor.height, abs=1e-9)  # beside, on the floor
    project.mesh_quality = "coarse"
    window._project_changed()
    assert all(ok for ok, _ in window.readiness()), window.readiness()
    window.solve()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    weight = 25.0 * 1e-3 * GRAVITY  # kg -> t, N
    assert window.result.floor_reaction[2] == pytest.approx(weight, rel=2e-3)


def test_a_shelf_attached_to_a_wall(qtbot):
    """A 200 x 50 x 20 board sticking out of a wall it is attached to, no floor: the wall
    takes its weight."""
    window = _window(qtbot)
    window.add_primitive("box", {"width": 200.0, "depth": 50.0, "height": 20.0}, "s235")
    window.project.mesh_quality = "coarse"
    window._project_changed()
    panel = window.panels[0]
    panel.floor_on.setChecked(False)
    assert window.project.floor is None
    panel.wall_side.setCurrentIndex(0)  # left: the wall at the board's lowest X
    panel._add_wall()
    (wall,) = window.project.walls
    assert wall.axis == 0 and wall.side == 1 and wall.position == pytest.approx(-100.0)
    panel.wall_mode.setCurrentIndex(panel.wall_mode.findData(True))
    panel._wall_edited()
    assert window.project.walls[0].attached
    assert window._step_done(2)  # the wall holds it: no fixture needed
    window.solve()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    density = window.result.materials[0].density
    weight = density * GRAVITY * 200 * 50 * 20
    assert window.result.wall_reactions[0][2] == pytest.approx(weight, rel=1e-6)
    window.undo()  # the wall becomes leaning again
    assert not window.project.walls[0].attached


def test_the_gizmo_moves_along_one_axis_and_parts_do_not_overlap(qtbot):
    from kstruct.ui.viewer import GIZMO_PX

    window = _window(qtbot)
    window.resize(1280, 720)
    first = window.add_primitive("box", {"width": 100.0, "depth": 100.0, "height": 50.0}, "s235")
    second = window.add_primitive("box", {"width": 40.0, "depth": 40.0, "height": 40.0}, "s235")
    project, viewer = window.project, window.viewer
    a_hi = bounds([project.part(first).shape])[1]
    b_lo, b_hi = bounds([project.part(second).shape])
    assert b_lo[0] > a_hi[0]  # placed beside it, apart
    viewer.select_parts([second])
    assert viewer.gizmo_visible
    viewer.plotter.render()
    camera = viewer.plotter.camera_position
    centre = viewer._gizmo_centre.copy()
    size = GIZMO_PX * viewer.world_per_pixel(centre)
    grab = centre + [0.7 * size, 0.0, 0.0]  # on the X arrow
    # drag the arrow well past the big box: the small one stops against it
    _mouse(viewer, grab, grab - [b_lo[0] - a_hi[0] + 60.0, 0.0, 0.0])
    assert viewer.plotter.camera_position == camera
    lo, hi = bounds([project.part(second).shape])
    assert lo[0] == pytest.approx(a_hi[0], abs=1e-3)  # flush, not inside
    np.testing.assert_allclose(lo[1:], b_lo[1:], atol=1e-9)  # only along X
    assert viewer.gizmo_visible  # still on the part, where it is now
    np.testing.assert_allclose(viewer._gizmo_centre, 0.5 * (lo + hi), atol=1e-9)


def _ring_point(viewer, axis, centre, radius):
    """A point on the gizmo's turn ring about `axis` that the picker gives as that ring."""
    ren = viewer.plotter.renderer
    u, v = [np.eye(3)[k] for k in range(3) if k != axis]
    for phi in np.radians(np.arange(200.0, 560.0, 10.0)):
        point = centre + radius * (np.cos(phi) * u + np.sin(phi) * v)
        ren.SetWorldPoint(*point, 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        if viewer._pick_gizmo(int(round(x)), int(round(y))) == ("turn", axis):
            return point, phi, u, v
    raise AssertionError("no pickable point on the ring")


def test_the_gizmo_rings_turn_a_part_and_stop_before_another(qtbot):
    from kstruct.geometry.collide import overlapping
    from kstruct.ui.viewer import GIZMO_PX, RING_RADIUS

    window = _window(qtbot)
    window.resize(1280, 720)
    bar = window.add_primitive("box", {"width": 120.0, "depth": 20.0, "height": 20.0}, "s235")
    project, viewer = window.project, window.viewer
    viewer.select_parts([bar])
    viewer.plotter.render()
    centre = viewer._gizmo_centre.copy()
    radius = RING_RADIUS * GIZMO_PX * viewer.world_per_pixel(centre)
    start, phi, u, v = _ring_point(viewer, 2, centre, radius)
    end = centre + radius * (np.cos(phi + np.pi / 2) * u + np.sin(phi + np.pi / 2) * v)
    _mouse(viewer, start, end)  # a quarter turn about Z (snapping: exactly 90°)
    lo, hi = bounds([project.part(bar).shape])
    np.testing.assert_allclose(hi - lo, [20.0, 120.0, 20.0], atol=1e-6)
    np.testing.assert_allclose(0.5 * (lo + hi), centre, atol=1e-6)  # about its centre
    assert viewer.gizmo_visible and viewer.selected_parts == [bar]
    window.undo()
    project = window.project  # undo rebuilds the project from its document
    lo, hi = bounds([project.part(bar).shape])
    np.testing.assert_allclose(hi - lo, [120.0, 20.0, 20.0], atol=1e-6)

    # a block beside the bar's middle: turning the bar sweeps into it and stops short
    block = window.add_primitive("box", {"width": 20.0, "depth": 20.0, "height": 20.0}, "s235")
    blo, bhi = bounds([project.part(block).shape])
    window.move_part(
        block,
        translation(
            [centre[0] - 0.5 * (blo[0] + bhi[0]), centre[1] + 40.0 - 0.5 * (blo[1] + bhi[1]), 0.0]
        ),
    )
    viewer.select_parts([bar])
    viewer.plotter.render()
    start, phi, u, v = _ring_point(viewer, 2, centre, radius)
    turn = np.pi / 2  # toward the block from whichever side: +90° then -90°
    for sign in (1.0, -1.0):
        end = centre + radius * (np.cos(phi + sign * turn) * u + np.sin(phi + sign * turn) * v)
        _mouse(viewer, start, end)
        assert not overlapping(project, bar)
        lo, hi = bounds([project.part(bar).shape])
        assert hi[1] - lo[1] < 120.0 - 1.0  # did not get all the way round
        if hi[1] - lo[1] > 21.0:
            assert "멈췄습니다" in window.statusBar().currentMessage()
            break
    else:
        raise AssertionError("the bar never turned toward the block")


def test_faces_on_the_floor_and_against_walls_are_marked(qtbot):
    import pyvista as pv

    from kstruct.ui.viewer import SUPPORT_COLOR, WALL_COLOR

    window = _window(qtbot)
    pid = window.add_primitive("box", {"width": 100.0, "depth": 50.0, "height": 20.0}, "s235")
    project, viewer = window.project, window.viewer
    shape = project.part(pid).shape
    lo, hi = bounds([shape])

    def marked():
        return {ref.face_index: colour for ref, colour in viewer._support.items()}

    bottom = face_at(shape, (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]))
    assert marked() == {bottom: SUPPORT_COLOR}  # resting on the floor
    mesh = viewer._meshes[pid]
    rgb = mesh.cell_data["rgb"][mesh.cell_data["face_id"] == bottom]
    assert (rgb == pv.Color(SUPPORT_COLOR).int_rgb).all()
    assert viewer._support_actors[pid].GetVisibility()  # outlined too
    # an attached wall at its lowest X: that side is marked in the wall's colour
    panel = window.panels[0]
    panel.wall_side.setCurrentIndex(0)
    panel._add_wall()
    panel.wall_mode.setCurrentIndex(panel.wall_mode.findData(True))
    panel._wall_edited()
    side = face_at(shape, (lo[0], 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])))
    assert marked() == {bottom: SUPPORT_COLOR, side: WALL_COLOR}
    # lifted off the floor and away from the wall: nothing rests anywhere
    window.move_part(pid, translation([30.0, 0.0, 10.0]))
    assert marked() == {} and not viewer._support_actors
    # put back down on the floor: marked again
    window.move_part(pid, translation([0.0, 0.0, -10.0]))
    assert viewer._support_actors[pid].GetVisibility()
