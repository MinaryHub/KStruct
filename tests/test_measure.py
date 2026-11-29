"""Measuring on the model: face area / hole diameter and axis, two-point distance, in
the display units; and the 3D view's measure tool driven by picks."""

from kstruct.geometry.face_info import face_at
from kstruct.geometry.measure import axis_of, distance_text, face_text
from kstruct.geometry.samples import l_bracket
from kstruct.geometry.tessellate import faces_of


def test_face_text_of_a_plane_and_a_hole():
    shape = l_bracket()
    faces = faces_of(shape)
    top = faces[face_at(shape, (90, 30, 8))]
    text = face_text(top, "SI")
    assert text.startswith("평면, 면적") and "바깥 법선 (0.000, 0.000, 1.000)" in text
    holes = [f for f in faces if axis_of(f) is not None]
    assert holes
    text = face_text(holes[0], "SI")
    assert "지름" in text and "축 방향" in text
    inch = face_text(top, "US")
    assert "in²" in inch


def test_distance_text():
    assert distance_text((0, 0, 0), (3, 4, 0), "SI").startswith("거리 5.000 mm")
    assert "ΔX +3.000 mm" in distance_text((0, 0, 0), (3, 4, 0), "SI")
    assert distance_text((0, 0, 0), (25.4, 0, 0), "US").startswith("거리 1.000 in")


def test_measure_tool_in_the_window(qtbot):
    from kstruct.model import FaceRef
    from kstruct.ui.main_window import MainWindow

    window = MainWindow()
    window.ask_before_close = False
    qtbot.addWidget(window)
    window.show()
    window.open_sample("bracket")
    viewer = window.viewer
    shape = window.project.parts[0].shape
    viewer.measure_action.trigger()
    assert viewer.measure_action.isChecked() and viewer._measure_mode
    top = FaceRef(0, face_at(shape, (90, 30, 8)))
    first = viewer.measure_at(top, (90, 30, 8))
    assert first.startswith("점 1: 평면, 면적")
    second = viewer.measure_at(top, (60, 10, 8))
    assert second.startswith("거리 36.056 mm (ΔX -30.000 mm, ΔY -20.000 mm, ΔZ +0.000 mm)")
    assert len(viewer._measure_actors) == 3  # two points and the line
    assert window.statusBar().currentMessage() == second
    viewer.measure_at(top, (50, 10, 8))  # a third click starts over
    assert len(viewer._measure_points) == 1
    viewer.measure_action.trigger()
    assert not viewer._measure_mode and viewer._measure_actors == []
    assert viewer.selection == []  # measuring never selected anything
