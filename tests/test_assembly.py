"""Assembling parts: rigid placement, face mating, dropping, lined-up holes, saving.

Exact expectations: a placement only moves the shape (same faces in the same order, so
every FaceRef stays valid); mating two flat faces leaves them coplanar with opposite
normals; mating two holes leaves them coaxial without moving along the axis; dropping
stops exactly where the faces meet.
"""

import numpy as np
import pytest

from kstruct.geometry import faces_of
from kstruct.geometry.assembly import (
    aligned_holes,
    bounds,
    drop_distance,
    floor_supports,
    keep_connection_kinds,
    lowest_point,
    mate,
    matrix,
    move_part,
    placement_of,
    rotation,
    translation,
)
from kstruct.geometry.contacts import find_touching_faces
from kstruct.geometry.face_info import face_at, face_info, faces_centroid, outward_normal
from kstruct.geometry.samples import _box, bolted_plates, write_step
from kstruct.geometry.step_import import load_cad
from kstruct.model import IDENTITY_PLACEMENT, ConnectionKind, FaceRef, Floor, Part, Project
from kstruct.project_io import load_project, mesh_key, save_project


def _two_boxes() -> Project:
    """A 40x40x20 base and a 20x20x10 block lying apart from it."""
    return Project(
        parts=[
            Part(0, "base", _box(0, 0, 0, 40, 40, 20)),
            Part(1, "block", _box(100, 50, 3, 20, 20, 10)),
        ]
    )


def _face(project, pid, point) -> FaceRef:
    return FaceRef(pid, face_at(project.part(pid).shape, point))


def test_placement_keeps_the_faces_and_their_order():
    project = _two_boxes()
    part = project.part(1)
    before = [face_info(f).area for f in faces_of(part.shape)]
    m = translation([5, -2, 7]) @ rotation([1, 1, 0], 0.7, [3, 4, 5])
    move_part(part, m)
    after = [face_info(f).area for f in faces_of(part.shape)]
    assert after == pytest.approx(before)
    np.testing.assert_allclose(matrix(part.placement), m, atol=1e-12)
    assert part.base is not None and part.base_shape is part.base
    # moving back restores the original box exactly
    move_part(part, np.linalg.inv(m))
    lo, hi = bounds([part.shape])
    np.testing.assert_allclose(lo, [100, 50, 3], atol=1e-9)
    np.testing.assert_allclose(hi, [120, 70, 13], atol=1e-9)
    assert placement_of(np.eye(4)) == IDENTITY_PLACEMENT


def test_mating_flat_faces_puts_one_part_on_the_other():
    project = _two_boxes()
    bottom = _face(project, 1, (110, 60, 3))  # block's bottom
    top = _face(project, 0, (20, 20, 20))  # base's top
    move_part(project.part(1), mate(project, bottom, top))
    lo, hi = bounds([project.part(1).shape])
    # flush on the top and centred on it (it was not over the face before)
    assert lo[2] == pytest.approx(20.0, abs=1e-9)
    np.testing.assert_allclose(0.5 * (lo + hi)[:2], [20, 20], atol=1e-9)
    found = find_touching_faces(project)
    assert len(found) == 1


def test_mating_turns_the_part_face_to_face():
    """A side face mated onto the top: the block turns so that face points down."""
    project = _two_boxes()
    side = _face(project, 1, (120, 60, 8))  # the +X side of the block
    top = _face(project, 0, (20, 20, 20))
    move_part(project.part(1), mate(project, side, top))
    face = faces_of(project.part(1).shape)[side.face_index]
    np.testing.assert_allclose(outward_normal(face), [0, 0, -1], atol=1e-9)
    assert faces_centroid([face])[2] == pytest.approx(20.0, abs=1e-9)
    assert bounds([project.part(1).shape])[0][2] == pytest.approx(20.0, abs=1e-9)


def test_a_part_over_the_face_keeps_its_place_in_the_plane():
    project = _two_boxes()
    move_part(project.part(1), translation([-95, -45, 30]))  # now over the base, 23 mm up
    lo0, _ = bounds([project.part(1).shape])
    bottom = _face(project, 1, (15, 15, 33))
    top = _face(project, 0, (20, 20, 20))
    move_part(project.part(1), mate(project, bottom, top))
    lo, _ = bounds([project.part(1).shape])
    np.testing.assert_allclose(lo[:2], lo0[:2], atol=1e-9)
    assert lo[2] == pytest.approx(20.0, abs=1e-9)


def _bolted_project(tmp_path) -> Project:
    return load_cad(write_step(bolted_plates(), tmp_path / "bolted.step"))


def test_holes_mated_after_faces_line_up_for_bolts(tmp_path):
    """Plates shifted apart: mate the faces (flush), then one hole onto the other (coaxial,
    the flush contact stays). All three bolt holes then line up."""
    project = _bolted_project(tmp_path)
    assert len(aligned_holes(project)) == 3  # the sample comes assembled
    upper = project.part(1)
    move_part(upper, translation([3.0, -2.0, 15.0]) @ rotation([0, 0, 1], 0.0))
    assert aligned_holes(project) == []
    flat_up = _face(project, 1, (60, 30, 20))  # upper plate's bottom, now at z = 20
    flat_low = _face(project, 0, (40, 30, 5))  # lower plate's top
    move_part(upper, mate(project, flat_up, flat_low))
    assert bounds([upper.shape])[0][2] == pytest.approx(5.0, abs=1e-9)
    assert aligned_holes(project) == []  # still shifted 3, -2 in the plane
    hole_up = _face(project, 1, (13 + 5.5, 8, 7.5))  # the hole that was at (10, 10)
    hole_low = _face(project, 0, (10 + 5.5, 10, 2.5))
    move_part(upper, mate(project, hole_up, hole_low))
    lo, _ = bounds([upper.shape])
    np.testing.assert_allclose(lo, [0, 0, 5], atol=1e-6)
    pairs = aligned_holes(project)
    assert len(pairs) == 3
    assert {round(p.diameter, 6) for p in pairs} == {11.0}
    assert all({p.hole_a.part_id, p.hole_b.part_id} == {0, 1} for p in pairs)


def test_drop_lands_on_the_part_below_or_on_the_floor():
    project = _two_boxes()
    move_part(project.part(1), translation([-95, -45, 40]))  # over the base, 23 + 40 up
    assert drop_distance(project, 1) == pytest.approx(43 - 20, abs=1e-6)
    # beside the base nothing is under it, unless there is a floor
    project = _two_boxes()
    assert drop_distance(project, 1) is None
    project.floor = Floor(0.0)
    assert drop_distance(project, 1) == pytest.approx(3.0, abs=1e-6)
    move_part(project.part(1), translation([0, 0, -3.0]))
    assert drop_distance(project, 1) == pytest.approx(0.0, abs=1e-6)


def test_floor_level_and_support():
    project = _two_boxes()
    assert lowest_point(project) == pytest.approx(0.0, abs=1e-9)
    assert not floor_supports(project)
    project.floor = Floor(0.0)
    assert floor_supports(project)
    project.floor = Floor(-1.0)
    assert not floor_supports(project)


def test_found_connections_keep_the_chosen_kind(tmp_path):
    project = _bolted_project(tmp_path)
    project.connections = find_touching_faces(project)
    project.connections[0].kind = ConnectionKind.CONTACT
    project.connections[0].friction = 0.25
    again = keep_connection_kinds(project.connections, find_touching_faces(project))
    assert again[0].kind == ConnectionKind.CONTACT and again[0].friction == 0.25


def test_placement_and_floor_are_saved(tmp_path):
    project = _two_boxes()
    project.floor = Floor(-2.0, 0.45)
    m = translation([-95, -45, 17]) @ rotation([0, 0, 1], np.pi / 2, [110, 60, 8])
    move_part(project.part(1), m)
    path = save_project(project, tmp_path / "a.kst")
    loaded = load_project(path)
    assert loaded.floor == Floor(-2.0, 0.45)
    np.testing.assert_allclose(matrix(loaded.part(1).placement), m, atol=1e-12)
    np.testing.assert_allclose(
        np.hstack(bounds([loaded.part(1).shape])),
        np.hstack(bounds([project.part(1).shape])),
        atol=1e-9,
    )
    assert loaded.part(0).placement == IDENTITY_PLACEMENT


def test_moving_a_part_changes_the_mesh_key():
    project = _two_boxes()
    breps = {p.id: b"same geometry" for p in project.parts}
    before = mesh_key(project, breps)
    move_part(project.part(1), translation([1, 0, 0]))
    assert mesh_key(project, breps) != before
