"""What makes the program usable without training: faces by their everyday names, materials
by shop-floor words, sentences without jargon, files as people have them, and results that
stay while nothing that matters has changed."""

import numpy as np
import pytest
import trimesh

from kstruct import standards
from kstruct.geometry import load_cad
from kstruct.geometry.assembly import move_part, quick_faces, reconnect, translation
from kstruct.geometry.face_info import end_faces, face_at, hole_faces, outward_normal
from kstruct.geometry.samples import _box, l_bracket, two_plates
from kstruct.geometry.tessellate import faces_of
from kstruct.model import (
    AnalysisKind,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Floor,
    Load,
    LoadKind,
    Part,
    Project,
)

# --- faces -------------------------------------------------------------------------------


def _project(*shapes) -> Project:
    return Project(parts=[Part(i, f"p{i}", s, "s235") for i, s in enumerate(shapes)])


def test_ends_and_holes_of_a_part():
    bracket = l_bracket()
    faces = faces_of(bracket)
    (bottom,) = end_faces(bracket, 2, -1)
    assert outward_normal(faces[bottom])[2] == pytest.approx(-1.0)
    (top,) = end_faces(bracket, 2, 1)
    assert top == face_at(bracket, (4, 30, 80))  # the upright's edge is the highest
    assert end_faces(bracket, 0, -1) == [face_at(bracket, (0, 30, 40))]
    holes = hole_faces(bracket)
    assert set(holes) == {
        face_at(bracket, p) for p in ((75, 15, 4), (75, 45, 4), (4, 20, 55), (4, 50, 55))
    }
    assert hole_faces(_box(0, 0, 0, 10, 10, 10)) == []


def test_bottom_top_and_holes_of_the_whole_model():
    project = _project(_box(0, 0, 0, 10, 10, 10), _box(50, 0, 0, 10, 10, 10), l_bracket())
    move_part(project.parts[2], translation([0.0, 0.0, 10.0]))  # stands higher up
    bottom = quick_faces(project, "bottom")
    assert {r.part_id for r in bottom} == {0, 1}  # both feet, not the bracket
    assert {r.part_id for r in quick_faces(project, "top")} == {2}
    assert {r.part_id for r in quick_faces(project, "holes")} == {2}
    project.parts[1].visible = False
    assert {r.part_id for r in quick_faces(project, "bottom")} == {0}


# --- materials ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, found",
    [
        ("철", "s235"),
        ("SS400", "s235"),
        ("a36", "s235"),
        ("스텐", "sus304"),
        ("6061", "al6061t6"),
        ("S45C", "c45"),
        ("합판", "plywood"),
        ("주철", "fc250"),
    ],
)
def test_materials_are_found_by_the_words_people_use(text, found):
    assert found in [m.id for m in standards.search_materials(None, text)[:3]]


def test_every_everyday_word_belongs_to_a_material():
    data = standards._read("material_search.json")
    known = set(standards.materials())
    assert set(data["words"]) <= known
    assert {c["id"] for c in data["common"]} <= known
    assert standards.search_materials(None, "없는재료이름") == []
    assert standards.search_materials(None, "  ") == []


def test_own_materials_are_found_too():
    import dataclasses

    mine = dataclasses.replace(standards.materials()["s235"], id="mine", name="현장 재고 12번")
    project = Project(custom_materials={"mine": mine})
    assert "mine" in [m.id for m in standards.search_materials(project, "재고")]


# --- words -------------------------------------------------------------------------------


def test_directions_and_connections_in_plain_words():
    from kstruct.report.describe import describe_connection, direction_words

    assert "아래" in direction_words((0, 0, -500.0))
    assert "위" in direction_words((0, 0, 2.0))
    assert direction_words((0, 0, 0)) == "–"
    tilted = direction_words((3.0, 0.0, -4.0))
    assert "+0.60" in tilted and "-0.80" in tilted
    project = _project(_box(0, 0, 0, 10, 10, 10), _box(0, 0, 10, 10, 10, 10))
    project.parts[0].name, project.parts[1].name = "받침", "덮개"
    (c,) = project.connections = reconnect(project)
    assert describe_connection(project, c) == "붙음: 받침 ↔ 덮개"
    c.kind, c.friction = ConnectionKind.CONTACT, 0.3
    assert describe_connection(project, c) == "얹힘 (마찰 μ=0.3): 받침 ↔ 덮개"


def test_a_safety_factor_is_never_rounded_up():
    from kstruct.report.summary import factor_text

    assert factor_text(1.497) == "1.49"  # "1.50" would read as good enough
    assert factor_text(1.5) == "1.50"
    assert factor_text(0.004) == "0.01 미만"
    assert factor_text(250.0) == "100 이상"


def test_how_close_a_structure_is_to_toppling():
    from kstruct.fem.floor import tipping_margin

    feet = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]])
    assert tipping_margin(feet, np.ones(4)) == pytest.approx(0.5)
    # three quarters of the weight on the two feet at x = 100
    assert tipping_margin(feet, np.array([1.0, 3.0, 3.0, 1.0])) == pytest.approx(0.25)
    assert tipping_margin(feet, np.array([0.0, 1.0, 1.0, 0.0])) == pytest.approx(0.0)
    assert tipping_margin(feet[:2], np.ones(2)) is None  # no footprint
    assert tipping_margin(feet, np.zeros(4)) is None


def test_wood_is_judged_beside_a_sharp_corner_like_ductile_metal():
    materials = standards.materials()
    assert materials["plywood"].forgiving and materials["s235"].forgiving
    assert not materials["fc250"].forgiving


# --- files as people have them -------------------------------------------------------------


def test_two_bodies_in_one_stl_become_two_parts_and_a_cavity_stays_one(tmp_path):
    a = trimesh.creation.box((10, 10, 10))
    b = trimesh.creation.box((10, 10, 10))
    b.apply_translation((30, 0, 0))
    path = tmp_path / "two.stl"
    trimesh.util.concatenate([a, b]).export(path)
    assert len(load_cad(path).parts) == 2

    hollow = trimesh.creation.box((4, 4, 4))
    hollow.invert()
    path = tmp_path / "hollow.stl"
    trimesh.util.concatenate([a, hollow]).export(path)
    project = load_cad(path)
    from kstruct.geometry.assembly import volume

    assert len(project.parts) == 1
    assert volume(project.parts[0].shape) == pytest.approx(1000 - 64, rel=1e-6)


def test_names_from_older_korean_cad():
    from kstruct.geometry.step_import import _decode_name

    assert _decode_name("브라켓".encode("cp949").decode("latin-1")) == "브라켓"
    assert _decode_name("브라켓".encode().decode("latin-1")) == "브라켓"
    assert _decode_name("Größe") == "Größe"
    assert _decode_name("plate 1") == "plate 1"


def test_loose_surfaces_of_an_iges_file_are_sewn_into_a_solid(tmp_path):
    from OCP.IGESControl import IGESControl_Writer

    writer = IGESControl_Writer("MM", 0)  # faces, the way most CAD writes IGES
    writer.AddShape(_box(0, 0, 0, 30, 20, 10))
    path = tmp_path / "box.igs"
    writer.ComputeModel()
    assert writer.Write(str(path))
    project = load_cad(path)
    from kstruct.geometry.assembly import volume

    assert len(project.parts) == 1
    assert volume(project.parts[0].shape) == pytest.approx(6000.0, rel=1e-6)


def test_a_long_thin_tube_keeps_a_mesh_that_can_be_solved():
    from kstruct.fem.mesh import MESH_PRESETS, face_sizes, generate_mesh
    from kstruct.geometry import catalog

    tube = catalog.make_stock(catalog.stock()["square_tube"], (50.0, 50.0, 2.3), 1500.0)
    project = _project(tube)
    preset = MESH_PRESETS["coarse"]
    sizing = face_sizes(project, "coarse")
    assert sizing.longer > 1 and any("길고 얇은" in n for n in sizing.notes)
    size = min(sizing.per_part[0].values())
    assert size <= preset.longest * 2.3 * 1.001  # still short enough to bend right
    assert generate_mesh(project, "coarse").n_nodes < 3 * preset.budget
    # a stocky part is left alone
    assert face_sizes(_project(l_bracket()), "coarse").longer == pytest.approx(1.0)


# --- autosave ----------------------------------------------------------------------------


def test_an_autosave_is_offered_only_when_its_program_is_gone(tmp_path, monkeypatch):
    import subprocess
    import sys

    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path))
    from kstruct.ui import prefs

    project = _project(_box(0, 0, 0, 10, 10, 10))
    mine = prefs.write_autosave(project, None)
    assert mine.exists()
    # another window of the program, still running, with work of its own
    code = (
        "import sys; from kstruct.ui import prefs; p = prefs.autosave_path();"
        "p.write_bytes(b'x'); print(p, flush=True); sys.stdin.read()"
    )
    other = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        path = other.stdout.readline().strip()
        assert path and path != str(mine)
        assert prefs.pending_autosave()["path"] == mine  # not the one being worked on
        prefs.clear_autosave()
        assert prefs.pending_autosave() is None
    finally:
        other.kill()  # crashed
        other.wait()
    prefs._lock[1].unlock()  # this one ends too; the next start finds the crashed one's
    prefs._lock = None
    assert str(prefs.pending_autosave()["path"]) == path


# --- results that stay -------------------------------------------------------------------


def _solvable() -> Project:
    shape = l_bracket()
    project = _project(shape)
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (0, 30, 40)))])]
    project.loads = [
        Load(LoadKind.FORCE, [FaceRef(0, face_at(shape, (90, 30, 8)))], vector=(0, 0, -100.0))
    ]
    return project


def test_a_run_is_kept_for_what_its_numbers_depend_on():
    from kstruct.solved import result_key

    project = _solvable()
    key = result_key(project)
    assert key is not None

    def changed(**values):
        other = _solvable()
        other.parts = project.parts  # the same shapes
        for name, value in values.items():
            setattr(other, name, value)
        return result_key(other) != key

    assert not changed()
    # judgement and display: judged again, not solved again
    assert not changed(units="US", standard="astm", fatigue_reliability="99")
    assert not changed(damping_ratio=0.1)  # only a vibration response reads it
    assert changed(mesh_quality="fine")
    assert changed(floor=Floor(0.0))
    assert changed(plasticity=True)
    assert changed(analysis=AnalysisKind.MODAL)
    assert changed(loads=[Load(LoadKind.GRAVITY, vector=(0, 0, -9806.65))])
    project.parts[0].material_id = None
    assert result_key(project) is None


def test_only_the_last_few_runs_are_kept():
    from kstruct.solved import Run, SolvedRuns

    class Mesh:
        def __init__(self, n):
            self.nodes = np.zeros((n, 3))

    runs = SolvedRuns()
    for i in range(6):
        runs.put(str(i), Run(Mesh(10), "coarse", [None], {}))
    assert len(runs) == SolvedRuns.KEEP
    runs.put("big", Run(Mesh(SolvedRuns.MAX_WEIGHT), "fine", [None, None], {}))
    assert len(runs) == 1  # a big one stands alone, but is never dropped itself
    runs.put(None, Run(Mesh(1), "coarse", [None], {}))
    assert len(runs) == 1


def test_connections_a_user_changed_are_kept_when_parts_move():
    from kstruct.geometry.step_import import _bodies

    solids, loose = _bodies(two_plates())
    assert loose == 0
    project = _project(*solids)
    (c,) = project.connections = reconnect(project)
    c.kind, c.friction = ConnectionKind.CONTACT, 0.25
    move_part(project.parts[1], translation([5.0, 0.0, 0.0]))
    (again,) = reconnect(project, {1})
    assert again.kind == ConnectionKind.CONTACT and again.friction == 0.25
    move_part(project.parts[1], translation([0.0, 0.0, 50.0]))
    assert reconnect(project, {1}) == []
