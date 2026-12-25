"""Files that cannot be written, damaged or foreign data, odd file names: the user's work
must survive and the program must say what happened."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from kstruct import standards
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import FaceRef, Fixture, FixtureKind, Load, LoadKind, Part, Project
from kstruct.paths import replacing, with_extension
from kstruct.project_io import load_project, save_project


def _project() -> Project:
    shape = _box(0, 0, 0, 10, 10, 50)
    project = Project(parts=[Part(0, "p", shape, "s235")])
    project.fixtures = [Fixture(FixtureKind.FIXED, [FaceRef(0, face_at(shape, (5, 5, 0)))])]
    project.loads = [
        Load(LoadKind.FORCE, [FaceRef(0, face_at(shape, (5, 5, 50)))], vector=(0, 0, -1000.0))
    ]
    return project


def test_extension_is_added_not_swapped():
    assert with_extension("a/bracket_v1.2", ".kst").name == "bracket_v1.2.kst"
    assert with_extension("bracket.KST", ".kst").name == "bracket.KST"
    assert with_extension("bracket", ".pdf").name == "bracket.pdf"


def test_failed_write_leaves_the_old_file(tmp_path):
    target = tmp_path / "r.csv"
    target.write_text("old")
    with pytest.raises(OSError), replacing(target) as tmp:
        tmp.write_text("half")
        raise OSError("disk full")
    assert target.read_text() == "old" and list(tmp_path.iterdir()) == [target]


@pytest.fixture
def window(qtbot, monkeypatch, tmp_path):
    from kstruct.ui.main_window import MainWindow

    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path / "data"))
    w = MainWindow()
    qtbot.addWidget(w)
    w.ask_before_close = False
    w.warnings = []
    monkeypatch.setattr(w, "warn", lambda message, *a, **k: w.warnings.append(message))
    w._set_project(_project(), None)
    return w


def _choose(monkeypatch, path, chosen_filter=""):
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), chosen_filter))
    )


def test_versions_in_file_names_do_not_overwrite_each_other(window, monkeypatch, tmp_path):
    for name in ("bracket_v1.2", "bracket_v1.3"):
        window.project_path = None
        _choose(monkeypatch, tmp_path / name)
        assert window.save_project()
    assert {p.name for p in tmp_path.glob("*.kst")} == {"bracket_v1.2.kst", "bracket_v1.3.kst"}

    # the dialog asked about "bracket_v1.2", not about "bracket_v1.2.kst"
    asked = []
    monkeypatch.setattr(window, "_confirm", lambda m: asked.append(m) or False)
    window.project_path = None
    _choose(monkeypatch, tmp_path / "bracket_v1.2")
    assert not window.save_project() and "bracket_v1.2.kst" in asked[0]


def test_failed_save_is_reported_and_keeps_the_window_open(window, monkeypatch, tmp_path):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QMessageBox

    window.project_path = tmp_path / "gone" / "x.kst"  # the folder was removed meanwhile
    window._dirty = True
    told = []
    monkeypatch.setattr(window, "_save_elsewhere", lambda path, e: told.append(path.name))
    assert not window.save_project()
    assert window._dirty and told == ["x.kst"]

    monkeypatch.setattr(QMessageBox, "exec", lambda box: 0)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box.buttons()[0])  # save
    window.ask_before_close = True
    event = QCloseEvent()
    window.closeEvent(event)
    window.ask_before_close = False
    assert not event.isAccepted() and len(told) == 2


def test_work_finds_another_place_when_its_folder_is_gone(window, monkeypatch, tmp_path):
    """The project of a USB stick pulled out could not be saved anywhere any more."""
    from PySide6.QtWidgets import QMessageBox

    window.project_path = tmp_path / "gone" / "x.kst"
    shown = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: shown.append(box.text()) or 0)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box.defaultButton())
    _choose(monkeypatch, tmp_path / "safe.kst")
    assert window.save_project()
    assert "x.kst" in shown[0]
    assert window.project_path == tmp_path / "safe.kst" and window.project_path.is_file()


def test_save_as_goes_on_with_the_new_file(window, monkeypatch, tmp_path):
    window.project_path = tmp_path / "a.kst"
    assert window.save_project()
    _choose(monkeypatch, "")  # the dialog was cancelled
    assert not window.save_project_as() and window.project_path == tmp_path / "a.kst"
    _choose(monkeypatch, tmp_path / "b.kst")
    assert window.save_project_as() and window.project_path == tmp_path / "b.kst"
    assert {p.name for p in tmp_path.glob("*.kst")} == {"a.kst", "b.kst"}


def test_report_and_export_say_when_nothing_was_written(window, monkeypatch, tmp_path):
    from kstruct.fem import generate_mesh, solve_static
    from kstruct.report.pdf import write_pdf
    from kstruct.report.summary import summarize

    project = window.project
    window.mesh = generate_mesh(project, "coarse")
    window.result = solve_static(project, window.mesh, standards.part_materials(project))
    window.summary = summarize(project, window.result, standards.effective_pack(project))
    window.materials = standards.part_materials(project)
    monkeypatch.setattr(window, "capture_result_images", lambda: [])
    missing = tmp_path / "no_such_folder"
    with pytest.raises(OSError):
        write_pdf("<p>x</p>", missing / "r.pdf")
    _choose(monkeypatch, missing / "r.pdf")
    window.save_report()
    _choose(monkeypatch, missing / "r.csv")
    window.export_result()
    assert len(window.warnings) == 2 and not missing.exists()

    # "CSV" suggested, "VTK" chosen in the list: a VTK file, by its own extension
    _choose(monkeypatch, tmp_path / "r.csv", "VTK (*.vtu)")
    window.export_result()
    assert (tmp_path / "r.vtu").is_file() and not (tmp_path / "r.csv").exists()


def test_one_damaged_material_does_not_empty_the_library(monkeypatch, tmp_path):
    from kstruct.paths import user_materials_path
    from kstruct.ui.dialogs import load_user_library, save_user_library

    monkeypatch.setenv("KSTRUCT_DATA_DIR", str(tmp_path))
    steel = replace(standards.materials()["s235"], id="user_a", name="A")
    save_user_library({"user_a": steel})
    path = user_materials_path()
    records = json.loads(path.read_text("utf-8"))
    damaged = {"id": "user_b", "ko": "B", "E": "?"}
    path.write_text(json.dumps([damaged, *records]), "utf-8")
    library = load_user_library()
    assert set(library) == {"user_a"}
    library["user_c"] = replace(steel, id="user_c")
    save_user_library(library)
    assert set(load_user_library()) == {"user_a", "user_c"}
    assert damaged in json.loads(path.read_text("utf-8"))  # still there to repair

    path.write_text("{ not json", "utf-8")
    save_user_library({"user_a": steel})
    assert path.with_suffix(".bak").read_text("utf-8") == "{ not json"


def test_editing_a_material_keeps_what_the_form_does_not_show(qtbot):
    from kstruct.ui.dialogs import MaterialDialog

    iron = replace(
        standards.materials()["fc250"],
        id="user_1",
        conductivity_table=((20.0, 50.0), (400.0, 30.0)),
        tangent_modulus=1234.0,
    )
    dialog = MaterialDialog(iron, "SI")
    qtbot.addWidget(dialog)
    same = dialog.material()
    assert same.compressive_strength == pytest.approx(iron.compressive_strength)
    assert same.tangent_modulus == 1234.0
    assert [k for _, k in same.conductivity_table] == pytest.approx([50.0, 30.0], rel=1e-2)
    dialog.uts.setValue(dialog.uts.value() / 2)  # a weaker grade
    weaker = dialog.material()
    assert weaker.compressive_strength == pytest.approx(iron.compressive_strength / 2, rel=1e-3)
    assert weaker.tangent_modulus is None


def test_file_with_unknown_material_and_missing_faces_opens(tmp_path):
    project = _project()
    project.parts[0].material_id = "material_of_a_newer_version"
    project.fixtures.append(Fixture(FixtureKind.ROLLER, [FaceRef(0, 99)]))
    project.loads.append(Load(LoadKind.PRESSURE, [FaceRef(7, 0)], magnitude=1.0))
    path = Path(save_project(project, tmp_path / "x.kst"))
    back = load_project(path)
    assert back.parts[0].material_id is None  # step 2 asks for one
    assert len(back.fixtures) == 1 and len(back.loads) == 1
