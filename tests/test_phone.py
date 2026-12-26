"""The result file for the phone (report/phone.py) shows what the result panel shows:
the same numbers at the same places, the same texts, for every kind of analysis."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from kstruct import i18n
from kstruct.geometry.face_info import face_at
from kstruct.model import (
    AnalysisKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Load,
    LoadCase,
    LoadKind,
)
from kstruct.report import details, fields, phone
from kstruct.report.summary import factor_text

ROOT = Path(__file__).resolve().parents[1]


def _window(qtbot, prepare=None, sample="bracket"):
    from kstruct.ui.main_window import MainWindow

    window = MainWindow()
    window.ask_before_close = False
    window.warn = lambda text, *a, **k: pytest.fail(text)
    qtbot.addWidget(window)
    window.resize(1280, 720)
    window.show()
    window.open_sample(sample)
    project = window.project
    if sample == "bracket":
        shape = project.parts[0].shape
        project.parts[0].material_id = "s235"
        back = [FaceRef(0, face_at(shape, (0, 30, 40)))]
        top = [FaceRef(0, face_at(shape, (90, 30, 8)))]
        project.fixtures = [Fixture(FixtureKind.FIXED, back)]
        project.loads = [Load(LoadKind.FORCE, top, vector=(0, 0, -2000.0))]
        if prepare is not None:
            prepare(project, back, top)
    project.mesh_quality = "coarse"
    window._project_changed()
    window.solve()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    return window


def _export(window, path):
    shown, current = window._phone_results()
    out = phone.export_phone(
        path, window.project, window.mesh, shown, window.materials, window.overview, current
    )
    return shown, *phone.read(out)


def _two_cases(project, back, top):
    project.cases.append(LoadCase("side", [Load(LoadKind.FORCE, top, vector=(0, 2000.0, 0))]))


def _heating(project, back, top):
    project.analysis = AnalysisKind.THERMAL
    project.loads = [
        Load(LoadKind.FACE_TEMPERATURE, back, magnitude=20.0),
        Load(LoadKind.HEAT_FLOW, top, magnitude=50.0),
    ]
    project.thermal_duration = 600.0


def _modes(project, back, top):
    project.analysis = AnalysisKind.MODAL


def _buckling(project, back, top):
    project.analysis = AnalysisKind.BUCKLING


def _response(project, back, top):
    project.analysis = AnalysisKind.HARMONIC


def _american(project, back, top):
    project.units = "US"
    project.plasticity = True


@pytest.mark.parametrize("prepare", [_two_cases, _heating, _modes, _buckling, _response, _american])
def test_the_file_holds_what_the_result_panel_shows(qtbot, tmp_path, prepare):
    window = _window(qtbot, prepare)
    shown, header, array = _export(window, tmp_path / "r")
    assert (tmp_path / "r.ksr").is_file()
    nodes = np.unique(window.mesh.tris)
    points = array(header["mesh"]["points"]).reshape(-1, 3)
    assert np.allclose(points, window.mesh.nodes[nodes], atol=1e-4)
    if prepare is _two_cases:
        assert len(header["results"]) == 3  # both load cases and the worst of both
        assert "가장 불리" in " ".join(r["label"] for r in header["results"])
    for run, saved in zip(shown, header["results"], strict=True):
        r, s = run.result, run.summary
        assert saved["headline"] == s.headline and saved["explanation"] == s.explanation
        assert saved["notes"] == s.notes
        assert saved["details"] == details.detail_lines(window.project, r, s, window.materials)
        assert saved["advice"] == getattr(s, "advice", [])
        assert saved["conditions"]
        assert len(saved["states"]) == max(1, len(fields.states(r)))
        keys = [key for key, _ in fields.available(r, s)]
        for i, state in enumerate(saved["states"]):
            assert [f["key"] for f in state["fields"]] == keys
            index = i if fields.states(r) else -1
            for f in state["fields"]:
                truth = fields.field(window.project, r, s, f["key"], index)
                values = array(f["values"])
                assert np.allclose(values, truth.values[nodes], rtol=1e-6, atol=1e-30)
                assert f["range"] == pytest.approx(truth.range()) and f["title"] == truth.title
                assert len(array(header["colors"][f["colors"]])) == 256 * 3
                for mark in f["marks"]:
                    value = truth.values[nodes][mark["node"]]
                    if "판정한 곳" in mark["text"] and f["key"] == "fos":
                        weakest = min(s.parts, key=lambda p: p.governing_fos / p.target)
                        cut = min(weakest.governing_fos, truth.clim[1])
                        assert value == pytest.approx(cut, rel=1e-6)
                        assert factor_text(weakest.governing_fos) in mark["text"]
                    else:
                        assert f"{value:.4g}" in mark["text"]
                if len(f["marks"]) == 2 and f["key"] in ("fos", "vm"):  # a peak was set aside
                    assert "(판정 제외)" in f["marks"][0]["text"]
            if "shape" in state:
                moved = array(state["shape"]).reshape(-1, 3)
                assert np.allclose(moved, fields.displacement(r, index)[nodes], rtol=1e-6)
    # what is on the screen is what the file opens with
    panel = window.panels[6]
    now = header["results"][header["current"]]
    assert now["headline"] == window.summary.headline
    assert window.result_field(panel.field_key()).title in [
        f["title"] for f in now["states"][now["state"]]["fields"]
    ]
    assert panel.gauge.isHidden() == (now["gauge"] is None)
    if now["gauge"]:
        assert (panel.gauge.fos, panel.gauge.target) == pytest.approx(
            (now["gauge"]["value"], now["gauge"]["target"])
        )


def test_the_surface_is_closed_and_faces_outward(qtbot, tmp_path):
    """The phone draws and picks these triangles: closed, front sides out, and flat at the
    solver's nodes, so that the volume is that of the part but for its round faces."""
    window = _window(qtbot, sample="bench")
    _, header, array = _export(window, tmp_path / "bench.ksr")
    mesh = header["mesh"]
    points = array(mesh["points"]).reshape(-1, 3).astype(float)
    corners = array(mesh["corners"])
    triangles = corners[array(mesh["triangles"])].reshape(-1, 3)
    from kstruct.geometry.assembly import volume

    solids = [p for p in window.project.parts if not p.weight_only]
    assert [p["name"] for p in mesh["parts"]] == [i18n.tr_data(p.name) for p in solids]
    for part, saved in zip(solids, mesh["parts"], strict=True):
        tris = triangles[saved["first"] : saved["first"] + saved["count"]]
        half = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        assert (np.unique(half, axis=0, return_counts=True)[1] == 2).all()
        a, b, c = (points[tris[:, i]] for i in range(3))
        inside = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
        assert inside == pytest.approx(volume(part.shape), rel=1e-3)
    # the person and the box: drawn, named, and moving with the top they stand on
    assert len(mesh["things"]) == 2
    state = header["results"][0]["states"][0]
    assert len(state["things"]) == 2 and all(by[2] < 0 for by in state["things"])
    titles = [c["title"] for c in header["results"][0]["conditions"]]
    assert "올려놓은 물건" in titles
    # the lines to draw: a box has twelve edges, all of them straight here
    edges = array(mesh["edges"]).reshape(-1, 2)
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1).sum()
    boxes = [
        np.ptp(points[np.unique(triangles[p["first"] : p["first"] + p["count"]])], axis=0)
        for p in mesh["parts"]
    ]
    assert length == pytest.approx(sum(4 * b.sum() for b in boxes), rel=1e-3)


def test_saving_for_the_phone_from_the_panel(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QLabel

    from kstruct.ui import dialogs

    window = _window(qtbot)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "브래킷"), "")
    )
    said = []
    monkeypatch.setattr(
        dialogs.PhoneDialog,
        "exec",
        lambda self: said.append(" ".join(x.text() for x in self.findChildren(QLabel))),
    )
    window.panels[6].phone.click()
    header, _ = phone.read(tmp_path / "브래킷.ksr")
    assert header["version"] == phone.VERSION and header["disclaimer"]
    assert "브래킷.ksr" in said[0] and "android.apk" in said[0]


def test_an_english_file_has_no_korean(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("KSTRUCT_LANG", "en")  # the window sets the language when it opens
    i18n.set_language("en")
    try:
        window = _window(qtbot, _two_cases)
        _, header, _ = _export(window, tmp_path / "en")
    finally:
        i18n.set_language("ko")
    assert header["language"] == "en"
    assert not re.search("[가-힣]", json.dumps(header, ensure_ascii=False))


def test_other_files_are_refused(tmp_path):
    import gzip

    (tmp_path / "x.ksr").write_bytes(gzip.compress(b"something else"))
    with pytest.raises(ValueError):
        phone.read(tmp_path / "x.ksr")


def test_a_cut_off_value_is_not_given_as_exact():
    """Safety factors are cut off at twice the recommended one, so that the colours show
    the weak places: '3' there would read as three when it may be fifty."""
    f = fields.ResultField(np.array([1.234567, 3.0]), "", clim=(0, 3.0), cap=3.0)
    assert [f.text(v) for v in f.values] == ["1.235", "3 이상"]
    f.clim = (0, 1.0)  # a colour range set by hand changes no value
    assert f.text(1.234567) == "1.235"
    f = fields.ResultField(np.array([1.0, 3.0]), "", clim=(0, 3.0), unit="MPa")
    assert f.text(3.0) == "3 MPa"
