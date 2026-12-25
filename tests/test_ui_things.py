"""Building with real things in the window: take them off the shelf, put them on top of each
other, legs under a board, fix, and one click to the result."""

import numpy as np
import pytest

from kstruct.geometry.assembly import bounds
from kstruct.model import ConnectionKind, FixtureKind, LoadKind


@pytest.fixture
def window(qtbot, monkeypatch):
    from kstruct.ui.main_window import MainWindow
    from kstruct.ui.shelf import StockDialog

    # the size dialog is answered as it opens, unless a test sets something first
    monkeypatch.setattr(StockDialog, "answer", lambda self: None, raising=False)
    monkeypatch.setattr(StockDialog, "exec", lambda self: (self.answer(), 1)[1])
    w = MainWindow()
    w.ask_before_close = False
    w.warn = lambda text, *a, **k: pytest.fail(text)
    qtbot.addWidget(w)
    w.show()
    return w


def _answer(monkeypatch, **values):
    """What is chosen in the next size dialogs: size (shown name), length, width, depth."""
    from kstruct.ui.shelf import StockDialog

    def answer(self):
        if "size" in values:
            assert self.size.findText(values["size"]) >= 0, values["size"]
            self.size.setCurrentIndex(self.size.findText(values["size"]))
        for name, spin in (("length", self.length), ("width", self.width_), ("depth", self.depth)):
            if name in values:
                spin.setValue(values[name])
        self.count.setValue(values.get("count", 1))
        assert self.weight.text().startswith("한 개의 무게")

    monkeypatch.setattr(StockDialog, "answer", answer)


def _box(window, part_id):
    return bounds([window.project.part(part_id).shape])


def test_the_shelf_offers_every_item_and_the_start_page_leads_to_it(window):
    from kstruct.geometry import catalog

    window.start_building()
    panel = window.panels[0]
    shelf = panel.shelf
    assert shelf.isVisibleTo(window)
    seen = 0
    for group, _ in catalog.groups():
        shelf.show_group(group)
        seen += shelf.list.count()
    assert seen == len(catalog.stock()) + len(catalog.things())
    shelf.show_group("life")
    assert any("kg" in shelf.list.item(i).text() for i in range(shelf.list.count()))


def test_a_table_is_built_loaded_fixed_and_solved_in_a_few_clicks(window, qtbot, monkeypatch):
    from kstruct.ui import main_window as mw

    # a board off the shelf starts a new assembly: with a floor and its own weight
    _answer(monkeypatch, width=400.0, depth=300.0)
    (board,) = window.add_item("wood_board")
    project = window.project
    assert project.floor is not None and project.parts[0].material_id == "plywood"
    assert [ld.kind for ld in project.loads] == [LoadKind.GRAVITY]
    assert window.viewer.selected_parts == [board]  # the tools above the view fit it
    qtbot.waitUntil(lambda: window.legs_tool.isVisibleTo(window), timeout=5000)

    # a thing goes onto the chosen board, with its weight, and only rests there
    (toolbox,) = window.add_item("toolbox")
    thing = window.project.part(toolbox)
    assert thing.weight_only and thing.mass > 0
    assert _box(window, toolbox)[0][2] == pytest.approx(_box(window, board)[1][2])
    (rest,) = window.project.connections
    assert rest.kind == ConnectionKind.CONTACT and rest.friction > 0

    # legs under the board: it goes up with what is on it; one step for undo
    top = _box(window, board)[1][2]
    _answer(monkeypatch, size="30×30", length=250.0)
    legs = window.add_legs(board, "wood_bar")
    assert len(legs) == 4
    assert _box(window, board)[1][2] == pytest.approx(top + 250.0)
    assert _box(window, toolbox)[0][2] == pytest.approx(top + 250.0)
    assert all(_box(window, i)[0][2] == pytest.approx(0.0) for i in legs)
    bonded = [c for c in window.project.connections if c.kind == ConnectionKind.BONDED]
    assert len(bonded) == 4
    window.undo()
    assert len(window.project.parts) == 2
    assert _box(window, board)[1][2] == pytest.approx(top)
    window.redo()
    assert len(window.project.parts) == 6

    # everything that stands on the floor is fastened to it with one choice
    assert window.fix_part(board, "floor")
    (fixture,) = window.project.fixtures
    assert fixture.kind == FixtureKind.FIXED
    assert {r.part_id for r in fixture.faces} == set(legs)

    window.project.mesh_quality = "coarse"
    window.simulate()
    qtbot.waitUntil(lambda: window.result is not None, timeout=120_000)
    assert window.nav.currentRow() == mw.STEP_RESULT
    project = window.project
    from kstruct.fem.carried import part_mass

    weight = 9.80665 * sum(part_mass(project, p) for p in project.parts)
    assert np.sum(window.result.reactions, axis=0)[2] == pytest.approx(weight, rel=1e-3)
    assert "올려놓은 물건: 공구함" in window.summary.explanation
    assert "까지" in window.summary.explanation  # how much more it would carry


def test_what_cannot_be_solved_is_said_before_solving(window, monkeypatch):
    (box,) = window.add_item("toolbox")
    assert any("무게만 주는 물건뿐" in t for ok, t in window.readiness() if not ok)
    _answer(monkeypatch, size="100×100×3.2", length=300.0)
    window.viewer.select_parts([])
    (tube,) = window.add_item("square_tube")
    # the tube stands on the box: a load cannot carry the structure
    part = window.project.part(tube)
    from kstruct.geometry.landing import place_on

    assert place_on(window.project, part, window.project.part(box))
    window.move_part(tube, np.eye(4))
    window.detect_connections(quiet=True)
    assert any("받치고 있습니다" in t for ok, t in window.readiness() if not ok)
    window.set_part_role(box, False)  # now its strength counts
    assert not any("받치고 있습니다" in t for _, t in window.readiness())


def test_a_copy_goes_beside_and_the_only_role_change_keeps_the_weight(window, monkeypatch):
    _answer(monkeypatch, size="50×50×2.3", length=400.0)
    (tube,) = window.add_item("square_tube")
    copy = window.duplicate_part(tube)
    a, b = _box(window, tube), _box(window, copy)
    assert np.any(b[0][:2] > a[1][:2] - 1e-6) or np.any(a[0][:2] > b[1][:2] - 1e-6)
    window.set_part_role(copy, True)
    assert window.project.part(copy).weight_only
    assert window.project.part(copy).mass is None  # still its own, from size and material
    assert not any("무게를" in t for ok, t in window.readiness() if not ok)


def test_real_things_survive_saving_and_undo(window, tmp_path):
    from kstruct.project_io import load_project, save_project

    (first,) = window.add_item("carton")
    (second,) = window.add_item("toolbox")
    assert _box(window, second)[0][2] == pytest.approx(0.0)  # both on the floor, apart
    assert np.any(_box(window, second)[0][:2] >= _box(window, first)[1][:2] - 1e-6)
    path = tmp_path / "things.kst"
    save_project(window.project, path)
    again = load_project(path)
    assert [(p.name, p.weight_only, p.mass) for p in again.parts] == [
        (p.name, p.weight_only, p.mass) for p in window.project.parts
    ]
    window.set_part_mass(second, 33.0)
    window.undo()
    assert window.project.part(second).mass != 33.0
    window.redo()
    assert window.project.part(second).mass == 33.0


def test_the_bench_example_opens_ready_to_simulate(window):
    window.open_sample("bench")
    project = window.project
    assert {p.name for p in project.parts if p.weight_only} == {"서 있는 사람", "종이 상자"}
    assert all(ok for ok, _ in window.readiness()), window.readiness()
