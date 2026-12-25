"""The size / duration sentence shown before a solve."""

import numpy as np
import pytest

from kstruct.fem.assembly import TooLarge
from kstruct.fem.estimate import solve_estimate
from kstruct.fem.mesh import FEMesh
from kstruct.model import AnalysisKind, Connection, ConnectionKind, FaceRef, Floor, Project, Wall

LIMIT = 300_000  # the direct solvers' size (PARDISO's; smaller without MKL)


@pytest.fixture(autouse=True)
def _same_limit_everywhere(monkeypatch):
    monkeypatch.setattr("kstruct.fem.estimate.direct_limit", lambda: LIMIT)


def _mesh(nodes: int, tets: int) -> FEMesh:
    empty = np.zeros((0, 6), dtype=int)
    return FEMesh(
        np.zeros((nodes, 3)), np.zeros((tets, 10), dtype=int), np.zeros(tets, dtype=int),
        empty, np.zeros(0, dtype=int), np.zeros(0, dtype=int),
    )  # fmt: skip


def test_estimate_follows_size_and_analysis_kind():
    project = Project()
    text, warning = solve_estimate(project, _mesh(12_500, 6_500))
    assert "요소 6,500개" in text and "미지수 37,500개" in text
    assert "몇 초" in text and not warning
    # the same model with contact or as a vibration run is a heavier job
    assert "몇 초" in solve_estimate(project, _mesh(30_000, 18_000))[0]
    project.analysis = AnalysisKind.MODAL
    assert "수십 초" in solve_estimate(project, _mesh(30_000, 18_000))[0]
    project.analysis = AnalysisKind.STATIC
    project.connections = [Connection(ConnectionKind.CONTACT, [FaceRef(0, 0)], [FaceRef(1, 0)])]
    text, warning = solve_estimate(project, _mesh(30_000, 18_000))
    assert "접촉" in text and not warning
    # large for a contact run, still within reach
    text, warning = solve_estimate(project, _mesh(90_000, 55_000))
    assert "몇 분" in text and not warning
    # past the direct solvers' size it cannot be done at all: said so, not "may be slow"
    text, warning = solve_estimate(project, _mesh(200_000, 120_000))
    assert warning and "계산할 수 없습니다" in text and "300,000" in text and "접합" in text
    # a plain strength run of that size is still fine
    project.connections = []
    assert not solve_estimate(project, _mesh(200_000, 120_000))[1]
    # a vibration run that size may be slow or short of memory: a warning that says what to do
    project.analysis = AnalysisKind.MODAL
    text, warning = solve_estimate(project, _mesh(200_000, 120_000))
    assert warning and "메시 품질" in text and "취소" in text


def test_a_floor_too_large_for_contact_points_to_fixing_the_faces_on_it():
    """The floor drops out when every node on it is fixed, so the sentence says what makes
    the run possible instead of calling it impossible."""
    project = Project(floor=Floor(0.0, 0.3))
    text, warning = solve_estimate(project, _mesh(200_000, 120_000))
    assert warning and "완전 고정" in text and "300,000" in text
    project.floor = None
    assert not solve_estimate(project, _mesh(200_000, 120_000))[1]


def test_heat_has_one_unknown_per_node_and_a_leaning_wall_is_contact():
    project = Project(analysis=AnalysisKind.THERMAL)
    assert "미지수 12,500개" in solve_estimate(project, _mesh(12_500, 6_500))[0]
    project = Project(walls=[Wall(0, 0.0, attached=False)])
    assert "접촉" in solve_estimate(project, _mesh(12_500, 6_500))[0]
    assert "계산할 수 없습니다" in solve_estimate(project, _mesh(200_000, 120_000))[0]
    project.walls[0].attached = True  # fastened: no contact to solve
    assert not solve_estimate(project, _mesh(200_000, 120_000))[1]


def test_the_advice_fits_the_mesh_as_it_is_set():
    """Never 'lower the quality' when it is at its lowest already."""
    project = Project(floor=Floor(0.0, 0.3), mesh_quality="coarse")
    text, _ = solve_estimate(project, _mesh(200_000, 120_000))
    assert "품질을 한 단계 낮추" not in text and "꺼 보세요" in text
    project.mesh_quality = "normal"
    assert "품질을 한 단계 낮추" in solve_estimate(project, _mesh(200_000, 120_000))[0]


def test_a_wall_to_lean_on_is_a_contact_run_too():
    from kstruct.model import Wall

    mesh = _mesh(30_000, 18_000)
    project = Project(floor=Floor())
    floor = solve_estimate(project, mesh)
    project.floor, project.walls = None, [Wall(axis=0, position=0.0, side=1)]
    assert solve_estimate(project, mesh) == floor
    project.walls[0].attached = True  # holds like a fixture: nothing to iterate
    assert solve_estimate(project, mesh) != floor


def test_messages_for_a_run_that_is_too_large_or_runs_out_of_memory():
    from kstruct.ui.main_window import friendly_error

    text = friendly_error(TooLarge(1_753_125, LIMIT))
    assert "1,753,125" in text and "300,000" in text and "완전 고정" in text
    text = friendly_error(MemoryError("Unable to allocate 1012. MiB"))
    assert "메모리" in text and "메시 품질" in text and "allocate" not in text
