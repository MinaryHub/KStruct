"""Harmonic (frequency) response against the exact solution of a bar vibrating along its
axis: fixed at x = 0, a force F cos ωt at x = L, ν = 0 so the bar is truly one-dimensional.

Undamped: u(L) = F tan(kL) / (EA k), k = ω/c, c = √(E/ρ); natural frequencies
(2n−1)c/4L. With modal damping ζ the exact response is the modal series
u(L) = Σₙ F/(ρAL/2) / (ωₙ² − ω² + 2iζωₙω), the modes being sin((2n−1)πx/2L).
"""

import numpy as np
import pytest

from kstruct import standards
from kstruct.fem import generate_mesh, solve_static
from kstruct.fem.harmonic import _vm_form, _worst_over_period, solve_harmonic, sweep
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import (
    AnalysisKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Load,
    LoadKind,
    Material,
    Part,
    Project,
)
from kstruct.report.summary import summarize

E, RHO, L, A = 210_000.0, 7.85e-9, 200.0, 100.0
C = np.sqrt(E / RHO)
F1 = C / (4 * L)  # first axial natural frequency, ~6.47 kHz
PRESSURE = 10.0  # MPa on the 10 x 10 end: F = 1000 N
FORCE = PRESSURE * A
BAR = Material("bar", "bar", "steel", E, 0.0, RHO, 235.0, 360.0)


def _project(damping: float, upper: float) -> Project:
    shape = _box(0, 0, 0, L, 10, 10)
    project = Project(parts=[Part(0, "bar", shape, "bar")])
    project.analysis = AnalysisKind.HARMONIC
    # rollers on three faces: x held at the root, no bending, free lateral contraction
    project.fixtures = [
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(shape, (0, 5, 5)))]),
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(shape, (L / 2, 0, 5)))]),
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(shape, (L / 2, 5, 0)))]),
    ]
    project.loads = [
        Load(LoadKind.PRESSURE, [FaceRef(0, face_at(shape, (L, 5, 5)))], magnitude=-PRESSURE)
    ]
    project.damping_ratio = damping
    project.harmonic_range = (0.0, upper)
    return project


@pytest.fixture(scope="module")
def bar():
    project = _project(1e-6, 3 * F1)
    mesh = generate_mesh(project, "normal")
    return project, mesh, solve_harmonic(project, mesh, {0: BAR})


def _tip(mesh, state) -> float:
    tip = np.flatnonzero(np.isclose(mesh.nodes[:, 0], L))
    return float(np.abs(state.displacement[tip, 0]).mean())


def test_natural_frequencies_of_the_bar(bar):
    _, _, result = bar
    axial = [(2 * n - 1) * F1 for n in (1, 2, 3)]
    found = [f for f in result.harmonic.natural if min(abs(f / a - 1) for a in axial) < 1e-3]
    assert len(found) == 3


@pytest.mark.parametrize("ratio", [0.3, 0.5, 0.8, 1.5, 2.5])
def test_undamped_tip_amplitude_matches_the_wave_solution(bar, ratio):
    _, mesh, result = bar
    k = 2 * np.pi * ratio * F1 / C
    exact = abs(FORCE * np.tan(k * L) / (E * A * k))
    assert _tip(mesh, result.harmonic.state(ratio * F1)) == pytest.approx(exact, rel=2e-3)


def test_support_force_is_amplified_like_the_wave_solution(bar):
    _, _, result = bar
    k = 2 * np.pi * 0.5 * F1 / C
    reaction = result.harmonic.state(0.5 * F1).reactions[0]
    assert reaction[0] == pytest.approx(FORCE / np.cos(k * L), rel=1e-3)


def test_zero_frequency_is_the_static_solution(bar):
    project, mesh, result = bar
    static = solve_static(project, mesh, {0: BAR})
    still = result.harmonic.state(0.0)
    assert np.abs(still.displacement).max() == pytest.approx(
        np.abs(static.displacement).max(), rel=1e-9
    )
    assert still.von_mises.max() == pytest.approx(static.von_mises.max(), rel=1e-6)
    assert result.harmonic.amplification(0.0) == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("ratio", [0.8, 1.0, 1.2])
def test_damped_response_matches_the_modal_series(ratio):
    zeta = 0.02
    project = _project(zeta, 1.5 * F1)
    mesh = generate_mesh(project, "coarse")
    h = solve_harmonic(project, mesh, {0: BAR}).harmonic
    w = 2 * np.pi * ratio * F1
    n = np.arange(1, 200_001)
    wn = (2 * n - 1) * np.pi * C / (2 * L)
    exact = abs(np.sum(FORCE / (RHO * A * L / 2) / (wn**2 - w**2 + 2j * zeta * wn * w)))
    assert _tip(mesh, h.state(ratio * F1)) == pytest.approx(exact, rel=5e-3)
    if ratio == 1.0:  # resonance: about 1/(2ζ) times the first mode's static share
        assert h.amplification(F1) == pytest.approx(8 / np.pi**2 / (2 * zeta), rel=0.02)


def test_the_verdict_is_taken_at_resonance_with_reversed_fatigue(bar):
    project, mesh, _ = bar
    project = _project(0.02, 1.5 * F1)
    result = solve_harmonic(project, mesh, {0: BAR})
    h = result.harmonic
    assert result.harmonic_frequency == h.governing
    assert abs(h.governing / F1 - 1) < 0.02  # the resonance peak
    summary = summarize(project, result, standards.effective_pack(project))
    assert summary.fatigue is not None  # vibration is a fully reversed load
    assert summary.notes[0].startswith("진동 응답")
    assert "공진" in summary.notes[1] and "1차" in summary.notes[1]
    # 25 x the static 10 MPa is beyond the 235 MPa yield
    assert summary.governing_fos < 1.0


def test_sweep_packs_points_around_resonances():
    f = sweep(0.0, 100.0, np.array([40.0, 250.0]), 0.02, extra=[33.0])
    assert f[0] == 0.0 and f[-1] == 100.0 and 40.0 in f and 33.0 in f
    assert np.all(np.diff(f) > 0)
    assert np.count_nonzero(np.abs(f - 40) < 40 * 0.02) >= 7  # inside the half-power band


def test_worst_instant_over_a_period():
    rng = np.random.default_rng(1)
    A_, B_ = rng.normal(size=(50, 6)), rng.normal(size=(50, 6))
    peak, theta = _worst_over_period(_vm_form(A_, A_), _vm_form(B_, B_), _vm_form(A_, B_))
    t = np.linspace(0, 2 * np.pi, 20_001)
    states = A_[:, None, :] * np.cos(t)[None, :, None] + B_[:, None, :] * np.sin(t)[None, :, None]
    brute = _vm_form(states, states).max(axis=1)
    assert peak == pytest.approx(brute, rel=1e-6)
    at = A_ * np.cos(theta)[:, None] + B_ * np.sin(theta)[:, None]
    assert _vm_form(at, at) == pytest.approx(peak, rel=1e-9)


def test_without_vibrating_loads_it_says_so():
    from kstruct.fem.assembly import SolverError

    project = _project(0.02, 100.0)
    project.loads = []
    mesh = generate_mesh(project, "coarse")
    with pytest.raises(SolverError, match="하중"):
        solve_harmonic(project, mesh, {0: BAR})
