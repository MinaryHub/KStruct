"""Harmonic (frequency) response: the loads of the active case vary as F·cos(ωt) and the
part answers with u(ω) = Σ φⱼ qⱼ, by mode superposition with modal damping ζ:

    qⱼ = φⱼᵀf / (ωⱼ² − ω² + 2iζωⱼω)

plus the static share of the modes left out (residual vector r = K⁻¹f − Σ φⱼ φⱼᵀf / ωⱼ²),
so that 0 Hz gives the static answer exactly and the truncation error well below the
highest mode used is small. The modes are taken up to well above the sweep's upper end.

For a complex response the worst instant differs from node to node. For a quadratic
measure Q (|u|², von Mises²) of x(t) = A cos ωt + B sin ωt the largest value over a
period is (a+b)/2 + √(((a−b)/2)² + c²) with a = Q(A), b = Q(B), c = Q(A, B), reached at
θ = ½·atan2(2c, a − b) — so the worst stress state of every node is found exactly, and the
verdict uses those states (a conservative envelope over the period).

Thermal loads, bolt preload and imposed displacements are not vibrating loads and are
left out (a displacement support holds still); contacts act bonded, as in the modal
analysis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from kstruct.fem.assembly import SolverError, make_solver, rigid_body_modes
from kstruct.fem.mesh import FEMesh
from kstruct.fem.modal import eigenmodes, modal_system, rigid_modes
from kstruct.fem.static import StaticResult, _load_vector, recover_stress
from kstruct.i18n import tr
from kstruct.model import LoadKind, Material, Project

Progress = Callable[[float, str], None]

SWEEP_POINTS = 240  # evenly spaced frequencies, plus points packed around each resonance
MIN_MODES = 12  # modes taken at least for the superposition
MAX_MODES = 80
MODE_MARGIN = 1.5  # modes are taken up to this times the sweep's upper end
AUTO_MARGIN = 1.2  # without an upper end: sweep to this times the n-th natural frequency
CHUNK = 32  # frequencies evaluated at once (memory: 3N x CHUNK doubles, twice)
# offsets around each natural frequency, in half-power bandwidths (ζ·fⱼ)
PEAK_OFFSETS = np.array([-6, -3, -2, -1.5, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2, 3, 6])


def _worst_over_period(a: np.ndarray, b: np.ndarray, c: np.ndarray):
    """Largest value of a·cos²θ + 2c·sinθcosθ + b·sin²θ and the θ where it occurs."""
    half = (a - b) / 2
    peak = (a + b) / 2 + np.sqrt(half**2 + c**2)
    return peak, 0.5 * np.arctan2(2 * c, a - b)


def _vm_form(s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Bilinear form of von Mises² for two stress states (…, 6), so vm² = form(s, s)."""
    d = lambda x, i, j: x[..., i] - x[..., j]  # noqa: E731
    return 0.5 * (
        d(s, 0, 1) * d(t, 0, 1) + d(s, 1, 2) * d(t, 1, 2) + d(s, 2, 0) * d(t, 2, 0)
    ) + 3 * (s[..., 3] * t[..., 3] + s[..., 4] * t[..., 4] + s[..., 5] * t[..., 5])


@dataclass
class HarmonicResult:
    mesh: FEMesh
    materials: dict[int, Material]
    damping: float  # modal damping ratio ζ
    natural: np.ndarray  # (m,) Hz, the modes used
    frequencies: np.ndarray  # (F,) Hz, the sweep
    displacement: np.ndarray  # (F,) largest displacement amplitude in the model, mm
    stress: np.ndarray  # (F,) largest von Mises amplitude, MPa
    utilisation: np.ndarray  # (F,) largest von Mises / strength (picks the worst frequency)
    governing: float  # Hz, the frequency the verdict is taken at
    static_displacement: float  # largest displacement under the loads held still, mm
    # superposition data: basis vectors (modes, then the residual) and their stresses
    _omega2: np.ndarray = field(repr=False, default=None)
    _p: np.ndarray = field(repr=False, default=None)
    _basis: np.ndarray = field(repr=False, default=None)  # (3N, m+1)
    _stress: np.ndarray = field(repr=False, default=None)  # (6N, m+1)
    _system: object = field(repr=False, default=None)
    _force: np.ndarray = field(repr=False, default=None)

    @property
    def range(self) -> tuple[float, float]:
        return float(self.frequencies[0]), float(self.frequencies[-1])

    def coefficients(self, freq) -> np.ndarray:
        """(m+1,) or (m+1, F) complex weights of the basis vectors at freq (Hz)."""
        w = 2 * np.pi * np.atleast_1d(np.asarray(freq, dtype=float))
        wj = np.sqrt(self._omega2)[:, None]
        q = self._p[:, None] / (self._omega2[:, None] - w**2 + 2j * self.damping * wj * w)
        q = np.vstack([q, np.ones((1, len(w)))])
        return q[:, 0] if np.ndim(freq) == 0 else q

    def amplification(self, freq: float) -> float:
        """Largest displacement amplitude at freq over the static one (dynamic factor)."""
        if self.static_displacement <= 0:
            return 0.0
        return float(np.interp(freq, self.frequencies, self.displacement)) / (
            self.static_displacement
        )

    def peaks(self) -> list[float]:
        """Natural frequencies inside the sweep (where the response peaks)."""
        lo, hi = self.range
        return [float(f) for f in self.natural if lo <= f <= hi]

    def state(self, freq: float) -> StaticResult:
        """The response at freq as a static result. Displacement: one instant, the one
        at which the node that moves most is furthest out (a consistent deformed shape;
        near resonance the motion is a quarter period behind the load, and taking every
        node at its own worst instant flipped neighbours' signs). Stress: every node at
        its own worst instant (largest von Mises over the period), the sign chosen so the
        larger principal stress is tensile (a reversed load reaches both). Reactions are
        the amplitudes of the support forces per axis."""
        q = self.coefficients(float(freq))
        n = self.mesh.n_nodes
        u = (self._basis @ q).reshape(n, 3)
        ur, ui = u.real, -u.imag  # x(t) = Re(u e^{iωt}) = ur cos ωt + ui sin ωt
        amp, theta = _worst_over_period(
            np.einsum("ij,ij->i", ur, ur),
            np.einsum("ij,ij->i", ui, ui),
            np.einsum("ij,ij->i", ur, ui),
        )
        t = theta[int(np.argmax(amp))]
        disp = ur * np.cos(t) + ui * np.sin(t)
        s = (self._stress @ q).reshape(n, 6)
        sr, si = s.real, -s.imag
        _, theta = _worst_over_period(_vm_form(sr, sr), _vm_form(si, si), _vm_form(sr, si))
        stress = sr * np.cos(theta)[:, None] + si * np.sin(theta)[:, None]
        T = stress[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(n, 3, 3)
        principal = np.linalg.eigvalsh(T)
        stress[principal[:, 0] + principal[:, 2] < 0] *= -1
        result = StaticResult(
            mesh=self.mesh,
            materials=self.materials,
            displacement=disp,
            stress=stress,
            reactions=self._reactions(u.ravel(), float(freq)),
            applied_load=np.abs(self._force.reshape(-1, 3).sum(axis=0)),
        )
        result.harmonic = self
        result.harmonic_frequency = float(freq)
        return result

    def _reactions(self, u: np.ndarray, freq: float) -> list[np.ndarray]:
        """Amplitude of each support's force per axis: what the constrained DOFs need
        to stay in balance with the elastic and inertia forces, (K − ω²M)u − f."""
        sysm = self._system
        c = sysm.constraints
        w2 = (2 * np.pi * freq) ** 2
        residual = sysm.K @ u - w2 * (sysm.M @ u) - self._force
        out = []
        for dofs, equations in zip(c.fixture_dofs, c.fixture_equations, strict=True):
            r = np.zeros(3, dtype=complex)
            np.add.at(r, dofs % 3, residual[dofs])
            if len(equations):
                r += c.penalty_forces(u.real, equations, sysm.scale)
                r += 1j * c.penalty_forces(u.imag, equations, sysm.scale)
            out.append(np.abs(r))
        for i, Ks in c.springs:
            out[i] = np.abs((Ks @ u).reshape(-1, 3).sum(axis=0))
        return out


def sweep(f_lo: float, f_hi: float, natural: np.ndarray, damping: float, extra=()) -> np.ndarray:
    """Evenly spaced frequencies plus points packed around each resonance inside."""
    points = [np.linspace(f_lo, f_hi, SWEEP_POINTS)]
    width = max(damping, 1e-3)
    for f in natural:
        points.append(f * (1 + width * PEAK_OFFSETS))
    points.append(np.asarray(extra, dtype=float))
    f = np.unique(np.concatenate(points))
    return f[(f >= f_lo) & (f <= f_hi)]


def _shaken(project: Project) -> Project:
    """The project with the loads that swing: gravity is a steady force, so it takes no
    part in the vibration (it is in the project of every model opened in the window)."""
    loads = [ld for ld in project.loads if ld.kind != LoadKind.GRAVITY]
    return replace(project, cases=[replace(project.case, loads=loads)], active_case=0)


def solve_harmonic(
    project: Project,
    mesh: FEMesh,
    materials: dict[int, Material],
    progress: Progress | None = None,
) -> StaticResult:
    """The worst state over the sweep; the whole response is in `result.harmonic`."""
    from kstruct.fem.carried import analysis_project

    project = analysis_project(project)
    report = progress or (lambda frac, msg: None)
    from kstruct.fem.floor import touches_floor

    if not project.fixtures and not touches_floor(project, mesh):
        raise SolverError("unstable")
    zeta = float(project.damping_ratio)
    f_lo, f_hi = (float(v) for v in project.harmonic_range)

    report(0.05, tr("강성·질량 행렬 조립 중"))
    system = modal_system(project, mesh, materials)
    free = system.free
    f = _load_vector(_shaken(project), mesh, materials)
    if not np.any(f):
        raise SolverError(
            tr(
                "진동시킬 하중이 없습니다. 4단계에서 흔들리는 하중을 넣어 주세요(자중은 일정한 "
                "힘이라 흔들지 않습니다)."
            )
        )

    report(0.15, tr("정적 변형 계산 중"))
    solve = make_solver(system.Kf.tocsr(), rigid_body_modes(mesh.nodes)[free])
    u_static = np.zeros(len(f))
    u_static[free] = solve(f[free])
    size = np.ptp(mesh.nodes, axis=0).max()
    if np.abs(u_static).max() > 1e3 * size:
        raise SolverError("unstable")

    report(0.3, tr("고유진동수 계산 중"))
    k = max(MIN_MODES, project.n_modes)
    while True:
        omega2, phi = eigenmodes(system, mesh, k)
        natural = np.sqrt(np.clip(omega2, 0, None)) / (2 * np.pi)
        if np.any(rigid_modes(system, mesh, omega2, phi)):
            raise SolverError("unstable")
        top = f_hi if f_hi > 0 else AUTO_MARGIN * natural[min(project.n_modes, len(natural)) - 1]
        if natural[-1] >= MODE_MARGIN * top or k >= MAX_MODES or len(natural) < k:
            break
        k = min(2 * k, MAX_MODES)
    if f_hi <= 0:
        f_hi = top
    if f_hi <= f_lo:
        raise SolverError(tr("진동수 범위가 잘못되었습니다. 최대가 최소보다 커야 합니다."))

    report(0.55, tr("응답 합성 중"))
    n_dof = len(f)
    m = len(omega2)
    basis = np.zeros((n_dof, m + 1))
    basis[free, :m] = phi
    p = phi.T @ f[free]
    basis[:, m] = u_static - basis[:, :m] @ (p / omega2)  # static share of the other modes
    stress = np.empty((mesh.n_nodes * 6, m + 1))
    for j in range(m + 1):
        stress[:, j] = recover_stress(mesh, materials, basis[:, j]).ravel()
        report(0.55 + 0.25 * (j + 1) / (m + 1), tr("응답 합성 중"))

    extra = [project.operating_frequency] if project.operating_frequency > 0 else []
    freqs = sweep(f_lo, f_hi, natural, zeta, extra)
    result = HarmonicResult(
        mesh=mesh,
        materials=materials,
        damping=zeta,
        natural=natural,
        frequencies=freqs,
        displacement=np.zeros(len(freqs)),
        stress=np.zeros(len(freqs)),
        utilisation=np.zeros(len(freqs)),
        governing=0.0,
        static_displacement=float(np.linalg.norm(u_static.reshape(-1, 3), axis=1).max()),
        _omega2=omega2,
        _p=p,
        _basis=basis,
        _stress=stress,
        _system=system,
        _force=f,
    )

    report(0.85, tr("진동수별 응답 계산 중"))
    capacity = np.ones(mesh.n_nodes)
    for pid, mat in materials.items():
        capacity[mesh.part_nodes(pid)] = mat.yield_strength if mat.ductile else mat.tensile_strength
    n = mesh.n_nodes
    for start in range(0, len(freqs), CHUNK):
        q = result.coefficients(freqs[start : start + CHUNK])
        u = basis @ q  # (3N, F)
        ur, ui = u.real.reshape(n, 3, -1), u.imag.reshape(n, 3, -1)
        amp, _ = _worst_over_period((ur * ur).sum(1), (ui * ui).sum(1), (ur * ui).sum(1))
        s = stress @ q
        sr = np.moveaxis(s.real.reshape(n, 6, -1), 1, -1)
        si = np.moveaxis(s.imag.reshape(n, 6, -1), 1, -1)
        vm2, _ = _worst_over_period(_vm_form(sr, sr), _vm_form(si, si), _vm_form(sr, si))
        vm = np.sqrt(np.maximum(vm2, 0))
        sl = slice(start, start + q.shape[1])
        result.displacement[sl] = np.sqrt(amp.max(axis=0))
        result.stress[sl] = vm.max(axis=0)
        result.utilisation[sl] = (vm / capacity[:, None]).max(axis=0)
    result.governing = float(freqs[int(np.argmax(result.utilisation))])

    report(1.0, tr("완료"))
    return result.state(result.governing)
