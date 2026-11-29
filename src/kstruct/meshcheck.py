"""Mesh convergence check: solve the same load case again on the next finer mesh and say
how much the numbers the verdict rests on moved. A change of a few percent means the
mesh is fine enough; more means the answer still depends on the mesh.

The governing safety factor is compared (for ductile parts it excludes the stress
singularities, whose peak keeps growing with every refinement and means nothing), and
the largest displacement.
"""

from __future__ import annotations

from dataclasses import dataclass

from kstruct.fem.mesh import MESH_PRESETS

SENSITIVE = 0.05  # relative change above which the result is called mesh-dependent
ORDER = list(MESH_PRESETS)


def finer(quality: str) -> str | None:
    """The next finer mesh preset, None for the finest."""
    i = ORDER.index(quality)
    return ORDER[i + 1] if i + 1 < len(ORDER) else None


@dataclass
class MeshCheck:
    quality: str  # the mesh the result was solved on
    finer: str  # the mesh it was checked against
    elements: tuple[int, int]
    fos: tuple[float, float]  # governing safety factor, current / finer
    disp: tuple[float, float]  # largest displacement (mm)
    singular_peak: tuple[float, float] | None  # raw peak stress where it is singular

    @staticmethod
    def change(pair: tuple[float, float]) -> float:
        a, b = pair
        return (b - a) / a if a else 0.0

    @property
    def sensitive(self) -> bool:
        return max(abs(self.change(self.fos)), abs(self.change(self.disp))) > SENSITIVE


def compare(quality, finer_quality, mesh, finer_mesh, summary, finer_summary) -> MeshCheck:
    peak = None
    if any(p.hotspot_stress is not None for p in summary.parts):
        peak = (
            max(p.max_stress for p in summary.parts),
            max(p.max_stress for p in finer_summary.parts),
        )
    return MeshCheck(
        quality,
        finer_quality,
        (len(mesh.tets), len(finer_mesh.tets)),
        (summary.governing_fos, finer_summary.governing_fos),
        (summary.max_disp, finer_summary.max_disp),
        peak,
    )
