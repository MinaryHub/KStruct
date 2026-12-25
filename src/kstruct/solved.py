"""Solved runs kept while the project is being edited.

Throwing a result away on every change made people solve again after switching the display
unit, or after undoing an edit. A run is kept under a key made of everything its numbers
depend on (`result_key`): when the project comes back to that state (undo, another tab,
a change that only affects the judgement) the result is shown again, judged anew.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass

from kstruct import standards
from kstruct.fem.carried import analysis_project
from kstruct.model import AnalysisKind, Project
from kstruct.project_io import to_document

# document entries no solver reads: judgement, wording and display only
_NOT_SOLVED_WITH = (
    "source_path",
    "standard",
    "units",
    "target_overrides",
    "load_cycle",
    "fatigue_surface",
    "fatigue_reliability",
    "custom_materials",  # the materials in use are in the key themselves
)
_STATIC_ONLY = ("plasticity", "large_deformation")
_HARMONIC_ONLY = ("damping_ratio", "harmonic_range", "operating_frequency")


def result_key(project: Project) -> str | None:
    """Text that is equal for two project states exactly when a run gives the same numbers;
    None when the project cannot be solved as it is (no part, a part without material)."""
    p = analysis_project(project)
    if not p.parts or any(part.material_id is None for part in p.parts):
        return None
    doc = to_document(p)
    for name in _NOT_SOLVED_WITH:
        doc.pop(name, None)
    if p.analysis != AnalysisKind.STATIC:
        for name in _STATIC_ONLY:
            doc.pop(name, None)
    if p.analysis != AnalysisKind.HARMONIC:
        for name in _HARMONIC_ONLY:
            doc.pop(name, None)
    if p.analysis not in (AnalysisKind.MODAL, AnalysisKind.BUCKLING):
        doc.pop("n_modes", None)
    # strength runs solve every load case, the others only the active one
    active = doc.pop("active_case")
    loads = [case["loads"] for case in doc.pop("cases")]
    doc["loads"] = loads if p.analysis == AnalysisKind.STATIC else loads[active]
    try:
        materials = standards.part_materials(p)
    except KeyError:  # a material that is no longer there
        return None
    doc["parts"] = [
        {
            "id": part.id,
            "shape": id(part.base_shape),  # the main window keeps every shape alive
            "placement": list(part.placement),
            "material": repr(materials[part.id]),
        }
        for part in p.parts
    ]
    doc["carried"] = [
        [
            [[x.id, id(x.base_shape), list(x.placement), body.masses[x.id]] for x in body.parts],
            [repr(c) for c in body.connections],
            repr(body.planes),
            repr(body.loads if p.analysis == AnalysisKind.STATIC else body.loads[active]),
        ]
        for body in p.carried
    ]
    return json.dumps(doc, sort_keys=True)


@dataclass(eq=False)
class Run:
    """What one solve gave, before any judgement."""

    mesh: object
    quality: str  # mesh preset it was solved with
    raw: object  # list of StaticResult (one per load case) or the single result
    materials: dict
    previous: dict | None = None  # key numbers of the run before it (comparison line)
    mesh_check: str | None = None  # outcome of the mesh check done on it

    @property
    def weight(self) -> int:
        """Rough size: nodes × stored fields (a strength result is one)."""
        many = len(self.raw) if isinstance(self.raw, list) else 10
        return len(self.mesh.nodes) * many


class SolvedRuns:
    """The last few runs, newest last; big models keep fewer (memory)."""

    KEEP = 4
    MAX_WEIGHT = 2_000_000

    def __init__(self) -> None:
        self._runs: OrderedDict[str, Run] = OrderedDict()

    def __len__(self) -> int:
        return len(self._runs)

    def clear(self) -> None:
        self._runs.clear()

    def put(self, key: str | None, run: Run) -> None:
        if key is None:
            return
        self._runs.pop(key, None)
        self._runs[key] = run
        while len(self._runs) > 1 and (
            len(self._runs) > self.KEEP
            or sum(r.weight for r in self._runs.values()) > self.MAX_WEIGHT
        ):
            self._runs.popitem(last=False)

    def get(self, project: Project | None) -> Run | None:
        if project is None or not self._runs:
            return None
        key = result_key(project)
        if key is None or key not in self._runs:
            return None
        self._runs.move_to_end(key)
        return self._runs[key]
