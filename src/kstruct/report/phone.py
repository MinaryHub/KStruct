"""The result file for the phone (KStruct result viewer for Android, android/).

The phone does not calculate anything: everything it shows, the numbers and the texts,
is worked out here with the same functions as the result panel. The file holds the
surface of the mesh, the fields at its nodes and the texts under the verdict.

Layout (gzip-compressed):
    8 bytes   MAGIC
    uint32    length of the header, little endian
    header    JSON (UTF-8), padded with spaces so that the arrays start at a multiple of 4
    arrays    little endian; the header refers to them as {"at": byte offset within the
              arrays, "n": number of values, "type": "f4" | "u4" | "u1"}

`VERSION` goes up when an older app could no longer read the file rightly; new optional
keys do not need that. The reader is android/app/src/main/assets/viewer/format.js.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kstruct import __version__, i18n, standards
from kstruct.fem.buckling import BucklingResult
from kstruct.fem.carried import analysis_project, part_mass, riding
from kstruct.fem.mesh import FEMesh
from kstruct.fem.modal import ModalResult
from kstruct.fem.static import StaticResult
from kstruct.fem.thermal import ThermalResult
from kstruct.geometry.tessellate import tessellate
from kstruct.i18n import N_, tr, tr_data
from kstruct.model import THERMAL_LOADS, Project, active_project
from kstruct.paths import replacing, with_extension
from kstruct.report import details, fields
from kstruct.report.describe import describe_connection, describe_load, supports
from kstruct.report.summary import factor_text
from kstruct.units import fmt, system_of

SUFFIX = ".ksr"
MAGIC = b"KSTRUCT1"
VERSION = 1
CREASE = 30.0  # degrees between two surface triangles from which their edge is drawn
TICKS = 5  # labels beside the colour bar


@dataclass
class Shown:
    """One result to put into the file: a load case, or the only one there is."""

    result: object
    summary: object
    label: str = ""  # in the list of load cases
    case: int | None = None  # index of the load case; None: all of them (envelope)


class _Arrays:
    """The binary part of the file."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []
        self.size = 0

    def add(self, values, kind: str) -> dict:
        data = np.ascontiguousarray(values, dtype=np.dtype(kind).newbyteorder("<")).tobytes()
        data += b"\0" * (-len(data) % 4)
        ref = {"at": self.size, "n": int(np.size(values)), "type": kind}
        self.parts.append(data)
        self.size += len(data)
        return ref


def export_phone(
    path: str | Path,
    project: Project,
    mesh: FEMesh,
    shown: list[Shown],
    materials: dict,
    overview=None,
    current: int = 0,
    colorblind: bool = False,
    title: str = "",
) -> Path:
    """Write the results in `shown` (all on `mesh`) for the phone; returns the file."""
    path = with_extension(path, SUFFIX)
    arrays = _Arrays()
    surface = _Surface(mesh)
    project = active_project(project)  # hidden parts are not in the result
    carried = analysis_project(project)
    maps: dict[str, dict] = {}
    results = [
        _result(carried, project, surface, run, materials, arrays, maps, colorblind)
        for run in shown
    ]
    name = project.source_path.stem if project.source_path else tr("이름 없는 모델")
    header = {
        "format": "kstruct-result",
        "version": VERSION,
        "app": __version__,
        "language": i18n.language(),
        "title": title or name,
        "date": f"{dt.date.today():%Y-%m-%d}",
        "kind": _kind(shown[0].result),
        "mesh": _mesh(carried, surface, arrays),
        "colors": maps,
        "results": results,
        "current": current,
        "overview": overview.headline if overview is not None else "",
        "disclaimer": tr("참고용 결과입니다. 최종 판단은 자격을 갖춘 기술자가 해야 합니다."),
    }
    text = json.dumps(header, ensure_ascii=False, allow_nan=False).encode()
    text += b" " * (-(len(MAGIC) + 4 + len(text)) % 4)
    with (
        replacing(path) as tmp,
        tmp.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as out,
    ):
        out.write(MAGIC + struct.pack("<I", len(text)) + text)
        for data in arrays.parts:
            out.write(data)
    return path


def read(path: str | Path) -> tuple[dict, callable]:
    """(header, array(ref)) of a file, for the tests."""
    data = gzip.decompress(Path(path).read_bytes())
    if not data.startswith(MAGIC):
        raise ValueError("not a KStruct result file")
    (n,) = struct.unpack_from("<I", data, len(MAGIC))
    start = len(MAGIC) + 4 + n
    header = json.loads(data[len(MAGIC) + 4 : start])

    def array(ref: dict) -> np.ndarray:
        return np.frombuffer(data, "<" + ref["type"], ref["n"], start + ref["at"])

    return header, array


# --- the shape --------------------------------------------------------------------------


class _Surface:
    """The surface of the mesh as flat triangles: each quadratic triangle as four, through
    its mid nodes, so that every value shown is one the solver worked out at a node.

    A corner is one node on one face of a part: nodes on the edge between two faces appear
    once for each, which keeps the edge sharp when the phone smooths the shading."""

    def __init__(self, mesh: FEMesh) -> None:
        self.nodes, tris = np.unique(mesh.tris, return_inverse=True)
        tris = tris.reshape(-1, 6)
        self.points = mesh.nodes[self.nodes]
        _, face = np.unique(
            np.column_stack([mesh.tri_part, mesh.tri_face]), axis=0, return_inverse=True
        )
        face = face.ravel().astype(np.int64)
        keys = face[:, None] * len(self.nodes) + tris
        corners, corner = np.unique(keys, return_inverse=True)
        self.corner_node = corners % len(self.nodes)
        c = corner.reshape(-1, 6)
        # mid nodes: 3 between corners 1 2, 4 between 0 2, 5 between 0 1
        four = np.stack(
            [c[:, [0, 5, 4]], c[:, [5, 1, 3]], c[:, [4, 3, 2]], c[:, [5, 3, 4]]], axis=1
        )
        order = np.argsort(mesh.tri_part, kind="stable")  # part by part
        self.triangles = four[order].reshape(-1, 3)
        self.part = np.repeat(mesh.tri_part[order], 4)
        self.edges = _creases(self.points, tris)


def _creases(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """(n, 2) nodes of the lines to draw: where two neighbouring triangles meet at an
    angle, each edge in two halves through its mid node."""
    a, b, c = (points[tris[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    edges = np.concatenate([tris[:, [0, 1, 5]], tris[:, [1, 2, 3]], tris[:, [0, 2, 4]]])
    owner = np.tile(np.arange(len(tris)), 3)
    order = np.argsort(edges[:, 2], kind="stable")  # the mid node names the edge
    edges, owner = edges[order], owner[order]
    _, first, count = np.unique(edges[:, 2], return_index=True, return_counts=True)
    sharp = count != 2
    pair = first[~sharp]
    cos = np.einsum("ij,ij->i", normal[owner[pair]], normal[owner[pair + 1]])
    keep = np.concatenate([first[sharp], pair[cos < np.cos(np.radians(CREASE))]])
    e = edges[keep]
    return np.concatenate([e[:, [0, 2]], e[:, [2, 1]]])


def _mesh(project: Project, surface: _Surface, arrays: _Arrays) -> dict:
    parts = []
    ids, first, count = np.unique(surface.part, return_index=True, return_counts=True)
    for pid, at, n in zip(ids, first, count, strict=True):
        name = tr_data(project.part(int(pid)).name)
        parts.append({"name": name, "first": int(at), "count": int(n)})
    things = []
    for body in project.carried:
        solids = [tessellate(p.shape) for p in body.parts]
        shift = np.cumsum([0, *(s.n_points for s in solids)])
        points = np.concatenate([np.asarray(s.points) for s in solids])
        faces = [s.faces.reshape(-1, 4)[:, 1:] + k for s, k in zip(solids, shift, strict=False)]
        things.append(
            {
                "name": ", ".join(tr_data(p.name) for p in body.parts),
                "points": arrays.add(points, "f4"),
                "triangles": arrays.add(np.concatenate(faces), "u4"),
            }
        )
    return {
        "points": arrays.add(surface.points, "f4"),
        "corners": arrays.add(surface.corner_node, "u4"),
        "triangles": arrays.add(surface.triangles, "u4"),
        "edges": arrays.add(surface.edges, "u4"),
        "parts": parts,
        "things": things,
    }


# --- the numbers and the texts ----------------------------------------------------------


def _result(
    carried: Project,
    project: Project,
    surface: _Surface,
    run: Shown,
    materials: dict,
    arrays: _Arrays,
    maps: dict,
    colorblind: bool,
) -> dict:
    r, s = run.result, run.summary
    labels = fields.states(r)
    keys = fields.available(r, s)
    states = []
    for i in range(max(1, len(labels))):
        state = i if labels else -1
        moved = fields.displacement(r, state)
        out = {"label": labels[i] if labels else "", "fields": []}
        if not isinstance(r, ThermalResult):
            out["shape"] = arrays.add(moved[surface.nodes], "f4")
            out["scale"] = fields.automatic_scale(r, r.mesh.nodes, state)
            if carried.carried:
                out["things"] = [[float(v) for v in by] for _, by in riding(carried, r.mesh, moved)]
        for key, label in keys:
            values = fields.field(project, r, s, key, state)
            saved = _field(key, label, values, surface, arrays, maps, colorblind)
            if key in ("fos", "vm") and isinstance(r, StaticResult) and r.nonlinear is None:
                _tell_judged(saved, key, values, s, surface)
            out["fields"].append(saved)
        states.append(out)
    number = fields.gauge(project, r, s)
    verdict = getattr(s, "verdict", None)
    return {
        "label": run.label,
        "verdict": verdict.value if verdict is not None else "",
        "headline": s.headline,
        "explanation": s.explanation,
        "gauge": number
        and {
            "value": number[0],
            "target": number[1],
            "text": f"{number[2]} {factor_text(number[0])}",
        },
        "details": details.detail_lines(project, r, s, materials),
        "advice": list(getattr(s, "advice", None) or []),
        "notes": list(s.notes),
        "conditions": _conditions(project, run, materials),
        "states": states,
        "stateTitle": fields.state_title(r),
        "state": len(labels) - 1 if isinstance(r, ThermalResult) and labels else 0,
        "relative": isinstance(r, (ModalResult, BucklingResult)),  # no true size
    }


def _field(key, label, f, surface: _Surface, arrays, maps, colorblind) -> dict:
    cmap = fields.COLORBLIND_MAPS.get(f.cmap, f.cmap) if colorblind else f.cmap
    if cmap not in maps:
        maps[cmap] = arrays.add(_colors(cmap), "u1")
    values = np.asarray(f.values, dtype=float)[surface.nodes]
    lo, hi = f.range()
    marks = []
    for end, pick, text in (("max", np.argmax, tr("최대")), ("min", np.argmin, tr("최소"))):
        if f.extreme in (end, "both"):
            node = int(pick(values))
            marks.append({"node": node, "text": f"{text} {f.text(values[node])}"})
    return {
        "key": key,
        "label": label,
        "title": f.title,
        "unit": f.unit,
        "colors": cmap,
        "range": [float(lo), float(hi)],
        "capped": f.capped,
        "ticks": [f"{v:.3g}" for v in np.linspace(lo, hi, TICKS)],
        "marks": marks,
        "values": arrays.add(values, "f4"),
    }


def _tell_judged(saved: dict, key: str, f, summary, surface: _Surface) -> None:
    """Where the end of a field is a peak that was set aside (a sharp corner, see
    fem/singularity.py), say so and point at the place the verdict rests on. On the phone
    the sentence that explains it is further down the page."""
    part = min(summary.parts, key=lambda p: p.governing_fos / p.target)
    node = np.searchsorted(surface.nodes, part.governing_node)
    if not part.forgiving or part.hotspot_fos is None or not saved["marks"]:
        return
    if node >= len(surface.nodes) or surface.nodes[node] != part.governing_node:
        return  # inside the part
    (peak,) = saved["marks"]
    if peak["node"] == node:
        return
    peak["text"] += tr(" (판정 제외)")
    value = (
        factor_text(part.governing_fos) if key == "fos" else f.text(f.values[part.governing_node])
    )
    saved["marks"].append({"node": int(node), "text": tr("판정한 곳 {value}", value=value)})


def _colors(name: str) -> np.ndarray:
    """256 RGB steps of a colour map."""
    from matplotlib import colormaps

    return np.round(colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def _kind(result) -> str:
    if isinstance(result, ModalResult):
        return tr("진동(고유진동수)")
    if isinstance(result, BucklingResult):
        return tr("좌굴")
    if isinstance(result, ThermalResult):
        return tr("열(온도)")
    if isinstance(result, StaticResult) and result.harmonic is not None:
        return tr("진동 응답")
    return tr("강도")


def _conditions(project: Project, run: Shown, materials: dict) -> list[dict]:
    """What the result was worked out for: [{"title", "items"}]."""
    pack = standards.effective_pack(project)
    us = system_of(project)
    out = [
        (
            N_("재료"),
            [
                f"{tr_data(project.part(pid).name)}: {tr_data(pack.material_name(m))}"
                for pid, m in materials.items()
            ],
        )
    ]
    heat = isinstance(run.result, ThermalResult)
    if not heat:
        out.append((N_("고정"), supports(project)))
    if not isinstance(run.result, ModalResult):
        cases = project.cases if run.case is None else [project.cases[run.case]]
        loads = [
            describe_load(project, ld)
            for case in cases
            for ld in case.loads
            if not heat or ld.kind in THERMAL_LOADS
        ]
        out.append((N_("열 조건") if heat else N_("하중"), loads))
    out.append((N_("부품 연결"), [describe_connection(project, c) for c in project.connections]))
    things = [
        f"{tr_data(p.name)}: {fmt(us, 'mass', part_mass(project, p) or 0.0)}"
        for p in project.parts
        if p.weight_only
    ]
    out.append((N_("올려놓은 물건"), things))
    return [{"title": tr(title), "items": items} for title, items in out if items]
