"""Material library and standards packs (data lives in resources/*.json).

A standards pack decides which designation a material is shown under (S235JR vs SS235 vs
A36 ...), the default unit system and the target safety factors used for the verdict.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, replace
from enum import Enum
from functools import cache
from importlib import resources

from kstruct.i18n import N_
from kstruct.model import Material, Project

CATEGORY_NAMES = {
    "steel": N_("강"),
    "stainless": N_("스테인리스강"),
    "aluminum": N_("알루미늄"),
    "cast_iron": N_("주철"),
    "titanium": N_("티타늄"),
    "copper": N_("구리 합금"),
    "plastic": N_("플라스틱"),
    "wood": N_("나무"),
}


@dataclass(frozen=True)
class StandardPack:
    id: str
    label: str
    names: str
    units: str  # "SI" or "US"
    target_ductile: float
    target_brittle: float
    target_buckling: float
    fatigue: str
    references: tuple[str, ...]

    def material_name(self, material: Material) -> str:
        return material.designations.get(self.names) or material.name

    def target(self, material: Material) -> float:
        return self.target_ductile if material.ductile else self.target_brittle


def _read(name: str) -> dict:
    return json.loads(resources.files("kstruct.resources").joinpath(name).read_text("utf-8"))


def material_from_record(m: dict) -> Material:
    """Material from the materials.json record format (everyday units: kg/m³, J/kg·K)."""
    return Material(
        id=m["id"],
        name=m["ko"],
        category=m["category"],
        youngs_modulus=float(m["E"]),
        poisson_ratio=float(m["nu"]),
        density=float(m["density"]) * 1e-12,  # kg/m³ -> t/mm³
        yield_strength=float(m["yield"]),
        tensile_strength=float(m["uts"]),
        thermal_expansion=float(m.get("alpha", 0.0)),
        thermal_conductivity=float(m.get("k", 0.0)),  # W/(m·K) == N/(s·K) in mm-N-s units
        conductivity_table=tuple((float(t), float(k)) for t, k in m["k_table"])
        if m.get("k_table")
        else None,
        specific_heat=float(m.get("cp", 0.0)) * 1e6,  # J/(kg·K) -> mm²/(s²·K)
        fatigue_limit=m.get("fatigue"),
        max_service_temperature=m.get("tmax"),
        ductile=bool(m["ductile"]),
        compressive_strength=m.get("ucs"),
        tangent_modulus=m.get("Et"),
        designations=dict(m.get("names", {})),
    )


def material_record(m: Material) -> dict:
    """Inverse of material_from_record (what the project file and user library store)."""
    return {
        "id": m.id,
        "ko": m.name,
        "category": m.category,
        "E": m.youngs_modulus,
        "nu": m.poisson_ratio,
        "density": m.density * 1e12,
        "yield": m.yield_strength,
        "uts": m.tensile_strength,
        "alpha": m.thermal_expansion,
        "k": m.thermal_conductivity,
        "k_table": [list(p) for p in m.conductivity_table] if m.conductivity_table else None,
        "cp": m.specific_heat * 1e-6,
        "fatigue": m.fatigue_limit,
        "tmax": m.max_service_temperature,
        "ductile": m.ductile,
        "ucs": m.compressive_strength,
        "Et": m.tangent_modulus,
        "names": dict(m.designations),
    }


def new_material_id() -> str:
    return f"user_{uuid.uuid4().hex[:8]}"


@cache
def materials() -> dict[str, Material]:
    """Built-in material library."""
    return {m["id"]: material_from_record(m) for m in _read("materials.json")["materials"]}


@cache
def _grades(names: str) -> dict[str, Material]:
    """Built-in materials whose equivalent under another country's standard has other
    guaranteed strengths (S355 has 355 MPa, SM490A 325, A572 Gr.50 345): with that pack
    chosen the user reads that name, so its values apply ("grades" in materials.json)."""
    return {
        m["id"]: material_from_record({**m, **m["grades"][names]})
        for m in _read("materials.json")["materials"]
        if names in m.get("grades", {})
    }


def project_materials(project: Project | None) -> dict[str, Material]:
    """Built-in materials, with the strengths of the grade the project's standards pack
    names, plus the project's own (user-defined) ones."""
    out = dict(materials())
    if project is not None:
        out.update(_grades(pack(project.standard).names))
        out.update(project.custom_materials)
    return out


def common_materials() -> list[tuple[str, str]]:
    """(material id, everyday name) of the materials offered as one-click choices."""
    return [(m["id"], m["label"]) for m in _read("material_search.json")["common"]]


def _plain(text: str) -> str:
    """Letters and digits only, in lower case: "SS 400", "ss-400" and "SS400" agree."""
    return "".join(c for c in text.casefold() if c.isalnum())


def search_materials(project: Project | None, text: str) -> list[Material]:
    """Materials whose names match what was typed: any country's designation, the plain
    name (in either language) or an everyday word (material_search.json). Every typed
    word has to match; names that begin with the text come first."""
    from kstruct.i18n import tr_data

    words = [w for w in (_plain(w) for w in text.split()) if w]
    if not words:
        return []
    whole = _plain(text)
    everyday = _read("material_search.json")["words"]
    scored = []
    for order, m in enumerate(project_materials(project).values()):
        category = CATEGORY_NAMES.get(m.category, "")
        names = [*m.designations.values(), *everyday.get(m.id, ()), m.name, tr_data(m.name)]
        plain = [_plain(n) for n in (*names, category, tr_data(category))]
        if whole in plain:
            score = 0
        elif any(n.startswith(whole) for n in plain):
            score = 1
        elif all(any(w in n for n in plain) for w in words) or any(whole in n for n in plain):
            score = 2
        else:
            continue
        scored.append((score, order, m))
    return [m for _, _, m in sorted(scored, key=lambda t: t[:2])]


def part_materials(project: Project) -> dict[int, Material]:
    """The material of every part, by part id, as the solvers take it. A part with a mass
    entered by hand (Part.mass, kg) gets its material with the density that gives exactly
    that mass for its volume (so its weight and inertia are what the user said)."""
    from dataclasses import replace

    mats = project_materials(project)
    out = {}
    for p in project.parts:
        m = mats[p.material_id]
        if p.mass is not None and p.mass > 0:
            from kstruct.geometry.assembly import volume

            vol = volume(p.shape)  # mm³
            if vol > 0:
                m = replace(m, density=p.mass * 1e-3 / vol)  # kg -> t per mm³
        out[p.id] = m
    return out


@cache
def packs() -> dict[str, StandardPack]:
    return {
        p["id"]: StandardPack(
            id=p["id"],
            label=p["label"],
            names=p["names"],
            units=p["units"],
            target_ductile=p["targets"]["ductile"],
            target_brittle=p["targets"]["brittle"],
            target_buckling=p["targets"].get("buckling", 3.0),
            fatigue=p["fatigue"],
            references=tuple(p["references"]),
        )
        for p in _read("standards.json")["packs"]
    }


def pack(pack_id: str) -> StandardPack:
    return packs().get(pack_id) or packs()[_read("standards.json")["default"]]


TARGET_KEYS = ("ductile", "brittle", "buckling")


def effective_pack(project: Project) -> StandardPack:
    """The project's standards pack with its own recommended safety factors applied."""
    base = pack(project.standard)
    o = project.target_overrides or {}
    return replace(
        base,
        target_ductile=float(o.get("ductile", base.target_ductile)),
        target_brittle=float(o.get("brittle", base.target_brittle)),
        target_buckling=float(o.get("buckling", base.target_buckling)),
    )


class Verdict(Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


def verdict(safety_factor: float, target: float) -> Verdict:
    if safety_factor >= target:
        return Verdict.OK
    if safety_factor >= 1.0:
        return Verdict.WARN
    return Verdict.FAIL
