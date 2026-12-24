"""Typed input with units and arithmetic: "10 kN", "2 in", "=1500*9.81", "(30+12)/2 mm",
and "100 kg" for a force (the weight of that mass).

`parse(text, unit)` returns the value in `unit` (the unit the input box shows). A unit
typed after the number is converted when it measures the same thing (length, force, …);
a unit of another kind, an unknown unit or anything that is not plain arithmetic is
rejected with ValueError. Units may be written the way people type them: "KN", "Mpa",
"N*m", "㎜", "℃". The arithmetic is evaluated from the syntax tree (numbers, + − × ÷,
powers, parentheses), never with eval.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import unicodedata

# unit -> (kind, factor to the kind's base unit, offset): base = value * factor + offset
_UNITS: dict[str, tuple[str, float, float]] = {}
# lower-case spelling -> unit, for "KN" or "mpa"
_LOOSE: dict[str, str] = {}
# small letters that mean something else than the capital: milli, not mega, and a "k"
# that is only the start of "kN"
_STRICT = {"k", "M", "mPa", "mN"}


def _canonical(unit: str) -> str:
    """One spelling per unit: ㎜ -> mm, ² -> 2, N*m and N.m -> N·m."""
    unit = unicodedata.normalize("NFKC", unit).replace("^", "")
    return re.sub(r"[*.⋅•∙]", "·", re.sub(r"\s+", "", unit))


def _known(unit: str) -> str | None:
    """The unit of the table a typed one means, or None."""
    unit = _canonical(unit)
    if unit in _UNITS:
        return unit
    return None if unit in _STRICT else _LOOSE.get(unit.lower())


def _add(kind: str, factor: float, *names: str, offset: float = 0.0) -> None:
    for name in map(_canonical, names):
        _UNITS[name] = (kind, factor, offset)
        _LOOSE.setdefault(name.lower(), name)


_IN, _LBF = 25.4, 4.4482216152605
_add("length", 1.0, "mm")
_add("length", 10.0, "cm")
_add("length", 1000.0, "m")
_add("length", 1e-3, "µm", "um")
_add("length", _IN, "in", "inch", '"')
_add("length", 12 * _IN, "ft")
_add("force", 1.0, "N")
_add("force", 1e3, "kN")
_add("force", 1e6, "MN")
_add("force", _LBF, "lbf")
_add("force", 1000 * _LBF, "kip")
_add("force", 9.80665, "kgf")
_add("force", 9806.65, "tf", "tonf")
# a mass typed where a force is asked for means its weight ("100 kg" on a shelf)
_WEIGHTS = {"kg": 9.80665, "t": 9806.65, "ton": 9806.65, "g": 9.80665e-3, "lb": _LBF}
_add("mass", 1.0, "kg")
_add("mass", 1e-3, "g")
_add("mass", 1e3, "t", "ton")
_add("mass", 0.45359237, "lb")
_add("stress", 1.0, "MPa", "N/mm²")
_add("stress", 1e-6, "Pa")
_add("stress", 1e-3, "kPa")
_add("stress", 1e3, "GPa")
_add("stress", 0.1, "bar")
_add("stress", 1 / 145.03773773, "psi")
_add("stress", 1000 / 145.03773773, "ksi")
_add("stress", 0.0980665, "kgf/cm²")
_add("stress", 9.80665, "kgf/mm²")
_add("temperature", 1.0, "°C", "C", "degC")
_add("temperature", 5 / 9, "°F", "F", "degF", offset=-32 * 5 / 9)
_add("temperature", 1.0, "K", offset=-273.15)
_add("torque", 1.0, "N·mm", "Nmm")
_add("torque", 1e3, "N·m", "Nm")
_add("torque", 1e6, "kN·m", "kNm")
_add("torque", 98.0665, "kgf·cm")
_add("torque", 9806.65, "kgf·m")
_add("torque", _LBF * _IN, "lbf·in", "lbfin", "lb·in", "in·lb")
_add("torque", _LBF * 12 * _IN, "lbf·ft", "lbfft", "lb·ft", "ft·lb")
_add("stiffness", 1.0, "N/mm")
_add("stiffness", 1e-3, "N/m")
_add("stiffness", 1e3, "kN/mm")
_add("stiffness", _LBF / _IN, "lbf/in")
_add("frequency", 1.0, "Hz")
_add("frequency", 1e3, "kHz")
_add("frequency", 1 / 60, "rpm")
_add("time", 1.0, "s", "sec")
_add("time", 60.0, "min")
_add("time", 3600.0, "h")
_add("power", 1.0, "W")
_add("power", 1e3, "kW")

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
# what a plain expression is made of (no names, no hexadecimal numbers)
_PLAIN = re.compile(r"[0-9.eE+\-*/() ]+")


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    raise ValueError("not arithmetic")


def _commas(text: str) -> str:
    """Thousands separators out ("1,500"), a decimal comma to a point ("0,5")."""
    text = re.sub(
        r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3})+(?![\d,])", lambda m: m[0].replace(",", ""), text
    )
    return re.sub(r"(?<![\d.,])(\d+),(\d+)(?![\d.,])", r"\1.\2", text)


def arithmetic(text: str) -> float:
    """Value of a plain arithmetic expression (× and ÷ accepted, commas as thousands)."""
    text = unicodedata.normalize("NFKC", text).replace("\u2212", "-")  # minus sign
    text = _commas(text.replace("×", "*").replace("÷", "/").replace("^", "**")).strip()
    text = re.sub(r"(?<![\w.])0+(?=\d)", "", text)  # "0500" is 500, not a syntax error
    if not _PLAIN.fullmatch(text):
        raise ValueError("not arithmetic")
    try:
        value = _evaluate(ast.parse(text, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError) as e:
        raise ValueError(str(e)) from e
    if isinstance(value, complex) or not math.isfinite(value):
        raise ValueError("not a number")
    return value


def convert(value: float, source: str, target: str, difference: bool = False) -> float:
    """value in unit `source` expressed in unit `target` (same kind of quantity).
    `difference`: a temperature change, which has no zero point (18 °F more = 10 °C more).
    """
    if _canonical(source) == _canonical(target):
        return value
    source, target = _known(source) or source, _known(target) or target
    if source in _WEIGHTS and _UNITS.get(target, ("",))[0] == "force":
        return value * _WEIGHTS[source] / _UNITS[target][1]
    if source not in _UNITS or target not in _UNITS:
        raise ValueError(f"unknown unit {source!r} or {target!r}")
    kind_s, f_s, o_s = _UNITS[source]
    kind_t, f_t, o_t = _UNITS[target]
    if kind_s != kind_t:
        raise ValueError(f"{source} is not a {kind_t}")
    if difference:
        o_s = o_t = 0.0
    return (value * f_s + o_s - o_t) / f_t


def parse(text: str, unit: str = "", difference: bool = False) -> float:
    """Number typed into a box that shows `unit` ("" for a plain number)."""
    text = text.strip()
    if text.startswith("="):
        text = text[1:]
    try:
        return arithmetic(text)  # no unit ("1e2" is a number, not 1 of unit "e2")
    except ValueError:
        pass
    # the longest ending that is a unit after something that is a number
    for i in range(1, len(text)):
        typed = text[i:]
        if typed[0].isspace() or not (
            _known(typed) or (unit and _canonical(typed) == _canonical(unit))
        ):
            continue
        try:
            value = arithmetic(text[:i])
        except ValueError:
            continue
        return convert(value, typed, unit, difference)
    raise ValueError(f"cannot read {text!r}")
