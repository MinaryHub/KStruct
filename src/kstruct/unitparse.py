"""Typed input with units and arithmetic: "10 kN", "2 in", "=1500*9.81", "(30+12)/2 mm".

`parse(text, unit)` returns the value in `unit` (the unit the input box shows). A unit
typed after the number is converted when it measures the same thing (length, force, …);
a unit of another kind, an unknown unit or anything that is not plain arithmetic is
rejected with ValueError. The arithmetic is evaluated from the syntax tree (numbers,
+ − × ÷, powers, parentheses), never with eval.
"""

from __future__ import annotations

import ast
import math
import operator
import re

# unit -> (kind, factor to the kind's base unit, offset): base = value * factor + offset
_UNITS: dict[str, tuple[str, float, float]] = {}


def _add(kind: str, factor: float, *names: str, offset: float = 0.0) -> None:
    for name in names:
        _UNITS[name] = (kind, factor, offset)


_IN, _LBF = 25.4, 4.4482216152605
_add("length", 1.0, "mm")
_add("length", 10.0, "cm")
_add("length", 1000.0, "m")
_add("length", 1e-3, "µm", "um")
_add("length", _IN, "in", "inch", '"')
_add("length", 12 * _IN, "ft", "'")
_add("force", 1.0, "N")
_add("force", 1e3, "kN")
_add("force", 1e6, "MN")
_add("force", _LBF, "lbf")
_add("force", 1000 * _LBF, "kip")
_add("force", 9.80665, "kgf")
_add("stress", 1.0, "MPa", "N/mm²", "N/mm2")
_add("stress", 1e-6, "Pa")
_add("stress", 1e-3, "kPa")
_add("stress", 1e3, "GPa")
_add("stress", 0.1, "bar")
_add("stress", 1 / 145.03773773, "psi")
_add("stress", 1000 / 145.03773773, "ksi")
_add("temperature", 1.0, "°C", "C", "degC")
_add("temperature", 5 / 9, "°F", "F", "degF", offset=-32 * 5 / 9)
_add("temperature", 1.0, "K", offset=-273.15)
_add("torque", 1.0, "N·mm", "Nmm", "N*mm")
_add("torque", 1e3, "N·m", "Nm", "N*m")
_add("torque", 1e6, "kN·m", "kNm", "kN*m")
_add("torque", 9806.65, "kgf·m", "kgfm", "kgf*m")
_add("torque", 98.0665, "kgf·cm", "kgfcm", "kgf*cm")
_add("torque", _LBF * _IN, "lbf·in", "lbf*in", "lbfin", "in·lbf", "in*lbf")
_add("torque", _LBF * 12 * _IN, "lbf·ft", "lbf*ft", "lbfft", "ft·lbf", "ft*lbf")
_add("stiffness", 1.0, "N/mm")
_add("stiffness", 1e-3, "N/m")
_add("stiffness", 1e3, "kN/mm")
_add("stiffness", _LBF / _IN, "lbf/in")
_add("frequency", 1.0, "Hz")
_add("frequency", 1e3, "kHz")
_add("frequency", 1 / 60, "rpm")
_add("frequency", 1 / (2 * math.pi), "rad/s")
_add("time", 1.0, "s", "sec")
_add("time", 60.0, "min")
_add("time", 3600.0, "h")
_add("power", 1.0, "W")
_add("power", 1e3, "kW")
_add("mass", 1.0, "kg")
_add("mass", 1e-3, "g")
_add("mass", 1e3, "t")
_add("mass", 0.45359237, "lb", "lbs", "lbm")

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
# the number part, then optionally a unit made of letters, symbols and a trailing digit
_SPLIT = re.compile(r"^(?P<expr>.*?)\s*(?P<unit>[A-Za-zµ°\"'][A-Za-zµ°·*/²2]*)?\s*$")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d*)?")
_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d*)?")
_DECIMAL_COMMA = re.compile(r"\d+,\d+")
_MIXED = re.compile(r"^([+-]?)\s*(\d+)([ -])\s*(\d+)\s*/\s*(\d+)$")
_INCHES = ("in", "inch", '"', "ft", "'")
# "1 000" and "12 500.5" (a space, also a fixed-width one, between the thousands)
_SPACED = re.compile(r"(?<![\d.,])[1-9]\d{0,2}(?:[ \u00a0\u2009\u202f]\d{3})+(?![\d,])")
_LEADING_ZEROS = re.compile(r"(?<![\d.,])0+(?=\d)")
_ARITHMETIC = re.compile(r"[\d.,+\-*/×÷^()\s]*(?:[eE][+-]?\d[\d.,+\-*/×÷^()\s]*)*")
_FEET_INCHES = re.compile(
    r"^([+-]?)\s*(\d+(?:\.\d+)?)\s*(?:'|ft)\s*-?\s*(\d.*?)\s*(?:\"|''|inch|in)$"
)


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


def _commas(match: re.Match) -> str:
    """A number with commas: "1,500" has a thousands comma and "1,5" a decimal one
    (dropping it made that 15). Anything else is refused."""
    number = match[0]
    if "," not in number:
        return number
    if _THOUSANDS.fullmatch(number):
        return number.replace(",", "")
    if _DECIMAL_COMMA.fullmatch(number):
        return number.replace(",", ".")
    raise ValueError(f"unclear commas in {number!r}")


def arithmetic(text: str) -> float:
    """Value of a plain arithmetic expression (× and ÷ accepted; "1,500" and "1,5")."""
    if not _ARITHMETIC.fullmatch(text):  # Python also reads 0x10, 1_000 and True
        raise ValueError("not arithmetic")
    text = _SPACED.sub(lambda m: re.sub(r"\s", "", m[0]), text)
    text = _NUMBER.sub(_commas, text)
    text = _LEADING_ZEROS.sub("", text)
    text = text.replace("×", "*").replace("÷", "/").replace("^", "**")
    if not text.strip():
        raise ValueError("empty")
    try:
        tree = ast.parse(text.strip(), mode="eval")
        value = _evaluate(tree)
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError) as e:
        raise ValueError(str(e)) from e
    # a root of a negative number is complex, and "1e400" is infinite
    if isinstance(value, complex) or not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


def _mixed(text: str, unit: str) -> float | None:
    """ "1 1/2", and in inches also "1-1/2" (how drawings write it), as 1.5."""
    match = _MIXED.match(text.strip())
    if match is None or (match[3] == "-" and unit not in _INCHES):
        return None
    if not 0 < int(match[4]) < int(match[5]):
        return None  # no fraction: "1 500/2" is half of 1500
    value = int(match[2]) + int(match[4]) / int(match[5])
    return -value if match[1] == "-" else value


def convert(value: float, source: str, target: str, difference: bool = False) -> float:
    """value in unit `source` expressed in unit `target` (same kind of quantity). With
    `difference` it is a change (a temperature rise): 90 °F is 50 °C, not 32.2 °C."""
    if source == target:
        return value
    if source not in _UNITS or target not in _UNITS:
        raise ValueError(f"unknown unit {source!r} or {target!r}")
    kind_s, f_s, o_s = _UNITS[source]
    kind_t, f_t, o_t = _UNITS[target]
    if kind_s != kind_t:
        raise ValueError(f"{source} is not a {kind_t}")
    if difference:
        return value * f_s / f_t
    return (value * f_s + o_s - o_t) / f_t


def parse(text: str, unit: str = "", difference: bool = False) -> float:
    """Number typed into a box that shows `unit` ("" for a plain number)."""
    text = text.strip().replace("\u2212", "-")  # the real minus sign, pasted from a text
    formula = text.startswith("=")
    if formula:
        text = text[1:]
    elif (value := _mixed(text, unit)) is not None:
        return value
    try:
        return arithmetic(text)  # no unit ("1e2" is a number, not 1 of unit "e2")
    except ValueError:
        pass
    feet = _FEET_INCHES.match(text)
    if feet is not None:  # 5' 6" and 5' 6 1/2"
        inches = _mixed(feet[3], "in")
        inches = arithmetic(feet[3]) if inches is None else inches
        value = 12 * float(feet[2]) + inches
        return convert(-value if feet[1] == "-" else value, "in", unit, difference)
    match = _SPLIT.match(text)
    expr, typed = match["expr"], match["unit"]
    value = None if formula or not typed else _mixed(expr, typed)
    if value is None:
        value = arithmetic(expr)
    if not typed or typed == unit:
        return value
    if not unit or unit not in _UNITS:
        raise ValueError(f"this box takes no unit {typed!r}")
    return convert(value, typed, unit, difference)
