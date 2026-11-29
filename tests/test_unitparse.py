"""Typed input with units and arithmetic (kstruct/unitparse.py)."""

import pytest

from kstruct.unitparse import arithmetic, convert, parse


@pytest.mark.parametrize(
    ("text", "unit", "value"),
    [
        ("12.5", "mm", 12.5),
        ("10 kN", "N", 10_000.0),
        ("10kN", "N", 10_000.0),
        ("2 in", "mm", 50.8),
        ("1 ft", "in", 12.0),
        ("=1500*9.81", "N", 14_715.0),
        ("1500*9.81", "", 14_715.0),
        ("(30+12)/2 mm", "mm", 21.0),
        ("1,500", "N", 1500.0),
        ("2^3", "", 8.0),
        ("-4", "°C", -4.0),
        ("212 °F", "°C", 100.0),
        ("0 °C", "°F", 32.0),
        ("300 K", "°C", 26.85),
        ("1 ksi", "MPa", 6.894757),
        ("100 MPa", "psi", 14_503.77),
        ("10 N·m", "N·m", 10.0),
        ("5 Nm", "lbf·in", 44.2537),
        ("1 kN/mm", "N/mm", 1000.0),
        ("3000 rpm", "Hz", 50.0),
        ("2 min", "s", 120.0),
        ("1e3", "N", 1000.0),
        ("1e2 kN", "N", 100_000.0),
    ],
)
def test_parse(text, unit, value):
    assert parse(text, unit) == pytest.approx(value, rel=1e-6)


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        ("10 kN", "mm"),  # another kind of quantity
        ("10 parsec", "mm"),  # unknown unit
        ("10 mm", ""),  # the box takes no unit
        ("10 mm", "%"),
        ("__import__('os')", ""),  # not arithmetic
        ("abs(-3)", ""),
        ("1/0", ""),
        ("", "mm"),
        ("2**1000", ""),
        ("10 k", "N"),  # still typing
    ],
)
def test_rejected(text, unit):
    with pytest.raises(ValueError):
        parse(text, unit)


def test_round_trip_conversions():
    for a, b in (("mm", "in"), ("N", "lbf"), ("MPa", "psi"), ("°C", "°F"), ("N·m", "lbf·in")):
        assert convert(convert(123.4, a, b), b, a) == pytest.approx(123.4, rel=1e-12)
    assert arithmetic("2 × 3 ÷ 4") == 1.5


def test_number_box_takes_units_and_arithmetic(qtbot):
    from kstruct.ui.unit_spin import UnitSpinBox

    box = UnitSpinBox()
    qtbot.addWidget(box)
    box.setRange(0, 1e6)
    box.setDecimals(2)
    box.setSuffix(" N")
    for text, value in (("10 kN", 10_000.0), ("=1500*9.81", 14_715.0), ("2 lbf", 8.9)):
        box.lineEdit().setText(text)
        box.interpretText()
        assert box.value() == pytest.approx(value, abs=0.01)
    box.lineEdit().setText("3 mm")  # another kind of quantity: the value stays
    box.interpretText()
    assert box.value() == pytest.approx(8.9, abs=0.01)
    box.setSuffix(" mm")
    box.lineEdit().setText("2 in")
    box.interpretText()
    assert box.value() == pytest.approx(50.8)
    box.setSpecialValueText("자동")
    box.setValue(0)
    assert box.valueFromText("자동") == 0
