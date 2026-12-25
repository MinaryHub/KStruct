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
        ("1,5", "mm", 1.5),  # a decimal comma, not 15
        ("0,125 in", "in", 0.125),
        ("1,234,567.5", "N", 1_234_567.5),
        ("1 1/2 in", "mm", 38.1),
        ("1-1/2", "in", 1.5),  # as drawings in inches write it
        ("=1-1/2", "in", 0.5),
        ("10-1/2", "mm", 9.5),
        ("5'", "in", 60.0),
        ("500 g", "kg", 0.5),
        ("2 kgf·m", "N·m", 19.6133),
        ("314.159265 rad/s", "rpm", 3000.0),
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
        ("=(-8)^0.5", ""),  # complex
        ("1e400", "N"),  # infinite
        ("1,23,4", ""),
        ("12,34.5", ""),
    ],
)
def test_rejected(text, unit):
    with pytest.raises(ValueError):
        parse(text, unit)


def test_round_trip_conversions():
    for a, b in (("mm", "in"), ("N", "lbf"), ("MPa", "psi"), ("°C", "°F"), ("N·m", "lbf·in")):
        assert convert(convert(123.4, a, b), b, a) == pytest.approx(123.4, rel=1e-12)
    assert arithmetic("2 × 3 ÷ 4") == 1.5


def test_temperature_change_has_no_offset(qtbot):
    from kstruct.ui.unit_spin import UnitSpinBox

    assert parse("90 °F", "°C", difference=True) == pytest.approx(50.0)
    assert parse("90 °F", "°C") == pytest.approx(32.2222, rel=1e-5)
    box = UnitSpinBox()
    qtbot.addWidget(box)
    box.set_unit("°C", difference=True)
    assert box.valueFromText("90 °F") == pytest.approx(50.0)
    box.set_unit("rpm", shown=False)  # the unit stands beside the box
    assert box.suffix() == "" and box.valueFromText("50 Hz") == pytest.approx(3000.0)


def test_number_box_says_why_it_keeps_the_old_value(qtbot):
    from kstruct.ui.unit_spin import UnitSpinBox

    box = UnitSpinBox()
    qtbot.addWidget(box)
    box.setRange(0, 100)
    box.set_unit("mm")
    assert box.rejection("12 mm") is None and box.rejection("1 in") is None
    assert "5 kN" in box.rejection("5 kN")
    assert "100" in box.rejection("3 m")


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


@pytest.mark.parametrize(
    ("text", "unit", "value"),
    [
        ("05", "mm", 5.0),
        ("1 000", "N", 1000.0),
        ("12 500.5 N", "kN", 12.5005),
        ("1 500/2", "N", 750.0),  # not 1 + 500/2
        ("\u22125", "mm", -5.0),
        ("5' 6\"", "in", 66.0),
        ("5' 6 1/2\"", "in", 66.5),
        ("5ft 6in", "mm", 1676.4),
    ],
)
def test_numbers_as_people_write_them(text, unit, value):
    assert parse(text, unit) == pytest.approx(value)


@pytest.mark.parametrize("text", ["0x10", "True", "1_000", "1 2", "10 000 2"])
def test_what_only_a_programmer_reads_as_a_number_is_refused(text):
    with pytest.raises(ValueError):
        parse(text, "mm")


def test_number_box_keeps_the_value_it_shows_rounded(qtbot):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from kstruct.ui.unit_spin import UnitSpinBox

    box = UnitSpinBox()
    qtbot.addWidget(box)
    box.setDecimals(2)
    box.setRange(-1e6, 1e6)
    box.setSuffix(" MPa")
    box.selectAll()
    QTest.keyClicks(box, "4 kPa")
    for _ in range(3):  # Enter again read "0.00" back
        QTest.keyClick(box, Qt.Key.Key_Return)
        assert box.value() == pytest.approx(0.004) and box.text() == "0.004 MPa"
    changes = []
    box.setValue(-10 / 25.4)
    box.valueChanged.connect(changes.append)
    box.interpretText()
    assert box.value() == pytest.approx(-10 / 25.4, rel=1e-9) and not changes
    for value, text in (
        (1234.5678, "1234.57"),
        (0.0, "0.00"),
        (12.0, "12.00"),
        (1e-6, "0.000001"),
        (-1e-7, "0.00"),
    ):
        box.setValue(value)
        assert box.text() == f"{text} MPa"
