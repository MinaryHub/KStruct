"""Make the static font for text inside the 3D view (colour bar, labels).

VTK draws text with FreeType, which only sees a variable font's default instance; the
bundled Noto Sans KR defaults to Thin (100), so the colour bar and the labels came out as
pale hairlines. This cuts one Medium (500) instance out of it, limited to the characters
the 3D view can show (Latin, Greek, symbols and the 2,350 common Hangul syllables of
KS X 1001), so it stays small.

    uv run python packaging/make_label_font.py      # needs fontTools (comes with matplotlib)
"""

from __future__ import annotations

from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

FONTS = Path(__file__).resolve().parents[1] / "src" / "kstruct" / "resources" / "fonts"
WEIGHT = 500


def characters() -> set[int]:
    chars = set(range(0x20, 0x250)) | set(range(0x370, 0x400))  # Latin, Greek
    chars |= set(range(0x2010, 0x2050)) | set(range(0x2070, 0x20A0))  # punctuation, ⁻⁶
    chars |= set(range(0x2190, 0x2200)) | set(range(0x2200, 0x2270))  # arrows, operators
    for lead in range(0xB0, 0xC9):  # KS X 1001 Hangul rows
        for trail in range(0xA1, 0xFF):
            chars.add(ord(bytes([lead, trail]).decode("euc-kr")))
    return chars


def main() -> None:
    font = instancer.instantiateVariableFont(
        TTFont(FONTS / "NotoSansKR.ttf"), {"wght": WEIGHT}, updateFontNames=False
    )
    options = subset.Options()
    options.layout_features = ["kern"]
    options.name_IDs = ["*"]
    cutter = subset.Subsetter(options)
    cutter.populate(unicodes=characters())
    cutter.subset(font)
    out = FONTS / "NotoSansKR-Label.ttf"
    font.save(out)
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
