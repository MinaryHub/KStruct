"""Make resources/fonts/NotoSansKR-Label.ttf, the font of the text in the 3D view.

The bundled Noto Sans KR is a variable font and VTK reads its default instance, Thin
(weight 100): hairlines that almost vanish on the 3D background. Qt can be told the weight,
VTK cannot, so it gets a static Medium (500) instance with the characters the 3D view may
have to show: Latin, Greek, symbols and every Hangul syllable. Run again after replacing the
bundled font:  uv run python packaging/make_label_font.py
"""

from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

FONTS = Path(__file__).parent.parent / "src" / "kstruct" / "resources" / "fonts"
WEIGHT = 500
RANGES = [
    (0x0020, 0x024F),  # Latin
    (0x0370, 0x03FF),  # Greek
    (0x2000, 0x22FF),  # punctuation, sub- and superscripts, units, arrows, operators
    (0x25A0, 0x26FF),  # shapes, symbols
    (0x3000, 0x303F),
    (0x3131, 0x318E),  # Hangul letters
    (0x3200, 0x33FF),  # enclosed characters, square units
    (0xAC00, 0xD7A3),  # Hangul syllables
    (0xFF00, 0xFFEF),
]


def main() -> None:
    font = TTFont(FONTS / "NotoSansKR.ttf")
    instancer.instantiateVariableFont(font, {"wght": WEIGHT}, inplace=True)
    # name_IDs: the copyright and licence (OFL) stay in the file
    options = subset.Options(layout_features=[], hinting=False, notdef_outline=True, name_IDs=["*"])
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=[c for lo, hi in RANGES for c in range(lo, hi + 1)])
    subsetter.subset(font)
    out = FONTS / "NotoSansKR-Label.ttf"
    font.save(out)
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
