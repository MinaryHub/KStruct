"""What is on the phone's screen, for smoke.sh. Only the standard library.

screen.py find TEXT...   < ui.xml   middle of the first item that starts with a TEXT
screen.py list           < ui.xml   every text with its place
screen.py model          < raw      share of the 3D view in the green of safe parts
"""

import html
import re
import struct
import sys


def items(page: str):
    """(text, box) of everything uiautomator lists that has a text and a size."""
    for node in re.findall(r"<node [^>]*>", page):
        # uiautomator writes Korean as &#50696;
        known = {k: html.unescape(v) for k, v in re.findall(r'([\w-]+)="([^"]*)"', node)}
        text = known.get("text") or known.get("content-desc")
        box = [int(n) for n in re.findall(r"\d+", known.get("bounds", ""))]
        if text and len(box) == 4 and box[2] > box[0] and box[3] > box[1]:
            yield text, box


def model_share(raw: bytes) -> float:
    """raw: `screencap` without -p: width, height, format, colour space, then RGBA."""
    width, height = struct.unpack_from("<II", raw)
    pixels = memoryview(raw)[len(raw) - 4 * width * height :]
    found = seen = 0
    # the 3D view is the upper part of the page, or the left part on its side
    right, low = (width, height * 42 // 100) if height > width else (width // 2, height)
    for y in range(low // 5, low, 5):
        for x in range(0, right, 5):
            at = 4 * (y * width + x)
            r, g, b = pixels[at], pixels[at + 1], pixels[at + 2]
            seen += 1
            found += g > r + 30 and g > b + 15 and g < 150
    return found / seen


if __name__ == "__main__":
    what, *texts = sys.argv[1:]
    if what == "model":
        share = model_share(sys.stdin.buffer.read())
        print(f"{100 * share:.1f} % of the 3D view is the model")
        sys.exit(share < 0.002)  # nothing else up there has this green
    page = sys.stdin.buffer.read().decode("utf-8", "replace")
    if what == "list":
        for text, box in items(page):
            print(box, text)
    else:
        for text, (x0, y0, x1, y1) in items(page):
            if text.startswith(tuple(texts)):
                print((x0 + x1) // 2, (y0 + y1) // 2)
                sys.exit()
        sys.exit(1)
