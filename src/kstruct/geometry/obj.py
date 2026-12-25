"""Wavefront OBJ reader: vertices and polygons by object, nothing else.

trimesh splits an object at every change of material (each piece is then an open surface)
and cuts concave polygons as if they were convex, so a closed CAD export with two colours
or an L-shaped face was refused as "not watertight".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kstruct.geometry.polygon import triangulate


class ObjError(Exception):
    pass


def read_obj(path: str | Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """(object name, vertices, triangles, group number of every triangle) per object."""
    points: list[tuple[float, float, float]] = []
    objects: list[tuple[str, list[list[int]], list[int]]] = [("", [], [])]
    group, groups = 0, 0
    text = Path(path).read_text("utf-8", errors="replace").replace("\\\n", " ")
    try:
        for line in text.splitlines():
            words = line.split("#", 1)[0].split()
            if not words:
                continue
            key, rest = words[0], words[1:]
            if key == "v":
                points.append((float(rest[0]), float(rest[1]), float(rest[2])))
            elif key == "f":
                corners = [int(w.split("/", 1)[0]) for w in rest]
                # 1-based; negative ones count back from the last vertex so far
                objects[-1][1].append([c - 1 if c > 0 else len(points) + c for c in corners])
                objects[-1][2].append(group)
            elif key == "o":
                objects.append((" ".join(rest), [], []))
            elif key == "g":
                groups += 1
                group = groups
                if not objects[-1][0] and not objects[-1][1] and rest:
                    objects[-1] = (" ".join(rest), objects[-1][1], objects[-1][2])
    except (ValueError, IndexError) as e:
        raise ObjError(str(e)) from e
    vertices = np.array(points, dtype=float).reshape(-1, 3)
    out = []
    for name, polygons, labels in objects:
        triangles, tags = [], []
        for corners, label in zip(polygons, labels, strict=True):
            if min(corners) < 0 or max(corners) >= len(vertices):
                raise ObjError("vertex index out of range")
            for a, b, c in triangulate(vertices[corners]):
                triangles.append((corners[a], corners[b], corners[c]))
                tags.append(label)
        if triangles:
            out.append((name, vertices, np.array(triangles), np.array(tags)))
    return out
