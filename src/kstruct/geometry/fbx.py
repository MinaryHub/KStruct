"""Minimal FBX geometry reader (binary 7.x and ASCII).

Only what structural analysis needs: mesh vertices and polygons of every Geometry, placed
once for each Model that uses it with the full local transforms (translation, rotation
with its order, pre- and post-rotation, pivots, scaling, geometric offset, parent chain),
in the file's unit (GlobalSettings.UnitScaleFactor, centimetres by default), with Z up.
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kstruct.geometry.polygon import triangulate
from kstruct.i18n import tr

BINARY_MAGIC = b"Kaydara FBX Binary  \x00"


class FbxError(Exception):
    """A message for the user; `internal` ones are replaced by a generic message."""

    def __init__(self, message: str, internal: bool = False) -> None:
        super().__init__(message)
        self.internal = internal


@dataclass
class Node:
    name: str
    props: list = field(default_factory=list)
    children: list[Node] = field(default_factory=list)

    def find(self, name: str) -> Node | None:
        return next((c for c in self.children if c.name == name), None)

    def all(self, name: str) -> list[Node]:
        return [c for c in self.children if c.name == name]


# --- binary ---------------------------------------------------------------------------

_ARRAY_TYPES = {b"f": "f", b"d": "d", b"l": "q", b"i": "i", b"b": "?"}
_SCALAR_TYPES = {b"Y": "h", b"C": "?", b"I": "i", b"F": "f", b"D": "d", b"L": "q"}


def _read_binary(data: bytes) -> Node:
    version = struct.unpack_from("<I", data, 23)[0]
    wide = version >= 7500
    head = "<QQQ" if wide else "<III"
    head_size = struct.calcsize(head)

    def read_prop(pos: int):
        t = data[pos : pos + 1]
        pos += 1
        if t in _SCALAR_TYPES:
            fmt = "<" + _SCALAR_TYPES[t]
            return struct.unpack_from(fmt, data, pos)[0], pos + struct.calcsize(fmt)
        if t in _ARRAY_TYPES:
            length, encoding, size = struct.unpack_from("<III", data, pos)
            pos += 12
            raw = data[pos : pos + size]
            if encoding == 1:
                raw = zlib.decompress(raw)
            arr = np.frombuffer(raw, dtype="<" + _ARRAY_TYPES[t], count=length)
            return arr, pos + size
        if t in (b"S", b"R"):
            (size,) = struct.unpack_from("<I", data, pos)
            pos += 4
            raw = data[pos : pos + size]
            return (raw.decode("utf-8", "replace") if t == b"S" else raw), pos + size
        raise FbxError(f"unknown FBX property type {t!r}", internal=True)

    def read_node(pos: int) -> tuple[Node | None, int]:
        end, n_props, _ = struct.unpack_from(head, data, pos)
        pos += head_size
        name_len = data[pos]
        pos += 1
        if end == 0:
            return None, pos
        if not pos <= end <= len(data):  # an offset pointing backwards would loop for ever
            raise FbxError("FBX node ends outside the file", internal=True)
        name = data[pos : pos + name_len].decode("ascii", "replace")
        pos += name_len
        node = Node(name)
        for _ in range(n_props):
            value, pos = read_prop(pos)
            node.props.append(value)
        while pos < end:
            child, pos = read_node(pos)
            if child is None:
                break
            node.children.append(child)
        return node, end

    root = Node("root")
    pos = 27
    while pos < len(data) - head_size:
        node, pos = read_node(pos)
        if node is None:
            break
        root.children.append(node)
    return root


# --- ASCII ----------------------------------------------------------------------------

_TOKEN = re.compile(r'"[^"]*"|[^\s,{}:"]+|[{}:,]')


def _ascii_value(tok: str):
    if tok.startswith('"'):
        return tok[1:-1]
    try:
        return int(tok)
    except ValueError:
        try:
            return float(tok)
        except ValueError:
            return tok


def _read_ascii(text: str) -> Node:
    lines = [ln.split(";", 1)[0] for ln in text.splitlines()]
    tokens = _TOKEN.findall("\n".join(lines))
    root = Node("root")
    stack = [root]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "}":
            stack.pop()
            i += 1
            continue
        if i + 1 < len(tokens) and tokens[i + 1] == ":":
            node = Node(tok)
            i += 2
            while (
                i < len(tokens)
                and tokens[i] not in ("{", "}")
                and not (i + 1 < len(tokens) and tokens[i + 1] == ":")
            ):
                if tokens[i] != ",":
                    node.props.append(_ascii_value(tokens[i]))
                i += 1
            stack[-1].children.append(node)
            if i < len(tokens) and tokens[i] == "{":
                stack.append(node)
                i += 1
            continue
        i += 1
    # ASCII arrays: "Vertices: *24 { a: 1,2,3 }" -> values live in child "a"
    _flatten_ascii_arrays(root)
    return root


def _flatten_ascii_arrays(node: Node) -> None:
    for c in node.children:
        a = c.find("a")
        if a is not None and c.props and isinstance(c.props[0], str) and c.props[0].startswith("*"):
            c.props = [np.asarray(a.props)]
            c.children.remove(a)
        _flatten_ascii_arrays(c)


# --- geometry -------------------------------------------------------------------------


def _properties70(node: Node | None) -> dict[str, list]:
    out = {}
    p70 = node.find("Properties70") if node else None
    for p in p70.all("P") if p70 else []:
        out[p.props[0]] = p.props[4:]
    return out


# RotationOrder: the axis named first turns first (spherical XYZ is read as XYZ)
_ORDERS = ("xyz", "xzy", "yzx", "yxz", "zxy", "zyx", "xyz")


def _rotation(deg, order: str = "xyz") -> np.ndarray:
    rx, ry, rz = np.radians(np.asarray(deg, dtype=float))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    about = {
        "x": np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]),
        "y": np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]),
        "z": np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]),
    }
    first, second, third = order
    return about[third] @ about[second] @ about[first]


def _turn(deg, order: str = "xyz") -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _rotation(deg, order)
    return m


def _shift(v) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = np.asarray(v, dtype=float)
    return m


def _local_matrix(model: Node) -> np.ndarray:
    """T · Roff · Rp · Rpre · R · Rpost⁻¹ · Rp⁻¹ · Soff · Sp · S · Sp⁻¹ (FBX SDK)."""
    p = _properties70(model)

    def vec(name: str, default: float = 0.0) -> np.ndarray:
        return np.asarray(p.get(name, [default] * 3), dtype=float)[:3]

    order, before, after = "xyz", np.eye(4), np.eye(4)
    if p.get("RotationActive", [0])[0]:  # else these three are not in force
        index = int(p.get("RotationOrder", [0])[0])
        order = _ORDERS[index] if 0 <= index < len(_ORDERS) else "xyz"
        before = _turn(vec("PreRotation"))
        after = _turn(vec("PostRotation")).T
    pivot, spivot = vec("RotationPivot"), vec("ScalingPivot")
    return (
        _shift(vec("Lcl Translation") + vec("RotationOffset") + pivot)
        @ before
        @ _turn(vec("Lcl Rotation"), order)
        @ after
        @ _shift(-pivot + vec("ScalingOffset") + spivot)
        @ np.diag([*vec("Lcl Scaling", 1.0), 1.0])
        @ _shift(-spivot)
    )


def _geometric_matrix(model: Node) -> np.ndarray:
    """Moves the mesh of this node only (3ds Max object offset), not its children."""
    p = _properties70(model)
    return (
        _shift(p.get("GeometricTranslation", [0, 0, 0])[:3])
        @ _turn(p.get("GeometricRotation", [0, 0, 0])[:3])
        @ np.diag([*p.get("GeometricScaling", [1, 1, 1])[:3], 1.0])
    )


def _upright(settings: dict[str, list]) -> np.ndarray:
    """Turns the file's up axis (Y in most files) to Z, where gravity and the floor are."""
    m = np.eye(4)
    up = int(settings.get("UpAxis", [2])[0])
    s = 1.0 if int(settings.get("UpAxisSign", [1])[0]) >= 0 else -1.0
    if up == 1:
        m[:3, :3] = [[1, 0, 0], [0, 0, -s], [0, s, 0]]
    elif up == 0:
        m[:3, :3] = [[0, s, 0], [0, 0, 1], [s, 0, 0]]
    return m


def _object_name(node: Node) -> str:
    """Binary: 'Name\x00\x01Model'; ASCII: 'Model::Name'."""
    raw = str(node.props[1]) if len(node.props) > 1 else ""
    return raw.split(chr(0))[0].split("::")[-1]


@dataclass
class FbxMesh:
    name: str
    vertices: np.ndarray  # (n, 3) in mm
    triangles: np.ndarray  # (m, 3)


def read_fbx(path: str | Path) -> list[FbxMesh]:
    data = Path(path).read_bytes()
    try:
        return _read(data)
    except FbxError as e:
        if e.internal:
            raise FbxError(tr("FBX 파일이 손상되었거나 지원하지 않는 형식입니다.")) from e
        raise
    except (struct.error, zlib.error, IndexError, ValueError, TypeError, KeyError) as e:
        # malformed content: counts that do not divide by three, indices out of range,
        # text where a number belongs
        raise FbxError(tr("FBX 파일이 손상되었거나 지원하지 않는 형식입니다.")) from e


def _read(data: bytes) -> list[FbxMesh]:
    root = (
        _read_binary(data)
        if data.startswith(BINARY_MAGIC)
        else _read_ascii(data.decode("utf-8", "replace"))
    )

    settings = _properties70(root.find("GlobalSettings"))
    to_mm = 10.0 * float(settings.get("UnitScaleFactor", [1.0])[0])
    upright = _upright(settings)

    objects = root.find("Objects")
    if objects is None:
        raise FbxError(tr("FBX 파일에 형상이 없습니다."))
    models = {m.props[0]: m for m in objects.all("Model")}
    parent: dict[int, int] = {}
    users: dict[int, list[int]] = {}  # a geometry can be shown by several models
    conns = root.find("Connections")
    for c in conns.all("C") if conns else []:
        if c.props[0] == "OO":
            parent.setdefault(c.props[1], c.props[2])
            if c.props[2] in models:
                users.setdefault(c.props[1], []).append(c.props[2])

    meshes = []
    for geom in objects.all("Geometry"):
        verts_node, index_node = geom.find("Vertices"), geom.find("PolygonVertexIndex")
        if verts_node is None or index_node is None:
            continue
        verts = np.asarray(verts_node.props[0], dtype=float).reshape(-1, 3)
        index = np.asarray(index_node.props[0], dtype=np.int64)

        corners = np.where(index < 0, ~index, index)
        if len(corners) and corners.max() >= len(verts):
            raise FbxError(tr("FBX 파일의 면이 없는 꼭짓점을 가리킵니다(파일 손상)."))
        tris, start = [], 0
        for end in np.flatnonzero(index < 0) + 1:
            poly = corners[start:end]
            tris.extend((poly[a], poly[b], poly[c]) for a, b, c in triangulate(verts[poly]))
            start = end
        if not tris:
            continue
        tris = np.array(tris, dtype=np.int64)
        for user in users.get(geom.props[0]) or [None]:
            world = _geometric_matrix(models[user]) if user is not None else np.eye(4)
            # the name is that of the mesh's own node (the nearest named ancestor), not of
            # the group at the top of the hierarchy, which every mesh under it shares
            node_id, own, seen = user, "", set()
            while node_id in models and node_id not in seen:
                seen.add(node_id)
                model = models[node_id]
                own = own or _object_name(model)
                world = _local_matrix(model) @ world
                node_id = parent.get(node_id)
            placed = (np.c_[verts, np.ones(len(verts))] @ (upright @ world).T)[:, :3] * to_mm
            mirrored = np.linalg.det(world[:3, :3]) < 0  # keep the outside outside
            meshes.append(
                FbxMesh(
                    own or _object_name(geom) or "Mesh",
                    placed,
                    tris[:, ::-1] if mirrored else tris,
                )
            )
    if not meshes:
        raise FbxError(tr("FBX 파일에 메시 형상이 없습니다."))
    return meshes
