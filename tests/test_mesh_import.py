import struct
import zlib

import numpy as np
import pytest
import trimesh

from kstruct.geometry import GeometryImportError, faces_of, load_cad
from kstruct.geometry.assembly import volume
from kstruct.geometry.face_info import face_info
from kstruct.geometry.fbx import BINARY_MAGIC, read_fbx


def _volume(project) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(project.parts[0].shape, props)
    return props.Mass()


@pytest.mark.parametrize(
    ("suffix", "scale"), [(".stl", 1), (".obj", 1), (".3mf", 1), (".glb", 1e-3)]
)
def test_box_mesh_becomes_six_faced_solid(tmp_path, suffix, scale):
    box = trimesh.creation.box(extents=np.array([10, 20, 30]) * scale)
    path = tmp_path / f"box{suffix}"
    box.export(path)
    project = load_cad(path)
    assert len(project.parts) == 1
    faces = faces_of(project.parts[0].shape)
    assert len(faces) == 6  # coplanar triangles merged
    assert sorted(round(face_info(f).area) for f in faces) == [200, 200, 300, 300, 600, 600]
    assert _volume(project) == pytest.approx(6000, rel=1e-6)


def test_open_mesh_is_rejected(tmp_path):
    box = trimesh.creation.box(extents=[10, 10, 10])
    box.update_faces(np.arange(len(box.faces)) > 0)  # punch out one triangle
    box.remove_unreferenced_vertices()
    path = tmp_path / "open.stl"
    box.export(path)
    with pytest.raises(GeometryImportError, match="watertight"):
        load_cad(path)


def test_cylinder_mesh_meshes_and_solves(tmp_path):
    from kstruct.fem import generate_mesh

    cyl = trimesh.creation.cylinder(radius=5, height=40, sections=24)
    path = tmp_path / "cyl.stl"
    cyl.export(path)
    project = load_cad(path)
    mesh = generate_mesh(project, "coarse")
    assert len(mesh.tets) > 0


# --- FBX ------------------------------------------------------------------------------

CUBE_V = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=float,
)
# quads, last index of each polygon bit-inverted (FBX convention), outward winding
CUBE_Q = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
CUBE_I = [i for q in CUBE_Q for i in (*q[:3], ~q[3])]


def _ascii_fbx() -> str:
    verts = ",".join(f"{v:g}" for v in (CUBE_V * 2).ravel())  # 2 cm cube
    idx = ",".join(str(i) for i in CUBE_I)
    return f"""; FBX 7.4.0 project file
FBXHeaderExtension:  {{ FBXVersion: 7400 }}
GlobalSettings:  {{
    Properties70:  {{
        P: "UnitScaleFactor", "double", "Number", "",1
    }}
}}
Objects:  {{
    Geometry: 100, "Geometry::Cube", "Mesh" {{
        Vertices: *24 {{ a: {verts} }}
        PolygonVertexIndex: *24 {{ a: {idx} }}
    }}
    Model: 200, "Model::Block", "Mesh" {{
        Properties70:  {{
            P: "Lcl Translation", "Lcl Translation", "", "A",5,0,0
        }}
    }}
}}
Connections:  {{
    C: "OO",100,200
    C: "OO",200,0
}}
"""


def _binary_fbx() -> bytes:
    """Version 7500 binary FBX with the same content (zlib-compressed arrays)."""

    def prop(v) -> bytes:
        if isinstance(v, str):
            raw = v.encode()
            return b"S" + struct.pack("<I", len(raw)) + raw
        if isinstance(v, int):
            return b"L" + struct.pack("<q", v)
        if isinstance(v, float):
            return b"D" + struct.pack("<d", v)
        arr = np.asarray(v)
        code, dtype = (b"d", "<f8") if arr.dtype.kind == "f" else (b"i", "<i4")
        data = zlib.compress(arr.astype(dtype).tobytes())
        return code + struct.pack("<III", len(arr), 1, len(data)) + data

    def node(name, props=(), children=(), offset=0) -> bytes:
        pbytes = b"".join(prop(p) for p in props)
        body_start = offset + 25 + len(name) + len(pbytes)
        kids, pos = b"", body_start
        for child in children:
            k = child(pos)
            kids += k
            pos += len(k)
        if children:
            kids += b"\x00" * 25
        end = body_start + len(kids)
        head = (
            struct.pack("<QQQ", end, len(props), len(pbytes)) + bytes([len(name)]) + name.encode()
        )
        return head + pbytes + kids

    def n(name, props=(), children=()):
        return lambda offset: node(name, props, children, offset)

    p70 = lambda *ps: n("Properties70", (), [n("P", p) for p in ps])  # noqa: E731
    top = [
        n("GlobalSettings", (), [p70(("UnitScaleFactor", "double", "Number", "", 1.0))]),
        n(
            "Objects",
            (),
            [
                n(
                    "Geometry",
                    (100, "Cube\x00\x01Geometry", "Mesh"),
                    [
                        n("Vertices", ((CUBE_V * 2).ravel(),)),
                        n("PolygonVertexIndex", (np.array(CUBE_I),)),
                    ],
                ),
                n(
                    "Model",
                    (200, "Block\x00\x01Model", "Mesh"),
                    [p70(("Lcl Translation", "Lcl Translation", "", "A", 5.0, 0.0, 0.0))],
                ),
            ],
        ),
        n("Connections", (), [n("C", ("OO", 100, 200)), n("C", ("OO", 200, 0))]),
    ]
    out = BINARY_MAGIC + b"\x1a\x00" + struct.pack("<I", 7500)
    for t in top:
        out += t(len(out))
    return out + b"\x00" * 25


@pytest.mark.parametrize("kind", ["ascii", "binary"])
def test_fbx_reader(tmp_path, kind):
    path = tmp_path / "cube.fbx"
    if kind == "ascii":
        path.write_text(_ascii_fbx())
    else:
        path.write_bytes(_binary_fbx())
    meshes = read_fbx(path)
    assert len(meshes) == 1
    m = meshes[0]
    assert m.name == "Block"
    assert len(m.triangles) == 12
    # 2 cm cube moved 5 cm along x, in mm
    assert m.vertices.min(axis=0) == pytest.approx([50, 0, 0])
    assert m.vertices.max(axis=0) == pytest.approx([70, 20, 20])

    project = load_cad(path)
    assert len(faces_of(project.parts[0].shape)) == 6
    assert _volume(project) == pytest.approx(8000, rel=1e-6)


def test_garbage_fbx(tmp_path):
    path = tmp_path / "bad.fbx"
    path.write_bytes(BINARY_MAGIC + b"\x1a\x00" + struct.pack("<I", 7500) + b"\xff" * 40)
    with pytest.raises(GeometryImportError):
        load_cad(path)


def _cube(origin, size, inward=False):
    v = CUBE_V * size + np.asarray(origin, dtype=float)
    t = np.array([t for q in CUBE_Q for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    return v, t[:, ::-1] if inward else t


def _stl(path, *cubes):
    offset, vs, ts = 0, [], []
    for v, t in cubes:
        vs.append(v)
        ts.append(t + offset)
        offset += len(v)
    trimesh.Trimesh(np.vstack(vs), np.vstack(ts), process=False).export(path)
    return path


def test_every_body_of_an_stl_is_a_part(tmp_path):
    """An exported assembly is one list of triangles in an STL."""
    path = _stl(tmp_path / "two.stl", _cube((0, 0, 0), 10), _cube((30, 0, 0), 20))
    project = load_cad(path)
    assert len({p.name for p in project.parts}) == 2
    assert [volume(p.shape) for p in project.parts] == pytest.approx([1000, 8000], rel=1e-6)


@pytest.mark.parametrize("inside_out", [False, True])
def test_cavity_stays_with_its_body(tmp_path, inside_out):
    """A hollow box (inner surface facing in) beside a solid one; also with every
    triangle of the file turned round."""
    path = _stl(
        tmp_path / "hollow.stl",
        _cube((0, 0, 0), 20, inside_out),
        _cube((5, 5, 5), 10, not inside_out),
        _cube((40, 0, 0), 10, inside_out),
    )
    project = load_cad(path)
    assert [volume(p.shape) for p in project.parts] == pytest.approx([7000, 1000], rel=1e-6)
    assert len(faces_of(project.parts[0].shape)) == 12


OBJ_L = """mtllib x.mtl
o L profile
v 0 0 0
v 30 0 0
v 30 10 0
v 10 10 0
v 10 30 0
v 0 30 0
v 0 0 5
v 30 0 5
v 30 10 5
v 10 10 5
v 10 30 5
v 0 30 5
usemtl red
f 4 3 2 1 6 5
f 10// 11// 12// 7// 8// 9//
usemtl blue
f 1/1 2/2 8/3 7/4
f 2 3 9 8
f 3 4 10 9
f -9 -8 -2 -3
f 5 6 12 11
f 6 1 7 12
"""


def test_obj_with_two_materials_and_concave_faces(tmp_path):
    """The two L-shaped faces start at a corner from which a fan covers the outside; the
    materials only colour one closed surface."""
    path = tmp_path / "l.obj"
    path.write_text(OBJ_L)
    project = load_cad(path)
    assert [p.name for p in project.parts] == ["L profile"]
    assert volume(project.parts[0].shape) == pytest.approx((30 * 10 + 10 * 20) * 5, rel=1e-6)
    assert len(faces_of(project.parts[0].shape)) == 8


@pytest.mark.parametrize("start", range(8))
def test_triangulation_covers_exactly_the_polygon(start):
    from kstruct.geometry.polygon import triangulate

    # a U in a tilted plane, from every start corner and both ways round
    u = np.array([[0, 0], [9, 0], [9, 7], [6, 7], [6, 2], [3, 2], [3, 7], [0, 7]], dtype=float)
    basis = np.linalg.qr(np.array([[1.0, 2, 0], [0, 1, 3], [1, 0, 1]]))[0][:, :2]
    for turned in (u, u[::-1]):
        p = np.roll(turned, start, axis=0)
        points = p @ basis.T
        triangles = triangulate(points)
        assert len(triangles) == len(u) - 2
        areas = [
            0.5 * np.cross(np.append(p[b] - p[a], 0), np.append(p[c] - p[a], 0))[2]
            for a, b, c in triangles
        ]
        sign = 1 if turned is u else -1
        assert min(sign * a for a in areas) > 0  # same winding, nothing outside
        assert sum(sign * a for a in areas) == pytest.approx(63 - 15)


def _fbx_with(extra: str, connections: str = "", settings: str = "") -> str:
    text = _ascii_fbx()
    text = text.replace(
        'P: "Lcl Translation", "Lcl Translation", "", "A",5,0,0',
        'P: "Lcl Translation", "Lcl Translation", "", "A",5,0,0\n' + extra,
    )
    text = text.replace('"Number", "",1', '"Number", "",1\n' + settings)
    return text.replace('C: "OO",200,0', 'C: "OO",200,0\n' + connections)


def test_fbx_pre_rotation_pivot_and_object_offset(tmp_path):
    """3ds Max and Maya write more than translation, rotation and scaling."""
    path = tmp_path / "x.fbx"
    # 90 degrees about X before the node's own turn of 90 degrees about Z; box 2x2x2 cm
    path.write_text(
        _fbx_with(
            """P: "RotationActive", "bool", "", "",1
            P: "PreRotation", "Vector3D", "Vector", "",90,0,0
            P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,90
            P: "GeometricTranslation", "Vector3D", "Vector", "",0,0,3"""
        )
    )
    (m,) = read_fbx(path)
    # local box x 0..2, y 0..2, z 3..5 -> turned about Z: x -2..0, y 0..2 -> about X:
    # y' = -z, z' = y -> moved by 5 in x
    assert m.vertices.min(axis=0) == pytest.approx([30, -50, 0], abs=1e-9)
    assert m.vertices.max(axis=0) == pytest.approx([50, -30, 20], abs=1e-9)

    # without RotationActive the pre-rotation is not in force; about a pivot in the middle
    # the box turns on the spot
    path.write_text(
        _fbx_with(
            """P: "PreRotation", "Vector3D", "Vector", "",90,0,0
            P: "RotationPivot", "Vector3D", "Vector", "",1,1,1
            P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,90"""
        )
    )
    (m,) = read_fbx(path)
    assert m.vertices.min(axis=0) == pytest.approx([50, 0, 0], abs=1e-9)
    assert m.vertices.max(axis=0) == pytest.approx([70, 20, 20], abs=1e-9)


def test_fbx_rotation_order():
    from kstruct.geometry.fbx import _rotation

    x = np.array([1.0, 0, 0])
    assert _rotation([0, 90, 90], "xyz") @ x == pytest.approx([0, 0, -1])  # Y, then Z
    assert _rotation([0, 90, 90], "zyx") @ x == pytest.approx([0, 1, 0])  # Z, then Y


def test_fbx_instances_and_y_up(tmp_path):
    """One mesh used by two nodes is two parts; Y up becomes Z up."""
    path = tmp_path / "x.fbx"
    second = """Model: 300, "Model::Copy", "Mesh" {
        Properties70:  {
            P: "Lcl Translation", "Lcl Translation", "", "A",0,9,0
            P: "Lcl Scaling", "Lcl Scaling", "", "A",-1,1,1
        }
    }
}
Connections:  {"""
    text = _fbx_with(
        "", 'C: "OO",100,300\nC: "OO",300,0', 'P: "UpAxis", "int", "Integer", "",1'
    ).replace("}\nConnections:  {", second)
    path.write_text(text)
    first, copy = read_fbx(path)
    assert (first.name, copy.name) == ("Block", "Copy")
    assert first.vertices.min(axis=0) == pytest.approx([50, -20, 0], abs=1e-9)
    assert copy.vertices.min(axis=0) == pytest.approx([-20, -20, 90], abs=1e-9)  # up by 9 cm
    project = load_cad(path)
    assert [volume(p.shape) for p in project.parts] == pytest.approx([8000, 8000], rel=1e-6)
