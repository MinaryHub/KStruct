"""STEP / IGES files whose bodies are surfaces instead of solids."""

import pytest
from OCP.BRep import BRep_Builder
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.IGESControl import IGESControl_Controller, IGESControl_Writer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS_Compound

from kstruct.geometry import GeometryImportError, load_cad
from kstruct.geometry.assembly import volume
from kstruct.geometry.samples import _box, write_step


def _compound(*shapes):
    out = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(out)
    for s in shapes:
        builder.Add(out, s)
    return out


def _faces(shape, n):
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    out = []
    while explorer.More() and len(out) < n:
        out.append(explorer.Current())
        explorer.Next()
    return out


def test_closed_surface_body_is_a_solid(tmp_path):
    shell = BRepPrimAPI_MakeBox(gp_Pnt(50, 0, 0), 10.0, 20.0, 30.0).Shell()
    project = load_cad(write_step(_compound(_box(0, 0, 0, 10, 10, 10), shell), tmp_path / "a.step"))
    assert sorted(volume(p.shape) for p in project.parts) == pytest.approx([1000, 6000])
    assert project.import_notes == []


def test_open_surfaces_are_left_out_and_said_so(tmp_path):
    loose = _compound(*_faces(_box(50, 0, 0, 10, 10, 10), 4))
    project = load_cad(write_step(_compound(_box(0, 0, 0, 10, 10, 10), loose), tmp_path / "a.step"))
    assert len(project.parts) == 1
    assert len(project.import_notes) == 1

    with pytest.raises(GeometryImportError, match="솔리드"):
        load_cad(write_step(loose, tmp_path / "b.step"))


def test_iges_faces_that_close_are_a_solid(tmp_path):
    """IGES files usually hold trimmed surfaces only."""
    IGESControl_Controller.Init_s()
    writer = IGESControl_Writer("MM", 0)
    writer.AddShape(_box(0, 0, 0, 10, 20, 30))
    writer.ComputeModel()
    path = tmp_path / "box.igs"
    writer.Write(str(path))
    (part,) = load_cad(path).parts
    assert volume(part.shape) == pytest.approx(6000, rel=1e-6)
