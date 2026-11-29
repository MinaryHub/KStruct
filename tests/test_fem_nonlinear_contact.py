"""Yielding with contact and bolts (fem/nonlinear.py): frictionless contact opens and
closes inside the Newton iterations, bolts are tightened as the first loading stage.

Checks: two blocks stacked through a contact behave like one bar (elastic stretch
F·L/(EA), collapse at σy + H·0.5 as for the single bar); below yield a preloaded contact
joint matches the linear contact solver; every bolt carries exactly its preload; once
the plates separate the bolts carry the whole pull (equilibrium), yielding or not.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kstruct.fem import generate_mesh, solve_static
from kstruct.fem.nonlinear import solve_nonlinear, unsupported
from kstruct.geometry.face_info import face_at
from kstruct.geometry.samples import _box
from kstruct.model import (
    Connection,
    ConnectionKind,
    FaceRef,
    Fixture,
    FixtureKind,
    Load,
    LoadKind,
    Part,
    Project,
)

sys.path.insert(0, str(Path(__file__).parent))
from test_fem_bolts import STEEL as BOLT_STEEL  # noqa: E402
from test_fem_bolts import _joint  # noqa: E402
from test_fem_nonlinear import AREA, STEEL, SY, E  # noqa: E402

H = 50.0  # height of each block


def _stack(force: float) -> Project:
    """Two 10x10x50 blocks on top of each other, touching through a frictionless contact,
    on rollers at the coordinate planes; force along z on the top face."""
    lower, upper = _box(0, 0, 0, 10, 10, H), _box(0, 0, H, 10, 10, H)
    project = Project(parts=[Part(0, "lower", lower, "s"), Part(1, "upper", upper, "s")])
    project.fixtures = [
        Fixture(FixtureKind.ROLLER, [FaceRef(0, face_at(lower, (5, 5, 0)))]),
        Fixture(
            FixtureKind.ROLLER,
            [
                FaceRef(0, face_at(lower, (0, 5, H / 2))),
                FaceRef(1, face_at(upper, (0, 5, 1.5 * H))),
            ],
        ),
        Fixture(
            FixtureKind.ROLLER,
            [
                FaceRef(0, face_at(lower, (5, 0, H / 2))),
                FaceRef(1, face_at(upper, (5, 0, 1.5 * H))),
            ],
        ),
    ]
    project.connections = [
        Connection(
            ConnectionKind.CONTACT,
            [FaceRef(0, face_at(lower, (5, 5, H)))],
            [FaceRef(1, face_at(upper, (5, 5, H)))],
        )
    ]
    top = [FaceRef(1, face_at(upper, (5, 5, 2 * H)))]
    project.loads = [Load(LoadKind.FORCE, top, vector=(0, 0, force))]
    project.plasticity = True
    return project


def test_stacked_blocks_in_compression_shorten_like_one_bar():
    force = -0.5 * SY * AREA
    project = _stack(force)
    mesh = generate_mesh(project, "coarse")
    r = solve_nonlinear(project, mesh, {0: STEEL, 1: STEEL})
    assert r.nonlinear.completed and not r.nonlinear.yielded
    top = np.isclose(mesh.nodes[:, 2], 2 * H)
    assert r.displacement[top, 2].mean() == pytest.approx(force * 2 * H / (E * AREA), rel=2e-3)
    closed, total, _ = r.contact[0]
    assert closed == total  # pressed all over


def test_stacked_blocks_collapse_like_one_bar():
    """Nearly no hardening: as for the single bar, the stack carries σy + H·0.5."""
    project = _stack(-1.1 * SY * AREA)
    mesh = generate_mesh(project, "coarse")
    soft = replace(STEEL, tangent_modulus=1e-4 * E)
    r = solve_nonlinear(project, mesh, {0: soft, 1: soft})
    assert not r.nonlinear.completed
    hardening = E * soft.tangent_modulus / (E - soft.tangent_modulus)
    assert r.nonlinear.load_factor == pytest.approx((SY + 0.5 * hardening) / (1.1 * SY), rel=0.01)


def test_pulled_apart_blocks_cannot_be_held_by_contact():
    project = _stack(+0.1 * SY * AREA)  # the upper block is only held by the contact
    mesh = generate_mesh(project, "coarse")
    from kstruct.fem import SolverError

    with pytest.raises(SolverError):
        solve_nonlinear(project, mesh, {0: STEEL, 1: STEEL})


@pytest.fixture(scope="module")
def joint_mesh():
    project = _joint(force=(0, 0, 3000.0), preload=10_000.0, interface=ConnectionKind.CONTACT)
    return generate_mesh(project, "coarse")


def test_preloaded_contact_joint_below_yield_matches_the_linear_solver(joint_mesh):
    project = _joint(force=(0, 0, 3000.0), preload=10_000.0, interface=ConnectionKind.CONTACT)
    materials = {0: BOLT_STEEL, 1: BOLT_STEEL}
    linear = solve_static(project, joint_mesh, materials)
    project.plasticity = True
    r = solve_nonlinear(project, joint_mesh, materials)
    assert r.nonlinear.completed
    assert [b.axial for b in r.bolts] == pytest.approx([b.axial for b in linear.bolts], rel=1e-3)
    assert r.contact[0][0] == linear.contact[0][0]  # the same pairs pressed
    scale = np.abs(linear.displacement).max()
    assert np.abs(r.displacement - linear.displacement).max() < 2e-3 * scale


def test_every_bolt_carries_its_preload(joint_mesh):
    project = _joint(preload=10_000.0, interface=ConnectionKind.CONTACT)
    project.plasticity = True
    r = solve_nonlinear(project, joint_mesh, {0: BOLT_STEEL, 1: BOLT_STEEL})
    assert [b.axial for b in r.bolts] == pytest.approx([10_000.0] * 3, rel=1e-3)


def test_separated_joint_puts_the_whole_pull_on_the_bolts_even_while_yielding(joint_mesh):
    pull = 36_000.0  # beyond the clamping force of 3 x 10 kN, short of collapse (~40 kN)
    project = _joint(force=(0, 0, pull), preload=10_000.0, interface=ConnectionKind.CONTACT)
    project.plasticity = True
    r = solve_nonlinear(project, joint_mesh, {0: BOLT_STEEL, 1: BOLT_STEEL})
    assert r.nonlinear.completed and r.nonlinear.yielded  # the plates yield under the heads
    closed, total, _ = r.contact[0]
    assert closed < 0.2 * total
    assert sum(b.axial for b in r.bolts) >= 0.99 * pull


def test_friction_is_not_yet_supported():
    project = _joint(preload=10_000.0, interface=ConnectionKind.CONTACT)
    assert unsupported(project) is None
    project.connections[0].friction = 0.2
    assert "마찰" in unsupported(project)
