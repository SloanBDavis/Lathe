import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cad.kernel import get_kernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.protocol import (
    Arc2D,
    Circle2D,
    KernelError,
    Line2D,
    Plane,
    Spline2D,
    mat4_identity,
    mat4_translate,
)
from tests.kernel_conformance import run_kernel_conformance_suite


@pytest.fixture
def k():
    kernel = get_kernel("manifold")
    yield kernel
    kernel.close()


def test_conformance():
    run_kernel_conformance_suite(ManifoldKernel)


def test_no_ocp():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys, tempfile
from cad.kernel import get_kernel
from cad.kernel.protocol import Plane, mat4_identity
k = get_kernel('manifold')
with tempfile.TemporaryDirectory() as directory:
    path = directory + '/box.step'
    k.export_step({'box': (k.make_box(3,4,5,Plane.xy()),mat4_identity())},path)
    assert k.validate(k.import_step(path)['box']).valid
k.close()
assert "OCP" not in sys.modules
""",
        ],
        check=True,
    )


def test_loft(k):
    base = k.make_wire([Circle2D((0, 0), 4)], Plane.xy())
    top = k.make_face(k.make_wire([Circle2D((0, 0), 2)], Plane.xy(6)))
    shape = k.loft([base, top], ruled=True)
    assert k.validate(shape).valid
    assert k.mass_properties(shape).volume == pytest.approx(56 * math.pi, rel=0.005)
    square = k.make_wire(
        [
            Line2D(a, b)
            for a, b in zip(
                [(-2, -2), (2, -2), (2, 2), (-2, 2)],
                [(2, -2), (2, 2), (-2, 2), (-2, -2)],
            )
        ],
        Plane.xy(6),
    )
    transition = k.loft([base, square])
    assert k.validate(transition).valid
    assert k.bounding_box(transition).size == pytest.approx((8, 8, 6))


def test_sweep_hollow_bend(k):
    outer, hole = [k.make_wire([Circle2D((0, 0), r)], Plane.xy()) for r in (2, 1)]
    profile = k.make_face(outer, [hole])
    path = k.make_wire([Arc2D((0, 0), (10, 10), (20, 0))], Plane.xz())
    tube = k.sweep(profile, path)
    assert k.validate(tube).valid
    assert k.mass_properties(tube).volume == pytest.approx(
        3 * math.pi * 10 * math.pi, rel=0.01
    )
    path = k.make_wire([Spline2D([(0, 0), (0, 5), (0, 10)])], Plane.xz())
    assert k.mass_properties(k.sweep(profile, path)).volume == pytest.approx(
        30 * math.pi, rel=0.005
    )


def test_modifiers(k):
    shape = k.make_box(10, 8, 6, Plane.xy())
    edge = next(e for e in k.entities(shape, "edge") if e.normal_or_axis[2] > 0.99)
    top = max(k.entities(shape, "face"), key=lambda f: f.centroid[2])
    side = max(k.entities(shape, "face"), key=lambda f: f.centroid[0])
    for result, volume in [
        (k.chamfer(shape, [edge.id], 1, 2), 474),
        (k.fillet(shape, [edge.id], 1), 480 - 6 * (1 - math.pi / 4)),
        (k.shell(shape, [top.id], 1), 480 - 8 * 6 * 5),
        (k.draft(shape, [side.id], (0, 0, 1), math.atan(1 / 6), Plane.xy()), 504),
    ]:
        assert k.validate(result).valid
        assert k.mass_properties(result).volume == pytest.approx(volume, abs=0.01)
    with pytest.raises(KernelError, match="FILLET_FAILED"):
        k.chamfer(shape, [edge.id], -1)
    assert k.mass_properties(shape).volume == pytest.approx(480)


def test_pick_ranges(k):
    shape = k.make_cylinder(3, 7, Plane.xy())
    mesh = k.tessellate(shape)
    assert tuple(k.entities(shape, "face")) == mesh.faces
    assert tuple(k.entities(shape, "edge")) == mesh.edges
    assert sorted(f.geom_type for f in mesh.faces) == ["cylinder", "plane", "plane"]
    assert len(mesh.edges) == 2
    for f, (start, count) in zip(mesh.faces, mesh.face_tri_ranges):
        points = mesh.positions[mesh.indices[start : start + count]].reshape(-1, 3)
        assert points.min(axis=0) == pytest.approx(f.bbox.min_pt)
        assert points.max(axis=0) == pytest.approx(f.bbox.max_pt)
        if f.geom_type == "cylinder":
            assert f.radius == pytest.approx(3)
            assert count == 128
    for e, (start, count) in zip(mesh.edges, mesh.edge_seg_ranges):
        assert e.geom_type == "circle" and count == 64
        points = mesh.edge_positions[2 * start : 2 * (start + count)]
        np.testing.assert_allclose(points[:, 2], e.centroid[2])
        np.testing.assert_allclose(np.linalg.norm(points[:, :2], axis=1), 3, atol=1e-6)
    sphere = k.make_sphere(3, (1, 2, 3))
    t = k.tessellate(sphere)
    assert len(t.faces) == 1 and t.faces[0].geom_type == "sphere"
    assert t.edge_seg_ranges.shape == (0, 2)
    assert t.edge_positions.shape == (0, 3)


def test_step(k, tmp_path):
    box = k.make_box(10, 10, 5, Plane.xy())
    pin = k.make_cylinder(2, 5, Plane.xy())
    plate = k.boolean("cut", box, [k.transform(pin, mat4_translate(5, 5, 0))])
    path = tmp_path / "assembly.step"
    k.export_step(
        {"plate": (plate, mat4_identity()), "pin's #1": (pin, mat4_translate(5, 5, 8))},
        str(path),
    )
    text = path.read_text()
    for token in (
        "ISO-10303-21",
        "AUTOMOTIVE_DESIGN",
        "FACETED_BREP",
        "CLOSED_SHELL",
        "FACE_OUTER_BOUND",
        "POLY_LOOP",
    ):
        assert token in text
    result = k.import_step(str(path))
    assert set(result) == {"plate", "pin's #1"}
    for name, original in [("plate", plate), ("pin's #1", pin)]:
        assert k.validate(result[name]).valid
        assert k.mass_properties(result[name]).volume == pytest.approx(
            k.mass_properties(original).volume
        )
    assert k.bounding_box(result["pin's #1"]).center == pytest.approx((5, 5, 10.5))
    path.write_text("bad STEP")
    with pytest.raises(KernelError, match="IO_ERROR"):
        k.import_step(str(path))


def test_distance_and_components(k):
    a = k.make_box(10, 2, 2, Plane.xy())
    b = k.transform(k.make_box(2, 10, 2, Plane.xy()), mat4_translate(4, -4, 5))
    gap = k.min_distance(a, b)
    assert gap.distance == pytest.approx(3)
    assert math.dist(gap.point_a, gap.point_b) == pytest.approx(3)
    assert not k.interference({"a": a, "b": b}, 2)
    compound = k.boolean("union", a, [b])
    assert k.validate(compound).solid_count == 2
    assert len(k.entities(compound, "solid")) == 2
    assert len(k.entities(compound, "vertex")) == 16
    with pytest.raises(KernelError, match="BOOLEAN_FAILED"):
        k.boolean("intersect", a, [b])


@pytest.mark.parametrize(
    "name,hint", [("smlib", "SmApiBrep"), ("rust_brep", "brep_kernel")]
)
def test_unavailable(name, hint, monkeypatch):
    for module in ("smlib", "pxr.UsdBrep", "brep_kernel"):
        monkeypatch.setitem(sys.modules, module, None)
    kernel = get_kernel(name)
    caps = kernel.capabilities()
    assert caps.name == name and caps.version == "unavailable"
    assert caps.usd_brep_native == (name == "smlib")
    with pytest.raises(KernelError) as exc:
        kernel.make_box(1, 2, 3, Plane.xy())
    assert exc.value.code == "UNSUPPORTED_OP" and exc.value.op == "make_box"
    assert hint in exc.value.message
    kernel.close()


@pytest.mark.parametrize(
    "name,module,factory",
    [("smlib", "smlib", "SmApiBrep"), ("rust_brep", "brep_kernel", "Kernel")],
)
def test_bridge_dispatch(name, module, factory, monkeypatch):
    binding = SimpleNamespace(__version__="1.2.3")
    setattr(binding, factory, lambda: SimpleNamespace(make_box=lambda *args: args))
    monkeypatch.setitem(sys.modules, module, binding)
    kernel = get_kernel(name)
    assert kernel.capabilities().version == "1.2.3"
    assert kernel.make_box(2, 3, 4, Plane.xy()) == (2, 3, 4, Plane.xy())
    kernel.close()
