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


def _polygon(k, points, plane):
    edges = [Line2D(a, b) for a, b in zip(points, points[1:] + points[:1])]
    return k.make_wire(edges, plane)


def test_opposite_normal_hole(k):
    outer = _polygon(k, [(0, 0), (10, 0), (10, 10), (0, 10)], Plane.xy())
    flipped = Plane((0, 0, 0), (0, 0, -1), (1, 0, 0))
    hole = k.make_wire([Circle2D((5, -5), 2)], flipped)
    plate = k.extrude(k.make_face(outer, [hole]), 5)
    assert k.validate(plate).valid
    assert k.mass_properties(plate).volume == pytest.approx(
        5 * (100 - 4 * math.pi), abs=0.2
    )


@pytest.mark.parametrize("left", [0, -5e-8])
def test_revolve_touching_axis(k, left):
    wire = _polygon(k, [(left, 0), (5, 0), (5, 6), (left, 6)], Plane.xz())
    shape = k.revolve(k.make_face(wire), (0, 0, 0), (0, 0, 1), math.tau)
    assert k.validate(shape).valid
    assert k.mass_properties(shape).volume == pytest.approx(150 * math.pi, rel=0.002)


def test_revolve_crossing_axis(k):
    wire = _polygon(k, [(-2, 0), (5, 0), (5, 6), (-2, 6)], Plane.xz())
    with pytest.raises(
        KernelError, match="Profile must not cross the revolve axis"
    ) as exc:
        k.revolve(k.make_face(wire), (0, 0, 0), (0, 0, 1), math.tau)
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "revolve")


@pytest.mark.parametrize(
    "top",
    [
        Plane((0, 0, 10), (0, 0, 1), (0, 1, 0)),
        Plane((0, 0, 10), (0, 0, -1), (1, 0, 0)),
    ],
)
def test_loft_world_alignment(k, top):
    square = [(-2, -2), (2, -2), (2, 2), (-2, 2)]
    shape = k.loft([_polygon(k, square, Plane.xy()), _polygon(k, square, top)])
    assert k.validate(shape).valid
    assert k.mass_properties(shape).volume == pytest.approx(160)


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


@pytest.mark.parametrize("n", [6, 3])
def test_draft_regular_prism(k, n):
    angles = [i * math.tau / n for i in range(n)]
    points = [(10 * math.cos(t), 10 * math.sin(t)) for t in angles]
    prism = k.extrude(k.make_face(_polygon(k, points, Plane.xy())), 10)
    sides = [f.id for f in k.entities(prism, "face") if abs(f.normal_or_axis[2]) < 0.5]
    angle = math.atan(0.1)
    shape = k.draft(prism, sides, (0, 0, 1), angle, Plane.xy())
    assert k.validate(shape).valid
    faces = k.entities(shape, "face")
    assert len(faces) == n + 2
    assert all(f.geom_type == "plane" for f in faces)
    slopes = [f.normal_or_axis[2] for f in faces if abs(f.normal_or_axis[2]) < 0.5]
    assert slopes == pytest.approx([-math.sin(angle)] * n)
    apothem = 10 * math.cos(math.pi / n)
    base, top = [n * a**2 * math.tan(math.pi / n) for a in (apothem, apothem + 1)]
    expected = 10 / 3 * (base + top + math.sqrt(base * top))
    assert k.mass_properties(shape).volume == pytest.approx(expected)


def test_boolean_cylinder_radii(k):
    def radii(shape):
        return sorted(
            f.radius for f in k.entities(shape, "face") if f.geom_type == "cylinder"
        )

    shaft = k.make_cylinder(5, 20, Plane.xy())
    slot = k.make_box(10, 2, 20, Plane((2, -1, 0), (0, 0, 1), (1, 0, 0)))
    assert radii(k.boolean("cut", shaft, [slot])) == pytest.approx([5], abs=0.02)

    boss = k.make_cylinder(5, 20, Plane((6, 0, 0), (0, 0, 1), (1, 0, 0)))
    assert radii(k.boolean("union", shaft, [boss])) == pytest.approx([5, 5], abs=0.02)

    bore = k.make_cylinder(2, 20, Plane((-10, 0, 10), (1, 0, 0), (0, 1, 0)))
    assert radii(k.boolean("cut", shaft, [bore])) == pytest.approx([2, 5], abs=0.02)


def test_extruded_ellipse_is_not_cylindrical(k):
    angles = [i * math.tau / 32 for i in range(32)]
    ellipse = Spline2D(
        [(5 * math.cos(t), 4 * math.sin(t)) for t in angles], closed=True
    )
    shape = k.extrude(k.make_face(k.make_wire([ellipse], Plane.xy())), 10)
    assert sorted(f.geom_type for f in k.entities(shape, "face")) == [
        "nurbs",
        "plane",
        "plane",
    ]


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


def test_self_intersecting_2d_wire_rejected(k):
    # Bowtie polygon crosses itself in the interior.
    bowtie = [(0, 0), (10, 10), (10, 0), (0, 10)]
    with pytest.raises(KernelError) as exc:
        _polygon(k, bowtie, Plane.xy())
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_wire")

    # Figure-8 polygon touching at a shared vertex.
    figure8 = [(0, 0), (5, 0), (5, 5), (0, 0), (-5, 0), (-5, -5)]
    with pytest.raises(KernelError) as exc:
        _polygon(k, figure8, Plane.xy())
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_wire")

    # Collinear overlapping non-adjacent edges.
    collinear_overlap = [(0, 0), (10, 0), (10, 5), (3, 5), (3, 0), (7, 0), (7, 8), (0, 8)]
    with pytest.raises(KernelError) as exc:
        _polygon(k, collinear_overlap, Plane.xy())
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_wire")

    # Valid concave L-shape and valid polygon with a collinear split edge still work.
    l_shape = [(0, 0), (5, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    solid = k.extrude(k.make_face(_polygon(k, l_shape, Plane.xy())), 5)
    assert k.validate(solid).valid
    assert k.mass_properties(solid).volume == pytest.approx(5 * (40 + 24))


def test_invalid_holes_rejected(k):
    outer = _polygon(k, [(0, 0), (10, 0), (10, 10), (0, 10)], Plane.xy())

    # Hole completely outside outer wire.
    outside = _polygon(k, [(12, 2), (16, 2), (16, 6), (12, 6)], Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.make_face(outer, [outside])
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_face")

    # Hole crossing outer boundary.
    crossing = _polygon(k, [(8, 3), (12, 3), (12, 7), (8, 7)], Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.make_face(outer, [crossing])
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_face")

    # Hole touching outer boundary along an edge.
    touching_edge = _polygon(k, [(0, 3), (4, 3), (4, 7), (0, 7)], Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.make_face(outer, [touching_edge])
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_face")

    # Hole enclosing outer boundary.
    enclosing = _polygon(k, [(-2, -2), (12, -2), (12, 12), (-2, 12)], Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.make_face(outer, [enclosing])
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_face")

    # Two overlapping holes inside outer wire.
    hole_a = _polygon(k, [(1, 1), (5, 1), (5, 5), (1, 5)], Plane.xy())
    hole_b = _polygon(k, [(4, 4), (8, 4), (8, 8), (4, 8)], Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.make_face(outer, [hole_a, hole_b])
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_face")

    # Two holes touching at a shared vertex.
    hole_touch = _polygon(k, [(5, 5), (8, 5), (8, 8), (5, 8)], Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.make_face(outer, [hole_a, hole_touch])
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_face")

    # Two disjoint strictly interior holes succeed.
    hole_c = _polygon(k, [(6, 6), (9, 6), (9, 9), (6, 9)], Plane.xy())
    plate = k.extrude(k.make_face(outer, [hole_a, hole_c]), 4)
    assert k.validate(plate).valid
    assert k.mass_properties(plate).volume == pytest.approx(4 * (100 - 16 - 9))


def test_validate_multi_solid_disjoint_and_split_bar(k):
    b1 = k.make_box(10, 10, 10, Plane.xy())
    b2 = k.transform(k.make_box(10, 10, 10, Plane.xy()), mat4_translate(30, 0, 0))
    disjoint = k.boolean("union", b1, [b2])
    rep = k.validate(disjoint)
    assert not rep.valid and rep.is_closed_manifold
    assert rep.solid_count == 2
    assert any("Expected 1 connected solid, found 2" in issue for issue in rep.issues)
    rep_opt_in = k.validate(disjoint, allow_multi_solid=True)
    assert rep_opt_in.valid and rep_opt_in.is_closed_manifold
    assert rep_opt_in.solid_count == 2

    bar = k.make_box(30, 10, 10, Plane.xy())
    cutter = k.transform(
        k.make_box(4, 20, 20, Plane.xy(-5)), mat4_translate(13, -5, 0)
    )
    split = k.boolean("cut", bar, [cutter])
    split_rep = k.validate(split)
    assert not split_rep.valid and split_rep.solid_count == 2
    assert k.validate(split, allow_multi_solid=True).valid


@pytest.mark.parametrize(
    "offset,expected_issue",
    [
        ((10, 10, 0), "Non-manifold shared edge detected"),
        ((10, 10, 10), "Non-manifold pinch vertex detected"),
    ],
)
def test_validate_non_manifold_edge_and_vertex_touch(k, offset, expected_issue):
    b1 = k.make_box(10, 10, 10, Plane.xy())
    b2 = k.transform(b1, mat4_translate(*offset))
    union = k.boolean("union", b1, [b2])
    for allow_multi in (False, True):
        rep = k.validate(union, allow_multi_solid=allow_multi)
        assert not rep.valid and not rep.is_closed_manifold
        assert any(expected_issue in issue for issue in rep.issues)


@pytest.mark.parametrize(
    "matrix",
    [
        (2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1),  # uniform scale
        (2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),  # non-uniform scale
        (1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),  # shear
        (-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),  # det=-1 reflection
        (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2),  # bad bottom row
        (1, 0, 0, math.nan, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),  # non-finite
    ],
)
def test_transform_rejects_non_rigid_and_reflection(k, matrix):
    box = k.make_box(10, 10, 10, Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.transform(box, matrix)
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "transform")


@pytest.mark.parametrize(
    "angle_rad", [math.radians(450), -math.radians(450), 0.0, math.nan, math.inf]
)
def test_revolve_rejects_invalid_angle(k, angle_rad):
    wire = _polygon(k, [(2, 0), (5, 0), (5, 6), (2, 6)], Plane.xz())
    profile = k.make_face(wire)
    with pytest.raises(KernelError) as exc:
        k.revolve(profile, (0, 0, 0), (0, 0, 1), angle_rad)
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "revolve")


@pytest.mark.parametrize(
    "origin,direction",
    [
        ((0, 0, 0), (math.nan, 0, 1)),
        ((0, math.inf, 0), (0, 0, 1)),
        ((0, 0, 0), (0, 0, 0)),
    ],
)
def test_revolve_rejects_invalid_axis(k, origin, direction):
    wire = _polygon(k, [(2, 0), (5, 0), (5, 6), (2, 6)], Plane.xz())
    profile = k.make_face(wire)
    with pytest.raises(KernelError) as exc:
        k.revolve(profile, origin, direction, math.pi / 2)
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "revolve")


def test_make_cone_validation(k):
    for r1, r2, height in [
        (5, 5, 10),
        (-1, 2, 10),
        (2, -1, 10),
        (4, 2, 0),
        (4, 2, -5),
        (math.inf, 2, 10),
        (4, 2, math.nan),
    ]:
        with pytest.raises(KernelError) as exc:
            k.make_cone(r1, r2, height, Plane.xy())
        assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_cone")

    for r1, r2 in [(4, 0), (0, 4), (4, 2)]:
        cone = k.make_cone(r1, r2, 10, Plane.xy())
        assert k.validate(cone).valid


def test_mass_properties_plain_python_floats(k):
    box = k.make_box(10, 8, 6, Plane.xy())
    props = k.mass_properties(box)
    assert type(props.volume) is float
    assert type(props.surface_area) is float
    assert all(type(x) is float for x in props.center_of_mass)
    assert all(type(v) is float for row in props.inertia_tensor for v in row)


def test_interference_parity_with_occt_and_aabb_broadphase(k, monkeypatch):
    import cad.kernel.manifold as manifold_mod
    from cad.kernel.occt import OcctKernel

    with pytest.raises(KernelError) as exc:
        k.interference({}, clearance_tol=-0.1)
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "interference")

    occt = OcctKernel()
    try:
        for offset in (10.0, 10.25):
            mf_a = k.make_box(10, 10, 10, Plane.xy())
            mf_b = k.transform(mf_a, mat4_translate(offset, 0, 0))
            oc_a = occt.make_box(10, 10, 10, Plane.xy())
            oc_b = occt.transform(oc_a, mat4_translate(offset, 0, 0))
            for tol in (0.0, 0.25, 0.5):
                mf_res = k.interference({"a": mf_a, "b": mf_b}, clearance_tol=tol)
                oc_res = occt.interference({"a": oc_a, "b": oc_b}, clearance_tol=tol)
                assert len(mf_res) == len(oc_res)
                for mf_item, oc_item in zip(mf_res, oc_res, strict=True):
                    assert (mf_item.part_a, mf_item.part_b) == (
                        oc_item.part_a,
                        oc_item.part_b,
                    )
                    assert mf_item.min_distance == pytest.approx(
                        oc_item.min_distance, abs=1e-6
                    )
                    assert mf_item.overlap_volume == pytest.approx(
                        oc_item.overlap_volume, abs=1e-6
                    )
    finally:
        occt.close()

    # AABB broad-phase skips exact distance/boolean for well-separated pairs.
    calls = []
    real_distance = manifold_mod._distance

    def spy_distance(*args, **kwargs):
        calls.append(args)
        return real_distance(*args, **kwargs)

    monkeypatch.setattr(manifold_mod, "_distance", spy_distance)
    box_a = k.make_box(10, 10, 10, Plane.xy())
    box_far = k.transform(box_a, mat4_translate(25, 0, 0))
    assert k.interference({"a": box_a, "b": box_far}, clearance_tol=5.0) == []
    assert calls == []


def test_validate_partial_edge_contact_and_positive_gap_control(k):
    def box(x, y, z, w, h, d):
        return k.transform(k.make_box(w, h, d, Plane.xy()), mat4_translate(x, y, z))

    two_solid_contact = k.boolean(
        "union", box(0, 0, 0, 10, 10, 10), [box(10, 10, 2, 5, 5, 3)]
    )
    bridged_contact = k.boolean(
        "union",
        box(0, 0, 0, 10, 10, 10),
        [
            box(10, 10, 2, 5, 5, 3),
            box(1, 1, 1, 3, 3, 15),
            box(1, 1, 13, 14, 14, 3),
            box(12, 12, 3, 2, 2, 11),
        ],
    )
    for shape, expected_solids in ((two_solid_contact, 2), (bridged_contact, 1)):
        for allow_multi in (False, True):
            rep = k.validate(shape, allow_multi_solid=allow_multi)
            assert not rep.valid and not rep.is_closed_manifold
            assert rep.solid_count == expected_solids
            assert any("Non-manifold" in issue for issue in rep.issues)

    # Positive-gap controls pass cleanly under the matching solid-count policy.
    two_solid_gap = k.boolean(
        "union", box(0, 0, 0, 10, 10, 10), [box(10.01, 10, 2, 5, 5, 3)]
    )
    rep_two = k.validate(two_solid_gap, allow_multi_solid=True)
    assert rep_two.valid and rep_two.is_closed_manifold and rep_two.solid_count == 2

    bridged_gap = k.boolean(
        "union",
        box(0, 0, 0, 10, 10, 10),
        [
            box(10.01, 10, 2, 5, 5, 3),
            box(1, 1, 1, 3, 3, 15),
            box(1, 1, 13, 14, 14, 3),
            box(12, 12, 3, 2, 2, 11),
        ],
    )
    rep_bridged = k.validate(bridged_gap)
    assert (
        rep_bridged.valid
        and rep_bridged.is_closed_manifold
        and rep_bridged.solid_count == 1
    )


def test_large_spline_within_worker_budget_and_distant_block_crossing(k, tmp_path):
    from cad.runtime import BuildOptions, build_model

    # 1,500-control closed circular spline -> 24,000 sampled edges within worker limit.
    script = tmp_path / "spline_model.py"
    script.write_text(
        """\
import math
from cad.dsl import Plane, Sketch
pts = [
    (10.0 * math.cos(i * math.tau / 1500), 10.0 * math.sin(i * math.tau / 1500))
    for i in range(1500)
]
RESULT = Sketch(Plane.xy()).spline(pts, closed=True).extrude(5.0)
""",
        encoding="utf-8",
    )
    report = build_model(script, BuildOptions(kernel="manifold", render_views=False))
    assert report.ok and report.stage_reached == 2, report.errors
    assert report.bodies[0].volume == pytest.approx(500.0 * math.pi, rel=1e-3)

    # Crossing between segments separated by multiple sweep blocks (> 512 edges apart).
    n = 1000
    pts = [
        (10.0 * math.cos(i * math.tau / n), 10.0 * math.sin(i * math.tau / n))
        for i in range(n)
    ]
    # Pull vertex 500 across the interior past edge (0 -> 1) on the far side.
    pts[500] = (12.0, 0.0)
    with pytest.raises(KernelError) as exc:
        _polygon(k, pts, Plane.xy())
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_wire")

    # Crossing between two large loops separated across distant blocks.
    outer = _polygon(
        k,
        [
            (20.0 * math.cos(i * math.tau / 700), 20.0 * math.sin(i * math.tau / 700))
            for i in range(700)
        ],
        Plane.xy(),
    )
    hole_pts = [
        (5.0 * math.cos(i * math.tau / 700), 5.0 * math.sin(i * math.tau / 700))
        for i in range(700)
    ]
    valid_hole = _polygon(k, hole_pts, Plane.xy())
    assert k.validate(k.extrude(k.make_face(outer, [valid_hole]), 2.0)).valid

    # Pull vertex 350 outward at (-5, 0) -> (-25, 0) so the hole stays simple
    # while crossing the outer boundary at (-20, 0).
    hole_pts[350] = (-25.0, 0.0)
    crossing_hole = _polygon(k, hole_pts, Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.make_face(outer, [crossing_hole])
    assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_face")


def test_nested_small_holes_rejected_and_disjoint_small_holes_accepted(k):
    outer = k.make_wire([Circle2D((0, 0), 10.0)], Plane.xy())
    big_hole = k.make_wire([Circle2D((0, 0), 2.0)], Plane.xy())
    tiny_nested = k.make_wire([Circle2D((0, 0), 0.0005)], Plane.xy())
    tiny_disjoint_a = k.make_wire([Circle2D((-5, 0), 0.0005)], Plane.xy())
    tiny_disjoint_b = k.make_wire([Circle2D((5, 0), 0.0005)], Plane.xy())

    for holes in ([big_hole, tiny_nested], [tiny_nested, big_hole]):
        with pytest.raises(KernelError) as exc:
            k.make_face(outer, holes)
        assert (exc.value.code, exc.value.op) == ("INVALID_INPUT", "make_face")

    # Disjoint tiny holes (both with each other and alongside a larger hole) pass.
    for holes in (
        [tiny_disjoint_a, tiny_disjoint_b],
        [big_hole, tiny_disjoint_b],
    ):
        solid = k.extrude(k.make_face(outer, holes), 2.0)
        assert k.validate(solid).valid
