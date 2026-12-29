"""Tests for T022: NURBS/Bezier surfaces, Coons/Filling patches, open sheets & sewing."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from cad.dsl import (
    Part,
    Plane,
    Sketch,
    Surface,
    Wire3D,
    build_context,
    mat4_translate,
)
from cad.kernel import get_kernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import FaceId, KernelError, Line2D, ShapeId, WireId


@pytest.fixture
def occt():
    kernel = OcctKernel()
    yield kernel
    kernel.close()


@pytest.fixture
def manifold():
    kernel = ManifoldKernel()
    yield kernel
    kernel.close()


@pytest.fixture
def ctx(occt):
    with build_context(occt) as context:
        yield context


def _point_to_surface_distance(surface: Surface, point: tuple[float, float, float]) -> float:
    """Measure distance from a 3D point to a surface via a tiny probe sphere."""
    probe_r = 1e-4
    probe = Part.sphere(probe_r, point)
    dist = surface.min_distance(probe).distance
    # dist is surface-to-sphere; point-to-surface <= dist + probe_r.
    return max(0.0, dist + probe_r) if dist > 0.0 else probe_r


# --- 1. BSpline / Interpolate / Bezier Surfaces + Thicken ---


def test_interpolate_saddle_surface_and_thicken(ctx):
    xs = [-5.0, -5.0 / 3.0, 5.0 / 3.0, 5.0]
    ys = [-5.0, -5.0 / 3.0, 5.0 / 3.0, 5.0]
    grid = [[(x, y, 0.02 * (x * x - y * y)) for y in ys] for x in xs]

    surf = Surface.interpolate(grid)
    flat_area = 10.0 * 10.0
    area = surf.area()
    assert area > flat_area

    bb = surf.bbox()
    assert bb.min_pt[0] == pytest.approx(-5.0, abs=1e-3)
    assert bb.max_pt[0] == pytest.approx(5.0, abs=1e-3)
    assert bb.min_pt[2] == pytest.approx(-0.5, abs=1e-2)
    assert bb.max_pt[2] == pytest.approx(0.5, abs=1e-2)

    solid = surf.thicken(2.0)
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert solid.mass_properties().volume == pytest.approx(area * 2.0, rel=0.05)


def test_bspline_surface_non_rational_rational_and_periodic(ctx):
    poles = [
        [(i * 4.0, j * 4.0, 2.0 if (1 <= i <= 2 and 1 <= j <= 2) else 0.0) for j in range(4)]
        for i in range(4)
    ]
    surf_plain = Surface.bspline(poles, u_degree=3, v_degree=3)
    assert surf_plain.area() > 144.0

    weights = [
        [3.0 if (1 <= i <= 2 and 1 <= j <= 2) else 1.0 for j in range(4)]
        for i in range(4)
    ]
    surf_rational = Surface.bspline(poles, u_degree=3, v_degree=3, weights=weights)
    assert surf_rational.area() > surf_plain.area()
    assert surf_rational.bbox().max_pt[2] > surf_plain.bbox().max_pt[2]

    thick = surf_rational.thicken(1.5)
    rep = thick.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1

    # Periodic closed tube in U, open in V.
    nu, nv = 6, 4
    tube_poles = [
        [
            (
                8.0 * math.cos(math.tau * i / nu),
                8.0 * math.sin(math.tau * i / nu),
                j * 4.0,
            )
            for j in range(nv)
        ]
        for i in range(nu)
    ]
    tube = Surface.bspline(tube_poles, u_degree=3, v_degree=3, u_periodic=True)
    assert tube.area() > 0.0
    tube_bb = tube.bbox()
    assert tube_bb.min_pt[2] == pytest.approx(0.0, abs=1e-4)
    assert tube_bb.max_pt[2] == pytest.approx(12.0, abs=1e-4)


def test_bezier_surface_rational_and_thicken(ctx):
    poles = [
        [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 10.0, 0.0)],
        [(5.0, 0.0, 0.0), (5.0, 5.0, 4.0), (5.0, 10.0, 0.0)],
        [(10.0, 0.0, 0.0), (10.0, 5.0, 0.0), (10.0, 10.0, 0.0)],
    ]
    weights = [
        [1.0, 1.0, 1.0],
        [1.0, 3.0, 1.0],
        [1.0, 1.0, 1.0],
    ]
    plain = Surface.bezier(poles)
    rational = Surface.bezier(poles, weights=weights)
    assert rational.area() > plain.area() > 100.0
    assert rational.bbox().max_pt[2] > plain.bbox().max_pt[2]

    solid = rational.thicken(1.5)
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert solid.mass_properties().volume > rational.area() * 1.4

    # Symmetric thickening cancels first-order curvature expansion (V ~= A * t).
    sym_solid = rational.thicken(1.5, symmetric=True)
    sym_rep = sym_solid.validate()
    assert sym_rep.valid and sym_rep.is_closed_manifold and sym_rep.solid_count == 1
    assert sym_solid.mass_properties().volume == pytest.approx(
        rational.area() * 1.5, rel=0.05
    )


# --- 2. Coons & N-Sided Constrained Filling Patches ---


@pytest.mark.parametrize("style", ["coons", "stretch", "curved"])
def test_coons_4_sided_warped_dome(ctx, style):
    w1 = Wire3D().spline([(0, 0, 0), (5, 0, 1.5), (10, 0, 0)])
    w2 = Wire3D().spline([(10, 0, 0), (10, 5, 1.5), (10, 10, 0)])
    w3 = Wire3D().spline([(10, 10, 0), (5, 10, 1.5), (0, 10, 0)])
    w4 = Wire3D().spline([(0, 10, 0), (0, 5, 1.5), (0, 0, 0)])

    dome = Surface.coons([w1, w2, w3, w4], style=style)
    assert dome.area() > 100.0
    solid = dome.thicken(1.2)
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1


def test_coons_2_sided_3_sided_and_reordered_lines(ctx):
    # 2-sided Coons between opposite curves (with reversed second curve).
    a = Wire3D().move_to(0, 0, 0).line_to(10, 0, 0)
    b = Wire3D().move_to(10, 10, 2).line_to(0, 10, 0)
    s2 = Surface.coons([a, b], style="coons")
    assert s2.area() > 100.0

    # 3-sided triangular Coons patch (degree-1 straight lines elevated cleanly).
    t1 = Wire3D().move_to(0, 0, 0).line_to(10, 0, 0)
    t2 = Wire3D().move_to(10, 0, 0).line_to(5, 10, 2)
    t3 = Wire3D().move_to(5, 10, 2).line_to(0, 0, 0)
    s3 = Surface.coons([t1, t2, t3], style="coons")
    assert s3.area() > 50.0

    # 4-sided straight-line boundary passed out of cyclic order & with reversed edges.
    e_bot = Wire3D().move_to(0, 0, 0).line_to(10, 0, 0)
    e_top = Wire3D().move_to(0, 10, 0).line_to(10, 10, 2)
    e_left = Wire3D().move_to(0, 0, 0).line_to(0, 10, 0)
    e_right = Wire3D().move_to(10, 0, 0).line_to(10, 10, 2)
    s4 = Surface.coons([e_bot, e_top, e_left, e_right], style="coons")
    assert s4.area() > 100.0
    assert s4.thicken(1.0).validate().valid


def test_filling_4_sided_with_interior_constraint_point(ctx):
    w1 = Wire3D().move_to(0, 0, 0).line_to(10, 0, 0)
    w2 = Wire3D().move_to(10, 0, 0).line_to(10, 10, 0)
    w3 = Wire3D().move_to(10, 10, 0).line_to(0, 10, 0)
    w4 = Wire3D().move_to(0, 10, 0).line_to(0, 0, 0)

    target = (5.0, 5.0, 3.0)
    patch = Surface.filling([w1, w2, w3, w4], constraint_points=[target])
    assert patch.area() > 100.0
    assert _point_to_surface_distance(patch, target) < 1e-2

    solid = patch.thicken(1.5)
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1


def test_filling_5_sided_pentagonal_nonplanar_patch(ctx):
    pts = [
        (0.0, 0.0, 0.0),
        (10.0, 0.0, 0.6),
        (12.0, 8.0, 1.5),
        (5.0, 13.0, 0.9),
        (-2.0, 7.0, 0.3),
    ]
    wires = [
        Wire3D().move_to(*pts[i]).line_to(*pts[(i + 1) % len(pts)])
        for i in range(len(pts))
    ]
    patch = Surface.filling(wires)
    assert patch.area() > 100.0

    solid = patch.thicken(1.2)
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1


def test_filling_with_g1_and_g2_support_faces(ctx):
    # Planar support face lying on z=0 for y in [-6, 0], x in [0, 10].
    support = Surface.planar(
        Sketch(Plane.xy()).polygon([(0, -6), (10, -6), (10, 0), (0, 0)])
    )
    # Smooth side profiles starting tangent and zero-curvature to z=0 at y=0.
    e0 = Wire3D().move_to(0, 0, 0).line_to(10, 0, 0)
    e1 = Wire3D().bezier([(10, 0, 0), (10, 3, 0), (10, 6, 0), (10, 10, 3)])
    e2 = Wire3D().move_to(10, 10, 3).line_to(0, 10, 3)
    e3 = Wire3D().bezier([(0, 10, 3), (0, 6, 0), (0, 3, 0), (0, 0, 0)])

    for cont in ("g1", "g2"):
        patch = Surface.filling(
            [e0, e1, e2, e3],
            continuity=cont,
            support_faces=[(0, support)],
        )
        assert patch.area() > 100.0
        # Sew the support face and the tangent patch into one continuous open shell.
        joined = Surface.sew([support, patch])
        assert joined.area() == pytest.approx(support.area() + patch.area(), rel=1e-3)

    # Also test curved (revolved cylindrical) support face with G1 continuity.
    cyl_wire = Wire3D().move_to(10, 0, -5).line_to(10, 0, 0)
    cyl_support = Surface.revolve(cyl_wire, (0, 0, 0), (0, 0, 1), angle_deg=60.0)
    c60, s60 = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
    c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    arc_edge = Wire3D().move_to(10, 0, 0).arc_to((10 * c30, 10 * s30, 0), (10 * c60, 10 * s60, 0))
    side_a = Wire3D().move_to(10 * c60, 10 * s60, 0).line_to(10 * c60, 10 * s60, 6)
    top_arc = Wire3D().move_to(10 * c60, 10 * s60, 6).arc_to((10 * c30, 10 * s30, 6), (10, 0, 6))
    side_b = Wire3D().move_to(10, 0, 6).line_to(10, 0, 0)

    curved_patch = Surface.filling(
        [arc_edge, side_a, top_arc, side_b],
        continuity="g1",
        support_faces=[(0, cyl_support)],
    )
    assert curved_patch.area() == pytest.approx(10.0 * (math.pi / 3.0) * 6.0, rel=0.02)


# --- 3. Surface Sewing & Surface-to-Solid ---


def test_sew_6_planar_faces_to_exact_box_solid(ctx):
    bottom = Surface.planar(Sketch(Plane.xy(0)).polygon([(0, 0), (10, 0), (10, 20), (0, 20)]))
    top = Surface.planar(Sketch(Plane.xy(30)).polygon([(0, 0), (10, 0), (10, 20), (0, 20)]))
    front = Surface.planar(Sketch(Plane.xz(0)).polygon([(0, 0), (10, 0), (10, 30), (0, 30)]))
    back = Surface.planar(Sketch(Plane.xz(20)).polygon([(0, 0), (10, 0), (10, 30), (0, 30)]))
    left = Surface.planar(Sketch(Plane.yz(0)).polygon([(0, 0), (20, 0), (20, 30), (0, 30)]))
    right = Surface.planar(Sketch(Plane.yz(10)).polygon([(0, 0), (20, 0), (20, 30), (0, 30)]))

    faces = [bottom, top, front, back, left, right]
    solid = Surface.sew_to_solid(faces)
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert solid.mass_properties().volume == pytest.approx(10.0 * 20.0 * 30.0, rel=1e-6)
    assert solid.bbox().size == pytest.approx((10.0, 20.0, 30.0), abs=1e-6)

    # Open shell (missing top face) raises NON_MANIFOLD.
    open_faces = [bottom, front, back, left, right]
    with pytest.raises(KernelError) as exc:
        Surface.sew_to_solid(open_faces)
    assert exc.value.code == "NON_MANIFOLD"
    assert exc.value.op == "sew_shapes"

    # Surface.sew(make_solid=False) succeeds on open 5-face shell.
    open_shell = Surface.sew(open_faces)
    expected_open_area = 10 * 20 + 2 * (10 * 30) + 2 * (20 * 30)
    assert open_shell.area() == pytest.approx(expected_open_area, rel=1e-6)


def test_sew_box_with_curved_nurbs_top_lid_to_solid(ctx):
    # Box [0, 10] x [0, 20] with curved polynomial top lid:
    # z_top(x, y) = 30 + 0.04 * x * (10 - x) + 0.01 * y * (20 - y)
    # Exact analytical volume:
    #   int_0^10 int_0^20 z_top(x, y) dy dx
    #   = 200 * 30 + 20 * 0.04 * (10^3 / 6) + 10 * 0.01 * (20^3 / 6)
    #   = 6000 + 800/6 + 800/6 = 6000 + 800/3 = 6266.666667 mm^3
    def z_top(x: float, y: float) -> float:
        return 30.0 + 0.04 * x * (10.0 - x) + 0.01 * y * (20.0 - y)

    xs = [10.0 * i / 4.0 for i in range(5)]
    ys = [20.0 * j / 4.0 for j in range(5)]
    grid = [[(x, y, z_top(x, y)) for y in ys] for x in xs]
    top_lid = Surface.interpolate(grid)

    bottom = Surface.planar(
        Sketch(Plane.xy(0)).polygon([(0, 0), (10, 0), (10, 20), (0, 20)])
    )
    # Build the 4 side walls as ruled surfaces between bottom edges and top lid curves.
    front = Surface.ruled(
        Wire3D().move_to(0, 0, 0).line_to(10, 0, 0),
        Wire3D().spline([(x, 0.0, z_top(x, 0.0)) for x in xs]),
    )
    back = Surface.ruled(
        Wire3D().move_to(0, 20, 0).line_to(10, 20, 0),
        Wire3D().spline([(x, 20.0, z_top(x, 20.0)) for x in xs]),
    )
    left = Surface.ruled(
        Wire3D().move_to(0, 0, 0).line_to(0, 20, 0),
        Wire3D().spline([(0.0, y, z_top(0.0, y)) for y in ys]),
    )
    right = Surface.ruled(
        Wire3D().move_to(10, 0, 0).line_to(10, 20, 0),
        Wire3D().spline([(10.0, y, z_top(10.0, y)) for y in ys]),
    )

    solid = Surface.sew_to_solid([bottom, front, back, left, right, top_lid], tolerance=1e-2)
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    expected_vol = 6000.0 + 800.0 / 3.0
    assert solid.mass_properties().volume == pytest.approx(expected_vol, rel=1e-3)


# --- 4. Ruled / Extruded / Revolved / Planar Surfaces & Transforms ---


def test_ruled_twisted_blade_and_thicken(ctx):
    bottom_wire = Wire3D().move_to(-10, 0, 0).line_to(10, 0, 0)
    # Twisted 45 degrees at z = 30.
    c45, s45 = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
    twisted_top_wire = Wire3D().move_to(-10 * c45, -10 * s45, 30).line_to(10 * c45, 10 * s45, 30)

    blade_surf = Surface.ruled(bottom_wire, twisted_top_wire)
    # Straight-ruled 45-deg twisted blade pinches slightly at mid-height (~575.6 mm^2).
    assert blade_surf.area() == pytest.approx(575.59, rel=1e-3)

    blade_solid = blade_surf.thicken(1.5)
    rep = blade_solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert blade_solid.mass_properties().volume == pytest.approx(
        blade_surf.area() * 1.5, rel=0.05
    )


def test_extruded_revolved_planar_and_transforms(ctx):
    # Extruded open arc sheet.
    arc_wire = Wire3D().move_to(5, 0, 0).arc_to((0, 5, 0), (-5, 0, 0))
    extruded = Surface.extrude(arc_wire, (0, 0, 1), 10.0)
    assert extruded.area() == pytest.approx(math.pi * 5.0 * 10.0, rel=1e-4)
    assert extruded.thicken(1.0).validate().valid

    # Revolved open conical frustum sheet.
    slant = Wire3D().move_to(6, 0, 0).line_to(3, 0, 4)
    revolved = Surface.revolve(slant, (0, 0, 0), (0, 0, 1), angle_deg=180.0)
    slant_len = math.hypot(3.0, 4.0)
    expected_cone_area = 0.5 * math.pi * (6.0 + 3.0) * slant_len
    assert revolved.area() == pytest.approx(expected_cone_area, rel=1e-4)
    assert revolved.thicken(0.8).validate().valid

    # Planar sheet with hole + transform + mirror.
    plate = Surface.planar(Sketch(Plane.xy()).rect(20, 10).circle_hole(2.0))
    assert plate.area() == pytest.approx(200.0 - 4.0 * math.pi, rel=1e-4)

    moved = plate.transform(mat4_translate(10, 0, 5))
    assert moved.bbox().center == pytest.approx((10.0, 0.0, 5.0), abs=1e-5)

    mirrored = moved.mirror(Plane.xy(0))
    assert mirrored.bbox().center == pytest.approx((10.0, 0.0, -5.0), abs=1e-5)
    assert mirrored.area() == pytest.approx(plate.area(), rel=1e-6)


# --- 5. Capabilities, Validation, Adapters, Manifold Fallback & No Kernel Leak ---


def test_capabilities_and_input_validation(occt):
    assert occt.capabilities().freeform_surfaces is True

    # Ragged grid.
    with pytest.raises(KernelError) as exc:
        occt.make_bspline_surface([[(0, 0, 0), (1, 0, 0)], [(0, 1, 0)]])
    assert exc.value.code == "INVALID_INPUT"

    # Degree >= nu.
    grid_2x2 = [[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]]
    with pytest.raises(KernelError) as exc:
        occt.make_bspline_surface(grid_2x2, u_degree=2, v_degree=1)
    assert exc.value.code == "INVALID_INPUT"

    # Non-positive weight.
    with pytest.raises(KernelError) as exc:
        occt.make_bezier_surface(grid_2x2, weights=[[1.0, 1.0], [1.0, -1.0]])
    assert exc.value.code == "INVALID_INPUT"

    # Coons invalid wire count.
    w = occt.make_wire([Line2D((0, 0), (1, 0))], Plane.xy())
    with pytest.raises(KernelError) as exc:
        occt.make_coons_surface([w])
    assert exc.value.code == "INVALID_INPUT"

    # Coons invalid style.
    with pytest.raises(KernelError) as exc:
        occt.make_coons_surface([w, w], style="unknown")  # type: ignore[arg-type]
    assert exc.value.code == "INVALID_INPUT"

    # Filling invalid continuity.
    with pytest.raises(KernelError) as exc:
        occt.make_filling_surface([w], continuity="g3")  # type: ignore[arg-type]
    assert exc.value.code == "INVALID_INPUT"

    # Empty sew_shapes.
    with pytest.raises(KernelError) as exc:
        occt.sew_shapes([])
    assert exc.value.code == "INVALID_INPUT"


def test_manifold_fallback_unsupported_ops(manifold):
    assert manifold.capabilities().freeform_surfaces is False

    grid = [[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]]
    w = WireId(1)
    s = ShapeId(1)
    calls = [
        ("make_bspline_surface", lambda: manifold.make_bspline_surface(grid)),
        ("interpolate_surface", lambda: manifold.interpolate_surface(grid)),
        ("make_bezier_surface", lambda: manifold.make_bezier_surface(grid)),
        ("make_coons_surface", lambda: manifold.make_coons_surface([w, w])),
        ("make_filling_surface", lambda: manifold.make_filling_surface([w])),
        ("make_ruled_surface", lambda: manifold.make_ruled_surface(w, w)),
        (
            "make_extruded_surface",
            lambda: manifold.make_extruded_surface(w, (0, 0, 1), 5.0),
        ),
        (
            "make_revolved_surface",
            lambda: manifold.make_revolved_surface(w, (0, 0, 0), (0, 0, 1), math.pi),
        ),
        ("make_planar_surface", lambda: manifold.make_planar_surface(w)),
        ("sew_shapes", lambda: manifold.sew_shapes([s])),
    ]
    for expected_op, fn in calls:
        with pytest.raises(KernelError) as exc:
            fn()
        assert exc.value.code == "UNSUPPORTED_OP"
        assert exc.value.op == expected_op


def test_adapter_forwards_surface_and_sewing_ops(monkeypatch):
    calls: list[tuple[str, tuple, dict]] = []

    def recorder(name: str):
        def _fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            return ShapeId(42)

        return _fn

    methods = [
        "make_box",
        "make_bspline_surface",
        "interpolate_surface",
        "make_bezier_surface",
        "make_coons_surface",
        "make_filling_surface",
        "make_ruled_surface",
        "make_extruded_surface",
        "make_revolved_surface",
        "make_planar_surface",
        "sew_shapes",
    ]
    bridge = SimpleNamespace(**{m: recorder(m) for m in methods})
    binding = SimpleNamespace(__version__="2.0.0", Kernel=lambda: bridge)
    monkeypatch.setitem(__import__("sys").modules, "brep_kernel", binding)

    kernel = get_kernel("rust_brep")
    try:
        grid = [[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]]
        assert kernel.make_bspline_surface(grid, u_degree=1, v_degree=1) == ShapeId(42)
        assert kernel.interpolate_surface(grid) == ShapeId(42)
        assert kernel.make_bezier_surface(grid) == ShapeId(42)
        assert kernel.make_coons_surface([WireId(1), WireId(2)], style="stretch") == ShapeId(42)
        assert kernel.make_filling_surface(
            [WireId(1)], continuity="g1", support_faces=[(0, FaceId(3))]
        ) == ShapeId(42)
        assert kernel.make_ruled_surface(WireId(1), WireId(2)) == ShapeId(42)
        assert kernel.make_extruded_surface(WireId(1), (0, 0, 1), 5.0) == ShapeId(42)
        assert kernel.make_revolved_surface(WireId(1), (0, 0, 0), (0, 0, 1), math.pi) == ShapeId(42)
        assert kernel.make_planar_surface(WireId(1), [WireId(2)]) == ShapeId(42)
        assert kernel.sew_shapes([ShapeId(1), ShapeId(2)], make_solid=False) == ShapeId(42)
        assert [c[0] for c in calls] == methods[1:]
    finally:
        kernel.close()


def test_dsl_surfaces_has_no_kernel_backend_imports():
    source_path = Path(__file__).resolve().parents[1] / "cad" / "dsl" / "surfaces.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "OCP" not in imported
    assert "manifold3d" not in imported


# --- 6. F020 Regression Tests (Findings 1-3) ---


def test_ruled_surface_mismatched_rail_segment_counts(ctx):
    """F020 Finding 1: Ruled surface must preserve all segments when rail edge counts differ."""
    rail_a = Wire3D().move_to(0, 0, 0).line_to(5, 0, 0).line_to(10, 0, 0)
    rail_b = Wire3D().move_to(0, 0, 10).line_to(10, 0, 10)
    sheet = Surface.ruled(rail_a, rail_b)
    assert sheet.area() == pytest.approx(100.0, rel=1e-6)

    # Also test 3 segments against 2 segments across non-uniform lengths.
    rail_c = (
        Wire3D()
        .move_to(0, 0, 0)
        .line_to(2, 0, 0)
        .line_to(7, 0, 0)
        .line_to(10, 0, 0)
    )
    rail_d = Wire3D().move_to(0, 0, 10).line_to(4, 0, 10).line_to(10, 0, 10)
    sheet_cd = Surface.ruled(rail_c, rail_d)
    assert sheet_cd.area() == pytest.approx(100.0, rel=1e-6)


def test_sew_to_solid_rejects_crossing_shells_and_preserves_nested_cavity(ctx):
    """F020 Finding 2: Crossing shells raise NON_MANIFOLD; strictly nested cavity succeeds."""

    def cube_faces(d: float) -> list[Surface]:
        cap = Surface.planar(Sketch().rect(d, d))
        return [
            cap,
            cap.translate(0, 0, d),
            Surface.extrude(Sketch().rect(d, d), (0, 0, 1), d),
        ]

    # Crossing shells: smaller 6x6x6 cube shifted to x in [0, 6] extends beyond outer x=5 wall.
    crossing = cube_faces(10) + [s.translate(3, 1, 2) for s in cube_faces(6)]
    with pytest.raises(KernelError) as exc:
        Surface.sew_to_solid(crossing)
    assert exc.value.code == "NON_MANIFOLD"
    assert exc.value.op == "sew_shapes"

    # Strictly nested inner cube creates a valid hollow solid (1000 - 64 = 936 mm^3).
    nested = cube_faces(10) + [s.translate(0, 0, 3) for s in cube_faces(4)]
    hollow = Surface.sew_to_solid(nested)
    rep = hollow.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert hollow.mass_properties().volume == pytest.approx(936.0, rel=1e-5)


def test_sew_to_solid_accepts_closed_spherical_shell(ctx):
    """F020 Finding 3: Already closed single-face spherical shell sews cleanly to a solid."""
    sphere_sheet = Surface.revolve(
        Wire3D().move_to(0, 0, -5).arc_to((5, 0, 0), (0, 0, 5)),
        (0, 0, 0),
        (0, 0, 1),
    )
    solid = Surface.sew_to_solid([sphere_sheet])
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    expected_vol = (4.0 / 3.0) * math.pi * (5.0**3)
    assert solid.mass_properties().volume == pytest.approx(expected_vol, rel=1e-4)
