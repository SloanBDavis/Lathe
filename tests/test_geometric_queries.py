import math

import numpy as np
import pytest

from cad.dsl import (
    CurveEval,
    EdgeSelector,
    FaceSelector,
    KernelError,
    Part,
    Plane,
    PrincipalInertia,
    Sketch,
    SurfaceEval,
    Z,
    build_context,
)
from cad.kernel.adapters import SmlibKernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import mat4_rotate_axis


@pytest.fixture
def occt():
    kernel = OcctKernel()
    try:
        yield kernel
    finally:
        kernel.close()


@pytest.fixture
def manifold():
    kernel = ManifoldKernel()
    try:
        yield kernel
    finally:
        kernel.close()


@pytest.fixture
def dsl_ctx():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as ctx:
            yield ctx
    finally:
        kernel.close()


def _assert_orthonormal_rh(axes: tuple[tuple[float, float, float], ...]) -> None:
    mat = np.asarray(axes, dtype=float)
    assert mat.shape == (3, 3)
    assert np.allclose(mat @ mat.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(mat) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 1. Principal Inertia & Radii of Gyration
# ---------------------------------------------------------------------------


def test_principal_inertia_rotated_box_occt(dsl_ctx):
    a, b, c = 10.0, 20.0, 30.0
    vol = a * b * c
    expected_moments = sorted(
        [
            vol / 12.0 * (b**2 + c**2),
            vol / 12.0 * (a**2 + c**2),
            vol / 12.0 * (a**2 + b**2),
        ]
    )
    expected_radii = [math.sqrt(m / vol) for m in expected_moments]

    box = Part.box(a, b, c).rotate((1, 2, 3), 37.0)
    pi = box.principal_inertia()
    assert isinstance(pi, PrincipalInertia)
    assert sorted(pi.moments) == pytest.approx(expected_moments, rel=1e-4)
    assert sorted(pi.radii_of_gyration) == pytest.approx(expected_radii, rel=1e-4)
    _assert_orthonormal_rh(pi.axes)


def test_principal_inertia_cylinder_occt(dsl_ctx):
    r, h = 5.0, 20.0
    vol = math.pi * r**2 * h
    iz = 0.5 * vol * r**2
    ixy = vol / 12.0 * (3.0 * r**2 + h**2)

    cyl = Part.cylinder(r, h)
    pi = cyl.principal_inertia()
    assert sorted(pi.moments) == pytest.approx(sorted([iz, ixy, ixy]), rel=1e-4)
    _assert_orthonormal_rh(pi.axes)


def test_principal_inertia_invalid_surface(occt):
    wire = occt.make_wire(Sketch().rect(10, 10)._curves, Plane.xy())
    sheet = occt.make_planar_surface(wire)
    with pytest.raises(KernelError) as exc:
        occt.principal_inertia(sheet)
    assert exc.value.code == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# 2. Point-in-Solid Classification
# ---------------------------------------------------------------------------


def test_classify_point_box_with_hole_occt(dsl_ctx):
    box = Part.box(10, 10, 10)
    hole = Part.cylinder(2, 12, Plane((5, 5, -1), (0, 0, 1), (1, 0, 0)))
    part = box.cut(hole)

    cases = [
        ((1, 1, 5), "in", True),
        ((5, 5, 5), "out", False),  # inside the through-hole
        ((0, 5, 5), "on", True),  # on boundary face
        ((20, 0, 0), "out", False),
        ((3, 5, 5), "on", True),  # on cylindrical hole wall
    ]
    for pt, expected, contained in cases:
        assert part.classify_point(pt) == expected
        assert part.contains_point(pt) is contained

    pts = [pt for pt, _, _ in cases]
    assert part.classify_points(pts) == [expected for _, expected, _ in cases]
    assert part.classify_points([]) == []


def test_classify_point_invalid_inputs_occt(occt):
    box = occt.make_box(10, 10, 10, Plane.xy())
    with pytest.raises(KernelError) as exc:
        occt.classify_point(box, (1, 1, 1), tol=-1e-3)
    assert exc.value.code == "INVALID_INPUT"

    with pytest.raises(KernelError) as exc:
        occt.classify_point(box, (float("nan"), 0, 0))
    assert exc.value.code == "INVALID_INPUT"

    wire = occt.make_wire(Sketch().rect(10, 10)._curves, Plane.xy())
    sheet = occt.make_planar_surface(wire)
    with pytest.raises(KernelError) as exc:
        occt.classify_point(sheet, (0, 0, 0))
    assert exc.value.code == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# 3. Surface & Curve Differential Geometry (eval_face, eval_edge)
# ---------------------------------------------------------------------------


def test_eval_face_sphere_occt(dsl_ctx):
    r = 10.0
    sphere = Part.sphere(r, (1, 2, 3))
    face = sphere.faces().single()
    ev = sphere.eval_face(face, 0.5, 0.5)
    assert isinstance(ev, SurfaceEval)
    radial = np.array(ev.point) - np.array([1.0, 2.0, 3.0])
    assert np.linalg.norm(radial) == pytest.approx(r, rel=1e-5)
    # Outward unit normal aligns with outward radial vector.
    assert np.linalg.norm(ev.normal) == pytest.approx(1.0, abs=1e-6)
    assert np.dot(ev.normal, radial / r) == pytest.approx(1.0, abs=1e-5)
    assert ev.gaussian_curvature == pytest.approx(1.0 / (r**2), rel=1e-4)
    assert abs(ev.mean_curvature) == pytest.approx(1.0 / r, rel=1e-4)
    assert ev.min_curvature == pytest.approx(-1.0 / r, rel=1e-4)
    assert ev.max_curvature == pytest.approx(-1.0 / r, rel=1e-4)
    assert ev.min_curvature_dir is None
    assert ev.max_curvature_dir is None


def test_eval_face_cylinder_and_hole_orientation_occt(dsl_ctx):
    r = 5.0
    cyl = Part.cylinder(r, 12)
    lat = cyl.faces().cylindrical().single()
    ev = cyl.eval_face(lat, 0.5, 0.5)
    assert ev.gaussian_curvature == pytest.approx(0.0, abs=1e-6)
    assert max(abs(ev.min_curvature), abs(ev.max_curvature)) == pytest.approx(
        1.0 / r, rel=1e-4
    )
    assert ev.min_curvature_dir is not None and ev.max_curvature_dir is not None
    # Principal curvature directions are orthogonal unit vectors tangent to surface.
    assert np.linalg.norm(ev.min_curvature_dir) == pytest.approx(1.0, abs=1e-6)
    assert np.linalg.norm(ev.max_curvature_dir) == pytest.approx(1.0, abs=1e-6)
    assert abs(np.dot(ev.min_curvature_dir, ev.max_curvature_dir)) == pytest.approx(
        0.0, abs=1e-6
    )
    assert abs(np.dot(ev.min_curvature_dir, ev.normal)) == pytest.approx(0.0, abs=1e-6)
    # Outward normal on outer cylinder points away from Z axis.
    radial = np.array([ev.point[0], ev.point[1], 0.0])
    assert np.dot(ev.normal, radial / r) == pytest.approx(1.0, abs=1e-5)

    # Box with cylindrical hole: all 6 planar faces AND the reversed hole face have outward normals!
    holed = Part.box(10, 10, 10).cut(
        Part.cylinder(2.0, 12.0, Plane((5, 5, -1), (0, 0, 1), (1, 0, 0)))
    )
    hole_face = holed.faces().cylindrical().single()
    hev = holed.eval_face(hole_face, 0.5, 0.5)
    # Outward normal of solid on hole wall points INWARD toward hole center (5, 5).
    to_center = np.array([5.0 - hev.point[0], 5.0 - hev.point[1], 0.0])
    assert np.dot(hev.normal, to_center / np.linalg.norm(to_center)) == pytest.approx(
        1.0, abs=1e-5
    )
    assert hev.gaussian_curvature == pytest.approx(0.0, abs=1e-6)
    assert hev.max_curvature == pytest.approx(0.5, rel=1e-4)
    assert hev.min_curvature == pytest.approx(0.0, abs=1e-6)
    assert hev.mean_curvature == pytest.approx(0.25, rel=1e-4)

    box = Part.box(10, 10, 10)
    center = np.array([5.0, 5.0, 5.0])
    for face in box.faces():
        fev = box.eval_face(face, 0.5, 0.5)
        assert np.dot(fev.normal, np.array(fev.point) - center) > 4.0
        assert fev.gaussian_curvature == pytest.approx(0.0, abs=1e-6)
        assert fev.mean_curvature == pytest.approx(0.0, abs=1e-6)


def test_eval_edge_circle_and_line_occt(dsl_ctx):
    r = 5.0
    cyl = Part.cylinder(r, 10)
    top_circle = cyl.edges().circular().top().single()
    cev = cyl.eval_edge(top_circle, 0.5)
    assert isinstance(cev, CurveEval)
    assert cev.curvature == pytest.approx(1.0 / r, rel=1e-4)
    assert np.linalg.norm(cev.tangent) == pytest.approx(1.0, abs=1e-6)
    assert cev.point[2] == pytest.approx(10.0, abs=1e-5)
    assert abs(np.dot(cev.tangent, Z)) == pytest.approx(0.0, abs=1e-6)

    box = Part.box(10, 20, 30)
    edge = box.edges().parallel_to(Z).first()
    e0 = box.eval_edge(edge, 0.0)
    e5 = box.eval_edge(edge, 0.5)
    e1 = box.eval_edge(edge, 1.0)
    assert e5.curvature == pytest.approx(0.0, abs=1e-6)
    chord = np.array(e1.point) - np.array(e0.point)
    assert np.linalg.norm(chord) == pytest.approx(30.0, rel=1e-5)
    assert np.dot(chord / np.linalg.norm(chord), e5.tangent) == pytest.approx(
        1.0, abs=1e-6
    )

    with pytest.raises(KernelError) as exc:
        box.eval_edge(edge, 1.5)
    assert exc.value.code == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# 4. Closest Point
# ---------------------------------------------------------------------------


def test_closest_point_occt(dsl_ctx):
    box = Part.box(10, 10, 10)
    res = box.closest_point((15, 5, 5))
    assert res.distance == pytest.approx(5.0, abs=1e-6)
    assert res.point_a == pytest.approx((15, 5, 5), abs=1e-6)
    assert res.point_b == pytest.approx((10, 5, 5), abs=1e-6)

    corner = box.closest_point((13, 14, 10))
    assert corner.distance == pytest.approx(5.0, abs=1e-6)
    assert corner.point_b == pytest.approx((10, 10, 10), abs=1e-6)

    inside = box.closest_point((5, 5, 5))
    assert inside.distance == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 5. Topological Adjacency & Tangent Edge Chains
# ---------------------------------------------------------------------------


def test_adjacency_box_occt(dsl_ctx):
    box = Part.box(10, 20, 30)
    top = box.faces().top().single()
    bottom = box.faces().bottom().single()
    front = box.faces().front().single()

    # Kernel & Part adjacency queries
    adj_top = box.adjacent_faces(top)
    assert len(adj_top) == 4
    assert top.id not in adj_top.ids()
    assert bottom.id not in adj_top.ids()

    top_edges = box.edges_of_face(top)
    assert len(top_edges) == 4
    assert set(top_edges.ids()) == set(box.edges().top().ids())

    for edge in box.edges():
        inc_faces = box.faces_of_edge(edge)
        assert len(inc_faces) == 2

    # Fluent & class-level DSL selectors
    assert set(box.faces().top().adjacent().ids()) == set(adj_top.ids())
    assert set(box.faces().adjacent_to(top).ids()) == set(adj_top.ids())
    assert set(FaceSelector.adjacent_to(box, top).ids()) == set(adj_top.ids())
    assert box.faces().front().adjacent_to(top).ids() == [front.id]

    assert set(box.faces().top().edges().ids()) == set(top_edges.ids())
    assert set(box.edges().of_face(top).ids()) == set(top_edges.ids())
    assert set(EdgeSelector.of_face(box, top).ids()) == set(top_edges.ids())

    shared_fluent = box.edges().shared_by(top, front)
    shared_cls = EdgeSelector.shared_by(box, top, front)
    assert len(shared_fluent) == 1
    assert shared_fluent.ids() == shared_cls.ids()
    assert len(box.edges().shared_by(top, bottom)) == 0
    assert len(box.edges().top().faces()) == 5

    # Returned IDs are canonical and directly usable in modifiers like chamfer!
    chamfered = box.chamfer(box.faces().top().edges(), 0.5)
    assert chamfered.validate().valid

    # Backward compatibility: unbound FaceSelector still works for geometric filters,
    # and raises ValueError for topology traversal without a part.
    unbound = FaceSelector(list(box.faces()))
    assert unbound.top().ids() == [top.id]
    with pytest.raises(ValueError, match="bound to a Part"):
        unbound.adjacent()


def test_tangent_edges_rounded_rect_vs_sharp_box_occt(dsl_ctx):
    rounded = Sketch().rounded_rect(20, 10, 2).extrude(8)
    top_face = rounded.faces().top().single()
    top_edges = rounded.edges_of_face(top_face)
    assert len(top_edges) == 8

    # Starting from either a straight edge or a corner arc returns all 8 tangent edges!
    straight_seed = top_edges.linear().first()
    arc_seed = top_edges.circular().first()

    chain_from_line = rounded.tangent_edges(straight_seed)
    chain_from_arc = rounded.edges().tangent_chain(arc_seed, angle_tol_deg=1.0)
    chain_cls = EdgeSelector.tangent_chain(rounded, straight_seed)
    assert len(chain_from_line) == 8
    assert set(chain_from_line.ids()) == set(top_edges.ids())
    assert set(chain_from_arc.ids()) == set(top_edges.ids())
    assert set(chain_cls.ids()) == set(top_edges.ids())

    # Full tangent chain can be filleted cleanly in one call.
    filleted = rounded.fillet(chain_from_line, 0.5)
    assert filleted.validate().valid

    # Sharp box returns only the seed edge (90° corners break G1 continuity).
    sharp_box = Part.box(20, 10, 8)
    seed_box_edge = sharp_box.edges().top().first()
    sharp_chain = sharp_box.tangent_edges(seed_box_edge)
    assert len(sharp_chain) == 1
    assert sharp_chain.ids() == [seed_box_edge.id]


# ---------------------------------------------------------------------------
# 6. ManifoldKernel Implementation & Unsupported Op Fallback + Adapters
# ---------------------------------------------------------------------------


def test_manifold_principal_inertia_and_classification(manifold):
    a, b, c = 10.0, 20.0, 30.0
    vol = a * b * c
    expected_moments = sorted(
        [
            vol / 12.0 * (b**2 + c**2),
            vol / 12.0 * (a**2 + c**2),
            vol / 12.0 * (a**2 + b**2),
        ]
    )
    box = manifold.make_box(a, b, c, Plane.xy())
    rbox = manifold.transform(box, mat4_rotate_axis((1, 2, 3), math.radians(37.0)))
    pi = manifold.principal_inertia(rbox)
    assert sorted(pi.moments) == pytest.approx(expected_moments, rel=1e-4)
    assert sorted(pi.radii_of_gyration) == pytest.approx(
        [math.sqrt(m / vol) for m in expected_moments], rel=1e-4
    )
    _assert_orthonormal_rh(pi.axes)

    # Point-in-solid classification on box with center through-hole
    cube = manifold.make_box(10, 10, 10, Plane.xy())
    cyl = manifold.make_cylinder(2, 12, Plane((5, 5, -1), (0, 0, 1), (1, 0, 0)))
    holed = manifold.boolean("cut", cube, [cyl])
    assert manifold.classify_point(holed, (1, 1, 5)) == "in"
    assert manifold.classify_point(holed, (5, 5, 5)) == "out"
    assert manifold.classify_point(holed, (0, 5, 5)) == "on"
    assert manifold.classify_point(holed, (20, 0, 0)) == "out"
    assert manifold.classify_points(
        holed, [(1, 1, 5), (5, 5, 5), (0, 5, 5), (20, 0, 0)]
    ) == ["in", "out", "on", "out"]

    # Closest point
    cp = manifold.closest_point(cube, (15, 5, 5))
    assert cp.distance == pytest.approx(5.0, abs=1e-6)
    assert cp.point_b == pytest.approx((10, 5, 5), abs=1e-6)
    assert manifold.closest_point(cube, (5, 5, 5)).distance == pytest.approx(0.0)


def test_manifold_unsupported_brep_queries(manifold):
    box = manifold.make_box(10, 10, 10, Plane.xy())
    face_id = manifold.entities(box, "face")[0].id
    edge_id = manifold.entities(box, "edge")[0].id
    for call in (
        lambda: manifold.eval_face(box, face_id),
        lambda: manifold.eval_edge(box, edge_id),
        lambda: manifold.adjacent_faces(box, face_id),
        lambda: manifold.face_edges(box, face_id),
        lambda: manifold.edge_faces(box, edge_id),
        lambda: manifold.tangent_edges(box, edge_id),
    ):
        with pytest.raises(KernelError) as exc:
            call()
        assert exc.value.code == "UNSUPPORTED_OP"


def test_native_adapter_forwarding_unsupported():
    adapter = SmlibKernel()
    for call in (
        lambda: adapter.principal_inertia(1),
        lambda: adapter.classify_point(1, (0, 0, 0)),
        lambda: adapter.classify_points(1, [(0, 0, 0)]),
        lambda: adapter.closest_point(1, (0, 0, 0)),
        lambda: adapter.eval_face(1, 2),
        lambda: adapter.eval_edge(1, 2),
        lambda: adapter.adjacent_faces(1, 2),
        lambda: adapter.face_edges(1, 2),
        lambda: adapter.edge_faces(1, 2),
        lambda: adapter.tangent_edges(1, 2),
    ):
        with pytest.raises(KernelError) as exc:
            call()
        assert exc.value.code == "UNSUPPORTED_OP"


# ---------------------------------------------------------------------------
# 7. F020 Regression Tests (Findings 9-12)
# ---------------------------------------------------------------------------


def test_principal_inertia_rejects_open_curved_sheet(dsl_ctx):
    """F020 Finding 9: Open curved sheet (zero solids) must raise INVALID_INPUT."""
    sheet = Part.wrap_cylinder(Sketch().rect(8, 8), 10)
    assert len(sheet.solids()) == 0
    with pytest.raises(KernelError) as exc:
        sheet.principal_inertia()
    assert exc.value.code == "INVALID_INPUT"
    assert exc.value.op == "principal_inertia"


def test_principal_inertia_translation_invariant_at_large_offset(dsl_ctx):
    """F020 Finding 10: Principal moments must remain accurate and positive under huge translation."""
    box = Part.box(10, 20, 30)
    base_pi = box.principal_inertia()
    far_pi = box.translate(1e9, 1e9, 1e9).principal_inertia()

    assert all(m > 0.0 for m in far_pi.moments)
    assert far_pi.moments == pytest.approx(base_pi.moments, rel=1e-9)
    assert far_pi.radii_of_gyration == pytest.approx(base_pi.radii_of_gyration, rel=1e-9)
    _assert_orthonormal_rh(far_pi.axes)


def test_eval_face_rejects_uv_inside_trimmed_hole(dsl_ctx):
    """F020 Finding 11: Evaluating a face at a UV inside a through-hole must raise INVALID_INPUT."""
    part = Part.box(10, 10, 10).cut(Part.cylinder(2, 10).translate(5, 5, 0))
    top_face = part.faces().top()

    # Default (0.5, 0.5) maps to (5, 5, 10), which lies inside the hole.
    with pytest.raises(KernelError) as exc:
        part.eval_face(top_face)
    assert exc.value.code == "INVALID_INPUT"
    assert exc.value.op == "eval_face"

    # A UV on actual face material still evaluates accurately.
    ev = part.eval_face(top_face, 0.1, 0.1)
    assert part.closest_point(ev.point).distance == pytest.approx(0.0, abs=1e-6)
    assert ev.normal == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)


def test_tangent_edges_includes_exact_right_angle_limit(dsl_ctx):
    """F020 Finding 12: Exact 90-degree tolerance must include perpendicular box edges."""
    box = Part.box(10, 10, 10)
    seed = box.edges().first()
    assert len(box.tangent_edges(seed, angle_tol_deg=89.999)) == 1
    assert len(box.tangent_edges(seed, angle_tol_deg=90.0)) == 12
    assert len(box.tangent_edges(seed, angle_tol_deg=90.0001)) == 12
