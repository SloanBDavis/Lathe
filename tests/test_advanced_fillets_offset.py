"""Tests for T021: variable fillets, DA chamfers, diagnostics, offset_3d, thicken, shell & drafted extrude."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.collections import Array2_gp_Pnt
from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
from OCP.gp import gp_Pnt

from cad.dsl import Part, Plane, Sketch, X, build_context
from cad.kernel import get_kernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import EdgeId, FaceId, KernelError, Line2D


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


def _box_shared_edge(part: Part, face_a, face_b):
    """Find the box edge shared by two perpendicular faces."""
    a_min, a_max = face_a.bbox.min_pt, face_a.bbox.max_pt
    b_min, b_max = face_b.bbox.min_pt, face_b.bbox.max_pt
    for edge in part.edges():
        c = edge.centroid
        on_a = all(lo - 1e-4 <= p <= hi + 1e-4 for lo, p, hi in zip(a_min, c, a_max))
        on_b = all(lo - 1e-4 <= p <= hi + 1e-4 for lo, p, hi in zip(b_min, c, b_max))
        if on_a and on_b:
            return edge
    raise AssertionError("No shared edge found")


# --- 1. Variable-Radius Fillets & Fillet Shapes ---


def test_variable_fillet_linear_and_analytical_volume(ctx):
    box = Part.box(20, 10, 10)
    top = box.faces().top().single()
    front = box.faces().front().single()
    edge = _box_shared_edge(box, top, front)

    const_small = box.fillet([edge], 1.0)
    const_large = box.fillet([edge], 4.0)
    var = box.fillet_variable([edge], 1.0, 4.0)

    rep = var.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1

    v_small = const_small.mass_properties().volume
    v_large = const_large.mass_properties().volume
    v_var = var.mass_properties().volume
    assert v_large < v_var < v_small

    # Analytical integral: V_box - integral_0^20 (1 - pi/4) * r(t)^2 dt
    # For linear r(t) from r1=1 to r2=4 over L=20: integral = L*(1 - pi/4)*(r1^2 + r1*r2 + r2^2)/3.
    expected_removed = 20.0 * (1.0 - math.pi / 4.0) * (1.0 + 4.0 + 16.0) / 3.0
    expected_vol = 2000.0 - expected_removed
    assert v_var == pytest.approx(expected_vol, rel=0.01)

    history = ctx.kernel.last_face_history()
    assert history and set(history.keys()) == set(var.faces().ids())


def test_variable_fillet_preserves_interior_stations(ctx):
    box = Part.box(20, 10, 10)
    edge = _box_shared_edge(box, box.faces().top().single(), box.faces().front().single())

    def measure(stations):
        part = box.fillet_variable([edge], stations)
        section = part.section(Plane.yz(10))
        setback = min(
            abs(y - edge.centroid[1])
            for line in section.polylines
            for _, y, z in line
            if abs(z - 10) < 1e-6
        )
        return part.mass_properties().volume, setback

    early = measure([(0, 1), (0.5, 4)])
    linear = measure([(0, 1), (1, 4)])
    late = measure([(0.5, 1), (1, 4)])
    assert early[0] < linear[0] < late[0]
    assert (early[1], linear[1], late[1]) == pytest.approx((4, 2.5, 1), abs=0.01)


def test_variable_fillet_multi_station_and_parameter_domain(ctx):
    box = Part.box(20, 10, 10)
    top = box.faces().top().single()
    front = box.faces().front().single()
    edge = _box_shared_edge(box, top, front)

    bulge = box.fillet_variable([edge], [(0.0, 1.0), (0.5, 3.0), (1.0, 1.0)])
    rep = bulge.validate()
    assert rep.valid and rep.is_closed_manifold

    v_r1 = box.fillet([edge], 1.0).mass_properties().volume
    v_r3 = box.fillet([edge], 3.0).mass_properties().volume
    v_bulge = bulge.mass_properties().volume
    assert v_r3 < v_bulge < v_r1

    # Verify parameter domain mapping: peak near u=0.2 vs peak near u=0.8 shifts CoM X oppositely.
    peak_early = box.fillet_variable([edge], [(0.0, 1.0), (0.2, 3.5), (1.0, 1.0)])
    peak_late = box.fillet_variable([edge], [(0.0, 1.0), (0.8, 3.5), (1.0, 1.0)])
    assert peak_early.validate().valid and peak_late.validate().valid
    cx_early = peak_early.mass_properties().center_of_mass[0]
    cx_late = peak_late.mass_properties().center_of_mass[0]
    assert cx_early != pytest.approx(cx_late, abs=1e-2)
    assert (cx_early - 10.0) * (cx_late - 10.0) < 0


@pytest.mark.parametrize("shape", ["rational", "quasi_angular", "polynomial"])
def test_fillet_shapes_constant_and_variable(ctx, shape):
    box = Part.box(20, 10, 10)
    edge = box.edges().parallel_to(X).top().first()

    const_part = box.fillet([edge], 2.0, fillet_shape=shape)
    assert const_part.validate().valid
    assert const_part.mass_properties().volume == pytest.approx(
        2000.0 - 20.0 * (4.0 - math.pi), rel=1e-3
    )

    var_part = box.fillet_variable([edge], 1.0, 3.0, fillet_shape=shape)
    assert var_part.validate().valid
    assert 1900.0 < var_part.mass_properties().volume < 1995.0


def test_variable_fillet_validation_errors(occt):
    box = occt.make_box(20, 10, 10, Plane.xy())
    edge = occt.entities(box, "edge")[0].id

    invalid_cases = [
        [],  # empty
        [(edge, [(0.0, 1.0)])],  # < 2 stations
        [(edge, [(-0.1, 1.0), (1.0, 2.0)])],  # u < 0
        [(edge, [(0.0, 1.0), (1.1, 2.0)])],  # u > 1
        [(edge, [(0.5, 1.0), (0.5, 2.0)])],  # non-increasing
        [(edge, [(0.8, 1.0), (0.2, 2.0)])],  # decreasing
        [(edge, [(0.0, 0.0), (1.0, 2.0)])],  # zero radius
        [(edge, [(0.0, 1.0), (1.0, -1.0)])],  # negative radius
        [(edge, [(0.0, 1.0), (1.0, 2.0)]), (edge, [(0.0, 1.0), (1.0, 2.0)])],  # duplicate edge
        [(EdgeId(999999), [(0.0, 1.0), (1.0, 2.0)])],  # unknown edge
    ]
    for case in invalid_cases:
        with pytest.raises(KernelError) as exc:
            occt.fillet_variable(box, case)
        assert exc.value.code == "INVALID_INPUT"
        assert exc.value.op == "fillet_variable"

    with pytest.raises(KernelError) as exc:
        occt.fillet(box, [edge], 1.0, fillet_shape="invalid")  # type: ignore[arg-type]
    assert exc.value.code == "INVALID_INPUT"


# --- 2. Partial-Failure Diagnostics (Fillet, Chamfer, Draft) ---


def test_fillet_failure_diagnostics_exact_edge_and_status(occt):
    box = occt.make_box(10, 10, 10, Plane.xy())
    edge_id = occt.entities(box, "edge")[0].id

    with pytest.raises(KernelError) as exc:
        occt.fillet(box, [edge_id], 50.0)
    err = exc.value
    assert err.code == "FILLET_FAILED"
    assert err.op == "fillet"
    assert edge_id in err.entity_ids
    assert "ChFiDS_" in err.message


def test_variable_fillet_partial_failure_identifies_only_failing_edge(occt):
    box = occt.make_box(10, 10, 10, Plane.xy())
    edges = [e for e in occt.entities(box, "edge") if abs(e.normal_or_axis[2]) > 0.9]
    good_edge, bad_edge = edges[0].id, edges[1].id

    with pytest.raises(KernelError) as exc:
        occt.fillet_variable(
            box,
            [
                (good_edge, [(0.0, 0.5), (1.0, 1.0)]),
                (bad_edge, [(0.0, 40.0), (1.0, 50.0)]),
            ],
        )
    err = exc.value
    assert err.code == "FILLET_FAILED"
    assert err.op == "fillet_variable"
    assert bad_edge in err.entity_ids
    assert good_edge not in err.entity_ids
    assert "ChFiDS_" in err.message


def test_chamfer_and_draft_failure_diagnostics(occt):
    box = occt.make_box(10, 10, 10, Plane.xy())
    edge_id = occt.entities(box, "edge")[0].id
    with pytest.raises(KernelError) as exc:
        occt.chamfer(box, [edge_id], 50.0)
    assert exc.value.code == "FILLET_FAILED"
    assert edge_id in exc.value.entity_ids

    side = max(occt.entities(box, "face"), key=lambda f: f.centroid[0])
    with pytest.raises(KernelError) as exc:
        occt.draft(box, [side.id], (0, 0, 1), math.radians(80.0), Plane.xy())
    assert exc.value.code == "INVALID_INPUT"
    assert exc.value.op == "draft"
    assert len(exc.value.entity_ids) > 0
    assert "Draft_" in exc.value.message


# --- 3. Deterministic Asymmetric & Distance-Angle Chamfers ---


def test_asymmetric_chamfer_deterministic_ref_face(ctx):
    box = Part.box(10, 20, 10)
    top = box.faces().top().single()
    right = box.faces().right().single()
    edge = _box_shared_edge(box, top, right)

    # d1=2 along top_face, d2=5 along right_face
    c1 = box.chamfer([edge], d1=2.0, d2=5.0, ref_face=top)
    assert c1.validate().valid
    expected_vol = 2000.0 - 0.5 * 2.0 * 5.0 * 20.0
    assert c1.mass_properties().volume == pytest.approx(expected_vol, abs=1e-4)
    assert c1.faces().top().single().area_or_length == pytest.approx(20.0 * (10.0 - 2.0), abs=1e-4)
    assert c1.faces().right().single().area_or_length == pytest.approx(20.0 * (10.0 - 5.0), abs=1e-4)

    # Swap ref_face -> d1=2 along right_face, d2=5 along top_face
    c2 = box.chamfer([edge], d1=2.0, d2=5.0, ref_face=right)
    assert c2.validate().valid
    assert c2.mass_properties().volume == pytest.approx(expected_vol, abs=1e-4)
    assert c2.faces().top().single().area_or_length == pytest.approx(20.0 * (10.0 - 5.0), abs=1e-4)
    assert c2.faces().right().single().area_or_length == pytest.approx(20.0 * (10.0 - 2.0), abs=1e-4)

    # Non-adjacent ref_face raises INVALID_INPUT
    bottom = box.faces().bottom().single()
    with pytest.raises(KernelError) as exc:
        box.chamfer([edge], d1=2.0, d2=5.0, ref_face=bottom)
    assert exc.value.code == "INVALID_INPUT"


def test_chamfer_angle_geometry_and_validation(ctx):
    box = Part.box(10, 20, 10)
    top = box.faces().top().single()
    right = box.faces().right().single()
    edge = _box_shared_edge(box, top, right)

    chamfered = box.chamfer_angle([edge], distance=2.0, angle_deg=30.0, ref_face=top)
    assert chamfered.validate().valid

    d2 = 2.0 * math.tan(math.radians(30.0))
    expected_removed = 0.5 * 2.0 * d2 * 20.0
    assert chamfered.mass_properties().volume == pytest.approx(
        2000.0 - expected_removed, abs=1e-3
    )
    assert chamfered.faces().top().single().area_or_length == pytest.approx(
        20.0 * (10.0 - 2.0), abs=1e-3
    )
    assert chamfered.faces().right().single().area_or_length == pytest.approx(
        20.0 * (10.0 - d2), abs=1e-3
    )

    # Invalid angle values and non-adjacent face
    for bad_angle in (0.0, -15.0, 90.0, 120.0):
        with pytest.raises(KernelError) as exc:
            box.chamfer_angle([edge], distance=2.0, angle_deg=bad_angle, ref_face=top)
        assert exc.value.code == "INVALID_INPUT"
        assert exc.value.op == "chamfer_angle"

    bottom = box.faces().bottom().single()
    with pytest.raises(KernelError) as exc:
        box.chamfer_angle([edge], distance=2.0, angle_deg=30.0, ref_face=bottom)
    assert exc.value.code == "INVALID_INPUT"


# --- 4. 3D Solid Offset & Surface Thickening ---


def test_offset_3d_positive_negative_and_joins(ctx):
    box = Part.box(10, 10, 10)

    grown = box.offset_3d(2.0, join="intersection")
    assert grown.validate().valid
    assert grown.mass_properties().volume == pytest.approx(2744.0, abs=1e-2)
    assert grown.bbox().size == pytest.approx((14.0, 14.0, 14.0), abs=1e-3)

    shrunk = box.offset_3d(-1.0, join="intersection")
    assert shrunk.validate().valid
    assert shrunk.mass_properties().volume == pytest.approx(512.0, abs=1e-2)
    assert shrunk.bbox().size == pytest.approx((8.0, 8.0, 8.0), abs=1e-3)

    rounded = box.offset_3d(2.0, join="arc")
    assert rounded.validate().valid
    assert rounded.bbox().size == pytest.approx((14.0, 14.0, 14.0), abs=1e-3)
    assert 1000.0 < rounded.mass_properties().volume < 2744.0

    # Collapsed negative offset raises SHELL_FAILED
    with pytest.raises(KernelError) as exc:
        box.offset_3d(-6.0, join="intersection")
    assert exc.value.code == "SHELL_FAILED"
    assert exc.value.op == "offset_3d"

    # Zero offset raises INVALID_INPUT
    with pytest.raises(KernelError) as exc:
        box.offset_3d(0.0)
    assert exc.value.code == "INVALID_INPUT"


def test_thicken_planar_and_curved_nurbs(occt):
    wire = occt.make_wire(
        [
            Line2D((0, 0), (10, 0)),
            Line2D((10, 0), (10, 20)),
            Line2D((10, 20), (0, 20)),
            Line2D((0, 20), (0, 0)),
        ],
        Plane.xy(),
    )
    planar_face = occt.make_face(wire)

    thick = occt.thicken(planar_face, 3.0)
    assert occt.validate(thick).valid
    assert occt.mass_properties(thick).volume == pytest.approx(600.0, abs=1e-3)
    bb = occt.bounding_box(thick)
    assert (bb.min_pt[2], bb.max_pt[2]) == pytest.approx((0.0, 3.0), abs=1e-4)

    sym = occt.thicken(planar_face, 3.0, symmetric=True)
    assert occt.validate(sym).valid
    assert occt.mass_properties(sym).volume == pytest.approx(600.0, abs=1e-3)
    sym_bb = occt.bounding_box(sym)
    assert (sym_bb.min_pt[2], sym_bb.max_pt[2]) == pytest.approx((-1.5, 1.5), abs=1e-4)

    # Curved NURBS surface thickening (via ShapeId and FaceId)
    grid = Array2_gp_Pnt(1, 3, 1, 3)
    for i in range(1, 4):
        for j in range(1, 4):
            x = (i - 1) * 5.0
            y = (j - 1) * 5.0
            z = 1.5 * math.sin(x / 5.0) * math.cos(y / 5.0)
            grid.SetValue(i, j, gp_Pnt(x, y, z))
    surf = GeomAPI_PointsToBSplineSurface(grid).Surface()
    nurbs_topo = BRepBuilderAPI_MakeFace(surf, 1e-6).Face()
    nurbs_shape = occt._store(nurbs_topo)

    nurbs_thick = occt.thicken(nurbs_shape, 1.5)
    assert occt.validate(nurbs_thick).valid
    assert occt.mass_properties(nurbs_thick).volume > 100.0

    nurbs_sym = occt.thicken(nurbs_shape, 1.5, symmetric=True)
    assert occt.validate(nurbs_sym).valid
    assert occt.mass_properties(nurbs_sym).volume > 100.0

    # DSL Part.thicken() wrapper
    with build_context(occt):
        shell_part = Part(nurbs_shape)
        dsl_thick = shell_part.thicken(1.5, symmetric=True)
        assert dsl_thick.validate().valid
        assert dsl_thick.mass_properties().volume == pytest.approx(
            occt.mass_properties(nurbs_sym).volume, rel=1e-4
        )


# --- 5. Shell Joins & Drafted Extrude ---


def test_shell_join_modes(ctx):
    box = Part.box(10, 10, 10)
    top = box.faces().top()

    s_arc = box.shell(top, 1.0, join="arc")
    s_int = box.shell(top, 1.0, join="intersection")
    assert s_arc.validate().valid and s_int.validate().valid
    assert s_arc.mass_properties().volume == pytest.approx(1000.0 - 8 * 8 * 9, abs=1e-2)
    assert s_int.mass_properties().volume == pytest.approx(1000.0 - 8 * 8 * 9, abs=1e-2)

    # Outward shell highlights intersection (sharp outer corners) vs arc (rounded corners)
    out_arc = box.shell(top, -1.0, join="arc")
    out_int = box.shell(top, -1.0, join="intersection")
    assert out_arc.validate().valid and out_int.validate().valid
    assert out_int.mass_properties().volume == pytest.approx(
        12.0 * 12.0 * 11.0 - 1000.0, abs=1e-2
    )
    assert out_arc.mass_properties().volume < out_int.mass_properties().volume


def test_drafted_extrude_frustum_volume(ctx):
    angle_deg = 5.0
    h = 10.0
    frustum = Sketch().rect(20, 20).extrude(h, draft_angle_deg=angle_deg)
    rep = frustum.validate()
    assert rep.valid and rep.is_closed_manifold

    w1 = 20.0
    w2 = 20.0 - 2.0 * h * math.tan(math.radians(angle_deg))
    a1, a2 = w1 * w1, w2 * w2
    expected_vol = (h / 3.0) * (a1 + a2 + math.sqrt(a1 * a2))
    assert frustum.mass_properties().volume == pytest.approx(expected_vol, abs=1e-3)

    # Symmetric drafted extrude: two half-frustums fused at z=0
    sym_frustum = Sketch().rect(20, 20).extrude(h, symmetric=True, draft_angle_deg=angle_deg)
    assert sym_frustum.validate().valid
    bb = sym_frustum.bbox()
    assert (bb.min_pt[2], bb.max_pt[2]) == pytest.approx((-5.0, 5.0), abs=1e-4)
    w_half = 20.0 - 2.0 * (h / 2.0) * math.tan(math.radians(angle_deg))
    a_half = w_half * w_half
    expected_sym_vol = 2.0 * ((h / 2.0) / 3.0) * (a1 + a_half + math.sqrt(a1 * a_half))
    assert sym_frustum.mass_properties().volume == pytest.approx(expected_sym_vol, abs=1e-3)

    # Circular drafted extrude -> exact conical frustum
    cone = Sketch().circle(10.0).extrude(h, draft_angle_deg=angle_deg)
    assert cone.validate().valid
    r2 = 10.0 - h * math.tan(math.radians(angle_deg))
    expected_cone_vol = math.pi * h / 3.0 * (10.0**2 + 10.0 * r2 + r2**2)
    assert cone.mass_properties().volume == pytest.approx(expected_cone_vol, abs=1e-3)


# --- 6. Manifold Fallback & Native Adapter Dispatch ---


def test_manifold_unsupported_ops_and_deterministic_ref_face(manifold):
    box = manifold.make_box(10, 20, 10, Plane.xy())
    faces = manifold.entities(box, "face")
    edges = manifold.entities(box, "edge")
    top = max(faces, key=lambda f: f.centroid[2])
    right = max(faces, key=lambda f: f.centroid[0])
    edge = next(
        e
        for e in edges
        if abs(e.centroid[2] - 10.0) < 1e-4 and abs(e.centroid[0] - 10.0) < 1e-4
    )

    # Unsupported operations raise UNSUPPORTED_OP cleanly
    for op_name, fn, args, kwargs in [
        (
            "fillet_variable",
            manifold.fillet_variable,
            (box, [(edge.id, [(0.0, 1.0), (1.0, 2.0)])]),
            {},
        ),
        (
            "chamfer_angle",
            manifold.chamfer_angle,
            (box, [edge.id], 2.0, math.radians(30.0), top.id),
            {},
        ),
        ("offset_3d", manifold.offset_3d, (box, 1.0), {}),
        ("thicken", manifold.thicken, (box, 1.0), {}),
        ("fillet", manifold.fillet, (box, [edge.id], 1.0), {"fillet_shape": "polynomial"}),
        ("shell", manifold.shell, (box, [top.id], 1.0), {"join": "intersection"}),
    ]:
        with pytest.raises(KernelError) as exc:
            fn(*args, **kwargs)
        assert exc.value.code == "UNSUPPORTED_OP"
        assert exc.value.op == op_name

    wire = manifold.make_wire(
        [
            Line2D((0, 0), (10, 0)),
            Line2D((10, 0), (10, 10)),
            Line2D((10, 10), (0, 10)),
            Line2D((0, 10), (0, 0)),
        ],
        Plane.xy(),
    )
    face = manifold.make_face(wire)
    with pytest.raises(KernelError) as exc:
        manifold.extrude(face, 5.0, draft_angle_rad=math.radians(5.0))
    assert exc.value.code == "UNSUPPORTED_OP"
    assert exc.value.op == "extrude"

    # Deterministic asymmetric chamfer on Manifold with ref_face
    c1 = manifold.chamfer(box, [edge.id], 2.0, 5.0, ref_face=top.id)
    c2 = manifold.chamfer(box, [edge.id], 2.0, 5.0, ref_face=right.id)
    assert manifold.validate(c1).valid and manifold.validate(c2).valid
    top1 = max(manifold.entities(c1, "face"), key=lambda f: f.centroid[2])
    top2 = max(manifold.entities(c2, "face"), key=lambda f: f.centroid[2])
    assert top1.area_or_length == pytest.approx(20.0 * 8.0, abs=1e-2)
    assert top2.area_or_length == pytest.approx(20.0 * 5.0, abs=1e-2)


def test_native_adapter_forwards_new_ops(monkeypatch):
    calls: list[tuple[str, tuple, dict]] = []

    def make_recorder(name: str):
        def _fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            return 1

        return _fn

    bridge = SimpleNamespace(
        make_box=make_recorder("make_box"),
        extrude=make_recorder("extrude"),
        fillet=make_recorder("fillet"),
        fillet_variable=make_recorder("fillet_variable"),
        chamfer=make_recorder("chamfer"),
        chamfer_angle=make_recorder("chamfer_angle"),
        shell=make_recorder("shell"),
        offset_3d=make_recorder("offset_3d"),
        thicken=make_recorder("thicken"),
    )
    binding = SimpleNamespace(__version__="2.0.0", Kernel=lambda: bridge)
    monkeypatch.setitem(__import__("sys").modules, "brep_kernel", binding)

    kernel = get_kernel("rust_brep")
    try:
        kernel.extrude(FaceId(1), 10.0, draft_angle_rad=0.1)
        kernel.fillet(1, [EdgeId(2)], 1.0, fillet_shape="polynomial")
        kernel.fillet_variable(1, [(EdgeId(2), [(0.0, 1.0), (1.0, 2.0)])])
        kernel.chamfer(1, [EdgeId(2)], 1.0, 2.0, ref_face=FaceId(3))
        kernel.chamfer_angle(1, [EdgeId(2)], 1.0, 0.5, FaceId(3))
        kernel.shell(1, [FaceId(3)], 1.0, join="intersection", tolerance=1e-4)
        kernel.offset_3d(1, 2.0, join="intersection", tolerance=1e-4)
        kernel.thicken(FaceId(3), 2.0, symmetric=True, join="arc", tolerance=1e-3)
    finally:
        kernel.close()

    assert [c[0] for c in calls] == [
        "extrude",
        "fillet",
        "fillet_variable",
        "chamfer",
        "chamfer_angle",
        "shell",
        "offset_3d",
        "thicken",
    ]
    assert calls[0][2] == {"draft_angle_rad": 0.1}
    assert calls[1][2] == {"fillet_shape": "polynomial"}
    assert calls[3][2] == {"ref_face": 3}
    assert calls[5][2] == {"join": "intersection", "tolerance": 1e-4}
    assert calls[7][2] == {"symmetric": True, "join": "arc", "tolerance": 1e-3}
