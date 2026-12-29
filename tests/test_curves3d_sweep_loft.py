"""Tests for T020: 2D/3D curves, helices, torus/wedge, advanced sweep, guide loft, and ISO threads."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from cad.dsl import (
    Arc3D,
    Bezier2D,
    Bezier3D,
    Circle3D,
    Curve2D,
    Curve3D,
    Ellipse2D,
    Ellipse3D,
    Helix3D,
    Line3D,
    Part,
    Plane,
    Sketch,
    Spline3D,
    Wire3D,
    build_context,
)
from cad.kernel.adapters import RustBrepKernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import Circle2D, KernelError, Line2D


@pytest.fixture
def occt_ctx():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as ctx:
            yield ctx
    finally:
        kernel.close()


def _wire_length(kernel: OcctKernel, wire_id) -> float:
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(kernel._wires[wire_id], props)
    return float(props.Mass())


# ---------------------------------------------------------------------------
# Capabilities & Exports
# ---------------------------------------------------------------------------


def test_capabilities_and_exports():
    occt = OcctKernel()
    manifold = ManifoldKernel()
    try:
        oc_caps = occt.capabilities()
        assert oc_caps.loft_with_guides is True
        assert oc_caps.curves_3d is True

        mf_caps = manifold.capabilities()
        assert mf_caps.loft_with_guides is False
        assert mf_caps.curves_3d is False
    finally:
        occt.close()
        manifold.close()

    assert isinstance(Ellipse2D((0, 0), 5, 3), Curve2D)
    assert isinstance(Bezier2D([(0, 0), (1, 2), (2, 0)]), Curve2D)
    for curve in (
        Line3D((0, 0, 0), (1, 0, 0)),
        Arc3D((0, 0, 0), (1, 1, 0), (2, 0, 0)),
        Circle3D(Plane.xy(), 3.0),
        Ellipse3D(Plane.xy(), 5.0, 3.0),
        Spline3D([(0, 0, 0), (1, 1, 1), (2, 0, 2)]),
        Bezier3D([(0, 0, 0), (1, 2, 1), (2, 0, 0)]),
        Helix3D(2.0, 6.0, 5.0),
    ):
        assert isinstance(curve, Curve3D)


# ---------------------------------------------------------------------------
# Primitives: Torus & Wedge
# ---------------------------------------------------------------------------


def test_torus_full_and_half(occt_ctx):
    full = Part.torus(20.0, 5.0)
    rep = full.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    expected_full = 2.0 * (math.pi**2) * 20.0 * (5.0**2)
    assert full.mass_properties().volume == pytest.approx(expected_full, abs=1e-3)

    half = Part.torus(20.0, 5.0, angle_deg=180.0)
    rep_half = half.validate()
    assert rep_half.valid and rep_half.is_closed_manifold and rep_half.solid_count == 1
    assert half.mass_properties().volume == pytest.approx(expected_full / 2.0, abs=1e-3)

    with pytest.raises(KernelError) as exc:
        Part.torus(5.0, 5.0)
    assert exc.value.code == "INVALID_INPUT"


def test_wedge_primitive(occt_ctx):
    dx, dy, dz = 10.0, 8.0, 6.0
    xmin, zmin, xmax, zmax = 2.0, 1.0, 8.0, 5.0
    wedge = Part.wedge(dx, dy, dz, xmin, zmin, xmax, zmax)
    rep = wedge.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1

    lx = xmax - xmin
    lz = zmax - zmin
    expected_vol = dy * (dx * dz / 3.0 + lx * lz / 3.0 + (dx * lz + lx * dz) / 6.0)
    assert wedge.mass_properties().volume == pytest.approx(expected_vol, abs=1e-5)

    with pytest.raises(KernelError) as exc:
        Part.wedge(10.0, 8.0, 6.0, 8.0, 1.0, 2.0, 5.0)
    assert exc.value.code == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# 2D Curves: Ellipse, Bezier, Tangent-Constrained Spline
# ---------------------------------------------------------------------------


def test_trimmed_ellipse_close(occt_ctx):
    solid = Sketch().ellipse(10, 5, end_deg=180).close().extrude(1)
    assert solid.mass_properties().volume == pytest.approx(25 * math.pi)
    for plane in (Plane.xy(), Plane.yz(3)):
        wire = Wire3D().ellipse(10, 5, plane, end_deg=180).close().to_wire()
        assert occt_ctx.kernel._wires[wire].Closed()


def test_legacy_sweep_and_loft_keywords(occt_ctx):
    profile = Sketch().circle(2)
    path = Sketch(Plane.xz()).move_to(0, 0).line_to(0, 10)
    swept = Part.sweep(profile_sketch=profile, path_sketch=path)
    lofted = Part.loft(sketches=[profile, Sketch(Plane.xy(10)).circle(2)])
    for part in (swept, lofted):
        assert part.mass_properties().volume == pytest.approx(40 * math.pi)


def test_2d_ellipse_extrude(occt_ctx):
    solid = Sketch().ellipse(10.0, 5.0).extrude(4.0)
    rep = solid.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    expected = 4.0 * math.pi * 10.0 * 5.0
    assert solid.mass_properties().volume == pytest.approx(expected, abs=1e-3)

    rotated = Sketch().ellipse(10.0, 5.0, rotation_deg=45.0).extrude(2.0)
    assert rotated.validate().valid
    assert rotated.mass_properties().volume == pytest.approx(expected / 2.0, abs=1e-3)

    # Trimmed half-ellipse closed by a line segment
    semi = (
        Sketch()
        .ellipse(10.0, 5.0, start_deg=0.0, end_deg=180.0)
        .move_to(-10.0, 0.0)
        .line_to(10.0, 0.0)
        .extrude(2.0)
    )
    assert semi.validate().valid
    assert semi.mass_properties().volume == pytest.approx(
        math.pi * 10.0 * 5.0, abs=1e-3
    )


def test_2d_bezier_and_tangent_spline(occt_ctx):
    # Cubic Bezier arch closed along Y=0
    arch = (
        Sketch()
        .move_to(0.0, 0.0)
        .bezier([(0.0, 0.0), (2.0, 8.0), (8.0, 8.0), (10.0, 0.0)])
        .close()
        .extrude(3.0)
    )
    assert arch.validate().valid
    assert arch.mass_properties().volume > 0

    # Weighted rational Bezier
    rational = (
        Sketch()
        .bezier([(0.0, 0.0), (5.0, 10.0), (10.0, 0.0)], weights=[1.0, 2.0, 1.0])
        .close()
        .extrude(2.0)
    )
    assert rational.validate().valid
    assert rational.mass_properties().volume > 0

    # Tangent-constrained open spline closed back to origin
    tang_spline = (
        Sketch()
        .move_to(0.0, 0.0)
        .spline(
            [(0.0, 0.0), (5.0, 3.0), (10.0, 10.0)],
            start_tangent=(1.0, 0.0),
            end_tangent=(0.0, 1.0),
        )
        .line_to(0.0, 10.0)
        .close()
        .extrude(2.0)
    )
    assert tang_spline.validate().valid
    assert tang_spline.mass_properties().volume > 0

    # Single-end tangent constraint + Sketch.mirror support
    single_tang = (
        Sketch()
        .move_to(0.0, 0.0)
        .spline([(0.0, 0.0), (4.0, 4.0), (8.0, 0.0)], start_tangent=(1.0, 1.0))
        .close()
    )
    assert single_tang.extrude(2.0).validate().valid
    assert single_tang.mirror("x").extrude(2.0).validate().valid


def test_2d_ellipse_and_bezier_on_manifold():
    mf = ManifoldKernel()
    try:
        with build_context(mf):
            ell = Sketch().ellipse(10.0, 5.0).extrude(4.0)
            assert ell.validate().valid
            assert ell.mass_properties().volume == pytest.approx(
                4.0 * math.pi * 10.0 * 5.0, rel=0.01
            )
            bez = (
                Sketch()
                .bezier([(0.0, 0.0), (2.0, 6.0), (8.0, 6.0), (10.0, 0.0)])
                .close()
                .extrude(2.0)
            )
            assert bez.validate().valid
    finally:
        mf.close()


# ---------------------------------------------------------------------------
# 3D Curves & Helices
# ---------------------------------------------------------------------------


def test_helix_length_and_conical_spring(occt_ctx):
    helix_wire = Wire3D.helix(pitch=2.0, height=6.0, radius=10.0).to_wire()
    expected_len = 3.0 * math.hypot(math.tau * 10.0, 2.0)
    actual_len = _wire_length(occt_ctx.kernel, helix_wire)
    assert actual_len == pytest.approx(expected_len, abs=1e-4)

    # Left-handed helix has identical arc length
    lh_wire = Wire3D.helix(
        pitch=2.0, height=6.0, radius=10.0, left_handed=True
    ).to_wire()
    assert _wire_length(occt_ctx.kernel, lh_wire) == pytest.approx(
        expected_len, abs=1e-4
    )

    # Conical spiral swept with a r=0.5 circle into a valid manifold spring solid
    conical = Wire3D.helix(pitch=2.0, height=6.0, radius=10.0, top_radius=5.0)
    section_plane = Plane((10.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    profile = Sketch(section_plane).circle(0.5)
    spring = Part.sweep(profile, conical, mode="corrected_frenet")
    rep = spring.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert spring.mass_properties().volume > 0


def test_wire3d_primitives_and_beziers(occt_ctx):
    w = (
        Wire3D()
        .move_to(0, 0, 0)
        .line_to(10, 0, 0)
        .arc_to((15, 5, 5), (10, 10, 10))
        .bezier([(10, 10, 10), (5, 12, 15), (0, 10, 20)])
        .to_wire()
    )
    assert _wire_length(occt_ctx.kernel, w) > 25.0

    circle_w = Wire3D().circle(4.0, Plane.xy()).to_wire()
    assert _wire_length(occt_ctx.kernel, circle_w) == pytest.approx(
        math.tau * 4.0, abs=1e-4
    )

    ell_w = Wire3D().ellipse(6.0, 3.0, Plane.xy()).to_wire()
    assert _wire_length(occt_ctx.kernel, ell_w) > math.tau * 3.0


# ---------------------------------------------------------------------------
# Advanced Sweep (BRepOffsetAPI_MakePipeShell)
# ---------------------------------------------------------------------------


def test_advanced_sweep_modes_multisection_transitions_and_law(occt_ctx):
    # 1. 3D spline pipe with corrected_frenet vs fixed_binormal vs fixed
    path_3d = Wire3D().spline(
        [(0, 0, 0), (3, 2, 10), (6, -1, 20), (8, 2, 30)],
        start_tangent=(0, 0, 1),
        end_tangent=(0, 0, 1),
    )
    prof = Sketch(Plane.xy()).circle(1.0)
    pipe_cf = Part.sweep(prof, path_3d, mode="corrected_frenet")
    pipe_fb = Part.sweep(prof, path_3d, mode="fixed_binormal", binormal=(0, 1, 0))
    pipe_fixed = Part.sweep(prof, path_3d, mode="fixed")
    for p in (pipe_cf, pipe_fb, pipe_fixed):
        rep = p.validate()
        assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1

    # 2. Multi-section sweep: circle -> square along a 3D arc
    arc_path = Wire3D().move_to(0, 0, 0).arc_to((5, 0, 10), (0, 0, 20))
    sec_start = Sketch(Plane.from_normal((0, 0, 0), (1, 0, 1))).circle(2.5)
    sec_end = Sketch(Plane.from_normal((0, 0, 20), (-1, 0, 1))).rect(4.0, 4.0)
    multi = Part.sweep([sec_start, sec_end], arc_path, mode="corrected_frenet")
    rep_multi = multi.validate()
    assert rep_multi.valid and rep_multi.is_closed_manifold and rep_multi.solid_count == 1

    # 3. Sharp 90-degree L-path corner with transition="round" vs "right"
    l_path = Wire3D().move_to(0, 0, 0).line_to(10, 0, 0).line_to(10, 10, 0)
    l_prof = Sketch(Plane.yz(0.0)).circle(1.0)
    rounded = Part.sweep(l_prof, l_path, transition="round")
    right = Part.sweep(l_prof, l_path, transition="right")
    assert rounded.validate().valid
    assert right.validate().valid
    assert rounded.mass_properties().volume < right.mass_properties().volume

    # 4. Homothetic scale_law along a straight line -> exact frustum volume
    straight = Wire3D().move_to(0, 0, 0).line_to(0, 0, 10)
    base_circ = Sketch(Plane.xy()).circle(2.0)
    tapered = Part.sweep(base_circ, straight, scale_law=[(0.0, 1.0), (1.0, 2.0)])
    assert tapered.validate().valid
    expected_frustum = math.pi * 10.0 / 3.0 * (4.0 + 8.0 + 16.0)
    assert tapered.mass_properties().volume == pytest.approx(expected_frustum, abs=1e-2)

    # 5. Hollow profile sweep preserves inner hole
    hollow = Sketch(Plane.xz(0.0)).circle(2.0).circle_hole(1.0)
    arc_xy = Wire3D().move_to(0, 0, 0).arc_to((10, 10, 0), (20, 0, 0))
    tube = Part.sweep(hollow, arc_xy)
    assert tube.validate().valid
    expected_tube = (4.0 - 1.0) * math.pi * (10.0 * math.pi)
    assert tube.mass_properties().volume == pytest.approx(expected_tube, rel=1e-3)

    # 6. Auxiliary spine sweep & open shell (make_solid=False)
    main_spine = Wire3D().move_to(0, 0, 0).line_to(0, 0, 15)
    aux = Wire3D().helix(pitch=60.0, height=15.0, radius=5.0)
    rect_prof = Sketch(Plane.xy()).rect(2.0, 1.0)
    twisted = Part.sweep(
        rect_prof, main_spine, aux_spine=aux, aux_contact="none"
    )
    assert twisted.validate().valid
    shell_sweep = Part.sweep(rect_prof, main_spine, make_solid=False)
    assert len(shell_sweep.faces()) == 4


# ---------------------------------------------------------------------------
# Guide-Curve Loft & Apex Vertex
# ---------------------------------------------------------------------------


def test_guide_curve_loft_and_apex(occt_ctx):
    # 1. Loft between two circles guided by a curved 3D Arc3D spine
    c0 = Sketch(Plane.xy(0.0)).circle(3.0)
    c1 = Sketch(Plane.xy(20.0)).circle(2.0)
    guide = Wire3D().move_to(0, 0, 0).arc_to((5, 0, 10), (0, 0, 20))
    guided = Part.loft([c0, c1], guides=[guide])
    rep = guided.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert guided.mass_properties().center_of_mass[0] > 2.0

    # 2. Loft to end_vertex apex -> exact cone volume
    pointed = Part.loft([Sketch(Plane.xy(0.0)).circle(3.0)], end_vertex=(0.0, 0.0, 20.0))
    rep_p = pointed.validate()
    assert rep_p.valid and rep_p.is_closed_manifold and rep_p.solid_count == 1
    expected_cone = math.pi * (3.0**2) * 20.0 / 3.0
    assert pointed.mass_properties().volume == pytest.approx(expected_cone, abs=1e-3)

    # 3. Continuity and smoothing options
    c_mid = Sketch(Plane.xy(10.0)).circle(4.0)
    smooth_loft = Part.loft(
        [c0, c_mid, c1],
        continuity="g1",
        smoothing=True,
        check_compatibility=True,
    )
    assert smooth_loft.validate().valid

    # 4. Loft with Wire3D profiles directly
    w_loft = Part.loft(
        [Wire3D().circle(3.0, Plane.xy(0.0)), Wire3D().circle(1.5, Plane.xy(10.0))],
        ruled=True,
    )
    assert w_loft.validate().valid


# ---------------------------------------------------------------------------
# Opt-In 3D Modeled ISO Metric Threads
# ---------------------------------------------------------------------------


def test_iso_metric_thread_m8(occt_ctx):
    thread = Part.thread("M8", length=10.0)
    rep = thread.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1, rep.issues
    bb = thread.bbox()
    assert bb.size[0] == pytest.approx(8.0, abs=0.05)
    assert bb.size[1] == pytest.approx(8.0, abs=0.05)
    assert bb.size[2] == pytest.approx(10.0, abs=0.05)


def test_iso_thread_options(occt_ctx):
    # Left-handed, custom pitch+diameter, no chamfer, clearance, and non-XY plane
    lh = Part.thread(
        1.0,
        length=6.0,
        diameter=6.0,
        left_handed=True,
        clearance=0.1,
        lead_in_chamfer=False,
    )
    rep_lh = lh.validate()
    assert rep_lh.valid and rep_lh.is_closed_manifold and rep_lh.solid_count == 1
    assert lh.bbox().size[0] == pytest.approx(5.9, abs=0.05)
    assert lh.bbox().size[2] == pytest.approx(6.0, abs=0.05)

    # Internal thread cutter with clearance on tilted plane
    internal_cutter = Part.thread(
        "M6",
        length=5.0,
        internal=True,
        clearance=0.2,
        plane=Plane.xz(0.0),
    )
    rep_int = internal_cutter.validate()
    assert rep_int.valid and rep_int.is_closed_manifold and rep_int.solid_count == 1
    assert internal_cutter.bbox().size[0] == pytest.approx(6.2, abs=0.05)
    assert internal_cutter.bbox().size[1] == pytest.approx(5.0, abs=0.05)

    with pytest.raises(ValueError):
        Part.thread(1.0, length=5.0)  # missing diameter for numeric pitch


# ---------------------------------------------------------------------------
# Manifold Fallback, Adapter Forwarding & No Kernel Leak
# ---------------------------------------------------------------------------


def test_manifold_unsupported_ops():
    mf = ManifoldKernel()
    try:
        with pytest.raises(KernelError) as exc:
            mf.make_wire_3d([Line3D((0, 0, 0), (1, 0, 0))])
        assert exc.value.code == "UNSUPPORTED_OP"

        with pytest.raises(KernelError) as exc:
            mf.make_torus(10.0, 2.0, Plane.xy())
        assert exc.value.code == "UNSUPPORTED_OP"

        with pytest.raises(KernelError) as exc:
            mf.make_wedge(10, 8, 6, 2, 1, 8, 5, Plane.xy())
        assert exc.value.code == "UNSUPPORTED_OP"

        w0 = mf.make_wire([Circle2D((0, 0), 3.0)], Plane.xy(0.0))
        w1 = mf.make_wire([Circle2D((0, 0), 2.0)], Plane.xy(10.0))
        guide = mf.make_wire([Line2D((0, 0), (0, 10))], Plane.xz())
        with pytest.raises(KernelError) as exc:
            mf.loft([w0, w1], guides=[guide])
        assert exc.value.code == "UNSUPPORTED_OP"

        with pytest.raises(KernelError) as exc:
            mf.loft([w0], end_vertex=(0.0, 0.0, 10.0))
        assert exc.value.code == "UNSUPPORTED_OP"

        face = mf.make_face(w0)
        with pytest.raises(KernelError) as exc:
            mf.sweep(face, guide, mode="fixed_binormal", binormal=(1, 0, 0))
        assert exc.value.code == "UNSUPPORTED_OP"

        with pytest.raises(KernelError) as exc:
            mf.sweep([face, w1], guide)
        assert exc.value.code == "UNSUPPORTED_OP"
    finally:
        mf.close()


def test_native_adapter_forwards_new_ops(monkeypatch):
    import sys

    calls = []
    bridge = SimpleNamespace(
        make_box=lambda *a, **kw: calls.append(("make_box", a, kw)),
        make_wire_3d=lambda *a, **kw: calls.append(("make_wire_3d", a, kw)),
        make_torus=lambda *a, **kw: calls.append(("make_torus", a, kw)),
        make_wedge=lambda *a, **kw: calls.append(("make_wedge", a, kw)),
        sweep=lambda *a, **kw: calls.append(("sweep", a, kw)),
        loft=lambda *a, **kw: calls.append(("loft", a, kw)),
    )
    mod = SimpleNamespace(__version__="0.1", Kernel=lambda: bridge)
    monkeypatch.setitem(sys.modules, "brep_kernel", mod)

    adapter = RustBrepKernel()
    adapter.make_wire_3d([Line3D((0, 0, 0), (1, 0, 0))])
    adapter.make_torus(10.0, 2.0, Plane.xy())
    adapter.make_wedge(10, 8, 6, 2, 1, 8, 5, Plane.xy())
    adapter.sweep(1, 2, mode="frenet", transition="round")
    adapter.loft([1, 2], guides=[3], end_vertex=(0, 0, 10))
    assert [c[0] for c in calls] == [
        "make_wire_3d",
        "make_torus",
        "make_wedge",
        "sweep",
        "loft",
    ]
    assert calls[3][2] == {"mode": "frenet", "transition": "round"}
    assert calls[4][2] == {"guides": [3], "end_vertex": (0, 0, 10)}


def test_no_kernel_leak_in_curves3d():
    src = Path("cad/dsl/curves3d.py").read_text(encoding="utf-8")
    assert "import OCP" not in src
    assert "from OCP" not in src
    assert "manifold3d" not in src
