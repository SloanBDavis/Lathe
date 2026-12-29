"""Tests for T023: fuzzy booleans, splitter, sectioning, projection/imprint/wrap, healing & defeaturing."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from cad.dsl import (
    Part,
    Plane,
    SectionResult,
    Sketch,
    build_context,
    feature,
)
from cad.kernel.adapters import RustBrepKernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import (
    Arc2D,
    Bezier2D,
    Circle2D,
    Ellipse2D,
    KernelError,
    Line2D,
    Spline2D,
)


@pytest.fixture
def occt():
    kernel = OcctKernel()
    try:
        yield kernel
    finally:
        kernel.close()


@pytest.fixture
def ctx(occt):
    with build_context(occt) as context:
        yield context


def test_capabilities_flags(occt):
    occt_caps = occt.capabilities()
    assert occt_caps.fuzzy_booleans is True
    assert occt_caps.defeaturing is True

    mk = ManifoldKernel()
    try:
        mk_caps = mk.capabilities()
        assert mk_caps.fuzzy_booleans is False
        assert mk_caps.defeaturing is False
    finally:
        mk.close()


def test_fuzzy_boolean_micro_gap_and_simplify(ctx):
    b1 = Part.box(10, 10, 10)
    b2 = Part.box(10, 10, 10).translate(10.0005, 0, 0)

    # Without fuzzy tolerance, the 5e-4 mm gap leaves 2 disjoint solids.
    disjoint = b1.union(b2)
    assert disjoint.validate(allow_multi_solid=True).solid_count == 2

    # With fuzzy_tol=1e-3 and simplify=True, fuses into 1 valid solid with 6 unified planar faces.
    fused = b1.union(b2, fuzzy_tol=1e-3, simplify=True)
    report = fused.validate()
    assert report.valid and report.is_closed_manifold
    assert report.solid_count == 1
    assert len(fused.faces()) == 6
    assert all(f.geom_type == "plane" for f in fused.faces())
    assert fused.mass_properties().volume == pytest.approx(2000.05, rel=1e-3)

    # Cut and intersect also accept fuzzy_tol, glue, and simplify kwargs.
    cutter = Part.box(5, 10, 10).translate(15.0005, 0, 0)
    cut_res = fused.cut(cutter, fuzzy_tol=1e-3, simplify=True)
    assert cut_res.validate().valid
    assert cut_res.mass_properties().volume == pytest.approx(1500.05, rel=1e-3)

    inter_res = fused.intersect(Part.box(10, 10, 10), fuzzy_tol=1e-4, simplify=True)
    assert inter_res.validate().valid
    assert inter_res.mass_properties().volume == pytest.approx(1000.0, rel=1e-3)


def test_boolean_glue_modes_and_validation(occt):
    b1 = occt.make_box(10, 10, 10, Plane.xy())
    b2 = occt.make_box(10, 10, 10, Plane((10, 0, 0), (0, 0, 1), (1, 0, 0)))
    for glue in ("off", "shift", "full"):
        res = occt.boolean("union", b1, [b2], glue=glue, simplify=True)
        assert occt.validate(res).valid
        assert len(occt.entities(res, "face")) == 6
        assert occt.mass_properties(res).volume == pytest.approx(2000.0)

    with pytest.raises(KernelError) as exc:
        occt.boolean("union", b1, [b2], fuzzy_tol=-1e-3)
    assert exc.value.code == "INVALID_INPUT" and exc.value.op == "boolean"

    with pytest.raises(KernelError) as exc:
        occt.boolean("union", b1, [b2], glue="invalid")  # type: ignore[arg-type]
    assert exc.value.code == "INVALID_INPUT" and exc.value.op == "boolean"


def test_split_plane_and_keep_merged(ctx):
    box = Part.box(10, 10, 10)
    halves = box.split(Plane.xy(z=4.0))
    assert len(halves) == 2
    for piece in halves:
        rep = piece.validate()
        assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    volumes = sorted(p.mass_properties().volume for p in halves)
    assert volumes == pytest.approx([400.0, 600.0], abs=1e-6)

    merged = box.split(Plane.xy(z=4.0), keep_merged=True)
    assert len(merged) == 1
    # 4 side faces split into 8 + top + bottom + shared partition = 11 faces.
    assert len(merged[0].faces()) > len(box.faces())
    assert merged[0].mass_properties().volume == pytest.approx(1000.0, abs=1e-6)


def test_split_multiple_planes_and_solid_tool(ctx):
    box = Part.box(10, 10, 10)
    thirds = box.split(Plane.xy(z=3.0), Plane.xy(z=7.0))
    assert len(thirds) == 3
    assert all(p.validate().valid for p in thirds)
    assert sorted(p.mass_properties().volume for p in thirds) == pytest.approx(
        [300.0, 300.0, 400.0], abs=1e-6
    )

    # Split a solid by another overlapping solid tool.
    cutter = Part.cylinder(2.0, 20.0).translate(5, 5, -5)
    pieces = box.split(cutter)
    assert len(pieces) == 2
    assert all(p.validate().valid for p in pieces)
    assert sum(p.mass_properties().volume for p in pieces) == pytest.approx(
        1000.0, rel=1e-4
    )

    # Diagonal plane split of a cube produces two equal 500 mm^3 wedges.
    diag = box.split(Plane.from_normal((5, 5, 5), (1, 1, 0)))
    assert len(diag) == 2
    assert all(p.validate().valid for p in diag)
    assert [p.mass_properties().volume for p in diag] == pytest.approx(
        [500.0, 500.0], abs=1e-5
    )


def test_section_cylinder_and_hollow_tube(ctx):
    cyl = Part.cylinder(5.0, 20.0)
    sec = cyl.section(Plane.xy(z=10.0))
    assert isinstance(sec, SectionResult)
    assert len(sec.wires) == 1
    assert len(sec.polylines) == 1
    assert len(sec.polylines[0]) >= 8
    assert all(pt[2] == pytest.approx(10.0, abs=1e-6) for pt in sec.polylines[0])
    assert sec.total_length == pytest.approx(10.0 * math.pi, abs=1e-3)
    assert sec.planar_area == pytest.approx(25.0 * math.pi, abs=1e-3)

    # Hollow tube: planar_area subtracts inner hole area accurately.
    tube = Part.cylinder(10.0, 20.0) - Part.cylinder(5.0, 24.0).translate(0, 0, -2)
    tube_sec = tube.section(Plane.xy(z=10.0))
    assert len(tube_sec.wires) == 2
    assert tube_sec.total_length == pytest.approx(30.0 * math.pi, abs=1e-3)
    assert tube_sec.planar_area == pytest.approx(75.0 * math.pi, abs=1e-3)

    # Solid-solid section returns 3D intersection curves with planar_area=None.
    box = Part.box(20, 20, 20, centered=(True, True, False))
    tool = Part.cylinder(4.0, 30.0).translate(0, 0, -5)
    solid_sec = box.section(tool)
    assert len(solid_sec.wires) >= 2
    assert solid_sec.planar_area is None
    assert solid_sec.total_length == pytest.approx(16.0 * math.pi, abs=1e-2)

    # Plane that misses the solid returns empty section.
    miss = cyl.section(Plane.xy(z=100.0))
    assert miss.wires == ()
    assert miss.polylines == ()
    assert miss.total_length == 0.0
    assert miss.planar_area is None


def test_project_wire_and_imprint(ctx):
    cyl = Part.cylinder(5.0, 20.0)
    sketch = Sketch(Plane.xz(y=-10.0)).circle(2.0, center=(0.0, 10.0))

    # Directional projection along +Y hits front and back of the cylinder.
    projected = ctx.kernel.project_wire(
        sketch.to_wire(), cyl.shape_id, direction=(0.0, 1.0, 0.0)
    )
    assert len(projected) == 2

    # Normal projection (direction=None) onto cylinder.
    normal_proj = ctx.kernel.project_wire(
        sketch.to_wire(), cyl.shape_id, direction=None
    )
    assert len(normal_proj) >= 1

    # Imprint splits the cylindrical face while keeping identical volume & validity.
    before_faces = len(cyl.faces())
    before_vol = cyl.mass_properties().volume
    imprinted = cyl.imprint(sketch, direction=(0.0, 1.0, 0.0))
    rep = imprinted.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert len(imprinted.faces()) > before_faces
    assert imprinted.mass_properties().volume == pytest.approx(before_vol, rel=1e-5)

    # Normal-projection imprint (direction=None) also splits face cleanly.
    normal_imp = cyl.imprint(sketch, direction=None)
    rep_n = normal_imp.validate()
    assert rep_n.valid and rep_n.is_closed_manifold and rep_n.solid_count == 1
    assert len(normal_imp.faces()) > before_faces
    assert normal_imp.mass_properties().volume == pytest.approx(before_vol, rel=1e-5)


def test_wrap_cylinder_emboss_and_deboss(ctx):
    cyl = Part.cylinder(10.0, 20.0)
    base_vol = cyl.mass_properties().volume
    rect = Sketch().rect(6.0, 4.0, center=(0.0, 10.0))

    # Surface-only wrap (depth=0.0) produces a cylindrical face with area = 6 * 4 = 24.
    surf = Part.wrap_cylinder(rect, radius=10.0, depth=0.0)
    assert len(surf.faces()) == 1
    assert surf.faces().single().geom_type == "cylinder"
    assert surf.faces().single().area_or_length == pytest.approx(24.0, rel=1e-4)

    # Emboss outward by 1.5 mm -> exact cylindrical shell wedge volume.
    expected_emboss = (6.0 / 10.0) * ((11.5**2 - 10.0**2) / 2.0) * 4.0
    embossed = cyl.emboss_cylinder(rect, radius=10.0, depth=1.5)
    rep_emb = embossed.validate()
    assert rep_emb.valid and rep_emb.is_closed_manifold and rep_emb.solid_count == 1
    added_vol = embossed.mass_properties().volume - base_vol
    assert added_vol == pytest.approx(expected_emboss, rel=0.01)

    # Deboss inward by 1.5 mm -> cleanly cuts engraved pocket.
    expected_deboss = (6.0 / 10.0) * ((10.0**2 - 8.5**2) / 2.0) * 4.0
    debossed = cyl.emboss_cylinder(rect, radius=10.0, depth=1.5, deboss=True)
    rep_deb = debossed.validate()
    assert rep_deb.valid and rep_deb.is_closed_manifold and rep_deb.solid_count == 1
    removed_vol = base_vol - debossed.mass_properties().volume
    assert removed_vol == pytest.approx(expected_deboss, rel=0.01)


def test_wrap_cylinder_curve_types_and_cw_winding(ctx):
    cyl = Part.cylinder(10.0, 20.0)
    base_vol = cyl.mass_properties().volume

    # Circle2D emboss.
    circ = Sketch().circle(2.0, center=(0.0, 10.0))
    emb_circ = cyl.emboss_cylinder(circ, radius=10.0, depth=1.0)
    assert emb_circ.validate().valid
    assert emb_circ.mass_properties().volume > base_vol

    # Rounded rectangle (Line2D + Arc2D) emboss.
    rrect = Sketch().rounded_rect(6.0, 4.0, 0.8, center=(0.0, 10.0))
    emb_rr = cyl.emboss_cylinder(rrect, radius=10.0, depth=1.0)
    assert emb_rr.validate().valid
    assert emb_rr.mass_properties().volume > base_vol

    # Closed Spline2D, Ellipse2D, Bezier2D, and radius < 1.0 wrap tests.
    spline_curves = [
        Spline2D([(0, 8), (2, 10), (0, 12), (-2, 10)], closed=True)
    ]
    sp_id = ctx.kernel.wrap_cylinder(spline_curves, 10.0, Plane.xy(), depth=1.0)
    assert ctx.kernel.validate(sp_id).valid

    ell_id = ctx.kernel.wrap_cylinder(
        [Ellipse2D((0.0, 10.0), 3.0, 1.5, rotation_rad=0.3)],
        10.0,
        Plane.xy(),
        depth=1.0,
    )
    assert ctx.kernel.validate(ell_id).valid

    bez_curves = [
        Bezier2D([(-2.0, 8.0), (0.0, 6.5), (2.0, 8.0)]),
        Line2D((2.0, 8.0), (2.0, 12.0)),
        Line2D((2.0, 12.0), (-2.0, 12.0)),
        Line2D((-2.0, 12.0), (-2.0, 8.0)),
    ]
    bez_id = ctx.kernel.wrap_cylinder(bez_curves, 10.0, Plane.xy(), depth=1.0)
    assert ctx.kernel.validate(bez_id).valid

    small_cyl_id = ctx.kernel.wrap_cylinder(
        [Circle2D((0.0, 2.0), 0.2)], 0.5, Plane.xy(), depth=0.1
    )
    assert ctx.kernel.validate(small_cyl_id).valid

    # Clockwise-wound polygon should still produce bounded positive face & solid.
    cw_pts = [(-3.0, 8.0), (-3.0, 12.0), (3.0, 12.0), (3.0, 8.0)]
    cw_curves = [Line2D(cw_pts[i], cw_pts[(i + 1) % 4]) for i in range(4)]
    cw_id = ctx.kernel.wrap_cylinder(cw_curves, 10.0, Plane.xy(), depth=1.5)
    assert ctx.kernel.validate(cw_id).valid
    expected = (6.0 / 10.0) * ((11.5**2 - 10.0**2) / 2.0) * 4.0
    assert ctx.kernel.mass_properties(cw_id).volume == pytest.approx(expected, rel=1e-3)

    # Validation errors on invalid depth / radius.
    with pytest.raises(ValueError):
        cyl.emboss_cylinder(circ, radius=10.0, depth=0.0)
    with pytest.raises(KernelError) as exc:
        ctx.kernel.wrap_cylinder(
            [Circle2D((0, 10), 2.0)], 10.0, Plane.xy(), depth=12.0, outward=False
        )
    assert exc.value.code == "INVALID_INPUT"


def test_heal_unify_same_domain_and_sew(ctx):
    b1 = Part.box(10, 10, 10)
    b2 = Part.box(10, 10, 10).translate(10, 0, 0)
    fused = b1 | b2
    assert len(fused.faces()) == 10

    healed = fused.heal(unify_same_domain=True)
    rep = healed.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert len(healed.faces()) == 6
    assert healed.mass_properties().volume == pytest.approx(2000.0, abs=1e-6)

    # Sew disconnected faces of a box back into a valid closed solid.
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for face_desc in b1.faces():
        builder.Add(compound, ctx.kernel._faces[face_desc.id])
    unsewn_id = ctx.kernel._store(compound)
    assert not ctx.kernel.validate(unsewn_id).valid

    sewn_id = ctx.kernel.heal(unsewn_id, sew=True, tolerance=1e-4)
    sewn_rep = ctx.kernel.validate(sewn_id)
    assert sewn_rep.valid and sewn_rep.is_closed_manifold and sewn_rep.solid_count == 1
    assert ctx.kernel.mass_properties(sewn_id).volume == pytest.approx(1000.0, abs=1e-6)


def test_defeature_hole_and_fillets_with_provenance(ctx):
    # 1. Box (10x20x30) with through-hole (r=2): defeaturing restores exact 6000 mm^3 & 6 faces.
    with feature("stock"):
        stock = Part.box(10, 20, 30)
    with feature("bore"):
        bored = stock - Part.cylinder(2.0, 40.0).translate(5, 10, -5)
    assert bored.mass_properties().volume < 6000.0
    assert len(bored.faces().cylindrical()) == 1

    with feature("defeature_hole"):
        restored = bored.defeature(bored.faces().cylindrical())
    rep = restored.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert len(restored.faces()) == 6
    assert restored.mass_properties().volume == pytest.approx(6000.0, abs=1e-5)

    # Provenance history preserved through defeature.
    prov = ctx.face_provenance(restored.shape_id)
    assert len(prov) == 6
    assert all("(stock)" in label for label in prov.values())

    # 2. Box with filleted top edges: defeaturing removes fillets and restores sharp box.
    filleted = stock.fillet(stock.edges().top(), 2.0)
    assert filleted.mass_properties().volume < 6000.0
    assert len(filleted.faces().cylindrical()) == 4

    unfilleted = filleted.defeature(filleted.faces().cylindrical())
    rep_f = unfilleted.validate()
    assert rep_f.valid and rep_f.is_closed_manifold and rep_f.solid_count == 1
    assert len(unfilleted.faces()) == 6
    assert unfilleted.mass_properties().volume == pytest.approx(6000.0, abs=1e-5)

    # Empty selection raises INVALID_INPUT.
    with pytest.raises(KernelError) as exc:
        stock.defeature([])
    assert exc.value.code == "INVALID_INPUT" and exc.value.op == "defeature"


def test_manifold_fallback_and_preserved_booleans():
    mk = ManifoldKernel()
    try:
        b1 = mk.make_box(10, 10, 10, Plane.xy())
        b2 = mk.make_box(10, 10, 10, Plane((5, 0, 0), (0, 0, 1), (1, 0, 0)))
        w = mk.make_wire([Circle2D((0, 0), 2.0)], Plane.xy())
        face_id = mk.entities(b1, "face")[0].id

        # Existing boolean() calls with default kwargs continue working seamlessly.
        fused = mk.boolean("union", b1, [b2])
        assert mk.validate(fused).valid
        assert mk.mass_properties(fused).volume == pytest.approx(1500.0)

        # Unsupported new kwargs and operations raise UNSUPPORTED_OP.
        for op_name, fn in [
            ("boolean", lambda: mk.boolean("union", b1, [b2], fuzzy_tol=1e-3)),
            ("boolean", lambda: mk.boolean("union", b1, [b2], glue="shift")),
            ("boolean", lambda: mk.boolean("union", b1, [b2], simplify=True)),
            ("split", lambda: mk.split(b1, [Plane.xy(5.0)])),
            ("section", lambda: mk.section(b1, Plane.xy(5.0))),
            ("project_wire", lambda: mk.project_wire(w, b1, direction=(0, 0, 1))),
            ("imprint", lambda: mk.imprint(b1, w, direction=(0, 0, 1))),
            ("wrap_cylinder", lambda: mk.wrap_cylinder([Circle2D((0, 0), 2)], 10, Plane.xy())),
            ("heal", lambda: mk.heal(b1)),
            ("defeature", lambda: mk.defeature(b1, [face_id])),
        ]:
            with pytest.raises(KernelError) as exc:
                fn()
            assert exc.value.code == "UNSUPPORTED_OP"
            assert exc.value.op == op_name
    finally:
        mk.close()


def test_adapter_forwarding(monkeypatch):
    calls: list[tuple[str, tuple, dict]] = []

    def recorder(name: str):
        def _fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            return name

        return _fn

    bridge = SimpleNamespace(
        make_box=recorder("make_box"),
        boolean=recorder("boolean"),
        split=recorder("split"),
        section=recorder("section"),
        project_wire=recorder("project_wire"),
        imprint=recorder("imprint"),
        wrap_cylinder=recorder("wrap_cylinder"),
        heal=recorder("heal"),
        defeature=recorder("defeature"),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "brep_kernel",
        SimpleNamespace(__version__="0.1", Kernel=lambda: bridge),
    )

    adapter = RustBrepKernel()
    assert adapter.boolean("union", 1, [2]) == "boolean"
    assert calls[-1] == ("boolean", ("union", 1, [2]), {})
    assert adapter.boolean("union", 1, [2], fuzzy_tol=1e-3, glue="full", simplify=True) == "boolean"
    assert calls[-1] == (
        "boolean",
        ("union", 1, [2]),
        {"fuzzy_tol": 1e-3, "glue": "full", "simplify": True},
    )
    assert adapter.split(1, [Plane.xy()], fuzzy_tol=1e-4, keep_merged=True) == "split"
    assert adapter.section(1, Plane.xy(), approximate=False, deflection=0.1) == "section"
    assert adapter.project_wire(3, 1, direction=(0, 1, 0)) == "project_wire"
    assert adapter.imprint(1, 3, direction=(0, 1, 0), fuzzy_tol=1e-4) == "imprint"
    assert adapter.wrap_cylinder([Arc2D((0, 0), (1, 1), (2, 0))], 10.0, Plane.xy(), depth=1.0, outward=False) == "wrap_cylinder"
    assert adapter.heal(1, unify_same_domain=False, fix_small_faces=False, sew=True, tolerance=1e-3) == "heal"
    assert adapter.defeature(1, [4], fuzzy_tol=1e-4) == "defeature"


# --- F020 Regression Tests (Findings 4-8) ---


def test_heal_sew_preserves_internal_cavity_and_disjoint_solids(ctx):
    """F020 Finding 4: heal(sew=True) must reconstruct cavity containment instead of overlapping solids."""
    hollow = Part.box(10, 10, 10).cut(Part.box(4, 4, 4).translate(3, 3, 3))
    assert hollow.mass_properties().volume == pytest.approx(936.0, abs=1e-5)
    assert hollow.validate().valid

    healed = hollow.heal(sew=True)
    rep = healed.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert healed.mass_properties().volume == pytest.approx(936.0, abs=1e-5)

    # Disjoint outer solids remain separate valid solids.
    two_boxes = hollow.union(Part.box(5, 5, 5).translate(20, 0, 0))
    healed_two = two_boxes.heal(sew=True)
    rep_two = healed_two.validate(allow_multi_solid=True)
    assert rep_two.valid and rep_two.is_closed_manifold and rep_two.solid_count == 2
    assert healed_two.mass_properties().volume == pytest.approx(936.0 + 125.0, abs=1e-4)


def test_wrap_cylinder_preserves_spline_area_across_radii(ctx):
    """F020 Finding 5: Cylindrical wrapping must preserve spline shape and surface area."""
    from cad.dsl import Surface

    s = Sketch().spline([(0, 0), (1, 2), (4, 3), (6, 0)]).close()
    planar_area = Surface.planar(s).area()
    for radius in (5.0, 10.0, 20.0):
        wrapped = Part.wrap_cylinder(s, radius)
        assert wrapped.mass_properties().surface_area == pytest.approx(
            planar_area, rel=1e-5
        )


def test_wrap_cylinder_and_emboss_preserve_sketch_holes(ctx):
    """F020 Finding 6: wrap_cylinder and emboss_cylinder must map and preserve inner hole loops."""
    solid_sk = Sketch().rect(8, 8)
    holed_sk = Sketch().rect(8, 8).rect_hole(4, 4)

    expected_solid = 64.0 * (11.0**2 - 10.0**2) / 20.0
    expected_holed = (64.0 - 16.0) * (11.0**2 - 10.0**2) / 20.0

    w_solid = Part.wrap_cylinder(solid_sk, 10.0, depth=1.0)
    w_holed = Part.wrap_cylinder(holed_sk, 10.0, depth=1.0)
    assert w_solid.validate().valid
    assert w_holed.validate().valid
    assert w_solid.mass_properties().volume == pytest.approx(expected_solid, rel=1e-4)
    assert w_holed.mass_properties().volume == pytest.approx(expected_holed, rel=1e-4)

    # Emboss and deboss on a cylinder also preserve the hole.
    cyl = Part.cylinder(10.0, 20.0)
    base_vol = cyl.mass_properties().volume
    holed_at_mid = Sketch().rect(8, 8, center=(0, 10)).rect_hole(4, 4, center=(0, 10))

    embossed = cyl.emboss_cylinder(holed_at_mid, radius=10.0, depth=1.0)
    assert embossed.validate().valid
    assert embossed.mass_properties().volume - base_vol == pytest.approx(
        expected_holed, rel=1e-3
    )

    expected_deboss = (64.0 - 16.0) * (10.0**2 - 9.0**2) / 20.0
    debossed = cyl.emboss_cylinder(holed_at_mid, radius=10.0, depth=1.0, deboss=True)
    assert debossed.validate().valid
    assert base_vol - debossed.mass_properties().volume == pytest.approx(
        expected_deboss, rel=1e-3
    )


def test_normal_projection_only_hits_closest_face(ctx):
    """F020 Finding 7: Normal projection (direction=None) must keep only the closest branch."""
    box = Part.box(10, 10, 10)
    sk = Sketch(Plane.xy(12)).circle(2, (5, 5))

    normal_wires = ctx.kernel.project_wire(sk.to_wire(), box.shape_id)
    assert len(normal_wires) == 1

    imprinted = box.imprint(sk)
    assert imprinted.validate().valid
    assert len(imprinted.faces().top()) == 2
    assert len(imprinted.faces().bottom()) == 1

    # Explicit directional projection still allows hitting both top and bottom faces.
    dir_wires = ctx.kernel.project_wire(
        sk.to_wire(), box.shape_id, direction=(0.0, 0.0, -1.0)
    )
    assert len(dir_wires) == 2


def test_defeature_raises_when_selected_face_cannot_be_removed(ctx):
    """F020 Finding 8: Defeaturing must raise KernelError on total or partial removal failure."""
    box = Part.box(10, 10, 10)
    with pytest.raises(KernelError) as exc:
        box.defeature(box.faces().top())
    assert exc.value.code == "BOOLEAN_FAILED"
    assert exc.value.op == "defeature"

    # Partial failure: combining a removable hole face with an unremovable box lid must also fail.
    holed = box.cut(Part.cylinder(2, 12).translate(5, 5, -1))
    mixed_ids = holed.faces().cylindrical().ids() + holed.faces().top().ids()
    with pytest.raises(KernelError) as exc_partial:
        ctx.kernel.defeature(holed.shape_id, mixed_ids)
    assert exc_partial.value.code == "BOOLEAN_FAILED"
    assert exc_partial.value.op == "defeature"
