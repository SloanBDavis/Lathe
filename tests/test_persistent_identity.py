"""Tests for T031: Persistent Feature Identity & Feature-Tagged Selectors."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from cad.dsl import (
    EntityProvenance,
    Part,
    Plane,
    Sketch,
    Surface,
    Z,
    build_context,
    feature,
    tag,
)
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.runtime.models import PickMap, SelectionContext
from cad.runtime.sandbox import (
    BuildOptions,
    build_model,
    inspect_model_entities,
    run_sweep,
)


@pytest.fixture
def ctx():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as context:
            yield context
    finally:
        kernel.close()


def test_core_generators_feature_and_tag_identity(ctx):
    with feature("base", tags=("structural",)):
        box = Part.box(20, 15, 10)
        cyl = Part.cylinder(6, 12)
        cone = Part.cone(6, 3, 10)
        sphere = Part.sphere(5)
        torus = Part.torus(10, 2)
        wedge = Part.wedge(10, 8, 6, 2, 1, 8, 5)
        ext = Sketch().rect(14, 10).extrude(8)
        rev = Sketch(Plane.xz()).rect(2, 4, (5, 0)).revolve((0, 0, 0), Z, 180)
        loft = Part.loft(
            [Sketch().circle(5), Sketch(Plane.xy(10)).circle(2)], ruled=True
        )
        sweep = Part.sweep(
            Sketch().circle(2),
            Sketch(Plane.xz()).move_to(0, 0).line_to(0, 12),
        )
        wrapped = Part.wrap_cylinder(
            Sketch().rect(4, 3, (4, 4)), radius=10.0, depth=1.5
        )

    for part in (box, cyl, cone, sphere, torus, wedge, ext, rev, loft, sweep, wrapped):
        all_faces = part.faces()
        assert len(all_faces) > 0
        assert part.faces(feature="base").ids() == all_faces.ids()
        assert part.faces().from_feature("base").ids() == all_faces.ids()
        assert part.faces().tagged("structural").ids() == all_faces.ids()
        assert part.faces(feature="base", tag="structural").ids() == all_faces.ids()
        assert len(part.faces(feature="nonexistent")) == 0
        assert len(part.faces().tagged("nonexistent")) == 0

        info = ctx.face_provenance_info(part.shape_id)
        assert len(info) == len(all_faces)
        for ep in info.values():
            assert isinstance(ep, EntityProvenance)
            assert "base" in ep.features
            assert "structural" in ep.tags
            assert ep.op != ""


def test_boolean_self_vs_tool_preservation(ctx):
    with feature("base"):
        plate = Part.box(80, 60, 10)

    with feature("boss"):
        boss_cyl = Part.cylinder(12, 20).translate(40, 30, 0)
        part = plate.union(boss_cyl)

    # Case 1: cutter created inside `with feature("bore"):`
    with feature("bore"):
        part_inside = part.cut(Part.cylinder(4, 30).translate(40, 30, -5))

    # Case 2: cutter created outside `with feature("bore"):` and passed into cut() inside it
    external_cutter = Part.cylinder(4, 30).translate(40, 30, -5)
    with feature("bore"):
        part_outside = part.cut(external_cutter)

    for variant in (part_inside, part_outside):
        base_faces = variant.faces(feature="base")
        boss_faces = variant.faces(feature="boss")
        bore_faces = variant.faces(feature="bore")

        base_ids = set(base_faces.ids())
        boss_ids = set(boss_faces.ids())
        bore_ids = set(bore_faces.ids())

        # Exact disjoint partitioning of all faces on the solid.
        assert base_ids and boss_ids and bore_ids
        assert base_ids.isdisjoint(boss_ids)
        assert base_ids.isdisjoint(bore_ids)
        assert boss_ids.isdisjoint(bore_ids)
        assert base_ids | boss_ids | bore_ids == set(variant.faces().ids())

        # Bore feature contains the exact cylindrical bore face (r=4).
        bore_cyl = bore_faces.cylindrical().single()
        assert bore_cyl.radius == pytest.approx(4.0, abs=1e-4)
        assert len(bore_faces) == 1

        # Boss feature contains the outer cylindrical boss (r=12) and its top annular plane.
        boss_cyl_face = boss_faces.cylindrical().single()
        assert boss_cyl_face.radius == pytest.approx(12.0, abs=1e-4)
        assert len(boss_faces.planar()) == 1

        # Base feature still owns all planar faces of the plate (6 outer + coplanar bottom patch).
        assert len(base_faces) >= 6
        assert len(base_faces.planar()) == len(base_faces)

    # Intersect also preserves self-vs-tool provenance distinctly.
    with feature("stock"):
        a = Part.box(20, 20, 20)
    b = Part.box(20, 20, 20).translate(10, 0, 0)
    with feature("trim"):
        inter = a.intersect(b)
    stock_ids = set(inter.faces(feature="stock").ids())
    trim_ids = set(inter.faces(feature="trim").ids())
    assert stock_ids and trim_ids
    assert stock_ids.isdisjoint(trim_ids)
    assert stock_ids | trim_ids == set(inter.faces().ids())


def test_explicit_part_tag_with_feature_and_immutability(ctx):
    with feature("base"):
        plate = Part.box(60, 40, 10)

    # Standalone solid tagged & named via fluent Part.with_feature() / Part.tag().
    boss = Part.cylinder(10, 16).translate(30, 20, 0).with_feature("boss").tag("mounting")
    part = plate.union(boss)

    with tag("mounting", "machined"):
        part = part.hole(6.0, plane=Plane.xy(16), center=(30, 20), feature="bore")

    mounting_faces = part.faces().tagged("mounting")
    assert len(mounting_faces) == 3  # boss side + boss top + bore wall
    assert set(mounting_faces.ids()) == set(
        part.faces(feature="boss").ids() + part.faces(feature="bore").ids()
    )
    assert set(part.faces().tagged("machined").ids()) == set(
        part.faces(feature="bore").ids()
    )

    # Edge tag selection: loose vs strict.
    mounting_edges_any = part.edges(tag="mounting")
    mounting_edges_strict = part.edges().tagged("mounting", strict=True)
    assert len(mounting_edges_any) > len(mounting_edges_strict) > 0
    # Base-to-boss junction edge has one base (untagged) face and one boss (mounting) face.
    junction_ids = set(part.edges().between_features("base", "boss").ids())
    assert junction_ids
    assert junction_ids.issubset(set(mounting_edges_any.ids()))
    assert junction_ids.isdisjoint(set(mounting_edges_strict.ids()))

    # Prototype immutability: branching overlays off the same Part must stay isolated.
    unit = Part.cylinder(3, 12)
    left_pin = unit.with_feature("left_pin").tag("left").translate(10, 10, 0)
    right_pin = unit.with_feature("right_pin").tag("right").translate(50, 10, 0)
    assert len(unit.faces(feature="left_pin")) == 0
    assert len(unit.faces(feature="right_pin")) == 0
    assert len(left_pin.faces(feature="left_pin")) == len(left_pin.faces())
    assert len(left_pin.faces(feature="right_pin")) == 0
    assert len(right_pin.faces(feature="right_pin")) == len(right_pin.faces())
    assert len(right_pin.faces(feature="left_pin")) == 0


def test_standard_holes_and_ribs_kwargs_and_context(ctx):
    with feature("base"):
        plate = Part.box(100, 60, 12)

    plate = plate.counterbore_hole(
        5.5,
        10.0,
        5.0,
        plane=Plane.xy(12),
        center=(20, 30),
        feature="cbore_bolt",
        tags=("fastener", "m5"),
    )
    plate = plate.countersink_hole(
        4.5,
        9.0,
        plane=Plane.xy(12),
        center=(50, 30),
        feature="csink_bolt",
        tags=("fastener",),
    )
    plate = plate.metric_clearance_hole(
        "M4",
        plane=Plane.xy(12),
        center=(75, 30),
        feature="clearance_m4",
        tags=("fastener",),
    )
    plate = plate.metric_tapped_hole(
        "M3",
        depth=8.0,
        plane=Plane.xy(12),
        center=(88, 30),
        feature="tapped_m3",
        tags=("fastener",),
    )
    rib_sketch = (
        Sketch(Plane.xz(30))
        .move_to(35, 12)
        .line_to(35, 22)
        .line_to(45, 12)
        .close()
    )
    plate = plate.rib(rib_sketch, 4.0, feature="stiffener", tags=("structural",))

    assert len(plate.faces(feature="cbore_bolt").cylindrical()) == 2
    assert len(plate.faces(feature="cbore_bolt").planar()) == 1  # counterbore seat
    assert len(plate.faces(feature="csink_bolt").of_type("cone")) == 1
    assert len(plate.faces(feature="clearance_m4").cylindrical()) == 1
    assert len(plate.faces(feature="tapped_m3").cylindrical()) == 1
    assert len(plate.faces(feature="tapped_m3").planar()) == 1  # blind hole bottom
    assert len(plate.faces(feature="stiffener")) >= 3
    assert len(plate.faces().tagged("fastener")) >= 7
    assert len(plate.faces().tagged("structural")) == len(
        plate.faces(feature="stiffener")
    )
    assert len(plate.edges().between_features("base", "stiffener")) >= 2


def test_edge_selection_between_features_and_fillet_attribution(ctx):
    with feature("base"):
        part = Part.box(80, 60, 10)
    with feature("boss", tags=("mounting",)):
        part = part.union(Part.cylinder(12, 20).translate(40, 30, 0))

    junction = part.edges().between_features("base", "boss")
    assert len(junction) == 1
    assert junction.single().geom_type == "circle"
    assert junction.single().radius == pytest.approx(12.0, abs=1e-4)

    with feature("boss_fillet", tags=("blend",)):
        filleted = part.fillet(junction, 2.0)

    assert filleted.validate().valid
    fillet_faces = filleted.faces(feature="boss_fillet")
    assert len(fillet_faces) >= 1
    assert all("blend" in ctx.face_provenance_info(filleted.shape_id)[f.id].tags for f in fillet_faces)
    assert set(fillet_faces.ids()) == set(filleted.faces().tagged("blend").ids())

    # Base and boss faces remain tagged and disjoint from the newly synthesized fillet face.
    base_ids = set(filleted.faces(feature="base").ids())
    boss_ids = set(filleted.faces(feature="boss").ids())
    fillet_ids = set(fillet_faces.ids())
    assert len(base_ids) >= 6
    assert len(boss_ids) == 2
    assert base_ids.isdisjoint(fillet_ids)
    assert boss_ids.isdisjoint(fillet_ids)


def test_survival_through_modifiers_and_heal(ctx):
    with feature("base"):
        part = Part.box(80, 60, 10)
    with feature("boss", tags=("mounting",)):
        part = part.union(Part.cylinder(14, 22).translate(40, 30, 0))
    with feature("bore", tags=("mounting", "machined")):
        part = part.hole(8.0, plane=Plane.xy(22), center=(40, 30))

    # Apply fillet, chamfer, hole, heal, transform, and mirror sequentially.
    with feature("boss_fillet"):
        part = part.fillet(part.edges().between_features("base", "boss"), 2.0)
    with feature("bore_chamfer"):
        part = part.chamfer(part.edges(feature="bore").top(), 0.5)
    with feature("aux_hole"):
        part = part.hole(4.0, plane=Plane.xy(10), center=(15, 15))

    part = part.heal(unify_same_domain=True)
    part = part.translate(10.0, -5.0, 2.0).rotate(Z, 30.0)
    part = part.mirror(Plane.yz(0.0))

    assert part.validate().valid

    bore_faces = part.faces(feature="bore")
    assert len(bore_faces) == 1
    assert bore_faces.single().geom_type == "cylinder"
    assert bore_faces.single().radius == pytest.approx(4.0, abs=1e-4)

    boss_faces = part.faces(feature="boss")
    assert len(boss_faces.cylindrical()) == 1
    assert boss_faces.cylindrical().single().radius == pytest.approx(14.0, abs=1e-4)

    boss_edges = part.edges(feature="boss")
    assert len(boss_edges) >= 2

    chamfer_faces = part.faces(feature="bore_chamfer")
    assert len(chamfer_faces) == 1
    assert chamfer_faces.single().geom_type == "cone"

    fillet_faces = part.faces(feature="boss_fillet")
    assert len(fillet_faces) >= 1

    aux_faces = part.faces(feature="aux_hole")
    assert len(aux_faces) == 1
    assert aux_faces.single().radius == pytest.approx(2.0, abs=1e-4)


def test_parameter_sweep_stability_with_feature_selectors(tmp_path):
    model_path = tmp_path / "flanged_housing.py"
    model_path.write_text(
        """\
import math
from cad.dsl import Param, Params, Part, Plane, Sketch, Z, expect_custom, feature

class PARAMS(Params):
    flange_width = Param(70.0, 60.0, 90.0, 5.0)
    boss_height = Param(18.0, 14.0, 26.0, 2.0)
    boss_offset_x = Param(0.0, -8.0, 8.0, 4.0)
    bore_diameter = Param(10.0, 8.0, 14.0, 2.0)
    rib_count = Param(2, 1, 3, 1)


def build(p: PARAMS) -> Part:
    flange_h = 8.0
    boss_r = 12.0
    cx = p.boss_offset_x

    with feature("base"):
        part = Part.box(
            p.flange_width, 50.0, flange_h, centered=(True, True, False)
        )

    with feature("boss", tags=("mounting",)):
        boss = Part.cylinder(boss_r, p.boss_height).translate(cx, 0.0, 0.0)
        part = part.union(boss)

    # Add radial ribs between flange and boss.
    for i in range(int(p.rib_count)):
        angle = i * (360.0 / int(p.rib_count))
        rad = math.radians(angle)
        nx, ny = math.cos(rad), math.sin(rad)
        plane = Plane.from_normal((cx, 0.0, 0.0), (ny, -nx, 0.0), (nx, ny, 0.0))
        rib_sk = (
            Sketch(plane)
            .move_to(boss_r - 2.0, flange_h - 1.0)
            .line_to(boss_r - 2.0, p.boss_height - 3.0)
            .line_to(boss_r + 8.0, flange_h - 1.0)
            .close()
        )
        part = part.rib(rib_sk, 3.0, feature="rib", tags=("structural",))

    with feature("bore", tags=("mounting", "machined")):
        part = part.hole(
            p.bore_diameter,
            plane=Plane.xy(p.boss_height),
            center=(cx, 0.0),
        )

    # Exclusively feature- and tag-based dress-up selectors.
    with feature("boss_fillet"):
        junction = part.edges().between_features("base", "boss")
        part = part.fillet(junction, 1.5)

    with feature("bore_chamfer"):
        bore_top = part.edges(feature="bore").top()
        part = part.chamfer(bore_top, 0.5)

    expect_custom(
        "boss_fillet_present",
        len(part.faces(feature="boss_fillet")) >= 1,
        "Boss fillet face created",
    )
    expect_custom(
        "bore_chamfer_present",
        len(part.faces(feature="bore_chamfer")) == 1,
        "Bore chamfer face created",
    )
    expect_custom(
        "mounting_faces_present",
        len(part.faces().tagged("mounting")) >= 3,
        "Mounting faces tagged",
    )
    return part.named("housing")
""",
        encoding="utf-8",
    )

    opts = BuildOptions(use_cache=False, render_views=False, timeout_s=30.0)
    nominal = build_model(model_path, opts)
    assert nominal.ok, nominal.errors
    sweep = run_sweep(model_path, opts)
    assert sweep.ran is True
    assert len(sweep.samples) >= 8
    assert sweep.passed is True, [
        (s.label, s.error) for s in sweep.samples if not s.ok
    ]
    assert all(s.ok and s.valid and (s.total_volume or 0) > 0 for s in sweep.samples)


def test_revision_stability_after_upstream_topology_changes(ctx):
    def build_model_variant(add_upstream_features: bool) -> Part:
        with feature("base"):
            part = Part.box(80, 60, 12)
        if add_upstream_features:
            # Insert a step and two extra pockets before the bore, completely
            # changing face/edge counts and entity ID numbering.
            with feature("upstream_step"):
                part = part.union(Part.box(25, 60, 6).translate(0, 0, 12))
            with feature("pocket_1"):
                part = part.cut(Part.box(12, 12, 6).translate(30, 10, 6))
            with feature("pocket_2"):
                part = part.cut(Part.box(12, 12, 6).translate(30, 38, 6))
        with feature("bore"):
            part = part.hole(10.0, plane=Plane.xy(12), center=(60, 30))
        with feature("bore_chamfer"):
            part = part.chamfer(part.edges(feature="bore").top(), 0.75)
        return part

    v1 = build_model_variant(add_upstream_features=False)
    v2 = build_model_variant(add_upstream_features=True)

    assert v1.validate().valid and v2.validate().valid
    assert len(v2.faces()) > len(v1.faces()) + 8
    assert len(v2.edges()) > len(v1.edges()) + 20

    # Both versions chamfered ONLY the exact bore top edge at (60, 30, ~11.625).
    c1 = v1.faces(feature="bore_chamfer").single()
    c2 = v2.faces(feature="bore_chamfer").single()
    assert c1.geom_type == "cone" and c2.geom_type == "cone"
    assert c1.centroid == pytest.approx(c2.centroid, abs=1e-4)
    assert c1.area_or_length == pytest.approx(c2.area_or_length, rel=1e-4)
    # Upstream pockets and step remain completely untouched by the bore chamfer.
    assert len(v2.faces(feature="pocket_1")) == 5
    assert len(v2.faces(feature="pocket_2")) == 5
    assert len(v2.faces(feature="upstream_step")) >= 4


def test_pick_map_and_inspect_entities_surface_features_and_tags(tmp_path):
    model_path = tmp_path / "tagged_part.py"
    model_path.write_text(
        """\
from cad.dsl import Part, Plane, feature

def build():
    with feature("base", tags=("body",)):
        plate = Part.box(60, 40, 10)
    with feature("boss", tags=("mounting",)):
        plate = plate.union(Part.cylinder(10, 18).translate(30, 20, 0))
    with feature("bore", tags=("mounting", "machined")):
        plate = plate.hole(6.0, plane=Plane.xy(18), center=(30, 20))
    return plate.named("bracket")
""",
        encoding="utf-8",
    )

    opts = BuildOptions(use_cache=False, render_views=False, timeout_s=30.0)
    report = build_model(model_path, opts)
    assert report.ok, report.errors

    pick_map = PickMap.model_validate_json(
        Path(report.artifacts["pick_map"]).read_bytes()
    )
    assert len(pick_map.bodies) == 1
    body = pick_map.bodies[0]

    # Faces carry backward-compatible provenance string AND structured features/tags.
    bore_faces = [f for f in body.faces if "bore" in f.features]
    boss_faces = [f for f in body.faces if "boss" in f.features]
    base_faces = [f for f in body.faces if "base" in f.features]
    assert len(bore_faces) == 1
    assert bore_faces[0].geom_type == "cylinder"
    assert bore_faces[0].tags == ["mounting", "machined"]
    assert bore_faces[0].provenance is not None and "(bore)" in bore_faces[0].provenance
    assert len(boss_faces) == 2
    assert all("mounting" in f.tags for f in boss_faces)
    assert len(base_faces) >= 6
    assert all("body" in f.tags for f in base_faces)

    # Edges also carry derived features and tags (junction edge carries both base & boss).
    junction_edges = [
        e for e in body.edges if "base" in e.features and "boss" in e.features
    ]
    assert len(junction_edges) == 1
    assert junction_edges[0].geom_type == "circle"
    assert "body" in junction_edges[0].tags and "mounting" in junction_edges[0].tags

    # inspect_model_entities parity for both faces and edges.
    inspected_faces = inspect_model_entities(model_path, "bracket", "face", opts)
    inspected_edges = inspect_model_entities(model_path, "bracket", "edge", opts)
    for pm_f, ins_f in zip(body.faces, inspected_faces, strict=True):
        assert pm_f.id == ins_f["id"]
        assert pm_f.provenance == ins_f["provenance"]
        assert pm_f.features == ins_f["features"]
        assert pm_f.tags == ins_f["tags"]
    for pm_e, ins_e in zip(body.edges, inspected_edges, strict=True):
        assert pm_e.id == ins_e["id"]
        assert pm_e.provenance == ins_e["provenance"]
        assert pm_e.features == ins_e["features"]
        assert pm_e.tags == ins_e["tags"]

    from fastapi.testclient import TestClient

    from cad.server import create_app

    with TestClient(create_app(model_path, kernel="occt", enable_watcher=False)) as client:
        for entity in (bore_faces[0], junction_edges[0]):
            payload = entity.model_dump(exclude={"id", "signature", "bbox"})
            payload.update(body=body.name, entity_id=entity.id, face_signature=entity.signature)
            for legacy in (False, True):
                if legacy:
                    del payload["features"], payload["tags"]
                response = client.post("/api/selection", json=payload)
                assert response.status_code == 200
                restored = SelectionContext.model_validate(response.json()["selection"])
                assert restored.kind == entity.kind
                assert restored.features == ([] if legacy else entity.features)
                assert restored.tags == ([] if legacy else entity.tags)


def test_manifold_kernel_zero_regression():
    kernel = ManifoldKernel()
    try:
        with build_context(kernel) as ctx:
            with feature("base", tags=("structural",)):
                stock = Part.box(20, 20, 10)
            assert len(stock.faces(feature="base")) == 6
            assert len(stock.faces().tagged("structural")) == 6
            assert len(stock.edges(feature="base")) == 12
            assert len(stock.edges().tagged("structural")) == 12

            tagged = stock.tag("painted").with_feature("chassis")
            assert len(tagged.faces(feature="chassis")) == 6
            assert len(tagged.faces().tagged("painted")) == 6

            moved = tagged.translate(20, 0, 0).rotate(Z, 30)
            assert len(moved.faces(tag="painted")) == 6
            assert len(moved.edges(feature="chassis")) == 12
            cutter = Part.cylinder(3, 20).tag("tool").translate(10, 10, -5)
            with feature("bore", tags=("machined",)):
                drilled = stock.cut(cutter)

            bore = drilled.faces().cylindrical().single()
            outer = {f.id for f in drilled.faces() if f.id != bore.id}
            assert len(outer) == 6
            assert {f.id for f in drilled.faces(feature="base")} == outer
            assert {f.id for f in drilled.faces(tag="structural")} == outer
            rims = {e.id for e in drilled.edges() if e.bbox.min_pt[0] > 6 and e.bbox.max_pt[0] < 14}
            assert len(rims) == 2 and len(drilled.edges()) == 14
            for key in ({"feature": "bore"}, {"tag": "machined"}, {"tag": "tool"}):
                assert drilled.faces(**key).single().id == bore.id
                assert {e.id for e in drilled.edges(**key)} == rims
            assert len(ctx.face_provenance_info(drilled.shape_id)) == len(
                drilled.faces()
            )
    finally:
        kernel.close()


def test_manifold_shallow_cut_keeps_tool_identity():
    with closing(ManifoldKernel()) as kernel, build_context(kernel):
        stock = Part.box(20, 20, 10).with_feature("stock")
        tool = Part.cone(2, 14, 2).translate(10, 10, 9).tag("tool")
        with feature("seat"):
            result = stock.cut(tool)

        recess = result.faces(feature="seat").single()
        assert result.faces(tag="tool").ids() == [recess.id]
        assert recess.bbox.min_pt == pytest.approx((2, 2, 9))
        assert recess.bbox.max_pt == pytest.approx((18, 18, 10))

        stock_faces = result.faces(feature="stock")
        assert set(stock_faces.ids()) == set(result.faces().ids()) - {recess.id}
        top = stock_faces.top().single()
        assert top.geom_type == "plane"
        assert top.bbox.min_pt == pytest.approx((0, 0, 10))
        assert top.bbox.max_pt == pytest.approx((20, 20, 10))

        rim = result.edges().between_features("stock", "seat").single()
        assert result.edges(feature="seat").ids() == [rim.id]
        assert result.edges(tag="tool").ids() == [rim.id]
        assert rim.bbox.min_pt == pytest.approx((2, 2, 10))
        assert rim.bbox.max_pt == pytest.approx((18, 18, 10))

        solids = result.solids()
        assert solids.from_feature("stock").ids() == [solids.single().id]
        assert not solids.from_feature("stock", strict=True)


def test_manifold_fillet_keeps_generated_identity():
    with closing(ManifoldKernel()) as kernel, build_context(kernel):
        stock = Part.box(20, 20, 20).with_feature("stock")
        with feature("round"):
            result = stock.fillet(stock.edges().top(), 2)

        blends = result.faces(feature="round")
        assert blends
        assert all(face.bbox.min_pt[2] >= 18 for face in blends)
        rounds = result.edges(feature="round")
        assert rounds
        assert all(edge.bbox.min_pt[2] >= 18 for edge in rounds)
        assert len(result.faces(feature="stock").planar()) == 6


def test_provenance_recording_stays_lazy_without_entity_calls(monkeypatch):
    kernel = OcctKernel()
    try:
        entities_spy = Mock(wraps=kernel.entities)
        monkeypatch.setattr(kernel, "entities", entities_spy)

        with build_context(kernel):
            with feature("base", tags=("body",)):
                plate = Part.box(60, 40, 10)
            with feature("boss", tags=("mounting",)):
                boss = Part.cylinder(10, 18).translate(30, 20, 0).tag("pad")
                part = plate.union(boss)
            with feature("bore", tags=("machined",)):
                cutter = Part.cylinder(4, 30).translate(30, 20, -5)
                part = part.cut(cutter)
            part = part.heal().translate(5, 0, 0).mirror(Plane.yz(0))

            # Zero kernel.entities() calls during modeling operations!
            assert entities_spy.call_count == 0

            # Only when a selector actually queries entities does resolution happen.
            assert len(part.faces(feature="bore")) == 1
            assert entities_spy.call_count == 1
    finally:
        kernel.close()


def test_modifiers_imprint_split_defeature_shell_draft_and_step_import(ctx, tmp_path):
    with feature("stock", tags=("raw",)):
        box = Part.box(40, 30, 20)

    # Imprint preserves parent feature on both split halves of the imprinted face.
    imprinted = box.imprint(Sketch(Plane.xy(22)).circle(4.0, (20.0, 15.0)))
    assert len(imprinted.faces(feature="stock")) == len(imprinted.faces())

    # Split by plane keeps parent feature on outer faces and tags cut cap with active feature.
    with feature("cut_plane", tags=("section",)):
        halves = box.split(Plane.yz(20.0))
    assert len(halves) == 2
    for half in halves:
        assert len(half.faces(feature="stock")) == 5
        assert len(half.faces(feature="cut_plane")) == 1
        assert len(half.faces().tagged("section")) == 1

    # Defeature removes a bore while preserving parent feature on remaining faces.
    bored = box.hole(6.0, plane=Plane.xy(20), center=(20, 15), feature="bore")
    restored = bored.defeature(bored.faces(feature="bore"))
    assert len(restored.faces(feature="stock")) == 6
    assert len(restored.faces(feature="bore")) == 0

    # Shell and draft preserve parent feature on single-parent faces.
    shelled = box.shell(box.faces().top(), 2.0)
    assert len(shelled.faces(feature="stock")) >= 5

    drafted = box.draft(box.faces().right(), Z, 3.0, Plane.xy())
    assert len(drafted.faces(feature="stock")) == 6

    # STEP import tags imported faces with active feature & tags.
    step_path = tmp_path / "part.step"
    box.named("box").export_step(step_path)
    with feature("imported_body", tags=("external",)):
        imported = Part.import_step(str(step_path))
    imp_part = next(iter(imported.values()))
    assert len(imp_part.faces(feature="imported_body")) == len(imp_part.faces())
    assert len(imp_part.faces().tagged("external")) == len(imp_part.faces())


def test_nested_context_restoration_and_strict_edge_selection(ctx):
    with (
        pytest.raises(RuntimeError),
        feature("outer", tags=("t_outer",)),
        feature("inner", tags=("t_inner",)),
        tag("t_leaf"),
    ):
        p = Part.box(10, 10, 10)
        ep = next(iter(ctx.face_provenance_info(p.shape_id).values()))
        assert ep.features == ("outer", "inner")
        assert ep.tags == ("t_outer", "t_inner", "t_leaf")
        raise RuntimeError("boom")
    assert not ctx.feature_stack
    assert not ctx.tag_stack

    # Test strict=True vs strict=False on .from_feature() for edges.
    with feature("base"):
        plate = Part.box(40, 40, 8)
    with feature("boss"):
        part = plate.union(Part.cylinder(8, 16).translate(20, 20, 0))
    boss_any = part.edges().from_feature("boss", strict=False)
    boss_strict = part.edges().from_feature("boss", strict=True)
    junction = part.edges().between_features("base", "boss")
    assert set(junction.ids()).issubset(set(boss_any.ids()))
    assert set(junction.ids()).isdisjoint(set(boss_strict.ids()))
    assert len(boss_strict) >= 1

    edge_info = ctx.edge_provenance_info(part.shape_id)
    j_id = junction.single().id
    assert "base" in edge_info[j_id].features and "boss" in edge_info[j_id].features


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("source", ["thicken", "sew", "bare"])
def test_independent_surface_branches(ctx, reverse, source):
    if source == "thicken":
        original = Surface.planar(Sketch().rect(10, 10)).thicken(1)
    elif source == "sew":
        original = Surface.sew_to_solid([
            Surface.planar(Sketch(plane(d)).polygon([(0, 0), (10, 0), (10, 10), (0, 10)]))
            for plane in (Plane.xy, Plane.xz, Plane.yz) for d in (0, 10)
        ])
    else:
        original = Part(ctx.kernel.make_box(10, 10, 10, Plane.xy()))
    a, b = original.tag("a"), original.tag("b")
    tool = Part.cylinder(1, 20).translate(2, 2, -5)
    cases = [(original, None), (a, "a"), (b, "b"), (a.cut(tool), "a"), (b.cut(tool), "b")]
    for part, expected in cases[::-1] if reverse else cases:
        for label in ("a", "b"):
            assert len(part.faces(tag=label)) == (6 if label == expected else 0)


@pytest.mark.parametrize("backend", [OcctKernel, ManifoldKernel])
def test_solid_identity_is_local(backend):
    kernel = backend()
    try:
        with build_context(kernel):
            part = Part.box(1, 1, 1)
            left = part.with_feature("a").tag("red")
            right = part.translate(3, 0, 0).with_feature("b").tag("blue")
            solids = left.union(right).solids()
            assert len(solids) == 2
            for strict in (False, True):
                for name, color, x in (("a", "red", 0.5), ("b", "blue", 3.5)):
                    hit = solids.from_feature(name, strict=strict).single()
                    assert hit.centroid[0] == pytest.approx(x)
                    assert solids.tagged(color, strict=strict).single().id == hit.id
    finally:
        kernel.close()


def test_sheet_filters_retain_binding(ctx):
    with feature("blank", tags=("sheet",)):
        sheet = Surface.planar(Sketch().rect(10, 10))
    moved = sheet.rotate(Z, 40).translate(20, 0, 0)
    assert len(moved.faces().from_feature("blank").tagged("sheet")) == 1
    assert len(moved.edges().tagged("sheet").from_feature("blank")) == 4
