import inspect
from dataclasses import replace
from math import pi

import pytest

from cad.dsl import (
    Assembly,
    BBox,
    Param,
    Params,
    Part,
    Plane,
    Sketch,
    X,
    Z,
    build_context,
    current_context,
    expect_bbox,
    expect_clearance,
    expect_custom,
    expect_no_interference,
    expect_volume,
    feature,
)
from cad.kernel.occt import OcctKernel


@pytest.fixture
def ctx():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as context:
            yield context
    finally:
        kernel.close()


def test_params():
    class Plate(Params):
        width = Param(60.0, 30.0, 120.0, 1.0, description="Plate width")
        teeth = Param(20, 12, 60, 1, "count")
        visible = Param(True)
        label = Param("plate")

    assert Plate.from_overrides({"width": 40}).to_dict() == {
        "width": 40.0,
        "teeth": 20,
        "visible": True,
        "label": "plate",
    }
    for invalid in (
        {"width": 29},
        {"teeth": 61},
        {"teeth": True},
        {"visible": 0},
        {"label": 1},
        {"width": float("nan")},
        {"unknown": 1},
    ):
        with pytest.raises(ValueError):
            Plate.from_overrides(invalid)
    schema = Plate.to_json_schema()
    assert schema["$schema"].endswith("draft-07/schema#")
    assert schema["properties"]["width"] == {
        "type": "number",
        "minimum": 30,
        "maximum": 120,
        "multipleOf": 1,
        "description": "Plate width",
        "x-unit": "mm",
        "default": 60,
    }
    assert schema["properties"]["teeth"]["type"] == "integer"
    samples = Plate.sweep_samples()
    assert samples == Plate.sweep_samples()
    assert [(s["width"], s["teeth"]) for _, s in samples] == [
        (30, 12),
        (120, 60),
        (30, 20),
        (120, 20),
        (60, 12),
        (60, 60),
    ]
    many = type("Many", (Params,), {f"p{i}": Param(2, 1, 3) for i in range(10)})
    assert len(many.sweep_samples()) == 10


def test_bracket(ctx):
    base = Sketch().rect(40, 24).extrude(4)
    upright = Part.box(4, 24, 16).translate(-20, -12, 4)
    hole = Part.cylinder(3, 6).translate(8, 0, -1)
    bracket = (base | upright) - hole
    assert bracket.validate().valid
    assert bracket.mass_properties().volume == pytest.approx(
        40 * 24 * 4 + 4 * 24 * 16 - 36 * pi
    )
    assert bracket.faces().cylindrical().radius(3).single().centroid == pytest.approx(
        (8, 0, 2)
    )
    assert len(bracket.edges().circular()) == 2
    assert bracket.solids().single().geom_type == "solid"


def test_modifiers_and_selectors(ctx):
    block = Part.box(30, 20, 10)
    vertical = block.edges().parallel_to(Z)
    assert len(vertical) == 4
    assert vertical.length_gt(9).length_lt(11).ids() == vertical.ids()
    rounded = block.fillet(vertical, 2)
    assert len(rounded.faces().cylindrical()) == 4
    beveled = rounded.chamfer(rounded.edges().top(), 0.5)
    assert beveled.validate().valid
    assert beveled.mass_properties().volume < rounded.mass_properties().volume < 6000
    shell = block.shell(block.faces().top(), 1)
    assert shell.validate().valid
    assert shell.mass_properties().volume == pytest.approx(6000 - 28 * 18 * 9)
    faces = block.faces().planar()
    assert faces.normal_to(Z).ids() == faces.top().ids()
    assert faces.bottom().ids() == faces.near((15, 10, 0), 1).ids()
    assert faces.smallest().right().ids() == faces.normal_to(X).ids()
    assert faces.largest().area_gt(500).ids() == faces.parallel_to(Z).ids()
    assert faces.in_bbox(BBox((-1, -1, -1), (1, 21, 11))).ids() == faces.left().ids()
    with pytest.raises(ValueError):
        faces.single()


def test_profiles(ctx):
    plate = Sketch().rect(50, 30).circle_hole(2).rect_hole(4, 5, (10, 0)).extrude(5)
    assert plate.mass_properties().volume == pytest.approx((1500 - 4 * pi - 20) * 5)
    slot = Sketch().slot(20, 4, angle_deg=45).extrude(2)
    assert slot.mass_properties().volume == pytest.approx(2 * (16 * 4 + 4 * pi))
    ring = Sketch(Plane.xz()).rect(2, 4, (5, 0)).revolve((0, 0, 0), Z, 180)
    assert ring.mass_properties().volume == pytest.approx(40 * pi)
    loft = Part.loft([Sketch().circle(5), Sketch(Plane.xy(10)).circle(2)], ruled=True)
    assert loft.validate().valid
    assert loft.mass_properties().volume == pytest.approx(130 * pi)
    sweep = Part.sweep(
        Sketch().circle(2), Sketch(Plane.xz()).move_to(0, 0).line_to(0, 12)
    )
    assert sweep.validate().valid
    assert sweep.mass_properties().volume == pytest.approx(48 * pi)


def test_patterns(ctx):
    flange = Part.cylinder(30, 6, centered_z=True)
    bolts = Part.cylinder(2, 8, centered_z=True).translate(20, 0, 0).pattern_circular(6)
    drilled = flange.cut(*bolts)
    assert drilled.validate().valid
    assert len(drilled.faces().cylindrical().radius(2)) == 6
    assert drilled.mass_properties().volume == pytest.approx((900 - 24) * pi * 6)
    row = Part.box(2, 4, 6, Plane.xz(), (True, True, True)).pattern_linear(
        3, (10, 0, 0)
    )
    assert row[-1].bbox().center == pytest.approx((20, 0, 0))


def test_assembly(ctx, tmp_path):
    block = Part.box(10, 5, 3).named("block", (1, 0, 0))
    assembly = (
        Assembly().add("base", block).add_instance("far", block, (18, 0, 0), (Z, 90))
    )
    assert assembly.bodies()["far"][1] == (1, 0, 0)
    assert assembly.check_clearance("base", "far").distance == pytest.approx(3)
    assert not assembly.check_interferences()
    assert len(assembly.check_interferences(4)) == 1
    path = str(tmp_path / "example.step")
    assembly.export_step(path)
    parts = Part.import_step(path)
    assert len(parts) == 2
    assert sorted(p.bbox().center[0] for p in parts.values()) == pytest.approx(
        [5, 15.5]
    )
    assembly.add_instance("overlap", block, (9, 0, 0))
    overlaps = {
        (i.part_a, i.part_b): i.overlap_volume for i in assembly.check_interferences()
    }
    assert overlaps == pytest.approx({("base", "overlap"): 15, ("far", "overlap"): 75})


def test_provenance(ctx):
    with feature("flange"):
        line = inspect.currentframe().f_lineno + 1
        part = Sketch().rect(40, 20).extrude(5)
    label = f"test_dsl.py:{line} (flange)"
    assert ctx.face_provenance(part.shape_id) == dict.fromkeys(
        part.faces().ids(), label
    )
    moved = part.translate(4, 0, 0)
    assert set(ctx.face_provenance(moved.shape_id).values()) == {label}
    with feature("round"):
        blend_line = inspect.currentframe().f_lineno + 1
        rounded = moved.fillet(moved.edges().parallel_to(Z), 1)
    labels = ctx.face_provenance(rounded.shape_id)
    assert labels[rounded.faces().top().single().id] == label
    for face in rounded.faces().cylindrical():
        assert labels[face.id] == f"test_dsl.py:{blend_line} (round)"


def test_signature_fallback(ctx, monkeypatch):
    caps = replace(ctx.kernel.capabilities(), op_history=False)
    monkeypatch.setattr(ctx.kernel, "capabilities", lambda: caps)
    monkeypatch.setattr(
        ctx.kernel, "last_face_history", lambda: pytest.fail("History disabled")
    )
    with feature("stock"):
        stock = Part.box(10, 10, 10)
    tool = Part.cylinder(1, 20).translate(5, 5, -5)
    with feature("bore"):
        bored = stock.cut(tool)
    labels = ctx.face_provenance(bored.shape_id)
    assert labels[bored.faces().left().single().id].endswith("(stock)")
    assert labels[bored.faces().cylindrical().single().id].endswith("(bore)")


def test_expectations(ctx):
    part = Part.box(10, 5, 2)
    assembly = Assembly().add("a", part).add_instance("b", part, (12, 0, 0))
    expect_volume(part, 100, name="capacity")
    expect_volume(part, 80)
    expect_bbox(part, (10, 5, 2))
    expect_bbox(part, (10, 5, 4))
    expect_clearance("a", "b", 1)
    expect_clearance(part, "b", 3)
    expect_no_interference(assembly)
    assembly.add_instance("c", part, (1, 0, 0))
    expect_no_interference(assembly)
    expect_custom("test", False, "reason", 3, 4)
    assert [e.passed for e in ctx.expectations] == [True, False] * 4 + [False]
    assert ctx.expectations[0].name == "capacity"
    assert ctx.expectations[1].actual == pytest.approx(100)
    assert ctx.expectations[-1].message == "reason"


def test_context_restoration(ctx):
    with (
        pytest.raises(ValueError),
        build_context(ctx.kernel, "model.py") as inner,
        feature("nested"),
    ):
        assert current_context() is inner
        part = Part.sphere(2)
        assert inner.face_provenance(part.shape_id)[
            part.faces().single().id
        ].startswith("model.py:")
        raise ValueError
    assert not inner.feature_stack
    assert current_context() is ctx


def test_model_source_through_helper(ctx):
    def make_part():
        return Part.box(1, 2, 3)

    with build_context(ctx.kernel, "model.py") as model:
        script = compile("\n\nmake_part()", "model.py", "eval")
        part = eval(script, {"make_part": make_part})
        assert set(model.face_provenance(part.shape_id).values()) == {"model.py:3"}
