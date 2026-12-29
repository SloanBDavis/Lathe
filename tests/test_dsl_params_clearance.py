import pytest

from cad.dsl import Assembly, Param, Params, Part, build_context, expect_min_clearance
from cad.kernel.occt import OcctKernel
from cad.runtime.sandbox import BuildOptions, build_model


def test_choice_schema_overrides_and_sweep():
    class Hand(Params):
        width = Param(2, min=1, max=3)
        pose = Param("neutral", choices=["neutral", "fist", "pinch"])
        size = Param(1, choices=[1, 3, 3])

    assert Hand.pose.choices == ("neutral", "fist", "pinch")
    assert Hand.from_overrides({"pose": "pinch"}).pose == "pinch"
    with pytest.raises(ValueError, match="pose must be one of .*got 'open'"):
        Hand(pose="open")
    with pytest.raises(ValueError):
        Hand(size=True)
    assert Hand.to_json_schema()["properties"]["pose"]["enum"] == [
        "neutral",
        "fist",
        "pinch",
    ]
    defaults = Hand().to_dict()
    choices = [
        ("pose_fist", defaults | {"pose": "fist"}),
        ("pose_pinch", defaults | {"pose": "pinch"}),
        ("size_3", defaults | {"size": 3}),
    ]
    assert Hand.sweep_samples(max_samples=1) == choices
    assert Hand.sweep_samples() == choices + [
        ("all_min", defaults | {"width": 1}),
        ("all_max", defaults | {"width": 3}),
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"default": "a", "choices": []},
        {"default": "a", "choices": ["b"]},
        {"default": "a", "choices": ["a", 1]},
        {"default": "a", "choices": ["a"], "min": 1},
        {"default": 1, "choices": [True]},
    ],
)
def test_invalid_choices(kwargs):
    with pytest.raises(ValueError):
        Param(**kwargs)


@pytest.fixture
def ctx():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as context:
            yield context
    finally:
        kernel.close()


@pytest.mark.parametrize(
    "gap, minimum, diagnostic",
    [
        (0.5, 0.25, None),
        (0.0999995, 0.1, None),
        (0.05, 0.1, "gap=0.0500 mm (< 0.1 mm)"),
        (0, 0.1, "TOUCHING gap=0 mm (< 0.1 mm)"),
        (-0.5, 0.1, "COLLISION overlap=0.5 mm³"),
    ],
)
def test_clearance(ctx, gap, minimum, diagnostic):
    box = Part.box(1, 1, 1)
    asm = Assembly().add("a", box).add_instance("b", box, (1 + gap, 0, 0))
    violations = expect_min_clearance(asm, minimum)
    (record,) = ctx.expectations
    assert record.passed == (diagnostic is None)
    assert record.expected == minimum
    if diagnostic:
        assert len(violations) == 1
        assert record.message == f"a/b: {diagnostic}"
    else:
        assert violations == []


def test_clearance_exclusions(ctx):
    class LinkedAssembly(Assembly):
        def adjacent_pairs(self):
            return [("d", "c")]

    asm = LinkedAssembly()
    box = Part.box(1, 1, 1)
    for i, name in enumerate(["b", "a", "axle_1", "drum_2", "c", "d"]):
        asm.add_instance(name, box, (i + i // 2, 0, 0))
    exclusions = {
        "exclude_pairs": [("a", "b")],
        "exclude_prefixes": [("drum_", "axle_")],
    }
    (pair,) = expect_min_clearance(asm, 0.1, **exclusions)
    assert (pair.part_a, pair.part_b) == ("c", "d")
    assert not expect_min_clearance(asm, 0.1, exclude_adjacent=True, **exclusions)
    with pytest.raises(ValueError, match="positive"):
        expect_min_clearance(asm, 0)


def test_report_clearance_details(tmp_path):
    path = tmp_path / "model.py"
    path.write_text("""
from cad.dsl import Assembly, Part, expect_min_clearance
box = Part.box(1, 1, 1)
RESULT = Assembly().add("a", box).add_instance("b", box, (1.05, 0, 0))
expect_min_clearance(RESULT, 0.1, name="fit")
""")
    report = build_model(path, BuildOptions(render_views=False))
    assert not report.ok
    assert report.interferences == []
    (pair,) = report.clearances
    assert (pair.part_a, pair.part_b) == ("a", "b")
    assert pair.min_distance == pytest.approx(0.05)
    assert report.assertions[0].name == "fit"
    assert len(report.model_dump()["clearances"]) == 1


@pytest.mark.parametrize("module_read", ["", "PARAMS.from_overrides({})"])
def test_sweep_checks_displaced_default_once(tmp_path, module_read):
    path = tmp_path / "model.py"
    path.write_text(f"""
from cad.dsl import Param, Params, Part, expect_custom

class PARAMS(Params):
    pose = Param("bad", choices=["bad", "good"])

{module_read}

def build(params):
    expect_custom("pose", params.pose == "good")
    return Part.box(1, 1, 1)
""")
    report = build_model(
        path,
        BuildOptions(
            params_override={"pose": "good"}, run_sweep=True, render_views=False
        ),
    )
    assert report.params_values == {"pose": "good"}
    assert report.assertions[0].passed
    assert not report.ok and not report.sweep.passed
    (sample,) = report.sweep.samples
    assert sample.params == {"pose": "bad"}
    assert not sample.ok and sample.valid
    assert report.errors[0].code == "SWEEP_FAILED"


def test_sweep_numeric_override_is_build_local(ctx):
    class Plate(Params):
        width = Param(2, min=1, max=3)

    with build_context(ctx.kernel):
        Plate.from_overrides({"width": 1})
        assert Plate.sweep_samples() == [
            ("default", {"width": 2}),
            ("all_max", {"width": 3}),
        ]
    assert Plate.sweep_samples() == [
        ("all_min", {"width": 1}),
        ("all_max", {"width": 3}),
    ]
