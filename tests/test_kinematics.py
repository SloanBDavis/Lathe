from functools import reduce

import pytest

from cad.dsl import (
    Assembly,
    Joint,
    Part,
    build_context,
    expect_poses_valid,
    mat4_apply_point,
    mat4_identity,
    mat4_multiply,
    mat4_rotate_axis_deg,
    mat4_translate,
)
from cad.dsl.kinematics import solve_forward_kinematics
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel


@pytest.fixture
def ctx():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as context:
            yield context
    finally:
        kernel.close()


@pytest.fixture
def cube(ctx):
    return Part.box(1, 1, 1, centered=(True, True, True))


def center(model, key):
    return model.nodes[key].placed.bbox().center


@pytest.mark.parametrize(
    "kind,value,link,pin,drum",
    [
        ("fixed", 42, (12, 0, 0), (12, 1, 0), (12, 1, 1)),
        ("revolute", 90, (10, 2, 0), (9, 2, 0), (9, 2, 1)),
        ("prismatic", 3, (12, 0, 3), (12, 1, 3), (12, 1, 4)),
        ("cylindrical", (90, 3), (10, 2, 3), (9, 2, 3), (9, 2, 4)),
        ("ball", (90, 90, 0), (10, 2, 0), (10, 2, 1), (11, 2, 1)),
    ],
)
def test_joint_and_nested_hardware(cube, kind, value, link, pin, drum):
    model = (
        Assembly().add_instance("base", cube, (9, 0, 0)).add("link", cube, group="arm")
    )
    model.add_instance("pin", cube, (0, 1, 0), parent="link")
    builder = getattr(model, f"add_{kind}_joint")
    assert (
        builder(
            "joint",
            "base",
            "link",
            origin=(1, 0, 0),
            axis=(0, 0, 2),
            default=value,
            child_offset=mat4_translate(2, 0, 0),
        )
        is model
    )
    model.add_instance("drum", cube, (0, 0, 1), parent="pin", allow_multi_solid=True)
    for result in (model, model.solve_pose()):
        assert center(result, "link") == pytest.approx(link, abs=1e-6)
        assert center(result, "pin") == pytest.approx(pin, abs=1e-6)
        assert center(result, "drum") == pytest.approx(drum, abs=1e-6)
        assert result.nodes["drum"].group == "arm"
        assert result.nodes["drum"].placed.allow_multi_solid


@pytest.fixture
def finger(cube):
    model = Assembly("finger")
    for name in ("base", "carrier", "proximal", "distal"):
        model.add(name, cube)
    model.add_instance("drum", cube, (1, 0, 0), parent="proximal")
    model.add_instance("pad", cube, (0, 1, 4), parent="distal")
    model.add_revolute_joint(
        "tip", "proximal", "distal", axis=(1, 0, 0), origin=(0, 0, 8)
    )
    model.add_revolute_joint(
        "flex", "carrier", "proximal", axis=(1, 0, 0), origin=(0, 0, 2)
    )
    model.add_revolute_joint(
        "splay", "base", "carrier", axis=(0, 1, 0), limits=(-30, 30)
    )
    return model.define_pose("curl", {"splay": 20, "flex": 35, "tip": 50})


def test_finger(finger):
    bent = finger.solve_pose("curl", overrides={"tip": 60})
    carrier = mat4_rotate_axis_deg((0, 1, 0), 20)
    proximal = reduce(
        mat4_multiply,
        [carrier, mat4_translate(0, 0, 2), mat4_rotate_axis_deg((1, 0, 0), 35)],
    )
    distal = reduce(
        mat4_multiply,
        [proximal, mat4_translate(0, 0, 8), mat4_rotate_axis_deg((1, 0, 0), 60)],
    )
    for key, matrix, point in [
        ("proximal", proximal, (0, 0, 0)),
        ("distal", distal, (0, 0, 0)),
        ("drum", proximal, (1, 0, 0)),
        ("pad", distal, (0, 1, 4)),
    ]:
        assert center(bent, key) == pytest.approx(
            mat4_apply_point(matrix, point), abs=1e-6
        )
    assert center(finger, "pad") == pytest.approx((0, 1, 14), abs=1e-6)
    assert bent.poses == finger.poses and bent.joints == finger.joints
    assert bent.nodes["pad"].part is finger.nodes["pad"].part


def test_subassemblies(finger, cube):
    hand = Assembly().add_subassembly("index", finger)
    hand.add_subassembly("middle", finger, mat4_translate(20, 0, 0))
    assert hand.poses["index/curl"] == {
        "index/splay": 20,
        "index/flex": 35,
        "index/tip": 50,
    }
    assert hand.joints["middle/flex"].parent == "middle/carrier"
    assert hand.joints["middle/flex"].child == "middle/proximal"
    assert hand.nodes["index/pad"].parent == "index/distal"
    assert all(n.group == key.split("/")[0] for key, n in hand.nodes.items())
    arm = Assembly().add("root", cube).add("wrist", cube)
    arm.add_subassembly("hand", hand, parent="wrist")
    arm.add_prismatic_joint("slide", "root", "wrist", axis=(1, 0, 0))
    bent = arm.solve_pose("hand/middle/curl", overrides={"slide": 3})
    x, y, z = center(finger.solve_pose("curl"), "pad")
    assert center(bent, "hand/middle/pad") == pytest.approx((23 + x, y, z), abs=1e-6)
    assert center(bent, "hand/index/pad") == pytest.approx((3, 1, 14), abs=1e-6)
    assert bent.nodes["hand/index/pad"].group == "index"


def test_invalid_graph_and_pose(finger):
    with pytest.raises(ValueError, match="splay.*31.*-30.*30"):
        finger.define_pose("bad", {"splay": 31})
    with pytest.raises(ValueError, match="Unknown pose"):
        finger.solve_pose("bad")
    with pytest.raises(ValueError, match="Unknown joint"):
        finger.solve_pose({"bend": 2})
    with pytest.raises(ValueError, match="already driven"):
        finger.add_fixed_joint("duplicate", "base", "distal")
    with pytest.raises(ValueError, match="Kinematic cycle detected"):
        finger.add_fixed_joint("cycle", "pad", "base")
    assert "cycle" not in finger.joints
    with pytest.raises(ValueError, match="Missing parent"):
        solve_forward_kinematics({}, {}, {"a": ("b", mat4_identity())})
    with pytest.raises(ValueError, match="Duplicate child"):
        solve_forward_kinematics(
            {k: Joint(k, k, "tip", "fixed") for k in ("a", "b")}, {}
        )


@pytest.mark.parametrize(
    "kind,limits,value",
    [
        ("fixed", (0, 1), 0),
        ("cylindrical", ((-90, 90), (0, 3)), (10, 4)),
        ("ball", ((-90, 90),) * 3, (0, -91, 0)),
        ("ball", None, (0, 0)),
        ("prismatic", None, float("nan")),
    ],
)
def test_invalid_motion(kind, limits, value):
    joint = Joint("pivot", "a", "b", kind, limits=limits)
    with pytest.raises(ValueError, match="pivot"):
        solve_forward_kinematics(
            {"pivot": joint}, {"a": mat4_identity()}, joint_values={"pivot": value}
        )


def test_sweep_and_expectation(ctx, cube):
    rail = (
        Assembly()
        .add("base", cube)
        .add("slider", cube)
        .add_instance("stop", cube, (4, 0, 0))
    )
    rail.add_prismatic_joint("travel", "base", "slider", axis=(1, 0, 0), limits=(0, 8))
    rail.define_pose("home", {}).define_pose("end", {"travel": 8})
    assert expect_poses_valid(rail, min_clearance=1).passed
    assert ctx.expectations[-1].passed
    assert not rail.verify_poses(["home"], exclude_adjacent=False).passed
    report = expect_poses_valid(rail, sweep={"travel": (0, 8, 5)}, name="rail motion")
    assert not report.passed and not ctx.expectations[-1].passed
    assert ctx.expectations[-1].name == "rail motion"
    assert [r.passed for r in report.results] == [True, True, False, True, True]
    assert report.results[2].interferences[0].overlap_volume == pytest.approx(1)
    near = {"near": {"travel": 2.75}}
    result = rail.verify_poses(near, min_clearance=0.5).results[0]
    assert not result.passed and not result.interferences
    assert result.clearance_violations[0].min_distance == pytest.approx(0.25)
    assert result.min_observed_clearance == pytest.approx(0.25)
    assert rail.verify_poses(
        near, min_clearance=0.5, exclude_pairs=[("stop", "slider")]
    ).passed
    assert rail.verify_poses(sweep={"travel": (8, 9, 2)}).results[-1].error


def test_sibling_contacts(cube):
    model = (
        Assembly()
        .add("base", cube)
        .add("a", cube, parent="base")
        .add("b", cube, parent="base")
    )
    assert ("a", "b") in model.adjacent_pairs(include_parent_siblings=True)
    assert ("a", "b") not in model.adjacent_pairs()
    assert len(model.verify_poses().results[0].interferences) == 1


def test_pose_failure_reaches_stage_two(ctx, cube, tmp_path):
    from cad.runtime import BuildOptions
    from cad.runtime._worker import _verify
    from cad.runtime.sandbox import _report

    model = Assembly().add("base", cube).add("arm", cube)
    model.add_prismatic_joint("slide", "base", "arm", default=3)
    expect_poses_valid(
        model, {"close": {"slide": 1.1}}, min_clearance=0.2, exclude_adjacent=False
    )
    assert ctx.named_parts["arm"] is model.nodes["arm"].placed
    report = _report(tmp_path / "model.py", BuildOptions(), "test")
    _verify(ctx, ctx.named_parts, report)
    assert report.errors[0].stage == 2
    assert report.errors[0].code == "ASSERTION_FAILED"
    assert "close" in report.errors[0].message
    assert report.assertions[0].clearances[0].min_distance == pytest.approx(0.1)


@pytest.fixture(params=[OcctKernel, ManifoldKernel])
def pose_context(request):
    kernel = request.param()
    try:
        with build_context(kernel) as context:
            yield context
    finally:
        kernel.close()


def test_empty_sweep_checks_default_pose(pose_context):
    part = Part.box(1, 1, 1)
    model = Assembly().add("a", part).add("b", part)
    report = expect_poses_valid(model, sweep={})
    assert len(report.results) == 1 and not report.passed
    assert not pose_context.expectations[-1].passed
    with pytest.raises(ValueError, match="at least one sample"):
        model.verify_poses(poses=[])


def test_strict_overlap_threshold(pose_context):
    part = Part.box(0.009, 0.009, 0.009)
    model = Assembly().add("a", part).add("b", part)
    result = model.verify_poses(overlap_tol=0).results[0]
    assert not result.passed
    assert result.interferences[0].overlap_volume == pytest.approx(0.009**3)
    assert model.verify_poses(overlap_tol=8e-7).passed


@pytest.mark.parametrize("kind,size", [("ball", 3), ("cylindrical", 2)])
def test_direct_joint_defaults(pose_context, kind, size):
    part = Part.box(1, 1, 1)
    model = Assembly().add("a", part).add("b", part)
    with pytest.raises(ValueError, match="finite component"):
        model.add_joint(Joint("j", "a", "b", kind, default=0.0))
    model.add_joint(Joint("j", "a", "b", kind))
    assert model.joints["j"].default == (0.0,) * size
    assert model.solve_pose().nodes["b"].transform == mat4_identity()
