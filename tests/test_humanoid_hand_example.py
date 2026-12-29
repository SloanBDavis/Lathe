import pytest

from cad.dsl import AL_6061, STEEL_304, TPU_95A, build_context
from cad.kernel.occt import OcctKernel
from examples.humanoid_hand.model import PARAMS, build

POSES = ("open", "fist", "pinch", "opposition")


def test_pose_parameter():
    assert PARAMS().pose == "open"
    assert PARAMS.to_json_schema()["properties"]["pose"]["enum"] == list(POSES)
    with pytest.raises(ValueError, match="pose"):
        PARAMS(pose="neutral")


@pytest.fixture(scope="module")
def hand():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as ctx:
            model = build(PARAMS.from_overrides({"pose": "pinch"}))
            assert all(e.passed for e in ctx.expectations), ctx.expectations
            yield model
    finally:
        kernel.close()


def test_hand_mechanism_and_bom(hand):
    fingers = ("index", "middle", "ring", "pinky")
    expected = {
        f"{finger}_{axis}"
        for finger in fingers
        for axis in ("splay", "mcp", "pip", "dip")
    } | {f"thumb_{axis}" for axis in ("sweep", "elevation", "spread", "mcp", "ip")}
    assert hand.joints.keys() == expected
    assert all(j.kind == "revolute" and j.limits for j in hand.joints.values())
    assert tuple(hand.poses) == POSES
    assert all(values.keys() == expected for values in hand.poses.values())
    assert {n.group for n in hand.nodes.values()} == {"palm", "thumb", *fingers}

    bom = hand.bom()
    mass = hand.mass_properties()
    assert bom.total_parts == len(mass.bodies) == 82
    assert {item.material for item in bom.items} == {
        AL_6061.name,
        STEEL_304.name,
        TPU_95A.name,
    }
    assert all(item.unit_mass_g > 0 for item in bom.items)
    assert mass.total_mass_g == pytest.approx(bom.total_mass_g)
    assert hand.nodes["thumb_pad"].part.material == TPU_95A
    assert hand.nodes["index_pip_axle"].part.material == STEEL_304


@pytest.mark.parametrize("pose", POSES)
def test_hand_pose(hand, pose):
    solved = hand.solve_pose(PARAMS(pose=pose).pose)
    for name, node in solved.nodes.items():
        result = node.placed.validate()
        assert result.valid and result.is_closed_manifold, (name, result.issues)
        if pose == "pinch":
            assert node.transform == hand.nodes[name].transform

    # A positive tolerance includes contacts and overlaps, even between
    # adjacent links. The smallest designed fit is the retained pin.
    assert not solved.check_interferences(clearance_tol=0.035)
    assert solved.check_clearance(
        "index_socket", "index_splay_axle"
    ).distance == pytest.approx(0.035)
    target = {"pinch": "index_pad", "opposition": "ring_pad"}.get(pose)
    if target:
        assert 0.1 < solved.check_clearance("thumb_pad", target).distance < 1
