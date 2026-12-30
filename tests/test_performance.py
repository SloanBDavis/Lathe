"""Performance benchmarks and optimization parity tests (T029)."""

import json
import math
from pathlib import Path

import pytest

from cad.dsl import Assembly, Part, build_context
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import mat4_multiply, mat4_rotate_axis, mat4_translate
from cad.runtime.sandbox import BuildOptions, build_model, inspect_model_entities
from examples.humanoid_hand.model import PARAMS
from examples.humanoid_hand.model import build as build_hand

HAND_MODEL = Path("examples/humanoid_hand/model.py")
POSES = ("open", "fist", "pinch", "opposition")


def test_humanoid_hand_cold_build_with_renders():
    report = build_model(
        HAND_MODEL,
        BuildOptions(use_cache=False, render_views=True, timeout_s=30.0),
    )
    assert report.ok is True, report.errors
    assert len(report.bodies) == 82
    assert "contact_sheet" in report.artifacts
    assert Path(report.artifacts["contact_sheet"]).is_file()
    assert report.build_time_ms <= 5000.0, (
        f"Expected humanoid_hand cold build with renders <= 5000 ms, "
        f"got {report.build_time_ms:.1f} ms"
    )


def test_humanoid_hand_geometry_and_verification_all_poses():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as ctx:
            base = build_hand(PARAMS.from_overrides({"pose": "open"}))
            assert all(e.passed for e in ctx.expectations), ctx.expectations
            ref_total_volume = sum(
                kernel.mass_properties(node.placed.shape_id).volume
                for node in base.nodes.values()
            )
            assert ref_total_volume > 0.0

            for pose in POSES:
                solved = base.solve_pose(pose)
                assert len(solved.nodes) == 82
                pose_volume = 0.0
                for name, node in solved.nodes.items():
                    check = node.placed.validate()
                    assert check.valid and check.is_closed_manifold, (
                        pose,
                        name,
                        check.issues,
                    )
                    assert check.solid_count == 1
                    pose_volume += kernel.mass_properties(node.placed.shape_id).volume
                assert pose_volume == pytest.approx(ref_total_volume, rel=1e-6)
                assert not solved.check_interferences(clearance_tol=0.035)
                clearance = solved.check_clearance("index_socket", "index_splay_axle")
                assert clearance.distance == pytest.approx(0.035, abs=1e-4)
    finally:
        kernel.close()


def test_humanoid_hand_cold_build_no_render():
    report = build_model(
        HAND_MODEL,
        BuildOptions(use_cache=False, render_views=False, timeout_s=30.0),
    )
    assert report.ok is True, report.errors
    assert len(report.bodies) == 82
    assert report.build_time_ms <= 3500.0, (
        f"Expected humanoid_hand no-render build <= 3500 ms, "
        f"got {report.build_time_ms:.1f} ms"
    )


def test_lazy_provenance_and_pick_map_parity(tmp_path):
    part_model = tmp_path / "multi_op_part.py"
    part_model.write_text(
        """
from cad.dsl import Part

def build():
    base = Part.box(40, 30, 12, centered=(True, True, True))
    holed = base.cut(Part.cylinder(5, 20).translate(0, 0, -10))
    return holed.fillet(holed.edges().parallel_to((0, 0, 1)), 2.0)
""",
        encoding="utf-8",
    )

    asm_model = tmp_path / "multi_instance_asm.py"
    asm_model.write_text(
        """
from cad.dsl import Assembly, Part

def build():
    proto = Part.box(20, 12, 8, centered=(True, True, True)).cut(
        Part.cylinder(3, 14).translate(0, 0, -7)
    )
    proto = proto.fillet(proto.edges().parallel_to((0, 0, 1)), 1.0)
    asm = Assembly("instanced")
    asm.add("base_inst", proto)
    asm.add_instance(
        "shifted_inst",
        proto,
        translate=(35.0, 0.0, 0.0),
    )
    asm.add_instance(
        "rotated_inst",
        proto,
        translate=(0.0, 35.0, 5.0),
        rotate=((0.0, 0.0, 1.0), 60.0),
    )
    return asm
""",
        encoding="utf-8",
    )

    opts = BuildOptions(use_cache=False, render_views=False, timeout_s=30.0)
    for model_path in (part_model, asm_model):
        report = build_model(model_path, opts)
        assert report.ok is True, report.errors
        pick_map = json.loads(Path(report.artifacts["pick_map"]).read_text("utf-8"))
        for body in pick_map["bodies"]:
            inspected_faces = inspect_model_entities(
                model_path, body["name"], "face", opts
            )
            inspected_edges = inspect_model_entities(
                model_path, body["name"], "edge", opts
            )
            assert len(body["faces"]) == len(inspected_faces) > 0
            assert len(body["edges"]) == len(inspected_edges) > 0
            for pm_face, ins_face in zip(body["faces"], inspected_faces, strict=True):
                assert pm_face["id"] == ins_face["id"]
                assert pm_face["provenance"] == ins_face["provenance"]
                assert pm_face["provenance"] is not None
                assert pm_face["signature"] == ins_face["signature"]
                assert pm_face["centroid"] == pytest.approx(ins_face["centroid"])
            for pm_edge, ins_edge in zip(body["edges"], inspected_edges, strict=True):
                assert pm_edge["id"] == ins_edge["id"]
                assert pm_edge["signature"] == ins_edge["signature"]
                assert pm_edge["centroid"] == pytest.approx(ins_edge["centroid"])


def test_per_part_mesh_quality_isolation_on_shared_prototype(tmp_path):
    model = tmp_path / "mesh_quality_isolation.py"
    model.write_text(
        """
from cad.dsl import Assembly, Part
from cad.kernel.protocol import mat4_translate

def build():
    cyl = Part.cylinder(10.0, 20.0)
    fine = cyl.with_mesh_quality(linear_deflection=0.01)
    coarse = cyl.with_mesh_quality(linear_deflection=0.5)
    asm = Assembly("mesh_iso")
    asm.add("fine_cyl", fine, mat4_translate(0.0, 0.0, 0.0))
    asm.add("coarse_cyl", coarse, mat4_translate(40.0, 0.0, 0.0))
    return asm
""",
        encoding="utf-8",
    )
    report = build_model(
        model, BuildOptions(use_cache=False, render_views=False, timeout_s=30.0)
    )
    assert report.ok is True, report.errors
    pick_map = json.loads(Path(report.artifacts["pick_map"]).read_text("utf-8"))
    tri_counts = {
        b["name"]: sum(count for _start, count in b["face_tri_ranges"])
        for b in pick_map["bodies"]
    }
    assert tri_counts["fine_cyl"] > tri_counts["coarse_cyl"] * 1.5, tri_counts
    assert tri_counts["fine_cyl"] - tri_counts["coarse_cyl"] >= 100, tri_counts


def test_broad_phase_interference_parity():
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            unit = Part.box(10.0, 10.0, 10.0)
            asm = Assembly("grid30")
            # 6 x 5 grid = 30 bodies spaced 25 mm apart (15 mm nominal gap).
            for r in range(5):
                for c in range(6):
                    name = f"b_{r}_{c}"
                    x = c * 25.0
                    y = r * 25.0
                    z = 0.0
                    # Two deliberate colliding pairs:
                    # (b_0_1 overlaps b_0_0 by 2 mm along X)
                    # (b_2_3 overlaps b_2_2 by 1.5 mm along X, rotated slightly)
                    if (r, c) == (0, 1):
                        x = 8.0
                    elif (r, c) == (2, 3):
                        x = 2 * 25.0 + 8.5
                    # Two deliberate tight-clearance pairs (gap = 0.02 mm < 0.05 mm):
                    # (b_1_1 near b_1_0) and (b_4_4 near b_4_3)
                    elif (r, c) == (1, 1):
                        x = 10.02
                    elif (r, c) == (4, 4):
                        x = 3 * 25.0 + 10.02
                    xf = mat4_translate(x, y, z)
                    if (r, c) == (2, 3):
                        xf = mat4_multiply(
                            mat4_translate(x, y, z),
                            mat4_rotate_axis((0.0, 0.0, 1.0), math.radians(5.0)),
                        )
                    asm.add(name, unit, xf)

            shapes = {name: node.placed.shape_id for name, node in asm.nodes.items()}
            assert len(shapes) == 30
            tol = 0.05
            fast_results = kernel.interference(shapes, clearance_tol=tol)
            fast_by_pair = {
                frozenset((p.part_a, p.part_b)): p for p in fast_results
            }

            # Ground-truth O(N^2) pairwise min_distance check.
            names = list(shapes)
            expected_by_pair = {}
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    na, nb = names[i], names[j]
                    gap = kernel.min_distance(shapes[na], shapes[nb]).distance
                    if gap < tol - 1e-9:
                        if gap <= 1e-6:
                            common = kernel.boolean(
                                "intersect", shapes[na], [shapes[nb]]
                            )
                            overlap = kernel.mass_properties(common).volume
                        else:
                            overlap = 0.0
                        if overlap > 1e-6 or gap < tol - 1e-9:
                            expected_by_pair[frozenset((na, nb))] = (overlap, gap)

            assert len(expected_by_pair) == 4
            assert set(fast_by_pair) == set(expected_by_pair)
            for pair, (exp_vol, exp_gap) in expected_by_pair.items():
                got = fast_by_pair[pair]
                assert got.overlap_volume == pytest.approx(exp_vol, rel=1e-4, abs=1e-5)
                assert got.min_distance == pytest.approx(exp_gap, abs=1e-5)
    finally:
        kernel.close()
