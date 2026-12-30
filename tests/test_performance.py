"""Performance benchmarks and optimization parity tests (T029 / F024)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from PIL import Image

from cad.dsl import Assembly, Part, build_context
from cad.kernel.occt import OcctKernel, _subshapes
from cad.kernel.protocol import mat4_multiply, mat4_rotate_axis, mat4_translate
from cad.runtime.renderer import _invalidate_vtk_probe_cache
from cad.runtime.sandbox import BuildOptions, build_model, inspect_model_entities
from examples.humanoid_hand.model import PARAMS
from examples.humanoid_hand.model import build as build_hand

HAND_MODEL = Path("examples/humanoid_hand/model.py")
POSES = ("open", "fist", "pinch", "opposition")
# Independent pre-T029 BRepGProp baseline total solid volume across all 82 hand bodies (mm^3).
HAND_BASELINE_VOLUME_MM3 = 172796.691311
# Pre-F026 open-pose report, [volume, area, center_x, center_y, center_z].
HAND_PROPERTIES = json.loads(
    Path(__file__).with_name("hand_open_properties.json").read_text()
)


def _run_fresh_parent_build(
    *, render_views: bool, clear_probe_cache: bool = False
) -> tuple[dict, float]:
    """Run build_model in a brand-new Python parent process (no standby, use_cache=False)."""
    if clear_probe_cache:
        _invalidate_vtk_probe_cache()
    code = f"""
import json
from pathlib import Path
from cad.runtime.sandbox import BuildOptions, build_model

rep = build_model(
    Path({str(HAND_MODEL.resolve())!r}),
    BuildOptions(use_cache=False, render_views={render_views!r}, timeout_s=30.0),
)
print(json.dumps({{
    "ok": rep.ok,
    "errors": [e.model_dump() for e in rep.errors],
    "body_count": len(rep.bodies),
    "properties": {{b.name: [b.volume, b.surface_area, *b.center_of_mass] for b in rep.bodies}},
    "build_time_ms": rep.build_time_ms,
    "artifacts": rep.artifacts,
}}))
"""
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    external_ms = (time.monotonic() - t0) * 1000.0
    assert proc.returncode == 0, f"Fresh parent failed:\n{proc.stderr}\n{proc.stdout}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["ok"], data["errors"]
    assert data["properties"].keys() == HAND_PROPERTIES.keys()
    for name, expected in HAND_PROPERTIES.items():
        assert data["properties"][name] == pytest.approx(
            expected, abs=1e-5, rel=1e-6
        ), name
    return data, external_ms


def _assert_six_view_sheet_valid(sheet_path: Path) -> None:
    assert sheet_path.is_file()
    img = np.asarray(Image.open(sheet_path).convert("RGB"))
    h, w, _ = img.shape
    header = h // 16
    tw, th = w // 3, (h - header) // 2
    bg = np.array([246, 249, 252], dtype=np.uint8)
    for i in range(6):
        r, c = i // 3, i % 3
        tile = img[
            header + r * th + th // 6 : header + (r + 1) * th - th // 6,
            c * tw + tw // 6 : (c + 1) * tw - tw // 6,
        ]
        non_bg = np.any(np.abs(tile.astype(int) - bg.astype(int)) > 8, axis=-1)
        assert non_bg.mean() > 0.01, f"Contact sheet tile {i} appears blank"


def _direct_solid_volume(shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def _direct_surface_area(shape) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    return float(props.Mass())


def _direct_geom_bbox(
    shape,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    return box.CornerMin().Coord(), box.CornerMax().Coord()


def _read_glb_body_positions(
    glb_path: Path,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    raw = glb_path.read_bytes()
    json_len = int.from_bytes(raw[12:16], "little")
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_data = raw[20 + json_len + 8 :]
    bodies = []
    for mesh in doc["meshes"]:
        prim = mesh["primitives"][0]
        p_acc = doc["accessors"][prim["attributes"]["POSITION"]]
        p_bv = doc["bufferViews"][p_acc["bufferView"]]
        pts = np.frombuffer(
            bin_data[p_bv["byteOffset"] : p_bv["byteOffset"] + p_bv["byteLength"]],
            dtype="<f4",
        ).reshape(-1, 3)
        i_acc = doc["accessors"][prim["indices"]]
        i_bv = doc["bufferViews"][i_acc["bufferView"]]
        idx = np.frombuffer(
            bin_data[i_bv["byteOffset"] : i_bv["byteOffset"] + i_bv["byteLength"]],
            dtype="<u4",
        ).reshape(-1, 3)
        bodies.append((mesh["name"], pts, idx))
    return bodies


def test_humanoid_hand_cold_build_with_renders():
    # First-use probe cache measurement in a fresh parent (reported separately).
    first_data, first_ext_ms = _run_fresh_parent_build(
        render_views=True, clear_probe_cache=True
    )
    assert first_data["ok"] is True, first_data["errors"]
    assert first_data["body_count"] == 82
    _assert_six_view_sheet_valid(Path(first_data["artifacts"]["contact_sheet"]))

    assert first_data["build_time_ms"] <= 5000.0, first_ext_ms

    # Cached-probe fresh-parent measurement (no standby, use_cache=False).
    cached_data, cached_ext_ms = _run_fresh_parent_build(
        render_views=True, clear_probe_cache=False
    )
    assert cached_data["ok"] is True, cached_data["errors"]
    assert cached_data["body_count"] == 82
    _assert_six_view_sheet_valid(Path(cached_data["artifacts"]["contact_sheet"]))

    assert cached_data["build_time_ms"] <= 5000.0, (
        f"Expected humanoid_hand cold fresh-parent build with renders <= 5000 ms: "
        f"cached_probe build_time_ms={cached_data['build_time_ms']:.1f} ms "
        f"(external={cached_ext_ms:.1f} ms); "
        f"cold_probe build_time_ms={first_data['build_time_ms']:.1f} ms "
        f"(external={first_ext_ms:.1f} ms)"
    )


def test_humanoid_hand_cold_build_no_render():
    data, ext_ms = _run_fresh_parent_build(render_views=False)
    assert data["ok"] is True, data["errors"]
    assert data["body_count"] == 82
    assert data["build_time_ms"] <= 3500.0, (
        f"Expected humanoid_hand cold fresh-parent no-render build <= 3500 ms, "
        f"got build_time_ms={data['build_time_ms']:.1f} ms (external={ext_ms:.1f} ms)"
    )


def test_humanoid_hand_geometry_verification_and_candidate_filter_all_poses():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as ctx:
            base = build_hand(PARAMS.from_overrides({"pose": "open"}))
            assert all(e.passed for e in ctx.expectations), ctx.expectations
            assert len(base.nodes) == 82

            # Independent BRepGProp per-body & total volume baseline verification.
            direct_vols = {}
            for name, node in base.nodes.items():
                raw = kernel._shapes[node.placed.shape_id]
                d_vol = _direct_solid_volume(raw)
                d_area = _direct_surface_area(raw)
                mp = kernel.mass_properties(node.placed.shape_id)
                assert mp.volume == pytest.approx(d_vol, rel=1e-6, abs=1e-6)
                assert mp.surface_area == pytest.approx(d_area, rel=1e-6, abs=1e-6)
                assert [d_vol, d_area, *mp.center_of_mass] == pytest.approx(
                    HAND_PROPERTIES[name], abs=1e-5, rel=1e-6
                ), name
                direct_vols[name] = d_vol

            ref_total_volume = sum(direct_vols.values())
            assert ref_total_volume == pytest.approx(HAND_BASELINE_VOLUME_MM3, rel=1e-5)

            # Measure candidate generation separately against T029's < 1 ms target.
            shapes = {name: node.placed.shape_id for name, node in base.nodes.items()}
            mins = np.empty((len(shapes), 3), dtype=np.float64)
            maxs = np.empty((len(shapes), 3), dtype=np.float64)
            for i, sid in enumerate(shapes.values()):
                bb = kernel._fast_shape_bbox(sid)
                mins[i] = bb.min_pt
                maxs[i] = bb.max_pt
            t0 = time.monotonic()
            cands = list(OcctKernel._candidate_body_pairs(mins, maxs, 0.035 + 1e-6))
            cand_ms = (time.monotonic() - t0) * 1000.0
            assert len(cands) > 0
            assert cand_ms < 1.0, (
                f"Candidate generation took {cand_ms:.3f} ms (>= 1.0 ms)"
            )

            # Verify all 4 poses: 82 valid closed single solids, zero collisions, 0.035 mm clearance.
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
                    mp = kernel.mass_properties(node.placed.shape_id)
                    assert mp.volume == pytest.approx(direct_vols[name], rel=1e-6)
                    pose_volume += mp.volume
                assert pose_volume == pytest.approx(ref_total_volume, rel=1e-6)
                assert not solved.check_interferences(clearance_tol=0.035)
                clearance = solved.check_clearance("index_socket", "index_splay_axle")
                assert clearance.distance == pytest.approx(0.035, abs=1e-4)
    finally:
        kernel.close()


def test_lazy_provenance_and_pick_map_parity(tmp_path: Path):
    part_model = tmp_path / "multi_op_part.py"
    part_model.write_text(
        """from cad.dsl import Part

def build():
    base = Part.box(40, 30, 12, centered=(True, True, True))
    holed = base.cut(Part.cylinder(5, 20).translate(0, 0, -10))
    return holed.fillet(holed.edges().parallel_to((0, 0, 1)), 2.0)
""",
        encoding="utf-8",
    )

    asm_model = tmp_path / "multi_instance_posed_asm.py"
    asm_model.write_text(
        """from cad.dsl import Assembly, Param, Params, Part

class P(Params):
    pose = Param("rest", description="Assembly pose")

PARAMS = P

def build(params):
    proto = Part.box(20, 12, 8, centered=(True, True, True)).cut(
        Part.cylinder(3, 14).translate(0, 0, -7)
    )
    proto = proto.fillet(proto.edges().parallel_to((0, 0, 1)), 1.0)
    asm = Assembly("instanced")
    asm.add("base_inst", proto)
    asm.add_instance("shifted_inst", proto, translate=(35.0, 0.0, 0.0))
    asm.add_instance("arm", proto, translate=(0.0, 35.0, 5.0), rotate=((0.0, 0.0, 1.0), 60.0))
    asm.add_revolute_joint(
        "hinge", "base_inst", "arm", origin=(0.0, 20.0, 0.0), axis=(0.0, 0.0, 1.0)
    )
    asm.define_pose("rest", {"hinge": 0.0})
    asm.define_pose("bent", {"hinge": 0.6})
    return asm.solve_pose(params.pose)
""",
        encoding="utf-8",
    )

    for model_path, overrides in (
        (part_model, None),
        (asm_model, {"pose": "rest"}),
        (asm_model, {"pose": "bent"}),
    ):
        opts = BuildOptions(
            use_cache=False,
            render_views=False,
            params_override=overrides,
            timeout_s=30.0,
            cache_root=tmp_path / ".cache",
        )
        report = build_model(model_path, opts)
        assert report.ok is True, report.errors
        pick_map = json.loads(Path(report.artifacts["pick_map"]).read_text("utf-8"))
        glb_bodies = _read_glb_body_positions(Path(report.artifacts["glb"]))
        assert len(pick_map["bodies"]) == len(glb_bodies)

        for body, (glb_name, glb_pts, glb_idx) in zip(
            pick_map["bodies"], glb_bodies, strict=True
        ):
            assert body["name"] == glb_name
            inspected_faces = inspect_model_entities(
                model_path, body["name"], "face", opts
            )
            inspected_edges = inspect_model_entities(
                model_path, body["name"], "edge", opts
            )
            assert len(body["faces"]) == len(inspected_faces) > 0
            assert len(body["edges"]) == len(inspected_edges) > 0

            # Verify expected source labels are distinct across box / cut / fillet lines.
            prov_set = {f["provenance"] for f in body["faces"]}
            assert len(prov_set) >= 3, prov_set

            for (tri_start, tri_count), pm_face, ins_face in zip(
                body["face_tri_ranges"], body["faces"], inspected_faces, strict=True
            ):
                assert pm_face["id"] == ins_face["id"]
                assert pm_face["kind"] == ins_face["kind"]
                assert pm_face["geom_type"] == ins_face["geom_type"]
                assert pm_face["provenance"] == ins_face["provenance"]
                assert pm_face["provenance"] is not None
                assert pm_face["signature"] == ins_face["signature"]
                assert pm_face["centroid"] == pytest.approx(
                    ins_face["centroid"], abs=1e-5
                )
                assert pm_face["area_or_length"] == pytest.approx(
                    ins_face["area_or_length"], rel=1e-5, abs=1e-5
                )
                if ins_face["normal_or_axis"] is not None:
                    assert pm_face["normal_or_axis"] == pytest.approx(
                        ins_face["normal_or_axis"], abs=1e-5
                    )
                if ins_face["radius"] is not None:
                    assert pm_face["radius"] == pytest.approx(
                        ins_face["radius"], rel=1e-5
                    )
                assert pm_face["bbox"]["min_pt"] == pytest.approx(
                    ins_face["bbox"]["min_pt"], abs=1e-5
                )
                assert pm_face["bbox"]["max_pt"] == pytest.approx(
                    ins_face["bbox"]["max_pt"], abs=1e-5
                )
                # Physical highlight triangle alignment with face bbox.
                face_tris = glb_idx[tri_start : tri_start + tri_count]
                face_verts = glb_pts[face_tris.ravel()]
                bb_lo = np.asarray(pm_face["bbox"]["min_pt"])
                bb_hi = np.asarray(pm_face["bbox"]["max_pt"])
                assert np.all(face_verts.min(axis=0) >= bb_lo - 0.1)
                assert np.all(face_verts.max(axis=0) <= bb_hi + 0.1)

            edge_pts = np.asarray(body["edge_positions"], dtype=np.float64).reshape(
                -1, 2, 3
            )
            for (seg_start, seg_count), pm_edge, ins_edge in zip(
                body["edge_seg_ranges"], body["edges"], inspected_edges, strict=True
            ):
                assert pm_edge["id"] == ins_edge["id"]
                assert pm_edge["geom_type"] == ins_edge["geom_type"]
                assert pm_edge["signature"] == ins_edge["signature"]
                assert pm_edge["centroid"] == pytest.approx(
                    ins_edge["centroid"], abs=1e-5
                )
                assert pm_edge["area_or_length"] == pytest.approx(
                    ins_edge["area_or_length"], rel=1e-5, abs=1e-5
                )
                assert pm_edge["bbox"]["min_pt"] == pytest.approx(
                    ins_edge["bbox"]["min_pt"], abs=1e-5
                )
                assert pm_edge["bbox"]["max_pt"] == pytest.approx(
                    ins_edge["bbox"]["max_pt"], abs=1e-5
                )
                seg_verts = edge_pts[seg_start : seg_start + seg_count].reshape(-1, 3)
                bb_lo = np.asarray(pm_edge["bbox"]["min_pt"])
                bb_hi = np.asarray(pm_edge["bbox"]["max_pt"])
                assert np.all(seg_verts.min(axis=0) >= bb_lo - 0.1)
                assert np.all(seg_verts.max(axis=0) <= bb_hi + 0.1)


def test_per_part_mesh_quality_isolation_on_shared_prototype(tmp_path: Path):
    model = tmp_path / "mesh_quality_isolation.py"
    model.write_text(
        """
from cad.dsl import Assembly, Part
from cad.kernel.protocol import mat4_translate

def build():
    cyl = Part.cylinder(10.0, 20.0)
    cut_cyl = cyl.cut(Part.box(4.0, 4.0, 5.0).translate(0.0, 0.0, 16.0))
    fine = cyl.with_mesh_quality(linear_deflection=0.01)
    coarse = cyl.with_mesh_quality(linear_deflection=0.5)
    coarse_cut = cut_cyl.with_mesh_quality(linear_deflection=0.5)
    asm = Assembly("mesh_iso")
    asm.add("fine_cyl", fine, mat4_translate(0.0, 0.0, 0.0))
    asm.add("coarse_cyl", coarse, mat4_translate(40.0, 0.0, 0.0))
    asm.add("coarse_cut", coarse_cut, mat4_translate(80.0, 0.0, 0.0))
    asm.add("fine_cyl_after", fine, mat4_translate(120.0, 0.0, 0.0))
    return asm
""",
        encoding="utf-8",
    )
    report = build_model(
        model,
        BuildOptions(
            use_cache=False,
            render_views=False,
            timeout_s=30.0,
            cache_root=tmp_path / ".cache",
        ),
    )
    assert report.ok is True, report.errors
    pick_map = json.loads(Path(report.artifacts["pick_map"]).read_text("utf-8"))
    tri_counts = {
        b["name"]: sum(count for _start, count in b["face_tri_ranges"])
        for b in pick_map["bodies"]
    }
    assert tri_counts["fine_cyl"] == tri_counts["fine_cyl_after"]
    assert tri_counts["fine_cyl"] > tri_counts["coarse_cyl"] * 1.5, tri_counts
    assert tri_counts["fine_cyl"] - tri_counts["coarse_cyl"] >= 100, tri_counts


def test_broad_phase_interference_parity():
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            unit = Part.box(10.0, 10.0, 10.0)
            asm = Assembly("grid30")
            for r in range(5):
                for c in range(6):
                    name = f"b_{r}_{c}"
                    x = c * 25.0
                    y = r * 25.0
                    z = 0.0
                    if (r, c) == (0, 1):
                        x = 8.0
                    elif (r, c) == (2, 3):
                        x = 2 * 25.0 + 8.5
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

            # Independent ground-truth O(N^2) pairwise whole-solid BRepExtrema + BRepAlgoAPI_Common.
            names = list(shapes)
            expected = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    na, nb = names[i], names[j]
                    sa = kernel._shapes[shapes[na]]
                    sb = kernel._shapes[shapes[nb]]
                    solids_a = _subshapes(sa, "solid")
                    solids_b = _subshapes(sb, "solid")
                    gap = math.inf
                    for s1 in solids_a:
                        for s2 in solids_b:
                            q = BRepExtrema_DistShapeShape(s1, s2)
                            assert q.IsDone() and q.NbSolution()
                            gap = min(gap, float(q.Value()))
                    if gap <= 1e-6 or gap < tol - 1e-9:
                        if gap <= 1e-6:
                            common = BRepAlgoAPI_Common(sa, sb)
                            assert common.IsDone()
                            overlap = _direct_solid_volume(common.Shape())
                        else:
                            overlap = 0.0
                        if overlap > 1e-6 or gap < tol - 1e-9:
                            expected.append((na, nb, overlap, gap))

            # Exact ordered match, no duplicates, tight numerical tolerances.
            assert len(expected) == 4
            assert len(fast_results) == len(expected)
            assert len({(p.part_a, p.part_b) for p in fast_results}) == len(
                fast_results
            )
            for got, (exp_a, exp_b, exp_vol, exp_gap) in zip(
                fast_results, expected, strict=True
            ):
                assert (got.part_a, got.part_b) == (exp_a, exp_b)
                assert got.overlap_volume == pytest.approx(exp_vol, rel=1e-5, abs=1e-6)
                assert got.min_distance == pytest.approx(exp_gap, abs=1e-6)
    finally:
        kernel.close()


@pytest.mark.parametrize("vtk", [False, True])
def test_sheet_projected_landmarks_and_final_state(tmp_path, monkeypatch, vtk):
    from cad.runtime import renderer

    if vtk:
        monkeypatch.delenv("CAD_FORCE_SOFTWARE_RENDER", raising=False)
        if not renderer._vtk_available():
            pytest.skip("No offscreen VTK context")

        def unexpected_fallback(*args):
            pytest.fail("VTK test fell back to software")

        monkeypatch.setattr(renderer, "_rasterize", unexpected_fallback)
    else:
        monkeypatch.setenv("CAD_FORCE_SOFTWARE_RENDER", "1")

    kernel = OcctKernel()
    try:
        with build_context(kernel):
            centers = np.array([[-12, -7, -3], [4, 8, 10], [12, -1, -10]], dtype=float)
            parts = [
                Part.box(2, 2, 2, centered=(True,) * 3).translate(*p) for p in centers
            ]
            bodies = [
                (str(i), kernel.tessellate(p.shape_id), tuple(np.eye(3)[i]))
                for i, p in enumerate(parts)
            ]
            pair = parts[0].union(parts[1])
            section = [("pair", kernel.tessellate(pair.shape_id), (1, 0, 0))]
    finally:
        kernel.close()

    width, height = 400, 360

    def tiles(scene):
        path = tmp_path / "sheet.png"
        renderer.render_contact_sheet(
            scene,
            path,
            width=width * 3,
            height=height * 2,
            body_groups={"0": "group", "1": "group"},
        )
        pixels = np.asarray(Image.open(path).convert("RGB"), dtype=int)
        return [
            pixels[y : y + height, x : x + width]
            for y in (0, height)
            for x in (0, width, 2 * width)
        ]

    def project(points, direction, explode=False):
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        relative = points - center
        if explode:
            relative[:2] += 0.35 * relative[:2].mean(axis=0)
            relative[2] *= 1.35
        eye = direction / np.linalg.norm(direction)
        right = np.array([1, 0, 0]) if eye[2] == 1 else np.cross([0, 0, 1], eye)
        right = right / np.linalg.norm(right)
        axes = np.array([right, np.cross(right, eye)])
        xy = relative @ axes.T
        span = abs(xy).max(axis=0) + abs(axes).sum(axis=1)
        scale = min(width * 0.43 / span[0], height * 0.36 / span[1])
        return np.rint(xy * scale + [width / 2, height / 2]).astype(int)

    def visible(tile, xy, channel):
        x, y = xy
        patch = tile[y - 4 : y + 5, x - 4 : x + 5]
        return (
            patch[:, :, channel] - np.delete(patch, channel, axis=2).max(axis=2) > 60
        ).mean() > 0.3

    iso = (1, -1, 1)
    directions = [iso, (-1, 1, 1), (0, -1, 0), (0, 0, 1), (1, 0, 0), iso]
    frames = tiles(bodies)
    for index, direction in enumerate(directions):
        for channel, point in enumerate(project(centers, direction, index == 5)):
            assert visible(frames[index], point, channel), (index, channel, point)
    assert not visible(frames[5], project(centers, iso)[0], 0)
    # The section removes the negative-Y box and retains the positive-Y one.
    frames = tiles(section)
    front, back = project(centers[:2], iso)
    assert visible(frames[0], front, 0) and visible(frames[0], back, 0)
    assert not visible(frames[5], front, 0) and visible(frames[5], back, 0)


def test_prototype_batch_round_trip(tmp_path):
    model = tmp_path / "batch.py"
    model.write_text("""
from cad.dsl import Assembly, Part, feature
from cad.dsl.prototypes import build_prototypes

def plate():
    with feature("base", tags=("stock",)):
        blank = Part.box(10, 8, 4)
    with feature("hole"):
        return (blank.cut(Part.cylinder(2, 6).translate(4, 4, -1)),)

def build():
    jobs = build_prototypes({"plate": plate, "pin": lambda: (Part.cylinder(1, 5),)})
    return (Assembly().add("plate", jobs["plate"][0])
            .add_instance("pin", jobs["pin"][0], (4, 4, 0)))
""")
    opts = BuildOptions(render_views=False, use_cache=False)
    report = build_model(model, opts)
    assert report.ok and not report.interferences, report.errors
    assert [body.name for body in report.bodies] == ["plate", "pin"]
    plate, _ = json.loads(Path(report.artifacts["pick_map"]).read_text())["bodies"]
    assert sum("stock" in face["tags"] for face in plate["faces"]) == 6
    assert sum("hole" in face["features"] for face in plate["faces"]) == 1
    for kind in ("face", "edge"):
        inspected = inspect_model_entities(model, "plate", kind, opts)
        for pick, desc in zip(plate[kind + "s"], inspected, strict=True):
            for key in ("id", "signature", "provenance", "features", "tags"):
                assert pick[key] == desc[key]
