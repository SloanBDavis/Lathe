"""Comprehensive F024 regression tests covering C1–C2, H1–H5, and M1–M4."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_Transform
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_UNKNOWN
from PIL import Image

from cad.dsl import Part, build_context
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel, _props, _subshapes
from cad.kernel.protocol import (
    BBox,
    MeshOptions,
    mat4_rotate_axis,
)
from cad.runtime import renderer
from cad.runtime.artifacts import (
    ARTIFACT_CACHE_VERSION,
    compute_content_hash,
)
from cad.runtime.sandbox import (
    BuildOptions,
    build_model,
    inspect_model_entities,
)


def _direct_add_optimal_bbox(shape) -> BBox:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    return BBox(box.CornerMin().Coord(), box.CornerMax().Coord())


def _direct_whole_solid_distance(shape_a, shape_b) -> float:
    solids_a = _subshapes(shape_a, "solid")
    solids_b = _subshapes(shape_b, "solid")
    best = math.inf
    for sa in solids_a:
        for sb in solids_b:
            q = BRepExtrema_DistShapeShape(sa, sb)
            assert q.IsDone() and q.NbSolution()
            best = min(best, float(q.Value()))
    return best


def _direct_common_volume(shape_a, shape_b) -> float:
    common = BRepAlgoAPI_Common(shape_a, shape_b)
    assert common.IsDone()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(common.Shape(), props)
    return float(props.Mass())


def _read_glb_positions(glb_path: Path) -> np.ndarray:
    raw = glb_path.read_bytes()
    json_len = int.from_bytes(raw[12:16], "little")
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len + 8
    bin_data = raw[bin_off:]
    chunks = []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            acc = doc["accessors"][prim["attributes"]["POSITION"]]
            bv = doc["bufferViews"][acc["bufferView"]]
            start = bv["byteOffset"]
            arr = np.frombuffer(
                bin_data[start : start + bv["byteLength"]], dtype="<f4"
            ).reshape(-1, 3)
            chunks.append(arr)
    return np.concatenate(chunks, axis=0)


# ---------------------------------------------------------------------------
# C1 · Sampled inner bound must never become an outer bound or hide penetration
# ---------------------------------------------------------------------------


def test_c1_sampled_inner_bound_does_not_hide_penetration():
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            a = Part.sphere(10.0).union(Part.box(3.0, 3.0, 3.0).translate(5.0, 5.0, 5.0))
            b = Part.box(1.0, 2.0, 2.0).translate(-10.9, -1.0, -1.0)
            sa = kernel._shapes[a.shape_id]
            sb = kernel._shapes[b.shape_id]

            ref_bbox = _direct_add_optimal_bbox(sa)
            ref_dist = _direct_whole_solid_distance(sa, sb)
            ref_vol = _direct_common_volume(sa, sb)
            assert ref_dist == pytest.approx(0.0, abs=1e-9)
            assert ref_vol == pytest.approx(0.266354, abs=1e-3)

            # Reproduce exact failure sequence: coarse mesh -> bbox -> interference.
            kernel.tessellate(a.shape_id, 0.5, 0.8)
            got_bbox = kernel.bounding_box(a.shape_id)
            assert got_bbox.min_pt == pytest.approx(ref_bbox.min_pt, abs=1e-6)
            assert got_bbox.max_pt == pytest.approx(ref_bbox.max_pt, abs=1e-6)
            assert got_bbox.min_pt[0] == pytest.approx(-10.0, abs=1e-6)

            for order in ({"a": a.shape_id, "b": b.shape_id}, {"b": b.shape_id, "a": a.shape_id}):
                hits = kernel.interference(order)
                assert len(hits) == 1
                expected_names = tuple(order.keys())
                assert (hits[0].part_a, hits[0].part_b) == expected_names
                assert hits[0].min_distance == pytest.approx(0.0, abs=1e-7)
                assert hits[0].overlap_volume == pytest.approx(ref_vol, rel=1e-5, abs=1e-6)

            # Translated instances must also keep exact enclosing bounds.
            a_shift = a.translate(25.0, -5.0, 3.0)
            b_shift = b.translate(25.0, -5.0, 3.0)
            bb_shift = kernel.bounding_box(a_shift.shape_id)
            assert bb_shift.min_pt[0] == pytest.approx(15.0, abs=1e-6)
            hits_shift = kernel.interference({"a": a_shift.shape_id, "b": b_shift.shape_id})
            assert len(hits_shift) == 1
            assert hits_shift[0].overlap_volume == pytest.approx(ref_vol, rel=1e-5, abs=1e-6)

            # Remeshing at another deflection must not alter bbox or interference.
            kernel.tessellate(a.shape_id, 0.1, 0.3)
            assert kernel.bounding_box(a.shape_id).min_pt == pytest.approx(
                ref_bbox.min_pt, abs=1e-6
            )
    finally:
        kernel.close()


def test_c1_mixed_topology_and_tolerance_boundaries():
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.TopoDS import TopoDS_Compound

    kernel = OcctKernel()
    try:
        with build_context(kernel):
            box = Part.box(4.0, 4.0, 4.0)
            comp = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(comp)
            builder.Add(comp, kernel._shapes[box.shape_id])
            free_edge = BRepBuilderAPI_MakeEdge(gp_Pnt(-12.0, 0.0, 0.0), gp_Pnt(-8.0, 0.0, 0.0)).Edge()
            free_vert = BRepBuilderAPI_MakeVertex(gp_Pnt(0.0, 15.0, 0.0)).Vertex()
            builder.Add(comp, free_edge)
            builder.Add(comp, free_vert)
            cid = kernel._store(comp)
            got = kernel.bounding_box(cid)
            ref = _direct_add_optimal_bbox(comp)
            assert got.min_pt == pytest.approx(ref.min_pt, abs=1e-6)
            assert got.max_pt == pytest.approx(ref.max_pt, abs=1e-6)

            # Contact, just below tolerance, and just above tolerance.
            tol = 0.05
            base = Part.box(10.0, 10.0, 10.0)
            touching = Part.box(10.0, 10.0, 10.0).translate(10.0, 0.0, 0.0)
            gap_below = Part.box(10.0, 10.0, 10.0).translate(10.0 + tol - 1e-4, 0.0, 0.0)
            gap_above = Part.box(10.0, 10.0, 10.0).translate(10.0 + tol + 1e-4, 0.0, 0.0)

            assert kernel.interference({"a": base.shape_id, "b": touching.shape_id}, clearance_tol=0.0) == []
            t_hits = kernel.interference({"a": base.shape_id, "b": touching.shape_id}, clearance_tol=tol)
            assert len(t_hits) == 1 and t_hits[0].min_distance == pytest.approx(0.0, abs=1e-7)

            below_hits = kernel.interference({"a": base.shape_id, "b": gap_below.shape_id}, clearance_tol=tol)
            assert len(below_hits) == 1
            assert below_hits[0].min_distance == pytest.approx(tol - 1e-4, abs=1e-6)

            above_hits = kernel.interference({"a": base.shape_id, "b": gap_above.shape_id}, clearance_tol=tol)
            assert above_hits == []
    finally:
        kernel.close()


# ---------------------------------------------------------------------------
# C2 · Loose boxes must never disqualify true solid containment
# ---------------------------------------------------------------------------


def test_c2_loose_boxes_do_not_disqualify_containment():
    for order_swapped in (False, True):
        kernel = OcctKernel()
        try:
            with build_context(kernel) as ctx:
                sphere = Part.sphere(10.0)
                cube = Part.box(20.02, 20.02, 20.02, centered=(True, True, True))
                ref_vol = _direct_common_volume(
                    kernel._shapes[sphere.shape_id], kernel._shapes[cube.shape_id]
                )
                assert ref_vol == pytest.approx(4188.790205, abs=1e-2)

                # Tessellate only the sphere at coarse deflection BEFORE any exact bbox query.
                kernel.tessellate(sphere.shape_id, 0.5, 0.8)

                parts = (
                    {"cube": cube.shape_id, "sphere": sphere.shape_id}
                    if order_swapped
                    else {"sphere": sphere.shape_id, "cube": cube.shape_id}
                )
                hits = ctx.check_interferences(parts, clearance_tol=0.0)
                assert len(hits) == 1
                assert (hits[0].part_a, hits[0].part_b) == tuple(parts.keys())
                assert hits[0].min_distance == pytest.approx(0.0, abs=1e-7)
                assert hits[0].overlap_volume == pytest.approx(ref_vol, rel=1e-5, abs=1e-4)

                # After exact bbox query, result must remain identical.
                kernel.bounding_box(sphere.shape_id)
                kernel.bounding_box(cube.shape_id)
                hits_after = kernel.interference(parts, clearance_tol=0.0)
                assert len(hits_after) == 1
                assert hits_after[0].overlap_volume == pytest.approx(ref_vol, rel=1e-5, abs=1e-4)
        finally:
            kernel.close()


def test_c2_rotated_nested_cavity_compound_and_unknown_fallback():
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    kernel = OcctKernel()
    try:
        with build_context(kernel):
            rot = mat4_rotate_axis((1.0, 1.0, 1.0), math.radians(37.0))
            outer = Part.box(20.0, 20.0, 20.0, centered=(True, True, True)).transform(rot)
            inner = Part.box(8.0, 8.0, 8.0, centered=(True, True, True)).transform(rot)
            hits = kernel.interference({"outer": outer.shape_id, "inner": inner.shape_id})
            assert len(hits) == 1
            assert hits[0].overlap_volume == pytest.approx(512.0, rel=1e-5)

            # Cavity: inner box completely inside hollow cavity of outer box -> NO collision, exact gap.
            cavity_outer = Part.box(20.0, 20.0, 20.0, centered=(True, True, True)).cut(
                Part.box(14.0, 14.0, 14.0, centered=(True, True, True))
            )
            cavity_inner = Part.box(6.0, 6.0, 6.0, centered=(True, True, True))
            assert kernel.interference(
                {"outer": cavity_outer.shape_id, "inner": cavity_inner.shape_id},
                clearance_tol=0.0,
            ) == []
            gap_hits = kernel.interference(
                {"outer": cavity_outer.shape_id, "inner": cavity_inner.shape_id},
                clearance_tol=5.0,
            )
            assert len(gap_hits) == 1
            assert gap_hits[0].overlap_volume == 0.0
            assert gap_hits[0].min_distance == pytest.approx(4.0, abs=1e-5)

            # Multi-solid compound where one solid is contained inside another solid.
            comp = TopoDS_Compound()
            b = BRep_Builder()
            b.MakeCompound(comp)
            b.Add(comp, kernel._shapes[Part.box(4.0, 4.0, 4.0, centered=(True, True, True)).shape_id])
            b.Add(comp, kernel._shapes[Part.box(4.0, 4.0, 4.0).translate(50.0, 0.0, 0.0).shape_id])
            comp_id = kernel._store(comp)
            host = Part.box(10.0, 10.0, 10.0, centered=(True, True, True))
            comp_hits = kernel.interference({"comp": comp_id, "host": host.shape_id})
            assert len(comp_hits) == 1
            assert comp_hits[0].overlap_volume == pytest.approx(64.0, rel=1e-5)

            # Classifier returning TopAbs_UNKNOWN must fall back to whole-solid min_distance.
            with mock.patch("cad.kernel.occt.BRepClass3d_SolidClassifier") as mock_clf:
                mock_clf.return_value.State.return_value = TopAbs_UNKNOWN
                unk_hits = kernel.interference({"outer": outer.shape_id, "inner": inner.shape_id})
                assert len(unk_hits) == 1
                assert unk_hits[0].overlap_volume == pytest.approx(512.0, rel=1e-5)
    finally:
        kernel.close()


# ---------------------------------------------------------------------------
# H1 · Shared-face mesh isolation, relative batch deflection, preexisting meshes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("in_parallel", [False, True])
def test_h1_shared_subshape_fine_coarse_fine_isolation(in_parallel: bool):
    # Fresh isolated reference
    k_ref = OcctKernel()
    try:
        with build_context(k_ref):
            a_ref = Part.cylinder(10.0, 20.0)
            fine = MeshOptions(0.01, 0.8, in_parallel=in_parallel)
            ref_mesh = k_ref.tessellate(a_ref.shape_id, options=fine)
    finally:
        k_ref.close()

    kernel = OcctKernel()
    try:
        with build_context(kernel):
            a = Part.cylinder(10.0, 20.0)
            b = a.cut(Part.box(4.0, 4.0, 5.0).translate(0.0, 0.0, 16.0))
            fine = MeshOptions(0.01, 0.8, in_parallel=in_parallel)
            coarse = MeshOptions(0.5, 0.8, in_parallel=in_parallel)

            m1 = kernel.tessellate(a.shape_id, options=fine)
            kernel.tessellate(b.shape_id, options=coarse)
            m2 = kernel.tessellate(a.shape_id, options=fine)

            counts_ref = [int(c) for _, c in ref_mesh.face_tri_ranges]
            counts_1 = [int(c) for _, c in m1.face_tri_ranges]
            counts_2 = [int(c) for _, c in m2.face_tri_ranges]
            assert counts_1 == counts_ref
            assert counts_2 == counts_ref
            np.testing.assert_allclose(m2.positions, ref_mesh.positions, atol=1e-5)
            np.testing.assert_allclose(m2.normals, ref_mesh.normals, atol=1e-5)

            # Conflicting options in _premesh_batch must also keep A isolated from B.
            kernel._premesh_batch([(a.shape_id, fine), (b.shape_id, coarse)])
            m3 = kernel.tessellate(a.shape_id, options=fine)
            assert [int(c) for _, c in m3.face_tri_ranges] == counts_ref
    finally:
        kernel.close()


@pytest.mark.parametrize("in_parallel", [False, True])
def test_h1_relative_batch_deflection_matches_isolated(in_parallel: bool):
    opts_rel = MeshOptions(0.02, 0.8, relative=True, in_parallel=in_parallel)

    k_iso = OcctKernel()
    try:
        with build_context(k_iso):
            s1_iso = Part.sphere(1.0)
            ref = k_iso.tessellate(s1_iso.shape_id, options=opts_rel)
    finally:
        k_iso.close()

    for reverse_order in (False, True):
        kernel = OcctKernel()
        try:
            with build_context(kernel):
                s1 = Part.sphere(1.0)
                s500 = Part.sphere(500.0)
                items = (
                    [(s500.shape_id, opts_rel), (s1.shape_id, opts_rel)]
                    if reverse_order
                    else [(s1.shape_id, opts_rel), (s500.shape_id, opts_rel)]
                )
                kernel._premesh_batch(items)
                got = kernel.tessellate(s1.shape_id, options=opts_rel)
                assert len(got.indices) == len(ref.indices)
                assert np.array_equal(got.face_tri_ranges, ref.face_tri_ranges)
        finally:
            kernel.close()


def test_h1_pretriangulated_import_cleaned_on_first_batch(tmp_path: Path):
    brep_path = tmp_path / "coarse_cyl.brep"
    fine = MeshOptions(0.02, 0.25)

    k_exp = OcctKernel()
    try:
        with build_context(k_exp):
            cyl = Part.cylinder(10.0, 20.0)
            ref_fine = k_exp.tessellate(cyl.shape_id, options=fine)
            # Attach a very coarse triangulation before writing BREP.
            k_exp.tessellate(cyl.shape_id, 2.0, 0.9)
            k_exp.export_brep(cyl.shape_id, str(brep_path))
    finally:
        k_exp.close()

    k_imp = OcctKernel()
    try:
        imp_id = k_imp.import_brep(str(brep_path))
        # First batch on untracked imported shape must clean preexisting coarse mesh.
        k_imp._premesh_batch([(imp_id, fine)])
        got = k_imp.tessellate(imp_id, options=fine)
        assert [int(c) for _, c in got.face_tri_ranges] == [
            int(c) for _, c in ref_fine.face_tri_ranges
        ]
    finally:
        k_imp.close()


# ---------------------------------------------------------------------------
# H2 · Transformed face IDs, cache versioning, lazy provenance, no-history backend
# ---------------------------------------------------------------------------


def test_h2_transformed_face_ids_match_parent_order():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as ctx:
            moved = Part.box(1.0, 2.0, 3.0).translate(10.0, 0.0, 0.0)
            faces = kernel.entities(moved.shape_id, "face")
            assert moved.shape_id == 14
            assert [f.id for f in faces] == [8, 9, 10, 11, 12, 13]
            by_id = {f.id: f for f in faces}
            # Face 9 is the +X face (X=11.0), not the -X face (X=10.0).
            assert by_id[8].centroid[0] == pytest.approx(10.0, abs=1e-6)
            assert by_id[9].centroid[0] == pytest.approx(11.0, abs=1e-6)
            prov = ctx.face_provenance(moved.shape_id)
            assert set(prov.keys()) == {8, 9, 10, 11, 12, 13}
            assert all(label and "test_f024_regressions.py" in label for label in prov.values())
    finally:
        kernel.close()


def test_h2_artifact_cache_versioning_and_stale_pick_map_rejection(tmp_path: Path):
    model = tmp_path / "box_moved.py"
    source = """
from cad.dsl import Part

def build():
    return Part.box(1, 2, 3).translate(10, 0, 0)
"""
    model.write_text(source, encoding="utf-8")

    # Pre-upgrade unversioned hash must differ from versioned hash.
    legacy_payload = json.dumps([source, {}, "occt", {}], sort_keys=True, separators=(",", ":"))
    legacy_hash = hashlib.sha256(legacy_payload.encode()).hexdigest()[:16]
    current_hash = compute_content_hash(source, None, "occt")
    assert ARTIFACT_CACHE_VERSION >= 2
    assert current_hash != legacy_hash

    # Plant a stale pick_map with wrong content_hash under the current cache key.
    cache_root = tmp_path / ".cad-cache"
    opts = BuildOptions(use_cache=True, render_views=False, cache_root=cache_root)
    fresh = build_model(model, opts)
    assert fresh.ok
    pm_path = Path(fresh.artifacts["pick_map"])
    pm_data = json.loads(pm_path.read_text(encoding="utf-8"))
    pm_data["content_hash"] = legacy_hash
    pm_path.write_text(json.dumps(pm_data), encoding="utf-8")

    # Cache manager must reject stale pick map and rebuild cleanly.
    rebuilt = build_model(model, opts)
    assert rebuilt.ok
    rebuilt_pm = json.loads(Path(rebuilt.artifacts["pick_map"]).read_text(encoding="utf-8"))
    assert rebuilt_pm["content_hash"] == current_hash
    inspected = inspect_model_entities(model, "part", "face", opts)
    assert [f["id"] for f in rebuilt_pm["bodies"][0]["faces"]] == [f["id"] for f in inspected]
    assert [f["bbox"] for f in rebuilt_pm["bodies"][0]["faces"]] == [f["bbox"] for f in inspected]
    assert [f["provenance"] for f in rebuilt_pm["bodies"][0]["faces"]] == [
        f["provenance"] for f in inspected
    ]


def test_h2_lazy_provenance_skips_eager_descriptors_and_no_history_backend():
    # 1. Prove lazy OCCT recording avoids _descriptor() calls when history is available.
    kernel = OcctKernel()
    desc_calls = 0
    orig_desc = kernel._descriptor

    def counted_desc(*args, **kwargs):
        nonlocal desc_calls
        desc_calls += 1
        return orig_desc(*args, **kwargs)

    kernel._descriptor = counted_desc
    try:
        with build_context(kernel) as ctx:
            base = Part.box(20.0, 15.0, 10.0)
            cut = base.cut(Part.cylinder(3.0, 12.0).translate(10.0, 7.5, -1.0))
            moved = cut.translate(30.0, 0.0, 0.0)
            assert desc_calls == 0, f"Expected 0 eager _descriptor calls, got {desc_calls}"
            prov = ctx.face_provenance(moved.shape_id)
            assert len(prov) == len(kernel._face_ids(moved.shape_id))
            assert desc_calls == 0, "Resolving OCCT history provenance must not require descriptors"
            assert len(set(prov.values())) >= 2  # Distinct box vs cut provenance labels
    finally:
        kernel.close()

    # 2. Exercise no-history backend (ManifoldKernel).
    mk = ManifoldKernel()
    try:
        assert not mk.capabilities().op_history
        with build_context(mk) as ctx:
            p = Part.box(10.0, 10.0, 10.0).cut(Part.box(4.0, 4.0, 12.0).translate(3.0, 3.0, -1.0))
            prov = ctx.face_provenance(p.shape_id)
            assert prov
            assert all(isinstance(v, str) and v for v in prov.values())
    finally:
        mk.close()


# ---------------------------------------------------------------------------
# H3 · Float32 prototype extraction must not collapse placed geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offset", [1e8, 1e13])
def test_h3_large_offset_prototype_placement_does_not_collapse(tmp_path: Path, offset: float):
    model = tmp_path / f"offset_{int(math.log10(offset))}.py"
    model.write_text(
        f"""
from cad.dsl import Assembly, Part
from cad.kernel.protocol import mat4_translate

def build():
    proto = Part.box(1.0, 2.0, 3.0).translate({offset!r}, 0.0, 0.0)
    asm = Assembly("rebased")
    asm.add("box", proto, mat4_translate({-offset!r}, 0.0, 0.0))
    return asm
""",
        encoding="utf-8",
    )
    report = build_model(
        model,
        BuildOptions(use_cache=False, render_views=False, cache_root=tmp_path / ".cache"),
    )
    assert report.ok, report.errors
    body = report.bodies[0]
    assert body.bbox.min_pt == pytest.approx((0.0, 0.0, 0.0), abs=1e-4)
    assert body.bbox.max_pt == pytest.approx((1.0, 2.0, 3.0), abs=1e-4)

    glb_pts = _read_glb_positions(Path(report.artifacts["glb"]))
    assert float(glb_pts[:, 0].min()) == pytest.approx(0.0, abs=1e-3)
    assert float(glb_pts[:, 0].max()) == pytest.approx(1.0, abs=1e-3)
    assert float(glb_pts[:, 1].max()) == pytest.approx(2.0, abs=1e-3)
    assert float(glb_pts[:, 2].max()) == pytest.approx(3.0, abs=1e-3)

    pick_map = json.loads(Path(report.artifacts["pick_map"]).read_text(encoding="utf-8"))
    edge_pts = np.asarray(pick_map["bodies"][0]["edge_positions"], dtype=np.float64).reshape(-1, 3)
    assert float(edge_pts[:, 0].min()) == pytest.approx(0.0, abs=1e-3)
    assert float(edge_pts[:, 0].max()) == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# H4 · Non-rigid positive scale guard & signed mass orientation key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("query_scaled_first", [False, True])
def test_h4_tolerated_positive_scale_matches_direct_occt(query_scaled_first: bool):
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            cube = Part.box(100.0, 100.0, 100.0)
            mat = (
                1.000003, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            )
            scaled_id = kernel.transform(cube.shape_id, mat)
            if query_scaled_first:
                mp_scaled = kernel.mass_properties(scaled_id)
                mp_cube = kernel.mass_properties(cube.shape_id)
            else:
                mp_cube = kernel.mass_properties(cube.shape_id)
                mp_scaled = kernel.mass_properties(scaled_id)

            raw_scaled = kernel._shapes[scaled_id]
            direct_vol = _props(raw_scaled, "solid")
            direct_area = _props(raw_scaled, "face").Mass()
            direct_tensor = tuple(
                tuple(direct_vol.MatrixOfInertia().Value(i, j) for j in range(1, 4))
                for i in range(1, 4)
            )

            assert mp_cube.volume == pytest.approx(1_000_000.0, rel=1e-9)
            assert mp_scaled.volume == pytest.approx(direct_vol.Mass(), rel=1e-9)
            assert mp_scaled.volume > 1_000_002.5
            assert mp_scaled.surface_area == pytest.approx(direct_area, rel=1e-9)
            assert mp_scaled.center_of_mass == pytest.approx(
                direct_vol.CentreOfMass().Coord(), abs=1e-7
            )
            np.testing.assert_allclose(mp_scaled.inertia_tensor, direct_tensor, rtol=1e-9)

            # Distance to a probe box must also match direct OCCT.
            probe = Part.box(10.0, 10.0, 10.0).translate(105.0, 0.0, 0.0)
            ref_d = _direct_whole_solid_distance(raw_scaled, kernel._shapes[probe.shape_id])
            got_d = kernel.min_distance(scaled_id, probe.shape_id).distance
            assert got_d == pytest.approx(ref_d, abs=1e-7)
    finally:
        kernel.close()


@pytest.mark.parametrize("query_reversed_first", [False, True])
def test_h4_signed_mass_respects_orientation(query_reversed_first: bool):
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            fwd = Part.box(10.0, 10.0, 10.0)
            rev_id = kernel._store(kernel._shapes[fwd.shape_id].Reversed())

            if query_reversed_first:
                v_rev = kernel.validate(rev_id)
                v_fwd = kernel.validate(fwd.shape_id)
                mp_rev = kernel.mass_properties(rev_id)
                mp_fwd = kernel.mass_properties(fwd.shape_id)
            else:
                v_fwd = kernel.validate(fwd.shape_id)
                v_rev = kernel.validate(rev_id)
                mp_fwd = kernel.mass_properties(fwd.shape_id)
                mp_rev = kernel.mass_properties(rev_id)

            assert v_fwd.valid is True
            assert v_rev.valid is False
            assert mp_fwd.volume == pytest.approx(1000.0, rel=1e-9)
            assert mp_rev.volume == pytest.approx(-1000.0, rel=1e-9)
            assert mp_rev.volume == pytest.approx(
                _props(kernel._shapes[rev_id], "solid").Mass(), rel=1e-9
            )
    finally:
        kernel.close()


# ---------------------------------------------------------------------------
# H5 · No standby leak, POSIX fork safety, concurrency, timeout group kill, rlimit
# ---------------------------------------------------------------------------


def test_h5_fork_concurrency_timeout_and_memory_limit(tmp_path: Path):
    ok_model = tmp_path / "simple.py"
    ok_model.write_text("from cad.dsl import Part\ndef build():\n    return Part.box(5, 5, 5)\n", encoding="utf-8")

    # 1. Build in parent, then POSIX fork (in a single-threaded subprocess so fork is clean):
    # child must build cleanly without deadlocks, leaked standby pipes, or interfering with parent.
    opts = BuildOptions(use_cache=False, render_views=False, cache_root=tmp_path / ".cache")
    parent_rep = build_model(ok_model, opts)
    assert parent_rep.ok, parent_rep.errors

    if hasattr(os, "fork"):
        fork_script = f"""
import os
from pathlib import Path
from cad.runtime.sandbox import BuildOptions, build_model

model = Path({str(ok_model)!r})
opts = BuildOptions(use_cache=False, render_views=False, cache_root=Path({str(tmp_path / '.cache_fork')!r}))
p_rep = build_model(model, opts)
assert p_rep.ok, p_rep.errors
pid = os.fork()
if pid == 0:
    try:
        c_rep = build_model(model, opts)
        os._exit(0 if c_rep.ok else 1)
    except BaseException:
        os._exit(2)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
p_rep2 = build_model(model, opts)
assert p_rep2.ok, p_rep2.errors
"""
        proc = subprocess.run(
            [sys.executable, "-c", fork_script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # 2. Concurrent callers in threads.
    with ThreadPoolExecutor(max_workers=3) as pool:
        reports = list(pool.map(lambda _: build_model(ok_model, opts), range(3)))
    assert all(r.ok for r in reports)

    # 3. Timeout kills worker AND any spawned descendant process (known session leader).
    child_pid_file = tmp_path / "descendant.pid"
    slow_model = tmp_path / "slow_with_child.py"
    slow_model.write_text(
        f"""
import subprocess, sys, time
from pathlib import Path
from cad.dsl import Part

def build():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path({str(child_pid_file)!r}).write_text(str(p.pid), encoding="utf-8")
    time.sleep(60)
    return Part.box(1, 1, 1)
""",
        encoding="utf-8",
    )
    timeout_rep = build_model(
        slow_model,
        BuildOptions(
            kernel="manifold",
            use_cache=False,
            render_views=False,
            timeout_s=1.0,
            cache_root=tmp_path / ".cache",
        ),
    )
    assert not timeout_rep.ok
    assert any(e.code == "TIMEOUT" for e in timeout_rep.errors)
    if child_pid_file.is_file():
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                alive = False
                break
        assert not alive, f"Descendant process {child_pid} survived timeout!"

    # 4. Changing memory_limit_mb is applied before native imports in a fresh worker.
    rlimit_model = tmp_path / "check_rlimit.py"
    rlimit_model.write_text(
        """
import resource
from cad.dsl import Part, expect_custom

def build():
    soft, _hard = resource.getrlimit(resource.RLIMIT_DATA)
    expect_custom("soft_cap", soft <= 512 * 1024 * 1024, f"soft={soft}", soft, 512 * 1024 * 1024)
    return Part.box(2, 2, 2)
""",
        encoding="utf-8",
    )
    low_cap_rep = build_model(
        rlimit_model,
        BuildOptions(
            kernel="manifold",
            use_cache=False,
            render_views=False,
            memory_limit_mb=512,
            cache_root=tmp_path / ".cache",
        ),
    )
    assert low_cap_rep.ok, low_cap_rep.errors


# ---------------------------------------------------------------------------
# M1 · Geometry-only descriptor bounds & analytic edge/cylinder edge cases
# ---------------------------------------------------------------------------


def test_m1_descriptors_invariant_to_meshing_and_analytic_edge_cases():
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            # 1. Coarsely meshed sphere face descriptor bbox must stay exact (-10..+10).
            sph = Part.sphere(10.0)
            kernel.tessellate(sph.shape_id, 0.5, 0.8)
            faces = kernel.entities(sph.shape_id, "face")
            assert len(faces) == 1
            assert faces[0].bbox.min_pt == pytest.approx((-10.0, -10.0, -10.0), abs=1e-6)
            assert faces[0].bbox.max_pt == pytest.approx((10.0, 10.0, 10.0), abs=1e-6)

            # 2. Near-full circular edge of radius 100000 over [0, 2*pi - 5e-8].
            circ = gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 100000.0)
            near_full_edge = BRepBuilderAPI_MakeEdge(circ, 0.0, math.tau - 5e-8).Edge()
            nf_id = kernel._store(near_full_edge)
            nf_desc = kernel.entities(nf_id, "edge")[0]
            ref_props = _props(near_full_edge, "edge")
            assert nf_desc.centroid == pytest.approx(
                ref_props.CentreOfMass().Coord(), abs=1e-6
            )
            assert nf_desc.centroid[0] < -5e-4  # Must NOT collapse to 0.0!
            assert nf_desc.area_or_length == pytest.approx(ref_props.Mass(), rel=1e-9)

            # 3. Tiny circular arc [1.0, 1.0 + 1e-6].
            tiny_edge = BRepBuilderAPI_MakeEdge(circ, 1.0, 1.0 + 1e-6).Edge()
            t_id = kernel._store(tiny_edge)
            t_desc = kernel.entities(t_id, "edge")[0]
            t_ref = _props(tiny_edge, "edge")
            assert t_desc.centroid == pytest.approx(t_ref.CentreOfMass().Coord(), abs=1e-6)
            assert t_desc.area_or_length == pytest.approx(t_ref.Mass(), rel=1e-9)

            # 4. Cylinder patches: full, partial, trimmed with hole, split, mirrored, seam-crossing.
            c_full = BRepPrimAPI_MakeCylinder(10.0, 20.0).Shape()
            c_part = BRepPrimAPI_MakeCylinder(gp_Ax2(), 10.0, 20.0, math.pi * 1.3).Shape()
            tr_m = gp_Trsf()
            tr_m.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
            c_mirr = BRepBuilderAPI_Transform(c_part, tr_m, True).Shape()
            c_hole = Part.cylinder(10.0, 20.0).cut(
                Part.cylinder(3.0, 30.0).rotate((0, 1, 0), 90).translate(-15, 0, 10)
            )
            c_seam = Part.cylinder(10.0, 20.0).cut(Part.box(15, 30, 22).translate(-15, -15, -1))

            for sh in (
                c_full,
                c_part,
                c_mirr,
                kernel._shapes[c_hole.shape_id],
                kernel._shapes[c_seam.shape_id],
            ):
                sid = kernel._store(sh)
                for desc, raw_face in zip(
                    kernel.entities(sid, "face"), _subshapes(sh, "face"), strict=True
                ):
                    ref_p = _props(raw_face, "face")
                    ref_bb = _direct_add_optimal_bbox(raw_face)
                    assert desc.area_or_length == pytest.approx(ref_p.Mass(), rel=1e-6, abs=1e-6)
                    assert desc.centroid == pytest.approx(
                        ref_p.CentreOfMass().Coord(), abs=1e-5
                    )
                    assert desc.bbox.min_pt == pytest.approx(ref_bb.min_pt, abs=1e-5)
                    assert desc.bbox.max_pt == pytest.approx(ref_bb.max_pt, abs=1e-5)
    finally:
        kernel.close()


# ---------------------------------------------------------------------------
# M2 · Bounded-memory broad-phase, HasErrors fail-closed validation, non-destructive Common
# ---------------------------------------------------------------------------


def test_m2_bounded_memory_broad_phase_and_tiled_face_filter():
    rng = np.random.default_rng(42)
    n = 3000
    centers = rng.uniform(0.0, 1000.0, size=(n, 3))
    mins = centers - 1.0
    maxs = centers + 1.0

    tracemalloc.start()
    try:
        pairs = list(OcctKernel._candidate_body_pairs(mins, maxs, 0.5))
        _, peak_body = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Must stay strictly bounded (quadratic 3000x3000x3 float64 would be 216 MB).
    assert peak_body < 30 * 1024 * 1024
    # Canonical indices with no duplicates.
    assert len(pairs) == len(set(pairs))
    assert all(i < j for i, j in pairs)

    # Tiled face filter on 3000 x 3000 boxes must stay well under 30 MB.
    tracemalloc.start()
    try:
        ai, bi = OcctKernel._tiled_close_box_indices(mins, maxs, mins, maxs, 0.25)
        _, peak_face = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_face < 30 * 1024 * 1024
    assert len(ai) == n and len(bi) == n


def test_m2_validate_fails_closed_on_analyzer_error():
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            box = Part.box(10.0, 10.0, 10.0)

            class FailingAnalyzer:
                SelfInterMode = False
                ArgumentTypeMode = False
                SmallEdgeMode = False
                RebuildFaceMode = False
                TangentMode = False
                MergeVertexMode = False
                MergeEdgeMode = False
                ContinuityMode = False
                CurveOnSurfaceMode = False
                StopOnFirstFaulty = False

                def SetShape1(self, _s):
                    pass

                def SetRunParallel(self, _b):
                    pass

                def Perform(self):
                    pass

                def HasErrors(self):
                    return True

                def HasFaulty(self):
                    return False

            with mock.patch("cad.kernel.occt.BOPAlgo_ArgumentAnalyzer", FailingAnalyzer):
                res_err = kernel.validate(box.shape_id)
                assert res_err.valid is False
                assert any("analyzer error" in issue.lower() for issue in res_err.issues)

            # Error must NOT have been cached as a pass or permanent failure.
            res_ok = kernel.validate(box.shape_id)
            assert res_ok.valid is True
            assert res_ok.is_closed_manifold is True
    finally:
        kernel.close()


# ---------------------------------------------------------------------------
# M3 · Normal worker exit runs atexit and cleanup on success and exception
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel_name", ["occt", "manifold"])
@pytest.mark.parametrize("should_raise", [False, True])
def test_m3_worker_runs_cleanup_on_success_and_exception(
    tmp_path: Path, kernel_name: str, should_raise: bool
):
    marker = tmp_path / f"atexit_{kernel_name}_{should_raise}.txt"
    temp_record = tmp_path / f"tmpdir_{kernel_name}_{should_raise}.txt"
    model = tmp_path / f"cleanup_{kernel_name}_{should_raise}.py"
    model.write_text(
        f"""
import atexit, tempfile
from pathlib import Path
from cad.dsl import Part

_TD = tempfile.TemporaryDirectory()
Path({str(temp_record)!r}).write_text(_TD.name, encoding="utf-8")

def _on_exit():
    Path({str(marker)!r}).write_text("cleaned", encoding="utf-8")

atexit.register(_on_exit)

def build():
    {"raise RuntimeError('boom')" if should_raise else "return Part.box(4, 4, 4)"}
""",
        encoding="utf-8",
    )
    report = build_model(
        model,
        BuildOptions(
            kernel=kernel_name,
            use_cache=False,
            render_views=False,
            cache_root=tmp_path / ".cache",
        ),
    )
    assert report.ok is (not should_raise)
    assert marker.is_file() and marker.read_text(encoding="utf-8") == "cleaned"
    td_path = Path(temp_record.read_text(encoding="utf-8"))
    assert not td_path.exists(), f"TemporaryDirectory {td_path} leaked on exit"


# ---------------------------------------------------------------------------
# M4 · VTK probe cache security/TTL, full lifecycle fallback, and 6-view check
# ---------------------------------------------------------------------------


def test_m4_vtk_probe_cache_security_validation_and_transient_timeout(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.delenv("CAD_FORCE_SOFTWARE_RENDER", raising=False)
    renderer._VTK_PROBE_CACHE.clear()

    key = renderer._vtk_probe_key()
    cache_path = renderer._vtk_probe_cache_path(key)
    assert str(tmp_path / "xdg_cache") in str(cache_path)
    if os.name == "posix":
        mode = stat.S_IMODE(cache_path.parent.stat().st_mode)
        assert (mode & 0o077) == 0, f"Cache dir must be private, got {oct(mode)}"

    # 1. Non-boolean "false" string must be rejected, triggering a real probe.
    cache_path.write_text(
        json.dumps({"key": list(key), "available": "false", "expires_at": time.time() + 3600}),
        encoding="utf-8",
    )
    probe_calls = 0

    def fake_run(*_a, **_kw):
        nonlocal probe_calls
        probe_calls += 1
        return subprocess.CompletedProcess([], 1)

    with mock.patch("cad.runtime.renderer.subprocess.run", side_effect=fake_run):
        assert renderer._vtk_available() is False
        assert probe_calls == 1

    # 2. Transient TimeoutExpired must NOT persist unavailability to disk or memory.
    renderer._invalidate_vtk_probe_cache()
    with mock.patch(
        "cad.runtime.renderer.subprocess.run",
        side_effect=subprocess.TimeoutExpired("python", 10),
    ):
        assert renderer._vtk_available() is False
    assert not cache_path.exists()
    assert key not in renderer._VTK_PROBE_CACHE


def _assert_all_six_tiles_non_blank(sheet_path: Path) -> None:
    img = np.asarray(Image.open(sheet_path).convert("RGB"))
    h, w, _ = img.shape
    header = h // 16
    tw, th = w // 3, (h - header) // 2
    bg = np.array([246, 249, 252], dtype=np.uint8)
    tile_means = []
    for i in range(6):
        r, c = i // 3, i % 3
        # Crop central region of each tile (excluding border/title/axes).
        tile = img[
            header + r * th + th // 6 : header + (r + 1) * th - th // 6,
            c * tw + tw // 6 : (c + 1) * tw - tw // 6,
        ]
        non_bg = np.any(np.abs(tile.astype(int) - bg.astype(int)) > 8, axis=-1)
        assert non_bg.mean() > 0.01, f"Tile {i} appears blank!"
        tile_means.append(tile.mean(axis=(0, 1)))
    # Ensure views are not all identical clones.
    diffs = [np.linalg.norm(tile_means[i] - tile_means[0]) for i in range(1, 6)]
    assert any(d > 0.2 for d in diffs)


def test_m4_vtk_lifecycle_failures_and_parent_abort_recovery(tmp_path: Path, monkeypatch):
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            a = Part.box(20.0, 12.0, 8.0)
            b = Part.cylinder(5.0, 14.0).translate(28.0, 0.0, 0.0)
            bodies = [
                ("box", kernel.tessellate(a.shape_id), (0.5, 0.65, 0.77)),
                ("cyl", kernel.tessellate(b.shape_id), (0.69, 0.60, 0.48)),
            ]
    finally:
        kernel.close()

    # 1. Partial construction failure closes vtkRenderWindow.
    finalized = []

    class FakeWin:
        def SetOffScreenRendering(self, _v):
            pass

        def SetMultiSamples(self, _v):
            pass

        def SetSize(self, _w, _h):
            raise RuntimeError("init failed")

        def Finalize(self):
            finalized.append(True)

    with (
        mock.patch("vtkmodules.vtkRenderingCore.vtkRenderWindow", FakeWin),
        pytest.raises(RuntimeError, match="init failed"),
    ):
        renderer._VtkOffscreen(64, 64)
    assert finalized == [True]

    # 2. Failure during build_static_actors, tile 1 render_static_view, update_static_positions, and close.
    def _make_flaky_plotter(point: str):
        class FlakyPlotter:
            def __init__(self, _w, _h):
                self.tile_calls = 0

            def build_static_actors(self, _scene):
                if point == "build":
                    raise RuntimeError("actor setup failed")
                return ("handles",)

            def update_static_positions(self, _h, _scene):
                if point == "exploded":
                    raise RuntimeError("exploded update failed")

            def render_static_view(self, _h, _scene, _basis, _target, w, h, _zoom):
                self.tile_calls += 1
                if point == "tile1" and self.tile_calls == 2:
                    raise RuntimeError("blank framebuffer")
                arr = np.full((h, w, 3), 246, dtype=np.uint8)
                arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = (
                    60 + 20 * self.tile_calls,
                    90,
                    140,
                )
                return Image.fromarray(arr)

            def close(self):
                if point == "close":
                    raise RuntimeError("teardown failed")

        return FlakyPlotter

    for failure_point in ("build", "tile1", "exploded", "close"):
        out_png = tmp_path / f"sheet_{failure_point}.png"
        invalidated: list[bool] = []
        with (
            mock.patch.object(renderer, "_vtk_available", return_value=True),
            mock.patch.object(renderer, "_VtkOffscreen", _make_flaky_plotter(failure_point)),
            mock.patch.object(
                renderer,
                "_invalidate_vtk_probe_cache",
                side_effect=lambda inv=invalidated: inv.append(True),
            ),
        ):
            renderer.render_contact_sheet(bodies, out_png, title="flaky.py")
        assert invalidated, f"Expected probe cache invalidation on {failure_point}"
        _assert_all_six_tiles_non_blank(out_png)

    # 3. Software backend produces all 6 non-blank tiles cleanly.
    sw_png = tmp_path / "sheet_software.png"
    monkeypatch.setenv("CAD_FORCE_SOFTWARE_RENDER", "1")
    renderer.render_contact_sheet(bodies, sw_png, title="sw.py")
    _assert_all_six_tiles_non_blank(sw_png)
    monkeypatch.delenv("CAD_FORCE_SOFTWARE_RENDER", raising=False)

    # An abort before drawing must not replay model side effects.
    abort_model = tmp_path / "abort_once.py"
    abort_model.write_text("""
import os, signal
from pathlib import Path

def build():
    with Path("calls").open("a") as out:
        out.write("x")
    os.kill(os.getpid(), signal.SIGABRT)
""")
    failed = build_model(
        abort_model, BuildOptions(kernel="manifold", use_cache=False, render_views=True)
    )
    assert [e.code for e in failed.errors] == ["WORKER_FAILED"]
    assert (tmp_path / "calls").read_text() == "x"

    # Simulate an abort inside the draw function on the first attempt only.
    abort_model.write_text("""
import os, signal
from cad.dsl import Part
from cad.runtime import renderer

def build():
    if os.environ.get("CAD_FORCE_SOFTWARE_RENDER") != "1":
        renderer.render_contact_sheet = lambda *a, **kw: os.kill(os.getpid(), signal.SIGABRT)
    return Part.box(10, 8, 6)
""")
    recovered = build_model(
        abort_model,
        BuildOptions(
            kernel="manifold",
            use_cache=False,
            render_views=True,
            cache_root=tmp_path / ".cache",
        ),
    )
    assert recovered.ok, recovered.errors
    assert "contact_sheet" in recovered.artifacts
    _assert_all_six_tiles_non_blank(Path(recovered.artifacts["contact_sheet"]))


def test_hollow_overlap_independent_of_shell_and_argument_order():
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Solid

    kernel = OcctKernel()
    try:
        with build_context(kernel):
            def hollow(inner, outer, cavity_first):
                shell = Part.sphere(outer).cut(Part.sphere(inner))
                shells = _subshapes(kernel._shapes[shell.shape_id], "shell")
                assert len(shells) == 2
                builder = BRep_Builder()
                raw = TopoDS_Solid()
                builder.MakeSolid(raw)
                for item in sorted(shells, key=lambda sh: abs(_props(sh, "solid").Mass()),
                                   reverse=not cavity_first):
                    builder.Add(raw, item)
                sid = kernel._store(raw)
                assert kernel.validate(sid).valid
                return sid

            b = hollow(6, 10, False)
            for first in (False, True):
                a = hollow(4, 8, first)
                for x, y in ((a, b), (b, a)):
                    for tol in (0, 0.1, 2.5):
                        hit, = kernel.interference({"x": x, "y": y}, tol)
                        assert hit.min_distance == pytest.approx(0)
                        assert hit.overlap_volume == pytest.approx(4 * math.pi * (8**3 - 6**3) / 3)
    finally:
        kernel.close()


def test_placed_mesh_noncommuting_locations():
    from cad.dsl import Assembly
    from cad.runtime._worker import _meshes

    assert ARTIFACT_CACHE_VERSION >= 3
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            proto = Part.box(1, 2, 3).translate(10, 0, 0)
            asm = Assembly().add("rotated", proto, mat4_rotate_axis((0, 0, 1), math.pi / 2))
            placed = asm.nodes["rotated"].placed
            config = {"linear": 0.05, "angular": 0.25}
            actual = _meshes(kernel, {"rotated": placed}, config, assembly=asm)[0][1]
            expected = kernel.tessellate(placed.shape_id)
            for field in ("positions", "normals", "edge_positions"):
                np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), atol=1e-6)
            for field in ("edge_seg_ranges", "face_tri_ranges", "indices"):
                np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    finally:
        kernel.close()


def test_dense_candidates_rejected_in_bounded_memory(monkeypatch):
    kernel = OcctKernel()
    try:
        with build_context(kernel):
            sid = Part.box(1, 1, 1).shape_id
            count = 0

            def reject(*args):
                nonlocal count
                count += 1

            monkeypatch.setattr(kernel, "_pair_distance_under_tol", reject)
            n = 650
            parts = {str(i): sid for i in range(n)}
            tracemalloc.start()
            try:
                assert kernel.interference(parts) == []
                assert count == n * (n - 1) // 2
                assert tracemalloc.get_traced_memory()[1] < 4 * 1024**2
            finally:
                tracemalloc.stop()
    finally:
        kernel.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and permissions")
def test_probe_untrusted_cache_memory_only(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    root.write_text("unavailable")
    monkeypatch.setenv("XDG_CACHE_HOME", str(root))
    monkeypatch.delenv("CAD_FORCE_SOFTWARE_RENDER", raising=False)
    monkeypatch.setattr(renderer, "_VTK_PROBE_CACHE", {})
    target = tmp_path / "other"
    target.mkdir(mode=0o755)
    mode = target.stat().st_mode
    monkeypatch.setattr(renderer.tempfile, "gettempdir", lambda: str(tmp_path))
    (tmp_path / f"lathe-vtk-cache-{os.getuid()}").symlink_to(target)
    assert renderer._vtk_probe_cache_dir() is None
    root.unlink()
    root.mkdir()
    directory = root / "lathe"
    directory.symlink_to(target)
    assert renderer._vtk_probe_cache_dir() is None
    with mock.patch.object(renderer.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
        assert renderer._vtk_available()
        assert renderer._vtk_available()
        assert run.call_count == 1
    assert target.stat().st_mode == mode and not list(target.iterdir())
    directory.unlink()
    directory.mkdir(mode=0o700)
    with mock.patch.object(os, "getuid", return_value=os.getuid() + 1):
        assert renderer._vtk_probe_cache_dir() is None


def test_draw_retry_uses_remaining_deadline(tmp_path, monkeypatch):
    from cad.runtime import sandbox

    model = tmp_path / "model.py"
    model.write_text("pass")
    monkeypatch.delenv("CAD_FORCE_SOFTWARE_RENDER", raising=False)
    budgets = []
    now = [100.0]
    def crash(config, result, timeout, env):
        budgets.append(timeout)
        Path(config["draw_marker"]).touch()
        now[0] += 7
        return -6, False

    monkeypatch.setattr(sandbox, "_run_worker_once", crash)
    monkeypatch.setattr(sandbox.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(renderer, "_invalidate_vtk_probe_cache", lambda: None)
    report = build_model(model, BuildOptions(use_cache=False, timeout_s=10))
    assert not report.ok
    assert budgets == [10, 3]
