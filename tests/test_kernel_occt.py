from math import pi

import numpy as np
import pytest
from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCP.gp import gp_Trsf, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_DocumentTool

from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import (
    Arc2D,
    Circle2D,
    KernelError,
    Line2D,
    Plane,
    Spline2D,
    mat4_identity,
    mat4_translate,
)
from tests.kernel_conformance import run_kernel_conformance_suite


def test_conformance():
    run_kernel_conformance_suite(OcctKernel)


@pytest.fixture
def k():
    kernel = OcctKernel()
    yield kernel
    kernel.close()


def test_step_roundtrip(k, tmp_path):
    parts = {
        "mount plate": (k.make_box(10, 8, 4, Plane.xy()), mat4_identity()),
        "pin": (k.make_cylinder(2, 6, Plane.xy()), mat4_translate(20, 0, 1)),
    }
    path = tmp_path / "nested" / "parts.step"
    k.export_step(parts, str(path))
    loaded = k.import_step(str(path))
    assert loaded.keys() == parts.keys()
    for name, part in loaded.items():
        assert k.validate(part).valid
        assert k.mass_properties(part).volume == pytest.approx(
            k.mass_properties(parts[name][0]).volume, rel=0.001
        )
    assert k.mass_properties(loaded["pin"]).center_of_mass == pytest.approx(
        (20, 0, 4), abs=1e-6
    )


def _face_ids(k, shape):
    return {f.id for f in k.entities(shape, "face")}


def _check_history(k, result, sources):
    assert k.validate(result).valid
    history = k.last_face_history()
    assert history and history.keys() == _face_ids(k, result)
    assert all(ids and set(ids) <= sources for ids in history.values())
    return history


@pytest.mark.parametrize("feature", ["fillet", "chamfer", "asymmetric"])
def test_edge_modifiers(k, feature):
    box = k.make_box(10, 10, 10, Plane.xy())
    edge = k.entities(box, "edge")[0].id
    if feature == "fillet":
        result = k.fillet(box, [edge], 2)
        removed = 10 * (4 - pi)
    else:
        d2 = 1 if feature == "asymmetric" else None
        result = k.chamfer(box, [edge], 2, d2)
        removed = 10 * (d2 or 2)
    history = _check_history(k, result, _face_ids(k, box))
    assert any(len(ids) == 2 for ids in history.values())
    assert k.mass_properties(result).volume == pytest.approx(1000 - removed)


@pytest.mark.parametrize("opened", [True, False])
def test_shell(k, opened):
    box = k.make_box(10, 10, 10, Plane.xy())
    top = max(k.entities(box, "face"), key=lambda f: f.centroid[2])
    result = k.shell(box, [top.id] if opened else [], 1)
    _check_history(k, result, _face_ids(k, box))
    assert k.mass_properties(result).volume == pytest.approx(
        1000 - 64 * (9 if opened else 8)
    )


def test_draft(k):
    box = k.make_box(10, 10, 10, Plane.xy())
    side = max(k.entities(box, "face"), key=lambda f: f.centroid[0])
    result = k.draft(box, [side.id], (0, 0, 1), pi / 36, Plane.xy())
    _check_history(k, result, _face_ids(k, box))
    assert abs(1000 - k.mass_properties(result).volume) == pytest.approx(
        500 * np.tan(pi / 36)
    )


def test_loft_and_sweep(k):
    lower = k.make_face(k.make_wire([Circle2D((0, 0), 2)], Plane.xy()))
    upper = k.make_wire([Circle2D((0, 0), 4)], Plane.xy(6))
    path = k.make_wire([Line2D((0, 0), (0, 6))], Plane.xz())
    for shape, volume in [
        (k.loft([lower, upper]), 56 * pi),
        (k.loft([lower, upper], True), 56 * pi),
        (k.sweep(lower, path), 24 * pi),
    ]:
        assert k.validate(shape).valid
        assert k.mass_properties(shape).volume == pytest.approx(volume, rel=1e-5)


def test_arc_spline_and_extrusion_history(k):
    arc = Arc2D((2, 0), (0, 2), (-2, 0))
    wire = k.make_wire([arc, Spline2D([(-2, 0), (0, 0), (2, 0)])], Plane.yz(3))
    face = k.make_face(wire)
    solid = k.extrude(face, 5, symmetric=True)
    _check_history(k, solid, {face})
    assert k.mass_properties(solid).volume == pytest.approx(10 * pi)
    assert k.bounding_box(solid).center == pytest.approx((3, 0, 1), abs=1e-6)


def test_boolean_and_transform_history(k):
    box = k.make_box(10, 10, 10, Plane.xy())
    tool = k.make_cylinder(2, 12, Plane.xy(-1))
    moved = k.transform(tool, mat4_translate(5, 5, 0))
    _check_history(k, moved, _face_ids(k, tool))
    result = k.boolean("cut", box, [moved])
    history = _check_history(k, result, _face_ids(k, box) | _face_ids(k, moved))
    bore = next(f for f in k.entities(result, "face") if f.geom_type == "cylinder")
    assert bore.radius == pytest.approx(2)
    assert set(history[bore.id]) <= _face_ids(k, moved)
    assert len(k.entities(result, "solid")) == 1
    assert len(k.entities(box, "vertex")) == 8


def test_outward_mesh_and_edge_ranges(k):
    shape = k.make_cylinder(3, 8, Plane.xy())
    mesh = k.tessellate(shape)
    a, b, c = mesh.positions[mesh.indices].transpose(1, 0, 2)
    winding = np.cross(b - a, c - a)
    assert np.all(np.sum(winding * mesh.normals[mesh.indices[:, 0]], axis=1) > 0)
    assert np.all(np.sum((mesh.positions - (0, 0, 4)) * mesh.normals, axis=1) > 0)
    for edge, (start, count) in zip(mesh.edges, mesh.edge_seg_ranges, strict=True):
        points = mesh.edge_positions[2 * start : 2 * (start + count)]
        if edge.geom_type == "circle":
            np.testing.assert_allclose(points[:, 2], edge.centroid[2])
            np.testing.assert_allclose(
                np.linalg.norm(points[:, :2], axis=1), 3, atol=1e-6
            )


def test_normalized_errors(k, tmp_path):
    box = k.make_box(10, 10, 10, Plane.xy())
    edge = k.entities(box, "edge")[0].id
    path = tmp_path / "invalid.step"
    path.write_text("invalid STEP data")
    far = k.transform(box, mat4_translate(20, 0, 0))
    for code, fn, args in [
        ("INVALID_INPUT", k.make_box, (0, 1, 2, Plane.xy())),
        ("INVALID_INPUT", k.make_wire, ([Line2D((0, 0), (0, 0))], Plane.xy())),
        (
            "INVALID_INPUT",
            k.make_wire,
            ([Line2D((0, 0), (1, 0)), Line2D((2, 0), (3, 0))], Plane.xy()),
        ),
        ("FILLET_FAILED", k.fillet, (box, [edge], 100)),
        ("BOOLEAN_FAILED", k.boolean, ("intersect", box, [far])),
        ("IO_ERROR", k.import_step, (str(path),)),
        ("IO_ERROR", k.import_step, (str(tmp_path / "missing.step"),)),
    ]:
        with pytest.raises(KernelError) as exc:
            fn(*args)
        assert exc.value.code == code
        assert exc.value.op == fn.__name__ and exc.value.message


def test_close_invalidates_handles(k):
    shape = k.make_box(1, 1, 1, Plane.xy())
    k.transform(shape, mat4_identity())
    k.close()
    assert k.last_face_history() is None
    assert k.make_box(1, 1, 1, Plane.xy()) != shape
    with pytest.raises(KernelError):
        k.validate(shape)


def test_fillet_corner_history(k):
    box = k.make_box(10, 10, 10, Plane.xy())
    rounded = k.fillet(box, [e.id for e in k.entities(box, "edge")], 1)
    history = _check_history(k, rounded, _face_ids(k, box))
    assert sum(len(ids) == 3 for ids in history.values()) == 8


def test_collapsed_shell(k):
    box = k.make_box(10, 10, 10, Plane.xy())
    top = max(k.entities(box, "face"), key=lambda f: f.centroid[2])
    with pytest.raises(KernelError) as exc:
        k.shell(box, [top.id], 5)
    assert exc.value.code == "SHELL_FAILED"


def test_closed_spline(k):
    curve = Spline2D([(0, 0), (2, 2), (4, 0), (2, -2)], closed=True)
    face = k.make_face(k.make_wire([curve], Plane.xy()))
    shape = k.extrude(face, 2)
    assert k.validate(shape).valid
    assert any(edge.geom_type == "bspline" for edge in k.entities(shape, "edge"))


def test_pocket_floor_orientation_and_history(k):
    box = k.make_box(20, 20, 10, Plane.xy())
    cutter = k.transform(k.make_box(10, 10, 10, Plane.xy(5)), mat4_translate(5, 5, 0))
    bottom = min(k.entities(cutter, "face"), key=lambda f: f.centroid[2])
    pocket = k.boolean("cut", box, [cutter])
    floor = next(
        f
        for f in k.entities(pocket, "face")
        if f.centroid == pytest.approx((10, 10, 5))
    )
    assert floor.normal_or_axis == pytest.approx((0, 0, 1))
    assert floor.id != bottom.id
    assert k.last_face_history()[floor.id] == (bottom.id,)
    bounds = k.bounding_box(k.extrude(floor.id, 2))
    assert (bounds.min_pt[2], bounds.max_pt[2]) == pytest.approx((5, 7))


def test_closed_outward_shell(k):
    box = k.make_box(20, 20, 10, Plane.xy())
    result = k.shell(box, [], -1)
    history = _check_history(k, result, _face_ids(k, box))
    assert k.mass_properties(result).volume == pytest.approx(1761.27, abs=0.01)
    for face in k.entities(result, "face"):
        # Rounded edges and corners come from two and three box faces.
        assert (
            len(history[face.id])
            == {"plane": 1, "cylinder": 2, "sphere": 3}[face.geom_type]
        )


def test_validate_partitioned_shell(k):
    # Split the sides at the partition so its four edges each have three uses.
    sewing = BRepBuilderAPI_Sewing()
    sewing.SetNonManifoldMode(True)
    for z in (0, 5):
        half = k.make_box(20, 20, 5, Plane.xy(z))
        for face in k.entities(half, "face"):
            if z == 5 and face.normal_or_axis[2] < 0:
                continue  # Keep just one copy of the partition.
            sewing.Add(k._faces[face.id])
    sewing.Perform()
    report = k.validate(k._store(sewing.SewedShape()))
    assert not report.valid and not report.is_closed_manifold
    assert any("3 face uses" in issue for issue in report.issues)


def test_validate_inverted_solid(k):
    box = k.make_box(20, 20, 10, Plane.xy())
    report = k.validate(k._store(k._shapes[box].Reversed()))
    assert not report.valid
    assert any("Inverted" in issue for issue in report.issues)


def test_step_component_names(k, tmp_path):
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    assembly = tool.NewShape()
    box = k.make_box(20, 20, 10, Plane.xy())
    prototype = tool.AddShape(k._shapes[box], False)
    TDataStd_Name.Set_s(prototype, TCollection_ExtendedString("bolt", True))
    for name, dx in [("bolt_left", 0), ("bolt_right", 50)]:
        tr = gp_Trsf()
        tr.SetTranslation(gp_Vec(dx, 0, 0))
        component = tool.AddComponent(assembly, prototype, TopLoc_Location(tr))
        TDataStd_Name.Set_s(component, TCollection_ExtendedString(name, True))
    tool.UpdateAssemblies()
    path = tmp_path / "assembly.step"
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    assert writer.Transfer(doc)
    assert writer.Write(str(path)) == IFSelect_RetDone
    loaded = k.import_step(str(path))
    assert loaded.keys() == {"bolt_left", "bolt_right"}
    assert k.bounding_box(loaded["bolt_right"]).center == pytest.approx((60, 10, 5))


@pytest.mark.parametrize(
    "origin, direction",
    [
        ((0, 0, 0), (np.nan, 0, 1)),
        ((0, np.inf, 0), (0, 0, 1)),
        ((0, 0, 0), (0, 0, 0)),
    ],
)
def test_revolve_invalid_axis(k, origin, direction):
    profile = k.make_face(k.make_wire([Circle2D((4, 0), 1)], Plane.xz()))
    with pytest.raises(KernelError) as exc:
        k.revolve(profile, origin, direction, pi / 2)
    assert exc.value.code == "INVALID_INPUT" and exc.value.op == "revolve"


@pytest.mark.parametrize("distance", [9.0, -9.0])
def test_lug_cw_vs_ccw_winding_extrudes_along_plane_normal(k, distance):
    plane = Plane((5.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    ccw = [(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)]
    cw = list(reversed(ccw))
    hole = k.make_wire([Circle2D((5.0, 3.0), 1.5)], plane)

    expected_min_x = 5.0 if distance > 0 else 5.0 + distance
    expected_max_x = 5.0 + distance if distance > 0 else 5.0
    expected_vol = abs(distance) * (60.0 - pi * 1.5**2)

    for pts in (ccw, cw):
        outer = k.make_wire(
            [Line2D(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))], plane
        )
        face = k.make_face(outer, [hole])
        solid = k.extrude(face, distance)
        assert k.validate(solid).valid
        bb = k.bounding_box(solid)
        assert bb.min_pt[0] == pytest.approx(expected_min_x, abs=1e-5)
        assert bb.max_pt[0] == pytest.approx(expected_max_x, abs=1e-5)
        assert k.mass_properties(solid).volume == pytest.approx(expected_vol, rel=1e-4)


def test_3d_brep_face_extrusion_uses_outward_normal(k):
    box = k.make_box(20, 20, 10, Plane.xy())
    bottom = min(k.entities(box, "face"), key=lambda f: f.centroid[2])
    assert bottom.normal_or_axis == pytest.approx((0, 0, -1))
    bot_ext = k.extrude(bottom.id, 2.0)
    assert k.validate(bot_ext).valid
    bot_bb = k.bounding_box(bot_ext)
    assert (bot_bb.min_pt[2], bot_bb.max_pt[2]) == pytest.approx((-2.0, 0.0), abs=1e-5)

    left = min(k.entities(box, "face"), key=lambda f: f.centroid[0])
    assert left.normal_or_axis == pytest.approx((-1, 0, 0))
    left_ext = k.extrude(left.id, 2.0)
    assert k.validate(left_ext).valid
    left_bb = k.bounding_box(left_ext)
    assert (left_bb.min_pt[0], left_bb.max_pt[0]) == pytest.approx(
        (-2.0, 0.0), abs=1e-5
    )

    cutter = k.transform(k.make_box(10, 10, 10, Plane.xy(5)), mat4_translate(5, 5, 0))
    pocket = k.boolean("cut", box, [cutter])
    floor = next(
        f
        for f in k.entities(pocket, "face")
        if f.centroid == pytest.approx((10, 10, 5))
    )
    floor_ext = k.extrude(floor.id, 2.0)
    assert k.validate(floor_ext).valid
    floor_bb = k.bounding_box(floor_ext)
    assert (floor_bb.min_pt[2], floor_bb.max_pt[2]) == pytest.approx(
        (5.0, 7.0), abs=1e-5
    )


def test_validate_multi_solid_disjoint_and_split_bar(k):
    b1 = k.make_box(10, 10, 10, Plane.xy())
    b2 = k.transform(k.make_box(10, 10, 10, Plane.xy()), mat4_translate(30, 0, 0))
    disjoint = k.boolean("union", b1, [b2])
    rep = k.validate(disjoint)
    assert not rep.valid and rep.solid_count == 2
    assert any("Expected 1 connected solid, found 2" in issue for issue in rep.issues)
    rep_opt_in = k.validate(disjoint, allow_multi_solid=True)
    assert rep_opt_in.valid and rep_opt_in.is_closed_manifold
    assert rep_opt_in.solid_count == 2

    bar = k.make_box(30, 10, 10, Plane.xy())
    cutter = k.transform(
        k.make_box(4, 20, 20, Plane.xy(-5)), mat4_translate(13, -5, 0)
    )
    split = k.boolean("cut", bar, [cutter])
    split_rep = k.validate(split)
    assert not split_rep.valid and split_rep.solid_count == 2
    assert k.validate(split, allow_multi_solid=True).valid


@pytest.mark.parametrize(
    "offset,expected_issue",
    [
        ((10, 10, 0), "Non-manifold edge"),
        ((10, 10, 10), "Non-manifold vertex"),
    ],
)
def test_validate_non_manifold_edge_and_vertex_touch(k, offset, expected_issue):
    b1 = k.make_box(10, 10, 10, Plane.xy())
    b2 = k.transform(b1, mat4_translate(*offset))
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

    with pytest.raises(KernelError) as exc:
        k.boolean("union", b1, [b2])
    assert exc.value.code == "BOOLEAN_FAILED"
    # Exercise validation independently on the rejected native shape.
    union = k._store(BRepAlgoAPI_Fuse(k._shapes[b1], k._shapes[b2]).Shape())
    for allow_multi in (False, True):
        rep = k.validate(union, allow_multi_solid=allow_multi)
        assert not rep.valid and not rep.is_closed_manifold
        assert any(expected_issue in issue for issue in rep.issues)


def test_validate_self_intersecting_sweep(k):
    bad_sweep = k.sweep(
        k.make_face(k.make_wire([Circle2D((0, 0), 10.0)], Plane.xz())),
        k.make_wire([Arc2D((0, 0), (3, 3), (6, 0))], Plane.xy()),
    )
    rep = k.validate(bad_sweep)
    assert not rep.valid
    assert any("Self-intersecting" in issue for issue in rep.issues)

    good_sweep = k.sweep(
        k.make_face(k.make_wire([Circle2D((0, 0), 1.0)], Plane.xz())),
        k.make_wire([Arc2D((0, 0), (5, 5), (10, 0))], Plane.xy()),
    )
    assert k.validate(good_sweep).valid


@pytest.mark.parametrize(
    "matrix",
    [
        (-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),
        (1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),
        (2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1),
        (1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),
    ],
)
def test_transform_rejects_non_rigid_and_reflection(k, matrix):
    box = k.make_box(10, 10, 10, Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.transform(box, matrix)
    assert exc.value.code == "INVALID_INPUT" and exc.value.op == "transform"


@pytest.mark.parametrize("angle_rad", [2.5 * pi, -2.5 * pi])
def test_revolve_rejects_angle_over_two_pi(k, angle_rad):
    profile = k.make_face(k.make_wire([Circle2D((4, 0), 1)], Plane.xz()))
    with pytest.raises(KernelError) as exc:
        k.revolve(profile, (0, 0, 0), (0, 0, 1), angle_rad)
    assert exc.value.code == "INVALID_INPUT" and exc.value.op == "revolve"


def test_interference_boundary_and_skips_boolean_when_separated(k, monkeypatch):
    import cad.kernel.occt as occt_mod

    b1 = k.make_box(10, 10, 10, Plane.xy())
    touching = k.transform(b1, mat4_translate(10, 0, 0))
    assert k.interference({"a": b1, "b": touching}, clearance_tol=0.0) == []
    (pair,) = k.interference({"a": b1, "b": touching}, clearance_tol=0.25)
    assert pair.min_distance == pytest.approx(0.0, abs=1e-6)
    assert pair.overlap_volume == pytest.approx(0.0, abs=1e-6)

    near = k.transform(b1, mat4_translate(10.25, 0, 0))
    calls = []
    real_common = occt_mod.BRepAlgoAPI_Common

    def spy_common(*args, **kwargs):
        calls.append(args)
        return real_common(*args, **kwargs)

    monkeypatch.setattr(occt_mod, "BRepAlgoAPI_Common", spy_common)
    assert k.interference({"a": b1, "b": near}, clearance_tol=0.25) == []
    (near_pair,) = k.interference({"a": b1, "b": near}, clearance_tol=0.5)
    assert near_pair.min_distance == pytest.approx(0.25, abs=1e-6)
    assert near_pair.overlap_volume == pytest.approx(0.0, abs=1e-6)
    assert calls == []


def test_min_distance_and_interference_full_containment_compounds(k):
    def box(x, y, z, w, h, d):
        return k.transform(k.make_box(w, h, d, Plane.xy()), mat4_translate(x, y, z))

    a = k.boolean("union", box(0, 0, 0, 10, 10, 10), [box(9, 0, 0, 10, 10, 10)])
    b = k.boolean("union", box(2, 2, 2, 2, 2, 2), [box(3, 2, 2, 2, 2, 2)])
    assert k.validate(a).valid and k.validate(a).solid_count == 1
    assert k.validate(b).valid and k.validate(b).solid_count == 1

    for first, second in ((a, b), (b, a)):
        dist = k.min_distance(first, second)
        assert dist.distance == pytest.approx(0.0, abs=1e-6)
        assert dist.point_a == pytest.approx(dist.point_b, abs=1e-6)
        for tol in (0.0, 3.0):
            (hit,) = k.interference({"first": first, "second": second}, clearance_tol=tol)
            assert hit.min_distance == pytest.approx(0.0, abs=1e-6)
            assert hit.overlap_volume == pytest.approx(12.0, abs=1e-5)


def test_validate_single_shell_bridged_pinch_vertex_and_controls(k):
    def box(x, y, z, w, h, d):
        return k.transform(k.make_box(w, h, d, Plane.xy()), mat4_translate(x, y, z))

    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

    boxes = [
        box(0, 0, 0, 10, 10, 10),
        box(10, 10, 10, 10, 10, 10),
        box(1, 1, 1, 3, 3, 15),
        box(1, 1, 13, 14, 14, 3),
    ]
    # Recovery rejects the non-manifold union (disconnected vertex face fan),
    # so exercise validation independently on the native fused shape.
    with pytest.raises(KernelError) as exc:
        k.boolean("union", boxes[0], boxes[1:])
    assert exc.value.code == "BOOLEAN_FAILED"
    fused = k._shapes[boxes[0]]
    for b in boxes[1:]:
        fused = BRepAlgoAPI_Fuse(fused, k._shapes[b]).Shape()
    bridged = k._store(fused)
    for allow_multi in (False, True):
        rep = k.validate(bridged, allow_multi_solid=allow_multi)
        assert not rep.valid and not rep.is_closed_manifold
        assert rep.solid_count == 1
        assert any("Non-manifold vertex" in issue for issue in rep.issues)

    # Seam and degenerate-pole controls remain valid and closed.
    for control in (
        k.make_sphere(5.0, (0, 0, 0)),
        k.make_cylinder(3.0, 8.0, Plane.xy()),
        k.make_cone(3.0, 0.0, 8.0, Plane.xy()),
    ):
        rep = k.validate(control)
        assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
