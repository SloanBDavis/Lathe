from math import pi

import numpy as np
import pytest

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
