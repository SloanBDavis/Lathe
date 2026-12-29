from dataclasses import FrozenInstanceError
from math import pi
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import cad.kernel as registry
from cad.kernel.protocol import (
    Arc2D,
    BBox,
    Circle2D,
    Curve2D,
    EdgeId,
    EntityDescriptor,
    FaceId,
    Interference,
    InterferenceResult,
    KernelError,
    Line2D,
    Plane,
    ShapeId,
    Spline2D,
    Tessellation,
    TessellationMesh,
    WireId,
    compute_entity_signature,
    mat4_apply_point,
    mat4_identity,
    mat4_multiply,
    mat4_rotate_axis,
    mat4_translate,
)


def test_handles_and_aliases():
    for handle in (ShapeId, FaceId, EdgeId, WireId):
        assert handle.__supertype__ is int
        assert handle(7) == 7
    assert InterferenceResult is Interference
    assert TessellationMesh is Tessellation


def test_curves():
    a, b, c = (0, 0), (1, 1), (2, 0)
    spline = Spline2D([a, b, c])
    assert not spline.closed
    for curve in (Line2D(a, c), Arc2D(a, b, c), Circle2D(b, 2), spline):
        assert isinstance(curve, Curve2D)


def test_descriptor():
    bounds = BBox((-2, 1, 0), (6, 3, 0))
    assert bounds.size == (8, 2, 0)
    assert bounds.center == (2, 2, 0)
    face = EntityDescriptor(1, "face", "plane", bounds, bounds.center, 16)
    assert face.normal_or_axis is None and face.radius is None and face.signature == ""
    with pytest.raises(FrozenInstanceError):
        face.signature = "changed"


@pytest.mark.parametrize(
    "plane,origin,normal,x_dir",
    [
        (Plane.xy(3), (0, 0, 3), (0, 0, 1), (1, 0, 0)),
        (Plane.xz(2), (0, 2, 0), (0, -1, 0), (1, 0, 0)),
        (Plane.yz(1), (1, 0, 0), (1, 0, 0), (0, 1, 0)),
    ],
)
def test_planes(plane, origin, normal, x_dir):
    assert plane == Plane(origin, normal, x_dir)
    assert Plane.from_normal(origin, normal) == plane


def test_plane_projects_direction():
    plane = Plane.from_normal((1, 2, 3), (1, 2, 3), (3, 4, 5))
    assert np.linalg.norm(plane.normal) == pytest.approx(1)
    assert np.linalg.norm(plane.x_dir) == pytest.approx(1)
    assert np.dot(plane.normal, plane.x_dir) == pytest.approx(0)
    with pytest.raises(ValueError):
        Plane.from_normal((0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        Plane.from_normal((0, 0, 0), (1, 2, 3), (2, 4, 6))


def test_signature_quantization():
    signature = compute_entity_signature("face", "plane", (0, 1, 2), 8, (0, 0, 1))
    noisy = ("face", "plane", (-0.0001, 1.0001, 2.0), 8.0001, (-0.0, 0.0, 1.0))
    assert signature == compute_entity_signature(*noisy)
    assert signature != compute_entity_signature(*noisy, precision=4)
    assert int(signature, 16) >= 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", "face"),
        ("geom_type", "ellipse"),
        ("centroid", (0, 1, 3)),
        ("area_or_length", 9),
        ("normal_or_axis", (0, 0, -1)),
        ("radius", None),
    ],
)
def test_signature_fields(field, value):
    args = {
        "kind": "edge",
        "geom_type": "circle",
        "centroid": (0, 1, 2),
        "area_or_length": 8,
        "normal_or_axis": (0, 0, 1),
        "radius": 2,
    }
    assert compute_entity_signature(**args) != compute_entity_signature(
        **(args | {field: value})
    )


def test_matrix_conventions():
    t = mat4_translate(3, 4, 5)
    assert t == (1, 0, 0, 3, 0, 1, 0, 4, 0, 0, 1, 5, 0, 0, 0, 1)
    assert mat4_multiply(mat4_identity(), t) == t
    r = mat4_rotate_axis((0, 0, 2), pi / 2)
    assert mat4_apply_point(mat4_multiply(t, r), (2, 1, 3)) == pytest.approx((2, 6, 8))
    assert mat4_apply_point(mat4_multiply(r, t), (2, 1, 3)) == pytest.approx((-5, 5, 8))


def test_rotation_about_offset_axis():
    r = mat4_rotate_axis((1, 1, 1), 2 * pi / 3, (3, 2, 1))
    assert mat4_apply_point(r, (4, 2, 1)) == pytest.approx((3, 3, 1))
    with pytest.raises(ValueError):
        mat4_rotate_axis((0, 0, 0), pi)


def test_error():
    ids = [2, 3]
    error = KernelError("FILLET_FAILED", "fillet", "bad radius", ids)
    ids.clear()
    assert (error.code, error.op, error.message) == (
        "FILLET_FAILED",
        "fillet",
        "bad radius",
    )
    assert error.entity_ids == (2, 3)
    assert str(error) == "[FILLET_FAILED] fillet: bad radius"


def test_lazy_builtins(monkeypatch):
    load = Mock(return_value=SimpleNamespace(OcctKernel=object))
    monkeypatch.setattr(registry.importlib, "import_module", load)
    assert {"occt", "manifold", "smlib", "rust_brep"} <= set(registry.list_kernels())
    with pytest.raises(KeyError):
        registry.get_kernel("missing")
    load.assert_not_called()
    first = registry.get_kernel()
    load.assert_called_once_with("cad.kernel.occt")
    assert first is not registry.get_kernel("occt")


def test_custom_factory(monkeypatch):
    monkeypatch.setattr(registry, "_factories", {})
    registry.register_kernel("custom", object)
    assert "custom" in registry.list_kernels()
    assert registry.get_kernel("custom") is not registry.get_kernel("custom")
