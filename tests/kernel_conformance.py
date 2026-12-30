"""Shared checks invoked by each backend's pytest module with its kernel factory."""

import itertools
from collections.abc import Callable
from contextlib import closing
from math import dist, pi

import numpy as np
import pytest

from cad.kernel.protocol import (
    BBox,
    Circle2D,
    DistanceResult,
    EntityDescriptor,
    Interference,
    Kernel,
    KernelCapabilities,
    KernelError,
    Line2D,
    MassProperties,
    Plane,
    ShapeId,
    Tessellation,
    ValidationResult,
    WireId,
    compute_entity_signature,
    mat4_multiply,
    mat4_rotate_axis,
    mat4_translate,
)


def run_kernel_conformance_suite(kernel_factory: Callable[[], Kernel]) -> None:
    with closing(kernel_factory()) as kernel:
        caps = kernel.capabilities()
        assert isinstance(caps, KernelCapabilities)
        assert isinstance(caps.name, str) and caps.name.strip()
        assert isinstance(caps.version, str) and caps.version.strip()
        for flag in (
            caps.variable_fillet,
            caps.draft,
            caps.loft_with_guides,
            caps.op_history,
            caps.step_assembly_io,
            caps.usd_brep_native,
        ):
            assert isinstance(flag, bool)

        box = _check_primitives(kernel)
        _check_profiles(kernel)
        _check_transforms(kernel, box)
        _check_pick_map(kernel, box)
        _check_pairs_and_booleans(kernel, box)


def _check_solid(k: Kernel, shape: ShapeId, volume: float) -> MassProperties:
    validation = k.validate(shape)
    assert isinstance(validation, ValidationResult)
    assert validation.valid and validation.is_closed_manifold, validation.issues
    assert validation.solid_count == 1
    mass = k.mass_properties(shape)
    assert isinstance(mass, MassProperties)
    assert mass.volume == pytest.approx(volume, rel=0.01)
    assert mass.surface_area > 0
    assert np.shape(mass.inertia_tensor) == (3, 3)
    assert np.isfinite(mass.inertia_tensor).all()
    return mass


def _check_primitives(k: Kernel) -> ShapeId:
    plane = Plane.xy()
    box = k.make_box(10, 8, 6, plane)
    cases = [
        (box, 480, (0, 0, 0), (10, 8, 6)),
        (k.make_cylinder(4, 6, plane), 96 * pi, (-4, -4, 0), (4, 4, 6)),
        (k.make_cone(4, 2, 6, plane), 56 * pi, (-4, -4, 0), (4, 4, 6)),
        (k.make_sphere(3, (1, 2, 3)), 36 * pi, (-2, -1, 0), (4, 5, 6)),
    ]
    for shape, volume, low, high in cases:
        mass = _check_solid(k, shape, volume)
        bounds = k.bounding_box(shape)
        assert isinstance(bounds, BBox)
        assert bounds.min_pt == pytest.approx(low, rel=0.01, abs=1e-5)
        assert bounds.max_pt == pytest.approx(high, rel=0.01, abs=1e-5)
        if shape == box:
            assert mass.surface_area == pytest.approx(376, rel=0.01)
            assert mass.center_of_mass == pytest.approx((5, 4, 3))
    return box


def _rectangle(
    k: Kernel,
    plane: Plane,
    left: float,
    right: float,
    height: float,
    *,
    cw: bool = False,
) -> WireId:
    corners = [(left, 0), (right, 0), (right, height), (left, height)]
    if cw:
        corners.reverse()
    corners.append(corners[0])
    return k.make_wire([Line2D(a, b) for a, b in itertools.pairwise(corners)], plane)


def _check_profiles(k: Kernel) -> None:
    outer = _rectangle(k, Plane.xy(), 0, 10, 8)
    hole = k.make_wire([Circle2D((5, 4), 2)], Plane.xy())
    face = k.make_face(outer, [hole])
    for symmetric, center_z in [(False, 3), (True, 0)]:
        part = k.extrude(face, 6, symmetric=symmetric)
        mass = _check_solid(k, part, 6 * (80 - 4 * pi))
        assert mass.center_of_mass == pytest.approx((5, 4, center_z), abs=1e-5)

    # CW and CCW 2D outlines must extrude identically along +Plane.normal.
    for plane in (Plane.xy(), Plane.xz(), Plane.yz()):
        ccw_solid = k.extrude(k.make_face(_rectangle(k, plane, 0, 10, 6)), 4)
        cw_solid = k.extrude(k.make_face(_rectangle(k, plane, 0, 10, 6, cw=True)), 4)
        ccw_mass = _check_solid(k, ccw_solid, 240)
        cw_mass = _check_solid(k, cw_solid, 240)
        ccw_bb = k.bounding_box(ccw_solid)
        cw_bb = k.bounding_box(cw_solid)
        assert cw_bb.min_pt == pytest.approx(ccw_bb.min_pt, abs=1e-4)
        assert cw_bb.max_pt == pytest.approx(ccw_bb.max_pt, abs=1e-4)
        for mass in (ccw_mass, cw_mass):
            offset = np.subtract(mass.center_of_mass, plane.origin)
            assert float(np.dot(offset, plane.normal)) == pytest.approx(2.0, abs=1e-4)

    profile = k.make_face(_rectangle(k, Plane.xz(), 2, 5, 6))
    ring = k.revolve(profile, (0, 0, 0), (0, 0, 1), 2 * pi)
    _check_solid(k, ring, pi * (5**2 - 2**2) * 6)
    with pytest.raises(KernelError) as exc:
        k.revolve(profile, (0, 0, 0), (0, 0, 1), 2.5 * pi)
    assert exc.value.code == "INVALID_INPUT"


def _check_transforms(k: Kernel, box: ShapeId) -> None:
    matrix = mat4_multiply(
        mat4_translate(10, 2, 1), mat4_rotate_axis((0, 0, 1), pi / 2)
    )
    moved = k.transform(box, matrix)
    assert _check_solid(k, moved, 480).center_of_mass == pytest.approx((6, 7, 4))
    reflected = k.mirror(moved, Plane.yz(1))
    assert _check_solid(k, reflected, 480).center_of_mass == pytest.approx((-4, 7, 4))

    for bad_matrix in (
        (-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),  # reflection (det=-1)
        (2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1),  # uniform scale
        (1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1),  # shear
    ):
        with pytest.raises(KernelError) as exc:
            k.transform(box, bad_matrix)
        assert exc.value.code == "INVALID_INPUT"


def _check_pairs_and_booleans(k: Kernel, box: ShapeId) -> None:
    for offset, gap, overlap in [(13, 3, 0), (5, 0, 240)]:
        other = k.transform(box, mat4_translate(offset, 0, 0))
        result = k.min_distance(box, other)
        assert isinstance(result, DistanceResult)
        assert result.distance == pytest.approx(gap, abs=1e-6)
        assert dist(result.point_a, result.point_b) == pytest.approx(gap, abs=1e-6)
        # Include separated pairs within the requested clearance.
        (pair,) = k.interference({"a": box, "b": other}, clearance_tol=4)
        assert isinstance(pair, Interference)
        assert {pair.part_a, pair.part_b} == {"a", "b"}
        assert pair.min_distance == pytest.approx(gap, abs=1e-6)
        assert pair.overlap_volume == pytest.approx(overlap, rel=0.01, abs=1e-6)
        if overlap:
            for op, volume in [("union", 720), ("cut", 240), ("intersect", 240)]:
                _check_solid(k, k.boolean(op, box, [other]), volume)

    # Touching boxes (gap=0, overlap=0): ignored at clearance_tol=0, reported at 0.25.
    touching = k.transform(box, mat4_translate(10, 0, 0))
    assert k.interference({"a": box, "b": touching}, clearance_tol=0.0) == []
    (touch_pair,) = k.interference({"a": box, "b": touching}, clearance_tol=0.25)
    assert touch_pair.min_distance == pytest.approx(0.0, abs=1e-6)
    assert touch_pair.overlap_volume == pytest.approx(0.0, abs=1e-6)

    # Near boxes (gap=0.25): ignored at clearance_tol=0.25, reported at 0.5.
    near = k.transform(box, mat4_translate(10.25, 0, 0))
    assert k.interference({"a": box, "b": near}, clearance_tol=0.25) == []
    (near_pair,) = k.interference({"a": box, "b": near}, clearance_tol=0.5)
    assert near_pair.min_distance == pytest.approx(0.25, abs=1e-6)
    assert near_pair.overlap_volume == pytest.approx(0.0, abs=1e-6)

    # Disjoint union fails validate() by default and passes with allow_multi_solid=True.
    disjoint = k.boolean("union", box, [k.transform(box, mat4_translate(30, 0, 0))])
    disjoint_report = k.validate(disjoint)
    assert disjoint_report.valid is False
    assert disjoint_report.solid_count == 2
    disjoint_allowed = k.validate(disjoint, allow_multi_solid=True)
    assert disjoint_allowed.valid is True
    assert disjoint_allowed.solid_count == 2

    # Edge-touching and vertex-touching unions are non-manifold even with allow_multi_solid.
    for dx, dy, dz in [(10, 8, 0), (10, 8, 6)]:
        try:
            touch_union = k.boolean(
                "union", box, [k.transform(box, mat4_translate(dx, dy, dz))]
            )
        except KernelError as err:
            assert err.code == "BOOLEAN_FAILED" and err.op == "boolean"
            evidence = err.details["contact_evidence"]
            assert evidence["solid_count"] == evidence["max_vertex_shell_uses"] == 2
            assert evidence["max_edge_face_uses"] == (0 if dz else 4)
            continue
        assert k.validate(touch_union).is_closed_manifold is False
        assert (
            k.validate(touch_union, allow_multi_solid=True).is_closed_manifold is False
        )

    with pytest.raises(KernelError) as exc:
        k.boolean("union", box, [ShapeId(-1)])
    assert exc.value.code in ("INVALID_INPUT", "BOOLEAN_FAILED")
    assert exc.value.op and exc.value.message


def _check_ranges(ranges: np.ndarray, count: int, total: int) -> None:
    assert ranges.dtype == np.uint32 and ranges.shape == (count, 2)
    cursor = 0
    for start, length in sorted(ranges.tolist()):
        assert start == cursor and length > 0
        cursor += length
    assert cursor == total


def _check_pick_map(k: Kernel, box: ShapeId) -> None:
    mesh = k.tessellate(box)
    assert isinstance(mesh, Tessellation)
    for points in (mesh.positions, mesh.normals, mesh.edge_positions):
        assert points.dtype == np.float32 and points.shape == (len(points), 3)
        assert len(points) and np.isfinite(points).all()
    assert mesh.normals.shape == mesh.positions.shape
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=1e-5)
    assert mesh.indices.dtype == np.uint32 and mesh.indices.shape == (
        len(mesh.indices),
        3,
    )
    assert mesh.indices.max() < len(mesh.positions)
    assert len(mesh.edge_positions) % 2 == 0
    _check_ranges(mesh.face_tri_ranges, len(mesh.faces), len(mesh.indices))
    _check_ranges(mesh.edge_seg_ranges, len(mesh.edges), len(mesh.edge_positions) // 2)

    for kind, mapped in [("face", mesh.faces), ("edge", mesh.edges)]:
        entities = k.entities(box, kind)
        assert isinstance(entities, list) and entities
        assert len(mapped) == len(entities)
        for entity in entities:
            assert isinstance(entity, EntityDescriptor) and entity.kind == kind
            assert entity.area_or_length > 0
            assert isinstance(entity.bbox, BBox)
            assert np.isfinite(
                [entity.bbox.min_pt, entity.bbox.max_pt, entity.centroid]
            ).all()
            for lo, c, hi in zip(
                entity.bbox.min_pt, entity.centroid, entity.bbox.max_pt
            ):
                assert lo - 1e-6 <= c <= hi + 1e-6
            if kind == "face" or entity.normal_or_axis is not None:
                assert np.shape(entity.normal_or_axis) == (3,)
                assert np.linalg.norm(entity.normal_or_axis) == pytest.approx(1)
            assert entity.signature == compute_entity_signature(
                kind,
                entity.geom_type,
                entity.centroid,
                entity.area_or_length,
                entity.normal_or_axis,
                entity.radius,
            )
        signatures = {e.signature for e in entities}
        assert len(signatures) == len(entities)
        assert signatures == {e.signature for e in mapped}
