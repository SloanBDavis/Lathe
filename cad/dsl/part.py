"""Immutable build-scoped shape handles. Public angles are in degrees."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from inspect import Parameter, signature
from math import radians
from typing import TYPE_CHECKING, Literal

import numpy as np

from cad.kernel.protocol import (
    BBox,
    DistanceResult,
    EntityDescriptor,
    FaceId,
    Kernel,
    MassProperties,
    Mat4,
    Plane,
    ShapeId,
    ValidationResult,
    Vec3,
    mat4_rotate_axis,
    mat4_translate,
)

from .context import current_context
from .selectors import EdgeSelector, FaceSelector, SolidSelector, Z

if TYPE_CHECKING:
    from .sketch import Sketch

_XY = Plane.xy()
Color = tuple[float, float, float]
Selection = Sequence[int | EntityDescriptor]


def _ids(selection: Selection) -> list[int]:
    return [e.id if isinstance(e, EntityDescriptor) else e for e in selection]


def _face(profile: Sketch | FaceId) -> FaceId:
    return profile if isinstance(profile, int) else profile.to_face()


def _kernel():
    return current_context().kernel


def mat4_rotate_axis_deg(
    axis: Vec3, angle_deg: float, origin: Vec3 = (0.0, 0.0, 0.0)
) -> Mat4:
    return mat4_rotate_axis(axis, radians(angle_deg), origin)


def _validate_shape(
    kernel: Kernel, shape: ShapeId, allow_multi_solid: bool
) -> ValidationResult:
    # Manifold still exposes the older validate(shape) signature.
    params = signature(kernel.validate).parameters
    if "allow_multi_solid" not in params and not any(
        p.kind == Parameter.VAR_KEYWORD for p in params.values()
    ):
        check = kernel.validate(shape)
        if not allow_multi_solid and check.solid_count != 1:
            issue = f"Expected 1 connected solid, found {check.solid_count}"
            return replace(check, valid=False, issues=(*check.issues, issue))
        return check
    return kernel.validate(shape, allow_multi_solid=allow_multi_solid)


@dataclass(frozen=True)
class Part:
    shape_id: ShapeId
    name: str = ""
    color: Color | None = None
    allow_multi_solid: bool = False

    @classmethod
    def _new(cls, op: str, shape: ShapeId) -> Part:
        current_context().record_op(op, shape)
        return cls(shape)

    def _modified(self, op: str, shape: ShapeId, tools: Sequence[ShapeId] = ()) -> Part:
        current_context().record_op(op, shape, (self.shape_id, *tools))
        return replace(self, shape_id=shape)

    @classmethod
    def box(
        cls,
        dx: float,
        dy: float,
        dz: float,
        plane: Plane = _XY,
        centered: tuple[bool, bool, bool] = (False, False, False),
    ) -> Part:
        if any(centered):
            frame = Plane.from_normal(plane.origin, plane.normal, plane.x_dir)
            axes = np.array(
                [frame.x_dir, np.cross(frame.normal, frame.x_dir), frame.normal]
            )
            shift = (np.array([dx, dy, dz]) * centered / 2) @ axes
            plane = replace(frame, origin=tuple((frame.origin - shift).tolist()))
        return cls._new("box", _kernel().make_box(dx, dy, dz, plane))

    @classmethod
    def cylinder(
        cls,
        radius: float,
        height: float,
        plane: Plane = _XY,
        centered_z: bool = False,
    ) -> Part:
        if centered_z:
            frame = Plane.from_normal(plane.origin, plane.normal, plane.x_dir)
            plane = replace(
                frame,
                origin=tuple(
                    a - height * n / 2 for a, n in zip(frame.origin, frame.normal)
                ),
            )
        return cls._new("cylinder", _kernel().make_cylinder(radius, height, plane))

    @classmethod
    def cone(cls, r1: float, r2: float, height: float, plane: Plane = _XY) -> Part:
        return cls._new("cone", _kernel().make_cone(r1, r2, height, plane))

    @classmethod
    def sphere(cls, radius: float, center: Vec3 = (0, 0, 0)) -> Part:
        return cls._new("sphere", _kernel().make_sphere(radius, center))

    @classmethod
    def extrude(
        cls, sketch_or_face: Sketch | FaceId, distance: float, symmetric: bool = False
    ) -> Part:
        return cls._new(
            "extrude", _kernel().extrude(_face(sketch_or_face), distance, symmetric)
        )

    @classmethod
    def revolve(
        cls,
        sketch_or_face: Sketch | FaceId,
        axis_origin: Vec3,
        axis_dir: Vec3,
        angle_deg: float = 360.0,
    ) -> Part:
        return cls._new(
            "revolve",
            _kernel().revolve(
                _face(sketch_or_face), axis_origin, axis_dir, radians(angle_deg)
            ),
        )

    @classmethod
    def sweep(cls, profile_sketch: Sketch, path_sketch: Sketch) -> Part:
        return cls._new(
            "sweep", _kernel().sweep(profile_sketch.to_face(), path_sketch.to_wire())
        )

    @classmethod
    def loft(cls, sketches: Sequence[Sketch], ruled: bool = False) -> Part:
        counts = {len(s._holes) for s in sketches}
        if len(counts) > 1:
            raise ValueError("All loft sketches must have the same number of holes")
        kernel = _kernel()
        result = cls._new("loft", kernel.loft([s.to_wire() for s in sketches], ruled))
        for i in range(len(sketches[0]._holes)):
            wires = [kernel.make_wire(s._holes[i], s.plane) for s in sketches]
            result = result.cut(cls._new("loft", kernel.loft(wires, ruled)))
        return result

    @classmethod
    def import_step(cls, path: str) -> dict[str, Part]:
        return {
            name: cls._new("import_step", shape).named(name)
            for name, shape in _kernel().import_step(path).items()
        }

    def _boolean(
        self, op: Literal["union", "cut", "intersect"], others: Sequence[Part]
    ) -> Part:
        tools = [p.shape_id for p in others]
        return self._modified(op, _kernel().boolean(op, self.shape_id, tools), tools)

    def union(self, *others: Part) -> Part:
        return self._boolean("union", others)

    def cut(self, *others: Part) -> Part:
        return self._boolean("cut", others)

    def intersect(self, *others: Part) -> Part:
        return self._boolean("intersect", others)

    __or__ = union
    __sub__ = cut
    __and__ = intersect

    def fillet(self, edges: Selection, radius: float) -> Part:
        return self._modified(
            "fillet", _kernel().fillet(self.shape_id, _ids(edges), radius)
        )

    def chamfer(self, edges: Selection, d1: float, d2: float | None = None) -> Part:
        return self._modified(
            "chamfer", _kernel().chamfer(self.shape_id, _ids(edges), d1, d2)
        )

    def shell(self, open_faces: Selection, thickness: float) -> Part:
        return self._modified(
            "shell", _kernel().shell(self.shape_id, _ids(open_faces), thickness)
        )

    def draft(
        self, faces: Selection, pull_dir: Vec3, angle_deg: float, neutral_plane: Plane
    ) -> Part:
        return self._modified(
            "draft",
            _kernel().draft(
                self.shape_id, _ids(faces), pull_dir, radians(angle_deg), neutral_plane
            ),
        )

    def translate(self, dx: float, dy: float, dz: float) -> Part:
        return self.transform(mat4_translate(dx, dy, dz))

    def rotate(self, axis: Vec3, angle_deg: float, origin: Vec3 = (0, 0, 0)) -> Part:
        return self.transform(mat4_rotate_axis_deg(axis, angle_deg, origin))

    def transform(self, matrix: Mat4) -> Part:
        return self._modified("transform", _kernel().transform(self.shape_id, matrix))

    def mirror(self, plane: Plane) -> Part:
        return self._modified("mirror", _kernel().mirror(self.shape_id, plane))

    def pattern_linear(self, count: int, spacing: Vec3) -> list[Part]:
        if count < 1:
            raise ValueError("Expected positive count")
        return [self] + [
            self.translate(*(i * d for d in spacing)) for i in range(1, count)
        ]

    def pattern_circular(
        self,
        count: int,
        axis_origin: Vec3 = (0, 0, 0),
        axis_dir: Vec3 = Z,
        total_angle_deg: float = 360.0,
    ) -> list[Part]:
        """Include both endpoints for partial arcs and omit the duplicate at 360°."""
        if count < 1:
            raise ValueError("Expected positive count")
        intervals = count if abs(total_angle_deg) == 360 else max(count - 1, 1)
        return [self] + [
            self.rotate(axis_dir, i * total_angle_deg / intervals, axis_origin)
            for i in range(1, count)
        ]

    def faces(self) -> FaceSelector:
        return FaceSelector(_kernel().entities(self.shape_id, "face"))

    def edges(self) -> EdgeSelector:
        return EdgeSelector(_kernel().entities(self.shape_id, "edge"))

    def solids(self) -> SolidSelector:
        return SolidSelector(_kernel().entities(self.shape_id, "solid"))

    def bbox(self) -> BBox:
        return _kernel().bounding_box(self.shape_id)

    def mass_properties(self) -> MassProperties:
        return _kernel().mass_properties(self.shape_id)

    def as_multi_solid(self, allow: bool = True) -> Part:
        return replace(self, allow_multi_solid=allow)

    def validate(self, allow_multi_solid: bool | None = None) -> ValidationResult:
        flag = (
            self.allow_multi_solid if allow_multi_solid is None else allow_multi_solid
        )
        return _validate_shape(_kernel(), self.shape_id, flag)

    def min_distance(self, other: Part) -> DistanceResult:
        return _kernel().min_distance(self.shape_id, other.shape_id)

    def named(self, name: str, color: Color | None = None) -> Part:
        part = replace(self, name=name, color=self.color if color is None else color)
        current_context().named_parts[name] = part
        return part
