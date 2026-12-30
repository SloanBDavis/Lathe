"""Immutable build-scoped open surface/sheet handles for freeform and hybrid surfacing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import radians
from typing import TYPE_CHECKING

from cad.kernel.protocol import (
    BBox,
    CoonsStyle,
    DistanceResult,
    EntityDescriptor,
    FaceId,
    FillingContinuity,
    Mat4,
    OffsetJoin,
    Plane,
    ShapeId,
    Vec3,
    WireId,
    mat4_translate,
)

from .context import current_context
from .part import Part, mat4_rotate_axis_deg
from .selectors import EdgeSelector, FaceSelector

if TYPE_CHECKING:
    from .curves3d import Wire3D
    from .sketch import Sketch

WireLike = "Wire3D | Sketch | WireId"
SupportFaceLike = "FaceId | EntityDescriptor | Surface"


def _kernel():
    return current_context().kernel


def _resolve_wire(wire: Wire3D | Sketch | WireId) -> WireId:
    return wire if isinstance(wire, int) else wire.to_wire()


def _resolve_support_face(face: FaceId | EntityDescriptor | Surface) -> FaceId:
    if isinstance(face, int):
        return FaceId(face)
    if isinstance(face, EntityDescriptor):
        return FaceId(face.id)
    if isinstance(face, Surface):
        faces = _kernel().entities(face.shape_id, "face")
        if len(faces) != 1:
            raise ValueError(
                f"Support surface must contain exactly 1 face, found {len(faces)}"
            )
        return FaceId(faces[0].id)
    raise TypeError(f"Unsupported support face handle: {type(face).__name__}")


@dataclass(frozen=True)
class Surface:
    """Immutable handle to an open sheet (Face or Shell) in the active build context."""

    shape_id: ShapeId
    name: str = ""
    _prov_id: int | None = field(default=None, repr=False, compare=False)

    @classmethod
    def _new(
        cls, op: str, shape: ShapeId, prev: Sequence[ShapeId] = ()
    ) -> Surface:
        node = current_context().record_op(op, shape, prev)
        return cls(shape, _prov_id=node)

    def _modified(self, op: str, shape: ShapeId) -> Surface:
        node = current_context().record_op(
            op, shape, (self.shape_id,), self_prov_ids=(self._prov_id,)
        )
        return replace(self, shape_id=shape, _prov_id=node)

    @classmethod
    def bspline(
        cls,
        poles: Sequence[Sequence[Vec3]],
        *,
        u_degree: int = 3,
        v_degree: int = 3,
        weights: Sequence[Sequence[float]] | None = None,
        u_periodic: bool = False,
        v_periodic: bool = False,
    ) -> Surface:
        shape = _kernel().make_bspline_surface(
            poles,
            u_degree=u_degree,
            v_degree=v_degree,
            weights=weights,
            u_periodic=u_periodic,
            v_periodic=v_periodic,
        )
        return cls._new("bspline_surface", shape)

    @classmethod
    def interpolate(
        cls,
        points: Sequence[Sequence[Vec3]],
        *,
        min_degree: int = 3,
        max_degree: int = 8,
        tolerance: float = 1e-4,
    ) -> Surface:
        shape = _kernel().interpolate_surface(
            points,
            min_degree=min_degree,
            max_degree=max_degree,
            tolerance=tolerance,
        )
        return cls._new("interpolate_surface", shape)

    @classmethod
    def bezier(
        cls,
        poles: Sequence[Sequence[Vec3]],
        *,
        weights: Sequence[Sequence[float]] | None = None,
    ) -> Surface:
        shape = _kernel().make_bezier_surface(poles, weights=weights)
        return cls._new("bezier_surface", shape)

    @classmethod
    def coons(
        cls,
        boundaries: Sequence[Wire3D | Sketch | WireId],
        *,
        style: CoonsStyle = "coons",
    ) -> Surface:
        wires = [_resolve_wire(b) for b in boundaries]
        shape = _kernel().make_coons_surface(wires, style=style)
        return cls._new("coons_surface", shape)

    @classmethod
    def filling(
        cls,
        boundaries: Sequence[Wire3D | Sketch | WireId],
        *,
        continuity: FillingContinuity = "g0",
        support_faces: Sequence[tuple[int, FaceId | EntityDescriptor | Surface]] = (),
        constraint_points: Sequence[Vec3] = (),
        degree: int = 3,
    ) -> Surface:
        wires = [_resolve_wire(b) for b in boundaries]
        resolved_supports = [
            (idx, _resolve_support_face(face)) for idx, face in support_faces
        ]
        shape = _kernel().make_filling_surface(
            wires,
            continuity=continuity,
            support_faces=resolved_supports,
            constraint_points=constraint_points,
            degree=degree,
        )
        return cls._new("filling_surface", shape)

    @classmethod
    def ruled(
        cls,
        wire_a: Wire3D | Sketch | WireId,
        wire_b: Wire3D | Sketch | WireId,
    ) -> Surface:
        shape = _kernel().make_ruled_surface(
            _resolve_wire(wire_a), _resolve_wire(wire_b)
        )
        return cls._new("ruled_surface", shape)

    @classmethod
    def planar(
        cls,
        sketch: Sketch | Wire3D | WireId,
        holes: Sequence[Sketch | Wire3D | WireId] = (),
    ) -> Surface:
        kernel = _kernel()
        hole_wires: list[WireId] = []
        if hasattr(sketch, "_holes"):
            outer = sketch.to_wire()
            hole_wires.extend(
                kernel.make_wire(h, sketch.plane) for h in sketch._holes
            )
        else:
            outer = _resolve_wire(sketch)
        hole_wires.extend(_resolve_wire(h) for h in holes)
        shape = kernel.make_planar_surface(outer, hole_wires)
        return cls._new("planar_surface", shape)

    @classmethod
    def extrude(
        cls,
        wire: Wire3D | Sketch | WireId,
        direction: Vec3,
        distance: float,
    ) -> Surface:
        shape = _kernel().make_extruded_surface(
            _resolve_wire(wire), direction, distance
        )
        return cls._new("extruded_surface", shape)

    @classmethod
    def revolve(
        cls,
        wire: Wire3D | Sketch | WireId,
        axis_origin: Vec3,
        axis_dir: Vec3,
        angle_deg: float = 360.0,
    ) -> Surface:
        shape = _kernel().make_revolved_surface(
            _resolve_wire(wire), axis_origin, axis_dir, radians(angle_deg)
        )
        return cls._new("revolved_surface", shape)

    def thicken(
        self,
        thickness: float,
        *,
        symmetric: bool = False,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-4,
        allow_fallback: bool = True,
    ) -> Part:
        if not isinstance(allow_fallback, bool):
            raise TypeError("allow_fallback must be a bool")
        shape = _kernel().thicken(
            self.shape_id,
            thickness,
            symmetric=symmetric,
            join=join,
            tolerance=tolerance,
            allow_fallback=allow_fallback,
        )
        node = current_context().record_op(
            "thicken", shape, (self.shape_id,), self_prov_ids=(self._prov_id,)
        )
        return Part(shape, _prov_id=node)

    @classmethod
    def sew_to_solid(
        cls,
        surfaces: Sequence[Surface],
        *,
        tolerance: float = 1e-4,
    ) -> Part:
        shape_ids = [s.shape_id for s in surfaces]
        solid_id = _kernel().sew_shapes(
            shape_ids, tolerance=tolerance, make_solid=True
        )
        node = current_context().record_op(
            "sew_to_solid", solid_id, shape_ids, self_prov_ids=[s._prov_id for s in surfaces]
        )
        return Part(solid_id, _prov_id=node)

    @classmethod
    def sew(
        cls,
        surfaces: Sequence[Surface],
        *,
        tolerance: float = 1e-4,
    ) -> Surface:
        shape_ids = [s.shape_id for s in surfaces]
        shell_id = _kernel().sew_shapes(
            shape_ids, tolerance=tolerance, make_solid=False
        )
        node = current_context().record_op(
            "sew", shell_id, shape_ids, self_prov_ids=[s._prov_id for s in surfaces]
        )
        return cls(shell_id, _prov_id=node)

    def area(self) -> float:
        return _kernel().mass_properties(self.shape_id).surface_area

    def bbox(self) -> BBox:
        return _kernel().bounding_box(self.shape_id)

    def faces(self) -> FaceSelector:
        return FaceSelector(
            _kernel().entities(self.shape_id, "face"), shape_id=self.shape_id, prov_id=self._prov_id
        )

    def edges(self) -> EdgeSelector:
        return EdgeSelector(
            _kernel().entities(self.shape_id, "edge"), shape_id=self.shape_id, prov_id=self._prov_id
        )

    def min_distance(self, other: Surface | Part) -> DistanceResult:
        return _kernel().min_distance(self.shape_id, other.shape_id)

    def translate(self, dx: float, dy: float, dz: float) -> Surface:
        return self.transform(mat4_translate(dx, dy, dz))

    def rotate(
        self, axis: Vec3, angle_deg: float, origin: Vec3 = (0.0, 0.0, 0.0)
    ) -> Surface:
        return self.transform(mat4_rotate_axis_deg(axis, angle_deg, origin))

    def transform(self, matrix: Mat4) -> Surface:
        return self._modified("transform", _kernel().transform(self.shape_id, matrix))

    def mirror(self, plane: Plane) -> Surface:
        return self._modified("mirror", _kernel().mirror(self.shape_id, plane))

    def named(self, name: str) -> Surface:
        return replace(self, name=name)
