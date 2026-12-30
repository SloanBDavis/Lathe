"""Selections use entity centroids, with front facing negative Y."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from types import MethodType
from typing import Self

from cad.kernel.protocol import (
    BBox,
    EdgeId,
    EntityDescriptor,
    FaceId,
    ShapeId,
    Vec3,
)

from .context import current_context

Axis = Vec3
X: Axis = (1.0, 0.0, 0.0)
Y: Axis = (0.0, 1.0, 0.0)
Z: Axis = (0.0, 0.0, 1.0)
NEG_X: Axis = (-1.0, 0.0, 0.0)
NEG_Y: Axis = (0.0, -1.0, 0.0)
NEG_Z: Axis = (0.0, 0.0, -1.0)


def _unit(axis: Vec3) -> Vec3:
    norm = math.hypot(*axis)
    if not norm or not math.isfinite(norm):
        raise ValueError("Expected finite nonzero axis")
    return tuple(x / norm for x in axis)


def _single_id(entity: int | EntityDescriptor | EntitySet) -> int:
    if isinstance(entity, EntitySet):
        entity = entity.single()
    if isinstance(entity, EntityDescriptor):
        return entity.id
    if isinstance(entity, int) and not isinstance(entity, bool):
        return entity
    raise TypeError(f"Expected entity handle, descriptor, or singleton selector, got {type(entity).__name__}")


def _resolve_shape(
    bound_shape_id: ShapeId | None, part_or_shape: object | None = None
) -> ShapeId:
    if part_or_shape is not None:
        if hasattr(part_or_shape, "shape_id"):
            return part_or_shape.shape_id
        if isinstance(part_or_shape, int) and not isinstance(part_or_shape, bool):
            return ShapeId(part_or_shape)
        raise TypeError(f"Expected Part or ShapeId, got {type(part_or_shape).__name__}")
    if bound_shape_id is not None:
        return bound_shape_id
    raise ValueError(
        "Topology selector requires a selector bound to a Part "
        "(via part.faces()/part.edges()) or an explicit part argument"
    )


def _resolve_prov_id(
    bound_prov_id: int | None, part_or_shape: object | None = None
) -> int | None:
    if part_or_shape is not None:
        return getattr(part_or_shape, "_prov_id", None)
    return bound_prov_id


class _DualMethod:
    """Dispatch a selector query whether called on the class or on a bound instance."""

    def __init__(self, instance_fn, class_fn):
        self._instance_fn = instance_fn
        self._class_fn = class_fn

    def __get__(self, obj, objtype=None):
        if obj is None:
            return MethodType(self._class_fn, objtype)
        return MethodType(self._instance_fn, obj)


class EntitySet(Sequence[EntityDescriptor]):
    def __init__(
        self,
        entities: Iterable[EntityDescriptor],
        *,
        shape_id: ShapeId | None = None,
        prov_id: int | None = None,
    ):
        self._items = tuple(entities)
        self._shape_id = shape_id
        self._prov_id = prov_id

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]

    def filter(self, predicate: Callable[[EntityDescriptor], bool]) -> Self:
        return type(self)(
            filter(predicate, self), shape_id=self._shape_id, prov_id=self._prov_id
        )

    def sort_by(self, key) -> Self:
        return type(self)(
            sorted(self, key=key), shape_id=self._shape_id, prov_id=self._prov_id
        )

    def first(self) -> EntityDescriptor:
        return self[0]

    def last(self) -> EntityDescriptor:
        return self[-1]

    def single(self) -> EntityDescriptor:
        if len(self) != 1:
            raise ValueError(f"Expected one entity, found {len(self)}")
        return self[0]

    def ids(self) -> list[int]:
        return [e.id for e in self]

    def extreme(self, axis: Vec3, tol: float = 1e-3) -> Self:
        direction = _unit(axis)

        def projection(e):
            return math.sumprod(direction, e.centroid)

        peak = max(map(projection, self), default=0)
        return self.filter(lambda e: projection(e) >= peak - tol)

    def top(self) -> Self:
        return self.extreme(Z)

    def bottom(self) -> Self:
        return self.extreme(NEG_Z)

    def left(self) -> Self:
        return self.extreme(NEG_X)

    def right(self) -> Self:
        return self.extreme(X)

    def front(self) -> Self:
        return self.extreme(NEG_Y)

    def back(self) -> Self:
        return self.extreme(Y)

    def _size(self, choose) -> Self:
        value = choose((e.area_or_length for e in self), default=0)
        return self.filter(lambda e: math.isclose(e.area_or_length, value))

    def largest(self) -> Self:
        return self._size(max)

    def smallest(self) -> Self:
        return self._size(min)

    def area_gt(self, v: float) -> Self:
        return self.filter(lambda e: e.area_or_length > v)

    def area_lt(self, v: float) -> Self:
        return self.filter(lambda e: e.area_or_length < v)

    length_gt = area_gt
    length_lt = area_lt

    def _orientation(self, axis, test) -> Self:
        direction = _unit(axis)
        return self.filter(
            lambda e: (
                e.normal_or_axis is not None
                and test(math.sumprod(direction, _unit(e.normal_or_axis)))
            )
        )

    def parallel_to(self, axis: Vec3, tol: float = 1e-2) -> Self:
        """Match either direction of a line or surface axis, excluding arc normals."""
        return self._orientation(axis, lambda d: abs(d) >= 1 - tol).filter(
            lambda e: e.kind != "edge" or e.geom_type == "line"
        )

    def perpendicular_to(self, axis: Vec3, tol: float = 1e-2) -> Self:
        return self._orientation(axis, lambda d: abs(d) <= tol)

    def normal_to(self, axis: Vec3, tol: float = 1e-2) -> Self:
        return self._orientation(axis, lambda d: d >= 1 - tol)

    def of_type(self, *geom_types: str) -> Self:
        return self.filter(lambda e: e.geom_type in geom_types)

    def planar(self) -> Self:
        return self.of_type("plane")

    def cylindrical(self) -> Self:
        return self.of_type("cylinder")

    def circular(self) -> Self:
        return self.of_type("circle")

    def linear(self) -> Self:
        return self.of_type("line")

    def radius(self, r: float, tol: float = 1e-2) -> Self:
        return self.filter(lambda e: e.radius is not None and abs(e.radius - r) <= tol)

    def near(self, point: Vec3, max_dist: float | None = None) -> Self:
        def distance(e):
            return math.dist(e.centroid, point)

        items = (
            self if max_dist is None else self.filter(lambda e: distance(e) <= max_dist)
        )
        return items.sort_by(distance)

    def in_bbox(self, bbox: BBox) -> Self:
        return self.filter(
            lambda e: all(
                a <= x <= b for a, x, b in zip(bbox.min_pt, e.centroid, bbox.max_pt)
            )
        )

    def _filter_provenance(
        self, attr: str, value: str, *, strict: bool = False
    ) -> Self:
        shape_id = _resolve_shape(self._shape_id)
        if not self._items:
            return type(self)((), shape_id=shape_id, prov_id=self._prov_id)
        ctx = current_context()
        face_info = ctx.face_provenance_info(shape_id, prov_id=self._prov_id)
        if not face_info:
            return type(self)((), shape_id=shape_id, prov_id=self._prov_id)
        inc_map: dict[int, tuple[int, ...]] | None = None
        matched: list[EntityDescriptor] = []
        for entity in self._items:
            if entity.kind == "face":
                ep = face_info.get(entity.id)
                if ep is not None and value in getattr(ep, attr):
                    matched.append(entity)
            elif entity.kind == "edge":
                if inc_map is None:
                    inc_map = ctx._edge_face_ids(shape_id)
                fids = inc_map.get(entity.id, ())
                if not fids:
                    continue
                inc_provs = [face_info.get(fid) for fid in fids]
                if strict:
                    if all(
                        ep is not None and value in getattr(ep, attr)
                        for ep in inc_provs
                    ):
                        matched.append(entity)
                elif any(
                    ep is not None and value in getattr(ep, attr) for ep in inc_provs
                ):
                    matched.append(entity)
            elif entity.kind == "solid":
                solid_faces = getattr(ctx.kernel, "_solid_face_ids", None)
                if solid_faces is None:
                    raise ValueError("Kernel does not support solid face incidence")
                fids = solid_faces(shape_id, entity.id)
                predicate = all if strict else any
                if fids and predicate(
                    fid in face_info and value in getattr(face_info[fid], attr)
                    for fid in fids
                ):
                    matched.append(entity)
        return type(self)(matched, shape_id=shape_id, prov_id=self._prov_id)

    def from_feature(self, name: str, *, strict: bool = False) -> Self:
        """Filter entities originating from feature `name`."""
        return self._filter_provenance("features", name, strict=strict)

    def tagged(self, tag: str, *, strict: bool = False) -> Self:
        """Filter entities carrying semantic `tag`."""
        return self._filter_provenance("tags", tag, strict=strict)


def _face_adjacent_to_instance(
    self: FaceSelector, face_or_part, face=None
) -> FaceSelector:
    if face is None:
        shape_id = _resolve_shape(self._shape_id)
        prov_id = self._prov_id
        target = face_or_part
    else:
        shape_id = _resolve_shape(self._shape_id, face_or_part)
        prov_id = _resolve_prov_id(self._prov_id, face_or_part)
        target = face
    adj = current_context().kernel.adjacent_faces(shape_id, FaceId(_single_id(target)))
    allowed = {f.id for f in self}
    return FaceSelector(
        [f for f in adj if f.id in allowed], shape_id=shape_id, prov_id=prov_id
    )


def _face_adjacent_to_class(
    cls: type[FaceSelector], part, face
) -> FaceSelector:
    shape_id = _resolve_shape(None, part)
    prov_id = _resolve_prov_id(None, part)
    adj = current_context().kernel.adjacent_faces(shape_id, FaceId(_single_id(face)))
    return cls(adj, shape_id=shape_id, prov_id=prov_id)


def _edge_of_face_instance(
    self: EdgeSelector, face_or_part, face=None
) -> EdgeSelector:
    if face is None:
        shape_id = _resolve_shape(self._shape_id)
        prov_id = self._prov_id
        target = face_or_part
    else:
        shape_id = _resolve_shape(self._shape_id, face_or_part)
        prov_id = _resolve_prov_id(self._prov_id, face_or_part)
        target = face
    f_edges = current_context().kernel.face_edges(shape_id, FaceId(_single_id(target)))
    allowed = {e.id for e in self}
    return EdgeSelector(
        [e for e in f_edges if e.id in allowed], shape_id=shape_id, prov_id=prov_id
    )


def _edge_of_face_class(cls: type[EdgeSelector], part, face) -> EdgeSelector:
    shape_id = _resolve_shape(None, part)
    prov_id = _resolve_prov_id(None, part)
    f_edges = current_context().kernel.face_edges(shape_id, FaceId(_single_id(face)))
    return cls(f_edges, shape_id=shape_id, prov_id=prov_id)


def _edge_shared_by_instance(
    self: EdgeSelector, face_a_or_part, face_b_or_face_a, face_b=None
) -> EdgeSelector:
    if face_b is None:
        shape_id = _resolve_shape(self._shape_id)
        prov_id = self._prov_id
        fa, fb = face_a_or_part, face_b_or_face_a
    else:
        shape_id = _resolve_shape(self._shape_id, face_a_or_part)
        prov_id = _resolve_prov_id(self._prov_id, face_a_or_part)
        fa, fb = face_b_or_face_a, face_b
    kernel = current_context().kernel
    edges_a = kernel.face_edges(shape_id, FaceId(_single_id(fa)))
    ids_b = {e.id for e in kernel.face_edges(shape_id, FaceId(_single_id(fb)))}
    allowed = {e.id for e in self}
    return EdgeSelector(
        [e for e in edges_a if e.id in ids_b and e.id in allowed],
        shape_id=shape_id,
        prov_id=prov_id,
    )


def _edge_shared_by_class(
    cls: type[EdgeSelector], part, face_a, face_b
) -> EdgeSelector:
    shape_id = _resolve_shape(None, part)
    prov_id = _resolve_prov_id(None, part)
    kernel = current_context().kernel
    edges_a = kernel.face_edges(shape_id, FaceId(_single_id(face_a)))
    ids_b = {e.id for e in kernel.face_edges(shape_id, FaceId(_single_id(face_b)))}
    return cls(
        [e for e in edges_a if e.id in ids_b], shape_id=shape_id, prov_id=prov_id
    )


def _edge_tangent_chain_instance(
    self: EdgeSelector, seed_edge=None, angle_tol_deg: float = 1.0
) -> EdgeSelector:
    shape_id = _resolve_shape(self._shape_id)
    target = self.single() if seed_edge is None else seed_edge
    chain = current_context().kernel.tangent_edges(
        shape_id,
        EdgeId(_single_id(target)),
        angle_tol_rad=math.radians(angle_tol_deg),
    )
    return EdgeSelector(chain, shape_id=shape_id, prov_id=self._prov_id)


def _edge_tangent_chain_class(
    cls: type[EdgeSelector], part, seed_edge, angle_tol_deg: float = 1.0
) -> EdgeSelector:
    shape_id = _resolve_shape(None, part)
    prov_id = _resolve_prov_id(None, part)
    chain = current_context().kernel.tangent_edges(
        shape_id,
        EdgeId(_single_id(seed_edge)),
        angle_tol_rad=math.radians(angle_tol_deg),
    )
    return cls(chain, shape_id=shape_id, prov_id=prov_id)


class FaceSelector(EntitySet):
    """Faces of a part."""

    adjacent_to = _DualMethod(_face_adjacent_to_instance, _face_adjacent_to_class)

    def adjacent(self) -> FaceSelector:
        """Faces sharing at least one edge with any face in this selection."""
        shape_id = _resolve_shape(self._shape_id)
        kernel = current_context().kernel
        excluded = {f.id for f in self}
        seen: set[int] = set()
        result: list[EntityDescriptor] = []
        for face in self:
            for neighbor in kernel.adjacent_faces(shape_id, FaceId(face.id)):
                if neighbor.id not in excluded and neighbor.id not in seen:
                    seen.add(neighbor.id)
                    result.append(neighbor)
        return FaceSelector(result, shape_id=shape_id, prov_id=self._prov_id)

    def edges(self) -> EdgeSelector:
        """Edges bounding any face in this selection."""
        shape_id = _resolve_shape(self._shape_id)
        kernel = current_context().kernel
        seen: set[int] = set()
        result: list[EntityDescriptor] = []
        for face in self:
            for edge in kernel.face_edges(shape_id, FaceId(face.id)):
                if edge.id not in seen:
                    seen.add(edge.id)
                    result.append(edge)
        return EdgeSelector(result, shape_id=shape_id, prov_id=self._prov_id)


class EdgeSelector(EntitySet):
    """Edges of a part."""

    of_face = _DualMethod(_edge_of_face_instance, _edge_of_face_class)
    shared_by = _DualMethod(_edge_shared_by_instance, _edge_shared_by_class)
    tangent_chain = _DualMethod(
        _edge_tangent_chain_instance, _edge_tangent_chain_class
    )

    def faces(self) -> FaceSelector:
        """Faces incident to any edge in this selection."""
        shape_id = _resolve_shape(self._shape_id)
        kernel = current_context().kernel
        seen: set[int] = set()
        result: list[EntityDescriptor] = []
        for edge in self:
            for face in kernel.edge_faces(shape_id, EdgeId(edge.id)):
                if face.id not in seen:
                    seen.add(face.id)
                    result.append(face)
        return FaceSelector(result, shape_id=shape_id, prov_id=self._prov_id)

    def between_features(self, feature_a: str, feature_b: str) -> EdgeSelector:
        """Select intersection edges whose incident faces include both features."""
        shape_id = _resolve_shape(self._shape_id)
        if not self._items:
            return EdgeSelector((), shape_id=shape_id, prov_id=self._prov_id)
        ctx = current_context()
        face_info = ctx.face_provenance_info(shape_id, prov_id=self._prov_id)
        if not face_info:
            return EdgeSelector((), shape_id=shape_id, prov_id=self._prov_id)
        inc_map = ctx._edge_face_ids(shape_id)
        matched: list[EntityDescriptor] = []
        for edge in self._items:
            fids = inc_map.get(edge.id, ())
            inc_features = [face_info[fid].features for fid in fids if fid in face_info]
            if len(inc_features) < 2:
                continue
            if any(
                feature_a in inc_features[i] and feature_b in inc_features[j]
                for i in range(len(inc_features))
                for j in range(len(inc_features))
                if i != j
            ):
                matched.append(edge)
        return EdgeSelector(matched, shape_id=shape_id, prov_id=self._prov_id)


class SolidSelector(EntitySet):
    """Solids of a part."""
