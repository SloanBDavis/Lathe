"""Selections use entity centroids, with front facing negative Y."""

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Self

from cad.kernel.protocol import BBox, EntityDescriptor, Vec3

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


class EntitySet(Sequence[EntityDescriptor]):
    def __init__(self, entities: Iterable[EntityDescriptor]):
        self._items = tuple(entities)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]

    def filter(self, predicate: Callable[[EntityDescriptor], bool]) -> Self:
        return type(self)(filter(predicate, self))

    def sort_by(self, key) -> Self:
        return type(self)(sorted(self, key=key))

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


class FaceSelector(EntitySet):
    """Faces of a part."""


class EdgeSelector(EntitySet):
    """Edges of a part."""


class SolidSelector(EntitySet):
    """Solids of a part."""
