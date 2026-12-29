"""A single outer wire and optional inner wires in local plane coordinates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Self

from cad.kernel.protocol import (
    Arc2D,
    Circle2D,
    Curve2D,
    FaceId,
    Line2D,
    Plane,
    Spline2D,
    Vec3,
    WireId,
)

from .context import current_context
from .part import Part

Point = tuple[float, float]


class Sketch:
    def __init__(self, plane: Plane | None = None):
        self.plane = plane or Plane.xy()
        self._curves: list[Curve2D] = []
        self._holes: list[tuple[Curve2D, ...]] = []
        self._start: Point | None = None
        self._cursor: Point | None = None

    def rect(self, width: float, height: float, center: Point = (0, 0)) -> Self:
        x, y = center
        a, b = width / 2, height / 2
        return self.polygon(
            [(x - a, y - b), (x + a, y - b), (x + a, y + b), (x - a, y + b)]
        )

    def circle(self, radius: float, center: Point = (0, 0)) -> Self:
        self._curves.append(Circle2D(center, radius))
        return self

    def polygon(self, points: Sequence[Point]) -> Self:
        if len(points) < 3:
            raise ValueError("Polygon requires at least three points")
        self.move_to(*points[0])
        for p in points[1:]:
            self.line_to(*p)
        return self.close()

    def slot(
        self,
        length: float,
        width: float,
        center: Point = (0, 0),
        angle_deg: float = 0.0,
    ) -> Self:
        """Obround with overall tip-to-tip length."""
        if length < width or width <= 0:
            raise ValueError("Expected length >= width > 0")
        if length == width:
            return self.circle(width / 2, center)
        angle = math.radians(angle_deg)
        c, s = math.cos(angle), math.sin(angle)

        def point(x, y):
            return (center[0] + c * x - s * y, center[1] + s * x + c * y)

        a, r = (length - width) / 2, width / 2
        return (
            self.move_to(*point(-a, -r))
            .line_to(*point(a, -r))
            .arc_to(point(a + r, 0), point(a, r))
            .line_to(*point(-a, r))
            .arc_to(point(-a - r, 0), point(-a, -r))
            .close()
        )

    def move_to(self, x: float, y: float) -> Self:
        self._start = self._cursor = (x, y)
        return self

    def line_to(self, x: float, y: float) -> Self:
        if self._cursor is None:
            raise ValueError("Use move_to before line_to")
        self._curves.append(Line2D(self._cursor, (x, y)))
        self._cursor = (x, y)
        return self

    def arc_to(self, mid_xy: Point, end_xy: Point) -> Self:
        if self._cursor is None:
            raise ValueError("Use move_to before arc_to")
        self._curves.append(Arc2D(self._cursor, mid_xy, end_xy))
        self._cursor = end_xy
        return self

    def spline(self, points: Sequence[Point], closed: bool = False) -> Self:
        pts = list(points)
        if self._cursor is not None and pts and self._cursor != pts[0]:
            pts.insert(0, self._cursor)
        if len(pts) < 2:
            raise ValueError("Spline needs at least two points")
        if self._start is None:
            self._start = pts[0]
        self._curves.append(Spline2D(tuple(pts), closed))
        self._cursor = pts[0] if closed else pts[-1]
        return self

    def close(self) -> Self:
        if self._start is not None and self._cursor != self._start:
            self.line_to(*self._start)
        return self

    def hole(self, sketch_or_curves: Sketch | Sequence[Curve2D]) -> Self:
        curves = (
            sketch_or_curves._curves
            if isinstance(sketch_or_curves, Sketch)
            else sketch_or_curves
        )
        self._holes.append(tuple(curves))
        return self

    def circle_hole(self, radius: float, center: Point = (0, 0)) -> Self:
        return self.hole([Circle2D(center, radius)])

    def rect_hole(self, width: float, height: float, center: Point = (0, 0)) -> Self:
        return self.hole(Sketch().rect(width, height, center))

    def to_wire(self) -> WireId:
        return current_context().kernel.make_wire(self._curves, self.plane)

    def to_face(self) -> FaceId:
        kernel = current_context().kernel
        return kernel.make_face(
            self.to_wire(), [kernel.make_wire(h, self.plane) for h in self._holes]
        )

    def extrude(self, distance: float, symmetric: bool = False) -> Part:
        return Part.extrude(self, distance, symmetric)

    def revolve(
        self, axis_origin: Vec3, axis_dir: Vec3, angle_deg: float = 360.0
    ) -> Part:
        return Part.revolve(self, axis_origin, axis_dir, angle_deg)
