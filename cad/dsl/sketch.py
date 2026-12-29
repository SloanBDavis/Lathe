"""A single outer wire and optional inner wires in local plane coordinates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

from cad.kernel.protocol import (
    Arc2D,
    Bezier2D,
    Circle2D,
    Curve2D,
    Ellipse2D,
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

    @classmethod
    def from_dxf(
        cls,
        path: str | Path,
        *,
        layer: str | None = None,
        plane: Plane | None = None,
    ) -> Sketch:
        from .drawing import read_dxf_to_sketch

        return read_dxf_to_sketch(path, layer=layer, plane=plane or Plane.xy())

    def rect(self, width: float, height: float, center: Point = (0, 0)) -> Self:
        x, y = center
        a, b = width / 2, height / 2
        return self.polygon(
            [(x - a, y - b), (x + a, y - b), (x + a, y + b), (x - a, y + b)]
        )

    def regular_polygon(
        self,
        sides: int,
        radius: float,
        *,
        circumscribed: bool = False,
        center: Point = (0.0, 0.0),
        angle_deg: float = 0.0,
    ) -> Self:
        if not isinstance(sides, int) or sides < 3 or not radius > 0:
            raise ValueError("Expected at least three sides and positive radius")
        if circumscribed:
            radius /= math.cos(math.pi / sides)
        start = math.radians(angle_deg)
        angles = (start + math.tau * i / sides for i in range(sides))
        return self.polygon(
            [
                (center[0] + radius * math.cos(a), center[1] + radius * math.sin(a))
                for a in angles
            ]
        )

    def rounded_rect(
        self,
        width: float,
        height: float,
        corner_radius: float,
        center: Point = (0.0, 0.0),
    ) -> Self:
        r = corner_radius
        if not (width > 0 and height > 0 and 0 <= r <= min(width, height) / 2):
            raise ValueError(
                "Expected positive dimensions and a corner radius that fits"
            )
        if r == 0:
            return self.rect(width, height, center)
        x, y = center
        a, b = width / 2 - r, height / 2 - r
        diagonal = r / math.sqrt(2)
        self.move_to(x - a, y - b - r)
        for sx, sy in ((1, -1), (1, 1), (-1, 1), (-1, -1)):
            cx, cy = x + sx * a, y + sy * b
            horizontal = (cx + sx * r, cy)
            vertical = (cx, cy + sy * r)
            start, end = (horizontal, vertical) if sx == sy else (vertical, horizontal)
            if self._cursor != start:
                self.line_to(*start)
            self.arc_to((cx + sx * diagonal, cy + sy * diagonal), end)
        return self.close()

    def circle(self, radius: float, center: Point = (0, 0)) -> Self:
        self._curves.append(Circle2D(center, radius))
        return self

    def ellipse(
        self,
        major_radius: float,
        minor_radius: float,
        center: Point = (0.0, 0.0),
        rotation_deg: float = 0.0,
        start_deg: float = 0.0,
        end_deg: float = 360.0,
    ) -> Self:
        arc = Ellipse2D(
            center=center,
            major_radius=major_radius,
            minor_radius=minor_radius,
            rotation_rad=math.radians(rotation_deg),
            start_rad=math.radians(start_deg),
            end_rad=math.radians(end_deg),
        )
        self._curves.append(arc)
        if abs(arc.end_rad - arc.start_rad) < math.tau - 1e-9:
            c, s = math.cos(arc.rotation_rad), math.sin(arc.rotation_rad)

            def point(angle: float) -> Point:
                x = major_radius * math.cos(angle)
                y = minor_radius * math.sin(angle)
                return center[0] + c * x - s * y, center[1] + s * x + c * y

            if self._start is None:
                self._start = point(arc.start_rad)
            self._cursor = point(arc.end_rad)
        return self

    def bezier(
        self,
        control_points: Sequence[Point],
        *,
        weights: Sequence[float] | None = None,
    ) -> Self:
        pts = list(control_points)
        if (
            self._cursor is not None
            and pts
            and self._cursor != pts[0]
            and weights is None
        ):
            pts.insert(0, self._cursor)
        if len(pts) < 2:
            raise ValueError("Bezier needs at least two control points")
        if self._start is None:
            self._start = pts[0]
        w_tuple = tuple(weights) if weights is not None else None
        self._curves.append(Bezier2D(tuple(pts), weights=w_tuple))
        self._cursor = pts[-1]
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

    def spline(
        self,
        points: Sequence[Point],
        closed: bool = False,
        *,
        start_tangent: Point | None = None,
        end_tangent: Point | None = None,
    ) -> Self:
        pts = list(points)
        if self._cursor is not None and pts and self._cursor != pts[0]:
            pts.insert(0, self._cursor)
        if len(pts) < 2:
            raise ValueError("Spline needs at least two points")
        if self._start is None:
            self._start = pts[0]
        self._curves.append(
            Spline2D(
                tuple(pts),
                closed=closed,
                start_tangent=start_tangent,
                end_tangent=end_tangent,
            )
        )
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

    def polygon_hole(self, points: Sequence[Point]) -> Self:
        return self.hole(Sketch().polygon(points))

    def slot_hole(
        self,
        length: float,
        width: float,
        center: Point = (0.0, 0.0),
        angle_deg: float = 0.0,
    ) -> Self:
        return self.hole(Sketch().slot(length, width, center, angle_deg))

    def mirror(self, axis: Literal["x", "y"] = "x", offset: float = 0.0) -> Sketch:
        if axis not in ("x", "y"):
            raise ValueError("Mirror axis must be x or y")

        def reflect(p: Point) -> Point:
            x, y = p
            return (2 * offset - x, y) if axis == "x" else (x, 2 * offset - y)

        def reflect_vec(v: Point | None) -> Point | None:
            if v is None:
                return None
            return (-v[0], v[1]) if axis == "x" else (v[0], -v[1])

        def mirrored(curve: Curve2D) -> Curve2D:
            match curve:
                case Line2D(start, end):
                    return Line2D(reflect(start), reflect(end))
                case Arc2D(start, mid, end):
                    return Arc2D(reflect(start), reflect(mid), reflect(end))
                case Circle2D(center, radius):
                    return Circle2D(reflect(center), radius)
                case Ellipse2D(
                    center, major_radius, minor_radius, rotation_rad, start_rad, end_rad
                ):
                    rot = math.pi - rotation_rad if axis == "x" else -rotation_rad
                    return Ellipse2D(
                        reflect(center),
                        major_radius,
                        minor_radius,
                        rot,
                        -end_rad,
                        -start_rad,
                    )
                case Bezier2D(control_points, weights):
                    return Bezier2D(tuple(map(reflect, control_points)), weights)
                case Spline2D(points, closed, start_tangent, end_tangent):
                    return Spline2D(
                        tuple(map(reflect, points)),
                        closed,
                        reflect_vec(start_tangent),
                        reflect_vec(end_tangent),
                    )

        result = Sketch(self.plane)
        result._curves = list(map(mirrored, self._curves))
        result._holes = [tuple(map(mirrored, hole)) for hole in self._holes]
        result._start = reflect(self._start) if self._start is not None else None
        result._cursor = reflect(self._cursor) if self._cursor is not None else None
        return result

    def offset(self, distance: float) -> Sketch:
        """Offset one closed loop. Positive distances expand either winding."""
        if self._holes or not math.isfinite(distance):
            raise ValueError("Offset requires one loop and a finite distance")
        result = Sketch(self.plane)
        curves = self._curves
        if len(curves) == 1 and isinstance(curves[0], Circle2D):
            circle = curves[0]
            if circle.radius + distance <= 0:
                raise ValueError("Offset collapses circle")
            return result.circle(circle.radius + distance, circle.center)
        if len(curves) < 3 or not all(isinstance(c, Line2D) for c in curves):
            raise ValueError("Only closed polygons and single circles support offset")
        if any(c.start != curves[i - 1].end for i, c in enumerate(curves)):
            raise ValueError("Offset requires a closed polygon")
        return result.polygon(_offset_polygon([c.start for c in curves], distance))

    def to_wire(self) -> WireId:
        return current_context().kernel.make_wire(self._curves, self.plane)

    def to_face(self) -> FaceId:
        kernel = current_context().kernel
        return kernel.make_face(
            self.to_wire(), [kernel.make_wire(h, self.plane) for h in self._holes]
        )

    def extrude(
        self,
        distance: float,
        symmetric: bool = False,
        *,
        draft_angle_deg: float = 0.0,
    ) -> Part:
        return Part.extrude(
            self, distance, symmetric, draft_angle_deg=draft_angle_deg
        )

    def revolve(
        self, axis_origin: Vec3, axis_dir: Vec3, angle_deg: float = 360.0
    ) -> Part:
        return Part.revolve(self, axis_origin, axis_dir, angle_deg)


def _turn(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _signed_area(points: list[Point]) -> float:
    """Reject intersections and non-adjacent touching, including collinear overlap."""
    for i, b in enumerate(points):
        a = points[i - 1]
        for j in range(i + 2, len(points)):
            if i == 0 and j == len(points) - 1:
                continue
            c, d = points[j - 1], points[j]
            if any(
                max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k])
                for k in (0, 1)
            ):
                continue
            if (
                _turn(a, b, c) * _turn(a, b, d) <= 0
                and _turn(c, d, a) * _turn(c, d, b) <= 0
            ):
                raise ValueError("Self-intersecting polygon")
    return (
        math.fsum(_turn(points[0], points[i - 1], p) for i, p in enumerate(points)) / 2
    )


def _offset_polygon(points: list[Point], distance: float) -> list[Point]:
    area = _signed_area(points)
    if not area:
        raise ValueError("Degenerate polygon")
    shift = distance if area > 0 else -distance
    edges = []
    for i, (x, y) in enumerate(points):
        u, v = points[i - 1]
        length = math.hypot(x - u, y - v)
        if not length:
            raise ValueError("Zero-length polygon edge")
        edges.append(((x - u) / length, (y - v) / length))

    # At each vertex intersect the two parallels along the normal bisector.
    # Bevel only exposed, nearly reversing corners to avoid unbounded miters.
    miter_limit = 10.0  # maximum miter length as a multiple of the offset
    corners = []
    for i, (x, y) in enumerate(points):
        ax, ay = edges[i]
        bx, by = edges[(i + 1) % len(points)]
        denom = 1 + ax * bx + ay * by
        if denom < 1e-14:
            raise ValueError("Polygon edges double back")
        if denom < 2 / miter_limit**2 and shift * (ax * by - ay * bx) > 0:
            corners.append(
                [(x + shift * ay, y - shift * ax), (x + shift * by, y - shift * bx)]
            )
        else:
            scale = shift / denom
            corners.append([(x + scale * (ay + by), y - scale * (ax + bx))])

    # A large inset can reverse even *both* dimensions of a rectangle,
    # preserving winding. Check each remaining edge against its original.
    for i, (dx, dy) in enumerate(edges):
        x, y = corners[i][0]
        u, v = corners[i - 1][-1]
        if (x - u) * dx + (y - v) * dy <= 1e-12:
            raise ValueError("Offset collapses a polygon edge")
    result = [p for corner in corners for p in corner]
    if _signed_area(result) * area <= 0:
        raise ValueError("Offset collapses polygon")
    return result
