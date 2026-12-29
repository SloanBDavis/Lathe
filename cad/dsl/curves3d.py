"""Fluent 3D curve/wire builder and opt-in ISO 68-1 helical thread generator."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Self

import numpy as np

from cad.kernel.protocol import (
    Arc3D,
    Bezier3D,
    Circle3D,
    Curve3D,
    Ellipse3D,
    Helix3D,
    Line3D,
    Plane,
    Spline3D,
    Vec3,
    WireId,
)

from .context import current_context
from .features import metric_spec
from .part import Part
from .sketch import Sketch

_XY = Plane.xy()


class Wire3D:
    """Fluent builder for non-planar 3D wires in world coordinates (mm, degrees)."""

    def __init__(self) -> None:
        self._curves: list[Curve3D] = []
        self._start: Vec3 | None = None
        self._cursor: Vec3 | None = None

    @property
    def curves(self) -> tuple[Curve3D, ...]:
        return tuple(self._curves)

    def move_to(self, x: float, y: float, z: float) -> Self:
        self._start = self._cursor = (float(x), float(y), float(z))
        return self

    def line_to(self, x: float, y: float, z: float) -> Self:
        if self._cursor is None:
            raise ValueError("Use move_to before line_to")
        end = (float(x), float(y), float(z))
        self._curves.append(Line3D(self._cursor, end))
        self._cursor = end
        return self

    def arc_to(self, mid: Vec3, end: Vec3) -> Self:
        if self._cursor is None:
            raise ValueError("Use move_to before arc_to")
        mid_pt = (float(mid[0]), float(mid[1]), float(mid[2]))
        end_pt = (float(end[0]), float(end[1]), float(end[2]))
        self._curves.append(Arc3D(self._cursor, mid_pt, end_pt))
        self._cursor = end_pt
        return self

    def spline(
        self,
        points: Sequence[Vec3],
        *,
        closed: bool = False,
        start_tangent: Vec3 | None = None,
        end_tangent: Vec3 | None = None,
    ) -> Self:
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
        if self._cursor is not None and pts and self._cursor != pts[0]:
            pts.insert(0, self._cursor)
        if len(pts) < 2:
            raise ValueError("3D spline needs at least two points")
        if self._start is None:
            self._start = pts[0]
        self._curves.append(
            Spline3D(
                tuple(pts),
                closed=closed,
                start_tangent=start_tangent,
                end_tangent=end_tangent,
            )
        )
        self._cursor = pts[0] if closed else pts[-1]
        return self

    def bezier(
        self,
        control_points: Sequence[Vec3],
        *,
        weights: Sequence[float] | None = None,
    ) -> Self:
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in control_points]
        if (
            self._cursor is not None
            and pts
            and self._cursor != pts[0]
            and weights is None
        ):
            pts.insert(0, self._cursor)
        if len(pts) < 2:
            raise ValueError("3D bezier needs at least two control points")
        if self._start is None:
            self._start = pts[0]
        w_tuple = tuple(float(w) for w in weights) if weights is not None else None
        self._curves.append(Bezier3D(tuple(pts), weights=w_tuple))
        self._cursor = pts[-1]
        return self

    def circle(self, radius: float, plane: Plane = _XY) -> Self:
        self._curves.append(Circle3D(plane, float(radius)))
        return self

    def ellipse(
        self,
        major_radius: float,
        minor_radius: float,
        plane: Plane = _XY,
        start_deg: float = 0.0,
        end_deg: float = 360.0,
    ) -> Self:
        arc = Ellipse3D(
            plane,
            float(major_radius),
            float(minor_radius),
            start_rad=math.radians(start_deg),
            end_rad=math.radians(end_deg),
        )
        self._curves.append(arc)
        if abs(arc.end_rad - arc.start_rad) < math.tau - 1e-9:
            frame = Plane.from_normal(plane.origin, plane.normal, plane.x_dir)
            x_axis = np.asarray(frame.x_dir) * major_radius
            y_axis = np.cross(frame.normal, frame.x_dir) * minor_radius

            def point(angle: float) -> Vec3:
                offset = x_axis * math.cos(angle) + y_axis * math.sin(angle)
                x, y, z = frame.origin + offset
                return float(x), float(y), float(z)

            if self._start is None:
                self._start = point(arc.start_rad)
            self._cursor = point(arc.end_rad)
        return self

    @classmethod
    def helix(
        cls,
        pitch: float,
        height: float,
        radius: float,
        *,
        plane: Plane = _XY,
        top_radius: float | None = None,
        left_handed: bool = False,
        start_angle_deg: float = 0.0,
    ) -> Wire3D:
        wire = cls()
        wire._curves.append(
            Helix3D(
                pitch=float(pitch),
                height=float(height),
                radius=float(radius),
                plane=plane,
                top_radius=None if top_radius is None else float(top_radius),
                left_handed=bool(left_handed),
                start_angle_rad=math.radians(start_angle_deg),
            )
        )
        return wire

    def close(self) -> Self:
        if self._start is not None and self._cursor != self._start:
            self.line_to(*self._start)
        return self

    def to_wire(self) -> WireId:
        return current_context().kernel.make_wire_3d(self._curves)


def make_iso_thread(
    spec_or_pitch: str | float,
    length: float,
    *,
    diameter: float | None = None,
    internal: bool = False,
    left_handed: bool = False,
    clearance: float = 0.0,
    plane: Plane = _XY,
    lead_in_chamfer: bool = True,
) -> Part:
    """Build a 3D modeled ISO 68-1 60-degree helical metric thread solid.

    For external threads (internal=False), returns the threaded stud solid.
    For internal threads (internal=True), returns the complementary thread cutter solid
    suitable for boolean subtraction from a bore/housing.
    """
    if isinstance(spec_or_pitch, str):
        spec = metric_spec(spec_or_pitch)
        pitch = spec.pitch
        nominal_d = spec.nominal_d if diameter is None else float(diameter)
    else:
        pitch = float(spec_or_pitch)
        if diameter is None:
            raise ValueError(
                "diameter must be provided when spec_or_pitch is a numeric pitch"
            )
        nominal_d = float(diameter)

    if not (
        math.isfinite(pitch)
        and pitch > 0
        and math.isfinite(length)
        and length > 0
        and math.isfinite(nominal_d)
        and nominal_d > 0
        and math.isfinite(clearance)
        and clearance >= 0
    ):
        raise ValueError(
            "Thread pitch, length, and diameter must be positive and clearance non-negative"
        )

    h_tri = (math.sqrt(3.0) / 2.0) * pitch
    d_eff = nominal_d + clearance if internal else nominal_d - clearance
    r_maj = d_eff / 2.0
    r_min = r_maj - (5.0 / 8.0) * h_tri
    if r_min <= 0.25 * h_tri:
        raise ValueError("Thread diameter is too small for the requested pitch")

    # Extend the 60-degree flanks slightly inside the core cylinder so the helical
    # sweep pierces the core cleanly without tangent/coincident edges during union.
    dr_in = min(0.08 * h_tri, 0.25 * r_min)
    r_in = r_min - dr_in
    hz_in = 3.0 * pitch / 8.0 + dr_in / math.sqrt(3.0)
    hz_crest = pitch / 16.0

    frame = Plane.from_normal(plane.origin, plane.normal, plane.x_dir)
    origin = np.asarray(frame.origin, dtype=float)
    n = np.asarray(frame.normal, dtype=float)
    x = np.asarray(frame.x_dir, dtype=float)
    y = np.cross(n, x)
    neg_y: Vec3 = (float(-y[0]), float(-y[1]), float(-y[2]))
    neg_x: Vec3 = (float(-x[0]), float(-x[1]), float(-x[2]))

    helix_origin: Vec3 = tuple((origin - pitch * n).tolist())
    helix_plane = Plane(helix_origin, frame.normal, frame.x_dir)
    helix = Wire3D.helix(
        pitch=pitch,
        height=length + 2.0 * pitch,
        radius=r_min,
        plane=helix_plane,
        left_handed=left_handed,
    )

    profile_plane = Plane(helix_origin, neg_y, frame.x_dir)
    tooth = Sketch(profile_plane).polygon(
        [
            (r_in, -hz_in),
            (r_maj, -hz_crest),
            (r_maj, hz_crest),
            (r_in, hz_in),
        ]
    )
    ridge = Part.sweep(tooth, helix, mode="fixed_binormal", binormal=frame.normal)

    core_origin: Vec3 = tuple((origin - 2.0 * pitch * n).tolist())
    core = Part.cylinder(
        r_min, length + 4.0 * pitch, Plane(core_origin, frame.normal, neg_x)
    )
    threaded = core.union(ridge)

    r_pad = max(0.05, min(0.2, 0.2 * pitch))
    r_env = r_maj + r_pad
    if lead_in_chamfer:
        chamfer_h = min(r_maj - r_min, length / 4.0)
        c_env = chamfer_h + r_pad
        if 2.0 * c_env >= 0.9 * length:
            c_env = 0.4 * length
            r_env = r_min + c_env
        env_plane = Plane(frame.origin, neg_y, frame.x_dir)
        envelope = (
            Sketch(env_plane)
            .polygon(
                [
                    (0.0, 0.0),
                    (r_min, 0.0),
                    (r_env, c_env),
                    (r_env, length - c_env),
                    (r_min, length),
                    (0.0, length),
                ]
            )
            .revolve(frame.origin, frame.normal, 360.0)
        )
    else:
        envelope = Part.cylinder(r_env, length, Plane(frame.origin, frame.normal, neg_x))

    return threaded.intersect(envelope)
