"""Metric fastener dimensions and solid cutting tools. All lengths are in mm."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import inf, isclose, isfinite, radians, tan

import numpy as np

from .part import Part, Plane, _scoped_identity


@dataclass(frozen=True)
class MetricFastenerSpec:
    name: str
    nominal_d: float
    pitch: float
    tap_drill_d: float
    clearance_close: float
    clearance_normal: float
    clearance_loose: float
    cbore_d: float
    cbore_depth: float
    csink_d: float


# ISO 273 clearances, coarse tap drills and DIN 912 head pockets (+0.2 depth).
# M3 uses T018's specified 6.4 seat. M2 and M2.5 are small-size extensions
# below the ISO 10642 range. Larger seats use the theoretical head diameter.
# fmt: off
ISO_METRIC_FASTENERS: dict[str, MetricFastenerSpec] = {
    row.name: row for row in (
        #                  size     d   pitch  tap   fine  med   loose  bore depth  sink
        MetricFastenerSpec("M2",    2,   0.4,  1.6,  2.2,  2.4,  2.6,   4.0,  2.2,  4.4),
        MetricFastenerSpec("M2.5",  2.5, 0.45, 2.05, 2.7,  2.9,  3.1,   5.0,  2.7,  5.4),
        MetricFastenerSpec("M3",    3,   0.5,  2.5,  3.2,  3.4,  3.6,   6.0,  3.2,  6.4),
        MetricFastenerSpec("M4",    4,   0.7,  3.3,  4.3,  4.5,  4.8,   8.0,  4.2,  8.96),
        MetricFastenerSpec("M5",    5,   0.8,  4.2,  5.3,  5.5,  5.8,  10.0,  5.2, 11.2),
        MetricFastenerSpec("M6",    6,   1.0,  5.0,  6.4,  6.6,  7.0,  11.0,  6.2, 13.44),
        MetricFastenerSpec("M8",    8,   1.25, 6.8,  8.4,  9.0, 10.0,  15.0,  8.2, 17.92),
        MetricFastenerSpec("M10",  10,   1.5,  8.5, 10.5, 11.0, 12.0,  18.0, 10.2, 22.4),
        MetricFastenerSpec("M12",  12,   1.75,10.2, 13.0, 13.5, 14.5,  20.0, 12.2, 26.88),
    )
}
# fmt: on


def metric_spec(spec: str) -> MetricFastenerSpec:
    try:
        return ISO_METRIC_FASTENERS[spec]
    except KeyError:
        raise ValueError(f"Unknown metric fastener: {spec}") from None


def _cutter_length(part: Part, depth: float | None, frame: Plane) -> float:
    if depth is None:
        # Select the box corner farthest along the drilling axis.
        box = part.bbox()
        axis = np.asarray(frame.normal)
        far = np.where(axis > 0, box.max_pt, box.min_pt)
        return max(0.0, float((far - frame.origin) @ axis)) + 1.0
    if not isfinite(depth) or depth <= 0:
        raise ValueError("Hole depth must be positive and finite")
    return depth + 1.0


def _cutter_plane(
    part: Part, plane: Plane | None, center: tuple[float, float]
) -> Plane:
    """Start one mm above the entry and point into the material."""
    if plane is None:
        plane = Plane.xy(part.bbox().max_pt[2])
    frame = Plane.from_normal(plane.origin, plane.normal, plane.x_dir)
    x = np.array(frame.x_dir)
    y = np.cross(frame.normal, x)
    start = frame.origin + center[0] * x + center[1] * y + frame.normal
    return Plane(tuple(start.tolist()), tuple(-n for n in frame.normal), frame.x_dir)


def make_hole_cutter(
    part: Part,
    diameter: float,
    depth: float | None = None,
    plane: Plane | None = None,
    center: tuple[float, float] = (0.0, 0.0),
    *,
    feature: str | None = None,
    tags: Sequence[str] = (),
) -> Part:
    with _scoped_identity(feature, tags):
        return _shank(part, diameter, depth, _cutter_plane(part, plane, center))


def _shank(part: Part, diameter: float, depth: float | None, frame: Plane) -> Part:
    if not isfinite(diameter) or diameter <= 0:
        raise ValueError("Hole diameter must be positive and finite")
    length = _cutter_length(part, depth, frame)
    return Part.cylinder(diameter / 2, length, frame)


def make_counterbore_cutter(
    part: Part,
    diameter: float,
    cbore_diameter: float,
    cbore_depth: float,
    depth: float | None = None,
    plane: Plane | None = None,
    center: tuple[float, float] = (0.0, 0.0),
    *,
    feature: str | None = None,
    tags: Sequence[str] = (),
) -> Part:
    if not (0 < diameter < cbore_diameter < inf and 0 < cbore_depth < inf):
        raise ValueError("Expected a wider counterbore and positive dimensions")
    if depth is not None and depth <= cbore_depth:
        raise ValueError("Hole depth must exceed counterbore depth")
    with _scoped_identity(feature, tags):
        frame = _cutter_plane(part, plane, center)
        shank = _shank(part, diameter, depth, frame)
        return shank.union(Part.cylinder(cbore_diameter / 2, cbore_depth + 1, frame))


def make_countersink_cutter(
    part: Part,
    diameter: float,
    csink_diameter: float,
    csink_angle_deg: float = 90.0,
    depth: float | None = None,
    plane: Plane | None = None,
    center: tuple[float, float] = (0.0, 0.0),
    *,
    feature: str | None = None,
    tags: Sequence[str] = (),
) -> Part:
    if not 0 < diameter < csink_diameter or not isfinite(csink_diameter):
        raise ValueError("Expected countersink diameter > hole diameter > 0")
    if not 0 < csink_angle_deg < 180:
        raise ValueError("Countersink angle must be between 0 and 180 degrees")
    slope = 1.0 if csink_angle_deg == 90 else tan(radians(csink_angle_deg / 2))
    height = (csink_diameter - diameter) / (2 * slope)
    if (
        depth is not None
        and depth < height
        and not isclose(depth, height, rel_tol=1e-14)
    ):
        raise ValueError("Hole depth is too short for the countersink")
    with _scoped_identity(feature, tags):
        frame = _cutter_plane(part, plane, center)
        shank = _shank(part, diameter, depth, frame)
        # Only the cylindrical rim extends above the entry face.
        rim = Part.cylinder(csink_diameter / 2, 1, frame)
        entry = Plane(
            tuple((np.asarray(frame.origin) + frame.normal).tolist()),
            frame.normal,
            frame.x_dir,
        )
        bevel = Part.cone(csink_diameter / 2, diameter / 2, height, entry)
        return shank.union(rim).union(bevel)
