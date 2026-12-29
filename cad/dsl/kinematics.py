"""Rigid forward kinematics in degrees and millimeters."""

import math
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from cad.kernel.protocol import (
    Interference,
    Mat4,
    Vec3,
    mat4_identity,
    mat4_multiply,
    mat4_rotate_axis,
    mat4_translate,
)

JointKind = Literal["fixed", "revolute", "prismatic", "cylindrical", "ball"]
JointValue = float | tuple[float, float] | tuple[float, float, float]
_UNSET = cast(JointValue, object())


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    child: str
    kind: JointKind
    origin: Vec3 = (0.0, 0.0, 0.0)
    axis: Vec3 = (0.0, 0.0, 1.0)
    limits: tuple[float, float] | tuple[tuple[float, float], ...] | None = None
    default: JointValue = _UNSET
    child_offset: Mat4 | None = None

    def __post_init__(self) -> None:
        if self.default is _UNSET:
            zero = {"ball": (0.0, 0.0, 0.0), "cylindrical": (0.0, 0.0)}
            object.__setattr__(self, "default", zero.get(self.kind, 0.0))

    def motion(self, value: JointValue) -> Mat4:
        if self.kind == "fixed":
            if self.limits is not None:
                raise ValueError(f"Fixed joint {self.name!r} cannot have limits")
            return mat4_identity()

        size = {"revolute": 1, "prismatic": 1, "cylindrical": 2, "ball": 3}.get(
            self.kind
        )
        if size is None:
            raise ValueError(f"Unknown joint kind {self.kind!r}")
        values = (value,) if size == 1 else value
        if (
            not isinstance(values, tuple)
            or len(values) != size
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
        ):
            raise ValueError(
                f"Joint {self.name!r} expected {size} finite component(s), got {value!r}"
            )
        if self.limits is not None:
            ranges = (self.limits,) if size == 1 else self.limits
            if len(ranges) != size or not all(
                isinstance(bounds, tuple)
                and len(bounds) == 2
                and all(isinstance(b, (float, int)) for b in bounds)
                and bounds[0] <= v <= bounds[1]
                for bounds, v in zip(ranges, values)
            ):
                raise ValueError(
                    f"Joint {self.name!r} value {value} outside limits {self.limits}"
                )

        if self.kind == "ball":
            rx, ry, rz = map(math.radians, values)
            return mat4_multiply(
                mat4_multiply(
                    mat4_rotate_axis((1, 0, 0), rx), mat4_rotate_axis((0, 1, 0), ry)
                ),
                mat4_rotate_axis((0, 0, 1), rz),
            )
        length = math.hypot(*self.axis)
        if not length or not math.isfinite(length):
            raise ValueError(f"Joint {self.name!r} needs a finite nonzero axis")
        if self.kind == "revolute":
            return mat4_rotate_axis(self.axis, math.radians(values[0]))
        slide = mat4_translate(*(x / length * values[-1] for x in self.axis))
        if self.kind == "prismatic":
            return slide
        return mat4_multiply(
            slide, mat4_rotate_axis(self.axis, math.radians(values[0]))
        )


def solve_forward_kinematics(
    joints: Mapping[str, Joint],
    root_transforms: Mapping[str, Mat4],
    attachments: Mapping[str, tuple[str, Mat4]] = (),
    joint_values: Mapping[str, JointValue] | None = None,
) -> dict[str, Mat4]:
    """Resolve the forest in Kahn order. Each non-root has one incoming edge."""
    values = joint_values or {}
    for name in values:
        if name not in joints:
            raise ValueError(f"Unknown joint {name!r}")
    edges = dict(attachments)
    for name, joint in joints.items():
        if joint.child in edges:
            raise ValueError(f"Duplicate child target {joint.child!r}")
        value = values.get(name, joint.default)
        local = mat4_multiply(mat4_translate(*joint.origin), joint.motion(value))
        if joint.child_offset is not None:
            local = mat4_multiply(local, joint.child_offset)
        edges[joint.child] = (joint.parent, local)

    world = {n: t for n, t in root_transforms.items() if n not in edges}
    children = defaultdict(list)
    for child, (parent, local) in edges.items():
        if parent not in world and parent not in edges:
            raise ValueError(f"Missing parent {parent!r} for {child!r}")
        children[parent].append((child, local))
    ready = deque(world)
    while ready:
        parent = ready.popleft()
        for child, local in children[parent]:
            world[child] = mat4_multiply(world[parent], local)
            ready.append(child)
    if unresolved := edges.keys() - world.keys():
        raise ValueError(f"Kinematic cycle detected involving {sorted(unresolved)}")
    return world


@dataclass(frozen=True)
class PoseCheckResult:
    pose_name: str
    joint_values: dict[str, Any]
    passed: bool
    interferences: tuple[Interference, ...]
    clearance_violations: tuple[Interference, ...]
    min_observed_clearance: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class PoseSweepReport:
    passed: bool
    results: tuple[PoseCheckResult, ...]
