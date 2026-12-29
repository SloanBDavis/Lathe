"""Placed assembly bodies and script result type."""

from __future__ import annotations

from dataclasses import dataclass

from cad.kernel.protocol import (
    BBox,
    DistanceResult,
    Interference,
    Mat4,
    Vec3,
    mat4_identity,
    mat4_multiply,
    mat4_translate,
)

from .context import current_context
from .part import Color, Part, mat4_rotate_axis_deg


@dataclass(frozen=True)
class AssemblyNode:
    name: str
    part: Part
    transform: Mat4
    color: Color | None
    placed: Part


class Assembly:
    def __init__(self, name: str = "assembly"):
        self.name = name
        self.nodes: dict[str, AssemblyNode] = {}

    def add(
        self,
        name: str,
        part: Part,
        transform: Mat4 | None = None,
        color: Color | None = None,
        allow_multi_solid: bool = False,
    ) -> Assembly:
        if name in self.nodes:
            raise ValueError(f"Duplicate assembly body {name!r}")
        matrix = transform if transform is not None else mat4_identity()
        placed = part if matrix == mat4_identity() else part.transform(matrix)
        if allow_multi_solid:
            placed = placed.as_multi_solid(True)
        placed = placed.named(name, color)
        self.nodes[name] = AssemblyNode(name, part, matrix, placed.color, placed)
        return self

    def add_instance(
        self,
        name: str,
        source_part: Part,
        translate: Vec3 = (0, 0, 0),
        rotate: tuple[Vec3, float] | None = None,
        color: Color | None = None,
        allow_multi_solid: bool = False,
    ) -> Assembly:
        matrix = mat4_translate(*translate)
        if rotate is not None:
            axis, degrees = rotate
            matrix = mat4_multiply(matrix, mat4_rotate_axis_deg(axis, degrees))
        return self.add(name, source_part, matrix, color, allow_multi_solid)

    def bbox(self) -> BBox:
        if not self.nodes:
            raise ValueError("Empty assembly has no bounding box")
        boxes = [node.placed.bbox() for node in self.nodes.values()]
        return BBox(
            tuple(min(b.min_pt[i] for b in boxes) for i in range(3)),
            tuple(max(b.max_pt[i] for b in boxes) for i in range(3)),
        )

    def bodies(self) -> dict[str, tuple[Part, Color | None]]:
        return {k: (n.placed, n.color) for k, n in self.nodes.items()}

    def check_interferences(self, clearance_tol: float = 0.0) -> list[Interference]:
        parts = {k: n.placed.shape_id for k, n in self.nodes.items()}
        return current_context().check_interferences(parts, clearance_tol)

    def check_clearance(self, name_a: str, name_b: str) -> DistanceResult:
        return self.nodes[name_a].placed.min_distance(self.nodes[name_b].placed)

    def export_step(self, path: str) -> None:
        parts = {k: (n.part.shape_id, n.transform) for k, n in self.nodes.items()}
        current_context().kernel.export_step(parts, path)


ModelOutput = Part | Assembly
