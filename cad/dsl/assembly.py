"""Placed assembly bodies and script result type."""

from __future__ import annotations

from dataclasses import dataclass
from math import radians

from cad.kernel.protocol import (
    DistanceResult,
    Interference,
    Mat4,
    Vec3,
    mat4_identity,
    mat4_multiply,
    mat4_rotate_axis,
    mat4_translate,
)

from .context import current_context
from .part import Color, Part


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
    ) -> Assembly:
        if name in self.nodes:
            raise ValueError(f"Duplicate assembly body {name!r}")
        matrix = transform if transform is not None else mat4_identity()
        placed = part if matrix == mat4_identity() else part.transform(matrix)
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
    ) -> Assembly:
        matrix = mat4_translate(*translate)
        if rotate is not None:
            axis, degrees = rotate
            matrix = mat4_multiply(matrix, mat4_rotate_axis(axis, radians(degrees)))
        return self.add(name, source_part, matrix, color)

    def bodies(self) -> dict[str, tuple[Part, Color | None]]:
        return {k: (n.placed, n.color) for k, n in self.nodes.items()}

    def check_interferences(self, clearance_tol: float = 0.0) -> list[Interference]:
        parts = {k: n.placed.shape_id for k, n in self.nodes.items()}
        return current_context().kernel.interference(parts, clearance_tol)

    def check_clearance(self, name_a: str, name_b: str) -> DistanceResult:
        return self.nodes[name_a].placed.min_distance(self.nodes[name_b].placed)

    def export_step(self, path: str) -> None:
        parts = {k: (n.part.shape_id, n.transform) for k, n in self.nodes.items()}
        current_context().kernel.export_step(parts, path)


ModelOutput = Part | Assembly
