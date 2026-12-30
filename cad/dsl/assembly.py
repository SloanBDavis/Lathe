"""Placed assembly bodies and script result type."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, product
from pathlib import Path

import numpy as np

from cad.kernel.protocol import (
    BBox,
    DistanceResult,
    HlrProjection,
    Interference,
    KernelError,
    Mat4,
    MeshOptions,
    Plane,
    StepSchema,
    Vec3,
    mat4_identity,
    mat4_multiply,
    mat4_translate,
)

from .context import current_context, expect_custom
from .kinematics import (
    Joint,
    JointValue,
    PoseCheckResult,
    PoseSweepReport,
    solve_forward_kinematics,
)
from .materials import (
    UNASSIGNED,
    AssemblyMassProperties,
    BillOfMaterials,
    BodyMassSummary,
    BomItem,
    Material,
)
from .part import Color, Part, mat4_rotate_axis_deg


@dataclass(frozen=True)
class AssemblyNode:
    name: str
    part: Part
    transform: Mat4
    color: Color | None
    placed: Part
    parent: str | None = None
    group: str | None = None


class Assembly:
    def __init__(self, name: str = "assembly"):
        self.name = name
        self.nodes: dict[str, AssemblyNode] = {}
        self.joints: dict[str, Joint] = {}
        self.poses: dict[str, dict[str, JointValue]] = {}
        self._world: dict[str, Mat4] = {}
        self._values: dict[str, JointValue] = {}

    def add(
        self,
        name: str,
        part: Part,
        transform: Mat4 | None = None,
        color: Color | None = None,
        *,
        parent: str | None = None,
        group: str | None = None,
        allow_multi_solid: bool = False,
    ) -> Assembly:
        if name in self.nodes:
            raise ValueError(f"Duplicate assembly body {name!r}")
        matrix = transform if transform is not None else mat4_identity()
        world = matrix
        if parent is not None:
            if parent not in self.nodes:
                raise ValueError(f"Unknown parent {parent!r}")
            if group is None:
                group = self.nodes[parent].group
            world = mat4_multiply(self._world[parent], matrix)
        placed = _place(part, world, name, color, allow_multi_solid)
        self.nodes[name] = AssemblyNode(
            name, part, matrix, placed.color, placed, parent, group
        )
        self._world[name] = world
        return self

    def add_instance(
        self,
        name: str,
        source_part: Part,
        translate: Vec3 = (0, 0, 0),
        rotate: tuple[Vec3, float] | None = None,
        color: Color | None = None,
        *,
        parent: str | None = None,
        group: str | None = None,
        allow_multi_solid: bool = False,
    ) -> Assembly:
        matrix = mat4_translate(*translate)
        if rotate is not None:
            axis, degrees = rotate
            matrix = mat4_multiply(matrix, mat4_rotate_axis_deg(axis, degrees))
        return self.add(
            name,
            source_part,
            matrix,
            color,
            parent=parent,
            group=group,
            allow_multi_solid=allow_multi_solid,
        )

    def add_subassembly(
        self,
        name: str,
        sub: Assembly,
        transform: Mat4 | None = None,
        *,
        parent: str | None = None,
    ) -> Assembly:
        if parent is not None and parent not in self.nodes:
            raise ValueError(f"Unknown parent {parent!r}")
        prefix = f"{name}/"
        for existing, incoming in (
            (self.nodes, sub.nodes),
            (self.joints, sub.joints),
            (self.poses, sub.poses),
        ):
            for key in incoming:
                if prefix + key in existing:
                    raise ValueError(f"Duplicate subassembly entry {prefix + key!r}")

        mount = transform if transform is not None else mat4_identity()
        base = mount if parent is None else mat4_multiply(self._world[parent], mount)
        driven = {j.child for j in sub.joints.values()}
        for key, node in list(sub.nodes.items()):
            full = prefix + key
            world = mat4_multiply(base, sub._world[key])
            if node.parent is not None:
                local, owner = node.transform, prefix + node.parent
            elif key in driven:
                local, owner = world, None
            else:
                local, owner = mat4_multiply(mount, node.transform), parent
            placed = _place(
                node.part, world, full, node.color, node.placed.allow_multi_solid
            )
            self.nodes[full] = replace(
                node,
                name=full,
                transform=local,
                parent=owner,
                group=node.group or name,
                placed=placed,
            )
            self._world[full] = world
        for key, joint in list(sub.joints.items()):
            self.joints[prefix + key] = replace(
                joint,
                name=prefix + key,
                parent=prefix + joint.parent,
                child=prefix + joint.child,
            )
        self._values.update({prefix + k: v for k, v in sub._values.items()})
        for key, pose in list(sub.poses.items()):
            self.poses[prefix + key] = {prefix + k: v for k, v in pose.items()}
        return self

    def add_joint(self, joint: Joint) -> Assembly:
        if joint.name in self.joints:
            raise ValueError(f"Duplicate joint {joint.name!r}")
        for key in (joint.parent, joint.child):
            if key not in self.nodes:
                raise ValueError(f"Unknown body {key!r} for joint {joint.name!r}")
        if any(j.child == joint.child for j in self.joints.values()):
            raise ValueError(f"Child {joint.child!r} already driven by a joint")
        joints = {**self.joints, joint.name: joint}
        world = self._solve(joints, self._values)
        # A joint replaces any prior rigid attachment of its child.
        self._apply(world, driven={j.child for j in joints.values()}, changed_only=True)
        self.joints = joints
        return self

    def add_fixed_joint(self, name: str, parent: str, child: str, **kwargs) -> Assembly:
        return self.add_joint(Joint(name, parent, child, "fixed", **kwargs))

    def add_revolute_joint(
        self, name: str, parent: str, child: str, **kwargs
    ) -> Assembly:
        return self.add_joint(Joint(name, parent, child, "revolute", **kwargs))

    def add_prismatic_joint(
        self, name: str, parent: str, child: str, **kwargs
    ) -> Assembly:
        return self.add_joint(Joint(name, parent, child, "prismatic", **kwargs))

    def add_cylindrical_joint(
        self, name: str, parent: str, child: str, **kwargs
    ) -> Assembly:
        kwargs.setdefault("default", (0.0, 0.0))
        return self.add_joint(Joint(name, parent, child, "cylindrical", **kwargs))

    def add_ball_joint(self, name: str, parent: str, child: str, **kwargs) -> Assembly:
        kwargs.setdefault("default", (0.0, 0.0, 0.0))
        return self.add_joint(Joint(name, parent, child, "ball", **kwargs))

    def _solve(self, joints, values):
        roots = {}
        attachments = {}
        driven = {j.child for j in joints.values()}
        for key, node in self.nodes.items():
            if key in driven:
                continue
            if node.parent is None:
                roots[key] = node.transform
            else:
                attachments[key] = (node.parent, node.transform)
        return solve_forward_kinematics(joints, roots, attachments, values)

    def _apply(self, world, driven, *, changed_only=False):
        nodes = self.nodes.copy()
        ctx = current_context()
        for key, node in nodes.items():
            if key in driven:
                node = replace(node, transform=world[key], parent=None)
            if not changed_only or key not in self._world or world[key] != self._world[key]:
                placed = _place(
                    node.part,
                    world[key],
                    key,
                    node.color,
                    node.placed.allow_multi_solid,
                )
                node = replace(node, placed=placed)
            else:
                ctx.named_parts[key] = node.placed
            nodes[key] = node
        self.nodes = nodes
        self._world = world

    def world_transform(self, name: str) -> Mat4:
        return self._world[name]

    def define_pose(self, name: str, values: Mapping[str, JointValue]) -> Assembly:
        self._solve(self.joints, values)
        self.poses[name] = dict(values)
        return self

    def solve_pose(
        self,
        pose: str | Mapping[str, JointValue] | None = None,
        *,
        overrides: Mapping[str, JointValue] | None = None,
    ) -> Assembly:
        if isinstance(pose, str):
            if pose not in self.poses:
                raise ValueError(f"Unknown pose {pose!r}")
            pose = self.poses[pose]
        values = {**(pose or {}), **(overrides or {})}
        world = self._solve(self.joints, values)
        result = Assembly(self.name)
        result.nodes = self.nodes
        result.joints = self.joints.copy()
        result.poses = {k: v.copy() for k, v in self.poses.items()}
        result._values = values
        result._world = self._world.copy()
        result._apply(
            world,
            driven={j.child for j in self.joints.values()},
            changed_only=True,
        )
        return result

    def adjacent_pairs(
        self, include_parent_siblings: bool = False
    ) -> set[tuple[str, str]]:
        pairs = [(j.parent, j.child) for j in self.joints.values()]
        siblings = {}
        for node in self.nodes.values():
            if node.parent is not None:
                pairs.append((node.parent, node.name))
                siblings.setdefault(node.parent, []).append(node.name)
        if include_parent_siblings:
            for children in siblings.values():
                pairs.extend(combinations(children, 2))
        return {tuple(sorted(pair)) for pair in pairs}

    def mass_properties(
        self, default_material: Material | None = None
    ) -> AssemblyMassProperties:
        """Combine placed tensors in world axes about the assembly center of mass."""
        bodies = []
        inertia = np.zeros((3, 3))
        for name, node in self.nodes.items():
            material = node.part.material or default_material or UNASSIGNED
            mp = node.placed.mass_properties()
            mass = mp.volume * material.density_g_mm3
            bodies.append(
                BodyMassSummary(name, material.name, mp.volume, mass, mp.center_of_mass)
            )
            inertia += material.density_g_mm3 * np.asarray(mp.inertia_tensor)

        total = math.fsum(body.mass_g for body in bodies)
        if total <= 0:
            raise ValueError("Assembly center of mass requires positive total mass")
        center = np.average(
            [b.center_of_mass for b in bodies],
            axis=0,
            weights=[b.mass_g for b in bodies],
        )
        for body in bodies:
            d = body.center_of_mass - center
            inertia += body.mass_g * ((d @ d) * np.eye(3) - np.outer(d, d))
        return AssemblyMassProperties(
            math.fsum(b.volume_mm3 for b in bodies),
            total,
            tuple(center.tolist()),
            tuple(tuple(row) for row in inertia.tolist()),
            tuple(bodies),
        )

    def bom(self, default_material: Material | None = None) -> BillOfMaterials:
        """Group by prototype, material name, density and multi-solid flag in insertion order."""
        groups: dict[tuple[int, str, float, bool], list[str]] = {}
        fallback = default_material or UNASSIGNED
        for name, node in self.nodes.items():
            material = node.part.material or fallback
            key = (
                node.part.shape_id,
                material.name,
                float(material.density_g_cm3),
                node.placed.allow_multi_solid,
            )
            groups.setdefault(key, []).append(name)

        items = []
        for (shape, material_name, density, multi), names in groups.items():
            part = self.nodes[names[0]].part
            volume = part.mass_properties().volume
            unit_mass = volume * (part.material or fallback).density_g_mm3
            items.append(
                BomItem(
                    part_key=f"{shape}:{material_name}:{density}:{int(multi)}",
                    part_name=part.name or names[0],
                    quantity=len(names),
                    instance_names=tuple(names),
                    material=material_name,
                    unit_volume_mm3=volume,
                    unit_mass_g=unit_mass,
                    total_mass_g=unit_mass * len(names),
                    bbox_size_mm=part.bbox().size,
                )
            )
        return BillOfMaterials(
            self.name,
            len(self.nodes),
            len(items),
            math.fsum(item.total_mass_g for item in items),
            tuple(items),
        )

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

    def export_step(
        self, path: str | Path, *, schema: StepSchema | None = None
    ) -> None:
        parts = {k: (n.part.shape_id, self._world[k]) for k, n in self.nodes.items()}
        colors = {k: n.color for k, n in self.nodes.items() if n.color is not None}
        groups = {k: n.group for k, n in self.nodes.items() if n.group is not None}
        materials = {
            k: (n.part.material.name, float(n.part.material.density_g_cm3))
            for k, n in self.nodes.items()
            if n.part.material is not None
        }
        current_context().kernel.export_step(
            parts,
            str(path),
            colors=colors or None,
            groups=groups or None,
            materials=materials or None,
            schema=schema,
        )

    def export_iges(self, path: str | Path) -> None:
        parts = {k: (n.part.shape_id, self._world[k]) for k, n in self.nodes.items()}
        current_context().kernel.export_iges(parts, str(path))

    def _export_mesh_options(
        self, override: MeshOptions | None, default: MeshOptions | None
    ) -> MeshOptions | dict[str, MeshOptions]:
        if override is not None:
            return override
        fallback = default or MeshOptions()
        return {
            name: node.part.mesh_options or fallback
            for name, node in self.nodes.items()
        }

    def export_stl(
        self,
        path: str | Path,
        *,
        ascii_mode: bool = False,
        mesh_options: MeshOptions | None = None,
        default_mesh_options: MeshOptions | None = None,
    ) -> None:
        parts = {k: (n.part.shape_id, self._world[k]) for k, n in self.nodes.items()}
        current_context().kernel.export_stl(
            parts,
            str(path),
            ascii_mode=ascii_mode,
            mesh_options=self._export_mesh_options(mesh_options, default_mesh_options),
        )

    def export_gltf(
        self,
        path: str | Path,
        *,
        binary: bool = True,
        mesh_options: MeshOptions | None = None,
        default_mesh_options: MeshOptions | None = None,
    ) -> None:
        parts = {k: (n.part.shape_id, self._world[k]) for k, n in self.nodes.items()}
        colors = {k: n.color for k, n in self.nodes.items() if n.color is not None}
        groups = {k: n.group for k, n in self.nodes.items() if n.group is not None}
        current_context().kernel.export_gltf(
            parts,
            str(path),
            colors=colors or None,
            groups=groups or None,
            binary=binary,
            mesh_options=self._export_mesh_options(mesh_options, default_mesh_options),
        )

    def project_hlr(
        self,
        view: str | Vec3 = "iso",
        *,
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        deflection: float = 0.05,
    ) -> HlrProjection:
        from .drawing import resolve_view_dir

        if not self.nodes:
            raise ValueError("Empty assembly has no shapes to project")
        shape_ids = [node.placed.shape_id for node in self.nodes.values()]
        return current_context().kernel.project_hlr(
            shape_ids,
            resolve_view_dir(view),
            up=up,
            include_hidden=include_hidden,
            include_outlines=include_outlines,
            include_smooth=include_smooth,
            section_plane=section_plane,
            deflection=deflection,
        )

    def export_svg(
        self,
        output_path: str | Path,
        *,
        view: str | Vec3 = "3view",
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        show_dims: bool = True,
        margin_mm: float = 10.0,
        title: str = "",
        deflection: float = 0.05,
    ) -> Path:
        from .drawing import THREE_VIEW_ORDER, write_svg

        if isinstance(view, str) and view.strip().lower() == "3view":
            views = {
                name: self.project_hlr(
                    name,
                    up=up,
                    include_hidden=include_hidden,
                    include_outlines=include_outlines,
                    include_smooth=include_smooth,
                    section_plane=section_plane,
                    deflection=deflection,
                )
                for name in THREE_VIEW_ORDER
            }
            return write_svg(
                views,
                output_path,
                margin_mm=margin_mm,
                show_hidden=include_hidden,
                show_dims=show_dims,
                title=title or self.name,
            )
        proj = self.project_hlr(
            view,
            up=up,
            include_hidden=include_hidden,
            include_outlines=include_outlines,
            include_smooth=include_smooth,
            section_plane=section_plane,
            deflection=deflection,
        )
        return write_svg(
            proj,
            output_path,
            margin_mm=margin_mm,
            show_hidden=include_hidden,
            show_dims=show_dims,
            title=title or self.name,
        )

    def export_dxf(
        self,
        output_path: str | Path,
        *,
        view: str | Vec3 = "top",
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        deflection: float = 0.05,
    ) -> Path:
        from .drawing import write_dxf

        proj = self.project_hlr(
            view,
            up=up,
            include_hidden=include_hidden,
            include_outlines=include_outlines,
            include_smooth=include_smooth,
            section_plane=section_plane,
            deflection=deflection,
        )
        return write_dxf(proj, output_path, include_hidden=include_hidden)

    def verify_poses(
        self,
        poses: Sequence[str] | Mapping[str, Mapping[str, JointValue]] | None = None,
        *,
        sweep: Mapping[str, tuple[float, float, int]] | None = None,
        min_clearance: float = 0.0,
        exclude_adjacent: bool = True,
        exclude_pairs: Sequence[tuple[str, str]] = (),
        overlap_tol: float = 1e-3,
    ) -> PoseSweepReport:
        """Check named samples and the Cartesian product of swept joint ranges."""
        if not 0 <= min_clearance < math.inf or not 0 <= overlap_tol < math.inf:
            raise ValueError(
                "Clearance and overlap tolerances must be finite and nonnegative"
            )
        excluded = self.adjacent_pairs() if exclude_adjacent else set()
        excluded.update(tuple(sorted(pair)) for pair in exclude_pairs)
        if poses is None:
            poses = (self.poses or {"default": {}}) if not sweep else {}

        def samples():
            if isinstance(poses, Mapping):
                yield from poses.items()
            else:
                for name in poses:
                    yield name, name
            if sweep:
                ranges = []
                for lo, hi, steps in sweep.values():
                    if steps < 1:
                        raise ValueError("Sweep requires at least one step")
                    ranges.append(np.linspace(lo, hi, steps).tolist())
                for i, point in enumerate(product(*ranges)):
                    yield f"sweep[{i}]", dict(zip(sweep, point))

        # Kernels discard overlaps <= 1e-6 mm³ unless the distance query
        # includes contact (with a 1e-9 mm epsilon). Filter candidates below.
        query_clearance = min_clearance
        if overlap_tol < 1e-6:
            query_clearance = max(query_clearance, 1e-8)
        results = []
        for name, pose in samples():
            values = {key: j.default for key, j in self.joints.items()}
            values.update(self.poses.get(pose, {}) if isinstance(pose, str) else pose)
            # Temporary samples must not change subsequent name-based expectations.
            ctx = current_context()
            registered = ctx.named_parts
            try:
                ctx.named_parts = {}
                solved = self.solve_pose(pose)
                pairs = [
                    p
                    for p in solved.check_interferences(query_clearance)
                    if tuple(sorted((p.part_a, p.part_b))) not in excluded
                ]
            except (ValueError, KernelError) as exc:
                results.append(
                    PoseCheckResult(name, values, False, (), (), error=str(exc))
                )
                continue
            finally:
                ctx.named_parts = registered
            overlaps = tuple(p for p in pairs if p.overlap_volume > overlap_tol)
            violations = tuple(p for p in pairs if p.min_distance < min_clearance)
            results.append(
                PoseCheckResult(
                    name,
                    values,
                    not overlaps and not violations,
                    overlaps,
                    violations,
                    min((p.min_distance for p in pairs), default=None),
                )
            )
        if not results:
            raise ValueError("Pose verification requires at least one sample")
        return PoseSweepReport(all(r.passed for r in results), tuple(results))


def _place(
    part: Part, world: Mat4, name: str, color: Color | None, allow_multi_solid: bool
) -> Part:
    placed = part if world == mat4_identity() else part.transform(world)
    if allow_multi_solid:
        placed = placed.as_multi_solid()
    return placed.named(name, color)


def expect_poses_valid(
    assembly: Assembly,
    poses: Sequence[str] | Mapping[str, Mapping[str, JointValue]] | None = None,
    *,
    sweep: Mapping[str, tuple[float, float, int]] | None = None,
    min_clearance: float = 0.0,
    exclude_adjacent: bool = True,
    exclude_pairs: Sequence[tuple[str, str]] = (),
    overlap_tol: float = 1e-3,
    name: str = "",
) -> PoseSweepReport:
    report = assembly.verify_poses(
        poses,
        sweep=sweep,
        min_clearance=min_clearance,
        exclude_adjacent=exclude_adjacent,
        exclude_pairs=exclude_pairs,
        overlap_tol=overlap_tol,
    )
    failures = []
    for result in report.results:
        if result.passed:
            continue
        detail = result.error or ", ".join(
            f"{p.part_a}/{p.part_b} overlap={p.overlap_volume:g} mm³ gap={p.min_distance:g} mm"
            for p in dict.fromkeys(result.interferences + result.clearance_violations)
        )
        failures.append(f"{result.pose_name} {result.joint_values}: {detail}")
    expect_custom(
        name or "poses_valid",
        report.passed,
        "; ".join(failures) or "All poses valid",
        len(failures),
        0,
        clearances=[p for r in report.results for p in r.clearance_violations],
    )
    return report


ModelOutput = Part | Assembly
