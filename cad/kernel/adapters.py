"""Optional native binding contracts for the build-scoped Kernel API.

Expose an instance factory Kernel() (or SmApiBrep() for NVIDIA), or module
functions with the protocol names and argument order below. The bridge owns
the native handle arena, converts mm/Z-up/radians and protocol dataclasses,
and translates SDK diagnostics to KernelError. No native pointers cross it.

SMLib: wrap SmApiBrep curve/wire/face constructors, primitives, extrusion,
revolution, skin (loft), sweep, boolean, blend, chamfer, shell, draft and
placement operations. Use its topology traversal, manifold validator, mass
properties and closest-point routines for queries. Return triangle/segment
ranges from the USD BRep tessellator and use the PrelimBrep STEP converters.

next.BREP.io: expose BREP_construction for profiles, primitives, sweeps,
lofts and transforms, BREP_boolean for CSG and interference, BREP_blend
for fillets/chamfers, BREP_offset for shell/draft, BREP_topology for
traversal, validation, mass and tessellation, BREP_geometry for distance
and native STEP I/O for named parts. Build the brep_kernel PyO3 extension
with maturin in the Python environment running the build.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from importlib import import_module
from typing import Literal

from .protocol import (
    BBox,
    CoonsStyle,
    Curve2D,
    Curve3D,
    CurveEval,
    DistanceResult,
    EdgeId,
    EntityDescriptor,
    ExportMeshOptions,
    FaceId,
    FallbackRecord,
    FilletShape,
    FillingContinuity,
    GlueMode,
    HlrProjection,
    ImportedPartInfo,
    Interference,
    KernelCapabilities,
    KernelError,
    MassProperties,
    Mat4,
    MeshOptions,
    OffsetJoin,
    Plane,
    PointClassification,
    PrincipalInertia,
    SectionResult,
    ShapeId,
    StepSchema,
    SurfaceEval,
    Tessellation,
    ValidationResult,
    Vec3,
    WireId,
)


class _NativeAdapter:
    name: str
    modules: tuple[str, ...]
    guidance: str
    usd = False

    def __init__(self):
        self._native = None
        self._version = "unavailable"
        for module_name in self.modules:
            try:
                module = import_module(module_name)
                factory = getattr(module, "Kernel", None) or getattr(
                    module, "SmApiBrep", None
                )
                bridge = factory() if factory else module
            except (ImportError, OSError):
                continue
            # A USD schema alone does not provide geometry operations.
            if callable(getattr(bridge, "make_box", None)):
                self._native = bridge
                self._version = str(getattr(module, "__version__", "unknown"))
                break

    def capabilities(self) -> KernelCapabilities:
        if hasattr(self._native, "capabilities"):
            return replace(
                self._native.capabilities(), name=self.name, usd_brep_native=self.usd
            )
        return KernelCapabilities(
            self.name, self._version, False, False, False, False, False, self.usd
        )

    def _call(self, op, *args, **kwargs):
        method = getattr(self._native, op, None)
        if not callable(method):
            msg = (
                self.guidance
                if self._native is None
                else f"Installed {self.name} bridge lacks {op}"
            )
            raise KernelError("UNSUPPORTED_OP", op, msg)
        return method(*args, **kwargs)

    def close(self) -> None:
        if hasattr(self._native, "close"):
            self._native.close()

    def last_face_history(self) -> Mapping[FaceId, tuple[FaceId, ...]] | None:
        if hasattr(self._native, "last_face_history"):
            return self._native.last_face_history()
        return None

    def fallbacks(self) -> list[FallbackRecord]:
        if hasattr(self._native, "fallbacks"):
            return list(self._native.fallbacks())
        return []

    def clear_fallbacks(self) -> None:
        if hasattr(self._native, "clear_fallbacks"):
            self._native.clear_fallbacks()

    def make_wire(self, curves: Sequence[Curve2D], plane: Plane) -> WireId:
        return self._call("make_wire", curves, plane)

    def make_wire_3d(self, curves: Sequence[Curve3D]) -> WireId:
        return self._call("make_wire_3d", curves)

    def make_face(self, outer: WireId, holes: Sequence[WireId] = ()) -> FaceId:
        return self._call("make_face", outer, holes)

    def make_bspline_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        u_degree: int = 3,
        v_degree: int = 3,
        weights: Sequence[Sequence[float]] | None = None,
        u_periodic: bool = False,
        v_periodic: bool = False,
    ) -> ShapeId:
        return self._call(
            "make_bspline_surface",
            poles,
            u_degree=u_degree,
            v_degree=v_degree,
            weights=weights,
            u_periodic=u_periodic,
            v_periodic=v_periodic,
        )

    def interpolate_surface(
        self,
        points: Sequence[Sequence[Vec3]],
        *,
        min_degree: int = 3,
        max_degree: int = 8,
        tolerance: float = 1e-4,
    ) -> ShapeId:
        return self._call(
            "interpolate_surface",
            points,
            min_degree=min_degree,
            max_degree=max_degree,
            tolerance=tolerance,
        )

    def make_bezier_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        weights: Sequence[Sequence[float]] | None = None,
    ) -> ShapeId:
        return self._call("make_bezier_surface", poles, weights=weights)

    def make_coons_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        style: CoonsStyle = "coons",
    ) -> ShapeId:
        return self._call("make_coons_surface", boundary_wires, style=style)

    def make_filling_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        continuity: FillingContinuity = "g0",
        support_faces: Sequence[tuple[int, FaceId]] = (),
        constraint_points: Sequence[Vec3] = (),
        degree: int = 3,
    ) -> ShapeId:
        return self._call(
            "make_filling_surface",
            boundary_wires,
            continuity=continuity,
            support_faces=support_faces,
            constraint_points=constraint_points,
            degree=degree,
        )

    def make_ruled_surface(self, wire_a: WireId, wire_b: WireId) -> ShapeId:
        return self._call("make_ruled_surface", wire_a, wire_b)

    def make_extruded_surface(
        self, wire: WireId, direction: Vec3, distance: float
    ) -> ShapeId:
        return self._call("make_extruded_surface", wire, direction, distance)

    def make_revolved_surface(
        self, wire: WireId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId:
        return self._call(
            "make_revolved_surface", wire, axis_origin, axis_dir, angle_rad
        )

    def make_planar_surface(
        self, outer: WireId, holes: Sequence[WireId] = ()
    ) -> ShapeId:
        return self._call("make_planar_surface", outer, holes)

    def sew_shapes(
        self,
        shapes: Sequence[ShapeId],
        *,
        tolerance: float = 1e-4,
        make_solid: bool = True,
    ) -> ShapeId:
        return self._call(
            "sew_shapes", shapes, tolerance=tolerance, make_solid=make_solid
        )

    def make_box(self, dx: float, dy: float, dz: float, plane: Plane) -> ShapeId:
        return self._call("make_box", dx, dy, dz, plane)

    def make_cylinder(self, radius: float, height: float, plane: Plane) -> ShapeId:
        return self._call("make_cylinder", radius, height, plane)

    def make_cone(self, r1: float, r2: float, height: float, plane: Plane) -> ShapeId:
        return self._call("make_cone", r1, r2, height, plane)

    def make_sphere(self, radius: float, center: Vec3) -> ShapeId:
        return self._call("make_sphere", radius, center)

    def make_torus(
        self,
        major_radius: float,
        minor_radius: float,
        plane: Plane,
        angle_rad: float = math.tau,
    ) -> ShapeId:
        return self._call("make_torus", major_radius, minor_radius, plane, angle_rad)

    def make_wedge(
        self,
        dx: float,
        dy: float,
        dz: float,
        xmin: float,
        zmin: float,
        xmax: float,
        zmax: float,
        plane: Plane,
    ) -> ShapeId:
        return self._call("make_wedge", dx, dy, dz, xmin, zmin, xmax, zmax, plane)

    def extrude(
        self,
        face: FaceId,
        distance: float,
        symmetric: bool = False,
        *,
        draft_angle_rad: float = 0.0,
    ) -> ShapeId:
        if draft_angle_rad != 0.0:
            return self._call(
                "extrude",
                face,
                distance,
                symmetric,
                draft_angle_rad=draft_angle_rad,
            )
        return self._call("extrude", face, distance, symmetric)

    def revolve(
        self, face: FaceId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId:
        return self._call("revolve", face, axis_origin, axis_dir, angle_rad)

    def sweep(
        self,
        profile: FaceId | WireId | Sequence[FaceId | WireId],
        path: WireId,
        *,
        mode: Literal[
            "corrected_frenet", "frenet", "fixed", "fixed_binormal"
        ] = "corrected_frenet",
        binormal: Vec3 | None = None,
        aux_spine: WireId | None = None,
        aux_contact: Literal["none", "contact", "contact_on_border"] = "none",
        transition: Literal["transformed", "round", "right"] = "transformed",
        scale_law: Sequence[tuple[float, float]] | None = None,
        make_solid: bool = True,
    ) -> ShapeId:
        kwargs: dict[str, object] = {}
        if mode != "corrected_frenet":
            kwargs["mode"] = mode
        if binormal is not None:
            kwargs["binormal"] = binormal
        if aux_spine is not None:
            kwargs["aux_spine"] = aux_spine
        if aux_contact != "none":
            kwargs["aux_contact"] = aux_contact
        if transition != "transformed":
            kwargs["transition"] = transition
        if scale_law is not None:
            kwargs["scale_law"] = scale_law
        if not make_solid:
            kwargs["make_solid"] = make_solid
        return self._call("sweep", profile, path, **kwargs)

    def loft(
        self,
        profiles: Sequence[WireId | FaceId],
        ruled: bool = False,
        *,
        guides: Sequence[WireId] = (),
        continuity: Literal["c0", "g1", "c1", "g2", "c2"] = "c2",
        smoothing: bool = False,
        check_compatibility: bool = True,
        start_vertex: Vec3 | None = None,
        end_vertex: Vec3 | None = None,
        solid: bool = True,
    ) -> ShapeId:
        kwargs: dict[str, object] = {}
        if guides:
            kwargs["guides"] = guides
        if continuity != "c2":
            kwargs["continuity"] = continuity
        if smoothing:
            kwargs["smoothing"] = smoothing
        if not check_compatibility:
            kwargs["check_compatibility"] = check_compatibility
        if start_vertex is not None:
            kwargs["start_vertex"] = start_vertex
        if end_vertex is not None:
            kwargs["end_vertex"] = end_vertex
        if not solid:
            kwargs["solid"] = solid
        return self._call("loft", profiles, ruled, **kwargs)

    def boolean(
        self,
        op: Literal["union", "cut", "intersect"],
        target: ShapeId,
        tools: Sequence[ShapeId],
        *,
        fuzzy_tol: float = 0.0,
        glue: GlueMode = "off",
        simplify: bool = False,
        allow_fallback: bool = True,
    ) -> ShapeId:
        kwargs: dict[str, object] = {}
        if fuzzy_tol != 0.0:
            kwargs["fuzzy_tol"] = fuzzy_tol
        if glue != "off":
            kwargs["glue"] = glue
        if simplify:
            kwargs["simplify"] = simplify
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        return self._call("boolean", op, target, tools, **kwargs)

    def split(
        self,
        target: ShapeId,
        tools: Sequence[ShapeId | Plane],
        *,
        fuzzy_tol: float = 0.0,
        keep_merged: bool = False,
    ) -> list[ShapeId]:
        return self._call(
            "split", target, tools, fuzzy_tol=fuzzy_tol, keep_merged=keep_merged
        )

    def section(
        self,
        shape: ShapeId,
        tool: Plane | ShapeId,
        *,
        approximate: bool = True,
        deflection: float = 0.05,
    ) -> SectionResult:
        return self._call(
            "section", shape, tool, approximate=approximate, deflection=deflection
        )

    def project_wire(
        self,
        wire: WireId,
        target: ShapeId,
        *,
        direction: Vec3 | None = None,
    ) -> list[WireId]:
        return self._call("project_wire", wire, target, direction=direction)

    def imprint(
        self,
        shape: ShapeId,
        wire: WireId,
        *,
        direction: Vec3 | None = None,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId:
        return self._call(
            "imprint", shape, wire, direction=direction, fuzzy_tol=fuzzy_tol
        )

    def wrap_cylinder(
        self,
        curves: Sequence[Curve2D],
        radius: float,
        plane: Plane,
        *,
        depth: float = 0.0,
        outward: bool = True,
        holes: Sequence[Sequence[Curve2D]] = (),
    ) -> ShapeId:
        kwargs: dict[str, object] = {"depth": depth, "outward": outward}
        if holes:
            kwargs["holes"] = holes
        return self._call("wrap_cylinder", curves, radius, plane, **kwargs)

    def heal(
        self,
        shape: ShapeId,
        *,
        unify_same_domain: bool = True,
        fix_small_faces: bool = True,
        sew: bool = False,
        tolerance: float = 1e-4,
    ) -> ShapeId:
        return self._call(
            "heal",
            shape,
            unify_same_domain=unify_same_domain,
            fix_small_faces=fix_small_faces,
            sew=sew,
            tolerance=tolerance,
        )

    def defeature(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        *,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId:
        return self._call("defeature", shape, faces, fuzzy_tol=fuzzy_tol)

    def fillet(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        radius: float,
        *,
        fillet_shape: FilletShape = "rational",
        allow_fallback: bool = True,
        allow_radius_fallback: bool = False,
    ) -> ShapeId:
        kwargs: dict[str, object] = {}
        if fillet_shape != "rational":
            kwargs["fillet_shape"] = fillet_shape
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        if allow_radius_fallback:
            kwargs["allow_radius_fallback"] = allow_radius_fallback
        return self._call("fillet", shape, edges, radius, **kwargs)

    def fillet_variable(
        self,
        shape: ShapeId,
        edge_radii: Sequence[tuple[EdgeId, Sequence[tuple[float, float]]]],
        *,
        fillet_shape: FilletShape = "rational",
    ) -> ShapeId:
        return self._call(
            "fillet_variable", shape, edge_radii, fillet_shape=fillet_shape
        )

    def chamfer(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        d1: float,
        d2: float | None = None,
        *,
        ref_face: FaceId | None = None,
        allow_fallback: bool = True,
        allow_radius_fallback: bool = False,
    ) -> ShapeId:
        kwargs: dict[str, object] = {}
        if ref_face is not None:
            kwargs["ref_face"] = ref_face
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        if allow_radius_fallback:
            kwargs["allow_radius_fallback"] = allow_radius_fallback
        return self._call("chamfer", shape, edges, d1, d2, **kwargs)

    def chamfer_angle(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        distance: float,
        angle_rad: float,
        ref_face: FaceId,
    ) -> ShapeId:
        return self._call("chamfer_angle", shape, edges, distance, angle_rad, ref_face)

    def shell(
        self,
        shape: ShapeId,
        open_faces: Sequence[FaceId],
        thickness: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> ShapeId:
        kwargs: dict[str, object] = {}
        if join != "arc":
            kwargs["join"] = join
        if tolerance != 1e-5:
            kwargs["tolerance"] = tolerance
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        return self._call("shell", shape, open_faces, thickness, **kwargs)

    def offset_3d(
        self,
        shape: ShapeId,
        distance: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> ShapeId:
        kwargs: dict[str, object] = {"join": join, "tolerance": tolerance}
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        return self._call("offset_3d", shape, distance, **kwargs)

    def thicken(
        self,
        target: ShapeId | FaceId,
        thickness: float,
        *,
        symmetric: bool = False,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-4,
        allow_fallback: bool = True,
    ) -> ShapeId:
        kwargs: dict[str, object] = {
            "symmetric": symmetric,
            "join": join,
            "tolerance": tolerance,
        }
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        return self._call("thicken", target, thickness, **kwargs)

    def draft(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        pull_dir: Vec3,
        angle_rad: float,
        neutral_plane: Plane,
    ) -> ShapeId:
        return self._call("draft", shape, faces, pull_dir, angle_rad, neutral_plane)

    def transform(self, shape: ShapeId, matrix: Mat4) -> ShapeId:
        return self._call("transform", shape, matrix)

    def mirror(self, shape: ShapeId, plane: Plane) -> ShapeId:
        return self._call("mirror", shape, plane)

    def entities(
        self, shape: ShapeId, kind: Literal["solid", "face", "edge", "vertex"]
    ) -> list[EntityDescriptor]:
        return self._call("entities", shape, kind)

    def validate(
        self, shape: ShapeId, allow_multi_solid: bool = False
    ) -> ValidationResult:
        return self._call("validate", shape, allow_multi_solid)

    def bounding_box(self, shape: ShapeId) -> BBox:
        return self._call("bounding_box", shape)

    def mass_properties(self, shape: ShapeId) -> MassProperties:
        return self._call("mass_properties", shape)

    def principal_inertia(self, shape: ShapeId) -> PrincipalInertia:
        return self._call("principal_inertia", shape)

    def classify_point(
        self, shape: ShapeId, point: Vec3, tol: float = 1e-6
    ) -> PointClassification:
        return self._call("classify_point", shape, point, tol=tol)

    def classify_points(
        self, shape: ShapeId, points: Sequence[Vec3], tol: float = 1e-6
    ) -> list[PointClassification]:
        return self._call("classify_points", shape, points, tol=tol)

    def closest_point(self, shape: ShapeId, point: Vec3) -> DistanceResult:
        return self._call("closest_point", shape, point)

    def eval_face(
        self, shape: ShapeId, face: FaceId, u_norm: float = 0.5, v_norm: float = 0.5
    ) -> SurfaceEval:
        return self._call("eval_face", shape, face, u_norm=u_norm, v_norm=v_norm)

    def eval_edge(
        self, shape: ShapeId, edge: EdgeId, t_norm: float = 0.5
    ) -> CurveEval:
        return self._call("eval_edge", shape, edge, t_norm=t_norm)

    def adjacent_faces(
        self, shape: ShapeId, face: FaceId
    ) -> list[EntityDescriptor]:
        return self._call("adjacent_faces", shape, face)

    def face_edges(self, shape: ShapeId, face: FaceId) -> list[EntityDescriptor]:
        return self._call("face_edges", shape, face)

    def edge_faces(self, shape: ShapeId, edge: EdgeId) -> list[EntityDescriptor]:
        return self._call("edge_faces", shape, edge)

    def tangent_edges(
        self, shape: ShapeId, edge: EdgeId, angle_tol_rad: float = 1e-2
    ) -> list[EntityDescriptor]:
        return self._call("tangent_edges", shape, edge, angle_tol_rad=angle_tol_rad)

    def min_distance(self, a: ShapeId, b: ShapeId) -> DistanceResult:
        return self._call("min_distance", a, b)

    def interference(
        self, parts: Mapping[str, ShapeId], clearance_tol: float = 0.0
    ) -> list[Interference]:
        return self._call("interference", parts, clearance_tol)

    def tessellate(
        self,
        shape: ShapeId,
        linear_deflection: float = 0.05,
        angular_deflection: float = 0.25,
        *,
        options: MeshOptions | None = None,
    ) -> Tessellation:
        if options is not None:
            return self._call(
                "tessellate",
                shape,
                linear_deflection,
                angular_deflection,
                options=options,
            )
        return self._call("tessellate", shape, linear_deflection, angular_deflection)

    def import_step(self, path: str) -> dict[str, ShapeId]:
        return self._call("import_step", path)

    def import_step_metadata(self, path: str) -> list[ImportedPartInfo]:
        return self._call("import_step_metadata", path)

    def export_step(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        colors: Mapping[str, tuple[float, float, float]] | None = None,
        groups: Mapping[str, str] | None = None,
        materials: Mapping[str, tuple[str, float]] | None = None,
        schema: StepSchema | None = None,
    ) -> None:
        kwargs: dict[str, object] = {}
        if colors is not None:
            kwargs["colors"] = colors
        if groups is not None:
            kwargs["groups"] = groups
        if materials is not None:
            kwargs["materials"] = materials
        if schema is not None:
            kwargs["schema"] = schema
        return self._call("export_step", parts, path, **kwargs)

    def export_iges(
        self, parts: Mapping[str, tuple[ShapeId, Mat4]], path: str
    ) -> None:
        return self._call("export_iges", parts, path)

    def import_iges(self, path: str) -> dict[str, ShapeId]:
        return self._call("import_iges", path)

    def export_brep(self, shape: ShapeId | list[ShapeId], path: str) -> None:
        return self._call("export_brep", shape, path)

    def import_brep(self, path: str) -> ShapeId:
        return self._call("import_brep", path)

    def export_stl(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        ascii_mode: bool = False,
        mesh_options: ExportMeshOptions | None = None,
    ) -> None:
        return self._call(
            "export_stl",
            parts,
            path,
            ascii_mode=ascii_mode,
            mesh_options=mesh_options,
        )

    def import_stl(self, path: str) -> ShapeId:
        return self._call("import_stl", path)

    def export_gltf(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        colors: Mapping[str, tuple[float, float, float]] | None = None,
        groups: Mapping[str, str] | None = None,
        binary: bool = True,
        mesh_options: ExportMeshOptions | None = None,
    ) -> None:
        return self._call(
            "export_gltf",
            parts,
            path,
            colors=colors,
            groups=groups,
            binary=binary,
            mesh_options=mesh_options,
        )

    def project_hlr(
        self,
        shapes: Sequence[ShapeId],
        view_dir: Vec3,
        *,
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        deflection: float = 0.05,
    ) -> HlrProjection:
        return self._call(
            "project_hlr",
            shapes,
            view_dir,
            up=up,
            include_hidden=include_hidden,
            include_outlines=include_outlines,
            include_smooth=include_smooth,
            section_plane=section_plane,
            deflection=deflection,
        )


class SmlibKernel(_NativeAdapter):
    """NVIDIA USD BRep via the SmApiBrep bridge documented above."""

    name = "smlib"
    modules = ("smlib", "pxr.UsdBrep")
    usd = True
    guidance = (
        "NVIDIA USD BRep (SmApiBrep) native bindings not installed. "
        "Install the NVIDIA USD BRep SDK with the smlib or pxr.UsdBrep "
        "Python bridge and add its library directory to the loader path."
    )


class RustBrepKernel(_NativeAdapter):
    """next.BREP.io via the brep_kernel PyO3 bridge documented above."""

    name = "rust_brep"
    modules = ("brep_kernel",)
    guidance = (
        "next.BREP.io PyO3 module 'brep_kernel' not installed. "
        "Install its matching wheel or run maturin develop --release "
        "in the brep_kernel binding project."
    )
