"""Build-scoped geometry handles and values in millimeters, Z-up, radians."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NewType, Protocol

import numpy as np

ShapeId = NewType("ShapeId", int)  # Solid, Shell, or Compound
FaceId = NewType("FaceId", int)
EdgeId = NewType("EdgeId", int)
WireId = NewType("WireId", int)

Vec3 = tuple[float, float, float]
Mat4 = tuple[float, ...]  # 16-element row-major rigid transform (mm)
FilletShape = Literal["rational", "quasi_angular", "polynomial"]
OffsetJoin = Literal["arc", "intersection"]
FillingContinuity = Literal["g0", "g1", "g2"]
CoonsStyle = Literal["stretch", "coons", "curved"]
GlueMode = Literal["off", "shift", "full"]
PointClassification = Literal["in", "out", "on"]
StepSchema = Literal["AP242DIS", "AP214CD", "AP203"]
HlrLayer = Literal[
    "visible",
    "hidden",
    "outline_visible",
    "outline_hidden",
    "smooth",
    "section",
]


@dataclass(frozen=True)
class Plane:
    origin: Vec3
    normal: Vec3
    x_dir: Vec3

    @classmethod
    def xy(cls, z: float = 0.0) -> Plane:
        return cls((0, 0, z), (0, 0, 1), (1, 0, 0))

    @classmethod
    def xz(cls, y: float = 0.0) -> Plane:
        # Local Y points along world Z.
        return cls((0, y, 0), (0, -1, 0), (1, 0, 0))

    @classmethod
    def yz(cls, x: float = 0.0) -> Plane:
        return cls((x, 0, 0), (1, 0, 0), (0, 1, 0))

    @classmethod
    def from_normal(
        cls, origin: Vec3, normal: Vec3, x_dir: Vec3 | None = None
    ) -> Plane:
        """Project the preferred X direction into the plane."""
        n = _unit(normal)
        if x_dir is None:
            x_dir = (1, 0, 0) if abs(n[0]) < 0.99 else (0, 1, 0)
        y = np.cross(n, _unit(x_dir))
        if math.hypot(*y) < 1e-12:
            raise ValueError("x_dir must not be parallel to normal")
        return cls(origin, n, _unit(np.cross(y, n)))


def _unit(v: Vec3) -> Vec3:
    length = math.hypot(*v)
    if not length or not math.isfinite(length):
        raise ValueError("direction must be finite and nonzero")
    x, y, z = v
    return float(x / length), float(y / length), float(z / length)


# --- 2D curve segments (in Plane local 2D coords, mm) ---
@dataclass(frozen=True)
class Line2D:
    start: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class Arc2D:
    start: tuple[float, float]
    mid: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class Circle2D:
    center: tuple[float, float]
    radius: float


@dataclass(frozen=True)
class Ellipse2D:
    center: tuple[float, float]
    major_radius: float
    minor_radius: float
    rotation_rad: float = 0.0
    start_rad: float = 0.0
    end_rad: float = math.tau


@dataclass(frozen=True)
class Bezier2D:
    control_points: Sequence[tuple[float, float]]
    weights: Sequence[float] | None = None


@dataclass(frozen=True)
class Spline2D:
    points: Sequence[tuple[float, float]]
    closed: bool = False
    start_tangent: tuple[float, float] | None = None
    end_tangent: tuple[float, float] | None = None


Curve2D = Line2D | Arc2D | Circle2D | Ellipse2D | Spline2D | Bezier2D


# --- 3D space curves (world coords, mm, radians) ---
@dataclass(frozen=True)
class Line3D:
    start: Vec3
    end: Vec3


@dataclass(frozen=True)
class Arc3D:
    start: Vec3
    mid: Vec3
    end: Vec3


@dataclass(frozen=True)
class Circle3D:
    plane: Plane
    radius: float


@dataclass(frozen=True)
class Ellipse3D:
    plane: Plane
    major_radius: float
    minor_radius: float
    start_rad: float = 0.0
    end_rad: float = math.tau


@dataclass(frozen=True)
class Spline3D:
    points: Sequence[Vec3]
    closed: bool = False
    start_tangent: Vec3 | None = None
    end_tangent: Vec3 | None = None


@dataclass(frozen=True)
class Bezier3D:
    control_points: Sequence[Vec3]
    weights: Sequence[float] | None = None


@dataclass(frozen=True)
class Helix3D:
    pitch: float
    height: float
    radius: float
    plane: Plane = field(default_factory=Plane.xy)
    top_radius: float | None = None
    left_handed: bool = False
    start_angle_rad: float = 0.0


Curve3D = Line3D | Arc3D | Circle3D | Ellipse3D | Spline3D | Bezier3D | Helix3D


# --- Normalized descriptors & results ---
@dataclass(frozen=True)
class BBox:
    min_pt: Vec3
    max_pt: Vec3

    @property
    def size(self) -> Vec3:
        return tuple(b - a for a, b in zip(self.min_pt, self.max_pt))

    @property
    def center(self) -> Vec3:
        return tuple((a + b) / 2 for a, b in zip(self.min_pt, self.max_pt))


@dataclass(frozen=True)
class EntityDescriptor:
    id: int
    kind: Literal["solid", "face", "edge", "vertex"]
    geom_type: Literal[
        "plane",
        "cylinder",
        "cone",
        "sphere",
        "torus",
        "nurbs",
        "line",
        "circle",
        "ellipse",
        "bspline",
        "point",
        "solid",
    ]
    bbox: BBox
    centroid: Vec3
    area_or_length: float
    normal_or_axis: Vec3 | None = None
    radius: float | None = None
    signature: str = (
        ""  # stable geometric hash (quantized type + centroid + normal + measure)
    )


@dataclass(frozen=True)
class MassProperties:
    volume: float  # mm^3
    surface_area: float  # mm^2
    center_of_mass: Vec3  # mm
    inertia_tensor: tuple[tuple[float, float, float], ...]  # unit density


@dataclass(frozen=True)
class PrincipalInertia:
    moments: Vec3  # principal moments (unit density, mm^5)
    axes: tuple[Vec3, Vec3, Vec3]  # corresponding unit principal axes
    radii_of_gyration: Vec3  # mm


@dataclass(frozen=True)
class SurfaceEval:
    point: Vec3
    normal: Vec3  # outward face unit normal
    d1u: Vec3
    d1v: Vec3
    gaussian_curvature: float | None = None
    mean_curvature: float | None = None
    min_curvature: float | None = None
    max_curvature: float | None = None
    min_curvature_dir: Vec3 | None = None
    max_curvature_dir: Vec3 | None = None


@dataclass(frozen=True)
class CurveEval:
    point: Vec3
    tangent: Vec3  # oriented unit tangent
    curvature: float


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    is_closed_manifold: bool
    solid_count: int
    issues: tuple[str, ...]


@dataclass(frozen=True)
class DistanceResult:
    distance: float
    point_a: Vec3
    point_b: Vec3


@dataclass(frozen=True)
class Interference:
    part_a: str
    part_b: str
    overlap_volume: float  # > 0 => collision
    min_distance: float  # 0 if touching/colliding


@dataclass(frozen=True)
class MeshOptions:
    linear_deflection: float = 0.05
    angular_deflection: float = 0.25
    relative: bool = False
    in_parallel: bool = True
    min_size: float | None = None
    interior_deflection: float | None = None
    control_surface_deflection: bool = True
    force_face_deflection: bool = False


ExportMeshOptions = MeshOptions | Mapping[str, MeshOptions]


@dataclass(frozen=True)
class ImportedPartInfo:
    name: str
    shape_id: ShapeId
    color: tuple[float, float, float] | None = None
    material_name: str | None = None
    density_g_cm3: float | None = None
    group: str | None = None


@dataclass(frozen=True)
class Tessellation:
    positions: np.ndarray  # float32 (N, 3)
    normals: np.ndarray  # float32 (N, 3)
    indices: np.ndarray  # uint32  (T, 3)
    edge_positions: np.ndarray  # float32 (E, 3) line-list pairs
    face_tri_ranges: np.ndarray  # uint32  (F, 2) [start_tri, tri_count]
    edge_seg_ranges: np.ndarray  # uint32  (K, 2) [start_seg, seg_count]
    faces: tuple[EntityDescriptor, ...]
    edges: tuple[EntityDescriptor, ...]


@dataclass(frozen=True)
class SectionResult:
    wires: tuple[WireId, ...]
    polylines: tuple[tuple[Vec3, ...], ...]  # discretized 3D polylines in mm
    total_length: float
    planar_area: float | None = None  # exact area when closed loops lie on section plane


@dataclass(frozen=True)
class HlrEdge2D:
    layer: HlrLayer
    kind: Literal["line", "circle", "arc", "polyline"]
    points: tuple[tuple[float, float], ...]
    center: tuple[float, float] | None = None
    radius: float | None = None
    start_rad: float | None = None
    end_rad: float | None = None


@dataclass(frozen=True)
class HlrProjection:
    edges: tuple[HlrEdge2D, ...]
    bbox_min: tuple[float, float]
    bbox_max: tuple[float, float]


@dataclass(frozen=True)
class KernelCapabilities:
    name: str
    version: str
    variable_fillet: bool
    draft: bool
    loft_with_guides: bool
    op_history: bool  # supports modified/generated face tracking
    step_assembly_io: bool
    usd_brep_native: bool
    curves_3d: bool = False
    freeform_surfaces: bool = False
    fuzzy_booleans: bool = False
    defeaturing: bool = False
    hlr_projection: bool = False
    iges_io: bool = False
    brep_io: bool = False


InterferenceResult = Interference
TessellationMesh = Tessellation
KernelErrorCode = Literal[
    "INVALID_INPUT",
    "NON_MANIFOLD",
    "BOOLEAN_FAILED",
    "FILLET_FAILED",
    "SHELL_FAILED",
    "UNSUPPORTED_OP",
    "IO_ERROR",
]


@dataclass(frozen=True)
class FallbackRecord:
    op: str
    strategy: str
    reason: str
    original_params: dict[str, Any] = field(default_factory=dict)
    applied_params: dict[str, Any] = field(default_factory=dict)
    geometry_changed: bool = False


class KernelError(Exception):
    def __init__(
        self,
        code: KernelErrorCode,
        op: str,
        message: str,
        entity_ids: Sequence[int] = (),
        details: Mapping[str, Any] | None = None,
    ):
        super().__init__(f"[{code}] {op}: {message}")
        self.code = code
        self.op = op
        self.message = message
        self.entity_ids = tuple(entity_ids)
        self.details: dict[str, Any] = dict(details or {})

    def __reduce__(self):
        return type(self), (self.code, self.op, self.message, self.entity_ids, self.details)


class Kernel(Protocol):
    """Thin, stateless-handle B-Rep kernel boundary. One instance per build."""

    def capabilities(self) -> KernelCapabilities: ...
    def close(self) -> None: ...  # frees native arena
    def fallbacks(self) -> list[FallbackRecord]: ...
    def clear_fallbacks(self) -> None: ...

    # 1. 2D & 3D Wire / Face Construction
    def make_wire(self, curves: Sequence[Curve2D], plane: Plane) -> WireId: ...
    def make_wire_3d(self, curves: Sequence[Curve3D]) -> WireId: ...
    def make_face(self, outer: WireId, holes: Sequence[WireId] = ()) -> FaceId: ...

    # 1b. Freeform NURBS/Bezier Surfaces, Filling & Surface-to-Solid Sewing
    def make_bspline_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        u_degree: int = 3,
        v_degree: int = 3,
        weights: Sequence[Sequence[float]] | None = None,
        u_periodic: bool = False,
        v_periodic: bool = False,
    ) -> ShapeId: ...
    def interpolate_surface(
        self,
        points: Sequence[Sequence[Vec3]],
        *,
        min_degree: int = 3,
        max_degree: int = 8,
        tolerance: float = 1e-4,
    ) -> ShapeId: ...
    def make_bezier_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        weights: Sequence[Sequence[float]] | None = None,
    ) -> ShapeId: ...
    def make_coons_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        style: CoonsStyle = "coons",
    ) -> ShapeId: ...
    def make_filling_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        continuity: FillingContinuity = "g0",
        support_faces: Sequence[tuple[int, FaceId]] = (),
        constraint_points: Sequence[Vec3] = (),
        degree: int = 3,
    ) -> ShapeId: ...
    def make_ruled_surface(self, wire_a: WireId, wire_b: WireId) -> ShapeId: ...
    def make_extruded_surface(
        self, wire: WireId, direction: Vec3, distance: float
    ) -> ShapeId: ...
    def make_revolved_surface(
        self, wire: WireId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId: ...
    def make_planar_surface(
        self, outer: WireId, holes: Sequence[WireId] = ()
    ) -> ShapeId: ...
    def sew_shapes(
        self,
        shapes: Sequence[ShapeId],
        *,
        tolerance: float = 1e-4,
        make_solid: bool = True,
    ) -> ShapeId: ...

    # 2. 3D Primitives & Feature Generation
    def make_box(self, dx: float, dy: float, dz: float, plane: Plane) -> ShapeId: ...
    def make_cylinder(self, radius: float, height: float, plane: Plane) -> ShapeId: ...
    def make_cone(
        self, r1: float, r2: float, height: float, plane: Plane
    ) -> ShapeId: ...
    def make_sphere(self, radius: float, center: Vec3) -> ShapeId: ...
    def make_torus(
        self,
        major_radius: float,
        minor_radius: float,
        plane: Plane,
        angle_rad: float = math.tau,
    ) -> ShapeId: ...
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
    ) -> ShapeId: ...
    def extrude(
        self,
        face: FaceId,
        distance: float,
        symmetric: bool = False,
        *,
        draft_angle_rad: float = 0.0,
    ) -> ShapeId: ...
    def revolve(
        self, face: FaceId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId:
        """Revolve a planar face about an axis with 0 < abs(angle_rad) <= 2*pi + 1e-9."""
        ...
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
    ) -> ShapeId: ...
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
    ) -> ShapeId: ...

    # 3. Booleans, Local Modifiers & Transforms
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
    ) -> ShapeId: ...
    def split(
        self,
        target: ShapeId,
        tools: Sequence[ShapeId | Plane],
        *,
        fuzzy_tol: float = 0.0,
        keep_merged: bool = False,
    ) -> list[ShapeId]:
        """Split target by plane(s) or shape(s). Returns list of sub-solids (or [merged_shape] if keep_merged=True)."""
        ...
    def section(
        self,
        shape: ShapeId,
        tool: Plane | ShapeId,
        *,
        approximate: bool = True,
        deflection: float = 0.05,
    ) -> SectionResult: ...
    def project_wire(
        self,
        wire: WireId,
        target: ShapeId,
        *,
        direction: Vec3 | None = None,
    ) -> list[WireId]: ...
    def imprint(
        self,
        shape: ShapeId,
        wire: WireId,
        *,
        direction: Vec3 | None = None,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId: ...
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
        """Map closed 2D curves (x=arc_length, y=axial_z) onto cylinder of given radius about plane.normal.
        Optional inner hole loops are subtracted before thickening.
        If depth == 0 returns cylindrical face; if depth > 0 thickens radially into a solid."""
        ...
    def heal(
        self,
        shape: ShapeId,
        *,
        unify_same_domain: bool = True,
        fix_small_faces: bool = True,
        sew: bool = False,
        tolerance: float = 1e-4,
    ) -> ShapeId: ...
    def defeature(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        *,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId: ...
    def fillet(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        radius: float,
        *,
        fillet_shape: FilletShape = "rational",
        allow_fallback: bool = True,
        allow_radius_fallback: bool = False,
    ) -> ShapeId: ...
    def fillet_variable(
        self,
        shape: ShapeId,
        edge_radii: Sequence[tuple[EdgeId, Sequence[tuple[float, float]]]],
        *,
        fillet_shape: FilletShape = "rational",
    ) -> ShapeId:
        """Variable-radius fillet. Each item is (edge_id, [(u_norm, radius), ...]) with u_norm in [0, 1]."""
        ...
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
    ) -> ShapeId: ...
    def chamfer_angle(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        distance: float,
        angle_rad: float,
        ref_face: FaceId,
    ) -> ShapeId: ...
    def shell(
        self,
        shape: ShapeId,
        open_faces: Sequence[FaceId],
        thickness: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> ShapeId: ...
    def offset_3d(
        self,
        shape: ShapeId,
        distance: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> ShapeId: ...
    def thicken(
        self,
        target: ShapeId | FaceId,
        thickness: float,
        *,
        symmetric: bool = False,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-4,
        allow_fallback: bool = True,
    ) -> ShapeId: ...
    def draft(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        pull_dir: Vec3,
        angle_rad: float,
        neutral_plane: Plane,
    ) -> ShapeId: ...
    def transform(self, shape: ShapeId, matrix: Mat4) -> ShapeId:
        """Apply a proper rigid SE(3) transform (finite, bottom row (0,0,0,1), R^T R == I, det(R) == +1).

        Reflections belong exclusively to mirror().
        """
        ...
    def mirror(self, shape: ShapeId, plane: Plane) -> ShapeId: ...

    # 4. Topology & Engineering Queries
    def entities(
        self, shape: ShapeId, kind: Literal["solid", "face", "edge", "vertex"]
    ) -> list[EntityDescriptor]: ...
    def validate(
        self, shape: ShapeId, allow_multi_solid: bool = False
    ) -> ValidationResult: ...
    def bounding_box(self, shape: ShapeId) -> BBox: ...
    def mass_properties(self, shape: ShapeId) -> MassProperties: ...
    def principal_inertia(self, shape: ShapeId) -> PrincipalInertia: ...
    def classify_point(
        self, shape: ShapeId, point: Vec3, tol: float = 1e-6
    ) -> PointClassification: ...
    def classify_points(
        self, shape: ShapeId, points: Sequence[Vec3], tol: float = 1e-6
    ) -> list[PointClassification]: ...
    def closest_point(self, shape: ShapeId, point: Vec3) -> DistanceResult: ...
    def eval_face(
        self, shape: ShapeId, face: FaceId, u_norm: float = 0.5, v_norm: float = 0.5
    ) -> SurfaceEval: ...
    def eval_edge(
        self, shape: ShapeId, edge: EdgeId, t_norm: float = 0.5
    ) -> CurveEval: ...
    def adjacent_faces(
        self, shape: ShapeId, face: FaceId
    ) -> list[EntityDescriptor]: ...
    def face_edges(self, shape: ShapeId, face: FaceId) -> list[EntityDescriptor]: ...
    def edge_faces(self, shape: ShapeId, edge: FaceId) -> list[EntityDescriptor]: ...
    def tangent_edges(
        self, shape: ShapeId, edge: EdgeId, angle_tol_rad: float = 1e-2
    ) -> list[EntityDescriptor]: ...
    def min_distance(self, a: ShapeId, b: ShapeId) -> DistanceResult: ...
    def interference(
        self, parts: Mapping[str, ShapeId], clearance_tol: float = 0.0
    ) -> list[Interference]:
        """Check pairwise collisions and clearance violations.

        When clearance_tol == 0.0, report only colliding pairs with overlap_volume > 1e-6
        (touching parts with min_distance == 0.0 and overlap_volume == 0.0 are not reported).
        When clearance_tol > 0.0, report any pair with overlap_volume > 1e-6 or
        min_distance < clearance_tol - 1e-9.
        """
        ...

    # 5. Tessellation (for viewer + headless renderer) & Exchange
    def tessellate(
        self,
        shape: ShapeId,
        linear_deflection: float = 0.05,
        angular_deflection: float = 0.25,
        *,
        options: MeshOptions | None = None,
    ) -> Tessellation: ...
    def import_step(self, path: str) -> dict[str, ShapeId]: ...
    def import_step_metadata(self, path: str) -> list[ImportedPartInfo]: ...
    def export_step(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        colors: Mapping[str, tuple[float, float, float]] | None = None,
        groups: Mapping[str, str] | None = None,
        materials: Mapping[str, tuple[str, float]] | None = None,
        schema: StepSchema | None = None,
    ) -> None: ...
    def export_iges(
        self, parts: Mapping[str, tuple[ShapeId, Mat4]], path: str
    ) -> None: ...
    def import_iges(self, path: str) -> dict[str, ShapeId]: ...
    def export_brep(self, shape: ShapeId | list[ShapeId], path: str) -> None: ...
    def import_brep(self, path: str) -> ShapeId: ...
    def export_stl(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        ascii_mode: bool = False,
        mesh_options: ExportMeshOptions | None = None,
    ) -> None: ...
    def import_stl(self, path: str) -> ShapeId: ...
    def export_gltf(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        colors: Mapping[str, tuple[float, float, float]] | None = None,
        groups: Mapping[str, str] | None = None,
        binary: bool = True,
        mesh_options: ExportMeshOptions | None = None,
    ) -> None: ...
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
    ) -> HlrProjection: ...

    # 6. Optional provenance hook (returns {new_face_id: source_face_ids} if op_history=True)
    def last_face_history(self) -> Mapping[FaceId, tuple[FaceId, ...]] | None: ...


def compute_entity_signature(
    kind: str,
    geom_type: str,
    centroid: Vec3,
    area_or_length: float,
    normal_or_axis: Vec3 | None = None,
    radius: float | None = None,
    precision: int = 3,
) -> str:
    """Hash geometric properties independently of backend handle allocation."""
    cx, cy, cz = centroid
    q_cent = (
        round(float(cx), precision) or 0.0,
        round(float(cy), precision) or 0.0,
        round(float(cz), precision) or 0.0,
    )
    q_measure = round(float(area_or_length), precision) or 0.0
    if normal_or_axis is None:
        q_axis = None
    else:
        nx, ny, nz = normal_or_axis
        q_axis = (
            round(float(nx), precision) or 0.0,
            round(float(ny), precision) or 0.0,
            round(float(nz), precision) or 0.0,
        )
    q_radius = None if radius is None else (round(float(radius), precision) or 0.0)
    properties = (kind, geom_type, q_cent, q_measure, q_axis, q_radius)
    return hashlib.sha256(repr(properties).encode()).hexdigest()[:16]


def mat4_identity() -> Mat4:
    return (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def mat4_translate(dx: float, dy: float, dz: float) -> Mat4:
    return (1.0, 0.0, 0.0, dx, 0.0, 1.0, 0.0, dy, 0.0, 0.0, 1.0, dz, 0.0, 0.0, 0.0, 1.0)


def mat4_rotate_axis(
    axis: Vec3, angle_rad: float, origin: Vec3 = (0.0, 0.0, 0.0)
) -> Mat4:
    """Right-handed Rodrigues rotation about an axis through origin."""
    x, y, z = _unit(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    r00 = c + t * x * x
    r01 = t * x * y - s * z
    r02 = t * x * z + s * y
    r10 = t * y * x + s * z
    r11 = c + t * y * y
    r12 = t * y * z - s * x
    r20 = t * z * x - s * y
    r21 = t * z * y + s * x
    r22 = c + t * z * z
    ox, oy, oz = origin
    tx = ox - (r00 * ox + r01 * oy + r02 * oz)
    ty = oy - (r10 * ox + r11 * oy + r12 * oz)
    tz = oz - (r20 * ox + r21 * oy + r22 * oz)
    return (
        r00, r01, r02, tx,
        r10, r11, r12, ty,
        r20, r21, r22, tz,
        0.0, 0.0, 0.0, 1.0,
    )


def mat4_multiply(a: Mat4, b: Mat4) -> Mat4:
    """Compose transforms applying b first, then a."""
    (
        a00, a01, a02, a03,
        a10, a11, a12, a13,
        a20, a21, a22, a23,
        a30, a31, a32, a33,
    ) = a
    (
        b00, b01, b02, b03,
        b10, b11, b12, b13,
        b20, b21, b22, b23,
        b30, b31, b32, b33,
    ) = b
    return (
        a00 * b00 + a01 * b10 + a02 * b20 + a03 * b30,
        a00 * b01 + a01 * b11 + a02 * b21 + a03 * b31,
        a00 * b02 + a01 * b12 + a02 * b22 + a03 * b32,
        a00 * b03 + a01 * b13 + a02 * b23 + a03 * b33,
        a10 * b00 + a11 * b10 + a12 * b20 + a13 * b30,
        a10 * b01 + a11 * b11 + a12 * b21 + a13 * b31,
        a10 * b02 + a11 * b12 + a12 * b22 + a13 * b32,
        a10 * b03 + a11 * b13 + a12 * b23 + a13 * b33,
        a20 * b00 + a21 * b10 + a22 * b20 + a23 * b30,
        a20 * b01 + a21 * b11 + a22 * b21 + a23 * b31,
        a20 * b02 + a21 * b12 + a22 * b22 + a23 * b32,
        a20 * b03 + a21 * b13 + a22 * b23 + a23 * b33,
        a30 * b00 + a31 * b10 + a32 * b20 + a33 * b30,
        a30 * b01 + a31 * b11 + a32 * b21 + a33 * b31,
        a30 * b02 + a31 * b12 + a32 * b22 + a33 * b32,
        a30 * b03 + a31 * b13 + a32 * b23 + a33 * b33,
    )


def mat4_apply_point(m: Mat4, pt: Vec3) -> Vec3:
    x, y, z = pt
    return (
        float(m[0] * x + m[1] * y + m[2] * z + m[3]),
        float(m[4] * x + m[5] * y + m[6] * z + m[7]),
        float(m[8] * x + m[9] * y + m[10] * z + m[11]),
    )
