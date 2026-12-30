"""Native Open CASCADE backend. Coordinates are in mm, angles in radians."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import wraps
from itertools import combinations
from typing import Literal

import numpy as np
import OCP
from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeRevol,
    BRepPrimAPI_MakeSphere,
)
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.collections import List_TopoDS_Shape
from OCP.gp import gp_Ax1, gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS

from . import (
    _occt_bop,
    _occt_curves,
    _occt_features,
    _occt_hlr,
    _occt_interop,
    _occt_queries,
    _occt_surfaces,
)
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
    KernelErrorCode,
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
    compute_entity_signature,
)

_TYPES = {
    "face": (TopAbs_FACE, TopoDS.Face),
    "edge": (TopAbs_EDGE, TopoDS.Edge),
    "solid": (TopAbs_SOLID, TopoDS.Solid),
    "vertex": (TopAbs_VERTEX, TopoDS.Vertex),
    "shell": (TopAbs_SHELL, TopoDS.Shell),
}


def _operation(code: KernelErrorCode = "INVALID_INPUT"):
    """Keep native exceptions and arena lookup errors behind the kernel boundary."""

    def decorate(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except KernelError:
                raise
            except KeyError as exc:
                raise KernelError(
                    code, fn.__name__, f"Unknown handle or option {exc}"
                ) from exc
            except Exception as exc:
                raise KernelError(
                    code, fn.__name__, str(exc) or type(exc).__name__
                ) from exc

        return call

    return decorate


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _positive(*values):
    _require(
        all(math.isfinite(x) and x > 0 for x in values),
        "Expected finite positive dimensions",
    )


def _frame(plane):
    _require(
        np.isfinite([plane.origin, plane.normal, plane.x_dir]).all(), "Invalid plane"
    )
    return gp_Ax3(gp_Pnt(*plane.origin), gp_Dir(*plane.normal), gp_Dir(*plane.x_dir))


def _transform(matrix):
    m = np.asarray(matrix, dtype=float).reshape(4, 4)
    r = m[:3, :3]
    _require(
        np.isfinite(m).all()
        and np.allclose(m[3], (0, 0, 0, 1))
        and np.allclose(r.T @ r, np.eye(3), atol=1e-5)
        and np.isclose(np.linalg.det(r), 1.0, atol=1e-5),
        "Expected a proper rigid transform (det=+1)",
    )
    tr = gp_Trsf()
    tr.SetValues(*matrix[:12])
    return tr


def _subshapes(shape, kind):
    typ, cast = _TYPES[kind]
    items = ShapeMap()
    TopExp.MapShapes_s(shape, typ, items)
    return [cast(items.FindKey(i)) for i in range(1, items.Extent() + 1)]


def _has_disconnected_vertex_fan(shape) -> bool:
    """Return True if any vertex has incident face corners forming multiple fans."""
    v_map = ShapeMap()
    e_map = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_VERTEX, v_map)
    TopExp.MapShapes_s(shape, TopAbs_EDGE, e_map)
    corners_by_vertex: dict[int, list[tuple[tuple[int, int], tuple[int, int]]]] = (
        defaultdict(list)
    )
    for face in _subshapes(shape, "face"):
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        while wires.More():
            wire = TopoDS.Wire(wires.Current())
            edges = []
            explorer = BRepTools_WireExplorer(wire, face)
            while explorer.More():
                edge = explorer.Current()
                if not BRep_Tool.Degenerated_s(edge):
                    edges.append(edge)
                explorer.Next()
            for idx in range(len(edges)):
                prev_edge = edges[idx - 1]
                curr_edge = edges[idx]
                vertex = TopExp.LastVertex_s(prev_edge, True)
                if not vertex.IsSame(TopExp.FirstVertex_s(curr_edge, True)):
                    continue
                vid = v_map.FindIndex(vertex)
                eid_prev = e_map.FindIndex(prev_edge)
                eid_curr = e_map.FindIndex(curr_edge)
                if not (vid and eid_prev and eid_curr):
                    continue
                # Distinguish the two ends of closed edges (e.g. circles or torus seams).
                side_prev = 0 if prev_edge.Orientation() == TopAbs_REVERSED else 1
                side_curr = 1 if curr_edge.Orientation() == TopAbs_REVERSED else 0
                corners_by_vertex[vid].append(
                    ((eid_prev, side_prev), (eid_curr, side_curr))
                )
            wires.Next()

    for corners in corners_by_vertex.values():
        if len(corners) <= 1:
            continue
        by_end: dict[tuple[int, int], list[int]] = defaultdict(list)
        for ci, (t_in, t_out) in enumerate(corners):
            by_end[t_in].append(ci)
            by_end[t_out].append(ci)
        seen = {0}
        stack = [0]
        while stack:
            ci = stack.pop()
            for token in corners[ci]:
                for nb in by_end[token]:
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        if len(seen) != len(corners):
            return True
    return False


def _shape_list(shapes):
    result = List_TopoDS_Shape()
    for shape in shapes:
        result.Append(shape)
    return result


def _bbox(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        BRepBndLib.Add_s(shape, box)
    return BBox(box.CornerMin().Coord(), box.CornerMax().Coord())


def _props(shape, kind):
    props = GProp_GProps()
    {
        "solid": BRepGProp.VolumeProperties_s,
        "face": BRepGProp.SurfaceProperties_s,
        "edge": BRepGProp.LinearProperties_s,
    }[kind](shape, props)
    return props


def _normal(face):
    surface = BRepAdaptor_Surface(face)
    _require(surface.GetType().name == "GeomAbs_Plane", "Planar face required")
    axes = surface.Plane().Position()
    normal = axes.Direction()
    if axes.Direct() == (face.Orientation() == TopAbs_REVERSED):
        normal.Reverse()
    return normal


def _curve_edge(curve, frame):
    return _occt_curves.curve_2d_edge(curve, frame)


class OcctKernel:
    def __init__(self):
        self._next_id = 1
        self._shapes = {}
        self._faces = {}
        self._edges = {}
        self._wires = {}
        self._wire_planes: dict[WireId, Plane] = {}
        self._vertices = {}
        # TopTools_ShapeMapHasher compares by IsSame, ignoring orientation.
        self._reverse = ShapeMap()
        self._ids = {}
        self._history = None
        self._fallbacks: list[FallbackRecord] = []

    def close(self) -> None:
        for arena in (
            self._shapes,
            self._faces,
            self._edges,
            self._wires,
            self._wire_planes,
            self._vertices,
            self._ids,
        ):
            arena.clear()
        self._reverse.Clear()
        self._history = None
        self._fallbacks.clear()

    def _record_fallback(self, record: FallbackRecord) -> None:
        self._fallbacks.append(record)

    def fallbacks(self) -> list[FallbackRecord]:
        return list(self._fallbacks)

    def clear_fallbacks(self) -> None:
        self._fallbacks.clear()

    def capabilities(self) -> KernelCapabilities:
        return KernelCapabilities(
            "occt",
            OCP.__version__,
            variable_fillet=True,
            draft=True,
            loft_with_guides=True,
            op_history=True,
            step_assembly_io=True,
            usd_brep_native=False,
            curves_3d=True,
            freeform_surfaces=True,
            fuzzy_booleans=True,
            defeaturing=True,
            hlr_projection=True,
            iges_io=True,
            brep_io=True,
        )

    def _register(self, arena, shape):
        _require(not shape.IsNull(), "Null shape")
        key = (self._reverse.Add(shape), shape.Orientation())
        if key not in self._ids:
            self._ids[key] = self._next_id
            self._next_id += 1
        handle = self._ids[key]
        arena.setdefault(handle, shape)
        return handle

    def _store(self, shape, history=None):
        handle = self._register(self._shapes, shape)
        self._history = history
        return handle

    def last_face_history(self) -> Mapping[FaceId, tuple[FaceId, ...]] | None:
        return self._history.copy() if self._history is not None else None

    def _feature(self, builder, sources, *, boundary_history=False, result=None):
        _require(builder.IsDone(), "Operation did not complete")
        if result is None:
            result = builder.Shape()
        faces = _subshapes(result, "face")
        _require(faces, "Empty result")
        output = {self._register(self._faces, f): set() for f in faces}

        # A cut can reverse a tool face while retaining its IsSame identity.
        by_index = {self._reverse.FindIndex(self._faces[h]): h for h in output}

        def record(item, source):
            if item.ShapeType() == TopAbs_FACE:
                dest = by_index.get(self._reverse.FindIndex(item))
                if dest is not None:
                    output[dest].add(source)

        for shape in sources:
            for face in _subshapes(shape, "face"):
                source = self._register(self._faces, face)
                record(face, source)
                for items in (builder.Modified(face), builder.Generated(face)):
                    for item in items:
                        record(item, source)
                if boundary_history:
                    # Blends originate on edges and corner patches on vertices.
                    for kind in ("edge", "vertex"):
                        for boundary in _subshapes(face, kind):
                            for item in builder.Generated(boundary):
                                record(item, source)
        return self._store(
            result, {k: tuple(sorted(v)) for k, v in output.items() if v}
        )

    @_operation()
    def make_wire(self, curves: Sequence[Curve2D], plane: Plane) -> WireId:
        frame = _frame(plane)
        wire = BRepBuilderAPI_MakeWire()
        _require(curves, "Empty wire")
        for curve in curves:
            wire.Add(_curve_edge(curve, frame))
            _require(wire.IsDone(), "Disconnected wire")
        handle = self._register(self._wires, wire.Wire())
        self._wire_planes[handle] = plane
        return handle

    @_operation()
    def make_wire_3d(self, curves: Sequence[Curve3D]) -> WireId:
        return _occt_curves.make_wire_3d(self, curves)

    @_operation()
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
        return _occt_surfaces.make_bspline_surface(
            self,
            poles,
            u_degree=u_degree,
            v_degree=v_degree,
            weights=weights,
            u_periodic=u_periodic,
            v_periodic=v_periodic,
        )

    @_operation()
    def interpolate_surface(
        self,
        points: Sequence[Sequence[Vec3]],
        *,
        min_degree: int = 3,
        max_degree: int = 8,
        tolerance: float = 1e-4,
    ) -> ShapeId:
        return _occt_surfaces.interpolate_surface(
            self,
            points,
            min_degree=min_degree,
            max_degree=max_degree,
            tolerance=tolerance,
        )

    @_operation()
    def make_bezier_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        weights: Sequence[Sequence[float]] | None = None,
    ) -> ShapeId:
        return _occt_surfaces.make_bezier_surface(self, poles, weights=weights)

    @_operation()
    def make_coons_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        style: CoonsStyle = "coons",
    ) -> ShapeId:
        return _occt_surfaces.make_coons_surface(self, boundary_wires, style=style)

    @_operation()
    def make_filling_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        continuity: FillingContinuity = "g0",
        support_faces: Sequence[tuple[int, FaceId]] = (),
        constraint_points: Sequence[Vec3] = (),
        degree: int = 3,
    ) -> ShapeId:
        return _occt_surfaces.make_filling_surface(
            self,
            boundary_wires,
            continuity=continuity,
            support_faces=support_faces,
            constraint_points=constraint_points,
            degree=degree,
        )

    @_operation()
    def make_ruled_surface(self, wire_a: WireId, wire_b: WireId) -> ShapeId:
        return _occt_surfaces.make_ruled_surface(self, wire_a, wire_b)

    @_operation()
    def make_extruded_surface(
        self, wire: WireId, direction: Vec3, distance: float
    ) -> ShapeId:
        return _occt_surfaces.make_extruded_surface(self, wire, direction, distance)

    @_operation()
    def make_revolved_surface(
        self, wire: WireId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId:
        return _occt_surfaces.make_revolved_surface(
            self, wire, axis_origin, axis_dir, angle_rad
        )

    @_operation()
    def make_planar_surface(
        self, outer: WireId, holes: Sequence[WireId] = ()
    ) -> ShapeId:
        return _occt_surfaces.make_planar_surface(self, outer, holes)

    @_operation()
    def sew_shapes(
        self,
        shapes: Sequence[ShapeId],
        *,
        tolerance: float = 1e-4,
        make_solid: bool = True,
    ) -> ShapeId:
        return _occt_surfaces.sew_shapes(
            self, shapes, tolerance=tolerance, make_solid=make_solid
        )

    @_operation()
    def make_face(self, outer: WireId, holes: Sequence[WireId] = ()) -> FaceId:
        def planar(handle):
            wire = self._wires[handle]
            _require(BRep_Tool.IsClosed_s(wire), "Open profile")
            builder = BRepBuilderAPI_MakeFace(wire, True)
            _require(builder.IsDone(), "Nonplanar profile")
            return builder

        plane = self._wire_planes.get(outer)
        if plane is not None:
            frame = _frame(plane)
            pln = gp_Pln(frame)
            outer_wire = self._wires[outer]
            tmp_face = planar(outer).Face()
            if _normal(tmp_face).Dot(frame.Direction()) < 0:
                outer_wire = TopoDS.Wire(outer_wire.Reversed())
            builder = BRepBuilderAPI_MakeFace(pln, outer_wire, True)
            _require(builder.IsDone(), "Nonplanar profile")
            normal = frame.Direction()
        else:
            builder = planar(outer)
            normal = _normal(builder.Face())

        for hole in holes:
            inner_face = planar(hole).Face()
            inner_wire = BRepTools.OuterWire_s(inner_face)
            if normal.Dot(_normal(inner_face)) > 0:
                inner_wire = TopoDS.Wire(inner_wire.Reversed())
            builder.Add(inner_wire)
        face = builder.Face()
        _require(
            BRepCheck_Analyzer(face).IsValid()
            and _props(face, "face").Mass() > 0
            and _normal(face).Dot(normal) > 0,
            "Invalid planar region",
        )
        return self._register(self._faces, face)

    @_operation()
    def make_box(self, dx: float, dy: float, dz: float, plane: Plane) -> ShapeId:
        """Span [0, dx] x [0, dy] x [0, dz] in the plane's local frame."""
        _positive(dx, dy, dz)
        return self._store(BRepPrimAPI_MakeBox(_frame(plane).Ax2(), dx, dy, dz).Shape())

    @_operation()
    def make_cylinder(self, radius: float, height: float, plane: Plane) -> ShapeId:
        _positive(radius, height)
        return self._store(
            BRepPrimAPI_MakeCylinder(_frame(plane).Ax2(), radius, height).Shape()
        )

    @_operation()
    def make_cone(self, r1: float, r2: float, height: float, plane: Plane) -> ShapeId:
        _positive(height)
        _require(
            0 <= r1 < math.inf and 0 <= r2 < math.inf and r1 != r2, "Invalid cone radii"
        )
        return self._store(
            BRepPrimAPI_MakeCone(_frame(plane).Ax2(), r1, r2, height).Shape()
        )

    @_operation()
    def make_sphere(self, radius: float, center: Vec3) -> ShapeId:
        _positive(radius)
        _require(all(map(math.isfinite, center)), "Invalid center")
        return self._store(BRepPrimAPI_MakeSphere(gp_Pnt(*center), radius).Shape())

    @_operation()
    def make_torus(
        self,
        major_radius: float,
        minor_radius: float,
        plane: Plane,
        angle_rad: float = math.tau,
    ) -> ShapeId:
        return _occt_curves.make_torus(self, major_radius, minor_radius, plane, angle_rad)

    @_operation()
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
        return _occt_curves.make_wedge(
            self, dx, dy, dz, xmin, zmin, xmax, zmax, plane
        )

    @_operation()
    def extrude(
        self,
        face: FaceId,
        distance: float,
        symmetric: bool = False,
        *,
        draft_angle_rad: float = 0.0,
    ) -> ShapeId:
        return _occt_features.extrude(
            self, face, distance, symmetric, draft_angle_rad=draft_angle_rad
        )

    @_operation()
    def revolve(
        self, face: FaceId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId:
        _positive(abs(angle_rad))
        _require(
            abs(angle_rad) <= math.tau + 1e-9,
            "Revolve angle must not exceed 2*pi radians",
        )
        _require(
            np.isfinite([axis_origin, axis_dir]).all() and any(axis_dir),
            "Expected a finite axis with nonzero direction",
        )
        clamped = math.copysign(min(abs(angle_rad), math.tau), angle_rad)
        axis = gp_Ax1(gp_Pnt(*axis_origin), gp_Dir(*axis_dir))
        return self._store(
            BRepPrimAPI_MakeRevol(self._faces[face], axis, clamped, True).Shape()
        )

    @_operation()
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
        return _occt_curves.sweep(
            self,
            profile,
            path,
            mode=mode,
            binormal=binormal,
            aux_spine=aux_spine,
            aux_contact=aux_contact,
            transition=transition,
            scale_law=scale_law,
            make_solid=make_solid,
        )

    @_operation()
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
        return _occt_curves.loft(
            self,
            profiles,
            ruled,
            guides=guides,
            continuity=continuity,
            smoothing=smoothing,
            check_compatibility=check_compatibility,
            start_vertex=start_vertex,
            end_vertex=end_vertex,
            solid=solid,
        )

    @_operation("BOOLEAN_FAILED")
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
        return _occt_bop.boolean(
            self,
            op,
            target,
            tools,
            fuzzy_tol=fuzzy_tol,
            glue=glue,
            simplify=simplify,
            allow_fallback=allow_fallback,
        )

    @_operation("BOOLEAN_FAILED")
    def split(
        self,
        target: ShapeId,
        tools: Sequence[ShapeId | Plane],
        *,
        fuzzy_tol: float = 0.0,
        keep_merged: bool = False,
    ) -> list[ShapeId]:
        return _occt_bop.split(
            self, target, tools, fuzzy_tol=fuzzy_tol, keep_merged=keep_merged
        )

    @_operation()
    def section(
        self,
        shape: ShapeId,
        tool: Plane | ShapeId,
        *,
        approximate: bool = True,
        deflection: float = 0.05,
    ) -> SectionResult:
        return _occt_bop.section(
            self, shape, tool, approximate=approximate, deflection=deflection
        )

    @_operation()
    def project_wire(
        self,
        wire: WireId,
        target: ShapeId,
        *,
        direction: Vec3 | None = None,
    ) -> list[WireId]:
        return _occt_bop.project_wire(self, wire, target, direction=direction)

    @_operation("BOOLEAN_FAILED")
    def imprint(
        self,
        shape: ShapeId,
        wire: WireId,
        *,
        direction: Vec3 | None = None,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId:
        return _occt_bop.imprint(
            self, shape, wire, direction=direction, fuzzy_tol=fuzzy_tol
        )

    @_operation()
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
        return _occt_bop.wrap_cylinder(
            self,
            curves,
            radius,
            plane,
            depth=depth,
            outward=outward,
            holes=holes,
        )

    @_operation()
    def heal(
        self,
        shape: ShapeId,
        *,
        unify_same_domain: bool = True,
        fix_small_faces: bool = True,
        sew: bool = False,
        tolerance: float = 1e-4,
    ) -> ShapeId:
        return _occt_bop.heal(
            self,
            shape,
            unify_same_domain=unify_same_domain,
            fix_small_faces=fix_small_faces,
            sew=sew,
            tolerance=tolerance,
        )

    @_operation("BOOLEAN_FAILED")
    def defeature(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        *,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId:
        return _occt_bop.defeature(self, shape, faces, fuzzy_tol=fuzzy_tol)

    def _selection(self, shape, kind, handles):
        _require(handles, f"Empty {kind} selection")
        by_id = {}
        for item in _subshapes(shape, kind):
            key = (self._reverse.FindIndex(item), item.Orientation())
            if key in self._ids:
                by_id[self._ids[key]] = item
        return [by_id[h] for h in dict.fromkeys(handles)]

    @_operation("FILLET_FAILED")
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
        return _occt_features.fillet(
            self,
            shape,
            edges,
            radius,
            fillet_shape=fillet_shape,
            allow_fallback=allow_fallback,
            allow_radius_fallback=allow_radius_fallback,
        )

    @_operation("FILLET_FAILED")
    def fillet_variable(
        self,
        shape: ShapeId,
        edge_radii: Sequence[tuple[EdgeId, Sequence[tuple[float, float]]]],
        *,
        fillet_shape: FilletShape = "rational",
    ) -> ShapeId:
        return _occt_features.fillet_variable(
            self, shape, edge_radii, fillet_shape=fillet_shape
        )

    @_operation("FILLET_FAILED")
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
        return _occt_features.chamfer(
            self,
            shape,
            edges,
            d1,
            d2,
            ref_face=ref_face,
            allow_fallback=allow_fallback,
            allow_radius_fallback=allow_radius_fallback,
        )

    @_operation("FILLET_FAILED")
    def chamfer_angle(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        distance: float,
        angle_rad: float,
        ref_face: FaceId,
    ) -> ShapeId:
        return _occt_features.chamfer_angle(
            self, shape, edges, distance, angle_rad, ref_face
        )

    @_operation("SHELL_FAILED")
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
        """Positive wall thickness offsets inward, negative outward."""
        return _occt_features.shell(
            self,
            shape,
            open_faces,
            thickness,
            join=join,
            tolerance=tolerance,
            allow_fallback=allow_fallback,
        )

    @_operation("SHELL_FAILED")
    def offset_3d(
        self,
        shape: ShapeId,
        distance: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> ShapeId:
        return _occt_features.offset_3d(
            self,
            shape,
            distance,
            join=join,
            tolerance=tolerance,
            allow_fallback=allow_fallback,
        )

    @_operation("SHELL_FAILED")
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
        return _occt_features.thicken(
            self,
            target,
            thickness,
            symmetric=symmetric,
            join=join,
            tolerance=tolerance,
            allow_fallback=allow_fallback,
        )

    @_operation()
    def draft(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        pull_dir: Vec3,
        angle_rad: float,
        neutral_plane: Plane,
    ) -> ShapeId:
        return _occt_features.draft(
            self, shape, faces, pull_dir, angle_rad, neutral_plane
        )

    @_operation()
    def transform(self, shape: ShapeId, matrix: Mat4) -> ShapeId:
        base = self._shapes[shape]
        return self._feature(
            BRepBuilderAPI_Transform(base, _transform(matrix), True), [base]
        )

    @_operation()
    def mirror(self, shape: ShapeId, plane: Plane) -> ShapeId:
        base = self._shapes[shape]
        tr = gp_Trsf()
        tr.SetMirror(_frame(plane).Ax2())
        return self._feature(BRepBuilderAPI_Transform(base, tr, True), [base])

    def _descriptor(self, item, kind):
        arena = {
            "face": self._faces,
            "edge": self._edges,
            "solid": self._shapes,
            "vertex": self._vertices,
        }[kind]
        handle = self._register(arena, item)
        axis = radius = None
        geom = "solid"
        if kind == "vertex":
            geom = "point"
            center = BRep_Tool.Pnt_s(item).Coord()
            measure = 0.0
        else:
            props = _props(item, kind)
            center = props.CentreOfMass().Coord()
            measure = props.Mass()
        if kind == "face":
            surface = BRepAdaptor_Surface(item)
            geom = surface.GetType().name.removeprefix("GeomAbs_").lower()
            if geom == "plane":
                axis = _normal(item).Coord()
            elif geom in ("cylinder", "cone", "sphere", "torus"):
                analytic = getattr(surface, geom.capitalize())()
                axis = analytic.Position().Direction().Coord()
                if geom == "cone":
                    radius = analytic.RefRadius()
                elif geom == "torus":
                    radius = analytic.MajorRadius()
                else:
                    radius = analytic.Radius()
            else:
                geom = "nurbs"
        elif kind == "edge":
            curve = BRepAdaptor_Curve(item)
            geom = curve.GetType().name.removeprefix("GeomAbs_").lower()
            if geom == "line":
                axis = curve.Line().Direction().Coord()
            elif geom == "circle":
                axis = curve.Circle().Axis().Direction().Coord()
                radius = curve.Circle().Radius()
            elif geom == "ellipse":
                axis = curve.Ellipse().Axis().Direction().Coord()
            else:
                geom = "bspline"
        sig = compute_entity_signature(kind, geom, center, measure, axis, radius)
        return EntityDescriptor(
            handle, kind, geom, _bbox(item), center, measure, axis, radius, sig
        )

    def _items(self, shape, kind):
        items = _subshapes(self._shapes[shape], kind)
        if kind == "edge":
            # Singularities at poles have no 3D curve or selectable segment.
            items = [e for e in items if not BRep_Tool.Degenerated_s(e)]
        return items

    @_operation()
    def entities(
        self, shape: ShapeId, kind: Literal["solid", "face", "edge", "vertex"]
    ) -> list[EntityDescriptor]:
        return [self._descriptor(item, kind) for item in self._items(shape, kind)]

    @_operation()
    def validate(
        self, shape: ShapeId, allow_multi_solid: bool = False
    ) -> ValidationResult:
        base = self._shapes[shape]
        issues = []
        solids = _subshapes(base, "solid")
        shells = _subshapes(base, "shell")
        brep_valid = BRepCheck_Analyzer(base).IsValid()
        if not brep_valid:
            issues.append("BRepCheck found invalid topology or geometry")
        if not solids:
            issues.append("No solids")
        elif not allow_multi_solid and len(solids) != 1:
            issues.append(f"Expected 1 connected solid, found {len(solids)}")
        for solid in solids:
            if not _props(solid, "solid").Mass() > 0:
                issues.append("Inverted or zero-volume solid")

        closed = bool(shells)
        if not shells:
            issues.append("Missing shell")
        if TopExp_Explorer(base, TopAbs_FACE, TopAbs_SHELL).More():
            issues.append("Face outside a shell")
            closed = False
        for shell in shells:
            if not BRep_Tool.IsClosed_s(shell):
                issues.append("Open shell")
                closed = False
            edges = EdgeFaceMap()
            TopExp.MapShapesAndAncestors_s(shell, TopAbs_EDGE, TopAbs_FACE, edges)
            for i in range(1, edges.Extent() + 1):
                if BRep_Tool.Degenerated_s(TopoDS.Edge(edges.FindKey(i))):
                    continue
                # Seam edges contribute two uses of the same face.
                count = edges.FindFromIndex(i).Size()
                if count != 2:
                    issues.append(f"Non-manifold edge with {count} face uses")
                    closed = False
                    break

        global_ef = EdgeFaceMap()
        TopExp.MapShapesAndAncestors_s(base, TopAbs_EDGE, TopAbs_FACE, global_ef)
        for i in range(1, global_ef.Extent() + 1):
            if BRep_Tool.Degenerated_s(TopoDS.Edge(global_ef.FindKey(i))):
                continue
            count = global_ef.FindFromIndex(i).Size()
            if count != 2:
                msg = f"Non-manifold edge with {count} face uses"
                if msg not in issues:
                    issues.append(msg)
                closed = False
                break

        global_vs = EdgeFaceMap()
        TopExp.MapShapesAndUniqueAncestors_s(
            base, TopAbs_VERTEX, TopAbs_SHELL, global_vs
        )
        vertex_issue = False
        for i in range(1, global_vs.Extent() + 1):
            shell_count = global_vs.FindFromIndex(i).Size()
            if shell_count > 1:
                issues.append(f"Non-manifold vertex shared by {shell_count} shells")
                closed = False
                vertex_issue = True
                break

        if not vertex_issue and _has_disconnected_vertex_fan(base):
            issues.append("Non-manifold vertex with disconnected face fan")
            closed = False

        if brep_valid and solids:
            analyzer = BOPAlgo_ArgumentAnalyzer()
            analyzer.SetShape1(base)
            analyzer.SelfInterMode = True
            analyzer.ArgumentTypeMode = False
            analyzer.SmallEdgeMode = False
            analyzer.RebuildFaceMode = False
            analyzer.TangentMode = False
            analyzer.MergeVertexMode = False
            analyzer.MergeEdgeMode = False
            analyzer.ContinuityMode = False
            analyzer.CurveOnSurfaceMode = False
            analyzer.StopOnFirstFaulty = True
            analyzer.Perform()
            if analyzer.HasFaulty():
                issues.append("Self-intersecting geometry detected")

        return ValidationResult(not issues, closed, len(solids), tuple(issues))

    @_operation()
    def bounding_box(self, shape: ShapeId) -> BBox:
        return _bbox(self._shapes[shape])

    @_operation()
    def mass_properties(self, shape: ShapeId) -> MassProperties:
        base = self._shapes[shape]
        volume = _props(base, "solid")
        tensor = volume.MatrixOfInertia()
        inertia = tuple(
            tuple(tensor.Value(i, j) for j in range(1, 4)) for i in range(1, 4)
        )
        return MassProperties(
            volume.Mass(),
            _props(base, "face").Mass(),
            volume.CentreOfMass().Coord(),
            inertia,
        )

    @_operation()
    def principal_inertia(self, shape: ShapeId) -> PrincipalInertia:
        return _occt_queries.principal_inertia(self, shape)

    @_operation()
    def classify_point(
        self, shape: ShapeId, point: Vec3, tol: float = 1e-6
    ) -> PointClassification:
        return _occt_queries.classify_point(self, shape, point, tol=tol)

    @_operation()
    def classify_points(
        self, shape: ShapeId, points: Sequence[Vec3], tol: float = 1e-6
    ) -> list[PointClassification]:
        return _occt_queries.classify_points(self, shape, points, tol=tol)

    @_operation()
    def closest_point(self, shape: ShapeId, point: Vec3) -> DistanceResult:
        return _occt_queries.closest_point(self, shape, point)

    @_operation()
    def eval_face(
        self, shape: ShapeId, face: FaceId, u_norm: float = 0.5, v_norm: float = 0.5
    ) -> SurfaceEval:
        return _occt_queries.eval_face(self, shape, face, u_norm=u_norm, v_norm=v_norm)

    @_operation()
    def eval_edge(
        self, shape: ShapeId, edge: EdgeId, t_norm: float = 0.5
    ) -> CurveEval:
        return _occt_queries.eval_edge(self, shape, edge, t_norm=t_norm)

    @_operation()
    def adjacent_faces(
        self, shape: ShapeId, face: FaceId
    ) -> list[EntityDescriptor]:
        return _occt_queries.adjacent_faces(self, shape, face)

    @_operation()
    def face_edges(self, shape: ShapeId, face: FaceId) -> list[EntityDescriptor]:
        return _occt_queries.face_edges(self, shape, face)

    @_operation()
    def edge_faces(self, shape: ShapeId, edge: EdgeId) -> list[EntityDescriptor]:
        return _occt_queries.edge_faces(self, shape, edge)

    @_operation()
    def tangent_edges(
        self, shape: ShapeId, edge: EdgeId, angle_tol_rad: float = 1e-2
    ) -> list[EntityDescriptor]:
        return _occt_queries.tangent_edges(
            self, shape, edge, angle_tol_rad=angle_tol_rad
        )

    @_operation()
    def min_distance(self, a: ShapeId, b: ShapeId) -> DistanceResult:
        shape_a, shape_b = self._shapes[a], self._shapes[b]
        solids_a = _subshapes(shape_a, "solid")
        solids_b = _subshapes(shape_b, "solid")
        if solids_a and solids_b:
            best: DistanceResult | None = None
            for solid_a in solids_a:
                for solid_b in solids_b:
                    query = BRepExtrema_DistShapeShape(solid_a, solid_b)
                    _require(
                        query.IsDone() and query.NbSolution(), "Distance query failed"
                    )
                    distance = query.Value()
                    if best is None or distance < best.distance:
                        best = DistanceResult(
                            distance,
                            query.PointOnShape1(1).Coord(),
                            query.PointOnShape2(1).Coord(),
                        )
                        if distance <= 0.0:
                            return best
            assert best is not None
            return best
        query = BRepExtrema_DistShapeShape(shape_a, shape_b)
        _require(query.IsDone() and query.NbSolution(), "Distance query failed")
        return DistanceResult(
            query.Value(),
            query.PointOnShape1(1).Coord(),
            query.PointOnShape2(1).Coord(),
        )

    @_operation()
    def interference(
        self, parts: Mapping[str, ShapeId], clearance_tol: float = 0.0
    ) -> list[Interference]:
        _require(0 <= clearance_tol < math.inf, "Invalid clearance")
        boxes = {k: self.bounding_box(v) for k, v in parts.items()}
        pairs = []
        for a, b in combinations(parts, 2):
            left, right = boxes[a], boxes[b]
            if any(
                max(x, y) - min(u, v) > clearance_tol + 1e-6
                for x, y, u, v in zip(
                    left.min_pt, right.min_pt, left.max_pt, right.max_pt
                )
            ):
                continue
            gap = self.min_distance(parts[a], parts[b]).distance
            if gap > 1e-6 and gap >= clearance_tol - 1e-9:
                continue
            if gap <= 1e-6:
                common = BRepAlgoAPI_Common(
                    self._shapes[parts[a]], self._shapes[parts[b]]
                )
                if not common.IsDone():
                    raise KernelError(
                        "BOOLEAN_FAILED", "interference", "Intersection failed"
                    )
                overlap = _props(common.Shape(), "solid").Mass()
            else:
                overlap = 0.0
            if overlap > 1e-6 or (clearance_tol > 0.0 and gap < clearance_tol - 1e-9):
                pairs.append(Interference(a, b, overlap, gap))
        return pairs

    @_operation()
    def tessellate(
        self,
        shape: ShapeId,
        linear_deflection: float = 0.05,
        angular_deflection: float = 0.25,
        *,
        options: MeshOptions | None = None,
    ) -> Tessellation:
        return _occt_interop.tessellate(
            self,
            shape,
            linear_deflection,
            angular_deflection,
            options=options,
        )

    @_operation("IO_ERROR")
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
        _occt_interop.export_step(
            self,
            parts,
            path,
            colors=colors,
            groups=groups,
            materials=materials,
            schema="AP242DIS" if schema is None else schema,
        )

    @_operation("IO_ERROR")
    def import_step_metadata(self, path: str) -> list[ImportedPartInfo]:
        return _occt_interop.import_step_metadata(self, path)

    @_operation("IO_ERROR")
    def import_step(self, path: str) -> dict[str, ShapeId]:
        return {
            info.name: info.shape_id
            for info in _occt_interop.import_step_metadata(self, path)
        }

    @_operation("IO_ERROR")
    def export_iges(
        self, parts: Mapping[str, tuple[ShapeId, Mat4]], path: str
    ) -> None:
        _occt_interop.export_iges(self, parts, path)

    @_operation("IO_ERROR")
    def import_iges(self, path: str) -> dict[str, ShapeId]:
        return _occt_interop.import_iges(self, path)

    @_operation("IO_ERROR")
    def export_brep(self, shape: ShapeId | list[ShapeId], path: str) -> None:
        _occt_interop.export_brep(self, shape, path)

    @_operation("IO_ERROR")
    def import_brep(self, path: str) -> ShapeId:
        return _occt_interop.import_brep(self, path)

    @_operation("IO_ERROR")
    def export_stl(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        ascii_mode: bool = False,
        mesh_options: ExportMeshOptions | None = None,
    ) -> None:
        _occt_interop.export_stl(
            self,
            parts,
            path,
            ascii_mode=ascii_mode,
            mesh_options=mesh_options,
        )

    @_operation("IO_ERROR")
    def import_stl(self, path: str) -> ShapeId:
        return _occt_interop.import_stl(self, path)

    @_operation("IO_ERROR")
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
        _occt_interop.export_gltf(
            self,
            parts,
            path,
            colors=colors,
            groups=groups,
            binary=binary,
            mesh_options=mesh_options,
        )

    @_operation()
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
        return _occt_hlr.project_hlr(
            self,
            shapes,
            view_dir,
            up=up,
            include_hidden=include_hidden,
            include_outlines=include_outlines,
            include_smooth=include_smooth,
            section_plane=section_plane,
            deflection=deflection,
        )
