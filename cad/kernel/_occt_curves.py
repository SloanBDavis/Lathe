"""OCCT implementations for 2D/3D curves, helices, torus/wedge, MakePipeShell sweep, and guide loft."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_FindPlane,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_RightCorner,
    BRepBuilderAPI_RoundCorner,
    BRepBuilderAPI_Transformed,
)
from OCP.BRepFill import (
    BRepFill_Contact,
    BRepFill_ContactOnBorder,
    BRepFill_NoContact,
)
from OCP.BRepLib import BRepLib
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell, BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus, BRepPrimAPI_MakeWedge
from OCP.BRepTools import BRepTools
from OCP.collections import (
    Array1_double,
    Array1_gp_Pnt,
    Array1_gp_Pnt2d,
    Array1_gp_Vec,
    HArray1_bool,
    HArray1_gp_Pnt,
    List_TopoDS_Shape,
)
from OCP.GC import GC_MakeArcOfCircle, GC_MakeArcOfEllipse
from OCP.Geom import (
    Geom_BezierCurve,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
)
from OCP.Geom2d import Geom2d_Line, Geom2d_TrimmedCurve
from OCP.GeomAbs import (
    GeomAbs_C0,
    GeomAbs_C1,
    GeomAbs_C2,
    GeomAbs_G1,
    GeomAbs_G2,
)
from OCP.GeomAPI import GeomAPI_Interpolate, GeomAPI_PointsToBSpline
from OCP.GeomConvert import GeomConvert
from OCP.gp import (
    gp_Ax1,
    gp_Ax2,
    gp_Ax3,
    gp_Circ,
    gp_Dir,
    gp_Dir2d,
    gp_Elips,
    gp_Pnt,
    gp_Pnt2d,
    gp_Vec,
)
from OCP.Law import Law_Interpol
from OCP.TopAbs import TopAbs_SOLID, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from .protocol import (
    Arc2D,
    Arc3D,
    Bezier2D,
    Bezier3D,
    Circle2D,
    Circle3D,
    Curve2D,
    Curve3D,
    Ellipse2D,
    Ellipse3D,
    FaceId,
    Helix3D,
    Line2D,
    Line3D,
    Plane,
    ShapeId,
    Spline2D,
    Spline3D,
    Vec3,
    WireId,
)

if TYPE_CHECKING:
    from .occt import OcctKernel

_AUX_CONTACT = {
    "none": BRepFill_NoContact,
    "contact": BRepFill_Contact,
    "contact_on_border": BRepFill_ContactOnBorder,
}

_TRANSITIONS = {
    "transformed": BRepBuilderAPI_Transformed,
    "round": BRepBuilderAPI_RoundCorner,
    "right": BRepBuilderAPI_RightCorner,
}

_CONTINUITY = {
    "c0": GeomAbs_C0,
    "g1": GeomAbs_G1,
    "c1": GeomAbs_C1,
    "g2": GeomAbs_G2,
    "c2": GeomAbs_C2,
}


def _require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _positive(*values: float) -> None:
    _require(
        all(math.isfinite(x) and x > 0 for x in values),
        "Expected finite positive dimensions",
    )


def _frame(plane: Plane) -> gp_Ax3:
    _require(
        np.isfinite([plane.origin, plane.normal, plane.x_dir]).all(), "Invalid plane"
    )
    return gp_Ax3(gp_Pnt(*plane.origin), gp_Dir(*plane.normal), gp_Dir(*plane.x_dir))


def _pnt3(v: Vec3) -> gp_Pnt:
    _require(len(v) == 3 and all(map(math.isfinite, v)), "Nonfinite 3D point")
    return gp_Pnt(float(v[0]), float(v[1]), float(v[2]))


def _vec3(v: Vec3) -> gp_Vec:
    _require(
        len(v) == 3 and all(map(math.isfinite, v)) and math.hypot(*v) > 1e-12,
        "Expected finite nonzero 3D vector",
    )
    return gp_Vec(float(v[0]), float(v[1]), float(v[2]))


def _make_bezier_edge(
    points: list[gp_Pnt], weights: Sequence[float] | None
) -> BRepBuilderAPI_MakeEdge:
    _require(len(points) >= 2, "Bezier requires at least two control points")
    arr = Array1_gp_Pnt(1, len(points))
    for i, p in enumerate(points, 1):
        arr.SetValue(i, p)
    if weights is not None:
        w_list = list(weights)
        _require(
            len(w_list) == len(points),
            "Bezier weights length must match control points",
        )
        _positive(*w_list)
        w_arr = Array1_double(1, len(w_list))
        for i, w in enumerate(w_list, 1):
            w_arr.SetValue(i, float(w))
        curve = Geom_BezierCurve(arr, w_arr)
    else:
        curve = Geom_BezierCurve(arr)
    # Exact conversion to single-span BSpline avoids OCCT BOPAlgo false positives
    # on extruded Geom_BezierCurve surfaces while preserving exact geometry.
    return BRepBuilderAPI_MakeEdge(GeomConvert.CurveToBSplineCurve_s(curve))


def _make_interpolated_spline_edge(
    points: list[gp_Pnt],
    *,
    closed: bool,
    start_tangent: gp_Vec | None,
    end_tangent: gp_Vec | None,
) -> BRepBuilderAPI_MakeEdge:
    h_pts = HArray1_gp_Pnt(1, len(points))
    for i, p in enumerate(points, 1):
        h_pts.SetValue(i, p)
    interp = GeomAPI_Interpolate(h_pts, closed, 1e-7)
    if start_tangent is not None and end_tangent is not None:
        interp.Load(start_tangent, end_tangent)
    elif start_tangent is not None or end_tangent is not None:
        tangents = Array1_gp_Vec(1, len(points))
        flags = HArray1_bool(1, len(points))
        zero = gp_Vec(0.0, 0.0, 0.0)
        for i in range(1, len(points) + 1):
            tangents.SetValue(i, zero)
            flags.SetValue(i, False)
        if start_tangent is not None:
            tangents.SetValue(1, start_tangent)
            flags.SetValue(1, True)
        if end_tangent is not None:
            tangents.SetValue(len(points), end_tangent)
            flags.SetValue(len(points), True)
        interp.Load(tangents, flags)
    interp.Perform()
    _require(interp.IsDone(), "Spline interpolation failed")
    return BRepBuilderAPI_MakeEdge(interp.Curve())


def _make_ellipse_edge(
    axes: gp_Ax2,
    major_radius: float,
    minor_radius: float,
    start_rad: float,
    end_rad: float,
) -> BRepBuilderAPI_MakeEdge:
    _positive(major_radius, minor_radius)
    _require(
        major_radius >= minor_radius,
        "Ellipse major_radius must be >= minor_radius",
    )
    _require(
        math.isfinite(start_rad) and math.isfinite(end_rad),
        "Nonfinite ellipse angle",
    )
    span = end_rad - start_rad
    _require(
        1e-12 < abs(span) <= math.tau + 1e-9,
        "Ellipse angular span must be in (0, 2*pi]",
    )
    elips = gp_Elips(axes, float(major_radius), float(minor_radius))
    if abs(abs(span) - math.tau) < 1e-9:
        return BRepBuilderAPI_MakeEdge(elips)
    arc = GC_MakeArcOfEllipse(elips, float(start_rad), float(end_rad), span > 0)
    _require(arc.IsDone(), "Degenerate ellipse arc")
    return BRepBuilderAPI_MakeEdge(arc.Value())


def curve_2d_edge(curve: Curve2D, frame: gp_Ax3):
    def point(xy: tuple[float, float]) -> gp_Pnt:
        _require(len(xy) == 2 and all(map(math.isfinite, xy)), "Nonfinite point")
        x, y = xy
        return frame.Location().Translated(
            gp_Vec(frame.XDirection()) * float(x)
            + gp_Vec(frame.YDirection()) * float(y)
        )

    def vec2(xy: tuple[float, float]) -> gp_Vec:
        _require(
            len(xy) == 2 and all(map(math.isfinite, xy)) and math.hypot(*xy) > 1e-12,
            "Expected finite nonzero 2D tangent",
        )
        return (
            gp_Vec(frame.XDirection()) * float(xy[0])
            + gp_Vec(frame.YDirection()) * float(xy[1])
        )

    if isinstance(curve, Line2D):
        edge = BRepBuilderAPI_MakeEdge(point(curve.start), point(curve.end))
    elif isinstance(curve, Arc2D):
        arc = GC_MakeArcOfCircle(point(curve.start), point(curve.mid), point(curve.end))
        _require(arc.IsDone(), "Degenerate arc")
        edge = BRepBuilderAPI_MakeEdge(arc.Value())
    elif isinstance(curve, Circle2D):
        _positive(curve.radius)
        axes = frame.Ax2()
        axes.SetLocation(point(curve.center))
        edge = BRepBuilderAPI_MakeEdge(gp_Circ(axes, curve.radius))
    elif isinstance(curve, Ellipse2D):
        _require(math.isfinite(curve.rotation_rad), "Nonfinite ellipse rotation")
        axes = frame.Ax2()
        axes.SetLocation(point(curve.center))
        if curve.rotation_rad != 0.0:
            axes.Rotate(gp_Ax1(axes.Location(), axes.Direction()), curve.rotation_rad)
        edge = _make_ellipse_edge(
            axes,
            curve.major_radius,
            curve.minor_radius,
            curve.start_rad,
            curve.end_rad,
        )
    elif isinstance(curve, Bezier2D):
        pts = [point(p) for p in curve.control_points]
        edge = _make_bezier_edge(pts, curve.weights)
    elif isinstance(curve, Spline2D):
        pts = list(curve.points)
        _require(len(pts) >= 2, "Spline requires at least two points")
        if curve.start_tangent is not None or curve.end_tangent is not None:
            _require(
                not curve.closed,
                "Start/end tangents are only supported on open splines",
            )
            _require(all(a != b for a, b in pairwise(pts)), "Repeated spline point")
            edge = _make_interpolated_spline_edge(
                [point(p) for p in pts],
                closed=False,
                start_tangent=(
                    vec2(curve.start_tangent)
                    if curve.start_tangent is not None
                    else None
                ),
                end_tangent=(
                    vec2(curve.end_tangent) if curve.end_tangent is not None else None
                ),
            )
        else:
            if curve.closed:
                _require(len(set(pts)) >= 3, "Closed spline needs three distinct points")
            if curve.closed and pts[-1] != pts[0]:
                pts.append(pts[0])
            _require(all(a != b for a, b in pairwise(pts)), "Repeated spline point")
            arr = Array1_gp_Pnt(1, len(pts))
            for i, p in enumerate(pts, 1):
                arr.SetValue(i, point(p))
            fit = GeomAPI_PointsToBSpline(arr, Tol3D=1e-8)
            _require(fit.IsDone(), "Spline fitting failed")
            edge = BRepBuilderAPI_MakeEdge(fit.Curve())
    else:
        raise TypeError("Unknown curve")
    _require(edge.IsDone(), "Degenerate edge")
    return edge.Edge()


def curve_3d_edge(curve: Curve3D):
    if isinstance(curve, Line3D):
        edge = BRepBuilderAPI_MakeEdge(_pnt3(curve.start), _pnt3(curve.end))
    elif isinstance(curve, Arc3D):
        arc = GC_MakeArcOfCircle(
            _pnt3(curve.start), _pnt3(curve.mid), _pnt3(curve.end)
        )
        _require(arc.IsDone(), "Degenerate 3D arc")
        edge = BRepBuilderAPI_MakeEdge(arc.Value())
    elif isinstance(curve, Circle3D):
        _positive(curve.radius)
        edge = BRepBuilderAPI_MakeEdge(
            gp_Circ(_frame(curve.plane).Ax2(), float(curve.radius))
        )
    elif isinstance(curve, Ellipse3D):
        edge = _make_ellipse_edge(
            _frame(curve.plane).Ax2(),
            curve.major_radius,
            curve.minor_radius,
            curve.start_rad,
            curve.end_rad,
        )
    elif isinstance(curve, Bezier3D):
        pts = [_pnt3(p) for p in curve.control_points]
        edge = _make_bezier_edge(pts, curve.weights)
    elif isinstance(curve, Spline3D):
        pts = list(curve.points)
        _require(len(pts) >= 2, "3D spline requires at least two points")
        if curve.start_tangent is not None or curve.end_tangent is not None:
            _require(
                not curve.closed,
                "Start/end tangents are only supported on open splines",
            )
            _require(all(a != b for a, b in pairwise(pts)), "Repeated spline point")
            edge = _make_interpolated_spline_edge(
                [_pnt3(p) for p in pts],
                closed=False,
                start_tangent=(
                    _vec3(curve.start_tangent)
                    if curve.start_tangent is not None
                    else None
                ),
                end_tangent=(
                    _vec3(curve.end_tangent) if curve.end_tangent is not None else None
                ),
            )
        elif curve.closed:
            if pts[-1] == pts[0]:
                pts = pts[:-1]
            _require(
                len(pts) >= 3 and len(set(pts)) >= 3,
                "Closed 3D spline needs three distinct points",
            )
            _require(
                all(a != b for a, b in pairwise([*pts, pts[0]])),
                "Repeated spline point",
            )
            edge = _make_interpolated_spline_edge(
                [_pnt3(p) for p in pts],
                closed=True,
                start_tangent=None,
                end_tangent=None,
            )
        else:
            _require(all(a != b for a, b in pairwise(pts)), "Repeated spline point")
            arr = Array1_gp_Pnt(1, len(pts))
            for i, p in enumerate(pts, 1):
                arr.SetValue(i, _pnt3(p))
            fit = GeomAPI_PointsToBSpline(arr, Tol3D=1e-8)
            _require(fit.IsDone(), "3D spline fitting failed")
            edge = BRepBuilderAPI_MakeEdge(fit.Curve())
    elif isinstance(curve, Helix3D):
        _positive(curve.pitch, curve.height, curve.radius)
        _require(math.isfinite(curve.start_angle_rad), "Nonfinite start_angle_rad")
        turns = curve.height / curve.pitch
        frame = _frame(curve.plane)
        sign = -1.0 if curve.left_handed else 1.0
        if curve.top_radius is None or abs(curve.top_radius - curve.radius) < 1e-9:
            surf = Geom_CylindricalSurface(frame, float(curve.radius))
            line2d = Geom2d_Line(
                gp_Pnt2d(float(curve.start_angle_rad), 0.0),
                gp_Dir2d(sign * math.tau, float(curve.pitch)),
            )
            seg_len = turns * math.hypot(math.tau, curve.pitch)
        else:
            _require(
                math.isfinite(curve.top_radius) and curve.top_radius >= 0.0,
                "Conical helix top_radius must be finite and non-negative",
            )
            r0 = max(float(curve.radius), 1e-6)
            alpha = math.atan2(float(curve.top_radius) - r0, float(curve.height))
            surf = Geom_ConicalSurface(frame, alpha, r0)
            dv_per_turn = math.hypot(float(curve.top_radius) - r0, curve.height) / turns
            line2d = Geom2d_Line(
                gp_Pnt2d(float(curve.start_angle_rad), 0.0),
                gp_Dir2d(sign * math.tau, dv_per_turn),
            )
            seg_len = turns * math.hypot(math.tau, dv_per_turn)
        seg2d = Geom2d_TrimmedCurve(line2d, 0.0, seg_len)
        edge = BRepBuilderAPI_MakeEdge(seg2d, surf)
        _require(edge.IsDone(), "Helix edge construction failed")
        built = edge.Edge()
        BRepLib.BuildCurves3d_s(built)
        return built
    else:
        raise TypeError("Unknown 3D curve")
    _require(edge.IsDone(), "Degenerate 3D edge")
    return edge.Edge()


def make_wire_3d(kernel: OcctKernel, curves: Sequence[Curve3D]) -> WireId:
    _require(curves, "Empty 3D wire")
    wire = BRepBuilderAPI_MakeWire()
    for curve in curves:
        wire.Add(curve_3d_edge(curve))
        _require(wire.IsDone(), "Disconnected 3D wire")
    handle = kernel._register(kernel._wires, wire.Wire())
    if len(curves) == 1 and isinstance(curves[0], (Circle3D, Ellipse3D)):
        kernel._wire_planes[handle] = curves[0].plane
    return handle


def make_torus(
    kernel: OcctKernel,
    major_radius: float,
    minor_radius: float,
    plane: Plane,
    angle_rad: float = math.tau,
) -> ShapeId:
    _positive(major_radius, minor_radius, angle_rad)
    _require(
        major_radius > minor_radius,
        "Torus major_radius must exceed minor_radius",
    )
    _require(
        angle_rad <= math.tau + 1e-9,
        "Torus angle must not exceed 2*pi radians",
    )
    ax2 = _frame(plane).Ax2()
    clamped = min(float(angle_rad), math.tau)
    if abs(clamped - math.tau) < 1e-9:
        builder = BRepPrimAPI_MakeTorus(ax2, float(major_radius), float(minor_radius))
    else:
        builder = BRepPrimAPI_MakeTorus(
            ax2, float(major_radius), float(minor_radius), clamped
        )
    return kernel._store(builder.Shape())


def make_wedge(
    kernel: OcctKernel,
    dx: float,
    dy: float,
    dz: float,
    xmin: float,
    zmin: float,
    xmax: float,
    zmax: float,
    plane: Plane,
) -> ShapeId:
    _positive(dx, dy, dz)
    _require(
        all(map(math.isfinite, (xmin, zmin, xmax, zmax))),
        "Expected finite wedge bounds",
    )
    _require(xmin <= xmax and zmin <= zmax, "Expected xmin <= xmax and zmin <= zmax")
    builder = BRepPrimAPI_MakeWedge(
        _frame(plane).Ax2(),
        float(dx),
        float(dy),
        float(dz),
        float(xmin),
        float(zmin),
        float(xmax),
        float(zmax),
    )
    return kernel._store(builder.Shape())


def _face_wires(face) -> tuple:
    outer = BRepTools.OuterWire_s(face)
    holes = []
    explorer = TopExp_Explorer(face, TopAbs_WIRE)
    while explorer.More():
        wire = TopoDS.Wire(explorer.Current())
        if not wire.IsSame(outer):
            holes.append(wire)
        explorer.Next()
    return outer, holes


def _profile_ax2(kernel: OcctKernel, handle: FaceId | WireId, wire) -> gp_Ax2:
    if handle in kernel._faces:
        surf = BRepAdaptor_Surface(kernel._faces[handle])
        if surf.GetType().name == "GeomAbs_Plane":
            return surf.Plane().Position().Ax2()
    if handle in kernel._wire_planes:
        return _frame(kernel._wire_planes[handle]).Ax2()
    finder = BRepBuilderAPI_FindPlane(wire)
    if finder.Found():
        return finder.Plane().Pln().Position().Ax2()
    return gp_Ax2()


def _has_solid(shape) -> bool:
    return TopExp_Explorer(shape, TopAbs_SOLID).More()


def sweep(
    kernel: OcctKernel,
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
    handles: list[FaceId | WireId] = (
        [profile] if isinstance(profile, int) else list(profile)
    )
    _require(handles, "Sweep requires at least one profile")
    _require(
        mode in ("corrected_frenet", "frenet", "fixed", "fixed_binormal"),
        f"Unknown sweep mode: {mode}",
    )
    trans_enum = _TRANSITIONS[transition]
    contact_enum = _AUX_CONTACT[aux_contact]
    spine_wire = kernel._wires[path]
    aux_wire = kernel._wires[aux_spine] if aux_spine is not None else None

    outer_wires = []
    hole_wires = []
    for handle in handles:
        if handle in kernel._faces:
            outer, holes = _face_wires(kernel._faces[handle])
            outer_wires.append(outer)
            if holes:
                _require(
                    len(handles) == 1,
                    "Multi-section sweep does not support profiles with holes",
                )
                hole_wires = holes
        else:
            outer_wires.append(kernel._wires[handle])

    first_ax2 = _profile_ax2(kernel, handles[0], outer_wires[0])
    law = None
    if scale_law is not None:
        _require(len(outer_wires) == 1, "scale_law requires a single profile")
        pts_law = list(scale_law)
        _require(len(pts_law) >= 2, "scale_law requires at least two (u, scale) pairs")
        arr = Array1_gp_Pnt2d(1, len(pts_law))
        prev_u = -math.inf
        for i, (u, scale) in enumerate(pts_law, 1):
            _require(
                math.isfinite(u) and math.isfinite(scale) and scale > 0,
                "scale_law entries must have finite u and positive scale",
            )
            _require(u > prev_u, "scale_law parameters must be strictly increasing")
            prev_u = u
            arr.SetValue(i, gp_Pnt2d(float(u), float(scale)))
        law = Law_Interpol()
        law.Set(arr)

    binormal_dir = None
    if mode == "fixed_binormal" and aux_wire is None:
        _require(
            binormal is not None
            and len(binormal) == 3
            and all(map(math.isfinite, binormal))
            and any(binormal),
            "fixed_binormal mode requires a finite nonzero binormal vector",
        )
        binormal_dir = gp_Dir(
            float(binormal[0]), float(binormal[1]), float(binormal[2])
        )

    with_correction = transition == "round"

    def build_pipe(wires):
        pipe = BRepOffsetAPI_MakePipeShell(spine_wire)
        if aux_wire is not None:
            pipe.SetMode(aux_wire, True, contact_enum)
        elif mode == "corrected_frenet":
            pipe.SetMode(False)
        elif mode == "frenet":
            pipe.SetMode(True)
        elif mode == "fixed":
            pipe.SetMode(first_ax2)
        else:
            pipe.SetMode(binormal_dir)
        pipe.SetTransitionMode(trans_enum)
        if law is not None:
            pipe.SetLaw(wires[0], law, False, with_correction)
        else:
            for w in wires:
                pipe.Add(w, False, with_correction)
        pipe.Build()
        _require(pipe.IsDone(), "Sweep failed")
        if make_solid:
            _require(pipe.MakeSolid(), "Sweep failed to build solid")
            _require(_has_solid(pipe.Shape()), "Sweep did not produce a solid")
        return pipe.Shape()

    result = build_pipe(outer_wires)
    if hole_wires and make_solid:
        cutters = List_TopoDS_Shape()
        for hw in hole_wires:
            cutters.Append(build_pipe([hw]))
        args = List_TopoDS_Shape()
        args.Append(result)
        cut = BRepAlgoAPI_Cut()
        cut.SetNonDestructive(True)
        cut.SetArguments(args)
        cut.SetTools(cutters)
        cut.Build()
        _require(cut.IsDone() and _has_solid(cut.Shape()), "Hollow sweep cut failed")
        result = cut.Shape()
    return kernel._store(result)


def loft(
    kernel: OcctKernel,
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
    cont_enum = _CONTINUITY[continuity]
    profile_wires = []
    for p in profiles:
        wire = (
            kernel._wires[p]
            if p in kernel._wires
            else BRepTools.OuterWire_s(kernel._faces[p])
        )
        if solid:
            _require(BRep_Tool.IsClosed_s(wire), "Open loft profile")
        profile_wires.append(wire)

    n_total = (
        len(profile_wires)
        + (1 if start_vertex is not None else 0)
        + (1 if end_vertex is not None else 0)
    )
    _require(
        len(profile_wires) >= 1 and n_total >= 2,
        "Loft requires two or more profiles or vertices",
    )

    guide_list = list(guides)
    if not guide_list:
        builder = BRepOffsetAPI_ThruSections(solid, ruled)
        builder.SetMutableInput(False)
        if smoothing and continuity in ("g1", "g2"):
            cont_enum = GeomAbs_C1 if continuity == "g1" else GeomAbs_C2
        builder.SetContinuity(cont_enum)
        builder.SetSmoothing(smoothing)
        builder.CheckCompatibility(check_compatibility)
        if start_vertex is not None:
            builder.AddVertex(BRepBuilderAPI_MakeVertex(_pnt3(start_vertex)).Vertex())
        for wire in profile_wires:
            builder.AddWire(wire)
        if end_vertex is not None:
            builder.AddVertex(BRepBuilderAPI_MakeVertex(_pnt3(end_vertex)).Vertex())
        builder.Build()
        _require(builder.IsDone(), "Loft failed")
        return kernel._store(builder.Shape())

    _require(
        1 <= len(guide_list) <= 2,
        "Guide loft supports one or two guide curves",
    )
    pipe = BRepOffsetAPI_MakePipeShell(kernel._wires[guide_list[0]])
    if len(guide_list) == 1:
        pipe.SetMode(False)
    else:
        pipe.SetMode(kernel._wires[guide_list[1]], True, BRepFill_ContactOnBorder)
    if start_vertex is not None:
        pipe.Add(BRepBuilderAPI_MakeVertex(_pnt3(start_vertex)).Vertex())
    with_correction = len(guide_list) == 1
    for wire in profile_wires:
        pipe.Add(wire, False, with_correction)
    if end_vertex is not None:
        pipe.Add(BRepBuilderAPI_MakeVertex(_pnt3(end_vertex)).Vertex())
    pipe.Build()
    _require(pipe.IsDone(), "Guide loft failed")
    if solid:
        _require(pipe.MakeSolid(), "Guide loft failed to build solid")
        _require(_has_solid(pipe.Shape()), "Guide loft did not produce a solid")
    return kernel._store(pipe.Shape())
