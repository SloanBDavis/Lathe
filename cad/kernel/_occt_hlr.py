"""Analytic 2D Hidden Line Removal (HLR) projection using Open CASCADE."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Section
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
from OCP.BRepLib import BRepLib
from OCP.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace
from OCP.GCPnts import GCPnts_TangentialDeflection
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from .protocol import HlrEdge2D, HlrLayer, HlrProjection, Plane, ShapeId, Vec3

if TYPE_CHECKING:
    from .occt import OcctKernel

_EPS = 1e-9


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _unit_vec(v: Vec3, name: str) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    _require(
        arr.shape == (3,) and bool(np.isfinite(arr).all()),
        f"Expected finite 3D vector for {name}",
    )
    length = float(np.linalg.norm(arr))
    _require(length > _EPS, f"Expected nonzero 3D vector for {name}")
    return arr / length


def _projection_ax2(view_dir: Vec3, up: Vec3) -> gp_Ax2:
    """Build a right-handed projection frame with +Z toward the viewer."""
    z_dir = _unit_vec(view_dir, "view_dir")
    up_dir = _unit_vec(up, "up")
    x_dir = np.cross(up_dir, z_dir)
    if float(np.linalg.norm(x_dir)) < 1e-7:
        fallback = (
            np.array([0.0, 1.0, 0.0])
            if z_dir[2] >= 0.0
            else np.array([0.0, -1.0, 0.0])
        )
        if abs(float(np.dot(fallback, z_dir))) > 0.99:
            fallback = np.array([1.0, 0.0, 0.0])
        x_dir = np.cross(fallback, z_dir)
    x_dir = x_dir / float(np.linalg.norm(x_dir))
    return gp_Ax2(
        gp_Pnt(0.0, 0.0, 0.0),
        gp_Dir(float(z_dir[0]), float(z_dir[1]), float(z_dir[2])),
        gp_Dir(float(x_dir[0]), float(x_dir[1]), float(x_dir[2])),
    )


def _has_topology(shape, kind) -> bool:
    return TopExp_Explorer(shape, kind).More()


def _extract_edge_2d(
    edge,
    layer: HlrLayer,
    deflection: float,
    *,
    planar_xy: bool = True,
) -> HlrEdge2D | None:
    if BRep_Tool.Degenerated_s(edge):
        return None
    curve = BRepAdaptor_Curve(edge)
    u0 = float(curve.FirstParameter())
    u1 = float(curve.LastParameter())
    if not (math.isfinite(u0) and math.isfinite(u1)):
        return None
    if u1 < u0:
        u0, u1 = u1, u0

    ctype = curve.GetType()
    if ctype == GeomAbs_Line:
        p0 = curve.Value(u0)
        p1 = curve.Value(u1)
        pt0 = (float(p0.X()), float(p0.Y()))
        pt1 = (float(p1.X()), float(p1.Y()))
        if math.hypot(pt1[0] - pt0[0], pt1[1] - pt0[1]) <= _EPS:
            return None
        return HlrEdge2D(layer=layer, kind="line", points=(pt0, pt1))

    if ctype == GeomAbs_Circle:
        circ = curve.Circle()
        pos = circ.Position()
        z_comp = float(pos.Direction().Z())
        if planar_xy or abs(z_comp) >= 1.0 - 1e-6:
            cx = float(pos.Location().X())
            cy = float(pos.Location().Y())
            radius = float(circ.Radius())
            if not (math.isfinite(radius) and radius > _EPS):
                return None
            span = u1 - u0
            if span >= math.tau - 1e-5:
                return HlrEdge2D(
                    layer=layer,
                    kind="circle",
                    points=(),
                    center=(cx, cy),
                    radius=radius,
                )
            if span <= _EPS:
                return None
            alpha0 = math.atan2(
                float(pos.XDirection().Y()), float(pos.XDirection().X())
            )
            if z_comp >= 0.0:
                ccw_start = alpha0 + u0
                ccw_end = alpha0 + u1
            else:
                ccw_start = alpha0 - u1
                ccw_end = alpha0 - u0
            start_rad = ccw_start % math.tau
            arc_span = ccw_end - ccw_start
            end_rad = start_rad + arc_span
            p_start = (
                cx + radius * math.cos(start_rad),
                cy + radius * math.sin(start_rad),
            )
            p_end = (
                cx + radius * math.cos(end_rad),
                cy + radius * math.sin(end_rad),
            )
            return HlrEdge2D(
                layer=layer,
                kind="arc",
                points=(p_start, p_end),
                center=(cx, cy),
                radius=radius,
                start_rad=start_rad,
                end_rad=end_rad,
            )

    poly = GCPnts_TangentialDeflection(curve, 0.1, deflection)
    pts: list[tuple[float, float]] = []
    for i in range(1, poly.NbPoints() + 1):
        p = poly.Value(i)
        xy = (float(p.X()), float(p.Y()))
        if not pts or math.hypot(xy[0] - pts[-1][0], xy[1] - pts[-1][1]) > _EPS:
            pts.append(xy)
    if len(pts) < 2:
        p0 = curve.Value(u0)
        p1 = curve.Value(u1)
        pt0 = (float(p0.X()), float(p0.Y()))
        pt1 = (float(p1.X()), float(p1.Y()))
        if math.hypot(pt1[0] - pt0[0], pt1[1] - pt0[1]) <= _EPS:
            return None
        pts = [pt0, pt1]
    return HlrEdge2D(layer=layer, kind="polyline", points=tuple(pts))


def _collect_compound_edges(
    compound,
    layer: HlrLayer,
    deflection: float,
    *,
    build_curves_3d: bool = True,
    planar_xy: bool = True,
) -> list[HlrEdge2D]:
    if compound is None or compound.IsNull():
        return []
    if build_curves_3d:
        BRepLib.BuildCurves3d_s(compound)
    result: list[HlrEdge2D] = []
    exp = TopExp_Explorer(compound, TopAbs_EDGE)
    while exp.More():
        edge = TopoDS.Edge(exp.Current())
        item = _extract_edge_2d(edge, layer, deflection, planar_xy=planar_xy)
        if item is not None:
            result.append(item)
        exp.Next()
    return result


def _clip_and_section(
    raw_shapes: Sequence,
    section_plane: Plane,
    ax2: gp_Ax2,
    deflection: float,
) -> tuple[list, list[HlrEdge2D]]:
    origin = np.asarray(section_plane.origin, dtype=float)
    normal = _unit_vec(section_plane.normal, "section_plane.normal")
    x_dir = _unit_vec(section_plane.x_dir, "section_plane.x_dir")
    _require(bool(np.isfinite(origin).all()), "Invalid section_plane.origin")

    sec_ax3 = gp_Ax3(
        gp_Pnt(float(origin[0]), float(origin[1]), float(origin[2])),
        gp_Dir(float(normal[0]), float(normal[1]), float(normal[2])),
        gp_Dir(float(x_dir[0]), float(x_dir[1]), float(x_dir[2])),
    )
    pln = gp_Pln(sec_ax3)
    inf_face = BRepBuilderAPI_MakeFace(pln).Face()
    neg_ref = origin - normal
    half_space = BRepPrimAPI_MakeHalfSpace(
        inf_face, gp_Pnt(float(neg_ref[0]), float(neg_ref[1]), float(neg_ref[2]))
    ).Solid()

    proj_trsf = gp_Trsf()
    proj_trsf.SetTransformation(gp_Ax3(ax2))

    clipped_shapes = []
    section_edges: list[HlrEdge2D] = []
    for shape in raw_shapes:
        sec_builder = BRepAlgoAPI_Section(shape, pln, False)
        sec_builder.Approximation(False)
        sec_builder.Build()
        if sec_builder.IsDone() and not sec_builder.Shape().IsNull():
            sec_shape = sec_builder.Shape()
            if _has_topology(sec_shape, TopAbs_EDGE):
                projected_sec = BRepBuilderAPI_Transform(
                    sec_shape, proj_trsf, True
                ).Shape()
                section_edges.extend(
                    _collect_compound_edges(
                        projected_sec,
                        "section",
                        deflection,
                        build_curves_3d=False,
                        planar_xy=False,
                    )
                )

        cut_builder = BRepAlgoAPI_Cut(shape, half_space)
        if cut_builder.IsDone() and not cut_builder.Shape().IsNull():
            clipped = cut_builder.Shape()
            if _has_topology(clipped, TopAbs_FACE) or _has_topology(
                clipped, TopAbs_EDGE
            ):
                clipped_shapes.append(clipped)

    return clipped_shapes, section_edges


def _compute_bbox_2d(
    edges: Sequence[HlrEdge2D],
) -> tuple[tuple[float, float], tuple[float, float]]:
    if not edges:
        return (0.0, 0.0), (0.0, 0.0)
    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf

    def include(x: float, y: float) -> None:
        nonlocal min_x, min_y, max_x, max_y
        min_x = min(min_x, x)
        max_x = max(max_x, x)
        min_y = min(min_y, y)
        max_y = max(max_y, y)

    for edge in edges:
        if edge.kind == "circle" and edge.center is not None and edge.radius is not None:
            cx, cy = edge.center
            r = edge.radius
            include(cx - r, cy - r)
            include(cx + r, cy + r)
        elif (
            edge.kind == "arc"
            and edge.center is not None
            and edge.radius is not None
            and edge.start_rad is not None
            and edge.end_rad is not None
        ):
            for px, py in edge.points:
                include(px, py)
            cx, cy = edge.center
            r = edge.radius
            for k in range(9):
                ang = k * (math.pi / 2.0)
                if edge.start_rad <= ang <= edge.end_rad:
                    include(cx + r * math.cos(ang), cy + r * math.sin(ang))
        else:
            for px, py in edge.points:
                include(px, py)

    if not math.isfinite(min_x):
        return (0.0, 0.0), (0.0, 0.0)
    return (float(min_x), float(min_y)), (float(max_x), float(max_y))


def project_hlr(
    kernel: OcctKernel,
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
    _require(bool(shapes), "At least one shape is required for project_hlr")
    _require(
        not isinstance(deflection, bool)
        and isinstance(deflection, (int, float))
        and math.isfinite(deflection)
        and deflection > 0.0,
        "deflection must be a finite positive float",
    )
    raw_shapes = [kernel._shapes[sid] for sid in shapes]
    ax2 = _projection_ax2(view_dir, up)

    section_edges: list[HlrEdge2D] = []
    if section_plane is not None:
        work_shapes, section_edges = _clip_and_section(
            raw_shapes, section_plane, ax2, float(deflection)
        )
    else:
        work_shapes = raw_shapes

    edges: list[HlrEdge2D] = []
    if work_shapes:
        hlr = HLRBRep_Algo()
        for shape in work_shapes:
            hlr.Add(shape)
        hlr.Projector(HLRAlgo_Projector(ax2))
        hlr.Update()
        hlr.Hide()

        extractor = HLRBRep_HLRToShape(hlr)
        compounds: list[tuple[HlrLayer, object]] = [
            ("visible", extractor.VCompound()),
        ]
        if include_outlines:
            compounds.append(("outline_visible", extractor.OutLineVCompound()))
        if include_hidden:
            compounds.append(("hidden", extractor.HCompound()))
            if include_outlines:
                compounds.append(("outline_hidden", extractor.OutLineHCompound()))
        if include_smooth:
            compounds.append(("smooth", extractor.Rg1LineVCompound()))

        for layer, comp in compounds:
            edges.extend(
                _collect_compound_edges(comp, layer, float(deflection))
            )

    edges.extend(section_edges)
    bbox_min, bbox_max = _compute_bbox_2d(edges)
    return HlrProjection(edges=tuple(edges), bbox_min=bbox_min, bbox_max=bbox_max)
