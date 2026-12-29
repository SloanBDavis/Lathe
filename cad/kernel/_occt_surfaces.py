"""OCCT freeform NURBS/Bezier surfaces, Coons/Filling patches, open sheets & sewing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_NoError, BRepCheck_Shell
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepFill import BRepFill
from OCP.BRepGProp import BRepGProp
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.collections import (
    Array1_double,
    Array1_int,
    Array2_double,
    Array2_gp_Pnt,
)
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.Geom import (
    Geom_BezierSurface,
    Geom_BSplineCurve,
    Geom_BSplineSurface,
    Geom_TrimmedCurve,
)
from OCP.GeomAbs import GeomAbs_C0, GeomAbs_C1, GeomAbs_C2, GeomAbs_G1
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
from OCP.GeomConvert import GeomConvert, GeomConvert_CompCurveToBSplineCurve
from OCP.GeomFill import (
    GeomFill_BSplineCurves,
    GeomFill_CoonsStyle,
    GeomFill_CurvedStyle,
    GeomFill_StretchStyle,
)
from OCP.GeomProjLib import GeomProjLib
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.ShapeFix import ShapeFix_Solid
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shell

from .protocol import (
    CoonsStyle,
    FaceId,
    FillingContinuity,
    KernelError,
    ShapeId,
    Vec3,
    WireId,
)

if TYPE_CHECKING:
    from .occt import OcctKernel

_COONS_STYLES = {
    "stretch": GeomFill_StretchStyle,
    "coons": GeomFill_CoonsStyle,
    "curved": GeomFill_CurvedStyle,
}

# In OCCT BRepFill_Filling, GeomAbs_Shape is cast directly to integer order
# (0=G0, 1=G1, 2=G2) in BRepFill_CurveConstraint; GeomAbs_G2 (enum value 3)
# raises "The continuity is not G0 G1 or G2", while GeomAbs_C1 (enum value 2)
# activates order-2 G2 curvature continuity.
_FILLING_CONTINUITY = {
    "g0": GeomAbs_C0,
    "g1": GeomAbs_G1,
    "g2": GeomAbs_C1,
}

_TYPES = {
    "face": (TopAbs_FACE, TopoDS.Face),
    "edge": (TopAbs_EDGE, TopoDS.Edge),
    "shell": (TopAbs_SHELL, TopoDS.Shell),
    "solid": (TopAbs_SOLID, TopoDS.Solid),
    "vertex": (TopAbs_VERTEX, TopoDS.Vertex),
}


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_real(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _is_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _pnt3(pt: Vec3) -> gp_Pnt:
    _require(
        len(pt) == 3 and all(_is_real(c) for c in pt),
        "Expected finite 3D point",
    )
    return gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2]))


def _dir3(vec: Vec3) -> gp_Dir:
    _require(
        len(vec) == 3
        and all(_is_real(c) for c in vec)
        and math.hypot(float(vec[0]), float(vec[1]), float(vec[2])) > 1e-12,
        "Expected finite nonzero 3D direction",
    )
    return gp_Dir(float(vec[0]), float(vec[1]), float(vec[2]))


def _parse_point_grid(
    grid: Sequence[Sequence[Vec3]],
) -> tuple[Array2_gp_Pnt, int, int]:
    rows = [list(row) for row in grid]
    nu = len(rows)
    _require(nu >= 2, "Surface grid requires at least 2 rows (nu >= 2)")
    nv = len(rows[0])
    _require(nv >= 2, "Surface grid requires at least 2 columns (nv >= 2)")
    _require(
        all(len(row) == nv for row in rows),
        "Surface grid must be rectangular (all rows must have equal length)",
    )
    arr = Array2_gp_Pnt(1, nu, 1, nv)
    for i, row in enumerate(rows, 1):
        for j, pt in enumerate(row, 1):
            arr.SetValue(i, j, _pnt3(pt))
    return arr, nu, nv


def _parse_weight_grid(
    weights: Sequence[Sequence[float]], nu: int, nv: int
) -> Array2_double:
    rows = [list(row) for row in weights]
    _require(
        len(rows) == nu and all(len(row) == nv for row in rows),
        "Weights grid shape must match poles grid shape",
    )
    arr = Array2_double(1, nu, 1, nv)
    for i, row in enumerate(rows, 1):
        for j, w in enumerate(row, 1):
            _require(
                _is_real(w) and float(w) > 0.0,
                "Surface weights must be finite positive numbers",
            )
            arr.SetValue(i, j, float(w))
    return arr


def _uniform_knots_and_mults(
    n_poles: int, degree: int, periodic: bool
) -> tuple[Array1_double, Array1_int]:
    if periodic:
        n_knots = n_poles + 1
        knots = Array1_double(1, n_knots)
        mults = Array1_int(1, n_knots)
        for i in range(n_knots):
            knots.SetValue(i + 1, float(i) / float(n_poles))
            mults.SetValue(i + 1, 1)
        return knots, mults

    n_knots = n_poles - degree + 1
    knots = Array1_double(1, n_knots)
    mults = Array1_int(1, n_knots)
    for i in range(n_knots):
        knots.SetValue(i + 1, float(i) / float(n_knots - 1))
        mults.SetValue(i + 1, degree + 1 if i in (0, n_knots - 1) else 1)
    return knots, mults


def _subshapes(shape, kind: str):
    typ, cast = _TYPES[kind]
    items = ShapeMap()
    TopExp.MapShapes_s(shape, typ, items)
    return [cast(items.FindKey(i)) for i in range(1, items.Extent() + 1)]


def _volume_mass(shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def _wire_edges(wire) -> list:
    edges = []
    explorer = BRepTools_WireExplorer(wire)
    while explorer.More():
        edge = explorer.Current()
        if not BRep_Tool.Degenerated_s(edge):
            edges.append(edge)
        explorer.Next()
    return edges


def _edge_to_bspline(edge) -> Geom_BSplineCurve:
    first, last = BRep_Tool.Range_s(edge)
    loc = TopLoc_Location()
    curve = BRep_Tool.Curve_s(edge, loc, first, last)
    _require(curve is not None, "Edge has no 3D curve")
    if not loc.IsIdentity():
        curve = curve.Transformed(loc.Transformation())
    trimmed = Geom_TrimmedCurve(curve, first, last)
    if edge.Orientation() == TopAbs_REVERSED:
        trimmed.Reverse()
    return GeomConvert.CurveToBSplineCurve_s(trimmed)


def _wire_to_bspline(wire) -> Geom_BSplineCurve:
    edges = _wire_edges(wire)
    _require(edges, "Boundary wire has no edges")
    if len(edges) == 1:
        return _edge_to_bspline(edges[0])
    comp = GeomConvert_CompCurveToBSplineCurve(_edge_to_bspline(edges[0]))
    for edge in edges[1:]:
        _require(
            comp.Add(_edge_to_bspline(edge), 1e-4, True),
            "Failed to merge multi-edge boundary wire into a single BSpline curve",
        )
    return comp.BSplineCurve()


def _copy_curve(curve: Geom_BSplineCurve, reverse: bool = False) -> Geom_BSplineCurve:
    copied = Geom_BSplineCurve(curve)
    if reverse:
        copied.Reverse()
    return copied


def _orient_two_curves(
    c0: Geom_BSplineCurve, c1: Geom_BSplineCurve, style: CoonsStyle
) -> tuple[Geom_BSplineCurve, Geom_BSplineCurve]:
    s0, e0 = c0.StartPoint(), c0.EndPoint()
    s1, e1 = c1.StartPoint(), c1.EndPoint()
    if style == "curved":
        # GeomFill_CurvedStyle for 2 curves requires a shared start point.
        pairs = (
            (s0.Distance(s1), False, False),
            (s0.Distance(e1), False, True),
            (e0.Distance(s1), True, False),
            (e0.Distance(e1), True, True),
        )
        best_dist, rev0, rev1 = min(pairs, key=lambda item: item[0])
        _require(
            best_dist <= 1e-2,
            "Curved 2-sided patch requires the two boundary curves to meet at a corner",
        )
        return _copy_curve(c0, rev0), _copy_curve(c1, rev1)

    # Stretch and Coons styles span between opposing curves running in the same direction.
    same_dir = s0.Distance(s1) + e0.Distance(e1)
    opp_dir = s0.Distance(e1) + e0.Distance(s1)
    return _copy_curve(c0, False), _copy_curve(c1, opp_dir < same_dir)


def _orient_loop_curves(
    curves: list[Geom_BSplineCurve], tol: float = 1e-2
) -> list[Geom_BSplineCurve]:
    """Orient (and if needed reorder) 3 or 4 boundary curves into a closed end-to-end loop."""
    n = len(curves)

    def try_order(order: list[int]) -> list[Geom_BSplineCurve] | None:
        ordered = [curves[idx] for idx in order]
        for rev_first in (False, True):
            chain = [_copy_curve(ordered[0], rev_first)]
            ok = True
            for nxt in ordered[1:]:
                prev_end = chain[-1].EndPoint()
                d_fwd = prev_end.Distance(nxt.StartPoint())
                d_rev = prev_end.Distance(nxt.EndPoint())
                if min(d_fwd, d_rev) > tol:
                    ok = False
                    break
                chain.append(_copy_curve(nxt, d_rev < d_fwd))
            if ok and chain[-1].EndPoint().Distance(chain[0].StartPoint()) <= tol:
                return chain
        return None

    # First respect the caller's order if it already forms a closed loop.
    direct = try_order(list(range(n)))
    if direct is not None:
        return direct

    # Otherwise search cyclic permutations fixing index 0 (only 2 for n=3, 6 for n=4).
    from itertools import permutations

    for perm in permutations(range(1, n)):
        result = try_order([0, *perm])
        if result is not None:
            return result

    raise ValueError(
        "Boundary wires do not meet end-to-end to form a closed boundary loop"
    )


def _prepare_edge_on_support_face(edge, support_face):
    """Ensure edge carries a 2D pcurve on support_face before MakeFilling G1/G2 Add."""
    first, last = BRep_Tool.Range_s(edge)
    existing_2d = BRep_Tool.CurveOnSurface_s(edge, support_face, first, last)
    if existing_2d is not None:
        return edge

    loc = TopLoc_Location()
    c3d = BRep_Tool.Curve_s(edge, loc, first, last)
    _require(c3d is not None, "Boundary edge has no 3D curve")
    if not loc.IsIdentity():
        c3d = c3d.Transformed(loc.Transformation())

    surf_loc = TopLoc_Location()
    surf = BRep_Tool.Surface_s(support_face, surf_loc)
    _require(surf is not None, "Support face has no surface")
    c3d_local = (
        c3d
        if surf_loc.IsIdentity()
        else c3d.Transformed(surf_loc.Inverted().Transformation())
    )
    c2d = GeomProjLib.Curve2d_s(c3d_local, first, last, surf)
    _require(
        c2d is not None,
        "Boundary edge could not be projected onto support face",
    )
    edge_copy = BRepBuilderAPI_MakeEdge(c3d, first, last).Edge()
    if edge.Orientation() == TopAbs_REVERSED:
        edge_copy = TopoDS.Edge(edge_copy.Reversed())
    BRep_Builder().UpdateEdge(edge_copy, c2d, support_face, 1e-6)
    return edge_copy


def make_bspline_surface(
    kernel: OcctKernel,
    poles: Sequence[Sequence[Vec3]],
    *,
    u_degree: int = 3,
    v_degree: int = 3,
    weights: Sequence[Sequence[float]] | None = None,
    u_periodic: bool = False,
    v_periodic: bool = False,
) -> ShapeId:
    poles_arr, nu, nv = _parse_point_grid(poles)
    _require(
        _is_int(u_degree) and 1 <= u_degree < nu,
        f"Expected integer u_degree with 1 <= u_degree < {nu}, got {u_degree!r}",
    )
    _require(
        _is_int(v_degree) and 1 <= v_degree < nv,
        f"Expected integer v_degree with 1 <= v_degree < {nv}, got {v_degree!r}",
    )
    _require(
        isinstance(u_periodic, bool) and isinstance(v_periodic, bool),
        "u_periodic and v_periodic must be booleans",
    )
    u_knots, u_mults = _uniform_knots_and_mults(nu, u_degree, u_periodic)
    v_knots, v_mults = _uniform_knots_and_mults(nv, v_degree, v_periodic)

    if weights is not None:
        weights_arr = _parse_weight_grid(weights, nu, nv)
        surf = Geom_BSplineSurface(
            poles_arr,
            weights_arr,
            u_knots,
            v_knots,
            u_mults,
            v_mults,
            u_degree,
            v_degree,
            u_periodic,
            v_periodic,
        )
    else:
        surf = Geom_BSplineSurface(
            poles_arr,
            u_knots,
            v_knots,
            u_mults,
            v_mults,
            u_degree,
            v_degree,
            u_periodic,
            v_periodic,
        )

    builder = BRepBuilderAPI_MakeFace(surf, 1e-6)
    _require(builder.IsDone(), "BSpline surface face construction failed")
    return kernel._store(builder.Face())


def interpolate_surface(
    kernel: OcctKernel,
    points: Sequence[Sequence[Vec3]],
    *,
    min_degree: int = 3,
    max_degree: int = 8,
    tolerance: float = 1e-4,
) -> ShapeId:
    pts_arr, _, _ = _parse_point_grid(points)
    _require(
        _is_int(min_degree) and _is_int(max_degree) and 1 <= min_degree <= max_degree,
        "Expected integer degrees with 1 <= min_degree <= max_degree",
    )
    _require(
        _is_real(tolerance) and float(tolerance) > 0.0,
        "Expected finite positive tolerance",
    )
    fit = GeomAPI_PointsToBSplineSurface(
        pts_arr, int(min_degree), int(max_degree), GeomAbs_C2, float(tolerance)
    )
    _require(fit.IsDone(), "Surface interpolation failed")
    builder = BRepBuilderAPI_MakeFace(fit.Surface(), 1e-6)
    _require(builder.IsDone(), "Interpolated surface face construction failed")
    return kernel._store(builder.Face())


def make_bezier_surface(
    kernel: OcctKernel,
    poles: Sequence[Sequence[Vec3]],
    *,
    weights: Sequence[Sequence[float]] | None = None,
) -> ShapeId:
    poles_arr, nu, nv = _parse_point_grid(poles)
    if weights is not None:
        weights_arr = _parse_weight_grid(weights, nu, nv)
        surf = Geom_BezierSurface(poles_arr, weights_arr)
    else:
        surf = Geom_BezierSurface(poles_arr)
    builder = BRepBuilderAPI_MakeFace(surf, 1e-6)
    _require(builder.IsDone(), "Bezier surface face construction failed")
    return kernel._store(builder.Face())


def make_coons_surface(
    kernel: OcctKernel,
    boundary_wires: Sequence[WireId],
    *,
    style: CoonsStyle = "coons",
) -> ShapeId:
    _require(
        style in _COONS_STYLES,
        f"Unsupported Coons style {style!r}; expected one of {tuple(_COONS_STYLES)}",
    )
    wire_ids = list(boundary_wires)
    _require(
        2 <= len(wire_ids) <= 4,
        f"Coons surface requires 2, 3, or 4 boundary wires, got {len(wire_ids)}",
    )
    curves = [_wire_to_bspline(kernel._wires[wid]) for wid in wire_ids]

    if len(curves) == 2:
        oriented = list(_orient_two_curves(curves[0], curves[1], style))
    else:
        oriented = _orient_loop_curves(curves)

    # OCCT GeomFill_CoonsStyle requires cubic (degree >= 3) BSpline curves on 3/4-sided patches.
    if style == "coons":
        for curve in oriented:
            if curve.Degree() < 3:
                curve.IncreaseDegree(3)

    filler = GeomFill_BSplineCurves(*oriented, _COONS_STYLES[style])
    surf = filler.Surface()
    _require(surf is not None, "Coons surface generation failed")
    builder = BRepBuilderAPI_MakeFace(surf, 1e-6)
    _require(builder.IsDone(), "Coons surface face construction failed")
    return kernel._store(builder.Face())


def make_filling_surface(
    kernel: OcctKernel,
    boundary_wires: Sequence[WireId],
    *,
    continuity: FillingContinuity = "g0",
    support_faces: Sequence[tuple[int, FaceId]] = (),
    constraint_points: Sequence[Vec3] = (),
    degree: int = 3,
) -> ShapeId:
    _require(
        continuity in _FILLING_CONTINUITY,
        f"Unsupported continuity {continuity!r}; expected one of {tuple(_FILLING_CONTINUITY)}",
    )
    _require(
        _is_int(degree) and degree >= 2,
        f"Expected integer degree >= 2, got {degree!r}",
    )
    wire_ids = list(boundary_wires)
    _require(wire_ids, "Filling surface requires at least one boundary wire")

    edges = []
    for wid in wire_ids:
        w_edges = _wire_edges(kernel._wires[wid])
        _require(w_edges, f"Boundary wire {wid} has no edges")
        edges.extend(w_edges)
    _require(edges, "Filling surface requires at least one boundary edge")

    support_map: dict[int, object] = {}
    for edge_idx, face_id in support_faces:
        _require(
            _is_int(edge_idx) and 0 <= edge_idx < len(edges),
            f"support_faces edge_idx {edge_idx!r} out of range [0, {len(edges)})",
        )
        _require(
            edge_idx not in support_map,
            f"Duplicate support face for boundary edge index {edge_idx}",
        )
        support_map[edge_idx] = kernel._faces[face_id]

    pts = [_pnt3(pt) for pt in constraint_points]
    cont_enum = _FILLING_CONTINUITY[continuity]

    fill = BRepOffsetAPI_MakeFilling(int(degree))
    for idx, edge in enumerate(edges):
        if idx in support_map:
            support_face = support_map[idx]
            prepared = (
                _prepare_edge_on_support_face(edge, support_face)
                if cont_enum != GeomAbs_C0
                else edge
            )
            fill.Add(prepared, support_face, cont_enum)
        else:
            fill.Add(edge, GeomAbs_C0)

    for pt in pts:
        fill.Add(pt)

    fill.Build()
    _require(fill.IsDone(), "Filling surface construction failed")
    result = fill.Shape()
    _require(not result.IsNull(), "Filling surface produced a null shape")
    return kernel._store(result)


def _oriented_trimmed_curve(edge) -> tuple[Geom_TrimmedCurve, float, float]:
    """Return a 3D trimmed curve oriented along the edge's topological direction."""
    first, last = BRep_Tool.Range_s(edge)
    loc = TopLoc_Location()
    curve = BRep_Tool.Curve_s(edge, loc, first, last)
    _require(curve is not None, "Edge has no 3D curve")
    if not loc.IsIdentity():
        curve = curve.Transformed(loc.Transformation())
    trimmed = Geom_TrimmedCurve(curve, first, last)
    if edge.Orientation() == TopAbs_REVERSED:
        trimmed.Reverse()
    return trimmed, float(trimmed.FirstParameter()), float(trimmed.LastParameter())


def _wire_arc_length_layout(
    edges: list,
) -> tuple[list[tuple[object, float, float, float]], float]:
    """Return per-edge (edge, start_frac, end_frac, length) and total arc length."""
    lengths: list[float] = []
    for edge in edges:
        adaptor = BRepAdaptor_Curve(edge)
        length = float(GCPnts_AbscissaPoint.Length_s(adaptor))
        _require(math.isfinite(length) and length > 1e-12, "Degenerate zero-length rail edge")
        lengths.append(length)
    total = sum(lengths)
    layout: list[tuple[object, float, float, float]] = []
    acc = 0.0
    for idx, (edge, length) in enumerate(zip(edges, lengths, strict=True)):
        f0 = acc / total
        acc += length
        f1 = 1.0 if idx == len(edges) - 1 else acc / total
        layout.append((edge, f0, f1, length))
    return layout, total


def _merge_fractions(fracs_a: list[float], fracs_b: list[float], tol: float = 1e-7) -> list[float]:
    raw = sorted([0.0, 1.0, *fracs_a, *fracs_b])
    merged: list[float] = [0.0]
    for f in raw:
        f_clamped = min(1.0, max(0.0, f))
        if f_clamped - merged[-1] > tol:
            merged.append(f_clamped)
    if 1.0 - merged[-1] <= tol:
        merged[-1] = 1.0
    else:
        merged.append(1.0)
    return merged


def _subdivide_wire_to_fractions(
    edges: list,
    layout: list[tuple[object, float, float, float]],
    total_length: float,
    fractions: list[float],
):
    """Split a wire's edges at normalized arc-length breakpoints so two rails align 1-to-1."""
    wb = BRepBuilderAPI_MakeWire()
    e_idx = 0
    n_edges = len(layout)

    # Cache oriented curve + adaptor per original edge index.
    curve_cache: dict[int, tuple[Geom_TrimmedCurve, GeomAdaptor_Curve, float, float]] = {}

    def get_curve(idx: int):
        if idx not in curve_cache:
            trimmed, u0, u1 = _oriented_trimmed_curve(layout[idx][0])
            curve_cache[idx] = (trimmed, GeomAdaptor_Curve(trimmed), u0, u1)
        return curve_cache[idx]

    for k in range(len(fractions) - 1):
        fa, fb = fractions[k], fractions[k + 1]
        mid_f = 0.5 * (fa + fb)
        while e_idx + 1 < n_edges and layout[e_idx][2] < mid_f - 1e-12:
            e_idx += 1
        edge, ef0, ef1, edge_len = layout[e_idx]
        if abs(fa - ef0) <= 1e-7 and abs(fb - ef1) <= 1e-7:
            sub_edge = edge
        else:
            trimmed, adaptor, u_start, u_end = get_curve(e_idx)
            ds0 = max(0.0, min(edge_len, (fa - ef0) * total_length))
            ds1 = max(0.0, min(edge_len, (fb - ef0) * total_length))
            if ds0 <= 1e-9:
                u0 = u_start
            else:
                ab0 = GCPnts_AbscissaPoint(adaptor, ds0, u_start)
                _require(ab0.IsDone(), "Failed to subdivide rail edge")
                u0 = float(ab0.Parameter())
            if edge_len - ds1 <= 1e-9:
                u1 = u_end
            else:
                ab1 = GCPnts_AbscissaPoint(adaptor, ds1, u_start)
                _require(ab1.IsDone(), "Failed to subdivide rail edge")
                u1 = float(ab1.Parameter())
            _require(u1 > u0 + 1e-12, "Degenerate subdivided rail segment")
            mk = BRepBuilderAPI_MakeEdge(trimmed, u0, u1)
            _require(mk.IsDone(), "Failed to build subdivided rail edge")
            sub_edge = mk.Edge()
        wb.Add(sub_edge)
        _require(wb.IsDone(), "Failed to assemble subdivided rail wire")

    return wb.Wire()


def _verify_rails_bound_shape(shape, edges_a: list, edges_b: list) -> None:
    """Confirm every rail segment of both input wires lies on the ruled result."""
    for edge in (*edges_a, *edges_b):
        adaptor = BRepAdaptor_Curve(edge)
        u0 = float(adaptor.FirstParameter())
        u1 = float(adaptor.LastParameter())
        for frac in (0.0, 0.5, 1.0):
            pt = adaptor.Value(u0 + frac * (u1 - u0))
            vtx = BRepBuilderAPI_MakeVertex(pt).Vertex()
            dist = BRepExtrema_DistShapeShape(vtx, shape)
            _require(
                dist.IsDone() and dist.NbSolution() > 0 and float(dist.Value()) <= 1e-2,
                "Ruled surface does not span the complete boundary rails",
            )


def make_ruled_surface(
    kernel: OcctKernel, wire_a: WireId, wire_b: WireId
) -> ShapeId:
    wa = kernel._wires[wire_a]
    wb = kernel._wires[wire_b]
    edges_a = _wire_edges(wa)
    edges_b = _wire_edges(wb)
    _require(edges_a and edges_b, "Ruled surface wires must contain at least one edge")

    if len(edges_a) == 1 and len(edges_b) == 1:
        shape = BRepFill.Face_s(edges_a[0], edges_b[0])
        expected_faces = 1
    elif len(edges_a) == len(edges_b):
        shape = BRepFill.Shell_s(wa, wb)
        expected_faces = len(edges_a)
    else:
        layout_a, total_a = _wire_arc_length_layout(edges_a)
        layout_b, total_b = _wire_arc_length_layout(edges_b)
        fracs_a = [item[2] for item in layout_a[:-1]]
        fracs_b = [item[2] for item in layout_b[:-1]]
        merged = _merge_fractions(fracs_a, fracs_b)
        wa_sub = _subdivide_wire_to_fractions(edges_a, layout_a, total_a, merged)
        wb_sub = _subdivide_wire_to_fractions(edges_b, layout_b, total_b, merged)
        shape = BRepFill.Shell_s(wa_sub, wb_sub)
        expected_faces = len(merged) - 1

    faces = _subshapes(shape, "face") if not shape.IsNull() else []
    _require(
        not shape.IsNull() and len(faces) == expected_faces,
        "Ruled surface failed to span all rail segments",
    )
    _verify_rails_bound_shape(shape, edges_a, edges_b)
    return kernel._store(shape)


def make_extruded_surface(
    kernel: OcctKernel, wire: WireId, direction: Vec3, distance: float
) -> ShapeId:
    _require(
        _is_real(distance) and abs(float(distance)) > 0.0,
        "Expected finite nonzero extrude distance",
    )
    vec = gp_Vec(_dir3(direction)) * float(distance)
    builder = BRepPrimAPI_MakePrism(kernel._wires[wire], vec, True)
    _require(builder.IsDone(), "Extruded surface construction failed")
    shape = builder.Shape()
    _require(
        not shape.IsNull() and _subshapes(shape, "face"),
        "Extruded surface produced no faces",
    )
    return kernel._store(shape)


def make_revolved_surface(
    kernel: OcctKernel,
    wire: WireId,
    axis_origin: Vec3,
    axis_dir: Vec3,
    angle_rad: float,
) -> ShapeId:
    _require(
        _is_real(angle_rad) and 0.0 < abs(float(angle_rad)) <= math.tau + 1e-9,
        "Revolve angle must be in (0, 2*pi] radians",
    )
    axis = gp_Ax1(_pnt3(axis_origin), _dir3(axis_dir))
    clamped = math.copysign(min(abs(float(angle_rad)), math.tau), float(angle_rad))
    builder = BRepPrimAPI_MakeRevol(kernel._wires[wire], axis, clamped, True)
    _require(builder.IsDone(), "Revolved surface construction failed")
    shape = builder.Shape()
    _require(
        not shape.IsNull() and _subshapes(shape, "face"),
        "Revolved surface produced no faces",
    )
    return kernel._store(shape)


def make_planar_surface(
    kernel: OcctKernel, outer: WireId, holes: Sequence[WireId] = ()
) -> ShapeId:
    face_id = kernel.make_face(outer, holes)
    return kernel._store(kernel._faces[face_id])


def _is_closed_manifold_shell(shell) -> bool:
    if not BRep_Tool.IsClosed_s(shell):
        return False
    ef_map = EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(shell, TopAbs_EDGE, TopAbs_FACE, ef_map)
    if ef_map.Extent() == 0:
        return False
    for i in range(1, ef_map.Extent() + 1):
        edge = TopoDS.Edge(ef_map.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        if ef_map.FindFromIndex(i).Size() != 2:
            return False
    return True


def _collect_closed_shells_from_sewed(sewed, op: str) -> list:
    """Extract closed manifold shells, wrapping any standalone closed face (e.g. sphere)."""
    shells = list(_subshapes(sewed, "shell"))
    free_faces = TopExp_Explorer(sewed, TopAbs_FACE, TopAbs_SHELL)
    builder = BRep_Builder()
    while free_faces.More():
        face = TopoDS.Face(free_faces.Current())
        wrapped = TopoDS_Shell()
        builder.MakeShell(wrapped)
        builder.Add(wrapped, face)
        if BRepCheck_Shell(wrapped).Closed() == BRepCheck_NoError:
            wrapped.Closed(True)
        if _is_closed_manifold_shell(wrapped):
            shells.append(wrapped)
        else:
            raise KernelError(
                "NON_MANIFOLD",
                op,
                "Sewed shell is not closed (free edges remain)",
            )
        free_faces.Next()

    if not shells:
        raise KernelError(
            "NON_MANIFOLD",
            op,
            "Sewed shell is not closed (free edges remain)",
        )
    for shell in shells:
        if not _is_closed_manifold_shell(shell):
            raise KernelError(
                "NON_MANIFOLD",
                op,
                "Sewed shell is not closed (free edges remain)",
            )
    return shells


def _bbox_bounds(shape) -> tuple[float, float, float, float, float, float]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        BRepBndLib.Add_s(shape, box)
    mn = box.CornerMin()
    mx = box.CornerMax()
    return (
        float(mn.X()),
        float(mn.Y()),
        float(mn.Z()),
        float(mx.X()),
        float(mx.Y()),
        float(mx.Z()),
    )


def _bboxes_overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    tol: float = 1e-6,
) -> bool:
    return (
        a[0] <= b[3] + tol
        and b[0] <= a[3] + tol
        and a[1] <= b[4] + tol
        and b[1] <= a[4] + tol
        and a[2] <= b[5] + tol
        and b[2] <= a[5] + tol
    )


def _sample_point_on_shell(shell) -> gp_Pnt:
    vertices = _subshapes(shell, "vertex")
    if vertices:
        return BRep_Tool.Pnt_s(vertices[0])
    edges = _subshapes(shell, "edge")
    for edge in edges:
        if not BRep_Tool.Degenerated_s(edge):
            adaptor = BRepAdaptor_Curve(edge)
            return adaptor.Value(
                0.5 * (float(adaptor.FirstParameter()) + float(adaptor.LastParameter()))
            )
    raise ValueError("Closed shell has no vertices or edges")


def _has_self_intersection(shape) -> bool:
    analyzer = BOPAlgo_ArgumentAnalyzer()
    analyzer.SetShape1(shape)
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
    return bool(analyzer.HasFaulty())


def _build_solids_from_closed_shells(
    shells: Sequence,
    *,
    tolerance: float = 1e-4,
    op: str = "sew_shapes",
) -> object:
    """Reconstruct shell containment hierarchy, reject crossing/touching shells, and validate."""
    items: list[tuple[float, object, object, tuple[float, float, float, float, float, float]]] = []
    for shell in shells:
        maker = BRepBuilderAPI_MakeSolid(shell)
        if not maker.IsDone():
            raise KernelError("NON_MANIFOLD", op, "Failed to build solid from closed shell")
        fixer = ShapeFix_Solid(maker.Solid())
        fixer.SetPrecision(float(tolerance))
        fixer.Perform()
        solid = fixer.Solid()
        vol = _volume_mass(solid)
        if vol < 0.0:
            solid = TopoDS.Solid(solid.Reversed())
            vol = _volume_mass(solid)
        if not (math.isfinite(vol) and vol > 0.0):
            raise KernelError(
                "NON_MANIFOLD",
                op,
                f"Sewed solid has non-positive volume ({vol})",
            )
        if not BRepCheck_Analyzer(solid).IsValid():
            raise KernelError(
                "NON_MANIFOLD",
                op,
                "Sewed solid failed BRepCheck validation",
            )
        oriented_shells = _subshapes(solid, "shell")
        if len(oriented_shells) != 1:
            raise KernelError(
                "NON_MANIFOLD",
                op,
                "Closed shell produced unexpected shell topology",
            )
        items.append((vol, oriented_shells[0], solid, _bbox_bounds(solid)))

    # Sort largest volume first so any enclosing shell strictly precedes its cavities.
    items.sort(key=lambda entry: entry[0], reverse=True)
    n = len(items)

    # Reject any pair of closed shells that intersect or touch (non-manifold / crossing).
    touch_tol = max(1e-7, min(float(tolerance), 1e-4))
    for i in range(n):
        for j in range(i + 1, n):
            if not _bboxes_overlap(items[i][3], items[j][3], tol=touch_tol):
                continue
            dist = BRepExtrema_DistShapeShape(items[i][1], items[j][1])
            if not dist.IsDone() or dist.NbSolution() == 0 or float(dist.Value()) <= touch_tol:
                raise KernelError(
                    "NON_MANIFOLD",
                    op,
                    "Sewed shells intersect or touch non-manifoldly",
                )

    # Reconstruct immediate enclosing parent for every shell.
    parents: list[int | None] = [None] * n
    for j in range(1, n):
        pt = _sample_point_on_shell(items[j][1])
        # Walk backwards from smallest larger shell to find deepest enclosing container.
        for i in range(j - 1, -1, -1):
            if not _bboxes_overlap(items[i][3], items[j][3], tol=touch_tol):
                continue
            classifier = BRepClass3d_SolidClassifier(items[i][2])
            classifier.Perform(pt, touch_tol)
            if classifier.State() == TopAbs_IN:
                parents[j] = i
                break

    depths = [0] * n
    for j in range(n):
        d = 0
        cur = parents[j]
        while cur is not None:
            d += 1
            cur = parents[cur]
        depths[j] = d

    children: dict[int, list[int]] = {i: [] for i in range(n)}
    for j, p in enumerate(parents):
        if p is not None:
            children[p].append(j)

    built_solids = []
    for i in range(n):
        if depths[i] % 2 != 0:
            # Odd-depth shells are cavities attached to their enclosing even-depth solid.
            continue
        void_indices = children[i]
        if not void_indices:
            built_solids.append(items[i][2])
            continue

        maker = BRepBuilderAPI_MakeSolid(items[i][1])
        expected_vol = items[i][0]
        for c_idx in void_indices:
            void_shell = TopoDS.Shell(items[c_idx][1].Reversed())
            maker.Add(void_shell)
            expected_vol -= items[c_idx][0]
        if not maker.IsDone():
            raise KernelError(
                "NON_MANIFOLD",
                op,
                "Failed to attach cavity shell to enclosing solid",
            )
        solid = maker.Solid()
        if not BRepCheck_Analyzer(solid).IsValid():
            fixer = ShapeFix_Solid(solid)
            fixer.SetPrecision(float(tolerance))
            fixer.Perform()
            solid = fixer.Solid()
        vol = _volume_mass(solid)
        if vol < 0.0:
            solid = TopoDS.Solid(solid.Reversed())
            vol = _volume_mass(solid)
        if not (math.isfinite(vol) and vol > 0.0 and expected_vol > 0.0):
            raise KernelError(
                "NON_MANIFOLD",
                op,
                f"Hollow solid has non-positive volume ({vol})",
            )
        if abs(vol - expected_vol) > max(1e-3, 1e-3 * expected_vol):
            raise KernelError(
                "NON_MANIFOLD",
                op,
                f"Hollow solid volume mismatch ({vol} vs expected {expected_vol})",
            )
        if not BRepCheck_Analyzer(solid).IsValid():
            raise KernelError(
                "NON_MANIFOLD",
                op,
                "Hollow solid failed BRepCheck validation",
            )
        built_solids.append(solid)

    if len(built_solids) == 1:
        result = built_solids[0]
    else:
        compound = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(compound)
        for s in built_solids:
            builder.Add(compound, s)
        result = compound

    if not BRepCheck_Analyzer(result).IsValid():
        raise KernelError(
            "NON_MANIFOLD",
            op,
            "Sewed solid failed BRepCheck validation",
        )

    # Check non-manifold vertices shared across distinct shells and self-intersections.
    vs_map = EdgeFaceMap()
    TopExp.MapShapesAndUniqueAncestors_s(result, TopAbs_VERTEX, TopAbs_SHELL, vs_map)
    for idx in range(1, vs_map.Extent() + 1):
        if vs_map.FindFromIndex(idx).Size() > 1:
            raise KernelError(
                "NON_MANIFOLD",
                op,
                "Non-manifold vertex shared by multiple shells",
            )

    if _has_self_intersection(result):
        raise KernelError(
            "NON_MANIFOLD",
            op,
            "Self-intersecting geometry detected in sewed solid",
        )

    return result


def sew_shapes(
    kernel: OcctKernel,
    shapes: Sequence[ShapeId],
    *,
    tolerance: float = 1e-4,
    make_solid: bool = True,
) -> ShapeId:
    shape_ids = list(shapes)
    _require(shape_ids, "sew_shapes requires at least one shape")
    _require(
        _is_real(tolerance) and float(tolerance) > 0.0,
        "Expected finite positive sewing tolerance",
    )
    _require(isinstance(make_solid, bool), "make_solid must be a boolean")

    # Preserve an already closed single shell directly without letting Sewing unwrap it to a Face.
    if len(shape_ids) == 1:
        only = kernel._shapes[shape_ids[0]]
        if only.ShapeType() == TopAbs_SHELL and _is_closed_manifold_shell(TopoDS.Shell(only)):
            if not make_solid:
                return kernel._store(only)
            result = _build_solids_from_closed_shells(
                [TopoDS.Shell(only)], tolerance=float(tolerance), op="sew_shapes"
            )
            return kernel._store(result)

    sewer = BRepBuilderAPI_Sewing(float(tolerance))
    for sid in shape_ids:
        sewer.Add(kernel._shapes[sid])
    sewer.Perform()
    sewed = sewer.SewedShape()
    _require(not sewed.IsNull(), "Sewing produced a null shape")

    if not make_solid:
        return kernel._store(sewed)

    if sewer.NbFreeEdges() > 0:
        raise KernelError(
            "NON_MANIFOLD",
            "sew_shapes",
            "Sewed shell is not closed (free edges remain)",
        )

    shells = _collect_closed_shells_from_sewed(sewed, "sew_shapes")
    result = _build_solids_from_closed_shells(
        shells, tolerance=float(tolerance), op="sew_shapes"
    )
    return kernel._store(result)
