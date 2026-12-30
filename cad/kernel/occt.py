"""Native Open CASCADE backend. Coordinates are in mm, angles in radians."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from functools import wraps
from typing import Literal

import numpy as np
import OCP
from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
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
from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.collections import List_TopoDS_Shape
from OCP.Extrema import Extrema_ExtAlgo_Tree, Extrema_ExtFlag_MIN
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.gp import gp_Ax1, gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_FORWARD,
    TopAbs_IN,
    TopAbs_ON,
    TopAbs_OUT,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_UNKNOWN,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound

from . import _occt_bop, _occt_features, _occt_interop
from ._occt_parallel import Prototype, map_jobs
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
    if len(matrix) != 16:
        raise ValueError("Expected a proper rigid transform (det=+1)")
    m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23, m30, m31, m32, m33 = (
        float(v) for v in matrix
    )
    _require(
        all(
            math.isfinite(v)
            for v in (
                m00, m01, m02, m03,
                m10, m11, m12, m13,
                m20, m21, m22, m23,
                m30, m31, m32, m33,
            )
        )
        and abs(m30) <= 1e-8
        and abs(m31) <= 1e-8
        and abs(m32) <= 1e-8
        and abs(m33 - 1.0) <= 1e-8,
        "Expected a proper rigid transform (det=+1)",
    )
    # Check R^T R == I and det(R) == +1 without NumPy overhead.
    c00 = m00 * m00 + m10 * m10 + m20 * m20
    c11 = m01 * m01 + m11 * m11 + m21 * m21
    c22 = m02 * m02 + m12 * m12 + m22 * m22
    c01 = m00 * m01 + m10 * m11 + m20 * m21
    c02 = m00 * m02 + m10 * m12 + m20 * m22
    c12 = m01 * m02 + m11 * m12 + m21 * m22
    det = (
        m00 * (m11 * m22 - m12 * m21)
        - m01 * (m10 * m22 - m12 * m20)
        + m02 * (m10 * m21 - m11 * m20)
    )
    _require(
        abs(c00 - 1.0) <= 1e-5
        and abs(c11 - 1.0) <= 1e-5
        and abs(c22 - 1.0) <= 1e-5
        and abs(c01) <= 1e-5
        and abs(c02) <= 1e-5
        and abs(c12) <= 1e-5
        and abs(det - 1.0) <= 1e-5,
        "Expected a proper rigid transform (det=+1)",
    )
    tr = gp_Trsf()
    tr.SetValues(m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23)
    return tr


def _subshapes(shape, kind):
    typ, cast = _TYPES[kind]
    items = ShapeMap()
    TopExp.MapShapes_s(shape, typ, items)
    return [cast(items.FindKey(i)) for i in range(1, items.Extent() + 1)]


def _iter_shape_list(items):
    """Iterate an OCP List_TopoDS_Shape without pybind11's slow __iter__ wrapper."""
    size = items.Size()
    if size == 0:
        return ()
    if size == 1:
        return (items.First(),)
    if size == 2:
        return (items.First(), items.Last())
    out = []
    copy = List_TopoDS_Shape(items)
    while not copy.IsEmpty():
        out.append(copy.First())
        copy.RemoveFirst()
    return out


def _has_disconnected_vertex_fan(shape) -> bool:
    """Return True if any vertex has incident face corners forming multiple fans."""
    # On a 2-manifold without boundary, a disconnected fan requires at least two
    # disjoint cycles of face corners around a vertex, hence >= 4 incident edge ends.
    ve_map = EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_VERTEX, TopAbs_EDGE, ve_map)
    high_v_indices: set[int] = set()
    for i in range(1, ve_map.Extent() + 1):
        if ve_map.FindFromIndex(i).Size() >= 4:
            high_v_indices.add(i)
    if not high_v_indices:
        return False

    vf_map = EdgeFaceMap()
    TopExp.MapShapesAndUniqueAncestors_s(shape, TopAbs_VERTEX, TopAbs_FACE, vf_map)
    e_map = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, e_map)
    candidate_faces = ShapeMap()
    for vi in high_v_indices:
        v = ve_map.FindKey(vi)
        vfi = vf_map.FindIndex(v)
        if vfi:
            for inc_face in _iter_shape_list(vf_map.FindFromIndex(vfi)):
                candidate_faces.Add(inc_face)

    corners_by_vertex: dict[int, list[tuple[tuple[int, int], tuple[int, int]]]] = (
        defaultdict(list)
    )
    for fi in range(1, candidate_faces.Extent() + 1):
        face = TopoDS.Face(candidate_faces.FindKey(fi))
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
                vid = ve_map.FindIndex(vertex)
                if vid not in high_v_indices:
                    continue
                eid_prev = e_map.FindIndex(prev_edge)
                eid_curr = e_map.FindIndex(curr_edge)
                if not (eid_prev and eid_curr):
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
    """Exact geometry-only enclosing bounding box (never uses display triangulation)."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        BRepBndLib.Add_s(shape, box, False)
    return BBox(box.CornerMin().Coord(), box.CornerMax().Coord())


def _fast_bbox(shape):
    """Conservative geometry-only enclosing bounding box (independent of display meshing)."""
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box, False)
    if box.IsVoid():
        BRepBndLib.AddOptimal_s(shape, box, False, False)
    return BBox(box.CornerMin().Coord(), box.CornerMax().Coord())


def _is_unit_proper_rigid(tr: gp_Trsf, tol: float = 1e-12) -> bool:
    """Return True iff tr is an orientation-preserving, unit-scale rigid isometry."""
    if tr.IsNegative():
        return False
    if abs(float(tr.ScaleFactor()) - 1.0) > tol:
        return False
    r00 = float(tr.Value(1, 1))
    r01 = float(tr.Value(1, 2))
    r02 = float(tr.Value(1, 3))
    r10 = float(tr.Value(2, 1))
    r11 = float(tr.Value(2, 2))
    r12 = float(tr.Value(2, 3))
    r20 = float(tr.Value(3, 1))
    r21 = float(tr.Value(3, 2))
    r22 = float(tr.Value(3, 3))
    return (
        abs(r00 * r00 + r10 * r10 + r20 * r20 - 1.0) <= tol
        and abs(r01 * r01 + r11 * r11 + r21 * r21 - 1.0) <= tol
        and abs(r02 * r02 + r12 * r12 + r22 * r22 - 1.0) <= tol
        and abs(r00 * r01 + r10 * r11 + r20 * r21) <= tol
        and abs(r00 * r02 + r10 * r12 + r20 * r22) <= tol
        and abs(r01 * r02 + r11 * r12 + r21 * r22) <= tol
    )


def _arc_sinc_factor(du: float) -> float:
    """Compute sin(du/2) / (du/2) accurately for 0 < du <= 2*pi without cutoff drift."""
    half = 0.5 * du
    if abs(du - math.tau) <= 1e-15:
        return 0.0
    if half < 1e-4:
        h2 = half * half
        return 1.0 - h2 / 6.0 + (h2 * h2) / 120.0
    if du > math.pi:
        half_rem = 0.5 * (math.tau - du)
        return math.sin(max(0.0, half_rem)) / half
    return math.sin(half) / half


def _circle_arc_bbox_from_frame(
    cx: float,
    cy: float,
    cz: float,
    ux: float,
    uy: float,
    uz: float,
    vx: float,
    vy: float,
    vz: float,
    dx: float,
    dy: float,
    dz: float,
    r: float,
    u0: float,
    u1: float,
) -> BBox:
    if u1 - u0 >= math.tau - 1e-14:
        hx = r * math.sqrt(max(0.0, 1.0 - dx * dx))
        hy = r * math.sqrt(max(0.0, 1.0 - dy * dy))
        hz = r * math.sqrt(max(0.0, 1.0 - dz * dz))
        return BBox((cx - hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz + hz))
    angles = [u0, u1]
    inv_pi = 1.0 / math.pi
    for uc, vc in ((ux, vx), (uy, vy), (uz, vz)):
        if abs(uc) > 1e-12 or abs(vc) > 1e-12:
            base_a = math.atan2(vc, uc)
            ang = base_a + math.floor((u0 - base_a) * inv_pi) * math.pi
            while ang <= u0:
                ang += math.pi
            while ang < u1:
                angles.append(ang)
                ang += math.pi
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    for a in angles:
        ca, sa = math.cos(a), math.sin(a)
        x = cx + r * (ca * ux + sa * vx)
        y = cy + r * (ca * uy + sa * vy)
        z = cz + r * (ca * uz + sa * vz)
        min_x = min(min_x, x)
        max_x = max(max_x, x)
        min_y = min(min_y, y)
        max_y = max(max_y, y)
        min_z = min(min_z, z)
        max_z = max(max_z, z)
    return BBox((min_x, min_y, min_z), (max_x, max_y, max_z))


def _circle_edge_props(
    edge,
) -> tuple[Vec3, float, Vec3, float, BBox, tuple[float, ...]] | None:
    """Exact closed-form centroid, length, axis, radius, AABB, and local frame for a 3D circular edge."""
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() != GeomAbs_Circle:
        return None
    u0 = float(curve.FirstParameter())
    u1 = float(curve.LastParameter())
    du = u1 - u0
    if not (math.isfinite(u0) and math.isfinite(u1)) or du <= 0.0 or du > math.tau + 1e-12:
        return None
    circ = curve.Circle()
    r = float(circ.Radius())
    pos = circ.Position()
    cx, cy, cz = pos.Location().Coord()
    dx, dy, dz = pos.Direction().Coord()
    ux, uy, uz = pos.XDirection().Coord()
    vx, vy, vz = pos.YDirection().Coord()
    length = r * du
    um = 0.5 * (u0 + u1)
    s_factor = _arc_sinc_factor(du)
    ku = r * s_factor * math.cos(um)
    kv = r * s_factor * math.sin(um)
    cent = (cx + ku * ux + kv * vx, cy + ku * uy + kv * vy, cz + ku * uz + kv * vz)
    bbox = _circle_arc_bbox_from_frame(
        cx, cy, cz, ux, uy, uz, vx, vy, vz, dx, dy, dz, r, u0, u1
    )
    frame_data = (cx, cy, cz, ux, uy, uz, vx, vy, vz, r, u0, u1)
    return cent, length, (dx, dy, dz), r, bbox, frame_data


def _circle_edge_bbox(edge) -> BBox | None:
    res = _circle_edge_props(edge)
    return res[4] if res is not None else None


def _edge_exact_geom_bbox(edge) -> BBox:
    curve = BRepAdaptor_Curve(edge)
    ctype = curve.GetType()
    if ctype == GeomAbs_Line:
        u0 = float(curve.FirstParameter())
        u1 = float(curve.LastParameter())
        if math.isfinite(u0) and math.isfinite(u1) and u1 >= u0:
            p1 = curve.Value(u0).Coord()
            p2 = curve.Value(u1).Coord()
            return BBox(
                (min(p1[0], p2[0]), min(p1[1], p2[1]), min(p1[2], p2[2])),
                (max(p1[0], p2[0]), max(p1[1], p2[1]), max(p1[2], p2[2])),
            )
    elif ctype == GeomAbs_Circle:
        bb = _circle_edge_bbox(edge)
        if bb is not None:
            return bb
    return _bbox(edge)


def _face_boundary_geom_bbox(face) -> tuple[list[float], list[float]] | None:
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    any_geom = False
    for edge in _subshapes(face, "edge"):
        if BRep_Tool.Degenerated_s(edge):
            continue
        any_geom = True
        bb = _edge_exact_geom_bbox(edge)
        for k in range(3):
            lo[k] = min(lo[k], bb.min_pt[k])
            hi[k] = max(hi[k], bb.max_pt[k])
    for vertex in _subshapes(face, "vertex"):
        any_geom = True
        px, py, pz = BRep_Tool.Pnt_s(vertex).Coord()
        lo[0] = min(lo[0], px)
        hi[0] = max(hi[0], px)
        lo[1] = min(lo[1], py)
        hi[1] = max(hi[1], py)
        lo[2] = min(lo[2], pz)
        hi[2] = max(hi[2], pz)
    return (lo, hi) if any_geom else None


def _plane_face_exact_bbox(
    face,
) -> tuple[BBox, tuple[tuple[Vec3, ...], tuple[tuple[float, ...], ...]] | None]:
    """Exact geometry-only AABB for a planar face (and analytic boundary primitives when lines/circles)."""
    pts: list[Vec3] = []
    circles: list[tuple[float, ...]] = []
    all_analytic = True
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    for edge in _subshapes(face, "edge"):
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        ctype = curve.GetType()
        if ctype == GeomAbs_Line:
            u0 = float(curve.FirstParameter())
            u1 = float(curve.LastParameter())
            if not (math.isfinite(u0) and math.isfinite(u1)) or u1 < u0:
                all_analytic = False
                break
            p1 = curve.Value(u0).Coord()
            p2 = curve.Value(u1).Coord()
            pts.append(p1)
            pts.append(p2)
            min_x = min(min_x, p1[0], p2[0])
            max_x = max(max_x, p1[0], p2[0])
            min_y = min(min_y, p1[1], p2[1])
            max_y = max(max_y, p1[1], p2[1])
            min_z = min(min_z, p1[2], p2[2])
            max_z = max(max_z, p1[2], p2[2])
        elif ctype == GeomAbs_Circle:
            cprops = _circle_edge_props(edge)
            if cprops is None:
                all_analytic = False
                break
            _cent, _len, caxis, _r, cbb, cframe = cprops
            circles.append((*cframe, caxis[0], caxis[1], caxis[2]))
            min_x = min(min_x, cbb.min_pt[0])
            max_x = max(max_x, cbb.max_pt[0])
            min_y = min(min_y, cbb.min_pt[1])
            max_y = max(max_y, cbb.max_pt[1])
            min_z = min(min_z, cbb.min_pt[2])
            max_z = max(max_z, cbb.max_pt[2])
        else:
            all_analytic = False
            break
    if all_analytic and (pts or circles):
        for vertex in _subshapes(face, "vertex"):
            vp = BRep_Tool.Pnt_s(vertex).Coord()
            pts.append(vp)
            min_x = min(min_x, vp[0])
            max_x = max(max_x, vp[0])
            min_y = min(min_y, vp[1])
            max_y = max(max_y, vp[1])
            min_z = min(min_z, vp[2])
            max_z = max(max_z, vp[2])
        return BBox((min_x, min_y, min_z), (max_x, max_y, max_z)), (
            tuple(pts),
            tuple(circles),
        )
    return _bbox(face), None


def _sphere_face_exact_bbox(face, sph) -> BBox:
    """Exact analytic geometry-only AABB for any trimmed/rotated sphere face."""
    eb = _face_boundary_geom_bbox(face)
    if eb is None:
        return _bbox(face)
    lo, hi = eb
    pos = sph.Position()
    cx, cy, cz = pos.Location().Coord()
    ux, uy, uz = pos.XDirection().Coord()
    vx, vy, vz = pos.YDirection().Coord()
    dx, dy, dz = pos.Direction().Coord()
    r = float(sph.Radius())
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    if not (math.isfinite(u0) and math.isfinite(u1) and math.isfinite(v0) and math.isfinite(v1)):
        return _bbox(face)
    fclass = None
    U = (ux, uy, uz)
    V = (vx, vy, vz)
    D = (dx, dy, dz)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            pt = [cx, cy, cz]
            pt[axis] += r * sign
            if (sign < 0.0 and pt[axis] >= lo[axis] - 1e-12) or (
                sign > 0.0 and pt[axis] <= hi[axis] + 1e-12
            ):
                continue
            lx = U[axis] * sign
            ly = V[axis] * sign
            lz = D[axis] * sign
            v_cand = math.asin(max(-1.0, min(1.0, lz)))
            if v_cand < v0 - 1e-7 or v_cand > v1 + 1e-7:
                continue
            if abs(v_cand) >= 0.5 * math.pi - 1e-9:
                # Near parametric pole: fall back to exact geometry-only AddOptimal.
                return _bbox(face)
            u_raw = math.atan2(ly, lx)
            u_c = u_raw + math.floor((u0 - u_raw) / math.tau) * math.tau
            while u_c < u0 - 1e-7:
                u_c += math.tau
            while u_c <= u1 + 1e-7:
                if fclass is None:
                    fclass = BRepTopAdaptor_FClass2d(face, 1e-7)
                st = fclass.Perform(gp_Pnt2d(u_c, v_cand))
                if st in (TopAbs_IN, TopAbs_ON):
                    for k in range(3):
                        lo[k] = min(lo[k], pt[k])
                        hi[k] = max(hi[k], pt[k])
                    break
                if st != TopAbs_OUT:
                    return _bbox(face)
                u_c += math.tau
    return BBox((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def _torus_face_exact_bbox(face, tor) -> BBox:
    """Exact analytic geometry-only AABB for any trimmed/rotated torus face."""
    R = float(tor.MajorRadius())
    r = float(tor.MinorRadius())
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    if not (
        math.isfinite(u0)
        and math.isfinite(u1)
        and math.isfinite(v0)
        and math.isfinite(v1)
    ):
        return _bbox(face)
    # Stationary-point formula requires R + r*cos(v) > 0 everywhere on [v0, v1].
    if R <= r + 1e-9:
        min_cos_v = min(math.cos(v0), math.cos(v1))
        # Check if any odd multiple of pi lies inside [v0, v1].
        k_pi = math.ceil((v0 - math.pi) / math.tau)
        if v0 <= math.pi + k_pi * math.tau <= v1:
            min_cos_v = -1.0
        if R + r * min_cos_v <= 1e-9:
            return _bbox(face)
    eb = _face_boundary_geom_bbox(face)
    if eb is None:
        return _bbox(face)
    lo, hi = eb
    pos = tor.Position()
    cx, cy, cz = pos.Location().Coord()
    ux, uy, uz = pos.XDirection().Coord()
    vx, vy, vz = pos.YDirection().Coord()
    dx, dy, dz = pos.Direction().Coord()
    fclass = None
    U = (ux, uy, uz)
    V = (vx, vy, vz)
    D = (dx, dy, dz)
    C = (cx, cy, cz)
    for k in range(3):
        a, b, c = U[k], V[k], D[k]
        s = math.hypot(a, b)
        if s < 1e-12:
            # Torus axis is aligned with coordinate axis k: height C[k] + r*c*sin(v)
            # is independent of u. Check if v = +/- pi/2 is interior to the face.
            um = 0.5 * (u0 + u1)
            for v_ext in (-0.5 * math.pi, 0.5 * math.pi):
                v_c = v_ext + math.floor((v0 - v_ext) / math.tau) * math.tau
                while v_c < v0 - 1e-7:
                    v_c += math.tau
                if v_c <= v1 + 1e-7:
                    val = C[k] + r * c * math.sin(v_ext)
                    if val < lo[k] - 1e-12 or val > hi[k] + 1e-12:
                        if fclass is None:
                            fclass = BRepTopAdaptor_FClass2d(face, 1e-7)
                        st = fclass.Perform(gp_Pnt2d(um, v_c))
                        if st in (TopAbs_IN, TopAbs_ON):
                            lo[k] = min(lo[k], val)
                            hi[k] = max(hi[k], val)
                        else:
                            # Could be a notched torus where u_mid misses the ring;
                            # fall back to exact geometry-only AddOptimal.
                            return _bbox(face)
            continue
        u_base = math.atan2(b, a)
        for u_s, s_signed in ((u_base, s), (u_base + math.pi, -s)):
            u_c = u_s + math.floor((u0 - u_s) / math.tau) * math.tau
            while u_c < u0 - 1e-7:
                u_c += math.tau
            while u_c <= u1 + 1e-7:
                v_base = math.atan2(c, s_signed)
                for v_s in (v_base, v_base + math.pi):
                    v_c = v_s + math.floor((v0 - v_s) / math.tau) * math.tau
                    while v_c < v0 - 1e-7:
                        v_c += math.tau
                    while v_c <= v1 + 1e-7:
                        cu, su = math.cos(u_c), math.sin(u_c)
                        cv, sv = math.cos(v_c), math.sin(v_c)
                        rad = R + r * cv
                        pt = (
                            cx + rad * (cu * ux + su * vx) + r * sv * dx,
                            cy + rad * (cu * uy + su * vy) + r * sv * dy,
                            cz + rad * (cu * uz + su * vz) + r * sv * dz,
                        )
                        if pt[k] < lo[k] - 1e-12 or pt[k] > hi[k] + 1e-12:
                            if fclass is None:
                                fclass = BRepTopAdaptor_FClass2d(face, 1e-7)
                            st = fclass.Perform(gp_Pnt2d(u_c, v_c))
                            if st in (TopAbs_IN, TopAbs_ON):
                                for m in range(3):
                                    lo[m] = min(lo[m], pt[m])
                                    hi[m] = max(hi[m], pt[m])
                            elif st != TopAbs_OUT:
                                return _bbox(face)
                        v_c += math.tau
                u_c += math.tau
    return BBox((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def _face_exact_geom_bbox(face) -> BBox:
    """Exact geometry-only AABB for any B-Rep face (zero mesh dependence)."""
    surface = BRepAdaptor_Surface(face)
    gtype = surface.GetType().name
    if gtype == "GeomAbs_Plane":
        return _plane_face_exact_bbox(face)[0]
    if gtype == "GeomAbs_Sphere":
        return _sphere_face_exact_bbox(face, surface.Sphere())
    if gtype == "GeomAbs_Torus":
        return _torus_face_exact_bbox(face, surface.Torus())
    if gtype == "GeomAbs_Cylinder":
        cprops = _cylinder_rect_props(face, surface.Cylinder())
        if cprops is not None:
            return cprops[2]
    return _bbox(face)


def _cylinder_rect_props(
    face, cyl
) -> tuple[Vec3, float, BBox, tuple[float, ...]] | None:
    """Exact centroid, area, AABB, and local frame for a certified UV-rectangular cylinder patch."""
    fwd_face = TopoDS.Face(face.Oriented(TopAbs_FORWARD))
    w_exp = TopExp_Explorer(fwd_face, TopAbs_WIRE)
    if not w_exp.More():
        return None
    wire = TopoDS.Wire(w_exp.Current())
    w_exp.Next()
    if w_exp.More():
        return None

    u0, u1, v0, v1 = BRepTools.UVBounds_s(fwd_face)
    if not (
        math.isfinite(u0)
        and math.isfinite(u1)
        and math.isfinite(v0)
        and math.isfinite(v1)
    ):
        return None
    du = u1 - u0
    dv = v1 - v0
    if du <= 1e-12 or dv <= 1e-12 or du > math.tau + 1e-7:
        return None

    ax_dir = cyl.Axis().Direction()
    r = float(cyl.Radius())
    tol_uv = 1e-6
    got_v0 = got_v1 = got_u0 = got_u1 = 0
    area2 = 0.0
    wexp = BRepTools_WireExplorer(wire, fwd_face)
    edge_count = 0
    while wexp.More():
        edge = wexp.Current()
        wexp.Next()
        if BRep_Tool.Degenerated_s(edge):
            return None
        edge_count += 1
        if edge_count > 4:
            return None
        pc = BRepAdaptor_Curve2d(edge, fwd_face)
        if pc.GetType() != GeomAbs_Line:
            return None
        pf, pl = float(pc.FirstParameter()), float(pc.LastParameter())
        if not (math.isfinite(pf) and math.isfinite(pl)) or pl <= pf:
            return None
        p_first = pc.Value(pf)
        p_last = pc.Value(pl)
        if edge.Orientation() == TopAbs_REVERSED:
            p0, p1 = p_last, p_first
        else:
            p0, p1 = p_first, p_last
        area2 += p0.X() * p1.Y() - p1.X() * p0.Y()

        curve = BRepAdaptor_Curve(edge)
        ctype = curve.GetType()
        if ctype == GeomAbs_Circle:
            circ = curve.Circle()
            if abs(circ.Axis().Direction().Dot(ax_dir)) < 1.0 - 1e-7:
                return None
            if abs(circ.Radius() - r) > 1e-6 * max(1.0, r):
                return None
            y0, y1 = p0.Y(), p1.Y()
            if abs(y0 - y1) > tol_uv:
                return None
            xlo, xhi = min(p0.X(), p1.X()), max(p0.X(), p1.X())
            if abs(xlo - u0) > tol_uv or abs(xhi - u1) > tol_uv:
                return None
            if abs(y0 - v0) <= tol_uv:
                got_v0 += 1
            elif abs(y0 - v1) <= tol_uv:
                got_v1 += 1
            else:
                return None
        elif ctype == GeomAbs_Line:
            if abs(curve.Line().Direction().Dot(ax_dir)) < 1.0 - 1e-7:
                return None
            x0, x1 = p0.X(), p1.X()
            if abs(x0 - x1) > tol_uv:
                return None
            ylo, yhi = min(p0.Y(), p1.Y()), max(p0.Y(), p1.Y())
            if abs(ylo - v0) > tol_uv or abs(yhi - v1) > tol_uv:
                return None
            if abs(x0 - u0) <= tol_uv:
                got_u0 += 1
            elif abs(x0 - u1) <= tol_uv:
                got_u1 += 1
            else:
                return None
        else:
            return None

    if not (got_v0 == 1 and got_v1 == 1 and got_u0 == 1 and got_u1 == 1):
        return None

    # Signed UV shoelace area on the forward face must equal +du * dv (rejects complements).
    expected_uv_area = du * dv
    if abs(0.5 * area2 - expected_uv_area) > 1e-5 * max(1.0, expected_uv_area):
        return None

    um = 0.5 * (u0 + u1)
    vm = 0.5 * (v0 + v1)
    area = r * du * dv
    pos = cyl.Position()
    ox, oy, oz = pos.Location().Coord()
    dx, dy, dz = pos.Direction().Coord()
    ux, uy, uz = pos.XDirection().Coord()
    vx, vy, vz = pos.YDirection().Coord()
    s_factor = _arc_sinc_factor(du)
    ku = r * s_factor * math.cos(um)
    kv = r * s_factor * math.sin(um)
    cent = (
        ox + vm * dx + ku * ux + kv * vx,
        oy + vm * dy + ku * uy + kv * vy,
        oz + vm * dz + ku * uz + kv * vz,
    )
    arc_bb = _circle_arc_bbox_from_frame(
        ox, oy, oz, ux, uy, uz, vx, vy, vz, dx, dy, dz, r, u0, u1
    )
    dvx0, dvx1 = v0 * dx, v1 * dx
    dvy0, dvy1 = v0 * dy, v1 * dy
    dvz0, dvz1 = v0 * dz, v1 * dz
    bbox = BBox(
        (
            arc_bb.min_pt[0] + min(dvx0, dvx1),
            arc_bb.min_pt[1] + min(dvy0, dvy1),
            arc_bb.min_pt[2] + min(dvz0, dvz1),
        ),
        (
            arc_bb.max_pt[0] + max(dvx0, dvx1),
            arc_bb.max_pt[1] + max(dvy0, dvy1),
            arc_bb.max_pt[2] + max(dvz0, dvz1),
        ),
    )
    frame_data = (ox, oy, oz, ux, uy, uz, vx, vy, vz, r, u0, u1, v0, v1)
    return cent, area, bbox, frame_data


def _loc_scalar_info(loc: TopLoc_Location):
    """Extract scalar (is_id, can_reuse, r00..r22, t0..t2, is_aa) without NumPy overhead."""
    if loc.IsIdentity():
        return (True, True, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, True)
    tr = loc.Transformation()
    if not _is_unit_proper_rigid(tr):
        return (False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
    r00 = float(tr.Value(1, 1))
    r01 = float(tr.Value(1, 2))
    r02 = float(tr.Value(1, 3))
    t0 = float(tr.Value(1, 4))
    r10 = float(tr.Value(2, 1))
    r11 = float(tr.Value(2, 2))
    r12 = float(tr.Value(2, 3))
    t1 = float(tr.Value(2, 4))
    r20 = float(tr.Value(3, 1))
    r21 = float(tr.Value(3, 2))
    r22 = float(tr.Value(3, 3))
    t2 = float(tr.Value(3, 4))
    a00, a01, a02 = abs(r00), abs(r01), abs(r02)
    a10, a11, a12 = abs(r10), abs(r11), abs(r12)
    a20, a21, a22 = abs(r20), abs(r21), abs(r22)
    tol = 1e-12
    o00 = abs(a00 - 1.0) <= tol
    o01 = abs(a01 - 1.0) <= tol
    o02 = abs(a02 - 1.0) <= tol
    o10 = abs(a10 - 1.0) <= tol
    o11 = abs(a11 - 1.0) <= tol
    o12 = abs(a12 - 1.0) <= tol
    o20 = abs(a20 - 1.0) <= tol
    o21 = abs(a21 - 1.0) <= tol
    o22 = abs(a22 - 1.0) <= tol
    is_aa = (
        (a00 <= tol or o00)
        and (a01 <= tol or o01)
        and (a02 <= tol or o02)
        and (a10 <= tol or o10)
        and (a11 <= tol or o11)
        and (a12 <= tol or o12)
        and (a20 <= tol or o20)
        and (a21 <= tol or o21)
        and (a22 <= tol or o22)
        and (o00 + o01 + o02 == 1)
        and (o10 + o11 + o12 == 1)
        and (o20 + o21 + o22 == 1)
        and (o00 + o10 + o20 == 1)
        and (o01 + o11 + o21 == 1)
        and (o02 + o12 + o22 == 1)
    )
    return (False, True, r00, r01, r02, r10, r11, r12, r20, r21, r22, t0, t1, t2, is_aa)


def _transform_exact_bbox_scalar(
    bbox: BBox,
    r00: float, r01: float, r02: float,
    r10: float, r11: float, r12: float,
    r20: float, r21: float, r22: float,
    t0: float, t1: float, t2: float,
) -> BBox:
    lx, ly, lz = bbox.min_pt
    hx, hy, hz = bbox.max_pt
    cx, cy, cz = 0.5 * (lx + hx), 0.5 * (ly + hy), 0.5 * (lz + hz)
    ex, ey, ez = 0.5 * (hx - lx), 0.5 * (hy - ly), 0.5 * (hz - lz)
    ncx = r00 * cx + r01 * cy + r02 * cz + t0
    ncy = r10 * cx + r11 * cy + r12 * cz + t1
    ncz = r20 * cx + r21 * cy + r22 * cz + t2
    nex = abs(r00) * ex + abs(r01) * ey + abs(r02) * ez
    ney = abs(r10) * ex + abs(r11) * ey + abs(r12) * ez
    nez = abs(r20) * ex + abs(r21) * ey + abs(r22) * ez
    return BBox((ncx - nex, ncy - ney, ncz - nez), (ncx + nex, ncy + ney, ncz + nez))


def _transform_boxes_np(
    bmin: np.ndarray, bmax: np.ndarray, rot: np.ndarray, trans: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    center = 0.5 * (bmin + bmax)
    half = 0.5 * (bmax - bmin)
    nc = center @ rot.T + trans
    nh = half @ np.abs(rot).T
    return nc - nh, nc + nh


def _face_bboxes(faces) -> tuple[np.ndarray, np.ndarray] | None:
    """Geometry-only conservative enclosing AABBs for faces (never uses display triangulation)."""
    count = len(faces)
    fmin = np.empty((count, 3), dtype=np.float64)
    fmax = np.empty((count, 3), dtype=np.float64)
    add_s = BRepBndLib.Add_s
    for i, face in enumerate(faces):
        box = Bnd_Box()
        add_s(face, box, False)
        if box.IsVoid():
            return None
        fmin[i] = box.CornerMin().Coord()
        fmax[i] = box.CornerMax().Coord()
    return fmin, fmax


def _trsf_rt(tr: gp_Trsf) -> tuple[np.ndarray, np.ndarray]:
    rot = np.array(
        [
            [tr.Value(1, 1), tr.Value(1, 2), tr.Value(1, 3)],
            [tr.Value(2, 1), tr.Value(2, 2), tr.Value(2, 3)],
            [tr.Value(3, 1), tr.Value(3, 2), tr.Value(3, 3)],
        ],
        dtype=np.float64,
    )
    trans = np.array(
        [tr.Value(1, 4), tr.Value(2, 4), tr.Value(3, 4)], dtype=np.float64
    )
    return rot, trans


def _is_axis_aligned_rotation(rot: np.ndarray, tol: float = 1e-12) -> bool:
    # A signed permutation matrix transforms any exact AABB into an exact AABB.
    abs_r = np.abs(rot)
    near_zero = abs_r <= tol
    near_one = np.abs(abs_r - 1.0) <= tol
    return bool(
        np.all(near_zero | near_one)
        and np.all(near_one.sum(axis=0) == 1)
        and np.all(near_one.sum(axis=1) == 1)
    )


def _transform_exact_bbox(bbox: BBox, rot: np.ndarray, trans: np.ndarray) -> BBox:
    lo = np.asarray(bbox.min_pt, dtype=np.float64)
    hi = np.asarray(bbox.max_pt, dtype=np.float64)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    new_center = rot @ center + trans
    new_half = np.abs(rot) @ half
    return BBox(
        tuple((new_center - new_half).tolist()),
        tuple((new_center + new_half).tolist()),
    )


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
    from . import _occt_curves

    return _occt_curves.curve_2d_edge(curve, frame)


class OcctKernel:
    def __init__(self):
        self._parallel_jobs = False
        self._next_id = 1
        self._shapes = {}
        self._faces = {}
        self._edges = {}
        self._wires = {}
        self._wire_planes: dict[WireId, Plane] = {}
        self._vertices = {}
        # TopTools_ShapeMapHasher compares by IsSame, ignoring orientation.
        self._reverse = ShapeMap()
        self._tshape_map = ShapeMap()
        self._ids = {}
        self._history = None
        self._pending_transform_history = None
        self._descriptor_cache: dict[tuple[str, int], EntityDescriptor] = {}
        self._proto_entity_cache: dict[
            tuple[str, int, object],
            tuple[str, Vec3, float, Vec3 | None, float | None, BBox | None, object],
        ] = {}
        self._bbox_cache: dict[int, BBox] = {}
        self._fast_bbox_cache: dict[int, BBox] = {}
        self._mass_cache: dict[int, MassProperties] = {}
        self._surface_area_cache: dict[int, float] = {}
        self._meshed_options: dict[int, MeshOptions] = {}
        self._mesh_sub_owners: dict[int, set[int]] = defaultdict(set)
        self._mesh_root_subs: dict[int, frozenset[int]] = {}
        self._shape_sub_tids_cache: dict[int, frozenset[int]] = {}
        self._validate_cache: dict[tuple[int, object, bool], ValidationResult] = {}
        self._brep_valid_cache: dict[tuple[int, object], bool] = {}
        self._self_inter_cache: dict[tuple[int, object], bool] = {}
        self._proto_bbox_cache: dict[int, BBox] = {}
        self._proto_mass_cache: dict[tuple[int, object], MassProperties] = {}
        self._proto_vol_cache: dict[
            tuple[int, object], tuple[float, Vec3, tuple[tuple[float, float, float], ...]]
        ] = {}
        self._local_face_bboxes_cache: dict[
            int, tuple[list, np.ndarray, np.ndarray] | None
        ] = {}
        self._prototype_meshes: dict[tuple[ShapeId, MeshOptions], Tessellation] = {}
        self._shape_face_ids: dict[ShapeId, list[int]] = {}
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
            self._descriptor_cache,
            self._proto_entity_cache,
            self._bbox_cache,
            self._fast_bbox_cache,
            self._mass_cache,
            self._surface_area_cache,
            self._meshed_options,
            self._mesh_sub_owners,
            self._mesh_root_subs,
            self._shape_sub_tids_cache,
            self._validate_cache,
            self._brep_valid_cache,
            self._self_inter_cache,
            self._proto_bbox_cache,
            self._proto_mass_cache,
            self._proto_vol_cache,
            self._local_face_bboxes_cache,
            self._prototype_meshes,
            self._shape_face_ids,
        ):
            arena.clear()
        self._reverse.Clear()
        self._tshape_map.Clear()
        self._history = None
        self._pending_transform_history = None
        self._fallbacks.clear()

    def _tshape_index(self, shape) -> int:
        return self._tshape_map.Add(shape.Located(TopLoc_Location()))

    def _shape_mesh_sub_tids(self, raw_shape) -> frozenset[int]:
        tidx = self._tshape_index(raw_shape)
        cached = self._shape_sub_tids_cache.get(tidx)
        if cached is not None:
            return cached
        subs: set[int] = set()
        for typ in (TopAbs_FACE, TopAbs_EDGE):
            smap = ShapeMap()
            TopExp.MapShapes_s(raw_shape, typ, smap)
            for i in range(1, smap.Extent() + 1):
                subs.add(self._tshape_index(smap.FindKey(i)))
        result = frozenset(subs)
        self._shape_sub_tids_cache[tidx] = result
        return result

    def _invalidate_mesh_roots_sharing(self, sub_tids: frozenset[int]) -> None:
        affected: set[int] = set()
        owners = self._mesh_sub_owners
        for st in sub_tids:
            roots = owners.get(st)
            if roots:
                affected.update(roots)
        for root_tidx in affected:
            self._meshed_options.pop(root_tidx, None)
            prev_subs = self._mesh_root_subs.pop(root_tidx, None)
            if prev_subs:
                for st in prev_subs:
                    s_owners = owners.get(st)
                    if s_owners is not None:
                        s_owners.discard(root_tidx)
                        if not s_owners:
                            owners.pop(st, None)

    def _publish_mesh_state(
        self, root_tidx: int, sub_tids: frozenset[int], opts: MeshOptions
    ) -> None:
        prev_subs = self._mesh_root_subs.get(root_tidx)
        if prev_subs is not None and prev_subs != sub_tids:
            for st in prev_subs:
                s_owners = self._mesh_sub_owners.get(st)
                if s_owners is not None:
                    s_owners.discard(root_tidx)
                    if not s_owners:
                        self._mesh_sub_owners.pop(st, None)
        self._meshed_options[root_tidx] = opts
        self._mesh_root_subs[root_tidx] = sub_tids
        for st in sub_tids:
            self._mesh_sub_owners[st].add(root_tidx)

    def _rigid_placement_matrix(
        self, proto_id: ShapeId, placed_id: ShapeId
    ) -> Mat4 | None:
        """Return canonical OCCT Mat4 from proto to placed iff unit-scale proper rigid."""
        proto = self._shapes.get(proto_id)
        placed = self._shapes.get(placed_id)
        if proto is None or placed is None:
            return None
        if (
            self._tshape_index(proto) != self._tshape_index(placed)
            or proto.Orientation() != placed.Orientation()
        ):
            return None
        rel = placed.Location().Multiplied(proto.Location().Inverted())
        if rel.IsIdentity():
            return (
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            )
        tr = rel.Transformation()
        if not _is_unit_proper_rigid(tr):
            return None
        return (
            float(tr.Value(1, 1)),
            float(tr.Value(1, 2)),
            float(tr.Value(1, 3)),
            float(tr.Value(1, 4)),
            float(tr.Value(2, 1)),
            float(tr.Value(2, 2)),
            float(tr.Value(2, 3)),
            float(tr.Value(2, 4)),
            float(tr.Value(3, 1)),
            float(tr.Value(3, 2)),
            float(tr.Value(3, 3)),
            float(tr.Value(3, 4)),
            0.0,
            0.0,
            0.0,
            1.0,
        )

    def _prototype_jobs(self, job, count):
        return map_jobs(job, range(count), enabled=self._parallel_jobs and count > 1)

    def _pack_prototype(self, shape, allow_multi, options):
        from io import BytesIO

        from OCP.BinTools import BinTools

        data = BytesIO()
        BinTools.Write_s(self._shapes[shape], data)
        snapshot = Prototype(data.getvalue(), allow_multi, options)
        if options is None:
            return snapshot

        # Validate and mesh the same binary representation the assembly will
        # receive. Never substitute a check on the pre-transfer shape.
        raw = snapshot.read()
        sid = self._store(raw)
        snapshot.check = self.validate(sid, allow_multi_solid=allow_multi)
        key = self._tshape_index(raw), raw.Orientation()
        snapshot.volume = self._proto_vol_cache.get(key)
        if snapshot.check.valid:
            for kind in ("face", "edge"):
                snapshot.properties[kind] = [
                    self._proto_entity_props(item, kind) for item in self._items(sid, kind)
                ]
            snapshot.mesh = self._tessellate_geometry(sid, options=options, double_coords=True)
        return snapshot

    def _restore_prototype(self, snapshot):
        raw = snapshot.read()
        sid = self._store(raw)
        # BinTools preserves subshape order. Rebind every cached value to
        # this arena's handles, never to the producing process's integer IDs.
        for kind, props in snapshot.properties.items():
            for item, values in zip(self._items(sid, kind), props, strict=True):
                self._proto_entity_cache[
                    kind, self._tshape_index(item), item.Orientation()
                ] = values
        loc = raw.Location()
        if snapshot.check is not None and (
            loc.IsIdentity() or _is_unit_proper_rigid(loc.Transformation())
        ):
            key = self._tshape_index(raw), raw.Orientation()
            self._validate_cache[(*key, snapshot.allow_multi)] = snapshot.check
            if snapshot.check.valid:
                self._self_inter_cache[key] = False
            if snapshot.volume is not None:
                self._proto_vol_cache[key] = snapshot.volume
            if snapshot.mesh is not None:
                self._prototype_meshes[sid, snapshot.options] = snapshot.mesh
        return sid

    def _solid_face_ids(self, shape: ShapeId, solid: ShapeId) -> list[int]:
        return self._face_ids(solid)

    def _face_ids(self, shape: ShapeId) -> list[int]:
        cached = self._shape_face_ids.get(shape)
        if cached is not None:
            return cached
        ids = [
            self._register(self._faces, face)
            for face in _subshapes(self._shapes[shape], "face")
        ]
        self._shape_face_ids[shape] = ids
        return ids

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
        self._pending_transform_history = None
        return handle

    @staticmethod
    def _build_transform_history(
        base_fids: list[int], moved_fids: list[int]
    ) -> dict[FaceId, tuple[FaceId, ...]]:
        return {mf: (bf,) for bf, mf in zip(base_fids, moved_fids, strict=True)}

    def last_face_history(self) -> Mapping[FaceId, tuple[FaceId, ...]] | None:
        if self._pending_transform_history is not None:
            base_fids, moved_fids = self._pending_transform_history
            self._history = self._build_transform_history(base_fids, moved_fids)
            self._pending_transform_history = None
        return self._history.copy() if self._history is not None else None

    def _take_lazy_history(self):
        if self._pending_transform_history is not None:
            base_fids, moved_fids = self._pending_transform_history
            return lambda b=base_fids, m=moved_fids: self._build_transform_history(b, m)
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

        def record_list(items, source):
            for item in _iter_shape_list(items):
                record(item, source)

        for shape in sources:
            face_sources: dict[int, int] = {}
            for face in _subshapes(shape, "face"):
                source = self._register(self._faces, face)
                face_sources[self._reverse.FindIndex(face)] = source
                record(face, source)
                record_list(builder.Modified(face), source)
                record_list(builder.Generated(face), source)
            if boundary_history:
                # Blends originate on edges and corner patches on vertices.
                # Query each unique boundary entity once and attribute to all incident faces.
                for topo_kind in (TopAbs_EDGE, TopAbs_VERTEX):
                    ancestors = EdgeFaceMap()
                    TopExp.MapShapesAndUniqueAncestors_s(
                        shape, topo_kind, TopAbs_FACE, ancestors
                    )
                    for i in range(1, ancestors.Extent() + 1):
                        generated = builder.Generated(ancestors.FindKey(i))
                        if generated.IsEmpty():
                            continue
                        src_ids = []
                        for inc_face in _iter_shape_list(ancestors.FindFromIndex(i)):
                            sid = face_sources.get(self._reverse.FindIndex(inc_face))
                            if sid is not None:
                                src_ids.append(sid)
                        if not src_ids:
                            continue
                        for item in _iter_shape_list(generated):
                            for sid in src_ids:
                                record(item, sid)
        handle = self._store(
            result, {k: tuple(sorted(v)) for k, v in output.items() if v}
        )
        self._shape_face_ids[handle] = list(output.keys())
        return handle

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
        from . import _occt_curves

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
        from . import _occt_surfaces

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
        from . import _occt_surfaces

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
        from . import _occt_surfaces

        return _occt_surfaces.make_bezier_surface(self, poles, weights=weights)

    @_operation()
    def make_coons_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        style: CoonsStyle = "coons",
    ) -> ShapeId:
        from . import _occt_surfaces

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
        from . import _occt_surfaces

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
        from . import _occt_surfaces

        return _occt_surfaces.make_ruled_surface(self, wire_a, wire_b)

    @_operation()
    def make_extruded_surface(
        self, wire: WireId, direction: Vec3, distance: float
    ) -> ShapeId:
        from . import _occt_surfaces

        return _occt_surfaces.make_extruded_surface(self, wire, direction, distance)

    @_operation()
    def make_revolved_surface(
        self, wire: WireId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId:
        from . import _occt_surfaces

        return _occt_surfaces.make_revolved_surface(
            self, wire, axis_origin, axis_dir, angle_rad
        )

    @_operation()
    def make_planar_surface(
        self, outer: WireId, holes: Sequence[WireId] = ()
    ) -> ShapeId:
        from . import _occt_surfaces

        return _occt_surfaces.make_planar_surface(self, outer, holes)

    @_operation()
    def sew_shapes(
        self,
        shapes: Sequence[ShapeId],
        *,
        tolerance: float = 1e-4,
        make_solid: bool = True,
    ) -> ShapeId:
        from . import _occt_surfaces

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
        from . import _occt_curves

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
        from . import _occt_curves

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
        from . import _occt_curves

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
        from . import _occt_curves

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
        tr = _transform(matrix)
        if not _is_unit_proper_rigid(tr):
            # Tolerated near-rigid / scaled inputs use the full B-Rep copy path so
            # downstream geometry, mass, and descriptors match direct OCCT exactly.
            return self._feature(BRepBuilderAPI_Transform(base, tr, True), [base])
        base_loc = base.Location()
        if base_loc.IsIdentity():
            moved = base.Moved(TopLoc_Location(tr))
        else:
            combined = tr.Multiplied(base_loc.Transformation())
            if not _is_unit_proper_rigid(combined):
                return self._feature(BRepBuilderAPI_Transform(base, tr, True), [base])
            moved = base.Located(TopLoc_Location(combined))
        # Register moved faces in original traversal order BEFORE registering the
        # result shape so FaceId and ShapeId allocation matches _feature() exactly.
        moved_fids = [
            self._register(self._faces, face) for face in _subshapes(moved, "face")
        ]
        base_fids = self._face_ids(shape)
        handle = self._register(self._shapes, moved)
        self._shape_face_ids[handle] = moved_fids
        self._history = None
        self._pending_transform_history = (base_fids, moved_fids)
        return handle

    @_operation()
    def mirror(self, shape: ShapeId, plane: Plane) -> ShapeId:
        base = self._shapes[shape]
        tr = gp_Trsf()
        tr.SetMirror(_frame(plane).Ax2())
        return self._feature(BRepBuilderAPI_Transform(base, tr, True), [base])

    def _proto_entity_props(self, item, kind: str):
        key = (kind, self._tshape_index(item), item.Orientation())
        cached = self._proto_entity_cache.get(key)
        if cached is not None:
            return cached
        unloc = (
            item
            if item.Location().IsIdentity()
            else _TYPES[kind][1](item.Located(TopLoc_Location()))
        )
        axis = radius = None
        proto_bbox: BBox | None = None
        extra: object = None
        if kind == "edge":
            curve = BRepAdaptor_Curve(unloc)
            geom = curve.GetType().name.removeprefix("GeomAbs_").lower()
            if geom == "line":
                axis = curve.Line().Direction().Coord()
                u0 = float(curve.FirstParameter())
                u1 = float(curve.LastParameter())
                if math.isfinite(u0) and math.isfinite(u1) and u1 >= u0:
                    p1 = curve.Value(u0).Coord()
                    p2 = curve.Value(u1).Coord()
                    center = (
                        0.5 * (p1[0] + p2[0]),
                        0.5 * (p1[1] + p2[1]),
                        0.5 * (p1[2] + p2[2]),
                    )
                    measure = math.dist(p1, p2)
                    proto_bbox = BBox(
                        (min(p1[0], p2[0]), min(p1[1], p2[1]), min(p1[2], p2[2])),
                        (max(p1[0], p2[0]), max(p1[1], p2[1]), max(p1[2], p2[2])),
                    )
                    extra = (p1, p2)
                else:
                    props = _props(unloc, kind)
                    center = props.CentreOfMass().Coord()
                    measure = props.Mass()
                    proto_bbox = _bbox(unloc)
            else:
                if geom == "circle":
                    cprops = _circle_edge_props(unloc)
                    if cprops is not None:
                        center, measure, axis, radius, proto_bbox, extra = cprops
                    else:
                        circ = curve.Circle()
                        axis = circ.Axis().Direction().Coord()
                        radius = circ.Radius()
                        props = _props(unloc, kind)
                        center = props.CentreOfMass().Coord()
                        measure = props.Mass()
                        proto_bbox = _bbox(unloc)
                else:
                    if geom == "ellipse":
                        axis = curve.Ellipse().Axis().Direction().Coord()
                    else:
                        geom = "bspline"
                    props = _props(unloc, kind)
                    center = props.CentreOfMass().Coord()
                    measure = props.Mass()
                    proto_bbox = _bbox(unloc)
        else:
            surface = BRepAdaptor_Surface(unloc)
            geom = surface.GetType().name.removeprefix("GeomAbs_").lower()
            if geom == "plane":
                props = _props(unloc, kind)
                center = props.CentreOfMass().Coord()
                measure = props.Mass()
                axes = surface.Plane().Position()
                normal = axes.Direction()
                if axes.Direct() == (unloc.Orientation() == TopAbs_REVERSED):
                    normal.Reverse()
                axis = normal.Coord()
                proto_bbox, extra = _plane_face_exact_bbox(unloc)
            elif geom == "cylinder":
                cyl = surface.Cylinder()
                axis = cyl.Position().Direction().Coord()
                radius = cyl.Radius()
                cyl_props = _cylinder_rect_props(unloc, cyl)
                if cyl_props is not None:
                    center, measure, proto_bbox, extra = cyl_props
                else:
                    props = _props(unloc, kind)
                    center = props.CentreOfMass().Coord()
                    measure = props.Mass()
                    proto_bbox = _bbox(unloc)
            elif geom in ("cone", "sphere", "torus"):
                props = _props(unloc, kind)
                center = props.CentreOfMass().Coord()
                measure = props.Mass()
                analytic = getattr(surface, geom.capitalize())()
                axis = analytic.Position().Direction().Coord()
                if geom == "cone":
                    radius = analytic.RefRadius()
                    proto_bbox = _bbox(unloc)
                elif geom == "torus":
                    radius = analytic.MajorRadius()
                    proto_bbox = _torus_face_exact_bbox(unloc, analytic)
                else:
                    radius = analytic.Radius()
                    proto_bbox = _sphere_face_exact_bbox(unloc, analytic)
            else:
                geom = "nurbs"
                props = _props(unloc, kind)
                center = props.CentreOfMass().Coord()
                measure = props.Mass()
                proto_bbox = _bbox(unloc)
        result = (geom, center, measure, axis, radius, proto_bbox, extra)
        self._proto_entity_cache[key] = result
        return result

    def _descriptor(
        self, item, kind, *, _shape_loc=None, _shape_meshed=None, _handle=None
    ):
        if _handle is not None:
            handle = _handle
        else:
            arena = {
                "face": self._faces,
                "edge": self._edges,
                "solid": self._shapes,
                "vertex": self._vertices,
            }[kind]
            handle = self._register(arena, item)
        cache_key = (kind, handle)
        cached = self._descriptor_cache.get(cache_key)
        if cached is not None:
            return cached

        axis = radius = None
        geom = "solid"
        bbox: BBox | None = None
        if kind == "vertex":
            geom = "point"
            center = BRep_Tool.Pnt_s(item).Coord()
            measure = 0.0
            bbox = BBox(center, center)
        elif kind in ("face", "edge"):
            (
                is_id, can_reuse,
                r00, r01, r02, r10, r11, r12, r20, r21, r22,
                t0, t1, t2, is_aa,
            ) = (
                _shape_loc
                if _shape_loc is not None
                else _loc_scalar_info(item.Location())
            )
            if can_reuse:
                geom, center0, measure, axis0, radius, proto_bbox, extra = (
                    self._proto_entity_props(item, kind)
                )
                if is_id:
                    center = center0
                    axis = axis0
                    if proto_bbox is not None:
                        bbox = proto_bbox
                else:
                    c0, c1, c2 = center0
                    center = (
                        r00 * c0 + r01 * c1 + r02 * c2 + t0,
                        r10 * c0 + r11 * c1 + r12 * c2 + t1,
                        r20 * c0 + r21 * c1 + r22 * c2 + t2,
                    )
                    if axis0 is not None:
                        a0, a1, a2 = axis0
                        axis = (
                            r00 * a0 + r01 * a1 + r02 * a2,
                            r10 * a0 + r11 * a1 + r12 * a2,
                            r20 * a0 + r21 * a1 + r22 * a2,
                        )
                    if proto_bbox is not None and is_aa:
                        bbox = _transform_exact_bbox_scalar(
                            proto_bbox,
                            r00, r01, r02, r10, r11, r12, r20, r21, r22,
                            t0, t1, t2,
                        )
                    elif geom == "line" and extra is not None:
                        p1, p2 = extra
                        q1x = r00 * p1[0] + r01 * p1[1] + r02 * p1[2] + t0
                        q1y = r10 * p1[0] + r11 * p1[1] + r12 * p1[2] + t1
                        q1z = r20 * p1[0] + r21 * p1[1] + r22 * p1[2] + t2
                        q2x = r00 * p2[0] + r01 * p2[1] + r02 * p2[2] + t0
                        q2y = r10 * p2[0] + r11 * p2[1] + r12 * p2[2] + t1
                        q2z = r20 * p2[0] + r21 * p2[1] + r22 * p2[2] + t2
                        bbox = BBox(
                            (min(q1x, q2x), min(q1y, q2y), min(q1z, q2z)),
                            (max(q1x, q2x), max(q1y, q2y), max(q1z, q2z)),
                        )
                    elif geom == "plane" and extra is not None:
                        pts_local, circs_local = extra
                        min_x = min_y = min_z = math.inf
                        max_x = max_y = max_z = -math.inf
                        for px, py, pz in pts_local:
                            qx = r00 * px + r01 * py + r02 * pz + t0
                            qy = r10 * px + r11 * py + r12 * pz + t1
                            qz = r20 * px + r21 * py + r22 * pz + t2
                            min_x = min(min_x, qx)
                            max_x = max(max_x, qx)
                            min_y = min(min_y, qy)
                            max_y = max(max_y, qy)
                            min_z = min(min_z, qz)
                            max_z = max(max_z, qz)
                        for (
                            cx0, cy0, cz0,
                            ux0, uy0, uz0,
                            vx0, vy0, vz0,
                            r0, u0, u1,
                            dx0, dy0, dz0,
                        ) in circs_local:
                            cx = r00 * cx0 + r01 * cy0 + r02 * cz0 + t0
                            cy = r10 * cx0 + r11 * cy0 + r12 * cz0 + t1
                            cz = r20 * cx0 + r21 * cy0 + r22 * cz0 + t2
                            ux = r00 * ux0 + r01 * uy0 + r02 * uz0
                            uy = r10 * ux0 + r11 * uy0 + r12 * uz0
                            uz = r20 * ux0 + r21 * uy0 + r22 * uz0
                            vx = r00 * vx0 + r01 * vy0 + r02 * vz0
                            vy = r10 * vx0 + r11 * vy0 + r12 * vz0
                            vz = r20 * vx0 + r21 * vy0 + r22 * vz0
                            dx = r00 * dx0 + r01 * dy0 + r02 * dz0
                            dy = r10 * dx0 + r11 * dy0 + r12 * dz0
                            dz = r20 * dx0 + r21 * dy0 + r22 * dz0
                            cbb = _circle_arc_bbox_from_frame(
                                cx, cy, cz, ux, uy, uz, vx, vy, vz,
                                dx, dy, dz, r0, u0, u1,
                            )
                            min_x = min(min_x, cbb.min_pt[0])
                            max_x = max(max_x, cbb.max_pt[0])
                            min_y = min(min_y, cbb.min_pt[1])
                            max_y = max(max_y, cbb.max_pt[1])
                            min_z = min(min_z, cbb.min_pt[2])
                            max_z = max(max_z, cbb.max_pt[2])
                        bbox = BBox((min_x, min_y, min_z), (max_x, max_y, max_z))
                    elif geom == "circle" and extra is not None and axis is not None:
                        cx0, cy0, cz0, ux0, uy0, uz0, vx0, vy0, vz0, r0, u0, u1 = extra
                        cx = r00 * cx0 + r01 * cy0 + r02 * cz0 + t0
                        cy = r10 * cx0 + r11 * cy0 + r12 * cz0 + t1
                        cz = r20 * cx0 + r21 * cy0 + r22 * cz0 + t2
                        ux = r00 * ux0 + r01 * uy0 + r02 * uz0
                        uy = r10 * ux0 + r11 * uy0 + r12 * uz0
                        uz = r20 * ux0 + r21 * uy0 + r22 * uz0
                        vx = r00 * vx0 + r01 * vy0 + r02 * vz0
                        vy = r10 * vx0 + r11 * vy0 + r12 * vz0
                        vz = r20 * vx0 + r21 * vy0 + r22 * vz0
                        bbox = _circle_arc_bbox_from_frame(
                            cx, cy, cz, ux, uy, uz, vx, vy, vz,
                            axis[0], axis[1], axis[2], r0, u0, u1,
                        )
                    elif geom == "cylinder" and extra is not None and axis is not None:
                        (
                            ox0, oy0, oz0,
                            ux0, uy0, uz0,
                            vx0, vy0, vz0,
                            r0, u0, u1, v0, v1,
                        ) = extra
                        ox = r00 * ox0 + r01 * oy0 + r02 * oz0 + t0
                        oy = r10 * ox0 + r11 * oy0 + r12 * oz0 + t1
                        oz = r20 * ox0 + r21 * oy0 + r22 * oz0 + t2
                        ux = r00 * ux0 + r01 * uy0 + r02 * uz0
                        uy = r10 * ux0 + r11 * uy0 + r12 * uz0
                        uz = r20 * ux0 + r21 * uy0 + r22 * uz0
                        vx = r00 * vx0 + r01 * vy0 + r02 * vz0
                        vy = r10 * vx0 + r11 * vy0 + r12 * vz0
                        vz = r20 * vx0 + r21 * vy0 + r22 * vz0
                        dx, dy, dz = axis
                        arc_bb = _circle_arc_bbox_from_frame(
                            ox, oy, oz, ux, uy, uz, vx, vy, vz,
                            dx, dy, dz, r0, u0, u1,
                        )
                        dvx0, dvx1 = v0 * dx, v1 * dx
                        dvy0, dvy1 = v0 * dy, v1 * dy
                        dvz0, dvz1 = v0 * dz, v1 * dz
                        bbox = BBox(
                            (
                                arc_bb.min_pt[0] + min(dvx0, dvx1),
                                arc_bb.min_pt[1] + min(dvy0, dvy1),
                                arc_bb.min_pt[2] + min(dvz0, dvz1),
                            ),
                            (
                                arc_bb.max_pt[0] + max(dvx0, dvx1),
                                arc_bb.max_pt[1] + max(dvy0, dvy1),
                                arc_bb.max_pt[2] + max(dvz0, dvz1),
                            ),
                        )
                if bbox is None:
                    if kind == "edge":
                        bbox = _edge_exact_geom_bbox(item)
                    else:
                        bbox = _face_exact_geom_bbox(item)
            else:
                props = _props(item, kind)
                center = props.CentreOfMass().Coord()
                measure = props.Mass()
                if kind == "face":
                    surface = BRepAdaptor_Surface(item)
                    geom = surface.GetType().name.removeprefix("GeomAbs_").lower()
                    if geom == "plane":
                        axis = _normal(item).Coord()
                        bbox = _plane_face_exact_bbox(item)[0]
                    elif geom in ("cylinder", "cone", "sphere", "torus"):
                        analytic = getattr(surface, geom.capitalize())()
                        axis = analytic.Position().Direction().Coord()
                        if geom == "cone":
                            radius = analytic.RefRadius()
                            bbox = _bbox(item)
                        elif geom == "torus":
                            radius = analytic.MajorRadius()
                            bbox = _torus_face_exact_bbox(item, analytic)
                        elif geom == "sphere":
                            radius = analytic.Radius()
                            bbox = _sphere_face_exact_bbox(item, analytic)
                        else:
                            radius = analytic.Radius()
                            bbox = _bbox(item)
                    else:
                        geom = "nurbs"
                        bbox = _bbox(item)
                else:
                    curve = BRepAdaptor_Curve(item)
                    geom = curve.GetType().name.removeprefix("GeomAbs_").lower()
                    if geom == "line":
                        axis = curve.Line().Direction().Coord()
                        bbox = _edge_exact_geom_bbox(item)
                    elif geom == "circle":
                        circ = curve.Circle()
                        axis = circ.Axis().Direction().Coord()
                        radius = circ.Radius()
                        bbox = _edge_exact_geom_bbox(item)
                    elif geom == "ellipse":
                        axis = curve.Ellipse().Axis().Direction().Coord()
                        bbox = _bbox(item)
                    else:
                        geom = "bspline"
                        bbox = _bbox(item)
        else:
            props = _props(item, kind)
            center = props.CentreOfMass().Coord()
            measure = props.Mass()
            bbox = _bbox(item)

        sig = compute_entity_signature(kind, geom, center, measure, axis, radius)
        desc = EntityDescriptor(
            handle, kind, geom, bbox, center, measure, axis, radius, sig
        )
        self._descriptor_cache[cache_key] = desc
        return desc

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
        raw = self._shapes[shape]
        tidx = self._tshape_index(raw)
        shape_meshed = tidx in self._meshed_options
        if kind in ("face", "edge"):
            root_loc = raw.Location()
            shape_loc = _loc_scalar_info(root_loc)
            last_loc = root_loc
            last_info = shape_loc
            desc = self._descriptor
            result = []
            cached_fids = self._shape_face_ids.get(shape) if kind == "face" else None
            if cached_fids is not None:
                faces_arena = self._faces
                for fid in cached_fids:
                    item = faces_arena[fid]
                    iloc = item.Location()
                    if iloc.IsEqual(root_loc):
                        info = shape_loc
                    elif iloc.IsEqual(last_loc):
                        info = last_info
                    else:
                        last_loc = iloc
                        last_info = _loc_scalar_info(iloc)
                        info = last_info
                    result.append(
                        desc(
                            item,
                            "face",
                            _shape_loc=info,
                            _shape_meshed=shape_meshed,
                            _handle=fid,
                        )
                    )
            else:
                items = self._items(shape, kind)
                for item in items:
                    iloc = item.Location()
                    if iloc.IsEqual(root_loc):
                        info = shape_loc
                    elif iloc.IsEqual(last_loc):
                        info = last_info
                    else:
                        last_loc = iloc
                        last_info = _loc_scalar_info(iloc)
                        info = last_info
                    result.append(
                        desc(
                            item,
                            kind,
                            _shape_loc=info,
                            _shape_meshed=shape_meshed,
                        )
                    )
                if kind == "face":
                    self._shape_face_ids[shape] = [d.id for d in result]
        else:
            items = self._items(shape, kind)
            result = [self._descriptor(item, kind) for item in items]
        if kind == "face" and result:
            root_loc = raw.Location()
            if root_loc.IsIdentity() or _is_unit_proper_rigid(root_loc.Transformation()):
                self._surface_area_cache.setdefault(
                    tidx, math.fsum(f.area_or_length for f in result)
                )
        return result

    def _precheck_self_intersections(self, shape_ids: Sequence[ShapeId]) -> None:
        """Batch self-intersection checks across unique valid prototypes in one parallel C++ pass."""
        from OCP.gp import gp_Vec

        candidates: list[tuple[tuple[int, object], object]] = []
        seen: set[tuple[int, object]] = set()
        for sid in shape_ids:
            base = self._shapes[sid]
            loc = base.Location()
            if not loc.IsIdentity() and not _is_unit_proper_rigid(loc.Transformation()):
                continue
            okey = (self._tshape_index(base), base.Orientation())
            if okey in seen or okey in self._self_inter_cache:
                continue
            seen.add(okey)
            work = base.Located(TopLoc_Location()) if not loc.IsIdentity() else base
            if not _subshapes(work, "solid"):
                continue
            brep_valid = self._brep_valid_cache.get(okey)
            if brep_valid is None:
                brep_valid = BRepCheck_Analyzer(work, True, True).IsValid()
                self._brep_valid_cache[okey] = brep_valid
            if brep_valid:
                candidates.append((okey, work))

        if len(candidates) < 2:
            return

        builder = BRep_Builder()
        comp = TopoDS_Compound()
        builder.MakeCompound(comp)
        x_cursor = 0.0
        for _okey, work in candidates:
            bb = _fast_bbox(work)
            tr = gp_Trsf()
            tr.SetTranslation(
                gp_Vec(x_cursor - bb.min_pt[0], -bb.min_pt[1], -bb.min_pt[2])
            )
            builder.Add(comp, work.Moved(TopLoc_Location(tr)))
            x_cursor += (bb.max_pt[0] - bb.min_pt[0]) + 1000.0

        analyzer = BOPAlgo_ArgumentAnalyzer()
        analyzer.SetShape1(comp)
        analyzer.SetRunParallel(True)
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
        if not analyzer.HasErrors() and not analyzer.HasFaulty():
            for okey, _work in candidates:
                self._self_inter_cache[okey] = False

    @_operation()
    def validate(
        self, shape: ShapeId, allow_multi_solid: bool = False
    ) -> ValidationResult:
        base = self._shapes[shape]
        # Unit-scale proper rigid locations (Moved) are exact Euclidean isometries,
        # so topology, closedness, volume sign, and self-intersection depend only
        # on the underlying TShape and orientation.
        loc = base.Location()
        can_cache = loc.IsIdentity() or _is_unit_proper_rigid(loc.Transformation())
        tidx = self._tshape_index(base)
        okey = (tidx, base.Orientation())
        cache_key = (
            tidx,
            base.Orientation(),
            bool(allow_multi_solid),
        )
        if can_cache:
            cached = self._validate_cache.get(cache_key)
            if cached is not None:
                return cached
        work = base.Located(TopLoc_Location()) if can_cache and not loc.IsIdentity() else base

        issues = []
        solids = _subshapes(work, "solid")
        shells = _subshapes(work, "shell")
        brep_valid = self._brep_valid_cache.get(okey) if can_cache else None
        if brep_valid is None:
            brep_valid = BRepCheck_Analyzer(work, True, True).IsValid()
            if can_cache:
                self._brep_valid_cache[okey] = brep_valid
        if not brep_valid:
            issues.append("BRepCheck found invalid topology or geometry")
        if not solids:
            issues.append("No solids")
        elif not allow_multi_solid and len(solids) != 1:
            issues.append(f"Expected 1 connected solid, found {len(solids)}")
        for solid in solids:
            vol_props = _props(solid, "solid")
            mass = vol_props.Mass()
            if not mass > 0:
                issues.append("Inverted or zero-volume solid")
            elif len(solids) == 1 and can_cache and okey not in self._proto_vol_cache:
                tensor = vol_props.MatrixOfInertia()
                inertia = tuple(
                    tuple(tensor.Value(i, j) for j in range(1, 4))
                    for i in range(1, 4)
                )
                self._proto_vol_cache[okey] = (
                    mass,
                    vol_props.CentreOfMass().Coord(),
                    inertia,
                )

        closed = bool(shells)
        if not shells:
            issues.append("Missing shell")
        has_loose_faces = TopExp_Explorer(work, TopAbs_FACE, TopAbs_SHELL).More()
        if has_loose_faces:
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

        if len(shells) != 1 or has_loose_faces:
            global_ef = EdgeFaceMap()
            TopExp.MapShapesAndAncestors_s(work, TopAbs_EDGE, TopAbs_FACE, global_ef)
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

        vertex_issue = False
        if len(shells) > 1:
            global_vs = EdgeFaceMap()
            TopExp.MapShapesAndUniqueAncestors_s(
                work, TopAbs_VERTEX, TopAbs_SHELL, global_vs
            )
            for i in range(1, global_vs.Extent() + 1):
                shell_count = global_vs.FindFromIndex(i).Size()
                if shell_count > 1:
                    issues.append(
                        f"Non-manifold vertex shared by {shell_count} shells"
                    )
                    closed = False
                    vertex_issue = True
                    break

        if not vertex_issue and _has_disconnected_vertex_fan(work):
            issues.append("Non-manifold vertex with disconnected face fan")
            closed = False

        analyzer_errored = False
        if brep_valid and solids:
            has_self_inter = self._self_inter_cache.get(okey) if can_cache else None
            if has_self_inter is None:
                analyzer = BOPAlgo_ArgumentAnalyzer()
                analyzer.SetShape1(work)
                analyzer.SetRunParallel(True)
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
                if analyzer.HasErrors():
                    retry = BOPAlgo_ArgumentAnalyzer()
                    retry.SetShape1(work)
                    retry.SetRunParallel(False)
                    retry.SelfInterMode = True
                    retry.ArgumentTypeMode = False
                    retry.SmallEdgeMode = False
                    retry.RebuildFaceMode = False
                    retry.TangentMode = False
                    retry.MergeVertexMode = False
                    retry.MergeEdgeMode = False
                    retry.ContinuityMode = False
                    retry.CurveOnSurfaceMode = False
                    retry.StopOnFirstFaulty = False
                    retry.Perform()
                    analyzer = retry
                if analyzer.HasErrors():
                    analyzer_errored = True
                    issues.append("Self-intersection check failed (analyzer error)")
                else:
                    has_self_inter = bool(analyzer.HasFaulty())
                    if can_cache:
                        self._self_inter_cache[okey] = has_self_inter
            if has_self_inter:
                issues.append("Self-intersecting geometry detected")

        result = ValidationResult(not issues, closed, len(solids), tuple(issues))
        if can_cache and not analyzer_errored:
            self._validate_cache[cache_key] = result
        return result

    @_operation()
    def bounding_box(self, shape: ShapeId) -> BBox:
        cached = self._bbox_cache.get(shape)
        if cached is not None:
            return cached
        raw = self._shapes[shape]
        loc = raw.Location()
        tidx = self._tshape_index(raw)
        if not loc.IsIdentity():
            tr = loc.Transformation()
            if _is_unit_proper_rigid(tr):
                rot, trans = _trsf_rt(tr)
                if _is_axis_aligned_rotation(rot):
                    proto_box = self._proto_bbox_cache.get(tidx)
                    if proto_box is None:
                        proto_box = self._exact_shape_bbox(raw.Located(TopLoc_Location()))
                        self._proto_bbox_cache[tidx] = proto_box
                    result = _transform_exact_bbox(proto_box, rot, trans)
                    self._bbox_cache[shape] = result
                    return result
        # If every face already has an exact geometry-only descriptor cached and
        # the shape has no free edges/vertices outside faces, their union is exact.
        cached_fids = self._shape_face_ids.get(shape)
        if (
            cached_fids
            and not TopExp_Explorer(raw, TopAbs_EDGE, TopAbs_FACE).More()
            and not TopExp_Explorer(raw, TopAbs_VERTEX, TopAbs_EDGE).More()
        ):
            desc_cache = self._descriptor_cache
            min_x = min_y = min_z = math.inf
            max_x = max_y = max_z = -math.inf
            all_cached = True
            for fid in cached_fids:
                desc = desc_cache.get(("face", fid))
                if desc is None:
                    all_cached = False
                    break
                bb = desc.bbox
                min_x = min(min_x, bb.min_pt[0])
                min_y = min(min_y, bb.min_pt[1])
                min_z = min(min_z, bb.min_pt[2])
                max_x = max(max_x, bb.max_pt[0])
                max_y = max(max_y, bb.max_pt[1])
                max_z = max(max_z, bb.max_pt[2])
            if all_cached:
                result = BBox((min_x, min_y, min_z), (max_x, max_y, max_z))
                self._bbox_cache[shape] = result
                if loc.IsIdentity():
                    self._proto_bbox_cache.setdefault(tidx, result)
                return result
        result = self._exact_shape_bbox(raw)
        self._bbox_cache[shape] = result
        if loc.IsIdentity():
            self._proto_bbox_cache.setdefault(tidx, result)
        return result

    @staticmethod
    def _exact_shape_bbox(raw) -> BBox:
        """Exact geometry-only enclosing AABB (never relies on display triangulations)."""
        has_free_edges = TopExp_Explorer(raw, TopAbs_EDGE, TopAbs_FACE).More()
        has_free_verts = TopExp_Explorer(raw, TopAbs_VERTEX, TopAbs_EDGE).More()
        if has_free_edges or has_free_verts:
            return _bbox(raw)
        faces = _subshapes(raw, "face")
        if len(faces) >= 4:
            # Build a certified inner bound purely from exact B-Rep vertices.
            inner_box = Bnd_Box()
            for v in _subshapes(raw, "vertex"):
                inner_box.Add(BRep_Tool.Pnt_s(v))
            if not inner_box.IsVoid():
                lo_in = np.asarray(inner_box.CornerMin().Coord(), dtype=np.float64)
                hi_in = np.asarray(inner_box.CornerMax().Coord(), dtype=np.float64)
                f_bounds = _face_bboxes(faces)
                if f_bounds is not None:
                    fmin, fmax = f_bounds
                    eps = 1e-9
                    extremal = np.flatnonzero(
                        np.any(fmin < lo_in - eps, axis=1)
                        | np.any(fmax > hi_in + eps, axis=1)
                    )
                    if len(extremal) < len(faces):
                        min_x, min_y, min_z = float(lo_in[0]), float(lo_in[1]), float(lo_in[2])
                        max_x, max_y, max_z = float(hi_in[0]), float(hi_in[1]), float(hi_in[2])
                        for idx in extremal.tolist():
                            fbb = _face_exact_geom_bbox(faces[idx])
                            min_x = min(min_x, fbb.min_pt[0])
                            min_y = min(min_y, fbb.min_pt[1])
                            min_z = min(min_z, fbb.min_pt[2])
                            max_x = max(max_x, fbb.max_pt[0])
                            max_y = max(max_y, fbb.max_pt[1])
                            max_z = max(max_z, fbb.max_pt[2])
                        return BBox((min_x, min_y, min_z), (max_x, max_y, max_z))
        return _bbox(raw)

    def _fast_shape_bbox(self, shape: ShapeId) -> BBox:
        cached = self._bbox_cache.get(shape)
        if cached is not None:
            return cached
        cached_fast = self._fast_bbox_cache.get(shape)
        if cached_fast is not None:
            return cached_fast
        result = _fast_bbox(self._shapes[shape])
        self._fast_bbox_cache[shape] = result
        return result

    @_operation()
    def mass_properties(self, shape: ShapeId) -> MassProperties:
        cached = self._mass_cache.get(shape)
        if cached is not None:
            return cached
        base = self._shapes[shape]
        loc = base.Location()
        tidx = self._tshape_index(base)
        okey = (tidx, base.Orientation())
        if not loc.IsIdentity() and _is_unit_proper_rigid(loc.Transformation()):
            proto_mp = self._proto_mass_cache.get(okey)
            if proto_mp is None:
                vol_data = self._proto_vol_cache.get(okey)
                unloc = None
                if vol_data is not None:
                    vol_mass, com0, inertia = vol_data
                else:
                    unloc = base.Located(TopLoc_Location())
                    volume = _props(unloc, "solid")
                    tensor = volume.MatrixOfInertia()
                    inertia = tuple(
                        tuple(tensor.Value(i, j) for j in range(1, 4))
                        for i in range(1, 4)
                    )
                    vol_mass = volume.Mass()
                    com0 = volume.CentreOfMass().Coord()
                area = self._surface_area_cache.get(tidx)
                if area is None:
                    if unloc is None:
                        unloc = base.Located(TopLoc_Location())
                    area = _props(unloc, "face").Mass()
                    self._surface_area_cache[tidx] = area
                proto_mp = MassProperties(
                    vol_mass,
                    area,
                    com0,
                    inertia,
                )
                self._proto_mass_cache[okey] = proto_mp
            rot, trans = _trsf_rt(loc.Transformation())
            com = tuple((rot @ np.asarray(proto_mp.center_of_mass) + trans).tolist())
            iner = rot @ np.asarray(proto_mp.inertia_tensor) @ rot.T
            result = MassProperties(
                proto_mp.volume,
                proto_mp.surface_area,
                com,
                tuple(tuple(row) for row in iner.tolist()),
            )
            self._mass_cache[shape] = result
            return result

        vol_data = self._proto_vol_cache.get(okey) if loc.IsIdentity() else None
        if vol_data is not None:
            vol_mass, com0, inertia = vol_data
        else:
            volume = _props(base, "solid")
            tensor = volume.MatrixOfInertia()
            inertia = tuple(
                tuple(tensor.Value(i, j) for j in range(1, 4)) for i in range(1, 4)
            )
            vol_mass = volume.Mass()
            com0 = volume.CentreOfMass().Coord()
        if loc.IsIdentity():
            area = self._surface_area_cache.get(tidx)
            if area is None:
                area = _props(base, "face").Mass()
                self._surface_area_cache[tidx] = area
        else:
            area = _props(base, "face").Mass()
        result = MassProperties(
            vol_mass,
            area,
            com0,
            inertia,
        )
        self._mass_cache[shape] = result
        if loc.IsIdentity():
            self._proto_mass_cache.setdefault(okey, result)
        return result

    @_operation()
    def principal_inertia(self, shape: ShapeId) -> PrincipalInertia:
        from . import _occt_queries

        base = self._shapes[shape]
        loc = base.Location()
        if not loc.IsIdentity() and _is_unit_proper_rigid(loc.Transformation()):
            rot, _trans = _trsf_rt(loc.Transformation())
            unloc = base.Located(TopLoc_Location())
            self._shapes[shape] = unloc
            try:
                pi = _occt_queries.principal_inertia(self, shape)
            finally:
                self._shapes[shape] = base
            rot_axes = tuple(
                tuple(float(v) for v in (rot @ np.asarray(ax, dtype=np.float64)))
                for ax in pi.axes
            )
            return PrincipalInertia(pi.moments, rot_axes, pi.radii_of_gyration)
        return _occt_queries.principal_inertia(self, shape)

    @_operation()
    def classify_point(
        self, shape: ShapeId, point: Vec3, tol: float = 1e-6
    ) -> PointClassification:
        from . import _occt_queries

        return _occt_queries.classify_point(self, shape, point, tol=tol)

    @_operation()
    def classify_points(
        self, shape: ShapeId, points: Sequence[Vec3], tol: float = 1e-6
    ) -> list[PointClassification]:
        from . import _occt_queries

        return _occt_queries.classify_points(self, shape, points, tol=tol)

    @_operation()
    def closest_point(self, shape: ShapeId, point: Vec3) -> DistanceResult:
        from . import _occt_queries

        return _occt_queries.closest_point(self, shape, point)

    @_operation()
    def eval_face(
        self, shape: ShapeId, face: FaceId, u_norm: float = 0.5, v_norm: float = 0.5
    ) -> SurfaceEval:
        from . import _occt_queries

        return _occt_queries.eval_face(self, shape, face, u_norm=u_norm, v_norm=v_norm)

    @_operation()
    def cylindrical_bores(self, shape: ShapeId) -> list[dict]:
        from . import _occt_queries

        return _occt_queries.cylindrical_bores(self, shape)

    @_operation()
    def eval_edge(
        self, shape: ShapeId, edge: EdgeId, t_norm: float = 0.5
    ) -> CurveEval:
        from . import _occt_queries

        return _occt_queries.eval_edge(self, shape, edge, t_norm=t_norm)

    @_operation()
    def adjacent_faces(
        self, shape: ShapeId, face: FaceId
    ) -> list[EntityDescriptor]:
        from . import _occt_queries

        return _occt_queries.adjacent_faces(self, shape, face)

    @_operation()
    def face_edges(self, shape: ShapeId, face: FaceId) -> list[EntityDescriptor]:
        from . import _occt_queries

        return _occt_queries.face_edges(self, shape, face)

    @_operation()
    def edge_faces(self, shape: ShapeId, edge: EdgeId) -> list[EntityDescriptor]:
        from . import _occt_queries

        return _occt_queries.edge_faces(self, shape, edge)

    @_operation()
    def tangent_edges(
        self, shape: ShapeId, edge: EdgeId, angle_tol_rad: float = 1e-2
    ) -> list[EntityDescriptor]:
        from . import _occt_queries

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
                    query = BRepExtrema_DistShapeShape()
                    query.LoadS1(solid_a)
                    query.LoadS2(solid_b)
                    query.SetFlag(Extrema_ExtFlag_MIN)
                    query.SetAlgo(Extrema_ExtAlgo_Tree)
                    query.SetMultiThread(True)
                    query.Perform()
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
        query = BRepExtrema_DistShapeShape()
        query.LoadS1(shape_a)
        query.LoadS2(shape_b)
        query.SetFlag(Extrema_ExtFlag_MIN)
        query.SetAlgo(Extrema_ExtAlgo_Tree)
        query.SetMultiThread(True)
        query.Perform()
        _require(query.IsDone() and query.NbSolution(), "Distance query failed")
        return DistanceResult(
            query.Value(),
            query.PointOnShape1(1).Coord(),
            query.PointOnShape2(1).Coord(),
        )

    def _local_face_bboxes(
        self, shape
    ) -> tuple[list, np.ndarray, np.ndarray] | None:
        tidx = self._tshape_index(shape)
        if tidx not in self._local_face_bboxes_cache:
            unloc = shape.Located(TopLoc_Location())
            faces = _subshapes(unloc, "face")
            bounds = _face_bboxes(faces) if faces else None
            self._local_face_bboxes_cache[tidx] = (
                (faces, bounds[0], bounds[1]) if bounds is not None else None
            )
        return self._local_face_bboxes_cache[tidx]

    @staticmethod
    def _sample_point_on_solid(solid) -> gp_Pnt | None:
        vexp = TopExp_Explorer(solid, TopAbs_VERTEX)
        if vexp.More():
            return BRep_Tool.Pnt_s(TopoDS.Vertex(vexp.Current()))
        # A UV midpoint may lie outside a trimmed face.
        return None

    @classmethod
    def _check_solid_containment(
        cls, outer_solids, outer_boxes: list[tuple[np.ndarray, np.ndarray]], inner_solids
    ) -> Literal["in", "out", "unknown"]:
        """Classify a certified point of each inner solid against each outer solid.

        Only skips an outer solid when the certified inner point itself lies
        strictly outside the outer solid's certified enclosing AABB (never
        compares two loose outer boxes against each other).
        """
        for inner in inner_solids:
            pt = cls._sample_point_on_solid(inner)
            if pt is None:
                return "unknown"
            px, py, pz = pt.Coord()
            for outer, (omin, omax) in zip(outer_solids, outer_boxes, strict=True):
                if (
                    px < omin[0] - 1e-6
                    or px > omax[0] + 1e-6
                    or py < omin[1] - 1e-6
                    or py > omax[1] + 1e-6
                    or pz < omin[2] - 1e-6
                    or pz > omax[2] + 1e-6
                ):
                    continue
                clf = BRepClass3d_SolidClassifier(outer)
                clf.Perform(pt, 1e-7)
                st = clf.State()
                if st in (TopAbs_IN, TopAbs_ON):
                    return "in"
                if st == TopAbs_UNKNOWN:
                    return "unknown"
        return "out"

    @staticmethod
    def _tiled_close_box_indices(
        amin: np.ndarray,
        amax: np.ndarray,
        bmin: np.ndarray,
        bmax: np.ndarray,
        tol_sq: float,
        chunk: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find indices of A and B boxes within sqrt(tol_sq) using bounded scratch memory."""
        na = len(amin)
        nb = len(bmin)
        if na == 0 or nb == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        hit_a = np.zeros(na, dtype=bool)
        hit_b = np.zeros(nb, dtype=bool)
        for i0 in range(0, na, chunk):
            i1 = min(i0 + chunk, na)
            alo = amin[i0:i1, None, :]
            ahi = amax[i0:i1, None, :]
            for j0 in range(0, nb, chunk):
                j1 = min(j0 + chunk, nb)
                d = np.maximum(
                    0.0,
                    np.maximum(alo, bmin[None, j0:j1, :])
                    - np.minimum(ahi, bmax[None, j0:j1, :]),
                )
                m = (
                    d[:, :, 0] * d[:, :, 0]
                    + d[:, :, 1] * d[:, :, 1]
                    + d[:, :, 2] * d[:, :, 2]
                ) <= tol_sq
                if m.any():
                    hit_a[i0:i1] |= m.any(axis=1)
                    hit_b[j0:j1] |= m.any(axis=0)
        return np.flatnonzero(hit_a), np.flatnonzero(hit_b)

    @staticmethod
    def _candidate_body_pairs(
        mins: np.ndarray, maxs: np.ndarray, tol_pad: float
    ) -> Iterator[tuple[int, int]]:
        """Bounded-memory sweep-and-prune yielding canonical (i < j) candidate pairs."""
        n = len(mins)
        if n < 2:
            return
        tol_sq = tol_pad * tol_pad
        # Choose axis with largest spread of box centers for minimal sweep window.
        centers = 0.5 * (mins + maxs)
        spread = centers.max(axis=0) - centers.min(axis=0)
        axis = int(np.argmax(spread))
        order = np.argsort(mins[:, axis], kind="mergesort")
        s_mins = mins[order]
        s_maxs = maxs[order]
        s_axis_min = s_mins[:, axis]

        chunk = 1024
        for p in range(n - 1):
            hi = int(np.searchsorted(s_axis_min, s_maxs[p, axis] + tol_pad, side="right"))
            if hi <= p + 1:
                continue
            p_min = s_mins[p]
            p_max = s_maxs[p]
            orig_p = int(order[p])
            for q0 in range(p + 1, hi, chunk):
                q1 = min(q0 + chunk, hi)
                d = np.maximum(
                    0.0,
                    np.maximum(p_min, s_mins[q0:q1]) - np.minimum(p_max, s_maxs[q0:q1]),
                )
                d2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
                hits = np.flatnonzero(d2 <= tol_sq)
                if len(hits):
                    for offset in hits.tolist():
                        orig_q = int(order[q0 + offset])
                        yield (orig_p, orig_q) if orig_p < orig_q else (orig_q, orig_p)

    def _pair_distance_under_tol(
        self,
        sid_a: ShapeId,
        sid_b: ShapeId,
        min_a: np.ndarray,
        max_a: np.ndarray,
        min_b: np.ndarray,
        max_b: np.ndarray,
        tol_pad: float,
    ) -> float | None:
        """Exact min distance if <= tol_pad, or None when strictly proven > tol_pad."""
        sa, sb = self._shapes[sid_a], self._shapes[sid_b]
        solids_a = _subshapes(sa, "solid")
        solids_b = _subshapes(sb, "solid")
        if not solids_a or not solids_b:
            return self.min_distance(sid_a, sid_b).distance

        # One outside vertex only certifies its own connected boundary.
        if any(len(_subshapes(s, "shell")) != 1 for s in (*solids_a, *solids_b)):
            return self.min_distance(sid_a, sid_b).distance

        # Only use local-frame rigid transformations for unit-scale proper isometries.
        loc_a, loc_b = sa.Location(), sb.Location()
        id_a, id_b = loc_a.IsIdentity(), loc_b.IsIdentity()
        if (not id_a and not _is_unit_proper_rigid(loc_a.Transformation())) or (
            not id_b and not _is_unit_proper_rigid(loc_b.Transformation())
        ):
            return self.min_distance(sid_a, sid_b).distance

        local_a = self._local_face_bboxes(sa)
        local_b = self._local_face_bboxes(sb)
        if local_a is None or local_b is None:
            return self.min_distance(sid_a, sid_b).distance
        fa, amin, amax = local_a
        fb, bmin, bmax = local_b
        tol_sq = tol_pad * tol_pad

        a_lo = amin.min(axis=0)
        a_hi = amax.max(axis=0)
        b_lo = bmin.min(axis=0)
        b_hi = bmax.max(axis=0)

        if id_a and id_b:
            b_a_lo, b_a_hi = b_lo, b_hi
            r_ba = t_ba = r_ab = t_ab = None
            rel_loc = TopLoc_Location()
        else:
            if id_a:
                ra = np.eye(3, dtype=np.float64)
                ta = np.zeros(3, dtype=np.float64)
            else:
                ra, ta = _trsf_rt(loc_a.Transformation())
            if id_b:
                rb = np.eye(3, dtype=np.float64)
                tb = np.zeros(3, dtype=np.float64)
            else:
                rb, tb = _trsf_rt(loc_b.Transformation())
            # B expressed in A's local frame: x_A = R_a^T (R_b x_B + t_b - t_a)
            r_ba = ra.T @ rb
            t_ba = ra.T @ (tb - ta)
            b_c = 0.5 * (b_lo + b_hi)
            b_h = 0.5 * (b_hi - b_lo)
            b_nc = r_ba @ b_c + t_ba
            b_nh = np.abs(r_ba) @ b_h
            b_a_lo, b_a_hi = b_nc - b_nh, b_nc + b_nh
            s_sep1 = np.maximum(
                0.0, np.maximum(a_lo, b_a_lo) - np.minimum(a_hi, b_a_hi)
            )
            if float(s_sep1 @ s_sep1) > tol_sq:
                return None
            r_ab = r_ba.T
            t_ab = -(r_ab @ t_ba)
            a_c = 0.5 * (a_lo + a_hi)
            a_h = 0.5 * (a_hi - a_lo)
            a_nc = r_ab @ a_c + t_ab
            a_nh = np.abs(r_ab) @ a_h
            s_sep2 = np.maximum(
                0.0, np.maximum(b_lo, a_nc - a_nh) - np.minimum(b_hi, a_nc + a_nh)
            )
            if float(s_sep2 @ s_sep2) > tol_sq:
                return None
            rel_loc = loc_b if id_a else loc_a.Inverted().Multiplied(loc_b)

        # Rule out strict solid containment in BOTH directions per solid before
        # switching to boundary-only face compounds.
        boxes_a = (
            [(min_a, max_a)]
            if len(solids_a) == 1
            else [
                (np.asarray(bb.min_pt, dtype=np.float64), np.asarray(bb.max_pt, dtype=np.float64))
                for bb in (_fast_bbox(s) for s in solids_a)
            ]
        )
        boxes_b = (
            [(min_b, max_b)]
            if len(solids_b) == 1
            else [
                (np.asarray(bb.min_pt, dtype=np.float64), np.asarray(bb.max_pt, dtype=np.float64))
                for bb in (_fast_bbox(s) for s in solids_b)
            ]
        )
        c_ab = self._check_solid_containment(solids_b, boxes_b, solids_a)
        if c_ab == "in":
            return 0.0
        if c_ab == "unknown":
            return self.min_distance(sid_a, sid_b).distance
        c_ba = self._check_solid_containment(solids_a, boxes_a, solids_b)
        if c_ba == "in":
            return 0.0
        if c_ba == "unknown":
            return self.min_distance(sid_a, sid_b).distance

        # O(Fa + Fb) body-AABB prefilter before bounded-memory tiled face checks.
        da_body = np.maximum(
            0.0, np.maximum(amin, b_a_lo) - np.minimum(amax, b_a_hi)
        )
        ai_pre = np.flatnonzero(
            (da_body[:, 0] ** 2 + da_body[:, 1] ** 2 + da_body[:, 2] ** 2) <= tol_sq
        )
        if not len(ai_pre):
            return None

        if id_a and id_b:
            db_body = np.maximum(
                0.0, np.maximum(bmin, a_lo) - np.minimum(bmax, a_hi)
            )
            bi_pre = np.flatnonzero(
                (db_body[:, 0] ** 2 + db_body[:, 1] ** 2 + db_body[:, 2] ** 2) <= tol_sq
            )
            if not len(bi_pre):
                return None
            bmin_sub, bmax_sub = bmin[bi_pre], bmax[bi_pre]
        else:
            assert r_ba is not None and t_ba is not None
            assert r_ab is not None and t_ab is not None
            db_body = np.maximum(
                0.0,
                np.maximum(bmin, a_nc - a_nh) - np.minimum(bmax, a_nc + a_nh),
            )
            bi_pre = np.flatnonzero(
                (db_body[:, 0] ** 2 + db_body[:, 1] ** 2 + db_body[:, 2] ** 2) <= tol_sq
            )
            if not len(bi_pre):
                return None
            bmin_sub, bmax_sub = _transform_boxes_np(
                bmin[bi_pre], bmax[bi_pre], r_ba, t_ba
            )

        ai_rel, bi_rel = self._tiled_close_box_indices(
            amin[ai_pre], amax[ai_pre], bmin_sub, bmax_sub, tol_sq
        )
        if not len(ai_rel) or not len(bi_rel):
            return None
        ai = ai_pre[ai_rel]
        bi = bi_pre[bi_rel]

        # Second-frame bounded-memory check of surviving faces in B's local frame.
        if r_ab is not None and not id_b:
            amin_b, amax_b = _transform_boxes_np(amin[ai], amax[ai], r_ab, t_ab)
            ai_rel2, bi_rel2 = self._tiled_close_box_indices(
                amin_b, amax_b, bmin[bi], bmax[bi], tol_sq
            )
            if not len(ai_rel2) or not len(bi_rel2):
                return None
            ai = ai[ai_rel2]
            bi = bi[bi_rel2]

        builder = BRep_Builder()
        ca = TopoDS_Compound()
        cb = TopoDS_Compound()
        builder.MakeCompound(ca)
        builder.MakeCompound(cb)
        for idx in ai.tolist():
            builder.Add(ca, fa[idx])
        if rel_loc.IsIdentity():
            for idx in bi.tolist():
                builder.Add(cb, fb[idx])
        else:
            for idx in bi.tolist():
                builder.Add(cb, fb[idx].Moved(rel_loc))
        query = BRepExtrema_DistShapeShape()
        query.LoadS1(ca)
        query.LoadS2(cb)
        query.SetFlag(Extrema_ExtFlag_MIN)
        query.SetAlgo(Extrema_ExtAlgo_Tree)
        query.SetMultiThread(True)
        query.Perform()
        _require(query.IsDone() and query.NbSolution(), "Distance query failed")
        return float(query.Value())

    @_operation()
    def interference(
        self, parts: Mapping[str, ShapeId], clearance_tol: float = 0.0
    ) -> list[Interference]:
        _require(0 <= clearance_tol < math.inf, "Invalid clearance")
        names = list(parts)
        n = len(names)
        if n < 2:
            return []
        shape_ids = [parts[name] for name in names]
        mins = np.empty((n, 3), dtype=np.float64)
        maxs = np.empty((n, 3), dtype=np.float64)
        for i, sid in enumerate(shape_ids):
            box = self._fast_shape_bbox(sid)
            mins[i] = box.min_pt
            maxs[i] = box.max_pt

        tol_pad = clearance_tol + 1e-6
        cand_pairs = self._candidate_body_pairs(mins, maxs, tol_pad)

        def exact(indices):
            idx_a, idx_b = indices
            a, b = names[idx_a], names[idx_b]
            sid_a, sid_b = shape_ids[idx_a], shape_ids[idx_b]
            gap = self._pair_distance_under_tol(
                sid_a,
                sid_b,
                mins[idx_a],
                maxs[idx_a],
                mins[idx_b],
                maxs[idx_b],
                tol_pad,
            )
            if gap is None or (gap > 1e-6 and gap >= clearance_tol - 1e-9):
                return None
            if gap <= 1e-6:
                common = BRepAlgoAPI_Common()
                common.SetArguments(_shape_list([self._shapes[sid_a]]))
                common.SetTools(_shape_list([self._shapes[sid_b]]))
                common.SetRunParallel(True)
                common.SetNonDestructive(True)
                common.Build()
                if not common.IsDone():
                    raise KernelError(
                        "BOOLEAN_FAILED", "interference", "Intersection failed"
                    )
                overlap = _props(common.Shape(), "solid").Mass()
            else:
                overlap = 0.0
            if overlap > 1e-6 or (clearance_tol > 0.0 and gap < clearance_tol - 1e-9):
                return Interference(a, b, overlap, gap)
            return None

        results = map_jobs(
            exact, cand_pairs, enabled=self._parallel_jobs and n >= 32, chunksize=2
        )
        pairs = [hit for hit in results if hit is not None]
        order = {name: i for i, name in enumerate(names)}
        pairs.sort(key=lambda pair: (order[pair.part_a], order[pair.part_b]))
        return pairs

    def _premesh_batch(self, items: Sequence[tuple[ShapeId, MeshOptions]]) -> None:
        _occt_interop.premesh_batch(self, items)

    def _tessellate_geometry(
        self,
        shape: ShapeId,
        linear_deflection: float = 0.05,
        angular_deflection: float = 0.25,
        *,
        options: MeshOptions | None = None,
        double_coords: bool = False,
    ) -> Tessellation:
        return _occt_interop.tessellate(
            self,
            shape,
            linear_deflection,
            angular_deflection,
            options=options,
            include_descriptors=False,
            double_coords=double_coords,
        )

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
        from . import _occt_hlr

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
