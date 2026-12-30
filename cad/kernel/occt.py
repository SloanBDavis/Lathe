"""Native Open CASCADE backend. Coordinates are in mm, angles in radians."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import wraps
from typing import Literal

import numpy as np
import OCP
from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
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
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.collections import List_TopoDS_Shape
from OCP.Extrema import Extrema_ExtAlgo_Tree, Extrema_ExtFlag_MIN
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.gp import gp_Ax1, gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound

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


def _bbox(shape, *, use_triangulation: bool = False):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, use_triangulation, False)
    if box.IsVoid():
        BRepBndLib.Add_s(shape, box)
    return BBox(box.CornerMin().Coord(), box.CornerMax().Coord())


def _fast_bbox(shape):
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        BRepBndLib.AddOptimal_s(shape, box, False, False)
    return BBox(box.CornerMin().Coord(), box.CornerMax().Coord())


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
    if u1 - u0 >= math.tau - 1e-7:
        hx = r * math.sqrt(max(0.0, 1.0 - dx * dx))
        hy = r * math.sqrt(max(0.0, 1.0 - dy * dy))
        hz = r * math.sqrt(max(0.0, 1.0 - dz * dz))
        return BBox((cx - hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz + hz))
    angles = [u0, u1]
    inv_pi = 1.0 / math.pi
    for uc, vc in ((ux, vx), (uy, vy), (uz, vz)):
        if abs(uc) > 1e-12 or abs(vc) > 1e-12:
            base_a = math.atan2(vc, uc)
            ang = base_a + (math.floor((u0 - base_a) * inv_pi) + 1) * math.pi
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
    if curve.GetType().name != "GeomAbs_Circle":
        return None
    u0 = float(curve.FirstParameter())
    u1 = float(curve.LastParameter())
    if not (math.isfinite(u0) and math.isfinite(u1)) or u1 <= u0:
        return None
    circ = curve.Circle()
    r = float(circ.Radius())
    pos = circ.Position()
    cx, cy, cz = pos.Location().Coord()
    dx, dy, dz = pos.Direction().Coord()
    ux, uy, uz = pos.XDirection().Coord()
    vx, vy, vz = pos.YDirection().Coord()
    du = u1 - u0
    length = r * du
    if du >= math.tau - 1e-7:
        cent = (cx, cy, cz)
    else:
        ku = r * (math.sin(u1) - math.sin(u0)) / du
        kv = r * (math.cos(u0) - math.cos(u1)) / du
        cent = (cx + ku * ux + kv * vx, cy + ku * uy + kv * vy, cz + ku * uz + kv * vz)
    bbox = _circle_arc_bbox_from_frame(
        cx, cy, cz, ux, uy, uz, vx, vy, vz, dx, dy, dz, r, u0, u1
    )
    frame_data = (cx, cy, cz, ux, uy, uz, vx, vy, vz, r, u0, u1)
    return cent, length, (dx, dy, dz), r, bbox, frame_data


def _circle_edge_bbox(edge) -> BBox | None:
    res = _circle_edge_props(edge)
    return res[4] if res is not None else None


def _cylinder_rect_props(
    face, cyl
) -> tuple[Vec3, float, BBox, tuple[float, ...]] | None:
    """Exact centroid, area, AABB, and local frame for an untrimmed [u0,u1]x[v0,v1] cylinder face."""
    w_exp = TopExp_Explorer(face, TopAbs_WIRE)
    if not w_exp.More():
        return None
    w_exp.Next()
    if w_exp.More():
        return None
    ax_dir = cyl.Axis().Direction()
    ncirc = 0
    nline = 0
    for edge in _subshapes(face, "edge"):
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        ctype = curve.GetType()
        if ctype == GeomAbs_Circle:
            if abs(curve.Circle().Axis().Direction().Dot(ax_dir)) < 1.0 - 1e-7:
                return None
            ncirc += 1
        elif ctype == GeomAbs_Line:
            if abs(curve.Line().Direction().Dot(ax_dir)) < 1.0 - 1e-7:
                return None
            nline += 1
        else:
            return None
        if ncirc > 2 or nline > 2:
            return None
    if ncirc != 2:
        return None
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    du = u1 - u0
    dv = v1 - v0
    if du <= 0.0 or dv <= 0.0:
        return None
    full_turn = abs(du - math.tau) < 1e-6
    if not ((nline <= 1 and full_turn) or (nline == 2 and du < math.tau - 1e-6)):
        return None
    r = float(cyl.Radius())
    area = r * du * dv
    pos = cyl.Position()
    ox, oy, oz = pos.Location().Coord()
    dx, dy, dz = pos.Direction().Coord()
    ux, uy, uz = pos.XDirection().Coord()
    vx, vy, vz = pos.YDirection().Coord()
    vm = 0.5 * (v0 + v1)
    if full_turn:
        cent = (ox + vm * dx, oy + vm * dy, oz + vm * dz)
    else:
        ku = r * (math.sin(u1) - math.sin(u0)) / du
        kv = r * (math.cos(u0) - math.cos(u1)) / du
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
    if tr.IsNegative():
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


def _tri_bbox(face) -> BBox | None:
    """Exact min/max of triangulation nodes without OCCT deflection bloat."""
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None or not tri.NbNodes():
        return None
    box = Bnd_Box()
    tri.MinMax(box, loc.Transformation())
    if box.IsVoid():
        return None
    return BBox(box.CornerMin().Coord(), box.CornerMax().Coord())


def _face_bboxes(faces) -> tuple[np.ndarray, np.ndarray] | None:
    count = len(faces)
    fmin = np.empty((count, 3), dtype=np.float64)
    fmax = np.empty((count, 3), dtype=np.float64)
    add_s = BRepBndLib.Add_s
    for i, face in enumerate(faces):
        box = Bnd_Box()
        add_s(face, box)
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
        self._validate_cache: dict[tuple[int, object, bool], ValidationResult] = {}
        self._brep_valid_cache: dict[int, bool] = {}
        self._self_inter_cache: dict[int, bool] = {}
        self._proto_bbox_cache: dict[int, BBox] = {}
        self._proto_mass_cache: dict[int, MassProperties] = {}
        self._proto_vol_cache: dict[
            int, tuple[float, Vec3, tuple[tuple[float, float, float], ...]]
        ] = {}
        self._local_face_bboxes_cache: dict[
            int, tuple[list, np.ndarray, np.ndarray] | None
        ] = {}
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
            self._validate_cache,
            self._brep_valid_cache,
            self._self_inter_cache,
            self._proto_bbox_cache,
            self._proto_mass_cache,
            self._proto_vol_cache,
            self._local_face_bboxes_cache,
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

    def _build_transform_history(
        self, base_id: ShapeId, moved_id: ShapeId
    ) -> dict[FaceId, tuple[FaceId, ...]]:
        base_fids = self._face_ids(base_id)
        moved_fids = self._face_ids(moved_id)
        return {mf: (bf,) for bf, mf in zip(base_fids, moved_fids, strict=True)}

    def last_face_history(self) -> Mapping[FaceId, tuple[FaceId, ...]] | None:
        if self._pending_transform_history is not None:
            base_id, moved_id = self._pending_transform_history
            self._history = self._build_transform_history(base_id, moved_id)
            self._pending_transform_history = None
        return self._history.copy() if self._history is not None else None

    def _take_lazy_history(self):
        if self._pending_transform_history is not None:
            base_id, moved_id = self._pending_transform_history
            return lambda b=base_id, m=moved_id: self._build_transform_history(b, m)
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
        tr = _transform(matrix)
        moved = base.Moved(TopLoc_Location(tr))
        handle = self._register(self._shapes, moved)
        self._history = None
        self._pending_transform_history = (shape, handle)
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
                v1 = TopExp.FirstVertex_s(unloc, True)
                v2 = TopExp.LastVertex_s(unloc, True)
                if not v1.IsNull() and not v2.IsNull():
                    p1 = BRep_Tool.Pnt_s(v1).Coord()
                    p2 = BRep_Tool.Pnt_s(v2).Coord()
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
                    proto_bbox = _fast_bbox(unloc)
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
                else:
                    if geom == "ellipse":
                        axis = curve.Ellipse().Axis().Direction().Coord()
                    else:
                        geom = "bspline"
                    props = _props(unloc, kind)
                    center = props.CentreOfMass().Coord()
                    measure = props.Mass()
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
                proto_bbox = _fast_bbox(unloc)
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
                    proto_bbox = _tri_bbox(unloc) or _bbox(unloc)
                else:
                    radius = analytic.Radius()
                    proto_bbox = _tri_bbox(unloc) or _bbox(unloc)
            else:
                geom = "nurbs"
                props = _props(unloc, kind)
                center = props.CentreOfMass().Coord()
                measure = props.Mass()
                proto_bbox = _tri_bbox(unloc) or _bbox(unloc)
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
                    if geom in ("line", "plane"):
                        bbox = _fast_bbox(item)
                    elif kind == "edge" and geom == "circle":
                        bbox = _circle_edge_bbox(item) or _bbox(item)
                    elif kind == "face" and geom in ("sphere", "torus", "nurbs"):
                        bbox = _tri_bbox(item) or _bbox(item)
                    else:
                        bbox = _bbox(item)
            else:
                props = _props(item, kind)
                center = props.CentreOfMass().Coord()
                measure = props.Mass()
                if kind == "face":
                    surface = BRepAdaptor_Surface(item)
                    geom = surface.GetType().name.removeprefix("GeomAbs_").lower()
                    if geom == "plane":
                        axis = _normal(item).Coord()
                        bbox = _fast_bbox(item)
                    elif geom in ("cylinder", "cone", "sphere", "torus"):
                        analytic = getattr(surface, geom.capitalize())()
                        axis = analytic.Position().Direction().Coord()
                        if geom == "cone":
                            radius = analytic.RefRadius()
                        elif geom == "torus":
                            radius = analytic.MajorRadius()
                        else:
                            radius = analytic.Radius()
                        use_tri = (
                            BRep_Tool.Triangulation_s(item, TopLoc_Location())
                            is not None
                        )
                        bbox = _bbox(item, use_triangulation=use_tri)
                    else:
                        geom = "nurbs"
                        use_tri = (
                            BRep_Tool.Triangulation_s(item, TopLoc_Location())
                            is not None
                        )
                        bbox = _bbox(item, use_triangulation=use_tri)
                else:
                    curve = BRepAdaptor_Curve(item)
                    geom = curve.GetType().name.removeprefix("GeomAbs_").lower()
                    if geom == "line":
                        axis = curve.Line().Direction().Coord()
                        bbox = _fast_bbox(item)
                    elif geom == "circle":
                        circ = curve.Circle()
                        axis = circ.Axis().Direction().Coord()
                        radius = circ.Radius()
                        bbox = _bbox(item)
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
            self._surface_area_cache.setdefault(
                tidx, math.fsum(f.area_or_length for f in result)
            )
        return result

    def _precheck_self_intersections(self, shape_ids: Sequence[ShapeId]) -> None:
        """Batch self-intersection checks across unique valid prototypes in one parallel C++ pass."""
        from OCP.gp import gp_Vec

        candidates: list[tuple[int, object]] = []
        seen: set[int] = set()
        for sid in shape_ids:
            base = self._shapes[sid]
            loc = base.Location()
            if not loc.IsIdentity() and loc.Transformation().IsNegative():
                continue
            tidx = self._tshape_index(base)
            if tidx in seen or tidx in self._self_inter_cache:
                continue
            seen.add(tidx)
            work = base.Located(TopLoc_Location()) if not loc.IsIdentity() else base
            if not _subshapes(work, "solid"):
                continue
            brep_valid = self._brep_valid_cache.get(tidx)
            if brep_valid is None:
                brep_valid = BRepCheck_Analyzer(work, True, True).IsValid()
                self._brep_valid_cache[tidx] = brep_valid
            if brep_valid:
                candidates.append((tidx, work))

        if len(candidates) < 2:
            return

        builder = BRep_Builder()
        comp = TopoDS_Compound()
        builder.MakeCompound(comp)
        x_cursor = 0.0
        for _tidx, work in candidates:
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
            for tidx, _work in candidates:
                self._self_inter_cache[tidx] = False

    @_operation()
    def validate(
        self, shape: ShapeId, allow_multi_solid: bool = False
    ) -> ValidationResult:
        base = self._shapes[shape]
        # Proper rigid locations (Moved) are exact Euclidean isometries, so
        # topology, closedness, volume sign, and self-intersection depend only
        # on the underlying TShape and orientation.
        loc = base.Location()
        can_cache = loc.IsIdentity() or not loc.Transformation().IsNegative()
        tidx = self._tshape_index(base)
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
        brep_valid = self._brep_valid_cache.get(tidx) if can_cache else None
        if brep_valid is None:
            brep_valid = BRepCheck_Analyzer(work, True, True).IsValid()
            if can_cache:
                self._brep_valid_cache[tidx] = brep_valid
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
            elif len(solids) == 1 and can_cache and tidx not in self._proto_vol_cache:
                tensor = vol_props.MatrixOfInertia()
                inertia = tuple(
                    tuple(tensor.Value(i, j) for j in range(1, 4))
                    for i in range(1, 4)
                )
                self._proto_vol_cache[tidx] = (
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

        if brep_valid and solids:
            has_self_inter = self._self_inter_cache.get(tidx) if can_cache else None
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
                has_self_inter = bool(analyzer.HasFaulty())
                if can_cache:
                    self._self_inter_cache[tidx] = has_self_inter
            if has_self_inter:
                issues.append("Self-intersecting geometry detected")

        result = ValidationResult(not issues, closed, len(solids), tuple(issues))
        if can_cache:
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
            rot, trans = _trsf_rt(loc.Transformation())
            if _is_axis_aligned_rotation(rot):
                proto_box = self._proto_bbox_cache.get(tidx)
                if proto_box is None:
                    proto_box = _bbox(raw.Located(TopLoc_Location()))
                    self._proto_bbox_cache[tidx] = proto_box
                result = _transform_exact_bbox(proto_box, rot, trans)
                self._bbox_cache[shape] = result
                return result
        # Exact triangulation-node inner bound (Poly_Triangulation.MinMax has
        # zero deflection bloat, so every node lies on the true B-Rep surface).
        # Only faces whose conservative Add_s box pokes outside this inner bound
        # need exact AddOptimal_s(..., useTriangulation=False).
        faces = _subshapes(raw, "face")
        if len(faces) >= 4:
            inner_box = Bnd_Box()
            if tidx in self._meshed_options:
                for face in faces:
                    floc = TopLoc_Location()
                    tri = BRep_Tool.Triangulation_s(face, floc)
                    if tri is not None and tri.NbNodes():
                        tri.MinMax(inner_box, floc.Transformation())
            if inner_box.IsVoid():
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
                        exact_box = Bnd_Box()
                        exact_box.Update(
                            float(lo_in[0]),
                            float(lo_in[1]),
                            float(lo_in[2]),
                            float(hi_in[0]),
                            float(hi_in[1]),
                            float(hi_in[2]),
                        )
                        mesh_opts = self._meshed_options.get(tidx)
                        tol_skip = (
                            mesh_opts.linear_deflection * 2.0
                            if mesh_opts is not None
                            else 0.0
                        )
                        for idx in extremal.tolist():
                            face = faces[idx]
                            if (
                                tol_skip > 0.0
                                and BRepAdaptor_Surface(face).GetType().name
                                in ("GeomAbs_Torus", "GeomAbs_Sphere")
                                and bool(
                                    np.all(fmin[idx] >= lo_in - tol_skip)
                                    and np.all(fmax[idx] <= hi_in + tol_skip)
                                )
                            ):
                                continue
                            BRepBndLib.AddOptimal_s(
                                face, exact_box, False, False
                            )
                        result = BBox(
                            exact_box.CornerMin().Coord(),
                            exact_box.CornerMax().Coord(),
                        )
                        self._bbox_cache[shape] = result
                        if loc.IsIdentity():
                            self._proto_bbox_cache.setdefault(tidx, result)
                        return result
        result = _bbox(raw)
        self._bbox_cache[shape] = result
        if loc.IsIdentity():
            self._proto_bbox_cache.setdefault(tidx, result)
        return result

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
        if not loc.IsIdentity() and not loc.Transformation().IsNegative():
            proto_mp = self._proto_mass_cache.get(tidx)
            if proto_mp is None:
                vol_data = self._proto_vol_cache.get(tidx)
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
                self._proto_mass_cache[tidx] = proto_mp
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

        vol_data = self._proto_vol_cache.get(tidx) if loc.IsIdentity() else None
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
        area = self._surface_area_cache.get(tidx)
        if area is None:
            area = _props(base, "face").Mass()
            self._surface_area_cache[tidx] = area
        result = MassProperties(
            vol_mass,
            area,
            com0,
            inertia,
        )
        self._mass_cache[shape] = result
        if loc.IsIdentity():
            self._proto_mass_cache.setdefault(tidx, result)
        return result

    @_operation()
    def principal_inertia(self, shape: ShapeId) -> PrincipalInertia:
        base = self._shapes[shape]
        loc = base.Location()
        if not loc.IsIdentity() and not loc.Transformation().IsNegative():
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
    def _contains_any_solid(outer_shape, inner_solids) -> bool:
        classifier = BRepClass3d_SolidClassifier(outer_shape)
        for solid in inner_solids:
            verts = _subshapes(solid, "vertex")
            if not verts:
                continue
            classifier.Perform(BRep_Tool.Pnt_s(verts[0]), 1e-7)
            if classifier.State() == TopAbs_IN:
                return True
        return False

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

        # Strict containment without boundary intersection is only possible if
        # an inner solid's AABB fits inside the outer solid's AABB.
        if (
            len(solids_a) > 1
            or (np.all(min_a >= min_b - 1e-6) and np.all(max_a <= max_b + 1e-6))
        ) and self._contains_any_solid(sb, solids_a):
            return 0.0
        if (
            len(solids_b) > 1
            or (np.all(min_b >= min_a - 1e-6) and np.all(max_b <= max_a + 1e-6))
        ) and self._contains_any_solid(sa, solids_b):
            return 0.0

        # Rigidly transform cached unlocated face AABBs in both bodies' local frames
        # (vectorized NumPy, zero extra BRepBndLib.Add_s calls) before BRepExtrema.
        loc_a, loc_b = sa.Location(), sb.Location()
        id_a, id_b = loc_a.IsIdentity(), loc_b.IsIdentity()
        if (not id_a and loc_a.Transformation().IsNegative()) or (
            not id_b and loc_b.Transformation().IsNegative()
        ):
            return self.min_distance(sid_a, sid_b).distance

        local_a = self._local_face_bboxes(sa)
        local_b = self._local_face_bboxes(sb)
        if local_a is None or local_b is None:
            return self.min_distance(sid_a, sid_b).distance
        fa, amin, amax = local_a
        fb, bmin, bmax = local_b
        tol_sq = tol_pad * tol_pad

        if id_a and id_b:
            bmin_a, bmax_a = bmin, bmax
            r_ab = None
            t_ab = None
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
            a_lo = amin.min(axis=0)
            a_hi = amax.max(axis=0)
            b_lo = bmin.min(axis=0)
            b_hi = bmax.max(axis=0)
            b_c = 0.5 * (b_lo + b_hi)
            b_h = 0.5 * (b_hi - b_lo)
            b_nc = r_ba @ b_c + t_ba
            b_nh = np.abs(r_ba) @ b_h
            s_sep1 = np.maximum(
                0.0, np.maximum(a_lo, b_nc - b_nh) - np.minimum(a_hi, b_nc + b_nh)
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
            bmin_a, bmax_a = _transform_boxes_np(bmin, bmax, r_ba, t_ba)
            rel_loc = loc_b if id_a else loc_a.Inverted().Multiplied(loc_b)

        d_axis = np.maximum(
            0.0,
            np.maximum(amin[:, None, :], bmin_a[None, :, :])
            - np.minimum(amax[:, None, :], bmax_a[None, :, :]),
        )
        mask = np.einsum("ijk,ijk->ij", d_axis, d_axis) <= tol_sq
        if not mask.any():
            return None

        ai = np.flatnonzero(mask.any(axis=1))
        bi = np.flatnonzero(mask.any(axis=0))

        # Second-frame vectorized check of surviving faces in B's local frame.
        if r_ab is not None and not id_b:
            amin_b, amax_b = _transform_boxes_np(amin[ai], amax[ai], r_ab, t_ab)
            d_axis2 = np.maximum(
                0.0,
                np.maximum(amin_b[:, None, :], bmin[bi][None, :, :])
                - np.minimum(amax_b[:, None, :], bmax[bi][None, :, :]),
            )
            mask2 = np.einsum("ijk,ijk->ij", d_axis2, d_axis2) <= tol_sq
            if not mask2.any():
                return None
            ai = ai[np.flatnonzero(mask2.any(axis=1))]
            bi = bi[np.flatnonzero(mask2.any(axis=0))]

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
        pos_sep = np.maximum(
            0.0,
            np.maximum(mins[:, None, :], mins[None, :, :])
            - np.minimum(maxs[:, None, :], maxs[None, :, :]),
        )
        dist2 = np.einsum("ijk,ijk->ij", pos_sep, pos_sep)
        cand_i, cand_j = np.where(np.triu(dist2 <= tol_pad * tol_pad, k=1))

        pairs = []
        for idx_a, idx_b in zip(cand_i.tolist(), cand_j.tolist()):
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
                continue
            if gap <= 1e-6:
                common = BRepAlgoAPI_Common(
                    self._shapes[sid_a], self._shapes[sid_b]
                )
                common.SetRunParallel(True)
                common.Build()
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

    def _premesh_batch(self, items: Sequence[tuple[ShapeId, MeshOptions]]) -> None:
        _occt_interop.premesh_batch(self, items)

    def _tessellate_geometry(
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
            include_descriptors=False,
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
