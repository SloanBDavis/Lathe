"""OCCT principal inertia, point classification, surface/curve differential geometry & topology adjacency."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_CLProps, BRepLProp_SLProps
from OCP.BRepTools import BRepTools
from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as AncestorMap,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.gp import gp_Cylinder, gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_ON,
    TopAbs_OUT,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face

from .protocol import (
    CurveEval,
    DistanceResult,
    EdgeId,
    EntityDescriptor,
    FaceId,
    PointClassification,
    PrincipalInertia,
    ShapeId,
    SurfaceEval,
    Vec3,
)

if TYPE_CHECKING:
    from .occt import OcctKernel

_STATE_MAP: dict[object, PointClassification] = {
    TopAbs_IN: "in",
    TopAbs_OUT: "out",
    TopAbs_ON: "on",
}


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _clean_float(value: float) -> float:
    f = float(value)
    return 0.0 if f == 0.0 else f


def _clean_vec(coords: tuple[float, float, float]) -> Vec3:
    return (
        _clean_float(coords[0]),
        _clean_float(coords[1]),
        _clean_float(coords[2]),
    )


def _neg_vec(v: Vec3) -> Vec3:
    return (_clean_float(-v[0]), _clean_float(-v[1]), _clean_float(-v[2]))


def _parse_point(point: Vec3) -> Vec3:
    _require(len(point) == 3, "Expected a 3D point")
    coords: list[float] = []
    for c in point:
        _require(
            not isinstance(c, bool)
            and isinstance(c, (int, float))
            and math.isfinite(c),
            "Point coordinates must be finite numbers",
        )
        coords.append(float(c))
    return coords[0], coords[1], coords[2]


def _require_unit_param(value: float, name: str) -> float:
    _require(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0,
        f"{name} must be a finite number in [0.0, 1.0]",
    )
    return float(value)


def _subshape_map(shape, shape_type) -> ShapeMap:
    smap = ShapeMap()
    TopExp.MapShapes_s(shape, shape_type, smap)
    return smap


def principal_inertia(kernel: OcctKernel, shape: ShapeId) -> PrincipalInertia:
    """Compute exact principal moments, right-handed orthonormal axes, and radii of gyration."""
    base = kernel._shapes[shape]
    solids = _subshape_map(base, TopAbs_SOLID)
    _require(
        solids.Extent() > 0,
        "Principal inertia requires closed solid topology",
    )
    _require(
        not TopExp_Explorer(base, TopAbs_FACE, TopAbs_SOLID).More(),
        "Principal inertia requires closed solid topology (open faces present)",
    )
    shells = _subshape_map(base, TopAbs_SHELL)
    _require(shells.Extent() > 0, "Principal inertia requires closed solid topology")
    for i in range(1, shells.Extent() + 1):
        _require(
            BRep_Tool.IsClosed_s(TopoDS.Shell(shells.FindKey(i))),
            "Principal inertia requires closed solid topology (open shell present)",
        )

    # Shift a temporary copy near the origin before integrating to avoid
    # parallel-axis catastrophic cancellation at large world offsets.
    work = base
    box = Bnd_Box()
    BRepBndLib.Add_s(base, box)
    if not box.IsVoid():
        mn = box.CornerMin()
        mx = box.CornerMax()
        cx = 0.5 * (float(mn.X()) + float(mx.X()))
        cy = 0.5 * (float(mn.Y()) + float(mx.Y()))
        cz = 0.5 * (float(mn.Z()) + float(mx.Z()))
        if max(abs(cx), abs(cy), abs(cz)) > 0.0:
            tr = gp_Trsf()
            tr.SetTranslation(gp_Vec(-cx, -cy, -cz))
            work = BRepBuilderAPI_Transform(base, tr, True).Shape()

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(work, props)
    volume = float(props.Mass())
    _require(
        math.isfinite(volume) and volume > 0.0,
        "Principal inertia requires a positive-volume solid",
    )
    pp = props.PrincipalProperties()
    raw_moments = tuple(float(m) for m in pp.Moments())
    _require(
        all(math.isfinite(m) for m in raw_moments),
        "Computed non-finite principal moments",
    )
    neg_tol = 1e-6 * max(1.0, *(abs(m) for m in raw_moments))
    _require(
        min(raw_moments) >= -neg_tol,
        f"Computed negative principal moments: {raw_moments}",
    )
    m1, m2, m3 = (max(m, 0.0) for m in raw_moments)
    r1, r2, r3 = (math.sqrt(m / volume) for m in (m1, m2, m3))
    a1 = _clean_vec(pp.FirstAxisOfInertia().Coord())
    a2 = _clean_vec(pp.SecondAxisOfInertia().Coord())
    a3 = _clean_vec(pp.ThirdAxisOfInertia().Coord())
    if float(np.linalg.det(np.array([a1, a2, a3], dtype=float))) < 0.0:
        a3 = _neg_vec(a3)
    return PrincipalInertia(
        moments=(_clean_float(m1), _clean_float(m2), _clean_float(m3)),
        axes=(a1, a2, a3),
        radii_of_gyration=(_clean_float(r1), _clean_float(r2), _clean_float(r3)),
    )


def classify_points(
    kernel: OcctKernel,
    shape: ShapeId,
    points: Sequence[Vec3],
    tol: float = 1e-6,
) -> list[PointClassification]:
    """Classify 3D points against a B-Rep solid using a single BRepClass3d_SolidClassifier."""
    _require(
        not isinstance(tol, bool)
        and isinstance(tol, (int, float))
        and math.isfinite(tol)
        and float(tol) >= 0.0,
        "Tolerance must be a finite non-negative number",
    )
    base = kernel._shapes[shape]
    solids = _subshape_map(base, TopAbs_SOLID)
    _require(solids.Extent() > 0, "Point classification requires a solid shape")
    parsed = [_parse_point(pt) for pt in points]
    if not parsed:
        return []
    tol_f = float(tol)
    classifier = BRepClass3d_SolidClassifier(base)
    results: list[PointClassification] = []
    for x, y, z in parsed:
        classifier.Perform(gp_Pnt(x, y, z), tol_f)
        state = classifier.State()
        _require(state in _STATE_MAP, f"Indeterminate point state: {state}")
        results.append(_STATE_MAP[state])
    return results


def classify_point(
    kernel: OcctKernel,
    shape: ShapeId,
    point: Vec3,
    tol: float = 1e-6,
) -> PointClassification:
    return classify_points(kernel, shape, [point], tol=tol)[0]


def closest_point(
    kernel: OcctKernel, shape: ShapeId, point: Vec3
) -> DistanceResult:
    """Compute exact minimum distance and closest foot point from a 3D point to a shape."""
    base = kernel._shapes[shape]
    pt = _parse_point(point)
    vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*pt)).Vertex()
    solids = _subshape_map(base, TopAbs_SOLID)
    if solids.Extent() > 0:
        best: DistanceResult | None = None
        for i in range(1, solids.Extent() + 1):
            query = BRepExtrema_DistShapeShape(vertex, TopoDS.Solid(solids.FindKey(i)))
            _require(
                query.IsDone() and query.NbSolution() > 0,
                "Closest-point query failed",
            )
            dist = float(query.Value())
            if best is None or dist < best.distance:
                foot = _clean_vec(query.PointOnShape2(1).Coord())
                best = DistanceResult(_clean_float(dist), pt, foot)
                if dist <= 0.0:
                    return best
        assert best is not None
        return best

    query = BRepExtrema_DistShapeShape(vertex, base)
    _require(query.IsDone() and query.NbSolution() > 0, "Closest-point query failed")
    return DistanceResult(
        _clean_float(query.Value()),
        pt,
        _clean_vec(query.PointOnShape2(1).Coord()),
    )


def eval_face(
    kernel: OcctKernel,
    shape: ShapeId,
    face: FaceId,
    u_norm: float = 0.5,
    v_norm: float = 0.5,
) -> SurfaceEval:
    """Evaluate point, outward unit normal, derivatives, and curvatures on a face."""
    u_n = _require_unit_param(u_norm, "u_norm")
    v_n = _require_unit_param(v_norm, "v_norm")
    base = kernel._shapes[shape]
    topo_face = kernel._selection(base, "face", [face])[0]
    umin, umax, vmin, vmax = BRepTools.UVBounds_s(topo_face)
    _require(
        all(math.isfinite(x) for x in (umin, umax, vmin, vmax)),
        "Face has non-finite UV bounds",
    )
    u = umin + u_n * (umax - umin)
    v = vmin + v_n * (vmax - vmin)
    classifier = BRepTopAdaptor_FClass2d(
        topo_face, max(1e-7, float(BRep_Tool.Tolerance_s(topo_face)))
    )
    state = classifier.Perform(gp_Pnt2d(u, v))
    _require(
        state in (TopAbs_IN, TopAbs_ON),
        f"Requested (u_norm={u_n}, v_norm={v_n}) lies outside the trimmed face domain",
    )
    surf = BRepAdaptor_Surface(topo_face)
    sl = BRepLProp_SLProps(surf, u, v, 2, 1e-7)
    pt = _clean_vec(sl.Value().Coord())
    d1u = _clean_vec(sl.D1U().Coord())
    d1v = _clean_vec(sl.D1V().Coord())
    _require(
        sl.IsNormalDefined(),
        "Surface normal is undefined at the requested (u_norm, v_norm)",
    )
    reversed_face = topo_face.Orientation() == TopAbs_REVERSED
    normal = _clean_vec(sl.Normal().Coord())
    if reversed_face:
        normal = _neg_vec(normal)

    gaussian: float | None = None
    mean: float | None = None
    min_k: float | None = None
    max_k: float | None = None
    min_dir: Vec3 | None = None
    max_dir: Vec3 | None = None

    # IsCurvatureDefined() must be called before reading curvatures in OCCT.
    if sl.IsCurvatureDefined():
        gaussian = _clean_float(sl.GaussianCurvature())
        mean = _clean_float(sl.MeanCurvature())
        min_k = _clean_float(sl.MinCurvature())
        max_k = _clean_float(sl.MaxCurvature())
        if not sl.IsUmbilic():
            dmax = gp_Dir()
            dmin = gp_Dir()
            sl.CurvatureDirections(dmax, dmin)
            min_dir = _clean_vec(dmin.Coord())
            max_dir = _clean_vec(dmax.Coord())
        if reversed_face:
            mean = _clean_float(-mean)
            min_k, max_k = _clean_float(-max_k), _clean_float(-min_k)
            min_dir, max_dir = max_dir, min_dir

    return SurfaceEval(
        point=pt,
        normal=normal,
        d1u=d1u,
        d1v=d1v,
        gaussian_curvature=gaussian,
        mean_curvature=mean,
        min_curvature=min_k,
        max_curvature=max_k,
        min_curvature_dir=min_dir,
        max_curvature_dir=max_dir,
    )


def _inward_cylinder(face: TopoDS_Face) -> gp_Cylinder | None:
    surface = BRepAdaptor_Surface(face, False)
    if surface.GetType() != GeomAbs_Cylinder:
        return None
    cylinder = surface.Cylinder()
    point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    # At V=0 the vector from the axis origin to the surface point is radial.
    surface.D1(0.0, 0.0, point, du, dv)
    normal = du.Crossed(dv)
    if face.Orientation() == TopAbs_REVERSED:
        normal.Reverse()
    return cylinder if normal.Dot(gp_Vec(cylinder.Location(), point)) < 0 else None


def _same_cylinder(a: gp_Cylinder, b: gp_Cylinder) -> bool:
    return (
        abs(a.Radius() - b.Radius()) <= 1e-6
        and a.Axis().IsParallel(b.Axis(), 1e-7)
        and gp_Lin(a.Axis()).Distance(b.Location()) <= 1e-6
    )


def _wraps_around_axis(
    axis: gp_Dir,
    patches: list[tuple[TopoDS_Face, gp_Cylinder]],
    boundary: list[tuple[int, TopoDS_Edge]],
) -> bool:
    """Find a trim loop with a full turn using its exact pcurve U increments."""
    vertices = ShapeMap()
    neighbors: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for index, edge in boundary:
        face, cylinder = patches[index]
        curve = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        start, end = TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge)
        if curve is None or start.IsNull() or end.IsNull():
            continue
        first, last = BRep_Tool.Range_s(edge, face)
        turn = curve.Value(last).X() - curve.Value(first).X()
        same_direction = axis.Dot(cylinder.Axis().Direction()) > 0
        if cylinder.Position().Direct() != same_direction:
            turn = -turn
        a, b = vertices.Add(start), vertices.Add(end)
        neighbors[a].append((b, turn))
        neighbors[b].append((a, -turn))

    # The graph is in 3D topology, while U is unwrapped. Reaching a vertex
    # by two paths a full turn apart proves the trim winds around the axis.
    angle: dict[int, float] = {}
    for start in neighbors:
        if start in angle:
            continue
        angle[start] = 0.0
        pending = [start]
        while pending:
            vertex = pending.pop()
            for other, turn in neighbors[vertex]:
                value = angle[vertex] + turn
                if other not in angle:
                    angle[other] = value
                    pending.append(other)
                elif abs(angle[other] - value) >= math.tau - 1e-5:
                    return True
    return False


def cylindrical_bores(kernel: OcctKernel, shape: ShapeId) -> list[dict]:
    """Summarize connected, full-turn cylindrical bore walls in each solid."""
    from .occt import _subshapes

    bores = []
    for solid in _subshapes(kernel._shapes[shape], "solid"):
        patches = [
            (face, cylinder)
            for face in _subshapes(solid, "face")
            if (cylinder := _inward_cylinder(face)) is not None
        ]
        edges = ShapeMap()
        incident: dict[int, list[tuple[int, TopoDS_Edge]]] = defaultdict(list)
        patch_edges = []
        for index, (face, _) in enumerate(patches):
            edge_ids = set()
            explorer = TopExp_Explorer(face, TopAbs_EDGE)
            while explorer.More():
                edge = TopoDS.Edge(explorer.Current())
                if not BRep_Tool.Degenerated_s(edge):
                    edge_id = edges.Add(edge)
                    incident[edge_id].append((index, edge))
                    edge_ids.add(edge_id)
                explorer.Next()
            patch_edges.append(edge_ids)

        seen = set()
        for index, (_, cylinder) in enumerate(patches):
            if index in seen:
                continue
            group = {index}
            pending = [index]
            group_edges = set()
            while pending:
                for edge_id in patch_edges[pending.pop()] - group_edges:
                    group_edges.add(edge_id)
                    for neighbor, _ in incident[edge_id]:
                        if (
                            neighbor not in seen
                            and neighbor not in group
                            and _same_cylinder(cylinder, patches[neighbor][1])
                        ):
                            group.add(neighbor)
                            pending.append(neighbor)
            seen.update(group)

            # A shared edge or periodic seam has two uses within the group.
            boundary = []
            for edge_id in group_edges:
                uses = [use for use in incident[edge_id] if use[0] in group]
                if len(uses) == 1:
                    boundary.append(uses[0])
            if not _wraps_around_axis(cylinder.Axis().Direction(), patches, boundary):
                continue
            faces = [kernel._descriptor(patches[i][0], "face") for i in sorted(group)]
            area = sum(face.area_or_length for face in faces)
            if area > 0:
                bores.append(
                    {
                        "radius": faces[0].radius,
                        "axis": faces[0].normal_or_axis,
                        "centroid": tuple(
                            sum(face.centroid[i] * face.area_or_length for face in faces)
                            / area
                            for i in range(3)
                        ),
                        "area": area,
                    }
                )
    return bores


def eval_edge(
    kernel: OcctKernel,
    shape: ShapeId,
    edge: EdgeId,
    t_norm: float = 0.5,
) -> CurveEval:
    """Evaluate point, oriented unit tangent, and curvature along an edge."""
    t_n = _require_unit_param(t_norm, "t_norm")
    base = kernel._shapes[shape]
    topo_edge = kernel._selection(base, "edge", [edge])[0]
    _require(not BRep_Tool.Degenerated_s(topo_edge), "Cannot evaluate degenerated edge")
    curve = BRepAdaptor_Curve(topo_edge)
    first = float(curve.FirstParameter())
    last = float(curve.LastParameter())
    _require(
        math.isfinite(first) and math.isfinite(last),
        "Edge has non-finite parameter range",
    )
    reversed_edge = topo_edge.Orientation() == TopAbs_REVERSED
    param_norm = 1.0 - t_n if reversed_edge else t_n
    t = first + param_norm * (last - first)
    cl = BRepLProp_CLProps(curve, t, 2, 1e-7)
    pt = _clean_vec(cl.Value().Coord())
    _require(
        cl.IsTangentDefined(),
        "Curve tangent is undefined at the requested t_norm",
    )
    tdir = gp_Dir()
    cl.Tangent(tdir)
    tangent = _clean_vec(tdir.Coord())
    if reversed_edge:
        tangent = _neg_vec(tangent)
    curvature = _clean_float(cl.Curvature())
    return CurveEval(point=pt, tangent=tangent, curvature=curvature)


def face_edges(
    kernel: OcctKernel, shape: ShapeId, face: FaceId
) -> list[EntityDescriptor]:
    """Return descriptors for all non-degenerated edges bounding a face."""
    base = kernel._shapes[shape]
    topo_face = kernel._selection(base, "face", [face])[0]
    edge_map = _subshape_map(base, TopAbs_EDGE)
    face_edge_map = _subshape_map(topo_face, TopAbs_EDGE)
    descriptors: list[EntityDescriptor] = []
    seen: set[int] = set()
    for i in range(1, face_edge_map.Extent() + 1):
        edge = TopoDS.Edge(face_edge_map.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        idx = edge_map.FindIndex(edge)
        if idx > 0 and idx not in seen:
            seen.add(idx)
            canonical = TopoDS.Edge(edge_map.FindKey(idx))
            descriptors.append(kernel._descriptor(canonical, "edge"))
    return descriptors


def edge_faces(
    kernel: OcctKernel, shape: ShapeId, edge: EdgeId
) -> list[EntityDescriptor]:
    """Return descriptors for all faces incident to an edge."""
    base = kernel._shapes[shape]
    topo_edge = kernel._selection(base, "edge", [edge])[0]
    face_map = _subshape_map(base, TopAbs_FACE)
    ef_map = AncestorMap()
    TopExp.MapShapesAndUniqueAncestors_s(base, TopAbs_EDGE, TopAbs_FACE, ef_map)
    if not ef_map.Contains(topo_edge):
        return []
    descriptors: list[EntityDescriptor] = []
    seen: set[int] = set()
    for ancestor in ef_map.FindFromKey(topo_edge):
        idx = face_map.FindIndex(ancestor)
        if idx > 0 and idx not in seen:
            seen.add(idx)
            canonical = TopoDS.Face(face_map.FindKey(idx))
            descriptors.append(kernel._descriptor(canonical, "face"))
    return descriptors


def adjacent_faces(
    kernel: OcctKernel, shape: ShapeId, face: FaceId
) -> list[EntityDescriptor]:
    """Return descriptors for all faces sharing at least one edge with face."""
    base = kernel._shapes[shape]
    topo_face = kernel._selection(base, "face", [face])[0]
    face_map = _subshape_map(base, TopAbs_FACE)
    self_idx = face_map.FindIndex(topo_face)
    ef_map = AncestorMap()
    TopExp.MapShapesAndUniqueAncestors_s(base, TopAbs_EDGE, TopAbs_FACE, ef_map)
    face_edge_map = _subshape_map(topo_face, TopAbs_EDGE)
    descriptors: list[EntityDescriptor] = []
    seen: set[int] = set()
    for i in range(1, face_edge_map.Extent() + 1):
        edge = TopoDS.Edge(face_edge_map.FindKey(i))
        if BRep_Tool.Degenerated_s(edge) or not ef_map.Contains(edge):
            continue
        for ancestor in ef_map.FindFromKey(edge):
            idx = face_map.FindIndex(ancestor)
            if idx > 0 and idx != self_idx and idx not in seen:
                seen.add(idx)
                canonical = TopoDS.Face(face_map.FindKey(idx))
                descriptors.append(kernel._descriptor(canonical, "face"))
    return descriptors


def _tangent_at_param(curve: BRepAdaptor_Curve, t: float, fallback_t: float) -> Vec3 | None:
    cl = BRepLProp_CLProps(curve, t, 1, 1e-7)
    if not cl.IsTangentDefined():
        cl = BRepLProp_CLProps(curve, fallback_t, 1, 1e-7)
        if not cl.IsTangentDefined():
            return None
    direction = gp_Dir()
    cl.Tangent(direction)
    return _clean_vec(direction.Coord())


def _leaving_tangents(edge, vertex) -> list[Vec3]:
    """Unit tangents pointing away from vertex into edge along its underlying curve."""
    v_first = TopExp.FirstVertex_s(edge, False)
    v_last = TopExp.LastVertex_s(edge, False)
    curve = BRepAdaptor_Curve(edge)
    first = float(curve.FirstParameter())
    last = float(curve.LastParameter())
    span = last - first
    eps = 1e-6 * span
    tangents: list[Vec3] = []
    if not v_first.IsNull() and v_first.IsSame(vertex):
        t_vec = _tangent_at_param(curve, first, first + eps)
        if t_vec is not None:
            tangents.append(t_vec)
    if not v_last.IsNull() and v_last.IsSame(vertex):
        t_vec = _tangent_at_param(curve, last, last - eps)
        if t_vec is not None:
            tangents.append(_neg_vec(t_vec))
    return tangents


def _junction_angle_rad(u1: Vec3, u2: Vec3) -> float:
    """Angle in [0, pi] between incoming tangent (-u1) and outgoing tangent (u2)."""
    dot = -(u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2])
    cx = -(u1[1] * u2[2] - u1[2] * u2[1])
    cy = -(u1[2] * u2[0] - u1[0] * u2[2])
    cz = -(u1[0] * u2[1] - u1[1] * u2[0])
    return math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), dot)


def tangent_edges(
    kernel: OcctKernel,
    shape: ShapeId,
    edge: EdgeId,
    angle_tol_rad: float = 1e-2,
) -> list[EntityDescriptor]:
    """Walk vertex-connected G1-continuous edges starting from edge."""
    _require(
        not isinstance(angle_tol_rad, bool)
        and isinstance(angle_tol_rad, (int, float))
        and math.isfinite(angle_tol_rad)
        and 0.0 <= float(angle_tol_rad) <= math.pi,
        "angle_tol_rad must be a finite angle in [0, pi]",
    )
    base = kernel._shapes[shape]
    seed_edge = kernel._selection(base, "edge", [edge])[0]
    _require(
        not BRep_Tool.Degenerated_s(seed_edge),
        "Cannot walk tangent chain from degenerated edge",
    )
    edge_map = _subshape_map(base, TopAbs_EDGE)
    seed_idx = edge_map.FindIndex(seed_edge)
    _require(seed_idx > 0, "Edge not found in shape")

    ve_map = AncestorMap()
    TopExp.MapShapesAndUniqueAncestors_s(base, TopAbs_VERTEX, TopAbs_EDGE, ve_map)
    tol_rad = float(angle_tol_rad) + 1e-12

    visited: set[int] = {seed_idx}
    order: list[int] = [seed_idx]
    queue: deque[int] = deque([seed_idx])

    while queue:
        cur_idx = queue.popleft()
        cur_edge = TopoDS.Edge(edge_map.FindKey(cur_idx))
        v_first = TopExp.FirstVertex_s(cur_edge, False)
        v_last = TopExp.LastVertex_s(cur_edge, False)
        endpoints = []
        if not v_first.IsNull():
            endpoints.append(v_first)
        if not v_last.IsNull() and (not endpoints or not v_last.IsSame(v_first)):
            endpoints.append(v_last)

        for vertex in endpoints:
            if not ve_map.Contains(vertex):
                continue
            leaving_cur = _leaving_tangents(cur_edge, vertex)
            if not leaving_cur:
                continue
            for neighbor_shape in ve_map.FindFromKey(vertex):
                neighbor = TopoDS.Edge(neighbor_shape)
                if BRep_Tool.Degenerated_s(neighbor):
                    continue
                nb_idx = edge_map.FindIndex(neighbor)
                if nb_idx <= 0 or nb_idx in visited:
                    continue
                nb_canon = TopoDS.Edge(edge_map.FindKey(nb_idx))
                leaving_nb = _leaving_tangents(nb_canon, vertex)
                # G1 continuity across vertex: incoming tangent (-u1) aligns with outgoing (u2).
                if any(
                    _junction_angle_rad(u1, u2) <= tol_rad
                    for u1 in leaving_cur
                    for u2 in leaving_nb
                ):
                    visited.add(nb_idx)
                    order.append(nb_idx)
                    queue.append(nb_idx)

    return [
        kernel._descriptor(TopoDS.Edge(edge_map.FindKey(idx)), "edge") for idx in order
    ]
