"""OCCT advanced local dress-up, variable fillets, chamfers, offset, thicken & draft."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
from OCP.BRepOffsetAPI import (
    BRepOffsetAPI_DraftAngle,
    BRepOffsetAPI_MakeOffsetShape,
    BRepOffsetAPI_MakeThickSolid,
)
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.ChFi3d import (
    ChFi3d_Polynomial,
    ChFi3d_QuasiAngular,
    ChFi3d_Rational,
)
from OCP.collections import (
    Array1_gp_Pnt2d,
    List_TopoDS_Shape,
)
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Intersection
from OCP.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.Standard import Standard_Failure
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from .protocol import (
    EdgeId,
    FaceId,
    FilletShape,
    KernelError,
    OffsetJoin,
    Plane,
    ShapeId,
    Vec3,
)

if TYPE_CHECKING:
    from .occt import OcctKernel

_TYPES = {
    "face": (TopAbs_FACE, TopoDS.Face),
    "edge": (TopAbs_EDGE, TopoDS.Edge),
    "solid": (TopAbs_SOLID, TopoDS.Solid),
    "vertex": (TopAbs_VERTEX, TopoDS.Vertex),
    "shell": (TopAbs_SHELL, TopoDS.Shell),
}

_FILLET_SHAPES = {
    "rational": ChFi3d_Rational,
    "quasi_angular": ChFi3d_QuasiAngular,
    "polynomial": ChFi3d_Polynomial,
}

_OFFSET_JOINS = {
    "arc": GeomAbs_Arc,
    "intersection": GeomAbs_Intersection,
}

_OCCT_ERRORS = (ValueError, RuntimeError, Standard_Failure)


def _subshapes(shape, kind: str):
    typ, cast = _TYPES[kind]
    items = ShapeMap()
    TopExp.MapShapes_s(shape, typ, items)
    return [cast(items.FindKey(i)) for i in range(1, items.Extent() + 1)]


def _shape_list(shapes):
    result = List_TopoDS_Shape()
    for shape in shapes:
        result.Append(shape)
    return result


def _props(shape, kind: str):
    props = GProp_GProps()
    {
        "solid": BRepGProp.VolumeProperties_s,
        "face": BRepGProp.SurfaceProperties_s,
        "edge": BRepGProp.LinearProperties_s,
    }[kind](shape, props)
    return props


def _normal(face):
    surface = BRepAdaptor_Surface(face)
    if surface.GetType().name != "GeomAbs_Plane":
        raise ValueError("Planar face required")
    axes = surface.Plane().Position()
    normal = axes.Direction()
    if axes.Direct() == (face.Orientation() == TopAbs_REVERSED):
        normal.Reverse()
    return normal


def _frame(plane: Plane):
    if not np.isfinite([plane.origin, plane.normal, plane.x_dir]).all():
        raise ValueError("Invalid plane")
    return gp_Ax3(gp_Pnt(*plane.origin), gp_Dir(*plane.normal), gp_Dir(*plane.x_dir))


def _resolve_fillet_shape(fillet_shape: FilletShape, op_name: str):
    if fillet_shape not in _FILLET_SHAPES:
        raise KernelError(
            "INVALID_INPUT",
            op_name,
            f"Unsupported fillet_shape {fillet_shape!r}; expected one of {tuple(_FILLET_SHAPES)}",
        )
    return _FILLET_SHAPES[fillet_shape]


def _resolve_offset_join(join: OffsetJoin, op_name: str):
    if join not in _OFFSET_JOINS:
        raise KernelError(
            "INVALID_INPUT",
            op_name,
            f"Unsupported join {join!r}; expected one of {tuple(_OFFSET_JOINS)}",
        )
    return _OFFSET_JOINS[join]


def _validate_tolerance(tolerance: float, op_name: str) -> float:
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise KernelError(
            "INVALID_INPUT", op_name, f"Expected finite positive tolerance, got {tolerance!r}"
        )
    return float(tolerance)


def _edge_index_map(kernel: OcctKernel, base) -> dict[int, EdgeId]:
    """Map shape-map indices (orientation-agnostic) of edges on base to canonical EdgeIds."""
    mapping: dict[int, EdgeId] = {}
    for edge in _subshapes(base, "edge"):
        eid = EdgeId(kernel._register(kernel._edges, edge))
        mapping[kernel._reverse.FindIndex(edge)] = eid
    return mapping


def _face_index_map(kernel: OcctKernel, base) -> dict[int, FaceId]:
    """Map shape-map indices (orientation-agnostic) of faces on base to canonical FaceIds."""
    mapping: dict[int, FaceId] = {}
    for face in _subshapes(base, "face"):
        fid = FaceId(kernel._register(kernel._faces, face))
        mapping[kernel._reverse.FindIndex(face)] = fid
    return mapping


def _entity_ids_for_subshape(kernel: OcctKernel, base, subshape) -> list[int]:
    if subshape is None or subshape.IsNull():
        return []
    st = subshape.ShapeType()
    if st == TopAbs_FACE:
        fmap = _face_index_map(kernel, base)
        fid = fmap.get(kernel._reverse.FindIndex(subshape))
        return [fid] if fid is not None else []
    if st == TopAbs_EDGE:
        emap = _edge_index_map(kernel, base)
        eid = emap.get(kernel._reverse.FindIndex(subshape))
        return [eid] if eid is not None else []
    if st == TopAbs_WIRE:
        emap = _edge_index_map(kernel, base)
        found: list[int] = []
        for edge in _subshapes(subshape, "edge"):
            eid = emap.get(kernel._reverse.FindIndex(edge))
            if eid is not None and eid not in found:
                found.append(eid)
        return found
    if st == TopAbs_VERTEX:
        # Map a problematic vertex to incident edges on base when possible.
        emap = _edge_index_map(kernel, base)
        found = []
        for edge in _subshapes(base, "edge"):
            v1 = TopExp.FirstVertex_s(edge, True)
            v2 = TopExp.LastVertex_s(edge, True)
            if v1.IsSame(subshape) or v2.IsSame(subshape):
                eid = emap.get(kernel._reverse.FindIndex(edge))
                if eid is not None and eid not in found:
                    found.append(eid)
        return found
    return []


def _diagnose_fillet_failure(
    kernel: OcctKernel,
    builder,
    base,
    op_name: str,
    fallback_edge_ids: Sequence[EdgeId] = (),
    exc: Exception | None = None,
) -> KernelError:
    """Inspect OCCT fillet/chamfer fault tables to report exact failing EdgeIds & statuses."""
    emap = _edge_index_map(kernel, base)
    faulty_edge_ids: list[int] = []
    statuses: list[str] = []

    def add_edge(edge) -> None:
        if edge is None or edge.IsNull():
            return
        eid = emap.get(kernel._reverse.FindIndex(edge))
        if eid is not None and eid not in faulty_edge_ids:
            faulty_edge_ids.append(eid)

    if hasattr(builder, "NbFaultyContours"):
        nb_faulty = 0
        with suppress(*_OCCT_ERRORS):
            nb_faulty = builder.NbFaultyContours()
        for i in range(1, nb_faulty + 1):
            with suppress(*_OCCT_ERRORS):
                ic = builder.FaultyContour(i)
                status = builder.StripeStatus(ic)
                status_name = getattr(status, "name", str(status))
                if status_name not in statuses:
                    statuses.append(status_name)
                for ie in range(1, builder.NbEdges(ic) + 1):
                    add_edge(builder.Edge(ic, ie))

        nb_faulty_verts = 0
        if hasattr(builder, "NbFaultyVertices"):
            with suppress(*_OCCT_ERRORS):
                nb_faulty_verts = builder.NbFaultyVertices()
        for iv in range(1, nb_faulty_verts + 1):
            with suppress(*_OCCT_ERRORS):
                fv = builder.FaultyVertex(iv)
                for eid in _entity_ids_for_subshape(kernel, base, fv):
                    if (
                        not fallback_edge_ids or eid in fallback_edge_ids
                    ) and eid not in faulty_edge_ids:
                        faulty_edge_ids.append(eid)
        if nb_faulty_verts > 0:
            statuses.append(f"FaultyVertices({nb_faulty_verts})")
    else:
        # BRepFilletAPI_MakeChamfer does not expose NbFaultyContours/StripeStatus.
        nb_contours = 0
        with suppress(*_OCCT_ERRORS):
            nb_contours = builder.NbContours()
        for ic in range(1, nb_contours + 1):
            with suppress(*_OCCT_ERRORS):
                for ie in range(1, builder.NbEdges(ic) + 1):
                    add_edge(builder.Edge(ic, ie))

    if not faulty_edge_ids and fallback_edge_ids:
        faulty_edge_ids = list(dict.fromkeys(fallback_edge_ids))

    parts = [f"{op_name} failed"]
    if statuses:
        parts.append(f"statuses={statuses}")
    if exc is not None:
        detail = str(exc) or type(exc).__name__
        parts.append(f"detail={detail}")
    return KernelError(
        "FILLET_FAILED",
        op_name,
        "; ".join(parts),
        entity_ids=faulty_edge_ids,
    )


def _diagnose_draft_failure(
    kernel: OcctKernel,
    builder: BRepOffsetAPI_DraftAngle,
    base,
    op_name: str,
    fallback_ids: Sequence[int] = (),
    exc: Exception | None = None,
) -> KernelError:
    status_name = "Unknown"
    with suppress(*_OCCT_ERRORS):
        status = builder.Status()
        status_name = getattr(status, "name", str(status))

    problem_ids: list[int] = []
    with suppress(*_OCCT_ERRORS):
        prob = builder.ProblematicShape()
        problem_ids = _entity_ids_for_subshape(kernel, base, prob)

    if not problem_ids and fallback_ids:
        problem_ids = list(dict.fromkeys(fallback_ids))

    parts = [f"{op_name} failed", f"status={status_name}"]
    if exc is not None:
        detail = str(exc) or type(exc).__name__
        parts.append(f"detail={detail}")
    return KernelError(
        "INVALID_INPUT",
        op_name,
        "; ".join(parts),
        entity_ids=problem_ids,
    )


def _validate_closed_solid(result, op_name: str) -> float:
    """Ensure result is a non-null, valid, closed manifold solid with positive volume."""
    if result is None or result.IsNull():
        raise KernelError("SHELL_FAILED", op_name, "Operation produced a null shape")
    if not BRepCheck_Analyzer(result).IsValid():
        raise KernelError("SHELL_FAILED", op_name, "Resulting B-Rep geometry is invalid")
    solids = _subshapes(result, "solid")
    shells = _subshapes(result, "shell")
    if not solids or not shells:
        raise KernelError("SHELL_FAILED", op_name, "Resulting shape contains no solid")
    for shell in shells:
        if not BRep_Tool.IsClosed_s(shell):
            raise KernelError("SHELL_FAILED", op_name, "Resulting shell is not closed")
    ef_map = EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(result, TopAbs_EDGE, TopAbs_FACE, ef_map)
    for i in range(1, ef_map.Extent() + 1):
        edge = TopoDS.Edge(ef_map.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        if ef_map.FindFromIndex(i).Size() != 2:
            raise KernelError(
                "SHELL_FAILED", op_name, "Resulting solid has non-manifold edges"
            )
    volume = float(_props(result, "solid").Mass())
    if not (math.isfinite(volume) and volume > 0):
        raise KernelError(
            "SHELL_FAILED", op_name, f"Resulting solid has non-positive volume ({volume})"
        )
    return volume


def _lookup_ref_face(kernel: OcctKernel, base, ref_face: FaceId, op_name: str):
    try:
        faces = kernel._selection(base, "face", [ref_face])
    except (KeyError, ValueError) as exc:
        raise KernelError(
            "INVALID_INPUT",
            op_name,
            f"Reference face {ref_face} does not belong to target shape",
            entity_ids=[ref_face],
        ) from exc
    return faces[0]


def _verify_edges_on_face(
    edge_ids: Sequence[EdgeId], edges, face, ref_face: FaceId, op_name: str
) -> None:
    face_edges = _subshapes(face, "edge")
    for eid, edge in zip(edge_ids, edges, strict=True):
        if not any(fe.IsSame(edge) for fe in face_edges):
            raise KernelError(
                "INVALID_INPUT",
                op_name,
                f"Edge {eid} does not lie on reference face {ref_face}",
                entity_ids=[eid, ref_face],
            )


def fillet(
    kernel: OcctKernel,
    shape: ShapeId,
    edges: Sequence[EdgeId],
    radius: float,
    *,
    fillet_shape: FilletShape = "rational",
) -> ShapeId:
    shape_enum = _resolve_fillet_shape(fillet_shape, "fillet")
    if (
        isinstance(radius, bool)
        or not isinstance(radius, (int, float))
        or not (math.isfinite(radius) and radius > 0)
    ):
        raise KernelError("FILLET_FAILED", "fillet", "Expected finite positive radius")
    base = kernel._shapes[shape]
    unique_ids = list(dict.fromkeys(edges))
    selected = kernel._selection(base, "edge", unique_ids)
    builder = BRepFilletAPI_MakeFillet(base)
    builder.SetFilletShape(shape_enum)
    for edge in selected:
        builder.Add(float(radius), edge)
    try:
        builder.Build()
    except Exception as exc:
        raise _diagnose_fillet_failure(
            kernel, builder, base, "fillet", unique_ids, exc=exc
        ) from exc
    if (
        not builder.IsDone()
        or builder.NbFaultyContours() > 0
        or builder.NbFaultyVertices() > 0
    ):
        raise _diagnose_fillet_failure(kernel, builder, base, "fillet", unique_ids)
    return kernel._feature(builder, [base], boundary_history=True)


def fillet_variable(
    kernel: OcctKernel,
    shape: ShapeId,
    edge_radii: Sequence[tuple[EdgeId, Sequence[tuple[float, float]]]],
    *,
    fillet_shape: FilletShape = "rational",
) -> ShapeId:
    shape_enum = _resolve_fillet_shape(fillet_shape, "fillet_variable")
    if not edge_radii:
        raise KernelError(
            "INVALID_INPUT", "fillet_variable", "Empty edge_radii selection"
        )
    if shape not in kernel._shapes:
        raise KernelError(
            "INVALID_INPUT", "fillet_variable", f"Unknown shape handle {shape}"
        )
    base = kernel._shapes[shape]

    parsed: list[tuple[EdgeId, object, list[tuple[float, float]]]] = []
    seen_ids: set[EdgeId] = set()
    for edge_id, raw_stations in edge_radii:
        if edge_id in seen_ids:
            raise KernelError(
                "INVALID_INPUT",
                "fillet_variable",
                f"Duplicate edge handle {edge_id} in edge_radii",
                entity_ids=[edge_id],
            )
        seen_ids.add(edge_id)
        try:
            edge = kernel._selection(base, "edge", [edge_id])[0]
        except (KeyError, ValueError) as exc:
            raise KernelError(
                "INVALID_INPUT",
                "fillet_variable",
                f"Edge {edge_id} does not belong to target shape",
                entity_ids=[edge_id],
            ) from exc
        stations = list(raw_stations)
        if len(stations) < 2:
            raise KernelError(
                "INVALID_INPUT",
                "fillet_variable",
                f"Edge {edge_id} requires at least 2 (u_norm, radius) stations",
                entity_ids=[edge_id],
            )
        validated: list[tuple[float, float]] = []
        prev_u = -math.inf
        for u_norm, radius in stations:
            if (
                isinstance(u_norm, bool)
                or isinstance(radius, bool)
                or not isinstance(u_norm, (int, float))
                or not isinstance(radius, (int, float))
                or not (math.isfinite(u_norm) and math.isfinite(radius))
            ):
                raise KernelError(
                    "INVALID_INPUT",
                    "fillet_variable",
                    "Station parameters and radii must be finite numbers",
                    entity_ids=[edge_id],
                )
            u_val, r_val = float(u_norm), float(radius)
            if not (0.0 <= u_val <= 1.0):
                raise KernelError(
                    "INVALID_INPUT",
                    "fillet_variable",
                    f"u_norm={u_val} out of [0.0, 1.0] range",
                    entity_ids=[edge_id],
                )
            if u_val <= prev_u:
                raise KernelError(
                    "INVALID_INPUT",
                    "fillet_variable",
                    "Station u_norm values must be strictly increasing",
                    entity_ids=[edge_id],
                )
            if r_val <= 0.0:
                raise KernelError(
                    "INVALID_INPUT",
                    "fillet_variable",
                    f"Fillet radius must be positive, got {r_val}",
                    entity_ids=[edge_id],
                )
            prev_u = u_val
            validated.append((u_val, r_val))
        # OCCT stretches the supplied station range over the entire edge.
        if validated[0][0] > 0:
            validated.insert(0, (0.0, validated[0][1]))
        if validated[-1][0] < 1:
            validated.append((1.0, validated[-1][1]))
        parsed.append((edge_id, edge, validated))

    builder = BRepFilletAPI_MakeFillet(base)
    builder.SetFilletShape(shape_enum)
    all_edge_ids = [eid for eid, _, _ in parsed]

    for _, edge, stations in parsed:
        if len(stations) == 2:
            builder.Add(stations[0][1], stations[1][1], edge)
        else:
            first_param, last_param = BRep_Tool.Range_s(edge)
            span = last_param - first_param
            u_and_r = Array1_gp_Pnt2d(1, len(stations))
            for idx, (u_norm, radius) in enumerate(stations, 1):
                u_param = first_param + u_norm * span
                u_and_r.SetValue(idx, gp_Pnt2d(u_param, radius))
            builder.Add(u_and_r, edge)

    try:
        builder.Build()
    except Exception as exc:
        raise _diagnose_fillet_failure(
            kernel, builder, base, "fillet_variable", all_edge_ids, exc=exc
        ) from exc
    if (
        not builder.IsDone()
        or builder.NbFaultyContours() > 0
        or builder.NbFaultyVertices() > 0
    ):
        raise _diagnose_fillet_failure(
            kernel, builder, base, "fillet_variable", all_edge_ids
        )
    return kernel._feature(builder, [base], boundary_history=True)


def chamfer(
    kernel: OcctKernel,
    shape: ShapeId,
    edges: Sequence[EdgeId],
    d1: float,
    d2: float | None = None,
    *,
    ref_face: FaceId | None = None,
) -> ShapeId:
    d2_val = d1 if d2 is None else d2
    if (
        isinstance(d1, bool)
        or isinstance(d2_val, bool)
        or not isinstance(d1, (int, float))
        or not isinstance(d2_val, (int, float))
        or not (math.isfinite(d1) and math.isfinite(d2_val) and d1 > 0 and d2_val > 0)
    ):
        raise KernelError(
            "FILLET_FAILED", "chamfer", "Expected finite positive chamfer distances"
        )
    base = kernel._shapes[shape]
    unique_ids = list(dict.fromkeys(edges))
    selected = kernel._selection(base, "edge", unique_ids)

    face = None
    if ref_face is not None:
        face = _lookup_ref_face(kernel, base, ref_face, "chamfer")
        _verify_edges_on_face(unique_ids, selected, face, ref_face, "chamfer")

    builder = BRepFilletAPI_MakeChamfer(base)
    base_faces = None if face is not None or d2 is None else _subshapes(base, "face")
    for edge in selected:
        if face is not None:
            builder.Add(float(d1), float(d2_val), edge, face)
        elif d2 is None:
            builder.Add(float(d1), edge)
        else:
            adj_face = next(
                f
                for f in base_faces
                if any(e.IsSame(edge) for e in _subshapes(f, "edge"))
            )
            builder.Add(float(d1), float(d2), edge, adj_face)

    try:
        builder.Build()
    except Exception as exc:
        raise _diagnose_fillet_failure(
            kernel, builder, base, "chamfer", unique_ids, exc=exc
        ) from exc
    if not builder.IsDone():
        raise _diagnose_fillet_failure(kernel, builder, base, "chamfer", unique_ids)
    return kernel._feature(builder, [base], boundary_history=True)


def chamfer_angle(
    kernel: OcctKernel,
    shape: ShapeId,
    edges: Sequence[EdgeId],
    distance: float,
    angle_rad: float,
    ref_face: FaceId,
) -> ShapeId:
    if (
        isinstance(distance, bool)
        or not isinstance(distance, (int, float))
        or not (math.isfinite(distance) and distance > 0)
    ):
        raise KernelError(
            "INVALID_INPUT",
            "chamfer_angle",
            f"Expected finite positive distance, got {distance!r}",
        )
    if (
        isinstance(angle_rad, bool)
        or not isinstance(angle_rad, (int, float))
        or not (math.isfinite(angle_rad) and 0.0 < angle_rad < math.pi / 2)
    ):
        raise KernelError(
            "INVALID_INPUT",
            "chamfer_angle",
            f"Expected 0 < angle_rad < pi/2, got {angle_rad!r}",
        )
    if shape not in kernel._shapes:
        raise KernelError(
            "INVALID_INPUT", "chamfer_angle", f"Unknown shape handle {shape}"
        )
    if not edges:
        raise KernelError("INVALID_INPUT", "chamfer_angle", "Empty edge selection")

    base = kernel._shapes[shape]
    unique_ids = list(dict.fromkeys(edges))
    try:
        selected = kernel._selection(base, "edge", unique_ids)
    except (KeyError, ValueError) as exc:
        raise KernelError(
            "INVALID_INPUT", "chamfer_angle", str(exc) or "Invalid edge selection"
        ) from exc

    face = _lookup_ref_face(kernel, base, ref_face, "chamfer_angle")
    _verify_edges_on_face(unique_ids, selected, face, ref_face, "chamfer_angle")

    builder = BRepFilletAPI_MakeChamfer(base)
    for edge in selected:
        builder.AddDA(float(distance), float(angle_rad), edge, face)

    try:
        builder.Build()
    except Exception as exc:
        raise _diagnose_fillet_failure(
            kernel, builder, base, "chamfer_angle", unique_ids, exc=exc
        ) from exc
    if not builder.IsDone():
        raise _diagnose_fillet_failure(
            kernel, builder, base, "chamfer_angle", unique_ids
        )
    return kernel._feature(builder, [base], boundary_history=True)


def shell(
    kernel: OcctKernel,
    shape: ShapeId,
    open_faces: Sequence[FaceId],
    thickness: float,
    *,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-5,
) -> ShapeId:
    """Positive wall thickness offsets inward, negative outward."""
    join_enum = _resolve_offset_join(join, "shell")
    tol = _validate_tolerance(tolerance, "shell")
    if (
        isinstance(thickness, bool)
        or not isinstance(thickness, (int, float))
        or not (math.isfinite(thickness) and abs(thickness) > 0)
    ):
        raise KernelError(
            "SHELL_FAILED", "shell", "Expected finite nonzero wall thickness"
        )
    base = kernel._shapes[shape]
    remove = kernel._selection(base, "face", open_faces) if open_faces else []
    if remove:
        builder = BRepOffsetAPI_MakeThickSolid()
        builder.MakeThickSolidByJoin(
            base,
            _shape_list(remove),
            -float(thickness),
            tol,
            BRepOffset_Skin,
            False,
            False,
            join_enum,
        )
    else:
        builder = BRepOffsetAPI_MakeOffsetShape()
        builder.PerformByJoin(
            base,
            -float(thickness),
            tol,
            BRepOffset_Skin,
            False,
            False,
            join_enum,
        )
    if not builder.IsDone():
        raise KernelError("SHELL_FAILED", "shell", "Offset failed")
    result = builder.Shape()
    if result.IsNull():
        raise KernelError("SHELL_FAILED", "shell", "Offset produced a null shape")
    if not remove:
        outer, inner = (base, result) if thickness > 0 else (result, base)
        cut = BRepAlgoAPI_Cut(outer, inner)
        if not cut.IsDone():
            raise KernelError("SHELL_FAILED", "shell", "Cavity cut failed")
        result = cut.Shape()
    volume = _validate_closed_solid(result, "shell")
    if thickness > 0 and volume >= _props(base, "solid").Mass():
        raise KernelError("SHELL_FAILED", "shell", "Offset did not create an inward cavity")
    return kernel._feature(builder, [base], boundary_history=True, result=result)


def offset_3d(
    kernel: OcctKernel,
    shape: ShapeId,
    distance: float,
    *,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-5,
) -> ShapeId:
    join_enum = _resolve_offset_join(join, "offset_3d")
    tol = _validate_tolerance(tolerance, "offset_3d")
    if (
        isinstance(distance, bool)
        or not isinstance(distance, (int, float))
        or not (math.isfinite(distance) and distance != 0.0)
    ):
        raise KernelError(
            "INVALID_INPUT", "offset_3d", "Expected finite nonzero offset distance"
        )
    if shape not in kernel._shapes:
        raise KernelError(
            "INVALID_INPUT", "offset_3d", f"Unknown shape handle {shape}"
        )
    base = kernel._shapes[shape]
    builder = BRepOffsetAPI_MakeOffsetShape()
    try:
        builder.PerformByJoin(
            base,
            float(distance),
            tol,
            BRepOffset_Skin,
            False,
            False,
            join_enum,
        )
    except Exception as exc:
        raise KernelError(
            "SHELL_FAILED", "offset_3d", str(exc) or type(exc).__name__
        ) from exc
    if not builder.IsDone():
        raise KernelError("SHELL_FAILED", "offset_3d", "3D offset did not complete")
    result = builder.Shape()
    volume = _validate_closed_solid(result, "offset_3d")
    if distance < 0 and _subshapes(base, "solid"):
        base_vol = float(_props(base, "solid").Mass())
        if volume >= base_vol:
            raise KernelError(
                "SHELL_FAILED",
                "offset_3d",
                "Negative 3D offset did not shrink solid volume",
            )
    return kernel._feature(builder, [base], boundary_history=True, result=result)


def _thicken_one_sided(base, thickness: float, tol: float, join_enum):
    builder = BRepOffset_MakeOffset()
    builder.Initialize(
        base,
        float(thickness),
        tol,
        BRepOffset_Skin,
        False,
        False,
        join_enum,
        True,
    )
    builder.MakeOffsetShape()
    if not builder.IsDone():
        raise KernelError("SHELL_FAILED", "thicken", "Thickening did not complete")
    result = builder.Shape()
    if result.IsNull():
        raise KernelError("SHELL_FAILED", "thicken", "Thickening produced a null shape")
    return result


def thicken(
    kernel: OcctKernel,
    target: ShapeId | FaceId,
    thickness: float,
    *,
    symmetric: bool = False,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-4,
) -> ShapeId:
    join_enum = _resolve_offset_join(join, "thicken")
    tol = _validate_tolerance(tolerance, "thicken")
    if (
        isinstance(thickness, bool)
        or not isinstance(thickness, (int, float))
        or not (math.isfinite(thickness) and thickness != 0.0)
    ):
        raise KernelError(
            "INVALID_INPUT", "thicken", "Expected finite nonzero thickness"
        )
    if target in kernel._faces:
        base = kernel._faces[target]
    elif target in kernel._shapes:
        base = kernel._shapes[target]
    else:
        raise KernelError(
            "INVALID_INPUT", "thicken", f"Unknown shape or face handle {target}"
        )

    if not symmetric:
        try:
            result = _thicken_one_sided(base, float(thickness), tol, join_enum)
        except KernelError:
            raise
        except Exception as exc:
            raise KernelError(
                "SHELL_FAILED", "thicken", str(exc) or type(exc).__name__
            ) from exc
    else:
        half = float(thickness) / 2.0
        result = None
        # Prefer shifting surface by -thickness/2 and thickening by +thickness for single-solid topology.
        with suppress(KernelError, *_OCCT_ERRORS):
            shifter = BRepOffsetAPI_MakeOffsetShape()
            shifter.PerformByJoin(
                base, -half, tol, BRepOffset_Skin, False, False, join_enum
            )
            if shifter.IsDone() and not shifter.Shape().IsNull():
                candidate = _thicken_one_sided(
                    shifter.Shape(), float(thickness), tol, join_enum
                )
                _validate_closed_solid(candidate, "thicken")
                result = candidate

        if result is None:
            try:
                pos = _thicken_one_sided(base, half, tol, join_enum)
                neg = _thicken_one_sided(base, -half, tol, join_enum)
                fuse = BRepAlgoAPI_Fuse(pos, neg)
                fuse.Build()
                if not fuse.IsDone():
                    raise KernelError(
                        "SHELL_FAILED", "thicken", "Symmetric thicken fuse failed"
                    )
                result = fuse.Shape()
            except KernelError:
                raise
            except Exception as exc:
                raise KernelError(
                    "SHELL_FAILED", "thicken", str(exc) or type(exc).__name__
                ) from exc

    _validate_closed_solid(result, "thicken")
    source_faces = tuple(
        sorted(kernel._register(kernel._faces, f) for f in _subshapes(base, "face"))
    )
    history = (
        {
            kernel._register(kernel._faces, f): source_faces
            for f in _subshapes(result, "face")
        }
        if source_faces
        else None
    )
    return kernel._store(result, history)


def draft(
    kernel: OcctKernel,
    shape: ShapeId,
    faces: Sequence[FaceId],
    pull_dir: Vec3,
    angle_rad: float,
    neutral_plane: Plane,
) -> ShapeId:
    base = kernel._shapes[shape]
    unique_ids = list(dict.fromkeys(faces))
    selected = kernel._selection(base, "face", unique_ids)
    if not (
        not isinstance(angle_rad, bool)
        and isinstance(angle_rad, (int, float))
        and math.isfinite(angle_rad)
    ):
        raise KernelError("INVALID_INPUT", "draft", "Invalid angle")
    plane = gp_Pln(_frame(neutral_plane))
    pull = gp_Dir(*pull_dir)
    builder = BRepOffsetAPI_DraftAngle(base)
    for fid, face in zip(unique_ids, selected, strict=True):
        try:
            builder.Add(face, pull, float(angle_rad), plane)
        except Exception as exc:
            raise _diagnose_draft_failure(
                kernel, builder, base, "draft", [fid], exc=exc
            ) from exc
        if not builder.AddDone():
            raise _diagnose_draft_failure(kernel, builder, base, "draft", [fid])
    try:
        builder.Build()
    except Exception as exc:
        raise _diagnose_draft_failure(
            kernel, builder, base, "draft", unique_ids, exc=exc
        ) from exc
    if not builder.IsDone():
        raise _diagnose_draft_failure(kernel, builder, base, "draft", unique_ids)
    return kernel._feature(builder, [base])


def _extrude_drafted_half(profile, distance: float, draft_angle_rad: float):
    normal = _normal(profile)
    pull_dir = normal if distance > 0 else normal.Reversed()
    surface = BRepAdaptor_Surface(profile)
    plane_origin = surface.Plane().Location()

    prism = BRepPrimAPI_MakePrism(profile, gp_Vec(normal) * distance, True)
    prism.Build()
    if not prism.IsDone():
        raise KernelError("INVALID_INPUT", "extrude", "Prism extrusion failed")
    solid = prism.Shape()
    first_face = prism.FirstShape()
    last_face = prism.LastShape()
    side_faces = [
        f
        for f in _subshapes(solid, "face")
        if not f.IsSame(first_face) and not f.IsSame(last_face)
    ]
    if not side_faces:
        raise KernelError("INVALID_INPUT", "extrude", "No side faces to draft")

    neutral_plane = gp_Pln(plane_origin, pull_dir)
    builder = BRepOffsetAPI_DraftAngle(solid)
    for sf in side_faces:
        builder.Add(sf, pull_dir, float(draft_angle_rad), neutral_plane)
        if not builder.AddDone():
            status = getattr(builder.Status(), "name", str(builder.Status()))
            raise KernelError(
                "INVALID_INPUT",
                "extrude",
                f"Failed to add drafted side face (status={status})",
            )
    builder.Build()
    if not builder.IsDone():
        status = getattr(builder.Status(), "name", str(builder.Status()))
        raise KernelError(
            "INVALID_INPUT",
            "extrude",
            f"Drafted extrude failed (status={status})",
        )
    result = builder.Shape()
    if result.IsNull() or not BRepCheck_Analyzer(result).IsValid():
        raise KernelError(
            "INVALID_INPUT", "extrude", "Drafted extrude produced invalid geometry"
        )
    if not (_props(result, "solid").Mass() > 0):
        raise KernelError(
            "INVALID_INPUT", "extrude", "Drafted extrude collapsed to zero volume"
        )
    return result


def extrude(
    kernel: OcctKernel,
    face: FaceId,
    distance: float,
    symmetric: bool = False,
    *,
    draft_angle_rad: float = 0.0,
) -> ShapeId:
    if (
        isinstance(distance, bool)
        or not isinstance(distance, (int, float))
        or not (math.isfinite(distance) and abs(distance) > 0)
    ):
        raise KernelError(
            "INVALID_INPUT", "extrude", "Expected finite nonzero extrude distance"
        )
    if (
        isinstance(draft_angle_rad, bool)
        or not isinstance(draft_angle_rad, (int, float))
        or not (math.isfinite(draft_angle_rad) and abs(draft_angle_rad) < math.pi / 2)
    ):
        raise KernelError(
            "INVALID_INPUT",
            "extrude",
            f"Expected finite draft_angle_rad in (-pi/2, pi/2), got {draft_angle_rad!r}",
        )

    profile = kernel._faces[face]
    if draft_angle_rad == 0.0:
        vector = gp_Vec(_normal(profile)) * float(distance)
        if symmetric:
            tr = gp_Trsf()
            tr.SetTranslation(vector * (-0.5))
            profile = profile.Moved(TopLoc_Location(tr))
        result = BRepPrimAPI_MakePrism(profile, vector, True).Shape()
    elif not symmetric:
        result = _extrude_drafted_half(profile, float(distance), float(draft_angle_rad))
    else:
        half = float(distance) / 2.0
        pos_half = _extrude_drafted_half(profile, half, float(draft_angle_rad))
        neg_half = _extrude_drafted_half(profile, -half, float(draft_angle_rad))
        fuse = BRepAlgoAPI_Fuse(pos_half, neg_half)
        fuse.Build()
        if not fuse.IsDone():
            raise KernelError(
                "INVALID_INPUT", "extrude", "Symmetric drafted extrude fuse failed"
            )
        result = fuse.Shape()
        if result.IsNull() or not BRepCheck_Analyzer(result).IsValid():
            raise KernelError(
                "INVALID_INPUT",
                "extrude",
                "Symmetric drafted extrude produced invalid geometry",
            )

    return kernel._store(
        result,
        {
            kernel._register(kernel._faces, f): (face,)
            for f in _subshapes(result, "face")
        },
    )
