"""OCCT advanced local dress-up, variable fillets, chamfers, offset, thicken & draft."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeSolid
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
from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_ShapeTolerance, ShapeFix_Solid
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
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
    FallbackRecord,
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
_MIN_RADIUS_RATIO = 0.25
_PROBE_MAX_ITERS = 7


def _bbox_diag(shape) -> float:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        BRepBndLib.Add_s(shape, box)
    lo = box.CornerMin().Coord()
    hi = box.CornerMax().Coord()
    return math.hypot(*(b - a for a, b in zip(lo, hi)))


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


def _is_valid_closed_solid(
    result, *, check_self_inter: bool = False
) -> tuple[bool, float, str]:
    """Non-raising closed manifold solid check returning (ok, volume, reason)."""
    if result is None or result.IsNull():
        return False, 0.0, "Operation produced a null shape"
    if not BRepCheck_Analyzer(result).IsValid():
        return False, 0.0, "Resulting B-Rep geometry is invalid"
    solids = _subshapes(result, "solid")
    shells = _subshapes(result, "shell")
    if not solids or not shells:
        return False, 0.0, "Resulting shape contains no solid"
    for sh in shells:
        if not BRep_Tool.IsClosed_s(sh):
            return False, 0.0, "Resulting shell is not closed"
    ef_map = EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(result, TopAbs_EDGE, TopAbs_FACE, ef_map)
    for i in range(1, ef_map.Extent() + 1):
        edge = TopoDS.Edge(ef_map.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        if ef_map.FindFromIndex(i).Size() != 2:
            return False, 0.0, "Resulting solid has non-manifold edges"
    vs_map = EdgeFaceMap()
    TopExp.MapShapesAndUniqueAncestors_s(result, TopAbs_VERTEX, TopAbs_SHELL, vs_map)
    for i in range(1, vs_map.Extent() + 1):
        if vs_map.FindFromIndex(i).Size() > 1:
            return False, 0.0, "Resulting solid has non-manifold vertex shared by shells"
    from .occt import _has_disconnected_vertex_fan

    if _has_disconnected_vertex_fan(result):
        return False, 0.0, "Resulting solid has non-manifold vertex with disconnected face fan"
    volume = float(_props(result, "solid").Mass())
    if not (math.isfinite(volume) and volume > 0.0):
        return False, 0.0, f"Resulting solid has non-positive volume ({volume})"
    if check_self_inter and _has_self_intersection(result):
        return False, volume, "Self-intersecting geometry detected"
    return True, volume, ""


def _try_limit_tolerance(shape, max_tol: float = 1e-7):
    """Return a tolerance-tightened copy if BRepCheck and self-intersection checks pass."""
    copied = BRepBuilderAPI_Copy(shape, True).Shape()
    st = ShapeFix_ShapeTolerance()
    st.LimitTolerance(copied, 0.0, max_tol)
    ok, _vol, _reason = _is_valid_closed_solid(copied, check_self_inter=True)
    return copied if ok else None


def _promote_closed_shells_to_solid(shape):
    """Convert valid closed manifold shell(s) into a properly oriented solid."""
    shells = _subshapes(shape, "shell")
    if not shells:
        return None
    if not all(BRep_Tool.IsClosed_s(sh) for sh in shells):
        return None
    mk = BRepBuilderAPI_MakeSolid()
    for sh in shells:
        mk.Add(sh)
    if not mk.IsDone():
        return None
    solid = mk.Solid()
    if float(_props(solid, "solid").Mass()) < 0.0:
        sf = ShapeFix_Solid(solid)
        sf.Perform()
        solid = sf.Solid()
        if float(_props(solid, "solid").Mass()) < 0.0:
            solid = TopoDS.Solid(solid.Reversed())
    return solid


def _partition_connected_edges(edges: Sequence) -> list[list]:
    """Partition selected edges into vertex-connected contour groups."""
    if len(edges) <= 1:
        return [list(edges)]
    v_map = ShapeMap()
    adj: dict[int, list[int]] = {}
    edge_verts: list[tuple[int, int]] = []
    for idx, edge in enumerate(edges):
        v1 = TopExp.FirstVertex_s(edge, True)
        v2 = TopExp.LastVertex_s(edge, True)
        i1 = v_map.Add(v1)
        i2 = v_map.Add(v2)
        edge_verts.append((i1, i2))
        adj.setdefault(i1, []).append(idx)
        if i2 != i1:
            adj.setdefault(i2, []).append(idx)
    visited = [False] * len(edges)
    groups: list[list] = []
    for start in range(len(edges)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for vi in edge_verts[cur]:
                for nb in adj.get(vi, ()):
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
        comp.sort()
        groups.append([edges[i] for i in comp])
    return groups


def _edge_signature(edge) -> tuple[str, tuple[float, float, float], float]:
    curve = BRepAdaptor_Curve(edge)
    gtype = curve.GetType().name
    props = _props(edge, "edge")
    c = props.CentreOfMass().Coord()
    return gtype, (float(c[0]), float(c[1]), float(c[2])), float(props.Mass())


def _match_edges_on_shape(target_shape, ref_edges: Sequence, builder=None) -> list:
    """Locate surviving equivalents of ref_edges on target_shape."""
    cand_edges = [
        e for e in _subshapes(target_shape, "edge") if not BRep_Tool.Degenerated_s(e)
    ]
    cand_map = ShapeMap()
    for ce in cand_edges:
        cand_map.Add(ce)

    matched: list = []

    def add_unique(e) -> None:
        if not any(e.IsSame(m) for m in matched):
            matched.append(e)

    unmatched_refs = []
    for ref in ref_edges:
        found = False
        if builder is not None:
            with suppress(*_OCCT_ERRORS):
                mod = builder.Modified(ref)
                for item in mod:
                    for me in _subshapes(item, "edge"):
                        if cand_map.Contains(me):
                            add_unique(me)
                            found = True
        if not found and cand_map.Contains(ref):
            add_unique(ref)
            found = True
        if not found:
            unmatched_refs.append(ref)

    if unmatched_refs and cand_edges:
        cand_sigs = [(ce, *_edge_signature(ce)) for ce in cand_edges]
        for ref in unmatched_refs:
            rg, rc, rlen = _edge_signature(ref)
            best = None
            best_d = 1e-3
            for ce, cg, cc, clen in cand_sigs:
                if cg != rg:
                    continue
                if abs(clen - rlen) > max(1e-3, 0.05 * rlen):
                    continue
                d = math.dist(rc, cc)
                if d < best_d:
                    best_d = d
                    best = ce
            if best is not None:
                add_unique(best)
    return matched


def _match_face_on_shape(target_shape, ref_face, *, history=None, copy_op=None):
    """Locate surviving equivalent of ref_face on target_shape."""
    cand_faces = _subshapes(target_shape, "face")
    cand_map = ShapeMap()
    for cf in cand_faces:
        cand_map.Add(cf)

    probe = ref_face
    if copy_op is not None:
        with suppress(*_OCCT_ERRORS):
            probe = TopoDS.Face(copy_op.ModifiedShape(ref_face))

    if history is not None:
        with suppress(*_OCCT_ERRORS):
            mod = history.Modified(probe)
            for item in mod:
                for mf in _subshapes(item, "face"):
                    if cand_map.Contains(mf):
                        return mf
    if cand_map.Contains(probe):
        return probe
    if cand_map.Contains(ref_face):
        return ref_face

    # Geometric fallback by surface type, normal/axis, and centroid.
    ref_surf = BRepAdaptor_Surface(ref_face)
    ref_type = ref_surf.GetType().name
    ref_c = _props(ref_face, "face").CentreOfMass().Coord()
    best = None
    best_d = math.inf
    for cf in cand_faces:
        if BRepAdaptor_Surface(cf).GetType().name != ref_type:
            continue
        cc = _props(cf, "face").CentreOfMass().Coord()
        d = math.dist(ref_c, cc)
        if d < best_d:
            best_d = d
            best = cf
    return best


def _unify_and_remap_edges(base, selected: Sequence, ref_face=None):
    """Unify same-domain faces/edges on a copy of base and remap selected edges."""
    cp = BRepBuilderAPI_Copy(base, True)
    base_cp = cp.Shape()
    sel_cp = [TopoDS.Edge(cp.ModifiedShape(e)) for e in selected]
    unify = ShapeUpgrade_UnifySameDomain(base_cp, True, True, True)
    unify.Build()
    unified = unify.Shape()
    if unified.IsNull() or not BRepCheck_Analyzer(unified).IsValid():
        return None, [], None
    hist = unify.History()
    u_edges_all = _subshapes(unified, "edge")
    u_edge_map = ShapeMap()
    for ue in u_edges_all:
        u_edge_map.Add(ue)

    remapped: list = []

    def add_unique(e) -> None:
        if not any(e.IsSame(x) for x in remapped):
            remapped.append(e)

    for e in sel_cp:
        mod = hist.Modified(e)
        if mod.Size() > 0:
            for item in mod:
                for ue in _subshapes(item, "edge"):
                    if u_edge_map.Contains(ue):
                        add_unique(ue)
        elif not hist.IsRemoved(e) and u_edge_map.Contains(e):
            add_unique(e)

    new_ref = (
        _match_face_on_shape(unified, ref_face, history=hist, copy_op=cp)
        if ref_face is not None
        else None
    )
    return unified, remapped, new_ref


def _pre_heal_base_and_faces(base, open_faces: Sequence, tol: float = 1e-4):
    """Copy, ShapeFix, and UnifySameDomain base while remapping open_faces."""
    cp = BRepBuilderAPI_Copy(base, True)
    work = cp.Shape()
    mapped_faces = [TopoDS.Face(cp.ModifiedShape(f)) for f in open_faces]

    fixer = ShapeFix_Shape(work)
    fixer.SetPrecision(tol)
    fixer.Perform()
    work = fixer.Shape()
    ctx = fixer.Context()
    if ctx is not None:
        next_faces = []
        for f in mapped_faces:
            with suppress(*_OCCT_ERRORS):
                ap = ctx.Apply(f)
                fs = _subshapes(ap, "face") if ap is not None and not ap.IsNull() else []
                if fs:
                    next_faces.extend(fs)
                    continue
            next_faces.append(f)
        mapped_faces = next_faces

    unify = ShapeUpgrade_UnifySameDomain(work, True, True, True)
    unify.SetLinearTolerance(tol)
    unify.Build()
    unified = unify.Shape()
    if unified.IsNull() or not BRepCheck_Analyzer(unified).IsValid():
        return None, []
    hist = unify.History()
    u_faces = _subshapes(unified, "face")
    u_map = ShapeMap()
    for uf in u_faces:
        u_map.Add(uf)

    final_faces = []
    for f in mapped_faces:
        found = False
        with suppress(*_OCCT_ERRORS):
            mod = hist.Modified(f)
            for item in mod:
                for uf in _subshapes(item, "face"):
                    if u_map.Contains(uf) and not any(uf.IsSame(x) for x in final_faces):
                        final_faces.append(uf)
                        found = True
        if not found and u_map.Contains(f) and not any(f.IsSame(x) for x in final_faces):
            final_faces.append(f)
            found = True
        if not found:
            mf = _match_face_on_shape(unified, f)
            if mf is not None and not any(mf.IsSame(x) for x in final_faces):
                final_faces.append(mf)
    return unified, final_faces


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


def _collect_fillet_diagnostics(
    kernel: OcctKernel,
    builder,
    base,
    fallback_edge_ids: Sequence[EdgeId] = (),
) -> tuple[list[int], list[str]]:
    """Collect failing EdgeIds and OCCT ChFiDS status strings from a fillet/chamfer builder."""
    emap = _edge_index_map(kernel, base)
    faulty_edge_ids: list[int] = []
    statuses: list[str] = []

    def add_edge(edge) -> None:
        if edge is None or edge.IsNull():
            return
        eid = emap.get(kernel._reverse.FindIndex(edge))
        if eid is not None and eid not in faulty_edge_ids:
            faulty_edge_ids.append(eid)

    if builder is not None and hasattr(builder, "NbFaultyContours"):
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
    elif builder is not None:
        nb_contours = 0
        with suppress(*_OCCT_ERRORS):
            nb_contours = builder.NbContours()
        for ic in range(1, nb_contours + 1):
            with suppress(*_OCCT_ERRORS):
                for ie in range(1, builder.NbEdges(ic) + 1):
                    add_edge(builder.Edge(ic, ie))

    if not faulty_edge_ids and fallback_edge_ids:
        faulty_edge_ids = list(dict.fromkeys(fallback_edge_ids))

    return faulty_edge_ids, statuses


def _diagnose_fillet_failure(
    kernel: OcctKernel,
    builder,
    base,
    op_name: str,
    fallback_edge_ids: Sequence[EdgeId] = (),
    exc: Exception | None = None,
    *,
    details: dict | None = None,
    extra_parts: Sequence[str] = (),
) -> KernelError:
    """Inspect OCCT fillet/chamfer fault tables to report exact failing EdgeIds & statuses."""
    faulty_edge_ids, statuses = _collect_fillet_diagnostics(
        kernel, builder, base, fallback_edge_ids
    )
    parts = [f"{op_name} failed"]
    if statuses:
        parts.append(f"statuses={statuses}")
    for extra in extra_parts:
        if extra:
            parts.append(extra)
    if exc is not None:
        detail = str(exc) or type(exc).__name__
        parts.append(f"detail={detail}")

    err_details = dict(details or {})
    err_details.setdefault("faulty_edge_ids", faulty_edge_ids)
    err_details.setdefault("statuses", statuses)
    return KernelError(
        "FILLET_FAILED",
        op_name,
        "; ".join(parts),
        entity_ids=faulty_edge_ids,
        details=err_details,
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


def _validate_closed_solid(
    result, op_name: str, *, check_self_inter: bool = False
) -> float:
    """Ensure result is a non-null, valid, closed manifold solid with positive volume."""
    ok, volume, reason = _is_valid_closed_solid(
        result, check_self_inter=check_self_inter
    )
    if not ok:
        raise KernelError("SHELL_FAILED", op_name, reason)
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


def _try_fillet_build(
    base,
    edges: Sequence,
    radius: float,
    shape_enum,
    *,
    expect_solid: bool,
    check_self_inter: bool = False,
):
    builder = BRepFilletAPI_MakeFillet(base)
    builder.SetFilletShape(shape_enum)
    for edge in edges:
        builder.Add(float(radius), edge)
    exc = None
    try:
        builder.Build()
    except Exception as e:  # noqa: BLE001
        exc = e
        return builder, None, str(e) or type(e).__name__, exc
    if (
        not builder.IsDone()
        or builder.NbFaultyContours() > 0
        or builder.NbFaultyVertices() > 0
    ):
        return builder, None, "fillet builder reported faulty contours/vertices", None
    res = builder.Shape()
    if expect_solid:
        ok, _vol, reason = _is_valid_closed_solid(
            res, check_self_inter=check_self_inter
        )
        if not ok:
            return builder, res, reason, None
    elif res is None or res.IsNull() or not BRepCheck_Analyzer(res).IsValid():
        return builder, res, "Resulting B-Rep geometry is invalid", None
    return builder, res, "", None


def _probe_max_feasible_radius(
    base,
    edges: Sequence,
    requested: float,
    shape_enum,
    *,
    expect_solid: bool,
    max_iters: int = _PROBE_MAX_ITERS,
) -> float | None:
    """Bounded binary search over (0, requested) for the largest succeeding fillet radius."""
    hi = min(float(requested), max(_bbox_diag(base), 1e-3))
    lo = 0.0
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        if mid <= 1e-7:
            break
        _b, res, reason, _exc = _try_fillet_build(
            base, edges, mid, shape_enum, expect_solid=expect_solid
        )
        if res is not None and not reason:
            lo = mid
        else:
            hi = mid
    if lo <= 0.0:
        return None
    # Floor to 6 decimals so the reported radius never exceeds the verified feasible value.
    return math.floor(lo * 1_000_000.0) / 1_000_000.0


def fillet(
    kernel: OcctKernel,
    shape: ShapeId,
    edges: Sequence[EdgeId],
    radius: float,
    *,
    fillet_shape: FilletShape = "rational",
    allow_fallback: bool = True,
    allow_radius_fallback: bool = False,
    min_radius_ratio: float = _MIN_RADIUS_RATIO,
) -> ShapeId:
    shape_enum = _resolve_fillet_shape(fillet_shape, "fillet")
    if (
        isinstance(radius, bool)
        or not isinstance(radius, (int, float))
        or not (math.isfinite(radius) and radius > 0)
    ):
        raise KernelError("FILLET_FAILED", "fillet", "Expected finite positive radius")
    req_r = float(radius)
    base = kernel._shapes[shape]
    unique_ids = list(dict.fromkeys(edges))
    selected = kernel._selection(base, "edge", unique_ids)
    expect_solid = bool(_subshapes(base, "solid"))

    primary_builder, primary_res, primary_reason, primary_exc = _try_fillet_build(
        base, selected, req_r, shape_enum, expect_solid=expect_solid
    )
    if primary_res is not None and not primary_reason:
        return kernel._feature(
            primary_builder, [base], boundary_history=True, result=primary_res
        )

    if allow_fallback:
        # Stage 1: Same-radius shape fallback (rational -> quasi_angular).
        if fillet_shape == "rational":
            qb, qres, qreason, _ = _try_fillet_build(
                base,
                selected,
                req_r,
                ChFi3d_QuasiAngular,
                expect_solid=expect_solid,
                check_self_inter=expect_solid,
            )
            if qres is not None and not qreason:
                kernel._record_fallback(
                    FallbackRecord(
                        op="fillet",
                        strategy="fillet_shape_quasi_angular",
                        reason=primary_reason,
                        original_params={
                            "radius": req_r,
                            "fillet_shape": fillet_shape,
                        },
                        applied_params={
                            "radius": req_r,
                            "fillet_shape": "quasi_angular",
                        },
                        geometry_changed=False,
                    )
                )
                return kernel._feature(
                    qb, [base], boundary_history=True, result=qres
                )

        # Stage 2: Pre-unify same-domain faces/edges and remap edges at exact radius.
        unified, remapped, _ = _unify_and_remap_edges(base, selected)
        if unified is not None and remapped and (
            len(_subshapes(unified, "face")) < len(_subshapes(base, "face"))
            or len(_subshapes(unified, "edge")) < len(_subshapes(base, "edge"))
        ):
            for fs_name, fs_enum in (
                (fillet_shape, shape_enum),
                *(
                    [("quasi_angular", ChFi3d_QuasiAngular)]
                    if fillet_shape == "rational"
                    else []
                ),
            ):
                ub, ures, ureason, _ = _try_fillet_build(
                    unified,
                    remapped,
                    req_r,
                    fs_enum,
                    expect_solid=expect_solid,
                    check_self_inter=expect_solid,
                )
                if ures is not None and not ureason:
                    kernel._record_fallback(
                        FallbackRecord(
                            op="fillet",
                            strategy="pre_unify_same_domain",
                            reason=primary_reason,
                            original_params={
                                "radius": req_r,
                                "fillet_shape": fillet_shape,
                            },
                            applied_params={
                                "radius": req_r,
                                "fillet_shape": fs_name,
                                "unify_same_domain": True,
                            },
                            geometry_changed=False,
                        )
                    )
                    return kernel._feature(
                        ub, [unified], boundary_history=True, result=ures
                    )

        # Stage 3: Sequential disconnected-contour filleting at exact radius.
        groups = _partition_connected_edges(selected)
        if len(groups) >= 2:
            cur_shape = base
            prev_builder = None
            seq_ok = True
            for gi, grp in enumerate(groups):
                grp_edges = (
                    grp
                    if gi == 0
                    else _match_edges_on_shape(cur_shape, grp, builder=prev_builder)
                )
                if not grp_edges:
                    seq_ok = False
                    break
                sb, sres, sreason, _ = _try_fillet_build(
                    cur_shape,
                    grp_edges,
                    req_r,
                    shape_enum,
                    expect_solid=expect_solid,
                    check_self_inter=(gi == len(groups) - 1 and expect_solid),
                )
                if sres is None or sreason:
                    seq_ok = False
                    break
                cur_shape = sres
                prev_builder = sb
            if seq_ok and prev_builder is not None:
                kernel._record_fallback(
                    FallbackRecord(
                        op="fillet",
                        strategy="sequential_contours",
                        reason=primary_reason,
                        original_params={
                            "radius": req_r,
                            "fillet_shape": fillet_shape,
                            "edge_count": len(selected),
                        },
                        applied_params={
                            "radius": req_r,
                            "fillet_shape": fillet_shape,
                            "contour_groups": len(groups),
                        },
                        geometry_changed=False,
                    )
                )
                return kernel._feature(
                    prev_builder, [base], boundary_history=True, result=cur_shape
                )

        # Stage 4: Limit inflated tolerances if primary shape was only flagged self-intersecting.
        if primary_res is not None and expect_solid:
            tightened = _try_limit_tolerance(primary_res, 1e-7)
            if tightened is not None:
                kernel._record_fallback(
                    FallbackRecord(
                        op="fillet",
                        strategy="limit_tolerance",
                        reason=primary_reason,
                        original_params={"radius": req_r, "fillet_shape": fillet_shape},
                        applied_params={
                            "radius": req_r,
                            "fillet_shape": fillet_shape,
                            "max_tolerance": 1e-7,
                        },
                        geometry_changed=False,
                    )
                )
                return kernel._feature(
                    primary_builder, [base], boundary_history=True, result=tightened
                )

    # Probe max feasible radius for actionable diagnostics (and opt-in radius reduction).
    max_r = _probe_max_feasible_radius(
        base, selected, req_r, shape_enum, expect_solid=expect_solid
    )

    if (
        allow_radius_fallback
        and max_r is not None
        and max_r >= req_r * float(min_radius_ratio)
    ):
        applied_r = round(max_r * 0.95, 6)
        if applied_r > 0.0:
            rb, rres, rreason, _ = _try_fillet_build(
                base, selected, applied_r, shape_enum, expect_solid=expect_solid
            )
            if rres is not None and not rreason:
                kernel._record_fallback(
                    FallbackRecord(
                        op="fillet",
                        strategy="radius_reduction",
                        reason=primary_reason,
                        original_params={
                            "radius": req_r,
                            "fillet_shape": fillet_shape,
                        },
                        applied_params={
                            "radius": applied_r,
                            "fillet_shape": fillet_shape,
                            "max_feasible_radius": max_r,
                        },
                        geometry_changed=True,
                    )
                )
                return kernel._feature(
                    rb, [base], boundary_history=True, result=rres
                )

    max_r_str = f"max_feasible_radius={max_r:g} mm" if max_r is not None else "max_feasible_radius=none"
    raise _diagnose_fillet_failure(
        kernel,
        primary_builder,
        base,
        "fillet",
        unique_ids,
        exc=primary_exc,
        details={
            "requested_radius": req_r,
            "max_feasible_radius": max_r,
        },
        extra_parts=[max_r_str],
    )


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


def _try_chamfer_build(
    base,
    edges: Sequence,
    d1: float,
    d2: float | None,
    ref_face,
    *,
    expect_solid: bool,
    check_self_inter: bool = False,
):
    d2_val = d1 if d2 is None else d2
    builder = BRepFilletAPI_MakeChamfer(base)
    base_faces = None if ref_face is not None or d2 is None else _subshapes(base, "face")
    for edge in edges:
        if ref_face is not None:
            builder.Add(float(d1), float(d2_val), edge, ref_face)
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
    except Exception as e:  # noqa: BLE001
        return builder, None, str(e) or type(e).__name__, e
    if not builder.IsDone():
        return builder, None, "chamfer builder did not complete", None
    res = builder.Shape()
    if expect_solid:
        ok, _vol, reason = _is_valid_closed_solid(
            res, check_self_inter=check_self_inter
        )
        if not ok:
            return builder, res, reason, None
    elif res is None or res.IsNull() or not BRepCheck_Analyzer(res).IsValid():
        return builder, res, "Resulting B-Rep geometry is invalid", None
    return builder, res, "", None


def _probe_max_feasible_chamfer(
    base,
    edges: Sequence,
    d1: float,
    d2: float | None,
    ref_face,
    *,
    expect_solid: bool,
    max_iters: int = _PROBE_MAX_ITERS,
) -> float | None:
    """Bounded binary search over (0, d1) scaling (d1, d2) proportionally."""
    diag = max(_bbox_diag(base), 1e-3)
    ratio = 1.0 if d2 is None else (float(d2) / float(d1))
    hi = min(float(d1), diag / max(1.0, ratio))
    lo = 0.0
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        if mid <= 1e-7:
            break
        mid_d2 = None if d2 is None else mid * ratio
        _b, res, reason, _exc = _try_chamfer_build(
            base, edges, mid, mid_d2, ref_face, expect_solid=expect_solid
        )
        if res is not None and not reason:
            lo = mid
        else:
            hi = mid
    if lo <= 0.0:
        return None
    return math.floor(lo * 1_000_000.0) / 1_000_000.0


def chamfer(
    kernel: OcctKernel,
    shape: ShapeId,
    edges: Sequence[EdgeId],
    d1: float,
    d2: float | None = None,
    *,
    ref_face: FaceId | None = None,
    allow_fallback: bool = True,
    allow_radius_fallback: bool = False,
    min_radius_ratio: float = _MIN_RADIUS_RATIO,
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
    req_d1 = float(d1)
    req_d2 = None if d2 is None else float(d2)
    base = kernel._shapes[shape]
    unique_ids = list(dict.fromkeys(edges))
    selected = kernel._selection(base, "edge", unique_ids)

    face = None
    if ref_face is not None:
        face = _lookup_ref_face(kernel, base, ref_face, "chamfer")
        _verify_edges_on_face(unique_ids, selected, face, ref_face, "chamfer")

    expect_solid = bool(_subshapes(base, "solid"))
    primary_builder, primary_res, primary_reason, primary_exc = _try_chamfer_build(
        base,
        selected,
        req_d1,
        req_d2,
        face,
        expect_solid=expect_solid,
        check_self_inter=expect_solid,
    )
    if primary_res is not None and not primary_reason:
        return kernel._feature(
            primary_builder, [base], boundary_history=True, result=primary_res
        )

    orig_params: dict[str, object] = {"d1": req_d1}
    if req_d2 is not None:
        orig_params["d2"] = req_d2

    if allow_fallback:
        # Stage 1: Post-tolerance tightening when chamfer geometry is valid but
        # inflated vertex tolerances trigger self-intersection reports.
        if primary_res is not None and expect_solid:
            tightened = _try_limit_tolerance(primary_res, 1e-7)
            if tightened is not None:
                kernel._record_fallback(
                    FallbackRecord(
                        op="chamfer",
                        strategy="limit_tolerance",
                        reason=primary_reason,
                        original_params=orig_params,
                        applied_params={**orig_params, "max_tolerance": 1e-7},
                        geometry_changed=False,
                    )
                )
                return kernel._feature(
                    primary_builder, [base], boundary_history=True, result=tightened
                )

        # Stage 2: Sequential disconnected-contour chamfering at exact distance(s).
        groups = _partition_connected_edges(selected)
        if len(groups) >= 2:
            cur_shape = base
            cur_ref = face
            prev_builder = None
            seq_ok = True
            tightened_used = False
            for gi, grp in enumerate(groups):
                grp_edges = (
                    grp
                    if gi == 0
                    else _match_edges_on_shape(cur_shape, grp, builder=prev_builder)
                )
                if not grp_edges:
                    seq_ok = False
                    break
                if gi > 0 and cur_ref is not None:
                    cur_ref = _match_face_on_shape(cur_shape, cur_ref)
                    if cur_ref is None:
                        seq_ok = False
                        break
                is_last = gi == len(groups) - 1
                sb, sres, sreason, _ = _try_chamfer_build(
                    cur_shape,
                    grp_edges,
                    req_d1,
                    req_d2,
                    cur_ref,
                    expect_solid=expect_solid,
                    check_self_inter=(is_last and expect_solid),
                )
                if sres is not None and sreason and is_last and expect_solid:
                    tightened = _try_limit_tolerance(sres, 1e-7)
                    if tightened is not None:
                        sres = tightened
                        sreason = ""
                        tightened_used = True
                if sres is None or sreason:
                    seq_ok = False
                    break
                cur_shape = sres
                prev_builder = sb
            if seq_ok and prev_builder is not None:
                applied = {**orig_params, "contour_groups": len(groups)}
                if tightened_used:
                    applied["max_tolerance"] = 1e-7
                kernel._record_fallback(
                    FallbackRecord(
                        op="chamfer",
                        strategy="sequential_contours",
                        reason=primary_reason,
                        original_params=orig_params,
                        applied_params=applied,
                        geometry_changed=False,
                    )
                )
                return kernel._feature(
                    prev_builder, [base], boundary_history=True, result=cur_shape
                )

        # Stage 3: Pre-unify same-domain faces/edges and retry chamfer at exact distance.
        unified, remapped, new_ref = _unify_and_remap_edges(base, selected, ref_face=face)
        if (
            unified is not None
            and remapped
            and (face is None or new_ref is not None)
            and (
                len(_subshapes(unified, "face")) < len(_subshapes(base, "face"))
                or len(_subshapes(unified, "edge")) < len(_subshapes(base, "edge"))
            )
        ):
            ub, ures, ureason, _ = _try_chamfer_build(
                unified,
                remapped,
                req_d1,
                req_d2,
                new_ref,
                expect_solid=expect_solid,
                check_self_inter=expect_solid,
            )
            if ures is not None and not ureason:
                kernel._record_fallback(
                    FallbackRecord(
                        op="chamfer",
                        strategy="pre_unify_same_domain",
                        reason=primary_reason,
                        original_params=orig_params,
                        applied_params={**orig_params, "unify_same_domain": True},
                        geometry_changed=False,
                    )
                )
                return kernel._feature(
                    ub, [unified], boundary_history=True, result=ures
                )

    max_d = _probe_max_feasible_chamfer(
        base, selected, req_d1, req_d2, face, expect_solid=expect_solid
    )

    if (
        allow_radius_fallback
        and max_d is not None
        and max_d >= req_d1 * float(min_radius_ratio)
    ):
        applied_d1 = round(max_d * 0.95, 6)
        applied_d2 = None if req_d2 is None else round(applied_d1 * (req_d2 / req_d1), 6)
        if applied_d1 > 0.0:
            rb, rres, rreason, _ = _try_chamfer_build(
                base, selected, applied_d1, applied_d2, face, expect_solid=expect_solid
            )
            if rres is not None and not rreason:
                applied_params: dict[str, object] = {
                    "d1": applied_d1,
                    "max_feasible_distance": max_d,
                }
                if applied_d2 is not None:
                    applied_params["d2"] = applied_d2
                kernel._record_fallback(
                    FallbackRecord(
                        op="chamfer",
                        strategy="radius_reduction",
                        reason=primary_reason,
                        original_params=orig_params,
                        applied_params=applied_params,
                        geometry_changed=True,
                    )
                )
                return kernel._feature(
                    rb, [base], boundary_history=True, result=rres
                )

    max_d_str = (
        f"max_feasible_distance={max_d:g} mm"
        if max_d is not None
        else "max_feasible_distance=none"
    )
    raise _diagnose_fillet_failure(
        kernel,
        primary_builder,
        base,
        "chamfer",
        unique_ids,
        exc=primary_exc,
        details={
            "requested_distance": req_d1,
            "max_feasible_distance": max_d,
            "max_feasible_radius": max_d,
        },
        extra_parts=[max_d_str],
    )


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


def _try_shell_once(
    base,
    remove: Sequence,
    thickness: float,
    tol: float,
    join_enum,
    *,
    base_volume: float,
    check_self_inter: bool = True,
):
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
        return None, None, "Offset failed"
    result = builder.Shape()
    if result.IsNull():
        return None, None, "Offset produced a null shape"
    if not remove:
        outer, inner = (base, result) if thickness > 0 else (result, base)
        cut = BRepAlgoAPI_Cut(outer, inner)
        if not cut.IsDone():
            return None, None, "Cavity cut failed"
        result = cut.Shape()
    ok, volume, reason = _is_valid_closed_solid(
        result, check_self_inter=check_self_inter
    )
    if not ok:
        return None, None, reason
    if thickness > 0 and volume >= base_volume:
        return None, None, "Offset did not create an inward cavity"
    return builder, result, ""


def shell(
    kernel: OcctKernel,
    shape: ShapeId,
    open_faces: Sequence[FaceId],
    thickness: float,
    *,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-5,
    allow_fallback: bool = True,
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
    base_volume = float(_props(base, "solid").Mass())

    primary_reason = ""
    try:
        builder, result, primary_reason = _try_shell_once(
            base,
            remove,
            float(thickness),
            tol,
            join_enum,
            base_volume=base_volume,
            check_self_inter=True,
        )
        if builder is not None and result is not None:
            return kernel._feature(
                builder, [base], boundary_history=True, result=result
            )
    except _OCCT_ERRORS as exc:
        primary_reason = str(exc) or type(exc).__name__

    if not allow_fallback:
        raise KernelError("SHELL_FAILED", "shell", primary_reason)

    original_params = {
        "thickness": float(thickness),
        "join": join,
        "tolerance": tol,
    }
    attempted = ["primary"]

    # Stage 1a: Tolerance tightening (resolves thin-wall / near-kissing self-intersections).
    for cand_tol in (1e-6, 1e-7):
        if cand_tol >= tol:
            continue
        strat = f"tolerance_tightening_{cand_tol:g}"
        attempted.append(strat)
        with suppress(*_OCCT_ERRORS):
            b, res, _ = _try_shell_once(
                base,
                remove,
                float(thickness),
                cand_tol,
                join_enum,
                base_volume=base_volume,
                check_self_inter=True,
            )
            if b is not None and res is not None:
                kernel._record_fallback(
                    FallbackRecord(
                        op="shell",
                        strategy=strat,
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params={**original_params, "tolerance": cand_tol},
                        geometry_changed=False,
                    )
                )
                return kernel._feature(b, [base], boundary_history=True, result=res)

    # Stage 1b: Tolerance escalation (max(tol * 10, 1e-4), 1e-3).
    esc_tols = []
    for cand_tol in (max(tol * 10.0, 1e-4), 1e-3):
        if cand_tol > tol and cand_tol not in esc_tols:
            esc_tols.append(cand_tol)
    for cand_tol in esc_tols:
        strat = f"tolerance_escalation_{cand_tol:g}"
        attempted.append(strat)
        with suppress(*_OCCT_ERRORS):
            b, res, _ = _try_shell_once(
                base,
                remove,
                float(thickness),
                cand_tol,
                join_enum,
                base_volume=base_volume,
                check_self_inter=True,
            )
            if b is not None and res is not None:
                kernel._record_fallback(
                    FallbackRecord(
                        op="shell",
                        strategy=strat,
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params={**original_params, "tolerance": cand_tol},
                        geometry_changed=False,
                    )
                )
                return kernel._feature(b, [base], boundary_history=True, result=res)

    # Stage 2: Pre-heal + retry at tolerance=max(tol, 1e-4).
    heal_tol = max(tol, 1e-4)
    attempted.append("pre_heal_and_retry")
    with suppress(*_OCCT_ERRORS):
        healed_base, healed_remove = _pre_heal_base_and_faces(
            base, remove, tol=heal_tol
        )
        if healed_base is not None and (not remove or len(healed_remove) > 0):
            b, res, _ = _try_shell_once(
                healed_base,
                healed_remove,
                float(thickness),
                heal_tol,
                join_enum,
                base_volume=base_volume,
                check_self_inter=True,
            )
            if b is not None and res is not None:
                kernel._record_fallback(
                    FallbackRecord(
                        op="shell",
                        strategy="pre_heal_and_retry",
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params={
                            **original_params,
                            "tolerance": heal_tol,
                            "pre_healed": True,
                        },
                        geometry_changed=False,
                    )
                )
                return kernel._feature(
                    b, [healed_base], boundary_history=True, result=res
                )

    # Stage 3: Join-mode fallback ("arc" <-> "intersection"), geometry_changed=True.
    alt_join: OffsetJoin = "intersection" if join == "arc" else "arc"
    alt_tol = max(tol, 1e-4)
    attempted.append(f"join_mode_{alt_join}")
    with suppress(*_OCCT_ERRORS):
        b, res, _ = _try_shell_once(
            base,
            remove,
            float(thickness),
            alt_tol,
            _OFFSET_JOINS[alt_join],
            base_volume=base_volume,
            check_self_inter=True,
        )
        if b is not None and res is not None:
            kernel._record_fallback(
                FallbackRecord(
                    op="shell",
                    strategy="join_mode_fallback",
                    reason=primary_reason,
                    original_params=original_params,
                    applied_params={
                        "thickness": float(thickness),
                        "join": alt_join,
                        "tolerance": alt_tol,
                    },
                    geometry_changed=True,
                )
            )
            return kernel._feature(b, [base], boundary_history=True, result=res)

    raise KernelError(
        "SHELL_FAILED",
        "shell",
        f"Shell failed after strategies {attempted}: {primary_reason}",
    )


def _try_offset_3d_once(
    base,
    distance: float,
    tol: float,
    join_enum,
    *,
    base_volume: float | None,
    promote_shell: bool = False,
    check_self_inter: bool = True,
):
    builder = BRepOffsetAPI_MakeOffsetShape()
    builder.PerformByJoin(
        base,
        float(distance),
        tol,
        BRepOffset_Skin,
        False,
        False,
        join_enum,
    )
    if not builder.IsDone():
        return None, None, "3D offset did not complete", False
    result = builder.Shape()
    promoted = False
    ok, volume, reason = _is_valid_closed_solid(
        result, check_self_inter=check_self_inter
    )
    if (
        not ok
        and promote_shell
        and result is not None
        and not result.IsNull()
        and not _subshapes(result, "solid")
        and _subshapes(result, "shell")
    ):
        cand = _promote_closed_shells_to_solid(result)
        if cand is not None:
            ok2, vol2, reason2 = _is_valid_closed_solid(
                cand, check_self_inter=check_self_inter
            )
            if ok2:
                result = cand
                ok, volume, reason = ok2, vol2, reason2
                promoted = True
    if not ok:
        return None, result, reason, promoted
    if distance < 0 and base_volume is not None and volume >= base_volume:
        return None, result, "Negative 3D offset did not shrink solid volume", promoted
    return builder, result, "", promoted


def offset_3d(
    kernel: OcctKernel,
    shape: ShapeId,
    distance: float,
    *,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-5,
    allow_fallback: bool = True,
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
    base_volume = (
        float(_props(base, "solid").Mass()) if _subshapes(base, "solid") else None
    )

    primary_reason = ""
    primary_raw = None
    primary_builder = None
    try:
        primary_builder, result, primary_reason, _ = _try_offset_3d_once(
            base,
            float(distance),
            tol,
            join_enum,
            base_volume=base_volume,
            promote_shell=False,
            check_self_inter=True,
        )
        if primary_builder is not None and result is not None:
            return kernel._feature(
                primary_builder, [base], boundary_history=True, result=result
            )
        primary_raw = result
    except _OCCT_ERRORS as exc:
        primary_reason = str(exc) or type(exc).__name__

    if not allow_fallback:
        raise KernelError("SHELL_FAILED", "offset_3d", primary_reason)

    original_params = {
        "distance": float(distance),
        "join": join,
        "tolerance": tol,
    }
    attempted = ["primary"]

    # Stage 0: Promote valid closed manifold shell returned by MakeOffsetShape into a solid.
    if (
        primary_raw is not None
        and not primary_raw.IsNull()
        and not _subshapes(primary_raw, "solid")
        and _subshapes(primary_raw, "shell")
    ):
        attempted.append("shell_to_solid")
        with suppress(*_OCCT_ERRORS):
            cand = _promote_closed_shells_to_solid(primary_raw)
            if cand is not None:
                ok, volume, _ = _is_valid_closed_solid(cand, check_self_inter=True)
                if ok and not (
                    distance < 0
                    and base_volume is not None
                    and volume >= base_volume
                ):
                    kernel._record_fallback(
                        FallbackRecord(
                            op="offset_3d",
                            strategy="shell_to_solid",
                            reason=primary_reason,
                            original_params=original_params,
                            applied_params={**original_params, "promote_shell": True},
                            geometry_changed=False,
                        )
                    )
                    return kernel._store(cand)

    # Stage 1: Tolerance tightening and escalation.
    cand_tols = []
    for t in (1e-6, 1e-7, max(tol * 10.0, 1e-4), 1e-3):
        if t != tol and t not in cand_tols:
            cand_tols.append(t)
    for cand_tol in cand_tols:
        kind = "tolerance_tightening" if cand_tol < tol else "tolerance_escalation"
        strat = f"{kind}_{cand_tol:g}"
        attempted.append(strat)
        with suppress(*_OCCT_ERRORS):
            b, res, _, promoted = _try_offset_3d_once(
                base,
                float(distance),
                cand_tol,
                join_enum,
                base_volume=base_volume,
                promote_shell=True,
                check_self_inter=True,
            )
            if b is not None and res is not None:
                applied = {**original_params, "tolerance": cand_tol}
                if promoted:
                    applied["promote_shell"] = True
                kernel._record_fallback(
                    FallbackRecord(
                        op="offset_3d",
                        strategy=strat,
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params=applied,
                        geometry_changed=False,
                    )
                )
                return kernel._feature(b, [base], boundary_history=True, result=res)

    # Stage 2: Pre-heal + retry at tolerance=max(tol, 1e-4).
    heal_tol = max(tol, 1e-4)
    attempted.append("pre_heal_and_retry")
    with suppress(*_OCCT_ERRORS):
        healed_base, _ = _pre_heal_base_and_faces(base, (), tol=heal_tol)
        if healed_base is not None:
            b, res, _, promoted = _try_offset_3d_once(
                healed_base,
                float(distance),
                heal_tol,
                join_enum,
                base_volume=base_volume,
                promote_shell=True,
                check_self_inter=True,
            )
            if b is not None and res is not None:
                applied = {
                    **original_params,
                    "tolerance": heal_tol,
                    "pre_healed": True,
                }
                if promoted:
                    applied["promote_shell"] = True
                kernel._record_fallback(
                    FallbackRecord(
                        op="offset_3d",
                        strategy="pre_heal_and_retry",
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params=applied,
                        geometry_changed=False,
                    )
                )
                return kernel._feature(
                    b, [healed_base], boundary_history=True, result=res
                )

    # Stage 3: Join-mode fallback ("arc" <-> "intersection"), geometry_changed=True.
    alt_join: OffsetJoin = "intersection" if join == "arc" else "arc"
    alt_tol = max(tol, 1e-4)
    attempted.append(f"join_mode_{alt_join}")
    with suppress(*_OCCT_ERRORS):
        b, res, _, promoted = _try_offset_3d_once(
            base,
            float(distance),
            alt_tol,
            _OFFSET_JOINS[alt_join],
            base_volume=base_volume,
            promote_shell=True,
            check_self_inter=True,
        )
        if b is not None and res is not None:
            applied = {
                "distance": float(distance),
                "join": alt_join,
                "tolerance": alt_tol,
            }
            if promoted:
                applied["promote_shell"] = True
            kernel._record_fallback(
                FallbackRecord(
                    op="offset_3d",
                    strategy="join_mode_fallback",
                    reason=primary_reason,
                    original_params=original_params,
                    applied_params=applied,
                    geometry_changed=True,
                )
            )
            return kernel._feature(b, [base], boundary_history=True, result=res)

    raise KernelError(
        "SHELL_FAILED",
        "offset_3d",
        f"3D offset failed after strategies {attempted}: {primary_reason}",
    )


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


def _try_thicken_once(
    base,
    thickness: float,
    symmetric: bool,
    tol: float,
    join_enum,
    *,
    check_self_inter: bool = True,
):
    if not symmetric:
        result = _thicken_one_sided(base, float(thickness), tol, join_enum)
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
                ok, _, _ = _is_valid_closed_solid(
                    candidate, check_self_inter=check_self_inter
                )
                if ok:
                    result = candidate

        if result is None:
            pos = _thicken_one_sided(base, half, tol, join_enum)
            neg = _thicken_one_sided(base, -half, tol, join_enum)
            fuse = BRepAlgoAPI_Fuse(pos, neg)
            fuse.Build()
            if not fuse.IsDone():
                return None, "Symmetric thicken fuse failed"
            result = fuse.Shape()

    ok, _, reason = _is_valid_closed_solid(result, check_self_inter=check_self_inter)
    if not ok:
        return None, reason
    return result, ""


def thicken(
    kernel: OcctKernel,
    target: ShapeId | FaceId,
    thickness: float,
    *,
    symmetric: bool = False,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-4,
    allow_fallback: bool = True,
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

    def _finish(result_shape) -> ShapeId:
        source_faces = tuple(
            sorted(
                kernel._register(kernel._faces, f) for f in _subshapes(base, "face")
            )
        )
        history = (
            {
                kernel._register(kernel._faces, f): source_faces
                for f in _subshapes(result_shape, "face")
            }
            if source_faces
            else None
        )
        return kernel._store(result_shape, history)

    primary_reason = ""
    try:
        result, primary_reason = _try_thicken_once(
            base, float(thickness), symmetric, tol, join_enum, check_self_inter=True
        )
        if result is not None:
            return _finish(result)
    except KernelError as exc:
        primary_reason = exc.message
    except _OCCT_ERRORS as exc:
        primary_reason = str(exc) or type(exc).__name__

    if not allow_fallback:
        raise KernelError("SHELL_FAILED", "thicken", primary_reason)

    original_params = {
        "thickness": float(thickness),
        "symmetric": bool(symmetric),
        "join": join,
        "tolerance": tol,
    }
    attempted = ["primary"]

    # Stage 1: Tolerance escalation (max(tol * 10, 1e-4), 1e-3) + tightening if tol > 1e-6.
    cand_tols = []
    for t in (max(tol * 10.0, 1e-4), 1e-3, 1e-6):
        if t != tol and t not in cand_tols:
            cand_tols.append(t)
    for cand_tol in cand_tols:
        kind = "tolerance_escalation" if cand_tol > tol else "tolerance_tightening"
        strat = f"{kind}_{cand_tol:g}"
        attempted.append(strat)
        with suppress(KernelError, *_OCCT_ERRORS):
            res, _ = _try_thicken_once(
                base,
                float(thickness),
                symmetric,
                cand_tol,
                join_enum,
                check_self_inter=True,
            )
            if res is not None:
                kernel._record_fallback(
                    FallbackRecord(
                        op="thicken",
                        strategy=strat,
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params={**original_params, "tolerance": cand_tol},
                        geometry_changed=False,
                    )
                )
                return _finish(res)

    # Stage 2: Pre-heal + retry at tolerance=max(tol, 1e-4).
    heal_tol = max(tol, 1e-4)
    attempted.append("pre_heal_and_retry")
    with suppress(KernelError, *_OCCT_ERRORS):
        healed_base, _ = _pre_heal_base_and_faces(base, (), tol=heal_tol)
        if healed_base is not None:
            res, _ = _try_thicken_once(
                healed_base,
                float(thickness),
                symmetric,
                heal_tol,
                join_enum,
                check_self_inter=True,
            )
            if res is not None:
                kernel._record_fallback(
                    FallbackRecord(
                        op="thicken",
                        strategy="pre_heal_and_retry",
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params={
                            **original_params,
                            "tolerance": heal_tol,
                            "pre_healed": True,
                        },
                        geometry_changed=False,
                    )
                )
                return _finish(res)

    # Stage 3: Join-mode fallback ("arc" <-> "intersection"), geometry_changed=True.
    alt_join: OffsetJoin = "intersection" if join == "arc" else "arc"
    alt_tol = max(tol, 1e-4)
    attempted.append(f"join_mode_{alt_join}")
    with suppress(KernelError, *_OCCT_ERRORS):
        res, _ = _try_thicken_once(
            base,
            float(thickness),
            symmetric,
            alt_tol,
            _OFFSET_JOINS[alt_join],
            check_self_inter=True,
        )
        if res is not None:
            kernel._record_fallback(
                FallbackRecord(
                    op="thicken",
                    strategy="join_mode_fallback",
                    reason=primary_reason,
                    original_params=original_params,
                    applied_params={
                        "thickness": float(thickness),
                        "symmetric": bool(symmetric),
                        "join": alt_join,
                        "tolerance": alt_tol,
                    },
                    geometry_changed=True,
                )
            )
            return _finish(res)

    raise KernelError(
        "SHELL_FAILED",
        "thicken",
        f"Thickening failed after strategies {attempted}: {primary_reason}",
    )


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
