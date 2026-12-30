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
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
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
    TopAbs_IN,
    TopAbs_OUT,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from ._occt_bop import _advance_lineage_history, _advance_lineage_reshape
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
    return bool(analyzer.HasErrors() or analyzer.HasFaulty())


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
            return (
                False,
                0.0,
                "Resulting solid has non-manifold vertex shared by shells",
            )
    from .occt import _has_disconnected_vertex_fan

    if _has_disconnected_vertex_fan(result):
        return (
            False,
            0.0,
            "Resulting solid has non-manifold vertex with disconnected face fan",
        )
    volume = float(_props(result, "solid").Mass())
    if not (math.isfinite(volume) and volume > 0.0):
        return False, 0.0, f"Resulting solid has non-positive volume ({volume})"
    if check_self_inter and _has_self_intersection(result):
        return False, volume, "Self-intersecting geometry detected"
    return True, volume, ""


def _try_limit_tolerance(shape, max_tol: float = 1e-7):
    """Return (tightened_copy, copy_op) if BRepCheck and self-intersection checks pass."""
    cp = BRepBuilderAPI_Copy(shape, True)
    copied = cp.Shape()
    st = ShapeFix_ShapeTolerance()
    st.LimitTolerance(copied, 0.0, max_tol)
    ok, _vol, _reason = _is_valid_closed_solid(copied, check_self_inter=True)
    return (copied, cp) if ok else (None, None)


def _promote_closed_shells_to_solid(shape):
    """Convert valid closed manifold shell(s) into (oriented_solid, sf_context_or_None)."""
    shells = _subshapes(shape, "shell")
    if not shells:
        return None, None
    if not all(BRep_Tool.IsClosed_s(sh) for sh in shells):
        return None, None
    mk = BRepBuilderAPI_MakeSolid()
    for sh in shells:
        mk.Add(sh)
    if not mk.IsDone():
        return None, None
    solid = mk.Solid()
    sf_ctx = None
    if float(_props(solid, "solid").Mass()) < 0.0:
        sf = ShapeFix_Solid(solid)
        sf.Perform()
        solid = sf.Solid()
        sf_ctx = sf.Context()
        if float(_props(solid, "solid").Mass()) < 0.0:
            solid = TopoDS.Solid(solid.Reversed())
    return solid, sf_ctx


def _init_face_lineage(
    kernel: OcctKernel, base
) -> tuple[dict[int, set[FaceId]], set[FaceId]]:
    """Initialize {shape_map_index: {orig_face_id}} and set of public input FaceIds."""
    lineage: dict[int, set[FaceId]] = {}
    orig_ids: set[FaceId] = set()
    for f in _subshapes(base, "face"):
        fid = FaceId(kernel._register(kernel._faces, f))
        orig_ids.add(fid)
        lineage.setdefault(kernel._reverse.Add(f), set()).add(fid)
    return lineage, orig_ids


def _advance_lineage_copy(
    kernel: OcctKernel,
    prev_shape,
    copy_op: BRepBuilderAPI_Copy,
    copied_shape,
    lineage: dict[int, set[FaceId]],
) -> dict[int, set[FaceId]]:
    next_faces = _subshapes(copied_shape, "face")
    next_indices = {kernel._reverse.Add(f) for f in next_faces}
    updated: dict[int, set[FaceId]] = {}
    for f in _subshapes(prev_shape, "face"):
        anc = lineage.get(kernel._reverse.FindIndex(f))
        if not anc:
            continue
        cf = copy_op.ModifiedShape(f)
        if cf is not None and not cf.IsNull():
            c_idx = kernel._reverse.FindIndex(cf)
            if c_idx in next_indices:
                updated.setdefault(c_idx, set()).update(anc)
                continue
        f_idx = kernel._reverse.FindIndex(f)
        if f_idx in next_indices:
            updated.setdefault(f_idx, set()).update(anc)
    return updated


def _advance_lineage_builder(
    kernel: OcctKernel,
    prev_shape,
    next_shape,
    lineage: dict[int, set[FaceId]],
    builder,
    *,
    boundary_history: bool = True,
) -> dict[int, set[FaceId]]:
    next_faces = _subshapes(next_shape, "face")
    next_indices = {kernel._reverse.Add(f) for f in next_faces}
    updated: dict[int, set[FaceId]] = {}

    def record(item, anc: set[FaceId]) -> None:
        if item.ShapeType() == TopAbs_FACE:
            idx = kernel._reverse.FindIndex(item)
            if idx in next_indices:
                updated.setdefault(idx, set()).update(anc)

    prev_face_anc: dict[int, set[FaceId]] = {}
    for face in _subshapes(prev_shape, "face"):
        f_idx = kernel._reverse.FindIndex(face)
        anc = lineage.get(f_idx)
        if not anc:
            continue
        prev_face_anc[f_idx] = anc
        record(face, anc)
        for item in builder.Modified(face):
            record(item, anc)
        for item in builder.Generated(face):
            record(item, anc)

    if boundary_history:
        for topo_kind in (TopAbs_EDGE, TopAbs_VERTEX):
            ancestors = EdgeFaceMap()
            TopExp.MapShapesAndUniqueAncestors_s(
                prev_shape, topo_kind, TopAbs_FACE, ancestors
            )
            for i in range(1, ancestors.Extent() + 1):
                generated = builder.Generated(ancestors.FindKey(i))
                if generated.IsEmpty():
                    continue
                combined: set[FaceId] = set()
                for inc_face in ancestors.FindFromIndex(i):
                    inc_anc = prev_face_anc.get(kernel._reverse.FindIndex(inc_face))
                    if inc_anc:
                        combined.update(inc_anc)
                if not combined:
                    continue
                for item in generated:
                    record(item, combined)
    return updated


def _commit_with_lineage(
    kernel: OcctKernel,
    result_shape,
    lineage: dict[int, set[FaceId]],
    orig_face_ids: set[FaceId],
) -> ShapeId:
    """Register result_shape and publish verified history containing only public orig_face_ids."""
    out_faces = _subshapes(result_shape, "face")
    if not out_faces:
        raise ValueError("Empty result")
    out_fids: list[int] = []
    history: dict[FaceId, tuple[FaceId, ...]] = {}
    for face in out_faces:
        fid = FaceId(kernel._register(kernel._faces, face))
        out_fids.append(fid)
        anc = lineage.get(kernel._reverse.FindIndex(face))
        if anc:
            if not anc <= orig_face_ids:
                raise ValueError("Intermediate face in feature history")
            history[fid] = tuple(sorted(anc))
    if len(history) != len(out_faces):
        raise ValueError("Incomplete feature ancestry")
    handle = kernel._store(result_shape, history)
    kernel._shape_face_ids[handle] = out_fids
    return handle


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


def _edge_signature(
    edge,
) -> tuple[
    str,
    tuple[float, float, float],
    float,
    tuple[tuple[float, float, float], tuple[float, float, float]],
]:
    curve = BRepAdaptor_Curve(edge)
    gtype = curve.GetType().name
    props = _props(edge, "edge")
    c = props.CentreOfMass().Coord()
    p1 = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge, True)).Coord()
    p2 = BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge, True)).Coord()
    a = (float(p1[0]), float(p1[1]), float(p1[2]))
    b = (float(p2[0]), float(p2[1]), float(p2[2]))
    ends = (a, b) if a <= b else (b, a)
    return gtype, (float(c[0]), float(c[1]), float(c[2])), float(props.Mass()), ends


def _match_edges_on_shape(target_shape, ref_edges: Sequence, builder=None) -> list:
    """Accept only unchanged edges or a unique full-length native image per edge."""
    candidates = _subshapes(target_shape, "edge")
    matched = []
    for ref in ref_edges:
        images = [ref]
        if builder is not None:
            images.extend(builder.Modified(ref))
        hits = [e for e in candidates if any(e.IsSame(img) for img in images)]
        if len(hits) != 1 or any(hits[0].IsSame(e) for e in matched):
            return []
        hit = hits[0]
        if not hit.IsSame(ref):
            kind, center, length, ends = _edge_signature(ref)
            k, c, l_hit, ends_hit = _edge_signature(hit)
            if (
                k != kind
                or max(
                    math.dist(c, center),
                    abs(length - l_hit),
                    *(math.dist(a, b) for a, b in zip(ends, ends_hit)),
                )
                > 1e-7
            ):
                return []
        matched.append(hit)
    return matched


def _all_edges_on_face(edges: Sequence, face) -> bool:
    if face is None:
        return True
    face_edges = _subshapes(face, "edge")
    return all(any(fe.IsSame(e) for fe in face_edges) for e in edges)


def _unify_and_remap_edges(kernel: OcctKernel, base, selected: Sequence, ref_face=None):
    """Unify same-domain faces/edges on a copy of base, preserving selection boundaries & lineage."""
    lineage, orig_face_ids = _init_face_lineage(kernel, base)
    cp = BRepBuilderAPI_Copy(base, True)
    base_cp = cp.Shape()
    lineage = _advance_lineage_copy(kernel, base, cp, base_cp, lineage)

    sel_cp = [TopoDS.Edge(cp.ModifiedShape(e)) for e in selected]
    sel_cp_map = ShapeMap()
    for e in sel_cp:
        sel_cp_map.Add(e)

    all_cp_edges = [
        e for e in _subshapes(base_cp, "edge") if not BRep_Tool.Degenerated_s(e)
    ]

    # Check both directions against native history below. Keeping all mixed
    # vertices would pin coplanar seams between selected boundary segments.
    unify = ShapeUpgrade_UnifySameDomain(base_cp, True, True, True)
    if ref_face is not None:
        ref_cp = TopoDS.Face(cp.ModifiedShape(ref_face))
    else:
        ref_cp = None

    unify.Build()
    unified = unify.Shape()
    if unified.IsNull() or not BRepCheck_Analyzer(unified).IsValid():
        return None, [], None, None, orig_face_ids

    hist = unify.History()
    lineage = _advance_lineage_history(kernel, base_cp, unified, lineage, hist)

    u_edges_all = [
        e for e in _subshapes(unified, "edge") if not BRep_Tool.Degenerated_s(e)
    ]
    u_edge_map = ShapeMap()
    for ue in u_edges_all:
        u_edge_map.Add(ue)

    # Map every copied edge (selected & unselected) to its unified edge(s) to enforce
    # both full selection coverage and strict exclusivity.
    ef_cp = EdgeFaceMap()
    TopExp.MapShapesAndUniqueAncestors_s(base_cp, TopAbs_EDGE, TopAbs_FACE, ef_cp)

    u_faces_all = _subshapes(unified, "face")
    u_face_map = ShapeMap()
    for uf in u_faces_all:
        u_face_map.Add(uf)

    def _face_images(f) -> set[int]:
        imgs: set[int] = set()
        with suppress(*_OCCT_ERRORS):
            for item in hist.Modified(f):
                for uf in _subshapes(item, "face"):
                    if u_face_map.Contains(uf):
                        imgs.add(u_face_map.FindIndex(uf))
            if not imgs and not hist.IsRemoved(f) and u_face_map.Contains(f):
                imgs.add(u_face_map.FindIndex(f))
        return imgs

    expected_length = 0.0
    u_edge_has_unsel: dict[int, bool] = {}
    remapped: list = []

    def add_unique(e) -> None:
        if not any(e.IsSame(x) for x in remapped):
            remapped.append(e)

    for e in all_cp_edges:
        is_sel = bool(sel_cp_map.Contains(e))
        images: list = []
        with suppress(*_OCCT_ERRORS):
            mod = hist.Modified(e)
            for item in mod:
                for ue in _subshapes(item, "edge"):
                    if u_edge_map.Contains(ue):
                        images.append(ue)
        if not images and not hist.IsRemoved(e) and u_edge_map.Contains(e):
            images.append(e)

        if images:
            if is_sel:
                expected_length += _props(e, "edge").Mass()
            for ue in images:
                uidx = u_edge_map.FindIndex(ue)
                if is_sel:
                    add_unique(ue)
                else:
                    u_edge_has_unsel[uidx] = True
        elif is_sel:
            # A selected edge may only disappear if it was an internal coplanar seam
            # whose two incident faces unified into the exact same face.
            if not hist.IsRemoved(e):
                return None, [], None, None, orig_face_ids
            ef_idx = ef_cp.FindIndex(e)
            if not ef_idx:
                return None, [], None, None, orig_face_ids
            inc_faces = [TopoDS.Face(f) for f in ef_cp.FindFromIndex(ef_idx)]
            if len(inc_faces) != 2:
                return None, [], None, None, orig_face_ids
            imgs0 = _face_images(inc_faces[0])
            imgs1 = _face_images(inc_faces[1])
            if not (len(imgs0) == 1 and imgs0 == imgs1):
                return None, [], None, None, orig_face_ids

    if any(BRep_Tool.Degenerated_s(e) for e in sel_cp):
        return None, [], None, None, orig_face_ids
    if not remapped or not math.isclose(
        expected_length, sum(_props(e, "edge").Mass() for e in remapped), abs_tol=1e-7
    ):
        return None, [], None, None, orig_face_ids

    # Reject if any remapped edge absorbed an unselected edge segment.
    for ue in remapped:
        uidx = u_edge_map.FindIndex(ue)
        if u_edge_has_unsel.get(uidx):
            return None, [], None, None, orig_face_ids

    new_ref = None
    if ref_face is not None and ref_cp is not None:
        refs = _face_images(ref_cp)
        if len(refs) != 1:
            return None, [], None, None, orig_face_ids
        new_ref = u_faces_all[refs.pop() - 1]
        if not _all_edges_on_face(remapped, new_ref):
            return None, [], None, None, orig_face_ids

    return unified, remapped, new_ref, lineage, orig_face_ids


def _pre_heal_base_and_faces(
    kernel: OcctKernel, base, open_faces: Sequence, tol: float = 1e-4
):
    """Copy, ShapeFix, and UnifySameDomain base while strictly preserving selection boundaries & lineage."""
    lineage, orig_face_ids = _init_face_lineage(kernel, base)
    selected_orig_ids: set[FaceId] = {
        FaceId(kernel._register(kernel._faces, f)) for f in open_faces
    }
    orig_selected_area = math.fsum(float(_props(f, "face").Mass()) for f in open_faces)

    cp = BRepBuilderAPI_Copy(base, True)
    work = cp.Shape()
    lineage = _advance_lineage_copy(kernel, base, cp, work, lineage)

    prev = work
    fixer = ShapeFix_Shape(work)
    fixer.SetPrecision(tol)
    fixer.Perform()
    work = fixer.Shape()
    lineage = _advance_lineage_reshape(kernel, prev, work, lineage, fixer.Context())

    unify = ShapeUpgrade_UnifySameDomain(work, True, True, True)
    unify.SetLinearTolerance(tol)
    if selected_orig_ids:
        # Preserve edges of selected faces so unification cannot merge selected and unselected patches.
        for f in _subshapes(work, "face"):
            anc = lineage.get(kernel._reverse.FindIndex(f))
            if not anc:
                continue
            has_sel = bool(anc & selected_orig_ids)
            has_unsel = bool(anc - selected_orig_ids)
            if has_sel and has_unsel:
                return None, [], None, orig_face_ids
            if has_sel:
                for edge in _subshapes(f, "edge"):
                    if not BRep_Tool.Degenerated_s(edge):
                        unify.KeepShape(edge)

    prev = work
    unify.Build()
    unified = unify.Shape()
    if unified.IsNull() or not BRepCheck_Analyzer(unified).IsValid():
        return None, [], None, orig_face_ids

    lineage = _advance_lineage_history(kernel, prev, unified, lineage, unify.History())

    if not selected_orig_ids:
        return unified, [], lineage, orig_face_ids

    final_faces = []
    covered_orig: set[FaceId] = set()
    for uf in _subshapes(unified, "face"):
        anc = lineage.get(kernel._reverse.FindIndex(uf))
        if not anc:
            return None, [], None, orig_face_ids
        has_sel = bool(anc & selected_orig_ids)
        has_unsel = bool(anc - selected_orig_ids)
        if has_sel and has_unsel:
            # Unification merged a selected face with an unselected face -> reject stage!
            return None, [], None, orig_face_ids
        if has_sel:
            final_faces.append(uf)
            covered_orig.update(anc)

    # Every original opening face must survive and area must match.
    if not final_faces or covered_orig != selected_orig_ids:
        return None, [], None, orig_face_ids
    new_area = math.fsum(float(_props(f, "face").Mass()) for f in final_faces)
    if abs(new_area - orig_selected_area) > max(1e-9, 1e-10 * orig_selected_area):
        return None, [], None, orig_face_ids

    return unified, final_faces, lineage, orig_face_ids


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
            "INVALID_INPUT",
            op_name,
            f"Expected finite positive tolerance, got {tolerance!r}",
        )
    return float(tolerance)


def _validate_bool(value: object, name: str, op_name: str) -> bool:
    if not isinstance(value, bool):
        raise KernelError(
            "INVALID_INPUT",
            op_name,
            f"Expected bool for {name}, got {type(value).__name__} ({value!r})",
        )
    return value


def _validate_ratio(value: object, name: str, op_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 < value <= 1.0)
    ):
        raise KernelError(
            "INVALID_INPUT",
            op_name,
            f"Expected finite {name} in (0, 1], got {value!r}",
        )
    return float(value)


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
    elif builder is not None and hasattr(builder, "NbContours"):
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
    primary_reason: str = "",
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
    elif primary_reason:
        parts.append(f"reason={primary_reason}")
    for extra in extra_parts:
        if extra:
            parts.append(extra)
    if exc is not None:
        detail = str(exc) or type(exc).__name__
        parts.append(f"detail={detail}")

    err_details = dict(details or {})
    err_details.setdefault("faulty_edge_ids", faulty_edge_ids)
    err_details.setdefault("statuses", statuses)
    if primary_reason:
        err_details.setdefault("reason", primary_reason)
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


def _commit_blend(kernel, builder, base, result, solid):
    handle = kernel._feature(builder, [base], boundary_history=True, result=result)
    # Only cache the exact prototype checks just completed, never a probe
    # or a located/non-unit-scale approximation of the prototype.
    if solid and result.Location().IsIdentity():
        key = kernel._tshape_index(result), result.Orientation()
        kernel._brep_valid_cache[key] = True
        kernel._self_inter_cache[key] = False
    return handle


def _try_fillet_build(
    base,
    edges: Sequence,
    radius: float,
    shape_enum,
    *,
    expect_solid: bool,
    check_self_inter: bool = False,
):
    builder = None
    try:
        builder = BRepFilletAPI_MakeFillet(base)
        builder.SetFilletShape(shape_enum)
        for edge in edges:
            builder.Add(float(radius), edge)
        builder.Build()
        if (
            not builder.IsDone()
            or builder.NbFaultyContours() > 0
            or builder.NbFaultyVertices() > 0
        ):
            return (
                builder,
                None,
                "fillet builder reported faulty contours/vertices",
                None,
            )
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
    except Exception as e:  # noqa: BLE001
        return builder, None, str(e) or type(e).__name__, e


def _probe_max_feasible_radius(
    base,
    edges: Sequence,
    requested: float,
    shape_enum,
    *,
    expect_solid: bool,
    check_self_inter: bool = False,
    max_iters: int = _PROBE_MAX_ITERS,
) -> float | None:
    """Bounded binary search over (0, requested) using the exact same validation predicate."""
    try:
        hi = min(float(requested), max(_bbox_diag(base), 1e-3))
    except Exception:  # noqa: BLE001
        hi = float(requested)
    lo = 0.0
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        if mid <= 1e-7:
            break
        try:
            _b, res, reason, _exc = _try_fillet_build(
                base,
                edges,
                mid,
                shape_enum,
                expect_solid=expect_solid,
                check_self_inter=check_self_inter,
            )
        except Exception:  # noqa: BLE001
            res, reason = None, "probe exception"
        if res is not None and not reason:
            lo = mid
        else:
            hi = mid
    if lo <= 0.0:
        return None
    return lo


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
    """Fillet edges with verified, logged same-radius recovery and opt-in radius reduction.

    Same-radius recovery order (when allow_fallback=True):
      1. fillet_shape_quasi_angular (when fillet_shape='rational')
      2. pre_unify_same_domain (with strict edge coverage/exclusivity and composed history)
      3. sequential_contours (with full edge coverage per group and composed history)
      4. limit_tolerance (post-tighten inflated tolerances with composed copy history)
    Dimensional reduction (only when allow_radius_fallback is True and max_r >= req_r * min_radius_ratio).
    """
    shape_enum = _resolve_fillet_shape(fillet_shape, "fillet")
    fallback_flag = _validate_bool(allow_fallback, "allow_fallback", "fillet")
    radius_fallback_flag = _validate_bool(
        allow_radius_fallback, "allow_radius_fallback", "fillet"
    )
    min_ratio = _validate_ratio(min_radius_ratio, "min_radius_ratio", "fillet")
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
        base,
        selected,
        req_r,
        shape_enum,
        expect_solid=expect_solid,
        check_self_inter=expect_solid,
    )
    if primary_res is not None and not primary_reason:
        try:
            return _commit_blend(
                kernel, primary_builder, base, primary_res, expect_solid
            )
        except _OCCT_ERRORS as exc:
            primary_reason = str(exc) or type(exc).__name__
            primary_exc = exc
            primary_res = None

    attempted = ["primary"]

    if fallback_flag:
        # Stage 1: Same-radius shape fallback (rational -> quasi_angular).
        if fillet_shape == "rational":
            attempted.append("fillet_shape_quasi_angular")
            with suppress(*_OCCT_ERRORS):
                qb, qres, qreason, _ = _try_fillet_build(
                    base,
                    selected,
                    req_r,
                    ChFi3d_QuasiAngular,
                    expect_solid=expect_solid,
                    check_self_inter=expect_solid,
                )
                if qres is not None and not qreason:
                    handle = kernel._feature(
                        qb, [base], boundary_history=True, result=qres
                    )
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
                    return handle

        # Stage 2: Pre-unify same-domain faces/edges and remap edges at exact radius.
        attempted.append("pre_unify_same_domain")
        with suppress(*_OCCT_ERRORS):
            unified, remapped, _, u_lineage, orig_fids = _unify_and_remap_edges(
                kernel, base, selected
            )
            if (
                unified is not None
                and remapped
                and u_lineage is not None
                and (
                    len(_subshapes(unified, "face")) < len(_subshapes(base, "face"))
                    or len(_subshapes(unified, "edge")) < len(_subshapes(base, "edge"))
                )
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
                        final_lin = _advance_lineage_builder(
                            kernel, unified, ures, u_lineage, ub, boundary_history=True
                        )
                        handle = _commit_with_lineage(
                            kernel, ures, final_lin, orig_fids
                        )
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
                        return handle

        # Stage 3: Sequential disconnected-contour filleting at exact radius.
        groups = []
        with suppress(*_OCCT_ERRORS):
            groups = _partition_connected_edges(selected)
        if len(groups) >= 2:
            attempted.append("sequential_contours")
            with suppress(*_OCCT_ERRORS):
                cur_shape = base
                cur_lin, orig_fids = _init_face_lineage(kernel, base)
                prev_builder = None
                seq_ok = True
                for gi, grp in enumerate(groups):
                    grp_edges = grp
                    sb, sres, sreason, _ = _try_fillet_build(
                        cur_shape,
                        grp_edges,
                        req_r,
                        shape_enum,
                        expect_solid=expect_solid,
                        check_self_inter=expect_solid,
                    )
                    if sres is None or sreason:
                        seq_ok = False
                        break
                    cur_lin = _advance_lineage_builder(
                        kernel, cur_shape, sres, cur_lin, sb, boundary_history=True
                    )
                    cur_shape = sres
                    prev_builder = sb
                    for j in range(gi + 1, len(groups)):
                        groups[j] = _match_edges_on_shape(cur_shape, groups[j], sb)
                        if not groups[j]:
                            raise ValueError("Lost selected fillet edge")
                if seq_ok and prev_builder is not None:
                    handle = _commit_with_lineage(kernel, cur_shape, cur_lin, orig_fids)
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
                    return handle

        # Stage 4: Limit inflated tolerances if primary shape was only flagged self-intersecting.
        if primary_res is not None and expect_solid and primary_builder is not None:
            attempted.append("limit_tolerance")
            with suppress(*_OCCT_ERRORS):
                tightened, copy_op = _try_limit_tolerance(primary_res, 1e-7)
                if tightened is not None and copy_op is not None:
                    base_lin, orig_fids = _init_face_lineage(kernel, base)
                    step_lin = _advance_lineage_builder(
                        kernel,
                        base,
                        primary_res,
                        base_lin,
                        primary_builder,
                        boundary_history=True,
                    )
                    final_lin = _advance_lineage_copy(
                        kernel, primary_res, copy_op, tightened, step_lin
                    )
                    handle = _commit_with_lineage(
                        kernel, tightened, final_lin, orig_fids
                    )
                    kernel._record_fallback(
                        FallbackRecord(
                            op="fillet",
                            strategy="limit_tolerance",
                            reason=primary_reason,
                            original_params={
                                "radius": req_r,
                                "fillet_shape": fillet_shape,
                            },
                            applied_params={
                                "radius": req_r,
                                "fillet_shape": fillet_shape,
                                "max_tolerance": 1e-7,
                            },
                            geometry_changed=False,
                        )
                    )
                    return handle

    # Probe max feasible radius using exact same predicate for diagnostics (and opt-in reduction).
    max_r = _probe_max_feasible_radius(
        base,
        selected,
        req_r,
        shape_enum,
        expect_solid=expect_solid,
        check_self_inter=expect_solid,
    )

    if (
        radius_fallback_flag is True
        and max_r is not None
        and max_r >= req_r * min_ratio
    ):
        attempted.append("radius_reduction")
        applied_r = min(max_r, max(req_r * min_ratio, round(max_r * 0.95, 6)))
        with suppress(*_OCCT_ERRORS):
            rb, rres, rreason, _ = _try_fillet_build(
                base,
                selected,
                applied_r,
                shape_enum,
                expect_solid=expect_solid,
                check_self_inter=expect_solid,
            )
            if (rres is None or rreason) and applied_r != max_r:
                applied_r = max_r
                rb, rres, rreason, _ = _try_fillet_build(
                    base,
                    selected,
                    applied_r,
                    shape_enum,
                    expect_solid=expect_solid,
                    check_self_inter=expect_solid,
                )
            if rres is not None and not rreason:
                handle = kernel._feature(rb, [base], boundary_history=True, result=rres)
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
                return handle

    max_r_str = (
        f"max_feasible_radius={max_r} mm"
        if max_r is not None
        else "max_feasible_radius=none"
    )
    raise _diagnose_fillet_failure(
        kernel,
        primary_builder,
        base,
        "fillet",
        unique_ids,
        exc=primary_exc,
        primary_reason=primary_reason,
        details={
            "requested_radius": req_r,
            "max_feasible_radius": max_r,
            "attempted_strategies": attempted,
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
    builder = None
    try:
        d2_val = d1 if d2 is None else d2
        builder = BRepFilletAPI_MakeChamfer(base)
        base_faces = (
            None if ref_face is not None or d2 is None else _subshapes(base, "face")
        )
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
        builder.Build()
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
    except Exception as exc:  # noqa: BLE001
        return builder, None, str(exc) or type(exc).__name__, exc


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
    diag = d1
    with suppress(*_OCCT_ERRORS):
        diag = max(_bbox_diag(base), 1e-3)
    ratio = 1.0 if d2 is None else (float(d2) / float(d1))
    hi = min(float(d1), diag / max(1.0, ratio))
    lo = 0.0
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        if mid <= 1e-7:
            break
        mid_d2 = None if d2 is None else mid * ratio
        try:
            _b, res, reason, _exc = _try_chamfer_build(
                base,
                edges,
                mid,
                mid_d2,
                ref_face,
                expect_solid=expect_solid,
                check_self_inter=expect_solid,
            )
        except Exception:  # noqa: BLE001
            res, reason = None, "probe exception"
        if res is not None and not reason:
            lo = mid
        else:
            hi = mid
    if lo <= 0.0:
        return None
    return lo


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
    _validate_bool(allow_fallback, "allow_fallback", "chamfer")
    _validate_bool(allow_radius_fallback, "allow_radius_fallback", "chamfer")
    min_ratio = _validate_ratio(min_radius_ratio, "min_radius_ratio", "chamfer")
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
        try:
            return _commit_blend(
                kernel, primary_builder, base, primary_res, expect_solid
            )
        except _OCCT_ERRORS as exc:
            primary_reason = str(exc) or type(exc).__name__
            primary_exc = exc
            primary_res = None

    orig_params: dict[str, object] = {"d1": req_d1}
    if req_d2 is not None:
        orig_params["d2"] = req_d2

    attempted = ["primary"]

    def commit(strategy, result, lineage, originals, **params):
        handle = _commit_with_lineage(kernel, result, lineage, originals)
        kernel._record_fallback(
            FallbackRecord(
                "chamfer",
                strategy,
                primary_reason,
                orig_params,
                {**orig_params, **params},
                False,
            )
        )
        return handle

    # Tighten first, then split independent contours, then unify. Without an
    # explicit asymmetric reference, reordering faces could swap d1 and d2.
    if allow_fallback and primary_res is not None and expect_solid:
        attempted.append("limit_tolerance")
        with suppress(*_OCCT_ERRORS):
            tightened, cp = _try_limit_tolerance(primary_res)
            if tightened is not None:
                lin, originals = _init_face_lineage(kernel, base)
                lin = _advance_lineage_builder(
                    kernel, base, primary_res, lin, primary_builder
                )
                lin = _advance_lineage_copy(kernel, primary_res, cp, tightened, lin)
                return commit(
                    "limit_tolerance", tightened, lin, originals, max_tolerance=1e-7
                )

    if allow_fallback and (face is not None or req_d2 is None or req_d2 == req_d1):
        attempted.append("sequential_contours")
        with suppress(*_OCCT_ERRORS):
            groups = _partition_connected_edges(selected)
            if len(groups) >= 2:
                cur = base
                cur_ref = face
                lin, originals = _init_face_lineage(kernel, base)
                params = {"contour_groups": len(groups)}
                for i, group in enumerate(groups):
                    last = i == len(groups) - 1
                    if not _all_edges_on_face(group, cur_ref):
                        break
                    b, res, reason, _ = _try_chamfer_build(
                        cur,
                        group,
                        req_d1,
                        req_d2,
                        cur_ref,
                        expect_solid=expect_solid,
                        check_self_inter=expect_solid,
                    )
                    if res is None:
                        break
                    lin = _advance_lineage_builder(kernel, cur, res, lin, b)
                    if reason:
                        if not last or not expect_solid:
                            break
                        fixed, cp = _try_limit_tolerance(res)
                        if fixed is None:
                            break
                        lin = _advance_lineage_copy(kernel, res, cp, fixed, lin)
                        res = fixed
                        params["max_tolerance"] = 1e-7
                    cur = res
                    if last:
                        return commit(
                            "sequential_contours", cur, lin, originals, **params
                        )
                    for j in range(i + 1, len(groups)):
                        groups[j] = _match_edges_on_shape(cur, groups[j], b)
                        if not groups[j]:
                            raise ValueError("Lost selected chamfer edge")
                    if cur_ref is not None:
                        images = [cur_ref, *b.Modified(cur_ref)]
                        refs = [
                            f
                            for f in _subshapes(cur, "face")
                            if any(f.IsSame(img) for img in images)
                        ]
                        if len(refs) != 1:
                            break
                        cur_ref = refs[0]

        attempted.append("pre_unify_same_domain")
        with suppress(*_OCCT_ERRORS):
            unified, remapped, ref, lin, originals = _unify_and_remap_edges(
                kernel, base, selected, face
            )
            if unified is not None and remapped:
                b, res, reason, _ = _try_chamfer_build(
                    unified,
                    remapped,
                    req_d1,
                    req_d2,
                    ref,
                    expect_solid=expect_solid,
                    check_self_inter=expect_solid,
                )
                if res is not None and not reason:
                    lin = _advance_lineage_builder(kernel, unified, res, lin, b)
                    return commit(
                        "pre_unify_same_domain",
                        res,
                        lin,
                        originals,
                        unify_same_domain=True,
                    )

    max_d = _probe_max_feasible_chamfer(
        base, selected, req_d1, req_d2, face, expect_solid=expect_solid
    )
    ratio = None if req_d2 is None else req_d2 / req_d1
    max_d2 = None if ratio is None or max_d is None else max_d * ratio
    if (
        allow_radius_fallback is True
        and max_d is not None
        and max_d >= req_d1 * min_ratio
    ):
        attempted.append("radius_reduction")
        for applied in dict.fromkeys(
            [min(max_d, max(req_d1 * min_ratio, round(max_d * 0.95, 6))), max_d]
        ):
            with suppress(*_OCCT_ERRORS):
                second = None if ratio is None else applied * ratio
                b, res, reason, _ = _try_chamfer_build(
                    base,
                    selected,
                    applied,
                    second,
                    face,
                    expect_solid=expect_solid,
                    check_self_inter=expect_solid,
                )
                if res is not None and not reason:
                    params = {"d1": applied, "max_feasible_distance": max_d}
                    if second is not None:
                        params.update(d2=second, max_feasible_d2=max_d2)
                    handle = kernel._feature(
                        b, [base], boundary_history=True, result=res
                    )
                    kernel._record_fallback(
                        FallbackRecord(
                            "chamfer",
                            "radius_reduction",
                            primary_reason,
                            orig_params,
                            params,
                            True,
                        )
                    )
                    return handle

    max_d_str = (
        f"max_feasible_distance={max_d} mm"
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
        primary_reason=primary_reason,
        details={
            "attempted_strategies": attempted,
            "requested_d2": req_d2,
            "max_feasible_d2": max_d2,
            "requested_distance": req_d1,
            "max_feasible_distance": max_d,
            "max_feasible_radius": max_d,
        },
        extra_parts=[
            max_d_str,
            f"requested_d2={req_d2}, max_feasible_d2={max_d2}"
            if req_d2 is not None
            else "",
        ],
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
    _resolve_offset_join(join, "shell")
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

    return _offset_attempts(
        kernel, "shell", base, remove, thickness, join, tol, base_volume, allow_fallback
    )


def _try_offset_3d_once(
    base,
    distance: float,
    tol: float,
    join_enum,
    *,
    base_volume: float | None,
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
        return None, None, "3D offset did not complete"
    result = builder.Shape()
    ok, volume, reason = _is_valid_closed_solid(
        result, check_self_inter=check_self_inter
    )
    if ok and distance < 0 and base_volume is not None and volume >= base_volume:
        reason = "Negative 3D offset did not shrink solid volume"
    return builder, result, reason


def _offset_stages(join, tol, thicken=False):
    """Tighten then escalate (thicken escalates first), heal, finally swap join."""
    high = max(tol * 10, 1e-4)
    candidates = (high, 1e-3, 1e-6) if thicken else (1e-6, 1e-7, high, 1e-3)
    for t in dict.fromkeys(candidates):
        if t != tol:
            kind = "tightening" if t < tol else "escalation"
            yield f"tolerance_{kind}_{t:g}", join, t
    yield "pre_heal_and_retry", join, max(tol, 1e-4)
    yield (
        "join_mode_fallback",
        "intersection" if join == "arc" else "arc",
        max(tol, 1e-4),
    )


def _offset_attempts(
    kernel, op, base, remove, value, join, tol, base_volume, allow_fallback
):
    """Promote closed offset shells before changing tolerance. Commit before logging."""
    _validate_bool(allow_fallback, "allow_fallback", op)
    dimension = "thickness" if op == "shell" else "distance"
    original = {dimension: float(value), "join": join, "tolerance": tol}
    failures = {}
    stages = [("primary", join, tol)]
    if allow_fallback:
        stages.extend(_offset_stages(join, tol))
    for stage, mode, t in stages:
        source, openings = base, remove
        applied = {**original, "join": mode, "tolerance": t}
        lineage = None
        context = None
        try:
            if stage == "pre_heal_and_retry":
                source, openings, lineage, originals = _pre_heal_base_and_faces(
                    kernel, base, remove, t
                )
                if source is None:
                    failures[stage] = "Could not preserve selected openings"
                    continue
                applied["pre_healed"] = True
            if op == "shell":
                builder, result, reason = _try_shell_once(
                    source,
                    openings,
                    value,
                    t,
                    _OFFSET_JOINS[mode],
                    base_volume=base_volume,
                )
            else:
                builder, result, reason = _try_offset_3d_once(
                    source, value, t, _OFFSET_JOINS[mode], base_volume=base_volume
                )
                if (
                    allow_fallback
                    and reason
                    and result is not None
                    and not result.IsNull()
                    and not _subshapes(result, "solid")
                    and _subshapes(result, "shell")
                ):
                    if stage == "primary":
                        failures[stage] = reason
                        stage = "shell_to_solid"
                    candidate, context = _promote_closed_shells_to_solid(result)
                    ok, volume, reason = _is_valid_closed_solid(
                        candidate, check_self_inter=True
                    )
                    if (
                        ok
                        and value < 0
                        and base_volume is not None
                        and volume >= base_volume
                    ):
                        reason = "Negative 3D offset did not shrink solid volume"
                    if not reason:
                        applied["promote_shell"] = True
                        result = candidate
            if reason or builder is None or result is None:
                failures[stage] = reason or "No result"
                continue
            if stage == "primary":
                return kernel._feature(
                    builder, [base], boundary_history=True, result=result
                )
            if lineage is None:
                lineage, originals = _init_face_lineage(kernel, base)
            raw = builder.Shape() if context is not None else result
            lineage = _advance_lineage_builder(kernel, source, raw, lineage, builder)
            if context is not None:
                lineage = _advance_lineage_reshape(
                    kernel, raw, result, lineage, context
                )
            handle = _commit_with_lineage(kernel, result, lineage, originals)
        except _OCCT_ERRORS as exc:
            failures[stage] = str(exc) or type(exc).__name__
            continue
        kernel._record_fallback(
            FallbackRecord(
                op, stage, failures["primary"], original, applied, mode != join
            )
        )
        return handle
    raise KernelError(
        "SHELL_FAILED",
        op,
        failures["primary"],
        details={"attempted_strategies": list(failures), "failures": failures},
    )


def offset_3d(
    kernel: OcctKernel,
    shape: ShapeId,
    distance: float,
    *,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-5,
    allow_fallback: bool = True,
) -> ShapeId:
    _resolve_offset_join(join, "offset_3d")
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
        raise KernelError("INVALID_INPUT", "offset_3d", f"Unknown shape handle {shape}")
    base = kernel._shapes[shape]
    base_volume = (
        float(_props(base, "solid").Mass()) if _subshapes(base, "solid") else None
    )

    return _offset_attempts(
        kernel, "offset_3d", base, [], distance, join, tol, base_volume, allow_fallback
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
    return builder


def _symmetric_material(base, result, half):
    """Test both sides of each original trimmed face, inside and beyond the wall."""
    from ._occt_bop import _sample_face_interior_points

    classifier = BRepClass3d_SolidClassifier(result)
    for face in _subshapes(base, "face"):
        samples = _sample_face_interior_points(face, max_pts=2)
        if not samples:
            return False
        for pt, u, v in samples:
            props = BRepLProp_SLProps(BRepAdaptor_Surface(face), u, v, 1, 1e-7)
            if not props.IsNormalDefined():
                return False
            normal = gp_Vec(props.Normal())
            delta = min(abs(half) * 0.1, 1e-5)
            for side in (-1, 1):
                for offset, state in ((-delta, TopAbs_IN), (delta, TopAbs_OUT)):
                    probe = pt.Translated(
                        normal.Multiplied(side * (abs(half) + offset))
                    )
                    classifier.Perform(probe, min(1e-7, delta / 4))
                    if classifier.State() != state:
                        return False
    return True


def _thicken_lineage(kernel, base, lineage, builder):
    """OCCT reports the offset edge rather than the wall joining the pair."""
    result = builder.Shape()
    history = _advance_lineage_builder(kernel, base, result, lineage, builder)
    owners = EdgeFaceMap()
    TopExp.MapShapesAndUniqueAncestors_s(result, TopAbs_EDGE, TopAbs_FACE, owners)
    for face in _subshapes(base, "face"):
        parents = lineage.get(kernel._reverse.FindIndex(face))
        if not parents:
            continue
        for edge in _subshapes(face, "edge"):
            if not owners.Contains(edge):
                continue
            images = [
                e for e in builder.Generated(edge) if e.ShapeType() == TopAbs_EDGE
            ]
            for neighbor in owners.FindFromKey(edge):
                if any(
                    e.IsSame(image)
                    for e in _subshapes(neighbor, "edge")
                    for image in images
                ):
                    history.setdefault(kernel._reverse.Add(neighbor), set()).update(
                        parents
                    )
    return history


def _try_thicken_once(
    kernel, base, lineage, thickness, symmetric, tol, join_enum, *, fuse_halves=False
):
    half = thickness / 2
    if fuse_halves:
        halves = []
        history = {}
        for distance in (half, -half):
            side = _thicken_one_sided(base, distance, tol, join_enum)
            halves.append(side.Shape())
            history.update(_thicken_lineage(kernel, base, lineage, side))
        fuse = BRepAlgoAPI_Fuse(*halves)
        if not fuse.IsDone():
            raise ValueError("Symmetric thicken fuse failed")
        result = fuse.Shape()
        final = {}
        for shape in halves:
            for key, ids in _advance_lineage_builder(
                kernel, shape, result, history, fuse
            ).items():
                final.setdefault(key, set()).update(ids)
        return result, final
    if symmetric:
        shift = BRepOffsetAPI_MakeOffsetShape()
        shift.PerformByJoin(base, -half, tol, BRepOffset_Skin, False, False, join_enum)
        if not shift.IsDone() or shift.Shape().IsNull():
            raise ValueError("Symmetric surface shift failed")
        lineage = _advance_lineage_builder(kernel, base, shift.Shape(), lineage, shift)
        base = shift.Shape()
    builder = _thicken_one_sided(base, thickness, tol, join_enum)
    result = builder.Shape()
    return result, _thicken_lineage(kernel, base, lineage, builder)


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
    _resolve_offset_join(join, "thicken")
    _validate_bool(allow_fallback, "allow_fallback", "thicken")
    _validate_bool(symmetric, "symmetric", "thicken")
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

    original = {
        "thickness": float(thickness),
        "symmetric": symmetric,
        "join": join,
        "tolerance": tol,
    }
    initial, originals = _init_face_lineage(kernel, base)
    failures = {}
    stages = [("primary", join, tol)]
    if allow_fallback:
        stages.extend(_offset_stages(join, tol, thicken=True))
    for stage, mode, t in stages:
        # Shifted construction first, then independently gated half offsets.
        for fuse in (False, True) if symmetric and allow_fallback else (False,):
            strategy = "symmetric_fuse" if fuse and stage == "primary" else stage
            action = (
                strategy
                if not fuse or stage == "primary"
                else stage + "+symmetric_fuse"
            )
            applied = {**original, "join": mode, "tolerance": t}
            source, lin = base, initial
            try:
                if stage == "pre_heal_and_retry":
                    source, _, lin, _ = _pre_heal_base_and_faces(kernel, base, [], t)
                    if source is None:
                        raise ValueError("Surface healing failed")
                    applied["pre_healed"] = True
                result, history = _try_thicken_once(
                    kernel,
                    source,
                    lin,
                    float(thickness),
                    symmetric,
                    t,
                    _OFFSET_JOINS[mode],
                    fuse_halves=fuse,
                )
                ok, _, reason = _is_valid_closed_solid(result, check_self_inter=True)
                if not ok:
                    raise ValueError(reason)
                if symmetric:
                    applied["construction"] = "symmetric_fuse" if fuse else "shifted"
                    if not _symmetric_material(base, result, thickness / 2):
                        raise ValueError("Symmetric thickness mismatch")
                handle = _commit_with_lineage(kernel, result, history, originals)
            except (KernelError, *_OCCT_ERRORS) as exc:
                failures[action] = str(exc) or type(exc).__name__
                continue
            if strategy != "primary":
                kernel._record_fallback(
                    FallbackRecord(
                        "thicken",
                        strategy,
                        failures["primary"],
                        original,
                        applied,
                        mode != join,
                    )
                )
            return handle
    raise KernelError(
        "SHELL_FAILED",
        "thicken",
        failures["primary"],
        details={"attempted_strategies": list(failures), "failures": failures},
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
