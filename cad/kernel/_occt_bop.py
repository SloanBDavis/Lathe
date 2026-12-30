"""OCCT fuzzy booleans, general splitter, sectioning, projection, imprint, cylindrical wrap, healing & defeaturing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import suppress
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import (
    BOPAlgo_ArgumentAnalyzer,
    BOPAlgo_GlueFull,
    BOPAlgo_GlueOff,
    BOPAlgo_GlueShift,
)
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import (
    BRepAlgoAPI_Common,
    BRepAlgoAPI_Cut,
    BRepAlgoAPI_Defeaturing,
    BRepAlgoAPI_Fuse,
    BRepAlgoAPI_Section,
    BRepAlgoAPI_Splitter,
)
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_NoError, BRepCheck_Shell
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Skin
from OCP.BRepOffsetAPI import BRepOffsetAPI_NormalProjection
from OCP.BRepProj import BRepProj_Projection
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.collections import (
    Array1_double,
    Array1_gp_Pnt2d,
    Array1_gp_Vec2d,
    HArray1_bool,
    HArray1_gp_Pnt2d,
    HSequence_TopoDS_Shape,
    List_TopoDS_Shape,
)
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap,
)
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.GCPnts import GCPnts_TangentialDeflection
from OCP.Geom import Geom_CylindricalSurface, Geom_Line, Geom_TrimmedCurve
from OCP.Geom2d import (
    Geom2d_BezierCurve,
    Geom2d_Ellipse,
    Geom2d_Line,
    Geom2d_TrimmedCurve,
)
from OCP.Geom2dAPI import Geom2dAPI_Interpolate, Geom2dAPI_PointsToBSpline
from OCP.Geom2dConvert import Geom2dConvert
from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_C2
from OCP.GeomAPI import GeomAPI_ExtremaCurveCurve, GeomAPI_ProjectPointOnCurve
from OCP.gp import gp_Ax2d, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Vec2d
from OCP.GProp import GProp_GProps
from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCP.ShapeFix import (
    ShapeFix_Face,
    ShapeFix_FixSmallFace,
    ShapeFix_Shape,
    ShapeFix_Solid,
)
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.Standard import Standard_Failure
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shell

from . import _occt_surfaces
from .protocol import (
    Arc2D,
    BBox,
    Bezier2D,
    Circle2D,
    Curve2D,
    Ellipse2D,
    FaceId,
    FallbackRecord,
    GlueMode,
    KernelError,
    Line2D,
    Plane,
    SectionResult,
    ShapeId,
    Spline2D,
    Vec3,
    WireId,
)

if TYPE_CHECKING:
    from .occt import OcctKernel

_TYPES = {
    "face": (TopAbs_FACE, TopoDS.Face),
    "edge": (TopAbs_EDGE, TopoDS.Edge),
    "solid": (TopAbs_SOLID, TopoDS.Solid),
    "shell": (TopAbs_SHELL, TopoDS.Shell),
    "wire": (TopAbs_WIRE, TopoDS.Wire),
}

_GLUE_MODES = {
    "off": BOPAlgo_GlueOff,
    "shift": BOPAlgo_GlueShift,
    "full": BOPAlgo_GlueFull,
}

_BOOLEAN_BUILDERS = {
    "union": BRepAlgoAPI_Fuse,
    "cut": BRepAlgoAPI_Cut,
    "intersect": BRepAlgoAPI_Common,
}

_OCCT_ERRORS = (ValueError, RuntimeError, Standard_Failure)
_BOOLEAN_FUZZY_STAGES = (1e-5, 1e-4, 1e-3)


def _require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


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


def _bbox(shape) -> BBox:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        BRepBndLib.Add_s(shape, box)
    return BBox(box.CornerMin().Coord(), box.CornerMax().Coord())


def _props(shape, kind: str) -> GProp_GProps:
    props = GProp_GProps()
    {
        "solid": BRepGProp.VolumeProperties_s,
        "face": BRepGProp.SurfaceProperties_s,
        "edge": BRepGProp.LinearProperties_s,
    }[kind](shape, props)
    return props


def _frame(plane: Plane) -> gp_Ax3:
    _require(
        np.isfinite([plane.origin, plane.normal, plane.x_dir]).all(), "Invalid plane"
    )
    return gp_Ax3(gp_Pnt(*plane.origin), gp_Dir(*plane.normal), gp_Dir(*plane.x_dir))


def _normal(face):
    surface = BRepAdaptor_Surface(face)
    _require(surface.GetType().name == "GeomAbs_Plane", "Planar face required")
    axes = surface.Plane().Position()
    normal = axes.Direction()
    if axes.Direct() == (face.Orientation() == TopAbs_REVERSED):
        normal.Reverse()
    return normal


def _validate_fuzzy_tol(fuzzy_tol: float, op_name: str) -> float:
    if (
        isinstance(fuzzy_tol, bool)
        or not isinstance(fuzzy_tol, (int, float))
        or not math.isfinite(fuzzy_tol)
        or fuzzy_tol < 0.0
    ):
        raise KernelError(
            "INVALID_INPUT",
            op_name,
            f"Expected finite non-negative fuzzy_tol, got {fuzzy_tol!r}",
        )
    return float(fuzzy_tol)


def _validate_positive_float(value: float, name: str, op_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise KernelError(
            "INVALID_INPUT",
            op_name,
            f"Expected finite positive {name}, got {value!r}",
        )
    return float(value)


def _validate_glue(glue: GlueMode, op_name: str):
    if glue not in _GLUE_MODES:
        raise KernelError(
            "INVALID_INPUT",
            op_name,
            f"Unsupported glue mode {glue!r}; expected one of {tuple(_GLUE_MODES)}",
        )
    return _GLUE_MODES[glue]


def _plane_face_for_target(plane: Plane, target_shape):
    frame = _frame(plane)
    bounds = _bbox(target_shape)
    ox, oy, oz = frame.Location().Coord()
    ux, uy, uz = frame.XDirection().Coord()
    vx, vy, vz = frame.YDirection().Coord()

    xs = (bounds.min_pt[0], bounds.max_pt[0])
    ys = (bounds.min_pt[1], bounds.max_pt[1])
    zs = (bounds.min_pt[2], bounds.max_pt[2])
    us = []
    vs = []
    for x in xs:
        for y in ys:
            for z in zs:
                dx, dy, dz = x - ox, y - oy, z - oz
                us.append(dx * ux + dy * uy + dz * uz)
                vs.append(dx * vx + dy * vy + dz * vz)
    pad = max(math.hypot(*bounds.size), 10.0)
    builder = BRepBuilderAPI_MakeFace(
        gp_Pln(frame),
        min(us) - pad,
        max(us) + pad,
        min(vs) - pad,
        max(vs) + pad,
    )
    _require(builder.IsDone(), "Failed to build splitting plane face")
    return builder.Face()


def _connect_edges_to_wires(shape, tol: float = 1e-6) -> list:
    edges = [
        e for e in _subshapes(shape, "edge") if not BRep_Tool.Degenerated_s(e)
    ]
    if not edges:
        return []
    seq = HSequence_TopoDS_Shape()
    for edge in edges:
        seq.Append(edge)
    connected = ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(seq, tol, False)
    return [
        TopoDS.Wire(connected.Value(i)) for i in range(1, connected.Length() + 1)
    ]


def _discretize_wire(wire, deflection: float) -> tuple[Vec3, ...]:
    points: list[Vec3] = []
    explorer = BRepTools_WireExplorer(wire)
    while explorer.More():
        edge = explorer.Current()
        explorer.Next()
        if BRep_Tool.Degenerated_s(edge):
            continue
        poly = GCPnts_TangentialDeflection(BRepAdaptor_Curve(edge), 0.25, deflection)
        if poly.NbPoints() < 2:
            continue
        edge_pts = [
            tuple(float(c) for c in poly.Value(i).Coord())
            for i in range(1, poly.NbPoints() + 1)
        ]
        if edge.Orientation() == TopAbs_REVERSED:
            edge_pts.reverse()
        if points and math.dist(points[-1], edge_pts[0]) < 1e-7:
            points.extend(edge_pts[1:])
        else:
            points.extend(edge_pts)
    return tuple(points)


def _wire_sample_point(wire) -> gp_Pnt | None:
    for edge in _subshapes(wire, "edge"):
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        mid = 0.5 * (curve.FirstParameter() + curve.LastParameter())
        return curve.Value(mid)
    return None


def _planar_section_area(wires: Sequence, plane: Plane) -> float | None:
    closed_wires = [w for w in wires if BRep_Tool.IsClosed_s(w)]
    if not closed_wires:
        return None
    frame = _frame(plane)
    pln = gp_Pln(frame)
    plane_normal = frame.Direction()

    faces = []
    areas = []
    samples = []
    for wire in closed_wires:
        builder = BRepBuilderAPI_MakeFace(pln, wire, True)
        if not builder.IsDone():
            continue
        face = builder.Face()
        if _normal(face).Dot(plane_normal) < 0:
            rev = BRepBuilderAPI_MakeFace(pln, TopoDS.Wire(wire.Reversed()), True)
            if rev.IsDone():
                face = rev.Face()
        if not BRepCheck_Analyzer(face).IsValid():
            fixer = ShapeFix_Face(face)
            fixer.Perform()
            face = fixer.Face()
        area = float(_props(face, "face").Mass())
        if area > 0.0:
            faces.append(face)
            areas.append(area)
            samples.append(_wire_sample_point(wire))

    if not faces:
        return None

    total = 0.0
    for i, area in enumerate(areas):
        depth = 0
        pt = samples[i]
        if pt is not None:
            for j, other_face in enumerate(faces):
                if i == j:
                    continue
                clf = BRepClass_FaceClassifier(other_face, pt, 1e-6)
                if clf.State() == TopAbs_IN:
                    depth += 1
        total += area if depth % 2 == 0 else -area
    return float(max(0.0, total))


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


def _check_boolean_shape(
    shape,
    expect_solid: bool,
    *,
    require_manifold: bool = False,
    check_self_inter: bool = False,
) -> tuple[bool, str]:
    if shape is None or shape.IsNull():
        return False, "Empty result"
    faces = _subshapes(shape, "face")
    if not faces:
        return False, "Empty result"
    if not BRepCheck_Analyzer(shape).IsValid():
        return False, "Invalid B-Rep topology or geometry"
    if expect_solid:
        solids = _subshapes(shape, "solid")
        shells = _subshapes(shape, "shell")
        if not solids or not shells:
            return False, "Boolean produced no valid solid"
        if TopExp_Explorer(shape, TopAbs_FACE, TopAbs_SHELL).More():
            return False, "Boolean produced face outside a shell"
        for shell in shells:
            if not BRep_Tool.IsClosed_s(shell):
                return False, "Boolean produced open shell"
        if require_manifold:
            ef_map = EdgeFaceMap()
            TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)
            for i in range(1, ef_map.Extent() + 1):
                edge = TopoDS.Edge(ef_map.FindKey(i))
                if BRep_Tool.Degenerated_s(edge):
                    continue
                if ef_map.FindFromIndex(i).Size() != 2:
                    return False, "Boolean produced non-manifold edges"
        total_vol = 0.0
        for solid in solids:
            vol = float(_props(solid, "solid").Mass())
            if not (math.isfinite(vol) and vol > 0.0):
                return False, f"Boolean produced non-positive solid volume ({vol})"
            total_vol += vol
        if not (math.isfinite(total_vol) and total_vol > 0.0):
            return False, "Boolean produced non-positive volume"
        if check_self_inter and _has_self_intersection(shape):
            return False, "Self-intersecting geometry detected"
    return True, ""


def _run_boolean_once(
    op: Literal["union", "cut", "intersect"],
    base,
    cutters: Sequence,
    *,
    fuzzy_tol: float,
    glue_enum,
    simplify: bool,
    expect_solid: bool,
    require_manifold: bool = False,
    check_self_inter: bool = False,
):
    builder = _BOOLEAN_BUILDERS[op]()
    builder.SetNonDestructive(True)
    builder.SetRunParallel(True)
    builder.SetGlue(glue_enum)
    if fuzzy_tol > 0.0:
        builder.SetFuzzyValue(fuzzy_tol)
    builder.SetArguments(_shape_list([base]))
    builder.SetTools(_shape_list(cutters))
    builder.Build()
    if not builder.IsDone():
        return None, None, "Boolean operation did not complete"
    if simplify:
        builder.SimplifyResult(True, True, 1e-5)
    result = builder.Shape()
    ok, reason = _check_boolean_shape(
        result,
        expect_solid,
        require_manifold=require_manifold,
        check_self_inter=check_self_inter,
    )
    if not ok:
        return builder, result, reason
    return builder, result, ""


def _pre_heal_for_boolean(
    kernel: OcctKernel, shape, tol: float = 1e-4
) -> tuple[object, dict[int, set[FaceId]]]:
    """Return a healed copy of shape along with {healed_face_index: orig_face_ids}."""
    orig_faces = _subshapes(shape, "face")
    lineage: dict[int, set[FaceId]] = {}
    for f in orig_faces:
        fid = FaceId(kernel._register(kernel._faces, f))
        lineage.setdefault(kernel._reverse.Add(f), set()).add(fid)

    work = BRepBuilderAPI_Copy(shape, True).Shape()
    # Map copied faces back to original lineage by positional order / geometric match.
    copied_faces = _subshapes(work, "face")
    if len(copied_faces) == len(orig_faces):
        copied_lineage: dict[int, set[FaceId]] = {}
        for cf, of in zip(copied_faces, orig_faces, strict=True):
            anc = lineage.get(kernel._reverse.FindIndex(of))
            if anc:
                copied_lineage.setdefault(kernel._reverse.Add(cf), set()).update(anc)
        lineage = copied_lineage

    prev = work
    fixer = ShapeFix_Shape(work)
    fixer.SetPrecision(tol)
    fixer.Perform()
    work = fixer.Shape()
    lineage = _advance_lineage_reshape(kernel, prev, work, lineage, fixer.Context())

    prev = work
    unify = ShapeUpgrade_UnifySameDomain(work, True, True, True)
    unify.SetLinearTolerance(tol)
    unify.Build()
    work = unify.Shape()
    lineage = _advance_lineage_history(kernel, prev, work, lineage, unify.History())
    return work, lineage


def _compose_boolean_history(
    kernel: OcctKernel,
    builder,
    result,
    healed_sources: Sequence[tuple[object, dict[int, set[FaceId]]]],
) -> dict[FaceId, tuple[FaceId, ...]]:
    faces = _subshapes(result, "face")
    output: dict[FaceId, set[FaceId]] = {
        FaceId(kernel._register(kernel._faces, f)): set() for f in faces
    }
    by_index = {kernel._reverse.FindIndex(kernel._faces[h]): h for h in output}

    def record(item, ancestors: set[FaceId]) -> None:
        if item.ShapeType() == TopAbs_FACE:
            dest = by_index.get(kernel._reverse.FindIndex(item))
            if dest is not None:
                output[dest].update(ancestors)

    for healed_shape, src_lineage in healed_sources:
        for face in _subshapes(healed_shape, "face"):
            anc = src_lineage.get(kernel._reverse.FindIndex(face))
            if not anc:
                continue
            record(face, anc)
            for items in (builder.Modified(face), builder.Generated(face)):
                for item in items:
                    record(item, anc)
    return {k: tuple(sorted(v)) for k, v in output.items() if v}


def boolean(
    kernel: OcctKernel,
    op: Literal["union", "cut", "intersect"],
    target: ShapeId,
    tools: Sequence[ShapeId],
    *,
    fuzzy_tol: float = 0.0,
    glue: GlueMode = "off",
    simplify: bool = False,
    allow_fallback: bool = True,
) -> ShapeId:
    if op not in _BOOLEAN_BUILDERS:
        raise KernelError("INVALID_INPUT", "boolean", f"Unknown boolean op {op!r}")
    fuzzy = _validate_fuzzy_tol(fuzzy_tol, "boolean")
    glue_enum = _validate_glue(glue, "boolean")
    _require(tools, "No boolean tools")

    base = kernel._shapes[target]
    cutters = [kernel._shapes[t] for t in tools]
    expect_solid = (
        bool(_subshapes(base, "solid"))
        and all(bool(_subshapes(c, "solid")) for c in cutters)
        and BRepCheck_Analyzer(base).IsValid()
        and all(BRepCheck_Analyzer(c).IsValid() for c in cutters)
    )

    primary_reason = ""
    primary_nonmanifold_fallback = None
    try:
        builder, result, primary_reason = _run_boolean_once(
            op,
            base,
            cutters,
            fuzzy_tol=fuzzy,
            glue_enum=glue_enum,
            simplify=simplify,
            expect_solid=expect_solid,
            require_manifold=True,
        )
        if builder is not None and result is not None and not primary_reason:
            return kernel._feature(builder, [base, *cutters], result=result)
        # If primary completed with a BRepCheck-valid closed-shell shape whose only
        # issue is non-manifold contact (e.g. tangent solids), preserve it to return
        # unchanged if all manifold recovery stages also fail.
        if (
            primary_reason == "Boolean produced non-manifold edges"
            and allow_fallback
            and builder is not None
            and result is not None
        ):
            ok_nm, _ = _check_boolean_shape(
                result, expect_solid, require_manifold=False
            )
            if ok_nm:
                primary_nonmanifold_fallback = (builder, result)
    except _OCCT_ERRORS as exc:
        primary_reason = str(exc) or type(exc).__name__

    if not allow_fallback:
        raise KernelError("BOOLEAN_FAILED", "boolean", primary_reason)

    original_params = {"fuzzy_tol": fuzzy, "glue": glue, "simplify": bool(simplify)}
    attempted: list[str] = ["primary"]
    all_empty = primary_reason == "Empty result"

    # Stage 1: Fuzzy tolerance escalation.
    for ft in _BOOLEAN_FUZZY_STAGES:
        if ft <= fuzzy:
            continue
        strategy = f"fuzzy_tol_{ft:g}"
        attempted.append(strategy)
        try:
            b, res, reason = _run_boolean_once(
                op,
                base,
                cutters,
                fuzzy_tol=ft,
                glue_enum=glue_enum,
                simplify=simplify,
                expect_solid=expect_solid,
                require_manifold=True,
            )
            if b is not None and res is not None and not reason:
                kernel._record_fallback(
                    FallbackRecord(
                        op=f"boolean:{op}",
                        strategy=strategy,
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params={
                            "fuzzy_tol": ft,
                            "glue": glue,
                            "simplify": bool(simplify),
                        },
                        geometry_changed=False,
                    )
                )
                return kernel._feature(b, [base, *cutters], result=res)
            all_empty = all_empty and (reason == "Empty result")
        except _OCCT_ERRORS:
            all_empty = False

    # Stage 2: Glue-shift mode for coplanar / touching solids.
    # BOPAlgo_GlueShift assumes non-overlapping interiors (safe for union of touching
    # solids, not for subtracting overlapping cutters), so only use it on union and
    # verify no self-intersection.
    if op == "union":
        glue_ft = max(fuzzy, 1e-4)
        attempted.append("glue_shift")
        try:
            b, res, reason = _run_boolean_once(
                op,
                base,
                cutters,
                fuzzy_tol=glue_ft,
                glue_enum=BOPAlgo_GlueShift,
                simplify=simplify,
                expect_solid=expect_solid,
                require_manifold=True,
                check_self_inter=expect_solid,
            )
            if b is not None and res is not None and not reason:
                kernel._record_fallback(
                    FallbackRecord(
                        op=f"boolean:{op}",
                        strategy="glue_shift",
                        reason=primary_reason,
                        original_params=original_params,
                        applied_params={
                            "fuzzy_tol": glue_ft,
                            "glue": "shift",
                            "simplify": bool(simplify),
                        },
                        geometry_changed=False,
                    )
                )
                return kernel._feature(b, [base, *cutters], result=res)
            all_empty = all_empty and (reason == "Empty result")
        except _OCCT_ERRORS:
            all_empty = False

    # Stage 3: Pre-heal copies + retry with simplify.
    heal_ft = max(fuzzy, 1e-4)
    attempted.append("pre_heal_and_simplify")
    try:
        healed_base, base_lin = _pre_heal_for_boolean(kernel, base, tol=1e-4)
        healed_tools_pairs = [
            _pre_heal_for_boolean(kernel, c, tol=1e-4) for c in cutters
        ]
        healed_cutters = [h for h, _ in healed_tools_pairs]
        b, res, reason = _run_boolean_once(
            op,
            healed_base,
            healed_cutters,
            fuzzy_tol=heal_ft,
            glue_enum=glue_enum,
            simplify=True,
            expect_solid=expect_solid,
            require_manifold=True,
        )
        if b is not None and res is not None and not reason:
            kernel._record_fallback(
                FallbackRecord(
                    op=f"boolean:{op}",
                    strategy="pre_heal_and_simplify",
                    reason=primary_reason,
                    original_params=original_params,
                    applied_params={
                        "fuzzy_tol": heal_ft,
                        "glue": glue,
                        "simplify": True,
                        "pre_healed": True,
                    },
                    geometry_changed=False,
                )
            )
            history = _compose_boolean_history(
                kernel, b, res, [(healed_base, base_lin), *healed_tools_pairs]
            )
            return kernel._store(res, history)
        all_empty = all_empty and (reason == "Empty result")
    except _OCCT_ERRORS:
        all_empty = False

    if primary_nonmanifold_fallback is not None:
        b_nm, res_nm = primary_nonmanifold_fallback
        return kernel._feature(b_nm, [base, *cutters], result=res_nm)

    suffix = "Empty result" if all_empty else primary_reason
    raise KernelError(
        "BOOLEAN_FAILED",
        "boolean",
        f"Boolean '{op}' failed after strategies {attempted}: {suffix}",
    )


def split(
    kernel: OcctKernel,
    target: ShapeId,
    tools: Sequence[ShapeId | Plane],
    *,
    fuzzy_tol: float = 0.0,
    keep_merged: bool = False,
) -> list[ShapeId]:
    fuzzy = _validate_fuzzy_tol(fuzzy_tol, "split")
    if not tools:
        raise KernelError("INVALID_INPUT", "split", "No split tools provided")
    if target not in kernel._shapes:
        raise KernelError("INVALID_INPUT", "split", f"Unknown shape handle {target}")
    base = kernel._shapes[target]

    tool_shapes = []
    source_shapes = [base]
    for tool in tools:
        if isinstance(tool, Plane):
            tool_shapes.append(_plane_face_for_target(tool, base))
        else:
            if tool not in kernel._shapes:
                raise KernelError(
                    "INVALID_INPUT", "split", f"Unknown tool handle {tool}"
                )
            tool_shape = kernel._shapes[tool]
            tool_shapes.append(tool_shape)
            source_shapes.append(tool_shape)

    splitter = BRepAlgoAPI_Splitter()
    splitter.SetNonDestructive(True)
    splitter.SetRunParallel(True)
    if fuzzy > 0.0:
        splitter.SetFuzzyValue(fuzzy)
    splitter.SetArguments(_shape_list([base]))
    splitter.SetTools(_shape_list(tool_shapes))
    splitter.Build()
    _require(splitter.IsDone(), "Split operation did not complete")
    result = splitter.Shape()

    if keep_merged:
        return [kernel._feature(splitter, source_shapes, result=result)]

    # Compute full provenance history across all resulting faces before storing pieces.
    kernel._feature(splitter, source_shapes, result=result)
    full_history = kernel._history

    pieces = _subshapes(result, "solid")
    kind = "solid"
    if not pieces:
        pieces = _subshapes(result, "face")
        kind = "face"
    _require(pieces, "Split produced no sub-shapes")

    pieces.sort(
        key=lambda item: tuple(
            round(float(x), 6) for x in _props(item, kind).CentreOfMass().Coord()
        )
    )
    return [kernel._store(piece, full_history) for piece in pieces]


def section(
    kernel: OcctKernel,
    shape: ShapeId,
    tool: Plane | ShapeId,
    *,
    approximate: bool = True,
    deflection: float = 0.05,
) -> SectionResult:
    defl = _validate_positive_float(deflection, "deflection", "section")
    base = kernel._shapes[shape]
    if isinstance(tool, Plane):
        sec = BRepAlgoAPI_Section(base, gp_Pln(_frame(tool)), False)
    else:
        sec = BRepAlgoAPI_Section(base, kernel._shapes[tool], False)
    sec.Approximation(bool(approximate))
    sec.Build()
    _require(sec.IsDone(), "Section operation did not complete")

    res = sec.Shape()
    wires = _connect_edges_to_wires(res, 1e-6)
    wire_ids: list[WireId] = []
    for wire in wires:
        wid = WireId(kernel._register(kernel._wires, wire))
        if isinstance(tool, Plane):
            kernel._wire_planes[wid] = tool
        wire_ids.append(wid)

    polylines = tuple(_discretize_wire(w, defl) for w in wires)
    total_length = float(_props(res, "edge").Mass()) if wires else 0.0
    planar_area = (
        _planar_section_area(wires, tool) if isinstance(tool, Plane) else None
    )
    return SectionResult(
        wires=tuple(wire_ids),
        polylines=polylines,
        total_length=total_length,
        planar_area=planar_area,
    )


def _face_normal_at_edge_param(edge, face, param: float) -> tuple[gp_Pnt, gp_Dir | None]:
    """Evaluate 3D point on edge and unit normal of face at that parameter."""
    adaptor = BRepAdaptor_Curve(edge)
    pt = adaptor.Value(param)
    first, last = BRep_Tool.Range_s(edge)
    c2d = BRep_Tool.CurveOnSurface_s(edge, face, first, last)
    if c2d is None:
        return pt, None
    uv = c2d.Value(param)
    sl = BRepLProp_SLProps(BRepAdaptor_Surface(face), uv.X(), uv.Y(), 1, 1e-7)
    if not sl.IsNormalDefined():
        return pt, None
    return pt, sl.Normal()


def _source_point_for_normal_projection(
    pt: gp_Pnt, normal: gp_Dir | None, src_curve: Geom_TrimmedCurve
) -> gp_Pnt | None:
    """Recover the source point q on src_curve that projects normally to pt along normal."""
    if normal is not None:
        line = Geom_Line(pt, normal)
        ext = GeomAPI_ExtremaCurveCurve(line, src_curve)
        best_q: gp_Pnt | None = None
        best_d = math.inf
        for idx in range(1, ext.NbExtrema() + 1):
            if float(ext.Distance(idx)) <= 1e-3:
                p_line = gp_Pnt()
                p_src = gp_Pnt()
                ext.Points(idx, p_line, p_src)
                d = float(pt.Distance(p_src))
                if d < best_d:
                    best_d = d
                    best_q = p_src
        if best_q is not None:
            return best_q
    proj = GeomAPI_ProjectPointOnCurve(pt, src_curve)
    if proj.NbPoints() > 0:
        return proj.NearestPoint()
    return None


def _is_shadowed_by_branch(q: gp_Pnt, d_cur: float, other_edge, other_face) -> bool:
    """Return True if other_edge is a strictly closer normal projection of q."""
    vtx = BRepBuilderAPI_MakeVertex(q).Vertex()
    dist_op = BRepExtrema_DistShapeShape(vtx, other_edge)
    if not dist_op.IsDone() or dist_op.NbSolution() == 0:
        return False
    d_other = float(dist_op.Value())
    if d_other >= d_cur - 1e-4:
        return False
    if d_other <= 1e-7:
        return True

    p_other = dist_op.PointOnShape2(1)
    # Verify (q - p_other) is normal to other_face so an unrelated nearby endpoint cannot shadow.
    o_first, o_last = BRep_Tool.Range_s(other_edge)
    o_loc = TopLoc_Location()
    o_c3d = BRep_Tool.Curve_s(other_edge, o_loc, o_first, o_last)
    if o_c3d is None:
        return False
    if not o_loc.IsIdentity():
        o_c3d = o_c3d.Transformed(o_loc.Transformation())
    proj_e = GeomAPI_ProjectPointOnCurve(
        p_other,
        Geom_TrimmedCurve(o_c3d, o_first, o_last),
    )
    if proj_e.NbPoints() == 0:
        return False
    u_other = float(proj_e.LowerDistanceParameter())
    _, n_other = _face_normal_at_edge_param(other_edge, other_face, u_other)
    if n_other is None:
        return True
    dx = q.X() - p_other.X()
    dy = q.Y() - p_other.Y()
    dz = q.Z() - p_other.Z()
    nx, ny, nz = n_other.X(), n_other.Y(), n_other.Z()
    # Perpendicular distance from q to the normal line at p_other.
    cx = dy * nz - dz * ny
    cy = dz * nx - dx * nz
    cz = dx * ny - dy * nx
    perp = math.sqrt(cx * cx + cy * cy + cz * cz)
    return perp <= max(1e-3, 1e-3 * d_other)


def _filter_closest_normal_projection_edges(
    proj: BRepOffsetAPI_NormalProjection, projected_shape
) -> list:
    """Keep only minimum-distance normal projection branches per source edge."""
    all_edges = _subshapes(projected_shape, "edge")
    if len(all_edges) <= 1:
        return all_edges

    # Group projected edges by their ancestor source edge.
    src_map = ShapeMap()
    groups: dict[int, list[tuple[object, object]]] = {}
    src_edges_by_idx: dict[int, object] = {}
    for pe in all_edges:
        anc = proj.Ancestor(pe)
        cpl = proj.Couple(pe)
        idx = src_map.Add(anc)
        src_edges_by_idx[idx] = TopoDS.Edge(anc)
        groups.setdefault(idx, []).append((pe, TopoDS.Face(cpl)))

    kept = []
    for idx, items in groups.items():
        if len(items) == 1:
            kept.append(items[0][0])
            continue

        src_edge = src_edges_by_idx[idx]
        s_first, s_last = BRep_Tool.Range_s(src_edge)
        s_loc = TopLoc_Location()
        s_c3d = BRep_Tool.Curve_s(src_edge, s_loc, s_first, s_last)
        if s_c3d is None:
            kept.extend(pe for pe, _ in items)
            continue
        if not s_loc.IsIdentity():
            s_c3d = s_c3d.Transformed(s_loc.Transformation())
        src_trimmed = Geom_TrimmedCurve(s_c3d, s_first, s_last)

        for i, (pe, face) in enumerate(items):
            adaptor = BRepAdaptor_Curve(pe)
            t0 = float(adaptor.FirstParameter())
            t1 = float(adaptor.LastParameter())
            shadowed_all = True
            tested_any = False
            for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
                t = t0 + frac * (t1 - t0)
                pt, normal = _face_normal_at_edge_param(pe, face, t)
                q = _source_point_for_normal_projection(pt, normal, src_trimmed)
                if q is None:
                    continue
                tested_any = True
                d_cur = float(pt.Distance(q))
                if not any(
                    _is_shadowed_by_branch(q, d_cur, other_pe, other_face)
                    for j, (other_pe, other_face) in enumerate(items)
                    if j != i
                ):
                    shadowed_all = False
                    break
            if not tested_any or not shadowed_all:
                kept.append(pe)

    return kept


def project_wire(
    kernel: OcctKernel,
    wire: WireId,
    target: ShapeId,
    *,
    direction: Vec3 | None = None,
) -> list[WireId]:
    wire_shape = kernel._wires[wire]
    target_shape = kernel._shapes[target]

    wires = []
    if direction is not None:
        _require(
            len(direction) == 3
            and all(map(math.isfinite, direction))
            and math.hypot(*direction) > 1e-12,
            "Expected finite nonzero projection direction",
        )
        proj = BRepProj_Projection(
            wire_shape,
            target_shape,
            gp_Dir(float(direction[0]), float(direction[1]), float(direction[2])),
        )
        _require(proj.IsDone(), "Wire projection failed")
        proj.Init()
        while proj.More():
            wires.append(proj.Current())
            proj.Next()
    else:
        proj = BRepOffsetAPI_NormalProjection(target_shape)
        proj.Add(wire_shape)
        proj.Build()
        _require(proj.IsDone(), "Normal wire projection failed")
        projected = proj.Projection()
        all_edges = _subshapes(projected, "edge")
        kept_edges = _filter_closest_normal_projection_edges(proj, projected)
        if len(kept_edges) == len(all_edges):
            wires = _subshapes(projected, "wire")
            if not wires:
                wires = _connect_edges_to_wires(projected, 1e-5)
        elif kept_edges:
            compound = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(compound)
            for edge in kept_edges:
                builder.Add(compound, edge)
            wires = _connect_edges_to_wires(compound, 1e-5)

    _require(wires, "Wire projection produced no curves")
    return [WireId(kernel._register(kernel._wires, w)) for w in wires]


def imprint(
    kernel: OcctKernel,
    shape: ShapeId,
    wire: WireId,
    *,
    direction: Vec3 | None = None,
    fuzzy_tol: float = 0.0,
) -> ShapeId:
    fuzzy = _validate_fuzzy_tol(fuzzy_tol, "imprint")
    if shape not in kernel._shapes:
        raise KernelError("INVALID_INPUT", "imprint", f"Unknown shape handle {shape}")
    if wire not in kernel._wires:
        raise KernelError("INVALID_INPUT", "imprint", f"Unknown wire handle {wire}")
    base = kernel._shapes[shape]
    proj_ids = project_wire(kernel, wire, shape, direction=direction)
    proj_wires = [kernel._wires[wid] for wid in proj_ids]

    splitter = BRepAlgoAPI_Splitter()
    splitter.SetNonDestructive(True)
    splitter.SetRunParallel(True)
    if fuzzy > 0.0:
        splitter.SetFuzzyValue(fuzzy)
    splitter.SetArguments(_shape_list([base]))
    splitter.SetTools(_shape_list(proj_wires))
    splitter.Build()
    _require(splitter.IsDone(), "Imprint operation did not complete")
    return kernel._feature(splitter, [base])


def _scale_bspline2d_x(bspline, inv_radius: float):
    """Scale BSpline2D poles along X by inv_radius, preserving knots, multiplicities and weights."""
    for i in range(1, bspline.NbPoles() + 1):
        p = bspline.Pole(i)
        bspline.SetPole(i, gp_Pnt2d(p.X() * inv_radius, p.Y()))
    return bspline


def _curve_2d_to_uv(curve: Curve2D, radius: float):
    """Map a 2D sketch curve in (arc_length, axial_z) to cylinder UV (theta=x/R, z=y)."""
    inv_r = 1.0 / radius

    def raw_pt2(xy: tuple[float, float]) -> gp_Pnt2d:
        _require(len(xy) == 2 and all(map(math.isfinite, xy)), "Nonfinite 2D point")
        return gp_Pnt2d(float(xy[0]), float(xy[1]))

    def raw_vec2(xy: tuple[float, float]) -> gp_Vec2d:
        _require(
            len(xy) == 2 and all(map(math.isfinite, xy)) and math.hypot(*xy) > 1e-12,
            "Expected finite nonzero 2D tangent",
        )
        return gp_Vec2d(float(xy[0]), float(xy[1]))

    def pt2(xy: tuple[float, float]) -> gp_Pnt2d:
        _require(len(xy) == 2 and all(map(math.isfinite, xy)), "Nonfinite 2D point")
        return gp_Pnt2d(float(xy[0]) * inv_r, float(xy[1]))

    if isinstance(curve, Line2D):
        p1, p2 = pt2(curve.start), pt2(curve.end)
        du, dv = p2.X() - p1.X(), p2.Y() - p1.Y()
        length = math.hypot(du, dv)
        _require(length > 1e-12, "Zero-length 2D line")
        return Geom2d_TrimmedCurve(Geom2d_Line(p1, gp_Dir2d(du, dv)), 0.0, length)

    if isinstance(curve, Circle2D):
        _require(
            math.isfinite(curve.radius) and curve.radius > 0.0,
            "Expected finite positive circle radius",
        )
        center = pt2(curve.center)
        r = float(curve.radius)
        if radius >= 1.0:
            return Geom2d_Ellipse(gp_Ax2d(center, gp_Dir2d(0.0, 1.0)), r, r * inv_r)
        return Geom2d_Ellipse(gp_Ax2d(center, gp_Dir2d(1.0, 0.0)), r * inv_r, r)

    if isinstance(curve, Arc2D):
        pts = np.asarray([curve.start, curve.mid, curve.end], dtype=float)
        _require(np.isfinite(pts).all(), "Nonfinite arc points")
        delta = pts[1:] - pts[0]
        _require(
            abs(np.linalg.det(delta)) > 1e-12,
            "Degenerate collinear 2D arc",
        )
        center_xy = pts[0] + np.linalg.solve(2.0 * delta, (delta**2).sum(axis=1))
        r_arc = float(np.linalg.norm(pts[0] - center_xy))
        a_start, a_mid, a_end = (
            float(math.atan2(p[1] - center_xy[1], p[0] - center_xy[0])) for p in pts
        )
        span = (a_end - a_start) % math.tau
        if (a_mid - a_start) % math.tau > span:
            span -= math.tau
        _require(abs(span) > 1e-12, "Degenerate zero-span 2D arc")

        center = gp_Pnt2d(float(center_xy[0]) * inv_r, float(center_xy[1]))
        if radius >= 1.0:
            el = Geom2d_Ellipse(
                gp_Ax2d(center, gp_Dir2d(0.0, 1.0)), r_arc, r_arc * inv_r
            )
            t_offset = -math.pi / 2.0
        else:
            el = Geom2d_Ellipse(
                gp_Ax2d(center, gp_Dir2d(1.0, 0.0)), r_arc * inv_r, r_arc
            )
            t_offset = 0.0

        t0 = a_start + t_offset
        t1 = a_start + span + t_offset
        if span > 0.0:
            return Geom2d_TrimmedCurve(el, t0, t1, True)
        trimmed = Geom2d_TrimmedCurve(el, t1, t0, True)
        trimmed.Reverse()
        return trimmed

    if isinstance(curve, Ellipse2D):
        _require(
            math.isfinite(curve.major_radius)
            and math.isfinite(curve.minor_radius)
            and curve.major_radius >= curve.minor_radius > 0.0,
            "Ellipse requires major_radius >= minor_radius > 0",
        )
        span = curve.end_rad - curve.start_rad
        _require(
            math.isfinite(span) and 1e-12 < abs(span) <= math.tau + 1e-9,
            "Ellipse angular span must be in (0, 2*pi]",
        )
        c_rot, s_rot = math.cos(curve.rotation_rad), math.sin(curve.rotation_rad)
        el = Geom2d_Ellipse(
            gp_Ax2d(raw_pt2(curve.center), gp_Dir2d(c_rot, s_rot)),
            float(curve.major_radius),
            float(curve.minor_radius),
        )
        if abs(abs(span) - math.tau) < 1e-9:
            bsp = Geom2dConvert.CurveToBSplineCurve_s(el)
        elif span > 0.0:
            bsp = Geom2dConvert.CurveToBSplineCurve_s(
                Geom2d_TrimmedCurve(el, float(curve.start_rad), float(curve.end_rad), True)
            )
        else:
            trimmed = Geom2d_TrimmedCurve(
                el, float(curve.end_rad), float(curve.start_rad), True
            )
            trimmed.Reverse()
            bsp = Geom2dConvert.CurveToBSplineCurve_s(trimmed)
        return _scale_bspline2d_x(bsp, inv_r)

    if isinstance(curve, Bezier2D):
        pts = [pt2(p) for p in curve.control_points]
        _require(len(pts) >= 2, "Bezier requires at least two control points")
        arr = Array1_gp_Pnt2d(1, len(pts))
        for i, p in enumerate(pts, 1):
            arr.SetValue(i, p)
        if curve.weights is not None:
            weights = list(curve.weights)
            _require(
                len(weights) == len(pts)
                and all(math.isfinite(w) and w > 0.0 for w in weights),
                "Invalid Bezier weights",
            )
            w_arr = Array1_double(1, len(weights))
            for i, w in enumerate(weights, 1):
                w_arr.SetValue(i, float(w))
            bez = Geom2d_BezierCurve(arr, w_arr)
        else:
            bez = Geom2d_BezierCurve(arr)
        return Geom2dConvert.CurveToBSplineCurve_s(bez)

    if isinstance(curve, Spline2D):
        pts = list(curve.points)
        _require(len(pts) >= 2, "Spline requires at least two points")
        if curve.start_tangent is not None or curve.end_tangent is not None:
            _require(
                not curve.closed,
                "Start/end tangents are only supported on open splines",
            )
            _require(all(a != b for a, b in pairwise(pts)), "Repeated spline point")
            h_pts = HArray1_gp_Pnt2d(1, len(pts))
            for i, p in enumerate(pts, 1):
                h_pts.SetValue(i, raw_pt2(p))
            interp = Geom2dAPI_Interpolate(h_pts, False, 1e-7)
            if curve.start_tangent is not None and curve.end_tangent is not None:
                interp.Load(raw_vec2(curve.start_tangent), raw_vec2(curve.end_tangent))
            else:
                tangents = Array1_gp_Vec2d(1, len(pts))
                flags = HArray1_bool(1, len(pts))
                zero = gp_Vec2d(0.0, 0.0)
                for i in range(1, len(pts) + 1):
                    tangents.SetValue(i, zero)
                    flags.SetValue(i, False)
                if curve.start_tangent is not None:
                    tangents.SetValue(1, raw_vec2(curve.start_tangent))
                    flags.SetValue(1, True)
                if curve.end_tangent is not None:
                    tangents.SetValue(len(pts), raw_vec2(curve.end_tangent))
                    flags.SetValue(len(pts), True)
                interp.Load(tangents, flags)
            interp.Perform()
            _require(interp.IsDone(), "Wrapped spline interpolation failed")
            return _scale_bspline2d_x(interp.Curve(), inv_r)

        if curve.closed:
            if pts[-1] == pts[0]:
                pts = pts[:-1]
            _require(
                len(pts) >= 3 and len(set(pts)) >= 3,
                "Closed spline needs three distinct points",
            )
            h_pts = HArray1_gp_Pnt2d(1, len(pts))
            for i, p in enumerate(pts, 1):
                h_pts.SetValue(i, raw_pt2(p))
            interp = Geom2dAPI_Interpolate(h_pts, True, 1e-7)
            interp.Perform()
            _require(interp.IsDone(), "Closed wrapped spline interpolation failed")
            return _scale_bspline2d_x(interp.Curve(), inv_r)

        # Fit open splines in unscaled (x, y) using the same PointsToBSpline algorithm as planar
        # wires, then affinely scale B-spline pole X coordinates by 1/R to preserve area and shape.
        _require(all(a != b for a, b in pairwise(pts)), "Repeated spline point")
        arr = Array1_gp_Pnt2d(1, len(pts))
        for i, p in enumerate(pts, 1):
            arr.SetValue(i, raw_pt2(p))
        fit = Geom2dAPI_PointsToBSpline(arr, 3, 8, GeomAbs_C2, 1e-8)
        _require(fit.IsDone(), "Wrapped spline fitting failed")
        return _scale_bspline2d_x(fit.Curve(), inv_r)

    raise TypeError(f"Unknown Curve2D type: {type(curve).__name__}")


def _uv_signed_area(curves_2d: Sequence) -> float:
    """Compute signed shoelace area of a closed loop of Geom2d curves in UV space."""
    pts: list[tuple[float, float]] = []
    for c2d in curves_2d:
        u0 = c2d.FirstParameter()
        u1 = c2d.LastParameter()
        steps = 16
        for i in range(steps):
            u = u0 + (u1 - u0) * (i / steps)
            p = c2d.Value(u)
            pts.append((float(p.X()), float(p.Y())))
    if len(pts) < 3:
        return 0.0
    area2 = 0.0
    for i, (x1, y1) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        area2 += x1 * y2 - x2 * y1
    return 0.5 * area2


def _build_wrapped_wire(
    curves_loop: Sequence[Curve2D],
    cyl: Geom_CylindricalSurface,
    radius: float,
    *,
    ccw: bool,
):
    uv_curves = [_curve_2d_to_uv(curve, radius) for curve in curves_loop]
    wire_builder = BRepBuilderAPI_MakeWire()
    for c2d in uv_curves:
        edge_builder = BRepBuilderAPI_MakeEdge(c2d, cyl)
        _require(edge_builder.IsDone(), "Failed to create wrapped cylindrical edge")
        edge = edge_builder.Edge()
        BRepLib.BuildCurves3d_s(edge)
        wire_builder.Add(edge)
        _require(wire_builder.IsDone(), "Disconnected wrapped wire")

    wire = wire_builder.Wire()
    _require(BRep_Tool.IsClosed_s(wire), "Wrapped cylindrical profile must be closed")
    signed_area = _uv_signed_area(uv_curves)
    if (ccw and signed_area < 0.0) or (not ccw and signed_area > 0.0):
        wire = TopoDS.Wire(wire.Reversed())
    return wire


def wrap_cylinder(
    kernel: OcctKernel,
    curves: Sequence[Curve2D],
    radius: float,
    plane: Plane,
    *,
    depth: float = 0.0,
    outward: bool = True,
    holes: Sequence[Sequence[Curve2D]] = (),
) -> ShapeId:
    r = _validate_positive_float(radius, "radius", "wrap_cylinder")
    if (
        isinstance(depth, bool)
        or not isinstance(depth, (int, float))
        or not math.isfinite(depth)
        or depth < 0.0
    ):
        raise KernelError(
            "INVALID_INPUT",
            "wrap_cylinder",
            f"Expected finite non-negative depth, got {depth!r}",
        )
    d = float(depth)
    if not curves:
        raise KernelError("INVALID_INPUT", "wrap_cylinder", "Empty curve sequence")
    if d > 0.0 and not outward and d >= r:
        raise KernelError(
            "INVALID_INPUT",
            "wrap_cylinder",
            f"Inward wrap depth ({d}) must be less than cylinder radius ({r})",
        )

    cyl = Geom_CylindricalSurface(_frame(plane), r)
    outer_wire = _build_wrapped_wire(curves, cyl, r, ccw=True)
    face_builder = BRepBuilderAPI_MakeFace(cyl, outer_wire, True)
    _require(face_builder.IsDone(), "Failed to build cylindrical face")

    for hole_curves in holes:
        if not hole_curves:
            raise KernelError(
                "INVALID_INPUT", "wrap_cylinder", "Empty hole curve sequence"
            )
        hole_wire = _build_wrapped_wire(hole_curves, cyl, r, ccw=False)
        face_builder.Add(hole_wire)

    face = face_builder.Face()
    if not BRepCheck_Analyzer(face).IsValid():
        fixer = ShapeFix_Face(face)
        fixer.Perform()
        face = fixer.Face()
    _require(
        BRepCheck_Analyzer(face).IsValid() and _props(face, "face").Mass() > 0.0,
        "Invalid wrapped cylindrical face",
    )
    if holes:
        _require(
            len(_subshapes(face, "wire")) == 1 + len(holes),
            "Wrapped cylindrical face failed to preserve all hole loops",
        )

    if d == 0.0:
        return kernel._store(face)

    offset = d if outward else -d
    builder = BRepOffset_MakeOffset()
    builder.Initialize(
        face,
        offset,
        1e-4,
        BRepOffset_Skin,
        False,
        False,
        GeomAbs_Arc,
        True,
    )
    builder.MakeOffsetShape()
    _require(builder.IsDone(), "Cylindrical wrap thickening failed")
    solid = builder.Shape()
    _require(not solid.IsNull(), "Cylindrical wrap thickening produced null shape")

    solids = _subshapes(solid, "solid")
    _require(solids, "Cylindrical wrap thickening did not produce a solid")
    if _props(solid, "solid").Mass() < 0.0:
        sf = ShapeFix_Solid(solids[0])
        sf.Perform()
        solid = sf.Solid()
    _require(
        BRepCheck_Analyzer(solid).IsValid() and _props(solid, "solid").Mass() > 0.0,
        "Invalid thickened cylindrical solid",
    )
    return kernel._store(solid)


def _face_geom_info(face) -> tuple[str, Vec3 | None, Vec3, BBox]:
    """Extract (geom_type, unit_normal_or_axis, centroid, bbox) for correspondence matching."""
    surface = BRepAdaptor_Surface(face)
    geom = surface.GetType().name.removeprefix("GeomAbs_").lower()
    axis: Vec3 | None = None
    if geom == "plane":
        axis = tuple(float(c) for c in _normal(face).Coord())
    elif geom in ("cylinder", "cone", "sphere", "torus"):
        analytic = getattr(surface, geom.capitalize())()
        axis = tuple(float(c) for c in analytic.Position().Direction().Coord())
    else:
        geom = "nurbs"
        with suppress(*_OCCT_ERRORS):
            u_mid = 0.5 * (surface.FirstUParameter() + surface.LastUParameter())
            v_mid = 0.5 * (surface.FirstVParameter() + surface.LastVParameter())
            sl = BRepLProp_SLProps(surface, u_mid, v_mid, 1, 1e-7)
            if sl.IsNormalDefined():
                n = sl.Normal()
                if face.Orientation() == TopAbs_REVERSED:
                    n.Reverse()
                axis = tuple(float(c) for c in n.Coord())
    centroid = tuple(float(c) for c in _props(face, "face").CentreOfMass().Coord())
    return geom, axis, centroid, _bbox(face)


def _bboxes_overlap(a: BBox, b: BBox, pad: float) -> bool:
    return all(
        a.min_pt[i] <= b.max_pt[i] + pad and b.min_pt[i] <= a.max_pt[i] + pad
        for i in range(3)
    )


def _advance_lineage_reshape(
    kernel: OcctKernel,
    prev_shape,
    next_shape,
    lineage: dict[int, set[FaceId]],
    context,
) -> dict[int, set[FaceId]]:
    next_faces = _subshapes(next_shape, "face")
    next_indices = {kernel._reverse.Add(f) for f in next_faces}
    updated: dict[int, set[FaceId]] = {}
    for f in _subshapes(prev_shape, "face"):
        anc = lineage.get(kernel._reverse.FindIndex(f))
        if not anc:
            continue
        f_idx = kernel._reverse.FindIndex(f)
        if f_idx in next_indices:
            updated.setdefault(f_idx, set()).update(anc)
        if context is not None:
            with suppress(*_OCCT_ERRORS):
                mapped = context.Apply(f)
                if mapped is not None and not mapped.IsNull():
                    for mf in _subshapes(mapped, "face"):
                        m_idx = kernel._reverse.FindIndex(mf)
                        if m_idx in next_indices:
                            updated.setdefault(m_idx, set()).update(anc)
    return updated


def _advance_lineage_sewing(
    kernel: OcctKernel,
    prev_shape,
    next_shape,
    lineage: dict[int, set[FaceId]],
    sewer: BRepBuilderAPI_Sewing,
) -> dict[int, set[FaceId]]:
    next_faces = _subshapes(next_shape, "face")
    next_indices = {kernel._reverse.Add(f) for f in next_faces}
    updated: dict[int, set[FaceId]] = {}
    for f in _subshapes(prev_shape, "face"):
        anc = lineage.get(kernel._reverse.FindIndex(f))
        if not anc:
            continue
        f_idx = kernel._reverse.FindIndex(f)
        if f_idx in next_indices:
            updated.setdefault(f_idx, set()).update(anc)
        for accessor in (sewer.ModifiedSubShape, sewer.Modified):
            with suppress(*_OCCT_ERRORS):
                mapped = accessor(f)
                if mapped is not None and not mapped.IsNull():
                    for mf in _subshapes(mapped, "face"):
                        m_idx = kernel._reverse.FindIndex(mf)
                        if m_idx in next_indices:
                            updated.setdefault(m_idx, set()).update(anc)
    return updated


def _advance_lineage_history(
    kernel: OcctKernel,
    prev_shape,
    next_shape,
    lineage: dict[int, set[FaceId]],
    history,
) -> dict[int, set[FaceId]]:
    next_faces = _subshapes(next_shape, "face")
    next_indices = {kernel._reverse.Add(f) for f in next_faces}
    updated: dict[int, set[FaceId]] = {}
    for f in _subshapes(prev_shape, "face"):
        anc = lineage.get(kernel._reverse.FindIndex(f))
        if not anc:
            continue
        if history is not None:
            with suppress(*_OCCT_ERRORS):
                for items in (history.Modified(f), history.Generated(f)):
                    for item in items:
                        for mf in _subshapes(item, "face"):
                            m_idx = kernel._reverse.FindIndex(mf)
                            if m_idx in next_indices:
                                updated.setdefault(m_idx, set()).update(anc)
                if not history.IsRemoved(f):
                    f_idx = kernel._reverse.FindIndex(f)
                    if f_idx in next_indices:
                        updated.setdefault(f_idx, set()).update(anc)
        else:
            f_idx = kernel._reverse.FindIndex(f)
            if f_idx in next_indices:
                updated.setdefault(f_idx, set()).update(anc)
    return updated


def _match_face_geometrically(
    out_face,
    input_meta: Sequence[tuple[FaceId, str, Vec3 | None, Vec3, BBox]],
    tol: float,
) -> tuple[FaceId, ...]:
    """Resolve missing provenance by geometric correspondence."""
    geom, axis, centroid, bbox = _face_geom_info(out_face)
    pad = max(tol * 10.0, 1e-3)

    def aligned(src_axis: Vec3 | None, *, oriented: bool) -> bool:
        if axis is None or src_axis is None:
            return True
        dot = axis[0] * src_axis[0] + axis[1] * src_axis[1] + axis[2] * src_axis[2]
        return dot >= 0.98 if oriented else abs(dot) >= 0.98

    same_type = [m for m in input_meta if m[1] == geom]
    oriented_matches = [
        m for m in same_type if aligned(m[2], oriented=(geom == "plane"))
    ]
    if not oriented_matches and geom == "plane":
        oriented_matches = [m for m in same_type if aligned(m[2], oriented=False)]

    overlapping = [m for m in oriented_matches if _bboxes_overlap(bbox, m[4], pad)]
    if overlapping:
        return tuple(sorted(m[0] for m in overlapping))
    if oriented_matches:
        best = min(oriented_matches, key=lambda m: math.dist(centroid, m[3]))
        return (best[0],)

    # Final fallback: closest overlapping input face regardless of geom_type change.
    any_overlap = [m for m in input_meta if _bboxes_overlap(bbox, m[4], pad)]
    pool = any_overlap or list(input_meta)
    best = min(pool, key=lambda m: math.dist(centroid, m[3]))
    return (best[0],)


def heal(
    kernel: OcctKernel,
    shape: ShapeId,
    *,
    unify_same_domain: bool = True,
    fix_small_faces: bool = True,
    sew: bool = False,
    tolerance: float = 1e-4,
) -> ShapeId:
    tol = _validate_positive_float(tolerance, "tolerance", "heal")
    if shape not in kernel._shapes:
        raise KernelError("INVALID_INPUT", "heal", f"Unknown shape handle {shape}")
    work = kernel._shapes[shape]

    input_faces = _subshapes(work, "face")
    input_meta: list[tuple[FaceId, str, Vec3 | None, Vec3, BBox]] = []
    lineage: dict[int, set[FaceId]] = {}
    for face in input_faces:
        fid = FaceId(kernel._register(kernel._faces, face))
        lineage.setdefault(kernel._reverse.Add(face), set()).add(fid)
        input_meta.append((fid, *_face_geom_info(face)))

    if sew:
        prev = work
        sewer = BRepBuilderAPI_Sewing(tol)
        sewer.Add(work)
        sewer.Perform()
        work = sewer.SewedShape()
        lineage = _advance_lineage_sewing(kernel, prev, work, lineage, sewer)

    prev = work
    fixer = ShapeFix_Shape(work)
    fixer.SetPrecision(tol)
    fixer.Perform()
    work = fixer.Shape()
    lineage = _advance_lineage_reshape(kernel, prev, work, lineage, fixer.Context())

    if fix_small_faces:
        prev = work
        small = ShapeFix_FixSmallFace()
        small.Init(work)
        small.SetPrecision(tol)
        small.Perform()
        work = small.Shape()
        lineage = _advance_lineage_reshape(kernel, prev, work, lineage, small.Context())

    if unify_same_domain:
        prev = work
        unify = ShapeUpgrade_UnifySameDomain(work, True, True, True)
        unify.SetLinearTolerance(tol)
        unify.Build()
        work = unify.Shape()
        lineage = _advance_lineage_history(
            kernel, prev, work, lineage, unify.History()
        )

    solids = _subshapes(work, "solid")
    if solids:
        fixed_solids = []
        solid_lineage: dict[int, set[FaceId]] = {}
        for solid in solids:
            sf = ShapeFix_Solid(solid)
            sf.SetPrecision(tol)
            sf.Perform()
            fixed = sf.Solid()
            if _props(fixed, "solid").Mass() < 0.0:
                fixed = TopoDS.Solid(fixed.Reversed())
            step_lin = _advance_lineage_reshape(
                kernel, solid, fixed, lineage, sf.Context()
            )
            for idx, anc in step_lin.items():
                solid_lineage.setdefault(idx, set()).update(anc)
            fixed_solids.append(fixed)
        if len(fixed_solids) == 1:
            work = fixed_solids[0]
        else:
            compound = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(compound)
            for s in fixed_solids:
                builder.Add(compound, s)
            work = compound
        lineage = solid_lineage
    elif sew:
        closed_shells = [
            s
            for s in _subshapes(work, "shell")
            if _occt_surfaces._is_closed_manifold_shell(s)
        ]
        # Also wrap any standalone closed face (e.g. sphere unwrapped by Sewing).
        free_faces = TopExp_Explorer(work, TopAbs_FACE, TopAbs_SHELL)
        open_free_faces = False
        b_shell = BRep_Builder()
        while free_faces.More():
            face = TopoDS.Face(free_faces.Current())
            wrapped = TopoDS_Shell()
            b_shell.MakeShell(wrapped)
            b_shell.Add(wrapped, face)
            if BRepCheck_Shell(wrapped).Closed() == BRepCheck_NoError:
                wrapped.Closed(True)
            if _occt_surfaces._is_closed_manifold_shell(wrapped):
                closed_shells.append(wrapped)
            else:
                open_free_faces = True
            free_faces.Next()

        all_shells = _subshapes(work, "shell")
        if (
            closed_shells
            and len(closed_shells) >= len(all_shells)
            and not open_free_faces
        ):
            work = _occt_surfaces._build_solids_from_closed_shells(
                closed_shells, tolerance=tol, op="heal"
            )

    out_faces = _subshapes(work, "face")
    history: dict[FaceId, tuple[FaceId, ...]] = {}
    for out_face in out_faces:
        out_fid = FaceId(kernel._register(kernel._faces, out_face))
        anc = lineage.get(kernel._reverse.FindIndex(out_face))
        if anc:
            history[out_fid] = tuple(sorted(anc))
        elif input_meta:
            history[out_fid] = _match_face_geometrically(out_face, input_meta, tol)

    return kernel._store(work, history if history else None)


def defeature(
    kernel: OcctKernel,
    shape: ShapeId,
    faces: Sequence[FaceId],
    *,
    fuzzy_tol: float = 0.0,
) -> ShapeId:
    fuzzy = _validate_fuzzy_tol(fuzzy_tol, "defeature")
    if not faces:
        raise KernelError("INVALID_INPUT", "defeature", "Empty face selection")
    if shape not in kernel._shapes:
        raise KernelError("INVALID_INPUT", "defeature", f"Unknown shape handle {shape}")
    base = kernel._shapes[shape]
    try:
        selected = kernel._selection(base, "face", faces)
    except (KeyError, ValueError) as exc:
        raise KernelError(
            "INVALID_INPUT",
            "defeature",
            str(exc) or "Invalid face selection",
        ) from exc

    builder = BRepAlgoAPI_Defeaturing()
    builder.SetShape(base)
    builder.SetRunParallel(True)
    builder.SetToFillHistory(True)
    if fuzzy > 0.0:
        builder.SetFuzzyValue(fuzzy)
    for face in selected:
        builder.AddFaceToRemove(face)
    builder.Build()
    _require(builder.IsDone(), "Defeaturing did not complete")

    result = builder.Shape()
    if result.IsNull() or result.IsSame(base) or not builder.HasDeleted():
        raise KernelError(
            "BOOLEAN_FAILED",
            "defeature",
            "Defeaturing did not remove any selected faces",
        )

    result_faces = ShapeMap()
    TopExp.MapShapes_s(result, TopAbs_FACE, result_faces)
    for face in selected:
        if not builder.IsDeleted(face) or result_faces.Contains(face):
            raise KernelError(
                "BOOLEAN_FAILED",
                "defeature",
                "Defeaturing failed to remove all selected faces",
            )

    return kernel._feature(builder, [base])
