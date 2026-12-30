"""OCCT multi-format CAD interop (STEP AP242, IGES, BREP, STL, glTF) and adaptive meshing."""

from __future__ import annotations

import array
import json
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import quote

import numpy as np
import OCP
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_Sewing,
    BRepBuilderAPI_Transform,
)
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib_ToolTriangulatedShape
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.collections import (
    IndexedDataMap_TCollection_AsciiString_TCollection_AsciiString,
    Sequence_TDF_Label,
)
from OCP.GCPnts import GCPnts_TangentialDeflection
from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Sphere
from OCP.gp import gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESCAFControl import IGESCAFControl_Reader, IGESCAFControl_Writer
from OCP.IGESControl import (
    IGESControl_Controller,
    IGESControl_Reader,
    IGESControl_Writer,
)
from OCP.IMeshTools import IMeshTools_Parameters
from OCP.Interface import Interface_Static
from OCP.Message import Message_ProgressRange
from OCP.Quantity import Quantity_Color, Quantity_ColorRGBA, Quantity_TOC_sRGB
from OCP.RWGltf import RWGltf_CafWriter
from OCP.ShapeFix import ShapeFix_Solid
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_Controller, STEPControl_Reader
from OCP.StlAPI import StlAPI_Reader, StlAPI_Writer
from OCP.TCollection import (
    TCollection_AsciiString,
    TCollection_ExtendedString,
    TCollection_HAsciiString,
)
from OCP.TDataStd import TDataStd_Name, TDataStd_TreeNode
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.XCAFDoc import (
    XCAFDoc,
    XCAFDoc_ColorCurv,
    XCAFDoc_ColorGen,
    XCAFDoc_ColorSurf,
    XCAFDoc_DocumentTool,
    XCAFDoc_Material,
    XCAFDoc_ShapeTool,
    XCAFDoc_VisMaterial,
    XCAFDoc_VisMaterialPBR,
)

from cad._export_paths import gltf_sidecar

from .protocol import (
    ExportMeshOptions,
    ImportedPartInfo,
    Mat4,
    MeshOptions,
    ShapeId,
    StepSchema,
    Tessellation,
)

if TYPE_CHECKING:
    from .occt import OcctKernel

VALID_STEP_SCHEMAS: tuple[str, ...] = ("AP242DIS", "AP214CD", "AP203")


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _positive_finite(value: object, name: str) -> float:
    _require(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0,
        f"Expected finite positive float for {name}",
    )
    return float(value)


def _transform(matrix: Mat4) -> gp_Trsf:
    m = np.asarray(matrix, dtype=float).reshape(4, 4)
    r = m[:3, :3]
    _require(
        np.isfinite(m).all()
        and np.allclose(m[3], (0, 0, 0, 1))
        and np.allclose(r.T @ r, np.eye(3), atol=1e-5)
        and np.isclose(np.linalg.det(r), 1.0, atol=1e-5),
        "Expected a proper rigid transform (det=+1)",
    )
    tr = gp_Trsf()
    tr.SetValues(*matrix[:12])
    return tr


def _parse_rgb(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    _require(
        isinstance(rgb, (tuple, list)) and len(rgb) == 3,
        "Expected RGB color as 3 finite floats in [0.0, 1.0]",
    )
    channels: list[float] = []
    for channel in rgb:
        _require(
            not isinstance(channel, bool)
            and isinstance(channel, (int, float))
            and math.isfinite(channel)
            and 0.0 <= float(channel) <= 1.0,
            "Color channels must be finite floats in [0.0, 1.0]",
        )
        channels.append(float(channel))
    return channels[0], channels[1], channels[2]


def _parse_material(spec: tuple[str, float]) -> tuple[str, float]:
    _require(
        isinstance(spec, (tuple, list)) and len(spec) == 2,
        "Expected material as (name, density_g_cm3)",
    )
    name, density = spec
    _require(
        isinstance(name, str) and bool(name.strip()),
        "Material name must be a non-empty string",
    )
    dens_val = _positive_finite(density, "density_g_cm3")
    return name.strip(), dens_val


def _normalize_group_path(raw: str | None) -> str:
    if raw is None or raw == "":
        return ""
    _require(isinstance(raw, str), "Group path must be a string")
    return "/".join(seg.strip() for seg in raw.split("/") if seg.strip())


def _prototype_shape(shape: TopoDS_Shape, *, force_copy: bool = False) -> TopoDS_Shape:
    if shape.Location().IsIdentity():
        if not force_copy:
            return shape
        return BRepBuilderAPI_Copy(shape, True, False).Shape()
    return BRepBuilderAPI_Transform(
        shape.Located(TopLoc_Location()),
        shape.Location().Transformation(),
        True,
    ).Shape()


def resolve_mesh_options(
    linear_deflection: float = 0.05,
    angular_deflection: float = 0.25,
    options: MeshOptions | None = None,
) -> MeshOptions:
    opts = (
        options
        if options is not None
        else MeshOptions(
            linear_deflection=linear_deflection,
            angular_deflection=angular_deflection,
        )
    )
    _positive_finite(opts.linear_deflection, "linear_deflection")
    _positive_finite(opts.angular_deflection, "angular_deflection")
    if opts.min_size is not None:
        _positive_finite(opts.min_size, "min_size")
    if opts.interior_deflection is not None:
        _positive_finite(opts.interior_deflection, "interior_deflection")
    return opts


def build_mesh_parameters(opts: MeshOptions) -> IMeshTools_Parameters:
    params = IMeshTools_Parameters()
    params.Deflection = float(opts.linear_deflection)
    params.Angle = float(opts.angular_deflection)
    params.Relative = bool(opts.relative)
    params.InParallel = bool(opts.in_parallel)
    params.ControlSurfaceDeflection = bool(opts.control_surface_deflection)
    params.ForceFaceDeflection = bool(opts.force_face_deflection)
    if opts.min_size is not None:
        params.MinSize = float(opts.min_size)
    if opts.interior_deflection is not None:
        params.DeflectionInterior = float(opts.interior_deflection)
    return params


def premesh_batch(
    kernel: OcctKernel,
    items: list[tuple[ShapeId, MeshOptions]] | tuple[tuple[ShapeId, MeshOptions], ...],
) -> None:
    """Batch-mesh unmeshed unique prototype TShapes safely without cross-root contamination."""
    groups: dict[MeshOptions, list[tuple[int, TopoDS_Shape, frozenset[int]]]] = defaultdict(list)
    seen: set[tuple[int, MeshOptions]] = set()
    tidx_opts: dict[int, set[MeshOptions]] = defaultdict(set)
    sub_opts: dict[int, set[MeshOptions]] = defaultdict(set)
    for shape_id, raw_opts in items:
        opts = resolve_mesh_options(options=raw_opts)
        raw_shape = kernel._shapes[shape_id]
        tidx = kernel._tshape_index(raw_shape)
        tidx_opts[tidx].add(opts)
        unloc = raw_shape.Located(TopLoc_Location())
        sub_tids = kernel._shape_mesh_sub_tids(unloc)
        for st in sub_tids:
            sub_opts[st].add(opts)
        if kernel._meshed_options.get(tidx) == opts or (tidx, opts) in seen:
            continue
        seen.add((tidx, opts))
        groups[opts].append((tidx, unloc, sub_tids))

    builder = BRep_Builder()
    for opts, entries in groups.items():
        # Exclude any shape whose root or shared sub-topology is requested with
        # conflicting MeshOptions in this batch.
        clean_entries = [
            (tidx, sh, sub_tids)
            for tidx, sh, sub_tids in entries
            if len(tidx_opts[tidx]) == 1
            and all(len(sub_opts[st]) == 1 for st in sub_tids)
        ]
        if not clean_entries:
            continue
        if opts.relative:
            # Relative deflection depends on shape bounding box; never mix shapes
            # in a compound, and always clean untracked preexisting triangulations.
            params = build_mesh_parameters(opts)
            for tidx, sh, sub_tids in clean_entries:
                kernel._invalidate_mesh_roots_sharing(sub_tids)
                BRepTools.Clean_s(sh)
                mesher = BRepMesh_IncrementalMesh(sh, params)
                if mesher.IsDone() and _all_faces_meshed(sh):
                    kernel._publish_mesh_state(tidx, sub_tids, opts)
            continue

        comp = TopoDS_Compound()
        builder.MakeCompound(comp)
        for _tidx, sh, sub_tids in clean_entries:
            kernel._invalidate_mesh_roots_sharing(sub_tids)
            # Always clean, including untracked preexisting triangulations (e.g. imports).
            BRepTools.Clean_s(sh)
            builder.Add(comp, sh)
        params = build_mesh_parameters(opts)
        mesher = BRepMesh_IncrementalMesh(comp, params)
        if mesher.IsDone():
            for tidx, sh, sub_tids in clean_entries:
                if _all_faces_meshed(sh):
                    kernel._publish_mesh_state(tidx, sub_tids, opts)


def _all_faces_meshed(shape: TopoDS_Shape) -> bool:
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(TopoDS.Face(exp.Current()), loc)
        if tri is None or not tri.NbTriangles():
            return False
        exp.Next()
    return True


def tessellate(
    kernel: OcctKernel,
    shape: ShapeId,
    linear_deflection: float = 0.05,
    angular_deflection: float = 0.25,
    *,
    options: MeshOptions | None = None,
    include_descriptors: bool = True,
    double_coords: bool = False,
) -> Tessellation:
    opts = resolve_mesh_options(linear_deflection, angular_deflection, options)
    params = build_mesh_parameters(opts)
    raw_shape = kernel._shapes[shape]
    tshape_idx = kernel._tshape_index(raw_shape)
    sub_tids = kernel._shape_mesh_sub_tids(raw_shape)

    def _remesh() -> None:
        # Invalidate every root sharing any face/edge TShape before mutating
        # triangulations, and clean unconditionally (including untracked imports).
        kernel._invalidate_mesh_roots_sharing(sub_tids)
        BRepTools.Clean_s(raw_shape)
        mesher = BRepMesh_IncrementalMesh(raw_shape, params)
        _require(mesher.IsDone(), "Meshing failed")

    if kernel._meshed_options.get(tshape_idx) != opts:
        _remesh()

    coord_code = "d" if double_coords else "f"
    coord_dtype = np.float64 if double_coords else np.float32

    face_items = kernel._items(shape, "face")
    faces = (
        [kernel._descriptor(face, "face") for face in face_items]
        if include_descriptors
        else []
    )

    # Extract all faces cleanly; if any face lacks a triangulation, remesh and
    # restart extraction from face 0 so incompatible boundary samples never mix.
    for attempt in range(2):
        pos_buf = array.array(coord_code)
        norm_buf = array.array(coord_code)
        idx_buf = array.array("I")
        pos_ext = pos_buf.extend
        norm_ext = norm_buf.extend
        idx_ext = idx_buf.extend
        face_ranges: list[tuple[int, int]] = []
        vert_total = 0
        tri_total = 0
        missing_face = False

        for face in face_items:
            loc = TopLoc_Location()
            mesh = BRep_Tool.Triangulation_s(face, loc)
            if mesh is None or not mesh.NbTriangles():
                missing_face = True
                break
            if not mesh.HasNormals():
                BRepLib_ToolTriangulatedShape.ComputeNormals_s(face, mesh)

            nb_nodes = mesh.NbNodes()
            nb_tris = mesh.NbTriangles()
            node_fn = mesh.Node
            norm_fn = mesh.Normal
            tri_fn = mesh.Triangle
            reverse = face.Orientation() == TopAbs_REVERSED
            offset = vert_total - 1

            if loc.IsIdentity():
                if reverse:
                    for i in range(1, nb_nodes + 1):
                        pos_ext(node_fn(i).Coord())
                        nx, ny, nz = norm_fn(i).Coord()
                        norm_ext((-nx, -ny, -nz))
                else:
                    for i in range(1, nb_nodes + 1):
                        pos_ext(node_fn(i).Coord())
                        norm_ext(norm_fn(i).Coord())
            else:
                tr = loc.Transformation()
                if reverse:
                    for i in range(1, nb_nodes + 1):
                        pos_ext(node_fn(i).Transformed(tr).Coord())
                        nx, ny, nz = norm_fn(i).Transformed(tr).Coord()
                        norm_ext((-nx, -ny, -nz))
                else:
                    for i in range(1, nb_nodes + 1):
                        pos_ext(node_fn(i).Transformed(tr).Coord())
                        norm_ext(norm_fn(i).Transformed(tr).Coord())

            if reverse:
                for i in range(1, nb_tris + 1):
                    a, b, c = tri_fn(i).Get()
                    idx_ext((a + offset, c + offset, b + offset))
            else:
                for i in range(1, nb_tris + 1):
                    a, b, c = tri_fn(i).Get()
                    idx_ext((a + offset, b + offset, c + offset))

            face_ranges.append((tri_total, nb_tris))
            vert_total += nb_nodes
            tri_total += nb_tris

        if not missing_face:
            break
        _require(attempt == 0, "Missing face triangulation")
        _remesh()

    # Publish mesh state only after complete, verified face extraction succeeds.
    kernel._publish_mesh_state(tshape_idx, sub_tids, opts)

    positions = (
        np.frombuffer(pos_buf, dtype=coord_dtype).copy().reshape(-1, 3)
        if pos_buf
        else np.empty((0, 3), dtype=coord_dtype)
    )
    normals = (
        np.frombuffer(norm_buf, dtype=coord_dtype).copy().reshape(-1, 3)
        if norm_buf
        else np.empty((0, 3), dtype=coord_dtype)
    )
    indices = (
        np.frombuffer(idx_buf, dtype=np.uint32).copy().reshape(-1, 3)
        if idx_buf
        else np.empty((0, 3), dtype=np.uint32)
    )

    line_buf = array.array(coord_code)
    line_ext = line_buf.extend
    edge_ranges: list[tuple[int, int]] = []
    edges = []
    seg_total = 0
    ang_defl = float(opts.angular_deflection)
    lin_defl = float(opts.linear_deflection)

    for edge in kernel._items(shape, "edge"):
        if include_descriptors:
            edges.append(kernel._descriptor(edge, "edge"))
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() == GeomAbs_Line:
            line_ext(curve.Value(curve.FirstParameter()).Coord())
            line_ext(curve.Value(curve.LastParameter()).Coord())
            edge_ranges.append((seg_total, 1))
            seg_total += 1
            continue
        poly = GCPnts_TangentialDeflection(curve, ang_defl, lin_defl)
        nb_pts = poly.NbPoints()
        _require(nb_pts >= 2, "Missing edge polyline")
        val_fn = poly.Value
        prev_pt = val_fn(1).Coord()
        for i in range(2, nb_pts + 1):
            curr_pt = val_fn(i).Coord()
            line_ext(prev_pt)
            line_ext(curr_pt)
            prev_pt = curr_pt
        edge_ranges.append((seg_total, nb_pts - 1))
        seg_total += nb_pts - 1

    lines = (
        np.frombuffer(line_buf, dtype=coord_dtype).copy().reshape(-1, 3)
        if line_buf
        else np.empty((0, 3), dtype=coord_dtype)
    )
    return Tessellation(
        positions,
        normals,
        indices,
        lines,
        np.asarray(face_ranges, np.uint32).reshape(-1, 2),
        np.asarray(edge_ranges, np.uint32).reshape(-1, 2),
        tuple(faces),
        tuple(edges),
    )


def _build_xcaf_document(
    kernel: OcctKernel,
    parts: Mapping[str, tuple[ShapeId, Mat4]],
    *,
    colors: Mapping[str, tuple[float, float, float]] | None = None,
    groups: Mapping[str, str] | None = None,
    materials: Mapping[str, tuple[str, float]] | None = None,
    mesh_options: Mapping[str, MeshOptions] | None = None,
    vis_materials: bool = False,
) -> TDocStd_Document:
    parsed_colors: dict[str, tuple[float, float, float]] = {}
    if colors:
        for name in parts:
            if name in colors:
                parsed_colors[name] = _parse_rgb(colors[name])

    parsed_materials: dict[str, tuple[str, float]] = {}
    if materials:
        densities: dict[str, float] = {}
        for name in parts:
            if name in materials:
                material, density = _parse_material(materials[name])
                # The STEP writer merges density representations by material name.
                _require(
                    densities.setdefault(material, density) == density,
                    f"Conflicting densities for material {material!r}",
                )
                parsed_materials[name] = (material, density)

    group_paths = {
        name: _normalize_group_path(groups.get(name) if groups else "")
        for name in parts
    }
    has_groups = any(group_paths.values())

    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    mat_tool = XCAFDoc_DocumentTool.MaterialTool_s(doc.Main())
    vis_tool = (
        XCAFDoc_DocumentTool.VisMaterialTool_s(doc.Main()) if vis_materials else None
    )

    mat_label_cache: dict[tuple[str, float], TDF_Label] = {}
    vis_label_cache: dict[tuple[float, float, float], TDF_Label] = {}

    def get_mat_label(spec: tuple[str, float]) -> TDF_Label:
        if spec not in mat_label_cache:
            mat_name, density = spec
            mat_label_cache[spec] = mat_tool.AddMaterial(
                TCollection_HAsciiString(mat_name),
                TCollection_HAsciiString(""),
                float(density),
                TCollection_HAsciiString("g/cm3"),
                TCollection_HAsciiString("MASS"),
            )
        return mat_label_cache[spec]

    def get_vis_label(rgb: tuple[float, float, float]) -> TDF_Label:
        assert vis_tool is not None
        if rgb not in vis_label_cache:
            r, g, b = rgb
            vm = XCAFDoc_VisMaterial()
            pbr = XCAFDoc_VisMaterialPBR()
            pbr.BaseColor = Quantity_ColorRGBA(
                Quantity_Color(r, g, b, Quantity_TOC_sRGB), 1.0
            )
            pbr.Metallic = 0.2
            pbr.Roughness = 0.55
            vm.SetPbrMaterial(pbr)
            vis_label_cache[rgb] = vis_tool.AddMaterial(
                vm,
                TCollection_AsciiString(f"mat_{len(vis_label_cache)}"),
            )
        return vis_label_cache[rgb]

    def maybe_mesh(name: str, shape: TopoDS_Shape) -> None:
        if mesh_options is not None:
            BRepTools.Clean_s(shape)
            params = build_mesh_parameters(mesh_options[name])
            mesher = BRepMesh_IncrementalMesh(shape, params)
            _require(mesher.IsDone(), "Meshing failed")

    if len(parts) == 1 and not has_groups:
        ((name, (handle, matrix)),) = parts.items()
        placed = BRepBuilderAPI_Transform(
            kernel._shapes[handle], _transform(matrix), True
        ).Shape()
        maybe_mesh(name, placed)
        label = shape_tool.AddShape(placed, False)
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(name, True))
        if name in parsed_colors:
            r, g, b = parsed_colors[name]
            color_tool.SetColor(
                label,
                Quantity_Color(r, g, b, Quantity_TOC_sRGB),
                XCAFDoc_ColorGen,
            )
            if vis_tool is not None:
                vis_tool.SetShapeMaterial(label, get_vis_label((r, g, b)))
        if name in parsed_materials:
            mat_tool.SetMaterial(label, get_mat_label(parsed_materials[name]))
        return doc

    root_asm = shape_tool.NewShape()
    TDataStd_Name.Set_s(root_asm, TCollection_ExtendedString("assembly", True))
    asm_labels: dict[str, TDF_Label] = {"": root_asm}

    def ensure_group(group_path: str) -> TDF_Label:
        if group_path in asm_labels:
            return asm_labels[group_path]
        parent_path, _, leaf = group_path.rpartition("/")
        parent_asm = ensure_group(parent_path)
        child_asm = shape_tool.NewShape()
        TDataStd_Name.Set_s(child_asm, TCollection_ExtendedString(leaf, True))
        child_comp = shape_tool.AddComponent(parent_asm, child_asm, TopLoc_Location())
        TDataStd_Name.Set_s(child_comp, TCollection_ExtendedString(leaf, True))
        asm_labels[group_path] = child_asm
        return child_asm

    # Only instances with identical geometry, material and quality can share a mesh.
    ProtoKey = tuple[ShapeId, tuple[str, float] | None, MeshOptions | None]
    keys: dict[str, ProtoKey] = {}
    proto_counts: dict[ProtoKey, int] = defaultdict(int)
    proto_colors: dict[ProtoKey, list[tuple[float, float, float] | None]] = (
        defaultdict(list)
    )
    materials_per_handle: dict[ShapeId, set[tuple[str, float] | None]] = defaultdict(
        set
    )
    for name, (handle, _) in parts.items():
        mat_spec = parsed_materials.get(name)
        pkey = keys[name] = (
            handle, mat_spec, mesh_options[name] if mesh_options else None
        )
        proto_counts[pkey] += 1
        proto_colors[pkey].append(parsed_colors.get(name))
        materials_per_handle[handle].add(mat_spec)

    proto_labels: dict[ProtoKey, TDF_Label] = {}
    proto_seq = 0
    for name, (handle, matrix) in parts.items():
        mat_spec = parsed_materials.get(name)
        pkey = keys[name]
        if pkey not in proto_labels:
            proto_seq += 1
            needs_copy = (
                mesh_options is not None or len(materials_per_handle[handle]) > 1
            )
            proto_shape = _prototype_shape(
                kernel._shapes[handle], force_copy=needs_copy
            )
            maybe_mesh(name, proto_shape)
            proto_label = shape_tool.AddShape(proto_shape, False)
            proto_name = (
                f"proto_{handle}"
                if proto_counts[pkey] > 1 and mat_spec is None
                else (
                    f"proto_{handle}_{proto_seq}"
                    if proto_counts[pkey] > 1
                    else name
                )
            )
            TDataStd_Name.Set_s(
                proto_label, TCollection_ExtendedString(proto_name, True)
            )
            proto_labels[pkey] = proto_label

            inst_colors = proto_colors[pkey]
            if (
                inst_colors
                and inst_colors[0] is not None
                and all(c == inst_colors[0] for c in inst_colors)
            ):
                r, g, b = inst_colors[0]
                color_tool.SetColor(
                    proto_label,
                    Quantity_Color(r, g, b, Quantity_TOC_sRGB),
                    XCAFDoc_ColorGen,
                )
                if vis_tool is not None:
                    vis_tool.SetShapeMaterial(proto_label, get_vis_label((r, g, b)))

            if mat_spec is not None:
                mat_tool.SetMaterial(proto_label, get_mat_label(mat_spec))

        parent_asm = ensure_group(group_paths[name])
        loc = TopLoc_Location(_transform(matrix))
        comp = shape_tool.AddComponent(parent_asm, proto_labels[pkey], loc)
        TDataStd_Name.Set_s(comp, TCollection_ExtendedString(name, True))
        if name in parsed_colors:
            r, g, b = parsed_colors[name]
            color_tool.SetColor(
                comp,
                Quantity_Color(r, g, b, Quantity_TOC_sRGB),
                XCAFDoc_ColorGen,
            )
            if vis_tool is not None:
                vis_tool.SetShapeMaterial(comp, get_vis_label((r, g, b)))

    shape_tool.UpdateAssemblies()
    return doc


def export_step(
    kernel: OcctKernel,
    parts: Mapping[str, tuple[ShapeId, Mat4]],
    path: str,
    *,
    colors: Mapping[str, tuple[float, float, float]] | None = None,
    groups: Mapping[str, str] | None = None,
    materials: Mapping[str, tuple[str, float]] | None = None,
    schema: StepSchema = "AP242DIS",
) -> None:
    _require(parts, "No STEP parts")
    _require(
        schema in VALID_STEP_SCHEMAS,
        f"Unsupported STEP schema {schema!r}; expected one of {VALID_STEP_SCHEMAS}",
    )
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    STEPControl_Controller.Init_s()
    _require(
        Interface_Static.SetCVal_s("write.step.schema", schema),
        f"Failed to set STEP schema {schema!r}",
    )

    doc = _build_xcaf_document(
        kernel,
        parts,
        colors=colors,
        groups=groups,
        materials=materials,
    )
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    writer.SetMaterialMode(True)
    _require(writer.Transfer(doc), "STEP transfer failed")
    _require(writer.Write(str(dest)) == IFSelect_RetDone, "STEP write failed")


def _label_name(label: TDF_Label) -> str:
    if not label.IsAttribute(TDataStd_Name.GetID_s()):
        return ""
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def _label_srgb(color_tool, label: TDF_Label) -> tuple[float, float, float] | None:
    for color_type in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv):
        color = Quantity_Color()
        if color_tool.GetColor_s(label, color_type, color):
            return (
                float(Quantity_Color.Convert_LinearRGB_To_sRGB_s(color.Red())),
                float(Quantity_Color.Convert_LinearRGB_To_sRGB_s(color.Green())),
                float(Quantity_Color.Convert_LinearRGB_To_sRGB_s(color.Blue())),
            )
    return None


def _label_material(label: TDF_Label) -> tuple[str | None, float | None]:
    if not label.IsAttribute(XCAFDoc.MaterialRefGUID_s()):
        return None, None
    tn = TDataStd_TreeNode()
    if not (label.FindAttribute(XCAFDoc.MaterialRefGUID_s(), tn) and tn.HasFather()):
        return None, None
    mat_label = tn.Father().Label()
    if not mat_label.IsAttribute(XCAFDoc_Material.GetID_s()):
        return None, None
    attr = XCAFDoc_Material()
    if not mat_label.FindAttribute(XCAFDoc_Material.GetID_s(), attr):
        return None, None
    raw_name = attr.GetName()
    mat_name = raw_name.ToCString() if raw_name is not None else None
    if mat_name == "":
        mat_name = None
    density = float(attr.GetDensity())
    raw_unit = attr.GetDensName()
    unit_str = (
        raw_unit.ToCString().strip().lower().replace(" ", "")
        if raw_unit is not None
        else ""
    )
    if unit_str in ("kg/m3", "kg/m^3"):
        density /= 1000.0
    elif unit_str in ("g/mm3", "g/mm^3"):
        density *= 1000.0
    dens_out: float | None = density if (math.isfinite(density) and density > 0.0) else None
    return mat_name, dens_out


def _read_xcaf_metadata(path: str):
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    reader.SetMatMode(True)
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    _require(
        reader.ReadFile(path) == IFSelect_RetDone and reader.Transfer(doc),
        "STEP transfer failed",
    )
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    roots = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(roots)

    def visit(
        label: TDF_Label,
        location: TopLoc_Location,
        group_stack: tuple[str, ...],
        depth: int,
    ):
        instance_name = ""
        ref_labels: list[TDF_Label] = []
        while XCAFDoc_ShapeTool.IsReference_s(label):
            ref_labels.append(label)
            if not instance_name:
                instance_name = _label_name(label)
            target = TDF_Label()
            _require(
                XCAFDoc_ShapeTool.GetReferredShape_s(label, target),
                "Invalid STEP reference",
            )
            location = location.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(label))
            label = target

        if XCAFDoc_ShapeTool.IsAssembly_s(label):
            next_stack = group_stack
            if depth > 0:
                asm_name = instance_name or _label_name(label)
                if asm_name:
                    next_stack = (*group_stack, asm_name)
            children = Sequence_TDF_Label()
            XCAFDoc_ShapeTool.GetComponents_s(label, children)
            for i in range(1, children.Length() + 1):
                yield from visit(children.Value(i), location, next_stack, depth + 1)
        else:
            shape = XCAFDoc_ShapeTool.GetShape_s(label)
            if not shape.IsNull():
                color = None
                mat_name = None
                density = None
                for candidate in (*ref_labels, label):
                    if color is None:
                        color = _label_srgb(color_tool, candidate)
                    if mat_name is None and density is None:
                        mat_name, density = _label_material(candidate)
                group = "/".join(group_stack) if group_stack else None
                yield (
                    instance_name or _label_name(label),
                    shape.Moved(location),
                    color,
                    mat_name,
                    density,
                    group,
                )

    return [
        entry
        for i in range(1, roots.Length() + 1)
        for entry in visit(roots.Value(i), TopLoc_Location(), (), 0)
    ]


def import_step_metadata(kernel: OcctKernel, path: str) -> list[ImportedPartInfo]:
    from .occt import _subshapes

    _require(Path(path).is_file(), f"Missing STEP file {path}")
    try:
        entries = _read_xcaf_metadata(str(path))
    except (ValueError, RuntimeError, OCP.Standard.Standard_Failure):
        entries = []
    if not entries:
        reader = STEPControl_Reader()
        _require(
            reader.ReadFile(str(path)) == IFSelect_RetDone and reader.TransferRoots(),
            "Cannot read STEP file",
        )
        entries = [
            ("", s, None, None, None, None)
            for s in _subshapes(reader.OneShape(), "solid")
        ]
    _require(entries, "No shapes in STEP file")

    seen: set[str] = set()
    results: list[ImportedPartInfo] = []
    for i, (name, shape, color, mat_name, density, group) in enumerate(entries, 1):
        base = name or f"part_{i}"
        key = base
        suffix = 2
        while key in seen:
            key = f"{base}_{suffix}"
            suffix += 1
        seen.add(key)
        results.append(
            ImportedPartInfo(
                name=key,
                shape_id=kernel._store(shape),
                color=color,
                material_name=mat_name,
                density_g_cm3=density,
                group=group,
            )
        )
    return results


def _normalize_imported_shape(shape: TopoDS_Shape, *, tol: float = 1e-4) -> TopoDS_Shape:
    """Unwrap single-solid compounds, or sew loose faces into a closed solid."""
    from .occt import _subshapes

    solids = _subshapes(shape, "solid")
    if len(solids) == 1:
        return solids[0]
    if len(solids) > 1:
        return shape

    faces = _subshapes(shape, "face")
    if not faces:
        return shape

    sewer = BRepBuilderAPI_Sewing(tol)
    for face in faces:
        sewer.Add(face)
    sewer.Perform()
    sewed = sewer.SewedShape()
    if sewed.IsNull():
        return shape

    shells = _subshapes(sewed, "shell")
    if not shells:
        return sewed

    closed = [shell for shell in shells if BRep_Tool.IsClosed_s(shell)]
    if not closed:
        return sewed
    _require(
        sum(len(_subshapes(shell, "face")) for shell in closed)
        == len(_subshapes(sewed, "face")),
        "Mixed open and closed geometry cannot be converted to solids",
    )

    # Orient each boundary outwards before testing nesting. For disjoint
    # boundaries any vertex on a shell is representative of the entire shell.
    boundaries = []
    for shell in closed:
        maker = BRepBuilderAPI_MakeSolid(shell)
        _require(maker.IsDone(), "Cannot construct solid from closed shell")
        solid = maker.Solid()
        fixer = ShapeFix_Solid(solid)
        fixer.Perform()
        fixed = fixer.Solid()
        if not fixed.IsNull():
            solid = TopoDS.Solid(fixed)
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        if props.Mass() < 0.0:
            solid = TopoDS.Solid(solid.Reversed())
        boundaries.append(solid)

    if len(boundaries) == 1:
        return boundaries[0]
    classifiers = [BRepClass3d_SolidClassifier(solid) for solid in boundaries]
    containers: list[set[int]] = []
    for index, solid in enumerate(boundaries):
        point = BRep_Tool.Pnt_s(_subshapes(solid, "vertex")[0])
        enclosing = set()
        for other, classifier in enumerate(classifiers):
            if index != other:
                classifier.Perform(point, tol)
                if classifier.State() == TopAbs_IN:
                    enclosing.add(other)
        containers.append(enclosing)

    # Even depths are material (including islands inside voids). Only direct
    # odd-depth children become reversed shells of that solid.
    result = []
    for index, solid in enumerate(boundaries):
        depth = len(containers[index])
        if depth % 2:
            continue
        maker = BRepBuilderAPI_MakeSolid(solid)
        for child, ancestors in enumerate(containers):
            if index in ancestors and len(ancestors) == depth + 1:
                inner = _subshapes(boundaries[child], "shell")[0]
                maker.Add(TopoDS.Shell(inner.Reversed()))
        result.append(maker.Solid())
    _require(result, "Cannot determine shell nesting")
    return result[0] if len(result) == 1 else _compound(result)


def export_iges(
    kernel: OcctKernel,
    parts: Mapping[str, tuple[ShapeId, Mat4]],
    path: str,
) -> None:
    _require(parts, "No IGES parts")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    IGESControl_Controller.Init_s()
    Interface_Static.SetCVal_s("write.iges.unit", "MM")
    Interface_Static.SetIVal_s("write.iges.brep.mode", 1)

    # Prefer IGESCAFControl_Writer so part names are preserved in IGES metadata.
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    transformed_shapes: list[TopoDS_Shape] = []
    for name, (handle, matrix) in parts.items():
        placed = BRepBuilderAPI_Transform(
            kernel._shapes[handle], _transform(matrix), True
        ).Shape()
        transformed_shapes.append(placed)
        label = shape_tool.AddShape(placed, False)
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(name, True))

    caf_writer = IGESCAFControl_Writer()
    caf_writer.SetNameMode(True)
    caf_writer.SetColorMode(True)
    if caf_writer.Perform(doc, TCollection_AsciiString(str(dest))):
        return

    # Fallback to geometry-only IGESControl_Writer.
    writer = IGESControl_Writer("MM", 1)
    for shape in transformed_shapes:
        _require(writer.AddShape(shape), "IGES shape transfer failed")
    writer.ComputeModel()
    _require(writer.Write(str(dest)), "IGES write failed")


def import_iges(kernel: OcctKernel, path: str) -> dict[str, ShapeId]:
    from .occt import _subshapes

    _require(Path(path).is_file(), f"Missing IGES file {path}")

    entries: list[tuple[str, TopoDS_Shape]] = []
    try:
        caf_reader = IGESCAFControl_Reader()
        caf_reader.SetNameMode(True)
        doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
        if caf_reader.ReadFile(str(path)) == IFSelect_RetDone and caf_reader.Transfer(
            doc
        ):
            shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
            roots = Sequence_TDF_Label()
            shape_tool.GetFreeShapes(roots)

            def visit(label: TDF_Label, location: TopLoc_Location):
                instance_name = ""
                while XCAFDoc_ShapeTool.IsReference_s(label):
                    if not instance_name:
                        instance_name = _label_name(label)
                    target = TDF_Label()
                    if not XCAFDoc_ShapeTool.GetReferredShape_s(label, target):
                        return
                    location = location.Multiplied(
                        XCAFDoc_ShapeTool.GetLocation_s(label)
                    )
                    label = target
                if XCAFDoc_ShapeTool.IsAssembly_s(label):
                    children = Sequence_TDF_Label()
                    XCAFDoc_ShapeTool.GetComponents_s(label, children)
                    for idx in range(1, children.Length() + 1):
                        yield from visit(children.Value(idx), location)
                else:
                    sh = XCAFDoc_ShapeTool.GetShape_s(label)
                    if not sh.IsNull():
                        yield instance_name or _label_name(label), sh.Moved(location)

            for i in range(1, roots.Length() + 1):
                for nm, sh in visit(roots.Value(i), TopLoc_Location()):
                    entries.append((nm, sh))
    except (ValueError, RuntimeError, OCP.Standard.Standard_Failure):
        entries = []

    # Trimmed surfaces may be separate CAF roots. Sew them together before
    # classifying closed boundaries, while keeping existing solids independent.
    roots, entries = entries, []
    loose = []
    for name, shape in roots:
        if not _subshapes(shape, "solid") and _subshapes(shape, "face"):
            loose.append((name, shape))
        else:
            entries.append((name, _normalize_imported_shape(shape)))
    if len(loose) == 1:
        name, shape = loose[0]
        entries.append((name, _normalize_imported_shape(shape)))
    elif loose:
        joined = _normalize_imported_shape(_compound([shape for _, shape in loose]))
        solids = _subshapes(joined, "solid")
        if solids:
            entries.extend(("", solid) for solid in solids)
        else:
            entries.extend(loose)

    if not entries:
        reader = IGESControl_Reader()
        _require(
            reader.ReadFile(str(path)) == IFSelect_RetDone and reader.TransferRoots(),
            "Cannot read IGES file",
        )
        one = reader.OneShape()
        _require(not one.IsNull(), "Empty IGES file")
        solids = _subshapes(one, "solid")
        if solids:
            entries = [("", s) for s in solids]
        else:
            sewed = _normalize_imported_shape(one)
            sewed_solids = _subshapes(sewed, "solid")
            if sewed_solids:
                entries = [("", s) for s in sewed_solids]
            else:
                entries = [("", sewed)]

    _require(entries, "No shapes in IGES file")
    result: dict[str, ShapeId] = {}
    for i, (name, shape) in enumerate(entries, 1):
        base = name or f"part_{i}"
        key = base
        suffix = 2
        while key in result:
            key = f"{base}_{suffix}"
            suffix += 1
        result[key] = kernel._store(shape)
    return result


def _compound(shapes: list[TopoDS_Shape]) -> TopoDS_Compound:
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for shape in shapes:
        builder.Add(compound, shape)
    return compound


def export_brep(kernel: OcctKernel, shape: ShapeId | list[ShapeId], path: str) -> None:
    if isinstance(shape, list):
        _require(shape, "No BREP parts")
        raw = _compound([kernel._shapes[key] for key in shape])
    else:
        raw = kernel._shapes[shape]
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _require(
        BRepTools.Write_s(raw, str(dest), Message_ProgressRange()),
        "BREP write failed",
    )


def import_brep(kernel: OcctKernel, path: str) -> ShapeId:
    _require(Path(path).is_file(), f"Missing BREP file {path}")
    out = TopoDS_Shape()
    ok = BRepTools.Read_s(out, str(path), BRep_Builder(), Message_ProgressRange())
    _require(ok and not out.IsNull(), "Cannot read BREP file")
    return kernel._store(out)


def _component_quality(
    parts: Mapping[str, tuple[ShapeId, Mat4]], options: ExportMeshOptions | None
) -> dict[str, MeshOptions]:
    if isinstance(options, Mapping):
        return {name: resolve_mesh_options(options=options[name]) for name in parts}
    return dict.fromkeys(parts, resolve_mesh_options(options=options))


def export_stl(
    kernel: OcctKernel,
    parts: Mapping[str, tuple[ShapeId, Mat4]],
    path: str,
    *,
    ascii_mode: bool = False,
    mesh_options: ExportMeshOptions | None = None,
) -> None:
    from .occt import _subshapes

    _require(parts, "No STL parts")
    quality = _component_quality(parts, mesh_options)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    placed_shapes = []
    for name, (handle, matrix) in parts.items():
        placed = BRepBuilderAPI_Transform(
            kernel._shapes[handle], _transform(matrix), True
        ).Shape()
        faces = _subshapes(placed, "face")
        params = build_mesh_parameters(quality[name])
        for face in faces:
            surface = BRepAdaptor_Surface(face)
            if surface.GetType() == GeomAbs_Sphere:
                # Bound the volume deficit of inscribed facets. Tighten angular
                # spacing with chordal tolerance, leaving very fine meshes to
                # the requested linear tolerance instead of multiplying their cost.
                radius = surface.Sphere().Radius()
                ratio = (
                    params.Deflection if params.Relative else params.Deflection / radius
                )
                angle = max(0.03, math.sqrt(ratio / 2))
                params.Angle = min(params.Angle, 0.07, angle)
        BRepTools.Clean_s(placed)
        mesher = BRepMesh_IncrementalMesh(placed, params)
        _require(mesher.IsDone(), "STL meshing failed")
        for face in faces:
            mesh = BRep_Tool.Triangulation_s(face, TopLoc_Location())
            _require(mesh is not None, "Missing STL triangulation")
            kept = 0
            for index in range(1, mesh.NbTriangles() + 1):
                triangle = mesh.Triangle(index)
                a, b, c = (mesh.Node(j) for j in triangle.Get())
                ab, ac = gp_Vec(a, b), gp_Vec(a, c)
                if ab.Crossed(ac).Magnitude() <= 1e-9 * max(
                    ab.Magnitude(), ac.Magnitude()
                ):
                    continue
                kept += 1
                if kept != index:
                    mesh.SetTriangle(kept, triangle)
            _require(kept, "STL face contains only degenerate triangles")
            if kept < mesh.NbTriangles():
                mesh.ResizeTriangles(kept, True)
        placed_shapes.append(placed)

    compound = _compound(placed_shapes)
    writer = StlAPI_Writer()
    writer.ASCIIMode = bool(ascii_mode)
    _require(writer.Write(compound, str(dest)), "STL write failed")


def import_stl(kernel: OcctKernel, path: str) -> ShapeId:
    _require(Path(path).is_file(), f"Missing STL file {path}")
    raw = TopoDS_Shape()
    reader = StlAPI_Reader()
    _require(reader.Read(raw, str(path)) and not raw.IsNull(), "Cannot read STL file")
    _require(TopExp_Explorer(raw, TopAbs_FACE).More(), "STL file contains no triangles")
    normalized = _normalize_imported_shape(raw, tol=1e-5)
    return kernel._store(normalized)


def export_gltf(
    kernel: OcctKernel,
    parts: Mapping[str, tuple[ShapeId, Mat4]],
    path: str,
    *,
    colors: Mapping[str, tuple[float, float, float]] | None = None,
    groups: Mapping[str, str] | None = None,
    binary: bool = True,
    mesh_options: ExportMeshOptions | None = None,
) -> None:
    _require(parts, "No glTF parts")
    dest = Path(path)
    sidecar = None if binary else gltf_sidecar(dest)
    quality = _component_quality(parts, mesh_options)
    dest.parent.mkdir(parents=True, exist_ok=True)

    doc = _build_xcaf_document(
        kernel,
        parts,
        colors=colors,
        groups=groups,
        mesh_options=quality,
        vis_materials=True,
    )
    with TemporaryDirectory(dir=dest.parent) as directory:
        staged = Path(directory) / ("model.glb" if binary else "model.gltf")
        writer = RWGltf_CafWriter(TCollection_AsciiString(str(staged)), bool(binary))
        file_info = IndexedDataMap_TCollection_AsciiString_TCollection_AsciiString()
        _require(
            writer.Perform(doc, file_info, Message_ProgressRange()),
            "glTF write failed",
        )
        if sidecar is not None:
            data = json.loads(staged.read_text(encoding="utf-8"))
            data["buffers"][0]["uri"] = quote(sidecar.name)
            staged.write_text(json.dumps(data), encoding="utf-8")
            _require(not dest.is_dir(), f"Invalid glTF destination {dest}")
            staged.with_suffix(".bin").replace(sidecar)
        staged.replace(dest)
