"""Single-use model interpreter. Only JSON and derived artifacts leave this process."""

import inspect
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np

from cad._export_paths import check_output_path, check_regular_output_path
from cad.dsl import (
    Assembly,
    BuildContext,
    KernelError,
    Params,
    Part,
    build_context,
    mat4_identity,
)
from cad.dsl.part import _validate_shape
from cad.kernel import get_kernel
from cad.kernel.protocol import (
    EntityDescriptor,
    Mat4,
    MeshOptions,
    Plane,
    Tessellation,
    ValidationResult,
)

from .artifacts import write_glb, write_pick_map
from .models import (
    AssertionResult,
    BBoxModel,
    BodyReport,
    BuildReport,
    BuildStageError,
    CameraSpec,
    FallbackReport,
    InterferenceReport,
    SectionPlaneSpec,
)


def _limit_memory(mb):
    if mb is None or os.name != "posix":
        return
    import resource

    # Leave virtual address space for native thread pools and shared libraries.
    soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    limit = min(v for v in (soft, hard, mb * 1024**2) if v != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))


def _load(config, report):
    path = Path(report.model_path)
    os.chdir(path.parent)
    sys.path.insert(0, str(path.parent))
    module = ModuleType("_cad_model")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    # Execute only in the capped worker, using the source snapshot that was hashed.
    code = compile(config["source"], str(path), "exec")
    exec(code, vars(module))  # noqa: S102
    cls = getattr(module, "PARAMS", Params)
    report.params_schema = cls.to_json_schema()
    params = cls.from_overrides(config["overrides"])
    report.params_values = params.to_dict()
    if hasattr(module, "build"):
        result = (
            module.build(params)
            if inspect.signature(module.build).parameters
            else module.build()
        )
    else:
        result = getattr(module, "RESULT", None)
    if isinstance(result, Part):
        return {result.name or "part": result}, cls
    if not isinstance(result, Assembly) or not result.nodes:
        raise TypeError("build() or RESULT must provide a Part or nonempty Assembly")
    return result, cls


def _prime_entities(kernel, parts: dict[str, Part]) -> None:
    for part in parts.values():
        kernel.entities(part.shape_id, "face")
        kernel.entities(part.shape_id, "edge")


def _body_cylinder_summary(faces: list[EntityDescriptor]) -> list[dict]:
    """Summarize all cylindrical faces for legacy build reports."""
    return [
        {
            "radius": face.radius,
            "axis": face.normal_or_axis,
            "centroid": face.centroid,
            "area": face.area_or_length,
        }
        for face in faces
        if face.geom_type == "cylinder"
    ]


def _valid_body(check: ValidationResult, allow_multi_solid: bool) -> bool:
    return (
        check.valid
        and check.is_closed_manifold
        and check.solid_count >= 1
        and (allow_multi_solid or check.solid_count == 1)
    )


def _populate_bodies(
    kernel,
    parts: dict[str, Part],
    shapes: dict[str, int],
    checks: dict[str, ValidationResult],
    report: BuildReport,
) -> dict[str, tuple[tuple[EntityDescriptor, ...], tuple[EntityDescriptor, ...]]]:
    entity_cache: dict[
        str, tuple[tuple[EntityDescriptor, ...], tuple[EntityDescriptor, ...]]
    ] = {}
    for name, shape in shapes.items():
        check = checks[name]
        invalid = not _valid_body(check, parts[name].allow_multi_solid)
        try:
            faces = kernel.entities(shape, "face")
        except KernelError:
            if not invalid:
                raise
            faces = []
        try:
            edges = kernel.entities(shape, "edge")
        except KernelError:
            if not invalid:
                raise
            edges = []
        entity_cache[name] = (tuple(faces), tuple(edges))
        try:
            bb = kernel.bounding_box(shape)
            bbox = BBoxModel(min_pt=bb.min_pt, max_pt=bb.max_pt)
        except KernelError:
            if not invalid:
                raise
            bbox = BBoxModel(min_pt=(0.0, 0.0, 0.0), max_pt=(0.0, 0.0, 0.0))
        try:
            mp = kernel.mass_properties(shape)
            volume = mp.volume
            surface_area = mp.surface_area
            center_of_mass = mp.center_of_mass
            inertia_tensor = mp.inertia_tensor
        except KernelError:
            if not invalid:
                raise
            volume = 0.0
            surface_area = 0.0
            center_of_mass = (0.0, 0.0, 0.0)
            inertia_tensor = (
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            )
        report.bodies.append(
            BodyReport(
                name=name,
                valid=check.valid,
                is_closed_manifold=check.is_closed_manifold,
                solid_count=check.solid_count,
                issues=list(check.issues),
                bbox=bbox,
                volume=volume,
                surface_area=surface_area,
                center_of_mass=center_of_mass,
                inertia_tensor=inertia_tensor,
                face_count=len(faces),
                edge_count=len(edges),
                hole_summary=_body_cylinder_summary(faces),
            )
        )
    return entity_cache


def _finalize_stage2(
    ctx: BuildContext,
    parts: dict[str, Part],
    shapes: dict[str, int],
    report: BuildReport,
) -> None:
    if len(parts) > 1:
        # Record collisions independently of the model's fit/clearance policy.
        report.interferences = [
            InterferenceReport(**asdict(pair))
            for pair in ctx.check_interferences(shapes, clearance_tol=0.0)
            if pair.overlap_volume > 1e-3
        ]
    for record in ctx.expectations:
        report.assertions.append(AssertionResult(**asdict(record)))
        if not record.passed:
            report.errors.append(
                BuildStageError(
                    stage=2,
                    code="ASSERTION_FAILED",
                    message=f"{record.name}: {record.message} (actual={record.actual}, expected={record.expected})",
                )
            )


def _verify(
    ctx: BuildContext,
    parts: dict[str, Part],
    report: BuildReport,
    *,
    mesh_config=None,
    assembly: Assembly | None = None,
):
    kernel = ctx.kernel
    report.stage_reached = 1
    shapes = {name: p.shape_id for name, p in parts.items()}
    precheck_si = getattr(kernel, "_precheck_self_intersections", None)
    if precheck_si is not None and len(parts) > 1:
        precheck_si(list(shapes.values()))
    checks = {
        name: _validate_shape(kernel, part.shape_id, part.allow_multi_solid)
        for name, part in parts.items()
    }
    for name, check in checks.items():
        if not _valid_body(check, parts[name].allow_multi_solid):
            report.errors.append(
                BuildStageError(
                    stage=1,
                    code="NON_MANIFOLD",
                    message=f"{name}: {check}",
                )
            )

    if not report.errors:
        report.stage_reached = 2
    entity_cache = _populate_bodies(kernel, parts, shapes, checks, report)
    if report.errors:
        return entity_cache
    _finalize_stage2(ctx, parts, shapes, report)
    return entity_cache


_MAX_PROTO_ABS_COORD = 1e11


def _transform_tessellation(
    proto: Tessellation,
    matrix: Mat4,
    placed_faces: tuple[EntityDescriptor, ...],
    placed_edges: tuple[EntityDescriptor, ...],
) -> Tessellation:
    if matrix == mat4_identity():
        return Tessellation(
            np.asarray(proto.positions, dtype=np.float32),
            np.asarray(proto.normals, dtype=np.float32),
            proto.indices,
            np.asarray(proto.edge_positions, dtype=np.float32),
            proto.face_tri_ranges,
            proto.edge_seg_ranges,
            placed_faces,
            placed_edges,
        )
    # Apply rigid placement in float64 before narrowing to float32 so large
    # offsetting coordinates cannot collapse before placement.
    m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    rot_t = np.ascontiguousarray(m[:3, :3].T)
    trans = m[:3, 3]
    positions = (
        (np.asarray(proto.positions, dtype=np.float64) @ rot_t + trans).astype(
            np.float32
        )
        if len(proto.positions)
        else np.empty((0, 3), dtype=np.float32)
    )
    normals = (
        (np.asarray(proto.normals, dtype=np.float64) @ rot_t).astype(np.float32)
        if len(proto.normals)
        else np.empty((0, 3), dtype=np.float32)
    )
    edge_positions = (
        (np.asarray(proto.edge_positions, dtype=np.float64) @ rot_t + trans).astype(
            np.float32
        )
        if len(proto.edge_positions)
        else np.empty((0, 3), dtype=np.float32)
    )
    return Tessellation(
        positions,
        normals,
        proto.indices,
        edge_positions,
        proto.face_tri_ranges,
        proto.edge_seg_ranges,
        placed_faces,
        placed_edges,
    )


def _effective_mesh_options(part: Part, config) -> MeshOptions:
    default_linear = float(config["linear"])
    default_angular = float(config["angular"])
    default_relative = bool(config.get("relative", False))
    override_mesh = bool(config.get("override_mesh", False))
    if part.mesh_options is not None and not override_mesh:
        return part.mesh_options
    return MeshOptions(
        linear_deflection=default_linear,
        angular_deflection=default_angular,
        relative=default_relative,
    )


def _tessellate_shape(
    kernel,
    shape_id,
    part: Part,
    config,
    *,
    geometry_only: bool = False,
    double_coords: bool = False,
) -> Tessellation:
    default_linear = config["linear"]
    default_angular = config["angular"]
    default_relative = bool(config.get("relative", False))
    override_mesh = bool(config.get("override_mesh", False))
    if geometry_only:
        fn = getattr(kernel, "_tessellate_geometry", None)
        if fn is not None:
            opts = _effective_mesh_options(part, config)
            return fn(shape_id, options=opts, double_coords=double_coords)
    if part.mesh_options is not None and not override_mesh:
        return kernel.tessellate(shape_id, options=part.mesh_options)
    if default_relative:
        return kernel.tessellate(
            shape_id,
            options=MeshOptions(
                linear_deflection=default_linear,
                angular_deflection=default_angular,
                relative=True,
            ),
        )
    return kernel.tessellate(shape_id, default_linear, default_angular)


def _coords_safe_for_proto_transform(proto_mesh: Tessellation, matrix: Mat4) -> bool:
    if (
        max(abs(matrix[3]), abs(matrix[7]), abs(matrix[11]))
        > _MAX_PROTO_ABS_COORD
    ):
        return False
    if (
        len(proto_mesh.positions)
        and float(np.max(np.abs(proto_mesh.positions))) > _MAX_PROTO_ABS_COORD
    ):
        return False
    return not (
        len(proto_mesh.edge_positions)
        and float(np.max(np.abs(proto_mesh.edge_positions))) > _MAX_PROTO_ABS_COORD
    )


def _meshes(kernel, parts, config, *, assembly: Assembly | None = None, entity_cache=None):
    result = []
    use_prototypes = (
        assembly is not None and kernel.capabilities().name == "occt"
    )
    rigid_matrix_fn = getattr(kernel, "_rigid_placement_matrix", None)
    proto_meshes = dict(getattr(kernel, "_prototype_meshes", {})) if use_prototypes else {}
    premesh = getattr(kernel, "_premesh_batch", None)
    if premesh is not None:
        batch = []
        for name, part in parts.items():
            if use_prototypes and name in assembly.nodes and rigid_matrix_fn is not None:
                node = assembly.nodes[name]
                if rigid_matrix_fn(node.part.shape_id, part.shape_id) is not None:
                    batch.append(
                        (node.part.shape_id, _effective_mesh_options(node.part, config))
                    )
                    continue
            batch.append((part.shape_id, _effective_mesh_options(part, config)))
        premesh([item for item in batch if item not in proto_meshes])
    for name, part in parts.items():
        mesh = None
        if use_prototypes and name in assembly.nodes and rigid_matrix_fn is not None:
            node = assembly.nodes[name]
            canonical_matrix = rigid_matrix_fn(node.part.shape_id, part.shape_id)
            if canonical_matrix is not None:
                eff_opts = _effective_mesh_options(node.part, config)
                proto_key = (node.part.shape_id, eff_opts)
                proto_mesh = proto_meshes.get(proto_key)
                if proto_mesh is None:
                    proto_mesh = _tessellate_shape(
                        kernel,
                        node.part.shape_id,
                        node.part,
                        config,
                        geometry_only=True,
                        double_coords=True,
                    )
                    proto_meshes[proto_key] = proto_mesh
                if _coords_safe_for_proto_transform(proto_mesh, canonical_matrix):
                    if entity_cache is not None and name in entity_cache:
                        placed_faces, placed_edges = entity_cache[name]
                    else:
                        placed_faces = tuple(kernel.entities(part.shape_id, "face"))
                        placed_edges = tuple(kernel.entities(part.shape_id, "edge"))
                    if len(placed_faces) == len(proto_mesh.face_tri_ranges) and len(
                        placed_edges
                    ) == len(proto_mesh.edge_seg_ranges):
                        mesh = _transform_tessellation(
                            proto_mesh,
                            canonical_matrix,
                            placed_faces,
                            placed_edges,
                        )
        if mesh is None:
            if entity_cache is not None and name in entity_cache and use_prototypes:
                raw_mesh = _tessellate_shape(
                    kernel, part.shape_id, part, config, geometry_only=True
                )
                placed_faces, placed_edges = entity_cache[name]
                if len(placed_faces) == len(raw_mesh.face_tri_ranges) and len(
                    placed_edges
                ) == len(raw_mesh.edge_seg_ranges):
                    mesh = Tessellation(
                        raw_mesh.positions,
                        raw_mesh.normals,
                        raw_mesh.indices,
                        raw_mesh.edge_positions,
                        raw_mesh.face_tri_ranges,
                        raw_mesh.edge_seg_ranges,
                        placed_faces,
                        placed_edges,
                    )
            if mesh is None:
                mesh = _tessellate_shape(kernel, part.shape_id, part, config)
        result.append((name, mesh, part.color))
    return result


def _export_obj(meshes, output_path: Path) -> None:
    import trimesh

    scene = trimesh.Scene()
    for name, mesh, _color in meshes:
        geom = trimesh.Trimesh(
            vertices=mesh.positions,
            faces=mesh.indices,
            vertex_normals=mesh.normals,
            process=False,
        )
        scene.add_geometry(geom, node_name=name, geom_name=name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(output_path), file_type="obj")


def _draw(config, renderer, *args, **kwargs):
    # A native abort leaves the marker in the private IPC directory. Python
    # exceptions and failures before/after the draw must never replay a build.
    if "draw_marker" not in config:  # Direct calls have no supervising process.
        return renderer(*args, **kwargs)
    marker = Path(config["draw_marker"])
    marker.touch(exist_ok=False)
    try:
        renderer(*args, **kwargs)
    finally:
        marker.unlink(missing_ok=True)


def _artifacts(
    ctx,
    parts,
    config,
    report,
    *,
    body_groups=None,
    render: bool | None = None,
    assembly: Assembly | None = None,
    entity_cache=None,
):
    directory = Path(config["args"]["directory"])
    meshes = _meshes(
        ctx.kernel, parts, config, assembly=assembly, entity_cache=entity_cache
    )
    pick_entries = []
    for name, mesh, _ in meshes:
        part = parts[name]
        face_info = ctx.face_provenance_info(part.shape_id, prov_id=part._prov_id)
        has_identity = any(ep.features or ep.tags for ep in face_info.values())
        edge_info = (
            ctx.edge_provenance_info(part.shape_id, prov_id=part._prov_id)
            if has_identity
            else {}
        )
        pick_entries.append((name, mesh, face_info, edge_info))
    should_render = config["render"] if render is None else render
    if should_render:
        report.stage_reached = 3
        from .renderer import render_contact_sheet

        sheet = "views/contact_sheet.png"

        def _write_files():
            write_glb(meshes, directory / "model.glb")
            write_pick_map(
                pick_entries,
                report.content_hash,
                directory / "pick_map.json",
                return_model=False,
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            writer_fut = pool.submit(_write_files)
            try:
                _draw(
                    config,
                    render_contact_sheet,
                    meshes,
                    directory / sheet,
                    title=Path(report.model_path).name,
                    body_groups=body_groups or None,
                )
            finally:
                writer_fut.result()
        report.artifacts.update(
            glb="model.glb", pick_map="pick_map.json", contact_sheet=sheet
        )
    else:
        write_glb(meshes, directory / "model.glb")
        write_pick_map(
            pick_entries,
            report.content_hash,
            directory / "pick_map.json",
            return_model=False,
        )
        report.artifacts.update(glb="model.glb", pick_map="pick_map.json")


def _export(kernel, parts, output, verify, *, assembly, source):
    destination = Path(output)

    def check_destination():
        check_output_path(source, destination)
        if destination.resolve() != destination:
            raise ValueError(
                f"STEP output path changed after resolution: {destination}"
            )
        check_regular_output_path(destination)

    check_destination()
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "ok": True,
        "output_path": output,
        "body_count": len(parts),
        "roundtrip_valid": None,
        "volume_drift_pct": None,
    }
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        assembly.export_step(staged)
        if verify:
            result.update(_verify_step_export(kernel, parts, staged))
        if result["ok"]:
            check_destination()
            staged.replace(destination)
    return result


def _verify_step_export(kernel, parts, staged: Path) -> dict:
    imported = kernel.import_step(str(staged))
    before = sum(kernel.mass_properties(p.shape_id).volume for p in parts.values())
    after = sum(kernel.mass_properties(s).volume for s in imported.values())
    if before <= 0:
        drift = 0.0 if after == 0 else float("inf")
    else:
        drift = 100 * abs(after - before) / before
    allowed = {name for name, part in parts.items() if part.allow_multi_solid}
    allow_all = len(allowed) == len(parts)

    def valid_import(name, shape):
        allow = allow_all or name in allowed
        return _valid_body(_validate_shape(kernel, shape, allow), allow)

    valid = (
        before > 0
        and len(imported) == len(parts)
        and drift < 0.5
        and all(valid_import(n, s) for n, s in imported.items())
    )
    return {
        "ok": valid,
        "roundtrip_valid": valid,
        "volume_drift_pct": drift,
        "imported_body_count": len(imported),
    }


def _inspect_step(kernel, path: str) -> dict:
    parts = []
    cylindrical_bores = getattr(kernel, "cylindrical_bores", None)
    for info in kernel.import_step_metadata(path):
        shape = info.shape_id
        faces = kernel.entities(shape, "face")
        parts.append(
            {
                "name": info.name,
                "color": info.color,
                "material_name": info.material_name,
                "density_g_cm3": info.density_g_cm3,
                "group": info.group,
                "bbox": asdict(kernel.bounding_box(shape)),
                "volume": kernel.mass_properties(shape).volume,
                "face_count": len(faces),
                "edge_count": len(kernel.entities(shape, "edge")),
                "hole_summary": cylindrical_bores(shape) if cylindrical_bores else [],
            }
        )
    return {"ok": True, "step_path": path, "body_count": len(parts), "parts": parts}


def _query_geometry(kernel, parts: dict[str, Part], args: dict) -> dict:
    body, query = args["body"], args["query"]
    if body not in parts:
        raise ValueError(f"Unknown body: {body}")
    part = parts[body]

    def require(name):
        value = args.get(name)
        if value is None:
            raise ValueError(f"Geometry query {query!r} requires {name}")
        return value

    # Use the same body order as pick-map generation when allocating topology IDs.
    if query in (
        "eval_face",
        "eval_edge",
        "adjacent_faces",
        "face_edges",
        "edge_faces",
        "tangent_edges",
    ):
        _prime_entities(kernel, parts)
    match query:
        case "principal_inertia":
            result = asdict(part.principal_inertia())
        case "classify_point":
            result = part.classify_point(require("point"), tol=args["tol"])
        case "classify_points":
            result = part.classify_points(require("points"), tol=args["tol"])
        case "closest_point":
            result = asdict(part.closest_point(require("point")))
        case "eval_face":
            result = asdict(
                part.eval_face(
                    require("face_id"), u_norm=args["u_norm"], v_norm=args["v_norm"]
                )
            )
        case "eval_edge":
            result = asdict(part.eval_edge(require("edge_id"), args["t_norm"]))
        case "adjacent_faces":
            result = [asdict(face) for face in part.adjacent_faces(require("face_id"))]
        case "face_edges":
            result = [asdict(edge) for edge in part.edges_of_face(require("face_id"))]
        case "edge_faces":
            result = [asdict(face) for face in part.faces_of_edge(require("edge_id"))]
        case "tangent_edges":
            result = [
                asdict(edge)
                for edge in part.tangent_edges(
                    require("edge_id"), args["angle_tol_deg"]
                )
            ]
        case _:
            raise ValueError(f"Unknown geometry query: {query}")
    return {"body": body, "query": query, "result": result}


def _execute(ctx, config, report):
    action, args = config["action"], config["args"]
    kernel = ctx.kernel
    if action == "inspect_step":
        return _inspect_step(kernel, report.model_path)
    model, cls = _load(config, report)
    body_groups = {}
    if isinstance(model, Assembly):
        parts = {name: node.placed for name, node in model.nodes.items()}
        body_groups = {
            name: node.group for name, node in model.nodes.items() if node.group
        }
    else:
        parts = model
    assembly_model = model if isinstance(model, Assembly) else None
    if action == "verify_poses":
        if assembly_model is None:
            raise ValueError("Pose verification requires an Assembly model")
        poses = args.get("poses")
        if isinstance(poses, dict):
            multi_axis = {
                name
                for name, joint in assembly_model.joints.items()
                if joint.kind in ("cylindrical", "ball")
            }
            # JSON has no tuple type. Leave validation to Joint.motion.
            args["poses"] = {
                name: {
                    joint: tuple(value)
                    if joint in multi_axis and isinstance(value, list)
                    else value
                    for joint, value in pose.items()
                }
                if isinstance(pose, dict)
                else pose
                for name, pose in poses.items()
            }
        return asdict(assembly_model.verify_poses(**args))
    if action == "query_geometry":
        return _query_geometry(kernel, parts, args)
    if action in ("build", "sample"):
        entity_cache = _verify(
            ctx,
            parts,
            report,
            mesh_config=config if action == "build" else None,
            assembly=assembly_model,
        )
        if action == "build" and not report.errors:
            if config["sweep"]:
                _artifacts(
                    ctx,
                    parts,
                    config,
                    report,
                    render=False,
                    assembly=assembly_model,
                    entity_cache=entity_cache,
                )
                samples = cls.sweep_samples(initial=report.params_values)
                return [[label, params] for label, params in samples]
            _artifacts(
                ctx,
                parts,
                config,
                report,
                body_groups=body_groups,
                assembly=assembly_model,
                entity_cache=entity_cache,
            )
        return None
    if action == "contact_sheet":
        from .renderer import render_contact_sheet

        directory = Path(args["directory"])
        meshes = _meshes(kernel, parts, config, assembly=assembly_model)
        report.stage_reached = 3
        sheet = "views/contact_sheet.png"
        _draw(
            config,
            render_contact_sheet,
            meshes,
            directory / sheet,
            title=Path(report.model_path).name,
            body_groups=body_groups or None,
        )
        report.artifacts["contact_sheet"] = sheet
        return None
    if action in ("export", "export_format", "bom"):
        if isinstance(model, Assembly):
            assembly = model
        else:
            ((name, part),) = parts.items()
            assembly = Assembly(name).add(name, part)
        if action == "export":
            return _export(
                kernel, parts, assembly=assembly, source=Path(report.model_path), **args
            )
        if action == "export_format":
            out_path = Path(args["output"])
            fmt = args["fmt"]
            schema = args.get("schema")
            ascii_mode = bool(args.get("ascii_mode", False))
            lin = args.get("linear_deflection")
            ang = args.get("angular_deflection")
            rel = bool(args.get("relative", False))
            explicit_mesh = (lin is not None) or (ang is not None) or rel
            if explicit_mesh:
                mesh_opts: MeshOptions | None = MeshOptions(
                    linear_deflection=float(lin)
                    if lin is not None
                    else float(config["linear"]),
                    angular_deflection=float(ang)
                    if ang is not None
                    else float(config["angular"]),
                    relative=rel,
                )
            else:
                mesh_opts = None
            defaults = MeshOptions(config["linear"], config["angular"])

            out_path.parent.mkdir(parents=True, exist_ok=True)
            if fmt == "step":
                assembly.export_step(out_path, schema=schema)
            elif fmt == "iges":
                assembly.export_iges(out_path)
            elif fmt == "brep":
                shape_ids = [p.shape_id for p in parts.values()]
                kernel.export_brep(
                    shape_ids[0] if len(shape_ids) == 1 else shape_ids, str(out_path)
                )
            elif fmt == "stl":
                assembly.export_stl(
                    out_path,
                    ascii_mode=ascii_mode,
                    mesh_options=mesh_opts,
                    default_mesh_options=defaults,
                )
            elif fmt in ("glb", "gltf"):
                assembly.export_gltf(
                    out_path,
                    binary=(fmt == "glb"),
                    mesh_options=mesh_opts,
                    default_mesh_options=defaults,
                )
            elif fmt == "obj":
                mesh_cfg = dict(config)
                if explicit_mesh and mesh_opts is not None:
                    mesh_cfg["linear"] = mesh_opts.linear_deflection
                    mesh_cfg["angular"] = mesh_opts.angular_deflection
                    mesh_cfg["relative"] = mesh_opts.relative
                    mesh_cfg["override_mesh"] = True
                _export_obj(
                    _meshes(kernel, parts, mesh_cfg, assembly=assembly_model), out_path
                )
            return {
                "ok": True,
                "output_path": str(out_path),
                "format": fmt,
                "body_count": len(parts),
            }
        bom = assembly.bom()
        result = {
            "bom": bom.to_dict(),
            "mass_properties": asdict(assembly.mass_properties()),
        }
        if args.get("csv"):
            result["csv"] = bom.to_csv()
        return result
    if action == "inspect":
        _prime_entities(kernel, parts)
        part = parts[args["body"]]
        shape = part.shape_id
        if args["kind"] == "face":
            prov_info = ctx.face_provenance_info(shape, prov_id=part._prov_id)
        elif args["kind"] == "edge":
            face_info = ctx.face_provenance_info(shape, prov_id=part._prov_id)
            prov_info = (
                ctx.edge_provenance_info(shape, prov_id=part._prov_id)
                if any(ep.features or ep.tags for ep in face_info.values())
                else {}
            )
        else:
            prov_info = {}
        entries = []
        for e in kernel.entities(shape, args["kind"]):
            ep = prov_info.get(e.id)
            entries.append(
                dict(
                    **asdict(e),
                    provenance=(ep.source or None) if ep is not None else None,
                    features=list(ep.features) if ep is not None else [],
                    tags=list(ep.tags) if ep is not None else [],
                )
            )
        return entries
    if action == "measure":
        a, b = args["body_a"], args["body_b"]
        first = parts[a].shape_id
        result = {"mass_properties": asdict(kernel.mass_properties(first))}
        if b is not None:
            second = parts[b].shape_id
            pairs = ctx.check_interferences({a: first, b: second})
            result.update(
                min_distance=asdict(kernel.min_distance(first, second)),
                interference=asdict(pairs[0]) if pairs else None,
            )
        return result
    if action == "render":
        from .renderer import render_custom_view

        selection = {n: parts[n] for n in args["bodies"]} if args["bodies"] else parts
        _prime_entities(kernel, parts if args["highlights"] else selection)
        _draw(
            config,
            render_custom_view,
            _meshes(kernel, selection, config, assembly=assembly_model),
            Path(args["output"]),
            CameraSpec.model_validate(args["camera"]),
            SectionPlaneSpec.model_validate(args["plane"]) if args["plane"] else None,
            [tuple(pair) for pair in args["highlights"] or []],
        )
        return None
    if action == "export_drawing":
        from cad.dsl.drawing import (
            THREE_VIEW_ORDER,
            resolve_view_dir,
            write_dxf,
            write_svg,
        )

        out_path = Path(args["output"])
        suffix = out_path.suffix.lower()
        if suffix not in (".svg", ".dxf"):
            raise ValueError(
                f"Unsupported drawing format {suffix!r}; expected .svg or .dxf"
            )
        view = str(args.get("view") or ("3view" if suffix == ".svg" else "top")).lower()
        include_hidden = bool(args.get("include_hidden", True))
        section_plane = None
        if args.get("plane"):
            spec = SectionPlaneSpec.model_validate(args["plane"])
            section_plane = Plane.from_normal(spec.origin, spec.normal)
        shape_ids = [part.shape_id for part in parts.values()]
        title = args.get("title") or Path(report.model_path).stem

        if suffix == ".svg":
            if view == "3view":
                views = {
                    name: kernel.project_hlr(
                        shape_ids,
                        resolve_view_dir(name),
                        include_hidden=include_hidden,
                        section_plane=section_plane,
                    )
                    for name in THREE_VIEW_ORDER
                }
                write_svg(
                    views,
                    out_path,
                    show_hidden=include_hidden,
                    title=title,
                )
                edge_count = sum(len(p.edges) for p in views.values())
            else:
                proj = kernel.project_hlr(
                    shape_ids,
                    resolve_view_dir(view),
                    include_hidden=include_hidden,
                    section_plane=section_plane,
                )
                write_svg(
                    proj,
                    out_path,
                    show_hidden=include_hidden,
                    title=title,
                )
                edge_count = len(proj.edges)
        else:
            if view == "3view":
                raise ValueError(
                    "DXF export requires a single view (front, back, top, bottom, left, right, iso); got '3view'"
                )
            proj = kernel.project_hlr(
                shape_ids,
                resolve_view_dir(view),
                include_hidden=include_hidden,
                section_plane=section_plane,
            )
            write_dxf(proj, out_path, include_hidden=include_hidden)
            edge_count = len(proj.edges)

        return {
            "ok": True,
            "output_path": str(out_path),
            "format": suffix.lstrip("."),
            "view": view,
            "edge_count": edge_count,
        }
    raise ValueError(f"Unknown action {action}")


def _error(exc, report):
    line = exc.lineno if isinstance(exc, SyntaxError) else None
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == report.model_path:
            line = frame.lineno
    message = str(exc) or type(exc).__name__
    code, op = type(exc).__name__, None
    if isinstance(exc, KernelError):
        code, op = exc.code, exc.op
        if exc.entity_ids:
            message += f" entity_ids={exc.entity_ids}"
    return BuildStageError(
        stage=report.stage_reached,
        code=code,
        message=message,
        line=line,
        op=op,
        traceback=traceback.format_exc(),
    )


def main():
    # Disconnect stdout from model / native output before executing user code.
    os.dup2(2, 1)
    output = Path(sys.argv[1])
    config = json.load(sys.stdin)
    report = BuildReport.model_validate(config["report"])
    value = None
    try:
        _limit_memory(config["memory_limit_mb"])
        if config["render"] and config["action"] == "build" and not config["sweep"]:
            # Launch the isolated OpenGL probe during native kernel startup.
            # Join before running any model code or forking prototype jobs.
            from .renderer import _vtk_available

            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(_vtk_available)
                kernel = get_kernel(report.kernel)
        else:
            kernel = get_kernel(report.kernel)
        try:
            with build_context(kernel, model_file=report.model_path) as ctx:
                if hasattr(kernel, "_parallel_jobs"):
                    kernel._parallel_jobs = True
                if config["action"] == "build":
                    ctx.prototype_options = MeshOptions(config["linear"], config["angular"])
                value = _execute(ctx, config, report)
        finally:
            if hasattr(kernel, "fallbacks"):
                report.fallbacks = [
                    FallbackReport(
                        op=rec.op,
                        strategy=rec.strategy,
                        reason=rec.reason,
                        original_params=dict(rec.original_params),
                        applied_params=dict(rec.applied_params),
                        geometry_changed=bool(rec.geometry_changed),
                    )
                    for rec in kernel.fallbacks()
                ]
            kernel.close()
    # A script can also raise SystemExit. Preserve its location for the caller.
    except BaseException as exc:  # noqa: BLE001
        report.errors.append(_error(exc, report))
    report.ok = not report.errors
    output.write_text(
        f'{{"report":{report.model_dump_json()},"value":{json.dumps(value)}}}',
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
