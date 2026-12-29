"""Single-use model interpreter. Only JSON and derived artifacts leave this process."""

import inspect
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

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
from cad.kernel.protocol import MeshOptions, Plane, ValidationResult

from .artifacts import write_glb, write_pick_map
from .models import (
    AssertionResult,
    BodyReport,
    BuildReport,
    BuildStageError,
    CameraSpec,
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


def _valid_body(check: ValidationResult, allow_multi_solid: bool) -> bool:
    return (
        check.valid
        and check.is_closed_manifold
        and check.solid_count >= 1
        and (allow_multi_solid or check.solid_count == 1)
    )


def _verify(ctx: BuildContext, parts: dict[str, Part], report: BuildReport):
    kernel = ctx.kernel
    report.stage_reached = 1
    shapes = {name: p.shape_id for name, p in parts.items()}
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
        try:
            bbox = asdict(kernel.bounding_box(shape))
        except KernelError:
            if not invalid:
                raise
            bbox = {"min_pt": (0.0, 0.0, 0.0), "max_pt": (0.0, 0.0, 0.0)}
        try:
            mass = asdict(kernel.mass_properties(shape))
        except KernelError:
            if not invalid:
                raise
            mass = {
                "volume": 0.0,
                "surface_area": 0.0,
                "center_of_mass": (0.0, 0.0, 0.0),
                "inertia_tensor": (
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 0.0),
                ),
            }
        holes = [
            {
                "radius": f.radius,
                "axis": f.normal_or_axis,
                "centroid": f.centroid,
                "area": f.area_or_length,
            }
            for f in faces
            if f.geom_type == "cylinder"
        ]
        report.bodies.append(
            BodyReport(
                name=name,
                **asdict(check),
                bbox=bbox,
                **mass,
                face_count=len(faces),
                edge_count=len(edges),
                hole_summary=holes,
            )
        )
    if report.errors:
        return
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


def _meshes(kernel, parts, config):
    result = []
    default_linear = config["linear"]
    default_angular = config["angular"]
    default_relative = bool(config.get("relative", False))
    override_mesh = bool(config.get("override_mesh", False))
    for name, part in parts.items():
        if part.mesh_options is not None and not override_mesh:
            mesh = kernel.tessellate(part.shape_id, options=part.mesh_options)
        elif default_relative:
            mesh = kernel.tessellate(
                part.shape_id,
                options=MeshOptions(
                    linear_deflection=default_linear,
                    angular_deflection=default_angular,
                    relative=True,
                ),
            )
        else:
            mesh = kernel.tessellate(part.shape_id, default_linear, default_angular)
        result.append((name, mesh, part.color))
    return result


_EXPORT_EXTENSIONS: dict[str, str] = {
    ".step": "step",
    ".stp": "step",
    ".iges": "iges",
    ".igs": "iges",
    ".brep": "brep",
    ".brp": "brep",
    ".stl": "stl",
    ".obj": "obj",
    ".glb": "glb",
    ".gltf": "gltf",
}
_VALID_EXPORT_FORMATS = frozenset(_EXPORT_EXTENSIONS.values())


def _resolve_export_format(fmt: str, output_path: Path) -> str:
    normalized = str(fmt or "auto").strip().lower()
    if normalized == "auto":
        suffix = output_path.suffix.lower()
        resolved = _EXPORT_EXTENSIONS.get(suffix)
        if resolved is None:
            raise ValueError(
                f"Cannot infer export format from extension {suffix!r}; pass --format explicitly"
            )
        return resolved
    if normalized not in _VALID_EXPORT_FORMATS:
        raise ValueError(
            f"Unsupported export format {fmt!r}; expected one of {sorted(_VALID_EXPORT_FORMATS)}"
        )
    return normalized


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


def _artifacts(
    ctx, parts, config, report, *, body_groups=None, render: bool | None = None
):
    directory = Path(config["args"]["directory"])
    meshes = _meshes(ctx.kernel, parts, config)
    write_glb(meshes, directory / "model.glb")
    write_pick_map(
        [
            (name, mesh, ctx.face_provenance(parts[name].shape_id))
            for name, mesh, _ in meshes
        ],
        report.content_hash,
        directory / "pick_map.json",
    )
    report.artifacts.update(glb="model.glb", pick_map="pick_map.json")
    if config["render"] if render is None else render:
        report.stage_reached = 3
        from .renderer import render_contact_sheet

        sheet = "views/contact_sheet.png"
        render_contact_sheet(
            meshes,
            directory / sheet,
            title=Path(report.model_path).name,
            body_groups=body_groups or None,
        )
        report.artifacts["contact_sheet"] = sheet


def _export(kernel, parts, output, verify, *, assembly=None):
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    if assembly is not None:
        assembly.export_step(output)
    else:
        kernel.export_step(
            {n: (p.shape_id, mat4_identity()) for n, p in parts.items()}, output
        )
    result = {
        "ok": True,
        "output_path": output,
        "body_count": len(parts),
        "roundtrip_valid": None,
        "volume_drift_pct": None,
    }
    if verify:
        imported = kernel.import_step(output)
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
        result.update(
            ok=valid,
            roundtrip_valid=valid,
            volume_drift_pct=drift,
            imported_body_count=len(imported),
        )
    return result


def _execute(ctx, config, report):
    model, cls = _load(config, report)
    action, args = config["action"], config["args"]
    body_groups = {}
    if isinstance(model, Assembly):
        parts = {name: node.placed for name, node in model.nodes.items()}
        body_groups = {
            name: node.group for name, node in model.nodes.items() if node.group
        }
    else:
        parts = model
    kernel = ctx.kernel
    if action in ("build", "sample"):
        _verify(ctx, parts, report)
        if action == "build" and not report.errors:
            if config["sweep"]:
                _artifacts(ctx, parts, config, report, render=False)
                samples = cls.sweep_samples(initial=report.params_values)
                return [[label, params] for label, params in samples]
            _artifacts(ctx, parts, config, report, body_groups=body_groups)
        return None
    if action == "contact_sheet":
        from .renderer import render_contact_sheet

        directory = Path(args["directory"])
        meshes = _meshes(kernel, parts, config)
        report.stage_reached = 3
        sheet = "views/contact_sheet.png"
        render_contact_sheet(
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
            return _export(kernel, parts, assembly=assembly, **args)
        if action == "export_format":
            out_path = Path(args["output"])
            fmt = _resolve_export_format(args.get("fmt", "auto"), out_path)
            schema = args.get("schema", "AP242DIS")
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
            elif len(parts) == 1:
                mesh_opts = next(iter(parts.values())).mesh_options
            else:
                mesh_opts = None

            out_path.parent.mkdir(parents=True, exist_ok=True)
            if fmt == "step":
                assembly.export_step(out_path, schema=schema)
            elif fmt == "iges":
                assembly.export_iges(out_path)
            elif fmt == "brep":
                if len(parts) == 1:
                    kernel.export_brep(
                        next(iter(parts.values())).shape_id, str(out_path)
                    )
                else:
                    shape_ids = [p.shape_id for p in parts.values()]
                    combined = kernel.boolean("union", shape_ids[0], shape_ids[1:])
                    kernel.export_brep(combined, str(out_path))
            elif fmt == "stl":
                assembly.export_stl(
                    out_path, ascii_mode=ascii_mode, mesh_options=mesh_opts
                )
            elif fmt in ("glb", "gltf"):
                assembly.export_gltf(
                    out_path, binary=(fmt == "glb"), mesh_options=mesh_opts
                )
            elif fmt == "obj":
                mesh_cfg = dict(config)
                if explicit_mesh and mesh_opts is not None:
                    mesh_cfg["linear"] = mesh_opts.linear_deflection
                    mesh_cfg["angular"] = mesh_opts.angular_deflection
                    mesh_cfg["relative"] = mesh_opts.relative
                    mesh_cfg["override_mesh"] = True
                _export_obj(_meshes(kernel, parts, mesh_cfg), out_path)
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
        shape = parts[args["body"]].shape_id
        provenance = ctx.face_provenance(shape) if args["kind"] == "face" else {}
        return [
            dict(**asdict(e), provenance=provenance.get(e.id))
            for e in kernel.entities(shape, args["kind"])
        ]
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
        render_custom_view(
            _meshes(kernel, selection, config),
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
    # Hand the session ID to the parent before any model code runs, then
    # disconnect the descriptor so native output cannot corrupt the ID.
    os.write(1, f"{os.getpid()}\n".encode())
    os.dup2(2, 1)
    output = Path(sys.argv[1])
    config = json.load(sys.stdin)
    report = BuildReport.model_validate(config["report"])
    value = None
    try:
        _limit_memory(config["memory_limit_mb"])
        kernel = get_kernel(report.kernel)
        try:
            with build_context(kernel, model_file=report.model_path) as ctx:
                value = _execute(ctx, config, report)
        finally:
            kernel.close()
    # A script can also raise SystemExit. Preserve its location for the caller.
    except BaseException as exc:  # noqa: BLE001
        report.errors.append(_error(exc, report))
    report.ok = not report.errors
    output.write_text(
        json.dumps({"report": report.model_dump(mode="json"), "value": value}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
