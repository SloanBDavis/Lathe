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
from cad.kernel import get_kernel

from .artifacts import write_glb, write_pick_map
from .models import (
    AssertionResult,
    BodyReport,
    BuildReport,
    BuildStageError,
    CameraSpec,
    InterferenceReport,
    SectionPlaneSpec,
    SweepReport,
    SweepSampleReport,
)
from .sandbox import BuildOptions, _invoke, _report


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
        parts = {result.name or "part": result}
    elif isinstance(result, Assembly) and result.nodes:
        parts = {name: node.placed for name, node in result.nodes.items()}
    else:
        raise TypeError("build() or RESULT must provide a Part or nonempty Assembly")
    return parts, cls


def _verify(ctx: BuildContext, parts: dict[str, Part], report: BuildReport):
    kernel = ctx.kernel
    report.stage_reached = 1
    shapes = {name: p.shape_id for name, p in parts.items()}
    checks = {name: kernel.validate(shape) for name, shape in shapes.items()}
    for name, check in checks.items():
        if not check.valid or not check.is_closed_manifold or check.solid_count < 1:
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
        faces = kernel.entities(shape, "face")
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
                **asdict(checks[name]),
                bbox=asdict(kernel.bounding_box(shape)),
                **asdict(kernel.mass_properties(shape)),
                face_count=len(faces),
                edge_count=len(kernel.entities(shape, "edge")),
                hole_summary=holes,
            )
        )
    if report.errors:
        return
    if len(parts) > 1:
        # Record collisions independently of the model's fit/clearance policy.
        report.interferences = [
            InterferenceReport(**asdict(pair))
            for pair in kernel.interference(shapes, clearance_tol=0.0)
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


def _samples(config, base: BuildReport, samples) -> SweepReport:
    results = []
    for label, params in samples:
        opts = BuildOptions(
            kernel=base.kernel,
            params_override=params,
            render_views=False,
            memory_limit_mb=config["memory_limit_mb"],
            timeout_s=config["timeout"],
        )
        report, _ = _invoke(
            _report(Path(base.model_path), opts, ""),
            config["source"],
            opts,
            "sample",
            directory=config["args"]["directory"],
        )
        results.append(
            SweepSampleReport(
                label=label,
                params=params,
                ok=report.ok,
                valid=bool(report.bodies)
                and all(b.valid and b.is_closed_manifold for b in report.bodies),
                total_volume=sum(b.volume for b in report.bodies)
                if report.bodies
                else None,
                error="; ".join(e.message for e in report.errors) or None,
            )
        )
    return SweepReport(
        ran=bool(results), passed=all(r.ok for r in results), samples=results
    )


def _meshes(kernel, parts, config):
    return [
        (
            name,
            kernel.tessellate(part.shape_id, config["linear"], config["angular"]),
            part.color,
        )
        for name, part in parts.items()
    ]


def _artifacts(ctx, parts, config, report):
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
    if config["render"]:
        report.stage_reached = 3
        from .renderer import render_contact_sheet

        sheet = "views/contact_sheet.png"
        render_contact_sheet(
            meshes, directory / sheet, title=Path(report.model_path).name
        )
        report.artifacts["contact_sheet"] = sheet


def _export(kernel, parts, output, verify):
    Path(output).parent.mkdir(parents=True, exist_ok=True)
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
        drift = 100 * abs(after - before) / before
        checks = [kernel.validate(s) for s in imported.values()]
        valid = (
            len(imported) == len(parts)
            and drift < 0.5
            and all(c.valid and c.is_closed_manifold for c in checks)
        )
        result.update(
            ok=valid,
            roundtrip_valid=valid,
            volume_drift_pct=drift,
            imported_body_count=len(imported),
        )
    return result


def _execute(ctx, config, report):
    parts, cls = _load(config, report)
    action, args = config["action"], config["args"]
    kernel = ctx.kernel
    if action in ("build", "sample"):
        _verify(ctx, parts, report)
        if action == "build" and not report.errors:
            if config["sweep"]:
                report.sweep = _samples(config, report, cls.sweep_samples())
                if not report.sweep.passed:
                    failed = ", ".join(
                        s.label for s in report.sweep.samples if not s.ok
                    )
                    report.errors.append(
                        BuildStageError(stage=2, code="SWEEP_FAILED", message=failed)
                    )
                    return None
            _artifacts(ctx, parts, config, report)
        return None
    if action == "export":
        return _export(kernel, parts, **args)
    if action == "inspect":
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
            pairs = kernel.interference({a: first, b: second})
            result.update(
                min_distance=asdict(kernel.min_distance(first, second)),
                interference=asdict(pairs[0]) if pairs else None,
            )
        return result
    if action == "render":
        from .renderer import render_custom_view

        selection = {n: parts[n] for n in args["bodies"]} if args["bodies"] else parts
        render_custom_view(
            _meshes(kernel, selection, config),
            Path(args["output"]),
            CameraSpec.model_validate(args["camera"]),
            SectionPlaneSpec.model_validate(args["plane"]) if args["plane"] else None,
            [tuple(pair) for pair in args["highlights"] or []],
        )
        return None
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
