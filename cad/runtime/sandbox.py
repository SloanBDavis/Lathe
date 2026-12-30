"""Process isolation and caching for CAD builds and exact kernel queries."""

import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import ValidationError

from cad._export_paths import check_export_paths

from .artifacts import CacheManager, compute_content_hash
from .models import (
    BuildReport,
    BuildStageError,
    CameraSpec,
    PickMap,
    SectionPlaneSpec,
    SweepReport,
    SweepSampleReport,
)

GeometryQueryKind = Literal[
    "principal_inertia",
    "classify_point",
    "classify_points",
    "closest_point",
    "eval_face",
    "eval_edge",
    "adjacent_faces",
    "face_edges",
    "edge_faces",
    "tangent_edges",
]


@dataclass
class BuildOptions:
    kernel: str = "occt"
    params_override: dict[str, Any] | None = None
    run_sweep: bool = False
    render_views: bool = True
    use_cache: bool = True
    timeout_s: float = 30.0
    memory_limit_mb: int | None = 4096
    cache_root: Path | None = None
    linear_deflection: float = 0.05
    angular_deflection: float = 0.25

    def __post_init__(self):
        if not 0 < self.timeout_s < math.inf:
            raise ValueError("timeout must be positive and finite")


def _report(path: Path, options: BuildOptions, key: str) -> BuildReport:
    return BuildReport(
        ok=False,
        stage_reached=0,
        kernel=options.kernel,
        model_path=str(path),
        content_hash=key,
        build_time_ms=0,
        params_values={},
        params_schema={},
        bodies=[],
        interferences=[],
        assertions=[],
        artifacts={},
    )


_WORKER_CWD = Path(__file__).resolve().parents[2]


def _worker_env(*, force_software_render: bool = False) -> dict[str, str]:
    lp_threads = str(min(8, os.cpu_count() or 4))
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        LP_NUM_THREADS=lp_threads,
        PYTHONHASHSEED="0",
    )
    if force_software_render:
        env["CAD_FORCE_SOFTWARE_RENDER"] = "1"
    return env


def _kill_proc_group(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "posix" and proc.pid > 1:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    if proc.poll() is None:
        with suppress(OSError, subprocess.SubprocessError):
            proc.kill()
    with suppress(OSError, subprocess.SubprocessError):
        proc.wait(timeout=2.0)


def _run_worker_once(
    config: dict[str, Any],
    result_path: Path,
    timeout_s: float,
    env: dict[str, str],
) -> tuple[int | None, bool]:
    """Run one isolated worker process and guarantee group cleanup, pipe close, and reap."""
    deadline = time.monotonic() + timeout_s
    payload = json.dumps(config).encode()
    proc = subprocess.Popen(
        [sys.executable, "-m", "cad.runtime._worker", str(result_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        cwd=_WORKER_CWD,
        env=env,
    )
    timed_out = False
    try:
        try:
            try:
                proc.communicate(input=payload, timeout=max(0, deadline - time.monotonic()))
            except BrokenPipeError:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_proc_group(proc)
        return proc.returncode, timed_out
    finally:
        if proc.stdin is not None:
            with suppress(OSError):
                proc.stdin.close()
        _kill_proc_group(proc)


def _invoke(
    report: BuildReport,
    source: str,
    options: BuildOptions,
    action: str,
    **args,
):
    """Keep IPC separate from model and native-library stdout/stderr."""
    config = {
        "report": report.model_dump(),
        "source": source,
        "action": action,
        "args": args,
        "overrides": options.params_override,
        "memory_limit_mb": options.memory_limit_mb,
        "linear": options.linear_deflection,
        "angular": options.angular_deflection,
        "render": options.render_views,
        "sweep": options.run_sweep,
    }
    render_capable = action in ("contact_sheet", "render") or (
        action == "build" and options.render_views
    )
    force_sw = os.environ.get("CAD_FORCE_SOFTWARE_RENDER") == "1"

    deadline = time.monotonic() + options.timeout_s
    for attempt in range(2):
        env = _worker_env(force_software_render=force_sw)
        with TemporaryDirectory(dir=args.get("directory")) as tmp:
            result = Path(tmp) / "result.json"
            marker = Path(tmp) / "drawing"
            config["draw_marker"] = str(marker)
            remaining = deadline - time.monotonic()
            returncode, timed_out = (
                _run_worker_once(config, result, remaining, env)
                if remaining > 0 else (None, True)
            )
            if timed_out:
                report.errors.append(
                    BuildStageError(
                        stage=0,
                        code="TIMEOUT",
                        message=f"Build exceeded {options.timeout_s:g}s",
                    )
                )
                return report, None
            if returncode == 0 and result.is_file():
                data = json.loads(result.read_bytes())
                return BuildReport.model_validate(data["report"]), data["value"]
            # Parent-side recovery: if a render-capable worker crashes/aborts
            # (e.g. stale positive VTK probe cache on a changed display), invalidate
            # the probe cache and retry once with software rendering.
            if attempt == 0 and render_capable and not force_sw and marker.is_file():
                from .renderer import _invalidate_vtk_probe_cache

                _invalidate_vtk_probe_cache()
                force_sw = True
                continue
            report.errors.append(
                BuildStageError(
                    stage=0,
                    code="WORKER_FAILED",
                    message=f"Worker exited without a result (status {returncode})",
                )
            )
            return report, None
    return report, None


def _run_sweep_samples(
    path: Path,
    source: str,
    options: BuildOptions,
    samples_spec: Sequence[Sequence[Any]],
    directory: str,
) -> SweepReport:
    results = []
    for label, params in samples_spec:
        sample_opts = replace(
            options,
            params_override=params,
            render_views=False,
            run_sweep=False,
        )
        sample_report, _ = _invoke(
            _report(path, sample_opts, ""),
            source,
            sample_opts,
            "sample",
            directory=directory,
        )
        results.append(
            SweepSampleReport(
                label=label,
                params=params,
                ok=sample_report.ok,
                valid=bool(sample_report.bodies)
                and all(b.valid and b.is_closed_manifold for b in sample_report.bodies),
                total_volume=sum(b.volume for b in sample_report.bodies)
                if sample_report.bodies
                else None,
                error="; ".join(
                    f"{e.code}: {e.message}" if e.code else e.message
                    for e in sample_report.errors
                )
                or None,
            )
        )
    return SweepReport(
        ran=bool(results), passed=all(r.ok for r in results), samples=results
    )


def _valid_cached_report(
    cache: CacheManager,
    key: str,
    model_path: Path,
    required_artifacts: Sequence[str],
) -> BuildReport | None:
    cached = cache.load_report(key)
    if not (
        cached is not None
        and cached.ok
        and cached.content_hash == key
        and cached.model_path == str(model_path)
        and all(
            k in cached.artifacts and Path(cached.artifacts[k]).is_file()
            for k in required_artifacts
        )
    ):
        return None
    if "pick_map" in required_artifacts:
        try:
            pick_map = PickMap.model_validate_json(
                Path(cached.artifacts["pick_map"]).read_bytes()
            )
        except (OSError, ValidationError):
            return None
        if pick_map.content_hash != key:
            return None
    return cached


def build_model(
    model_path: str | Path, options: BuildOptions | None = None
) -> BuildReport:
    start = time.monotonic()
    path = Path(model_path).resolve()
    opts = options or BuildOptions()
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        report = _report(path, opts, "")
        report.errors.append(
            BuildStageError(stage=0, code="IO_ERROR", message=str(exc))
        )
        return report

    # Compile this exact snapshot in every worker, including boundary samples.
    extra = {}
    if (opts.linear_deflection, opts.angular_deflection) != (0.05, 0.25):
        extra["mesh"] = json.dumps(
            [opts.linear_deflection, opts.angular_deflection]
        ).encode()
    key = compute_content_hash(source, opts.params_override, opts.kernel, extra)
    cache = CacheManager((opts.cache_root or path.parent / ".cad-cache").resolve())
    entry = cache.entry_dir(key)
    if opts.use_cache and not opts.run_sweep and cache.has_valid_build(key):
        required = (
            ("glb", "pick_map", "contact_sheet")
            if opts.render_views
            else ("glb", "pick_map")
        )
        cached = _valid_cached_report(cache, key, path, required)
        if cached is not None:
            return cached

    with TemporaryDirectory(dir=entry) as tmp:
        report, sweep_specs = _invoke(
            _report(path, opts, key),
            source,
            opts,
            "build",
            directory=tmp,
        )
        if opts.run_sweep and not report.errors:
            report.sweep = _run_sweep_samples(
                path, source, opts, sweep_specs or [], tmp
            )
            if not report.sweep.passed:
                failed = ", ".join(s.label for s in report.sweep.samples if not s.ok)
                report.errors.append(
                    BuildStageError(stage=2, code="SWEEP_FAILED", message=failed)
                )
                report.ok = False
            elif opts.render_views:
                cs_opts = replace(opts, run_sweep=False)
                cs_report, _ = _invoke(
                    _report(path, cs_opts, key),
                    source,
                    cs_opts,
                    "contact_sheet",
                    directory=tmp,
                )
                if cs_report.errors:
                    report.errors.extend(cs_report.errors)
                    report.ok = False
                else:
                    if "contact_sheet" in cs_report.artifacts:
                        report.artifacts["contact_sheet"] = cs_report.artifacts[
                            "contact_sheet"
                        ]
                    report.stage_reached = 3
        report.build_time_ms = (time.monotonic() - start) * 1000
        preserve_rendered = (
            not opts.render_views
            and _valid_cached_report(
                cache, key, path, ("glb", "pick_map", "contact_sheet")
            )
            is not None
        )
        if preserve_rendered:
            # Leave all four cached files untouched so the rendered entry stays consistent.
            report.artifacts.clear()
        else:
            # Publish only complete files, with the report last.
            for name, relative in report.artifacts.items():
                dest = entry / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / relative).replace(dest)
                report.artifacts[name] = str(dest)
            report.artifacts["build_report"] = str(entry / "build_report.json")
            pending = Path(tmp) / "build_report.json"
            pending.write_text(report.model_dump_json(), encoding="utf-8")
            pending.replace(entry / "build_report.json")
    return report


def run_sweep(
    model_path: str | Path, options: BuildOptions | None = None
) -> SweepReport:
    report = build_model(
        model_path,
        replace(options or BuildOptions(), run_sweep=True, render_views=False),
    )
    return report.sweep or SweepReport(ran=False, passed=False)


def _query(model_path, options, action, **args):
    path = Path(model_path).resolve()
    opts = options or BuildOptions()
    report, result = _invoke(
        _report(path, opts, ""), path.read_text(encoding="utf-8"), opts, action, **args
    )
    if report.errors:
        raise RuntimeError(report.errors[0].message)
    return result


def export_model_step(
    model_path: str | Path,
    output_path: str | Path,
    options: BuildOptions | None = None,
    verify_roundtrip: bool = True,
) -> dict[str, Any]:
    return _query(
        model_path,
        options,
        "export",
        output=str(Path(output_path).resolve()),
        verify=verify_roundtrip,
    )


def export_model(
    model_path: str | Path,
    output_path: str | Path,
    *,
    fmt: str = "auto",
    schema: str | None = None,
    ascii_mode: bool = False,
    linear_deflection: float | None = None,
    angular_deflection: float | None = None,
    relative: bool = False,
    options: BuildOptions | None = None,
) -> dict[str, Any]:
    output = Path(output_path).absolute()
    resolved = check_export_paths(Path(model_path), output, fmt)
    return _query(
        model_path,
        options,
        "export_format",
        output=str(output),
        fmt=resolved,
        schema=schema,
        ascii_mode=ascii_mode,
        linear_deflection=linear_deflection,
        angular_deflection=angular_deflection,
        relative=relative,
    )


def export_model_drawing(
    model_path: str | Path,
    output_path: str | Path,
    *,
    view: str | None = None,
    include_hidden: bool = True,
    section_plane: SectionPlaneSpec | None = None,
    title: str = "",
    options: BuildOptions | None = None,
) -> dict[str, Any]:
    return _query(
        model_path,
        options,
        "export_drawing",
        output=str(Path(output_path).resolve()),
        view=view,
        include_hidden=include_hidden,
        plane=section_plane.model_dump() if section_plane else None,
        title=title,
    )


def inspect_model_bom(
    model_path: str | Path,
    *,
    format: Literal["json", "csv"] = "json",
    options: BuildOptions | None = None,
) -> dict[str, Any]:
    if format not in ("json", "csv"):
        raise ValueError("BOM format must be json or csv")
    return _query(model_path, options, "bom", csv=format == "csv")


def verify_model_poses(
    model_path: str | Path,
    poses: Sequence[str] | dict[str, dict[str, Any]] | None = None,
    *,
    min_clearance: float = 0.0,
    exclude_adjacent: bool = True,
    overlap_tol: float = 1e-3,
    options: BuildOptions | None = None,
) -> dict[str, Any]:
    return _query(
        model_path,
        options,
        "verify_poses",
        poses=poses,
        min_clearance=min_clearance,
        exclude_adjacent=exclude_adjacent,
        overlap_tol=overlap_tol,
    )


def query_model_geometry(
    model_path: str | Path,
    body: str,
    query: GeometryQueryKind,
    *,
    point: tuple[float, float, float] | None = None,
    points: Sequence[tuple[float, float, float]] | None = None,
    face_id: int | None = None,
    edge_id: int | None = None,
    u_norm: float = 0.5,
    v_norm: float = 0.5,
    t_norm: float = 0.5,
    tol: float = 1e-6,
    angle_tol_deg: float = 1.0,
    options: BuildOptions | None = None,
) -> dict[str, Any]:
    return _query(
        model_path,
        options,
        "query_geometry",
        body=body,
        query=query,
        point=point,
        points=points,
        face_id=face_id,
        edge_id=edge_id,
        u_norm=u_norm,
        v_norm=v_norm,
        t_norm=t_norm,
        tol=tol,
        angle_tol_deg=angle_tol_deg,
    )


def inspect_step_file(
    step_path: str | Path, options: BuildOptions | None = None
) -> dict[str, Any]:
    """Inspect a STEP file directly in the worker without loading a model script."""
    path = Path(step_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"STEP file not found: {path}")
    opts = options or BuildOptions()
    report, result = _invoke(_report(path, opts, ""), "", opts, "inspect_step")
    if report.errors:
        raise RuntimeError(report.errors[0].message)
    return result


def inspect_model_entities(
    model_path: str | Path,
    body: str,
    kind: str = "face",
    options: BuildOptions | None = None,
) -> list[dict[str, Any]]:
    return _query(model_path, options, "inspect", body=body, kind=kind)


def measure_model(
    model_path: str | Path,
    body_a: str,
    body_b: str | None = None,
    options: BuildOptions | None = None,
) -> dict[str, Any]:
    return _query(model_path, options, "measure", body_a=body_a, body_b=body_b)


def render_model_custom_view(
    model_path: str | Path,
    output_path: str | Path,
    camera: CameraSpec,
    section_plane: SectionPlaneSpec | None = None,
    highlight_entities: Sequence[tuple[str, int]] | None = None,
    bodies: Sequence[str] | None = None,
    options: BuildOptions | None = None,
) -> Path:
    _query(
        model_path,
        options,
        "render",
        output=str(Path(output_path).resolve()),
        camera=camera.model_dump(),
        plane=section_plane.model_dump() if section_plane else None,
        highlights=highlight_entities,
        bodies=bodies,
    )
    return Path(output_path)
