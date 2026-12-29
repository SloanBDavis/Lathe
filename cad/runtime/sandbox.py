"""Process isolation and caching for CAD builds and exact kernel queries."""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any

from .artifacts import CacheManager, compute_content_hash
from .models import (
    BuildReport,
    BuildStageError,
    CameraSpec,
    SectionPlaneSpec,
    SweepReport,
)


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


def _invoke(
    report: BuildReport, source: str, options: BuildOptions, action: str, **args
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
        "timeout": options.timeout_s,
    }
    # Keep sweep workers in the build's process group and timeout budget.
    leader = action != "sample"
    with TemporaryDirectory(dir=args.get("directory")) as tmp, TemporaryFile() as group:
        result = Path(tmp) / "result.json"
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "cad.runtime._worker", str(result)],
                input=json.dumps(config).encode(),
                stdout=group,
                stderr=subprocess.DEVNULL,
                start_new_session=leader,
                cwd=Path(__file__).resolve().parents[2],
                timeout=options.timeout_s,
                check=False,
                env=dict(
                    os.environ,
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    LP_NUM_THREADS="2",
                    PYTHONHASHSEED="0",
                ),
            )
        except subprocess.TimeoutExpired:
            report.errors.append(
                BuildStageError(
                    stage=0,
                    code="TIMEOUT",
                    message=f"Build exceeded {options.timeout_s:g}s",
                )
            )
            return report, None
        finally:
            # run() reaps the leader. Also stop any surviving model children.
            group.seek(0)
            pid = group.readline().strip()
            if leader and os.name == "posix" and pid.isdigit() and int(pid) > 1:
                with suppress(ProcessLookupError):
                    os.killpg(int(pid), signal.SIGKILL)
        if proc.returncode or not result.is_file():
            report.errors.append(
                BuildStageError(
                    stage=0,
                    code="WORKER_FAILED",
                    message=f"Worker exited without a result (status {proc.returncode})",
                )
            )
            return report, None
        data = json.loads(result.read_bytes())
        return BuildReport.model_validate(data["report"]), data["value"]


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
        cached = cache.load_report(key)
        required = {"glb", "pick_map"} | (
            {"contact_sheet"} if opts.render_views else set()
        )
        if (
            cached
            and cached.ok
            and cached.content_hash == key
            and cached.model_path == str(path)
            and all(
                k in cached.artifacts and Path(cached.artifacts[k]).is_file()
                for k in required
            )
        ):
            return cached

    with TemporaryDirectory(dir=entry) as tmp:
        report, _ = _invoke(
            _report(path, opts, key), source, opts, "build", directory=tmp
        )
        # Publish only complete files, with the report last.
        for name, relative in report.artifacts.items():
            dest = entry / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / relative).replace(dest)
            report.artifacts[name] = str(dest)
        report.artifacts["build_report"] = str(entry / "build_report.json")
        report.build_time_ms = (time.monotonic() - start) * 1000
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
