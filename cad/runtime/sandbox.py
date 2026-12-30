"""Process isolation and caching for CAD builds and exact kernel queries."""

import atexit
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any

from cad._export_paths import check_export_paths

from .artifacts import CacheManager, compute_content_hash
from .models import (
    BuildReport,
    BuildStageError,
    CameraSpec,
    SectionPlaneSpec,
    SweepReport,
    SweepSampleReport,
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
_STANDBY_LOCK = threading.Lock()
_STANDBY_PROC: tuple[subprocess.Popen[bytes], tuple[tuple[str, str], ...]] | None = None


def _standby_env_key(env: dict[str, str]) -> tuple[tuple[str, str], ...]:
    """Stable subset of env vars affecting worker execution (ignores PYTEST_CURRENT_TEST)."""
    return tuple(
        sorted(
            (k, v)
            for k, v in env.items()
            if k != "PYTEST_CURRENT_TEST"
        )
    )


def _worker_env() -> dict[str, str]:
    lp_threads = str(min(8, os.cpu_count() or 4))
    return dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        LP_NUM_THREADS=lp_threads,
        PYTHONHASHSEED="0",
    )


def _kill_proc_group(proc: subprocess.Popen[bytes] | None, pid: int | None = None) -> None:
    target = pid if pid is not None else (proc.pid if proc is not None else None)
    if os.name == "posix" and target is not None and target > 1:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(target, signal.SIGKILL)
    if proc is not None and proc.returncode is None:
        with suppress(OSError, subprocess.SubprocessError):
            proc.kill()
            proc.wait(timeout=1.0)


def _cleanup_standby() -> None:
    global _STANDBY_PROC
    with _STANDBY_LOCK:
        entry = _STANDBY_PROC
        _STANDBY_PROC = None
    if entry is not None:
        _kill_proc_group(entry[0])


atexit.register(_cleanup_standby)


def _spawn_standby_occt(env: dict[str, str]) -> None:
    global _STANDBY_PROC
    env_key = _standby_env_key(env)
    with _STANDBY_LOCK:
        if _STANDBY_PROC is not None:
            proc, prev_key = _STANDBY_PROC
            if proc.poll() is None and prev_key == env_key:
                return
            _STANDBY_PROC = None
            _kill_proc_group(proc)
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "cad.runtime._worker", "--standby"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                cwd=_WORKER_CWD,
                env=env,
            )
            _STANDBY_PROC = (proc, env_key)
        except OSError:
            _STANDBY_PROC = None


def _take_standby_occt(env: dict[str, str]) -> subprocess.Popen[bytes] | None:
    global _STANDBY_PROC
    env_key = _standby_env_key(env)
    with _STANDBY_LOCK:
        entry = _STANDBY_PROC
        _STANDBY_PROC = None
    if entry is None:
        return None
    proc, prev_key = entry
    if proc.poll() is not None or prev_key != env_key:
        _kill_proc_group(proc)
        return None
    return proc


def _invoke(
    report: BuildReport,
    source: str,
    options: BuildOptions,
    action: str,
    *,
    spawn_standby: bool = True,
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
    env = _worker_env()
    standby = _take_standby_occt(env) if options.kernel == "occt" else None
    with TemporaryDirectory(dir=args.get("directory")) as tmp, TemporaryFile() as group:
        result = Path(tmp) / "result.json"
        if standby is not None:
            payload = json.dumps({**config, "_result_path": str(result)}).encode()
            pid = standby.pid
            returncode: int | None = None
            try:
                stdout_bytes, _ = standby.communicate(
                    input=payload, timeout=options.timeout_s
                )
                first_line = stdout_bytes.split(b"\n", 1)[0].strip()
                if first_line.isdigit():
                    pid = int(first_line)
                returncode = standby.returncode
            except subprocess.TimeoutExpired:
                _kill_proc_group(standby, pid)
                report.errors.append(
                    BuildStageError(
                        stage=0,
                        code="TIMEOUT",
                        message=f"Build exceeded {options.timeout_s:g}s",
                    )
                )
                return report, None
            finally:
                _kill_proc_group(standby, pid)
            if returncode or not result.is_file():
                report.errors.append(
                    BuildStageError(
                        stage=0,
                        code="WORKER_FAILED",
                        message=f"Worker exited without a result (status {returncode})",
                    )
                )
                return report, None
            data = json.loads(result.read_bytes())
            if spawn_standby and options.kernel == "occt":
                _spawn_standby_occt(env)
            return BuildReport.model_validate(data["report"]), data["value"]

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "cad.runtime._worker", str(result)],
                input=json.dumps(config).encode(),
                stdout=group,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                cwd=_WORKER_CWD,
                timeout=options.timeout_s,
                check=False,
                env=env,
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
            if os.name == "posix" and pid.isdigit() and int(pid) > 1:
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
        if spawn_standby and options.kernel == "occt":
            _spawn_standby_occt(env)
        return BuildReport.model_validate(data["report"]), data["value"]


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
    if (
        cached is not None
        and cached.ok
        and cached.content_hash == key
        and cached.model_path == str(model_path)
        and all(
            k in cached.artifacts and Path(cached.artifacts[k]).is_file()
            for k in required_artifacts
        )
    ):
        return cached
    return None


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
            spawn_standby=opts.run_sweep,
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
    if opts.kernel == "occt" and not opts.run_sweep:
        _spawn_standby_occt(_worker_env())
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
