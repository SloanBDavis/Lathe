"""Run each fixture in a disposable interpreter with a wall-clock deadline."""

import math
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from pydantic_core import to_jsonable_python

from cad.dsl import Assembly, KernelError, build_context
from cad.kernel import get_kernel

from .cases import STRESS_CASES
from .schema import (
    StressCaseResult,
    StressCaseSpec,
    StressCategory,
    StressCategorySummary,
    StressKernelSummary,
    StressScorecard,
)
from .verification import InvalidFixture, observations, verify


def _row(spec, name):
    return StressCaseResult(
        **spec.model_dump(exclude={"body_count", "volume_range", "mesh_volume_range"}),
        kernel=name,
        status="fail",
        passed=False,
    )


def proven_tangent_contact(details):
    kernel = details.get("kernel_details", {})
    evidence = kernel.get("contact_evidence", {})
    return (
        details.get("operation") == "boolean"
        and kernel.get("op") == "union"
        and evidence.get("solid_count") == 2
        and evidence.get("max_edge_face_uses") == 4
        and evidence.get("non_manifold_edge_count") == 1
        and evidence.get("max_vertex_shell_uses") == 2
    )


def _score_rejection(spec, result):
    message = result.error_message or ""
    cylinder = (
        spec.case_id == "tangent_cylinders"
        and result.error_code == "INVALID_MANIFOLD"
        and "found 2" in message
        and ("4 face uses" in message or "shared edge" in message)
    )
    cylinder |= (
        spec.case_id == "tangent_cylinders"
        and result.error_code == "BOOLEAN_FAILED"
        and proven_tangent_contact(result.details)
    )
    sphere = (
        spec.case_id == "tangent_sphere_box"
        and result.error_code == "BOOLEAN_FAILED"
        and result.details.get("operation") == "boolean"
        and message.endswith(("Empty result", "Empty or invalid result (No error)"))
    )
    if cylinder or sphere:
        result.details["rejection"] = {
            "code": result.error_code,
            "message": message,
        }
        result.error_code = result.error_message = None
        result.passed = True
        result.status = "pass"


def _check_model(spec, name, result):
    model = spec.build()
    parts = (
        {k: n.placed for k, n in model.nodes.items()}
        if isinstance(model, Assembly)
        else {"part": model}
    )
    reports = result.details["bodies"] = {}
    result.details["body_count"] = len(parts)
    for key, part in parts.items():
        result.details["node"] = key
        report = part.validate()
        reports[key] = {
            "valid": report.valid,
            "closed": report.is_closed_manifold,
            "solids": report.solid_count,
            "issues": list(report.issues),
        }
    result.details.pop("node", None)
    result.valid_manifold = bool(parts) and all(
        r["valid"] and r["closed"] and r["solids"] == 1 for r in reports.values()
    )
    if not result.valid_manifold:
        result.error_code = "INVALID_MANIFOLD"
        result.error_message = (
            ", ".join(f"{k}: {i}" for k, r in reports.items() for i in r["issues"])
            or "Expected closed single solids"
        )
        # Compare tolerance-sensitive validator reports with independent
        # sections without allowing a local match to override validity.
        if result.error_message == "part: Self-intersecting geometry detected":
            try:
                verify(spec, model, name, model.mass_properties().volume)
                result.details["local_check"] = "matched"
            except Exception as exc:  # noqa: BLE001
                result.details["local_check"] = str(exc)
        return
    volume = 0.0
    for key, part in parts.items():
        result.details["node"] = key
        mass = part.mass_properties().volume
        if not math.isfinite(mass) or mass <= 0:
            raise AssertionError(f"{key}: invalid volume {mass}")
        reports[key]["volume_mm3"] = mass
        volume += mass
    result.details.pop("node", None)
    result.details["volume_mm3"] = volume
    if spec.kind == "negative_control":
        raise AssertionError("Singular contact produced a solid")
    volume = verify(spec, model, name, volume)
    result.details["verified_volume_mm3"] = volume
    low, high = spec.volume_range
    if name == "manifold" and spec.mesh_volume_range:
        low, high = spec.mesh_volume_range
    result.details["volume_range_mm3"] = [low, high]
    if len(parts) != spec.body_count or not low <= volume <= high:
        raise AssertionError(
            f"Expected {spec.body_count} bodies and {low}..{high} mm³, got {len(parts)} and {volume} mm³"
        )


def _evaluate(
    spec: StressCaseSpec,
    name: str,
    *,
    probe=False,
    checkpoint=None,
    disable_recovery=False,
) -> StressCaseResult:
    result = _row(spec, name)
    kernel = None
    token = observations.set(result.details)
    start = perf_counter()
    try:
        kernel = get_kernel(name)
        if disable_recovery:

            def primary_only(method, blend):
                def call(*args, **kwargs):
                    kwargs["allow_fallback"] = False
                    if blend:
                        kwargs["allow_radius_fallback"] = False
                    return method(*args, **kwargs)

                return call

            for method in (
                "boolean",
                "fillet",
                "chamfer",
                "shell",
                "offset_3d",
                "thicken",
            ):
                setattr(
                    kernel,
                    method,
                    primary_only(
                        getattr(kernel, method), method in ("fillet", "chamfer")
                    ),
                )
        start = perf_counter()
        if probe:
            result.details["version"] = kernel.capabilities().version
        else:
            with build_context(kernel):
                _check_model(spec, name, result)
                if result.error_code:
                    return result
        result.status = "pass"
        result.passed = True
    except InvalidFixture as exc:
        result.error_code = "INVALID_FIXTURE"
        result.error_message = str(exc)
    except KernelError as exc:
        result.error_code = exc.code
        result.error_message = str(exc)
        result.details.update(
            operation=exc.op,
            entity_ids=list(exc.entity_ids),
            kernel_details=to_jsonable_python(getattr(exc, "details", {})),
        )
        if exc.code == "UNSUPPORTED_OP":
            result.status = "unsupported"
    except Exception as exc:  # noqa: BLE001
        result.error_code = (
            "INVARIANT_FAILED"
            if isinstance(exc, AssertionError)
            else type(exc).__name__
        )
        result.error_message = str(exc) or repr(exc)
    finally:
        observations.reset(token)
        result.elapsed_ms = (perf_counter() - start) * 1000
        if not probe and spec.kind == "negative_control":
            _score_rejection(spec, result)
        if kernel is not None:
            for action in ("fallbacks", "close"):
                # A native abort bypasses Python exception handlers. Atomically
                # save a primary failure before touching backend telemetry.
                if checkpoint is not None and not result.passed:
                    with suppress(OSError):
                        tmp = checkpoint.with_suffix(".tmp")
                        tmp.write_text(result.model_dump_json(), encoding="utf-8")
                        tmp.replace(checkpoint)
                try:
                    if action == "fallbacks":
                        events = to_jsonable_python(
                            getattr(kernel, "fallbacks", list)()
                        )
                        if not isinstance(events, list) or not all(
                            isinstance(e, dict) for e in events
                        ):
                            raise ValueError("Invalid fallback records")
                        result.fallbacks = events
                        result.fallback_count = len(events)
                    else:
                        kernel.close()
                except Exception as exc:  # noqa: BLE001
                    result.details.setdefault("cleanup_errors", []).append(
                        f"{action}: {exc}"
                    )
                    if result.passed:
                        result.passed = False
                        result.status = "fail"
                        result.error_code = "CLEANUP_FAILED"
                        result.error_message = str(exc)
        if any(f.get("geometry_changed") for f in result.fallbacks) and result.passed:
            result.details["altered_geometry_pass"] = True
            result.passed = False
            result.status = "fail"
            result.error_code = "GEOMETRY_CHANGED"
            result.error_message = "Fallback changed design geometry"
    return result


def _worker(case_id: str, kernel: str, path: str, mode="default"):
    probe = case_id == "__probe__"
    spec = (
        STRESS_CASES[0]
        if probe
        else next(c for c in STRESS_CASES if c.case_id == case_id)
    )
    result = _evaluate(
        spec,
        kernel,
        disable_recovery=mode == "disabled",
        probe=probe,
        checkpoint=Path(path).with_suffix(".primary"),
    )
    Path(path).write_text(result.model_dump_json(), encoding="utf-8")


def _isolated(
    spec: StressCaseSpec,
    name: str,
    timeout_s: float,
    *,
    probe=False,
    disable_recovery=False,
) -> StressCaseResult:
    # Native exporters write directly to stdout. Keep the result channel separate.
    start = perf_counter()
    with TemporaryDirectory() as folder:
        output = Path(folder) / "result.json"
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; from evals.stress.runner import _worker; _worker(*sys.argv[1:])",
                    "__probe__" if probe else spec.case_id,
                    name,
                    str(output),
                    "disabled" if disable_recovery else "default",
                ],
                cwd=Path(__file__).resolve().parents[2],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
                timeout=timeout_s,
            )
            if completed.returncode == 0 and output.exists():
                return StressCaseResult.model_validate_json(output.read_bytes())
            code = "WORKER_EXIT"
            message = f"Worker exited {completed.returncode}: {completed.stderr.decode(errors='replace')[-1000:]}"
        except subprocess.TimeoutExpired:
            code, message = "TIMEOUT", f"Exceeded {timeout_s:g} s"
        except (OSError, ValueError) as exc:
            code, message = "WORKER_ERROR", str(exc)
        primary = output.with_suffix(".primary")
        if primary.exists():
            with suppress(OSError, ValueError):
                result = StressCaseResult.model_validate_json(primary.read_bytes())
                result.details.setdefault("cleanup_errors", []).append(
                    f"{code}: {message}"
                )
                return result
    result = _row(spec, name)
    result.status = "timeout" if code == "TIMEOUT" else "fail"
    result.error_code = code
    result.error_message = message
    result.elapsed_ms = (perf_counter() - start) * 1000
    return result


def _stats(rows: list[StressCaseResult]) -> dict:
    total = len(rows)
    passed = sum(r.passed for r in rows)
    unsupported = sum(r.status == "unsupported" for r in rows)
    p50, p95 = np.percentile([r.elapsed_ms for r in rows] or [0], [50, 95])
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed - unsupported,
        "unsupported": unsupported,
        "pass_rate": passed / total if total else 0,
        "fallback_count": sum(r.fallback_count for r in rows),
        "p50_ms": p50,
        "p95_ms": p95,
    }


def run_stress_eval(
    kernels: Sequence[str] = ("occt",),
    categories: Sequence[StressCategory] | None = None,
    case_ids: Sequence[str] | None = None,
    timeout_s: float = 30.0,
    output_json: Path | None = None,
    *,
    disable_recovery: bool = False,
) -> StressScorecard:
    if len(set(kernels)) != len(kernels):
        raise ValueError("Duplicate kernels")
    if not kernels or not 0 < timeout_s < math.inf:
        raise ValueError("Provide kernels and a positive finite timeout")
    for label, tokens, valid in (
        ("cases", case_ids, {s.case_id for s in STRESS_CASES}),
        ("category", categories, {s.category for s in STRESS_CASES}),
    ):
        if tokens is not None:
            unknown = set(tokens) - valid
            duplicates = [k for k, v in Counter(tokens).items() if v > 1]
            if not tokens or unknown or duplicates:
                raise ValueError(
                    f"Invalid --{label}: unknown {sorted(unknown)}, duplicates {duplicates}"
                )
    specs = [
        s
        for s in STRESS_CASES
        if (not categories or s.category in categories)
        and (not case_ids or s.case_id in case_ids)
    ]
    if not specs:
        raise ValueError("No stress cases matched the filters")
    card = StressScorecard(
        corpus_version=2,
        timeout_s=timeout_s,
        timestamp=datetime.now(UTC).isoformat(),
        kernels=list(kernels),
        summaries=[],
        results=[],
    )
    for name in kernels:
        probe = _isolated(specs[0], name, timeout_s, probe=True)
        if not probe.passed:
            version = "unavailable"
            rows = []
            for spec in specs:
                row = _row(spec, name)
                row.error_code = (
                    probe.error_code
                    if probe.error_code in ("TIMEOUT", "WORKER_EXIT", "WORKER_ERROR")
                    else "KERNEL_UNAVAILABLE"
                )
                row.error_message = f"Discovery: {probe.error_message}"
                row.status = probe.status if probe.status == "timeout" else "fail"
                row.elapsed_ms = probe.elapsed_ms
                row.details = {"discovery": probe.model_dump()}
                rows.append(row)
        else:
            version = probe.details["version"]
            rows = [
                _isolated(s, name, timeout_s, disable_recovery=disable_recovery)
                for s in specs
            ]
        card.results.extend(rows)
        histogram = Counter(r.error_code for r in rows if r.error_code)
        negatives = _stats([r for r in rows if r.kind == "negative_control"])
        rows = [r for r in rows if r.kind == "positive"]
        stats = _stats(rows)
        supported = stats["total"] - stats["unsupported"]
        card.summaries.append(
            StressKernelSummary(
                kernel=name,
                version=version,
                available=version != "unavailable",
                **stats,
                positive_pass_rate=stats["pass_rate"],
                altered_geometry_passed=sum(
                    bool(r.details.get("altered_geometry_pass")) for r in rows
                ),
                negative_total=negatives["total"],
                negative_passed=negatives["passed"],
                negative_pass_rate=negatives["pass_rate"],
                supported_pass_rate=stats["passed"] / supported if supported else 0,
                error_codes=histogram,
                categories={
                    category: StressCategorySummary(
                        category=category,
                        **_stats([r for r in rows if r.category == category]),
                    )
                    for category in sorted({r.category for r in rows})
                },
            )
        )
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(card.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return card


def format_stress_markdown(scorecard: StressScorecard) -> str:
    lines = ["## Kernel stress"]
    for summary in scorecard.summaries:
        lines.extend(
            [
                "",
                f"### {summary.kernel} ({summary.version}) · {summary.supported_pass_rate:.1%} of supported positives passed",
                f"Positive cases {summary.passed}/{summary.total} ({summary.pass_rate:.2%}) · Negative controls {summary.negative_passed}/{summary.negative_total} ({summary.negative_pass_rate:.2%})",
                "",
                f"Additional passes with changed geometry (excluded) {summary.altered_geometry_passed}",
                "",
                "| Category | Total | Passed | Failed | Unsupported | Pass rate | Fallbacks | p50 ms | p95 ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, row in [("Overall", summary), *summary.categories.items()]:
            lines.append(
                f"| {label} | {row.total} | {row.passed} | {row.failed} | {row.unsupported} | {row.pass_rate:.1%} | {row.fallback_count} | {row.p50_ms:.2f} | {row.p95_ms:.2f} |"
            )
        errors = ", ".join(
            f"`{code}` × {n}" for code, n in sorted(summary.error_codes.items())
        )
        lines.extend(["", f"**Error codes**  {errors or 'None'}"])
    return "\n".join(lines)


def diff_stress_scorecards(baseline: StressScorecard, current: StressScorecard) -> str:
    """Report coverage changes even for filtered reruns."""
    old = {(r.kernel, r.case_id): r for r in baseline.results}
    lines = ["## Stress changes", ""]
    table = [
        "| Kernel | Case | Status | Δ fallbacks | Δ ms |",
        "|---|---|---|---:|---:|",
    ]
    new = {(r.kernel, r.case_id) for r in current.results}
    if baseline.corpus_version != current.corpus_version:
        lines.append(
            f"Corpus version mismatch: {baseline.corpus_version} → {current.corpus_version}"
        )
    for kernel, case in sorted(old.keys() - new):
        lines.append(f"Missing from current: {kernel}/{case}")
    for row in current.results:
        before = old.get((row.kernel, row.case_id))
        if not before:
            lines.append(f"Missing from baseline: {row.kernel}/{row.case_id}")
        elif (
            before.oracle_version,
            before.kind,
            before.required_operation,
            before.tolerance_mm,
        ) != (row.oracle_version, row.kind, row.required_operation, row.tolerance_mm):
            lines.append(f"Oracle mismatch: {row.kernel}/{row.case_id}")
        else:
            table.append(
                f"| {row.kernel} | {row.case_id} | {before.status} → {row.status} | {row.fallback_count - before.fallback_count:+d} | {row.elapsed_ms - before.elapsed_ms:+.2f} |"
            )
    return "\n".join([*lines, "", *table])
