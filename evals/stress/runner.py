"""Run each fixture in a disposable interpreter with a wall-clock deadline."""

import math
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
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


def _evaluate(spec: StressCaseSpec, name: str) -> StressCaseResult:
    result = StressCaseResult(
        case_id=spec.case_id,
        category=spec.category,
        kernel=name,
        status="fail",
        passed=False,
    )
    kernel = get_kernel(name)
    # Time geometry and verification separately from interpreter and backend imports.
    start = perf_counter()
    try:
        with build_context(kernel):
            model = spec.build()
            parts = (
                [n.placed for n in model.nodes.values()]
                if isinstance(model, Assembly)
                else [model]
            )
            reports = [part.validate() for part in parts]
            result.valid_manifold = bool(parts) and all(
                r.valid and r.is_closed_manifold and r.solid_count == 1 for r in reports
            )
            result.details["body_count"] = len(parts)
            if not result.valid_manifold:
                result.error_code = "INVALID_MANIFOLD"
                result.error_message = (
                    ", ".join(issue for r in reports for issue in r.issues)
                    or "Expected closed single solids"
                )
            else:
                volume = sum(part.mass_properties().volume for part in parts)
                result.details["volume_mm3"] = volume
                low, high = spec.volume_range
                if len(parts) != spec.body_count or not low <= volume <= high:
                    raise AssertionError(
                        f"Expected {spec.body_count} bodies and {low}..{high} mm³, got {len(parts)} and {volume:g} mm³"
                    )
                result.status = "pass"
                result.passed = True
    except KernelError as exc:
        result.error_code = exc.code
        result.error_message = str(exc)
        if exc.code == "UNSUPPORTED_OP":
            result.status = "unsupported"
    except Exception as exc:  # noqa: BLE001 - isolate backend failures per case or kernel
        result.error_code = (
            "INVARIANT_FAILED"
            if isinstance(exc, AssertionError)
            else type(exc).__name__
        )
        result.error_message = str(exc) or repr(exc)
    finally:
        result.elapsed_ms = (perf_counter() - start) * 1000
        try:
            result.fallbacks = to_jsonable_python(getattr(kernel, "fallbacks", list)())
            result.fallback_count = len(result.fallbacks)
        finally:
            kernel.close()
    return result


def _worker(case_id: str, kernel: str, path: str):
    spec = next(c for c in STRESS_CASES if c.case_id == case_id)
    Path(path).write_text(_evaluate(spec, kernel).model_dump_json(), encoding="utf-8")


def _isolated(spec: StressCaseSpec, name: str, timeout_s: float) -> StressCaseResult:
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
                    spec.case_id,
                    name,
                    str(output),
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
    return StressCaseResult(
        case_id=spec.case_id,
        category=spec.category,
        kernel=name,
        status="timeout" if code == "TIMEOUT" else "fail",
        passed=False,
        error_code=code,
        error_message=message,
        elapsed_ms=(perf_counter() - start) * 1000,
    )


def _stats(rows: list[StressCaseResult]) -> dict:
    total = len(rows)
    passed = sum(r.passed for r in rows)
    unsupported = sum(r.status == "unsupported" for r in rows)
    p50, p95 = np.percentile([r.elapsed_ms for r in rows], [50, 95])
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed - unsupported,
        "unsupported": unsupported,
        "pass_rate": passed / total,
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
) -> StressScorecard:
    if not kernels or not 0 < timeout_s < math.inf:
        raise ValueError("Provide kernels and a positive finite timeout")
    specs = [
        s
        for s in STRESS_CASES
        if (not categories or s.category in categories)
        and (not case_ids or s.case_id in case_ids)
    ]
    if not specs:
        raise ValueError("No stress cases matched the filters")
    card = StressScorecard(
        timestamp=datetime.now(UTC).isoformat(),
        kernels=list(kernels),
        summaries=[],
        results=[],
    )
    for name in kernels:
        try:
            kernel = get_kernel(name)
            try:
                version = kernel.capabilities().version
            finally:
                kernel.close()
        except Exception as exc:  # noqa: BLE001 - isolate backend failures per case or kernel
            version = "unavailable"
            rows = [
                StressCaseResult(
                    case_id=s.case_id,
                    category=s.category,
                    kernel=name,
                    status="fail",
                    passed=False,
                    error_code="KERNEL_UNAVAILABLE",
                    error_message=str(exc),
                )
                for s in specs
            ]
        else:
            rows = [_isolated(s, name, timeout_s) for s in specs]
        card.results.extend(rows)
        stats = _stats(rows)
        supported = stats["total"] - stats["unsupported"]
        card.summaries.append(
            StressKernelSummary(
                kernel=name,
                version=version,
                available=version != "unavailable",
                **stats,
                supported_pass_rate=stats["passed"] / supported if supported else 0,
                error_codes=Counter(r.error_code for r in rows if r.error_code),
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
                f"### {summary.kernel} ({summary.version}) · {summary.supported_pass_rate:.1%} of supported cases passed",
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
    """Compare shared cases only, allowing a filtered rerun against a full baseline."""
    old = {(r.kernel, r.case_id): r for r in baseline.results}
    lines = [
        "## Stress changes",
        "",
        "| Kernel | Case | Status | Δ fallbacks | Δ ms |",
        "|---|---|---|---:|---:|",
    ]
    for row in current.results:
        before = old.get((row.kernel, row.case_id))
        if before:
            lines.append(
                f"| {row.kernel} | {row.case_id} | {before.status} → {row.status} | {row.fallback_count - before.fallback_count:+d} | {row.elapsed_ms - before.elapsed_ms:+.2f} |"
            )
    return "\n".join(lines)
