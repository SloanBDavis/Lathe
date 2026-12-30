"""Eval runner for Agent Eval Mode and Head-to-Head Kernel Comparison Mode."""

from __future__ import annotations

import json
import math
import os
import re
import runpy
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import yaml

from cad.agent.llm import (
    LLMClient,
    OpenAICompatibleClient,
)
from cad.kernel import get_kernel
from cad.runtime import BuildOptions, build_model
from cad.runtime.models import BuildReport, SelectionContext
from evals.backends import (
    AgentBackend,
    AgentBackendName,
    get_backend,
    restore_canonical_fixture,
)
from evals.schema import (
    AgentScorecard,
    CaseEvalResult,
    EvalCaseSpec,
    GateResult,
    KernelBackendSummary,
    KernelCaseMetric,
    KernelComparisonScorecard,
    ScorecardDiff,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CASES_DIR = Path(__file__).resolve().parent / "cases"

_CHECK_SUBPROCESS_CODE = """\
import json
import runpy
import sys
from pathlib import Path

from cad.runtime.models import BuildReport

payload = json.loads(sys.stdin.read())
output_path = Path(sys.argv[1])

try:
    checks_mod = runpy.run_path(payload["checks_path"])
    run_checks = checks_mod["run_checks"]
    report = BuildReport.model_validate(payload["report"])
    starter = (
        Path(payload["starter_model_path"])
        if payload.get("starter_model_path")
        else None
    )
    result = run_checks(
        Path(payload["model_path"]),
        report,
        kernel_name=payload["kernel_name"],
        starter_model_path=starter,
    )
    output_path.write_text(
        json.dumps({"ok": True, "result": result}, default=str),
        encoding="utf-8",
    )
except BaseException as exc:
    output_path.write_text(
        json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}),
        encoding="utf-8",
    )
"""

_CADGENBENCH_GRADE_SUBPROCESS_CODE = """\
import json
import sys
from pathlib import Path

from cad.runtime.models import BuildReport
from evals.cadgenbench import grade_against_reference_step

payload = json.loads(sys.stdin.read())
output_path = Path(sys.argv[1])

try:
    report = BuildReport.model_validate(payload["report"])
    result = grade_against_reference_step(
        Path(payload["model_path"]),
        Path(payload["reference_step_path"]),
        report,
    )
    output_path.write_text(
        json.dumps({"ok": True, "result": result}, default=str),
        encoding="utf-8",
    )
except BaseException as exc:
    output_path.write_text(
        json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}),
        encoding="utf-8",
    )
"""

_VISUAL_RUBRIC_SUBPROCESS_CODE = """\
import json
import os
import sys
from pathlib import Path

from cad.agent.llm import HeuristicVisualCritic, OpenAICompatibleClient

payload = json.loads(sys.stdin.read())
output_path = Path(sys.argv[1])


class _DisabledFallbackCritic:
    def critique_contact_sheet(self, **_kwargs):
        raise RuntimeError(
            "Heuristic visual critic fallback is disabled for independent rubric grading."
        )


try:
    use_heuristic = bool(payload.get("use_heuristic", False))
    if use_heuristic:
        critic = HeuristicVisualCritic()
    else:
        api_key = (
            os.environ.get("CAD_LLM_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )
        if not api_key:
            raise RuntimeError(
                "Independent visual rubric judge unavailable: missing API credentials "
                "(set CAD_LLM_API_KEY or OPENAI_API_KEY)."
            )
        critic = OpenAICompatibleClient(
            api_key=api_key,
            timeout_s=float(payload.get("timeout_s", 30.0)),
            fallback_critic=_DisabledFallbackCritic(),
        )

    critique = critic.critique_contact_sheet(
        brief=payload["brief"],
        image_path=Path(payload["image_path"]),
        report_summary=payload["report_summary"],
        rubric=payload.get("rubric"),
    )
    output_path.write_text(
        json.dumps(
            {
                "ok": True,
                "passed": critique.passed,
                "score": 1.0 if critique.passed else 0.0,
                "summary": critique.summary,
                "defects": list(critique.defects),
            }
        ),
        encoding="utf-8",
    )
except BaseException as exc:
    output_path.write_text(
        json.dumps(
            {
                "ok": False,
                "passed": False,
                "score": 0.0,
                "summary": f"{type(exc).__name__}: {exc}",
                "defects": [f"{type(exc).__name__}: {exc}"],
            }
        ),
        encoding="utf-8",
    )
"""


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), pct))


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return None


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    root_str = str(_REPO_ROOT)
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if root_str not in parts:
        parts.insert(0, root_str)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env.setdefault("PYTHONHASHSEED", "0")
    return env


def _probe_kernel(name: str) -> tuple[str, bool]:
    """Check whether a kernel backend is registered and natively available."""
    try:
        kernel = get_kernel(name)
    except Exception:  # noqa: BLE001
        return "unavailable", False
    try:
        caps = kernel.capabilities()
        version = str(caps.version or "unknown")
        available = version.lower() != "unavailable"
        return version, available
    except Exception:  # noqa: BLE001
        return "unavailable", False
    finally:
        with suppress(Exception):
            kernel.close()


def _prepare_fixtures(
    cases: Sequence[EvalCaseSpec], fixture_cache_dir: Path
) -> dict[str, Path]:
    """Generate Tier 4 STEP fixtures once into a temporary shared directory."""
    fixtures: dict[str, Path] = {}
    for case in cases:
        if not case.fixture_module:
            continue
        fixture_mod_path = case.path / case.fixture_module
        if not fixture_mod_path.is_file():
            continue
        dest = fixture_cache_dir / f"{case.id}_fixture.step"
        mod = runpy.run_path(str(fixture_mod_path))
        ensure_fn = mod["ensure_fixture_step"]
        fixtures[case.id] = Path(ensure_fn(dest))
    return fixtures


def _normalize_gates(raw_gates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for raw in raw_gates:
        gate = GateResult(
            name=str(raw.get("name", "gate")),
            passed=bool(raw.get("passed", False)),
            detail=str(raw.get("detail", "")),
            actual=raw.get("actual"),
            expected=raw.get("expected"),
        )
        normalized.append(gate.model_dump())
    return normalized


def _format_report_errors(report: BuildReport) -> str | None:
    if not report.errors:
        return None
    parts = []
    for err in report.errors:
        prefix = f"[{err.code}]" if err.code else "[ERROR]"
        op = f" {err.op}:" if err.op else ""
        parts.append(f"{prefix}{op} {err.message}")
    return "; ".join(parts)


def _run_checks_subprocess(
    checks_path: Path,
    model_path: Path,
    report: BuildReport,
    kernel_name: str,
    starter_model_path: Path | None = None,
    timeout_s: float = 180.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run a case's independent checks.py in a fresh Python subprocess."""
    payload = {
        "checks_path": str(checks_path.resolve()),
        "model_path": str(model_path.resolve()),
        "report": report.model_dump(mode="json"),
        "kernel_name": kernel_name,
        "starter_model_path": (
            str(starter_model_path.resolve()) if starter_model_path else None
        ),
    }
    with TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "check_result.json"
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _CHECK_SUBPROCESS_CODE, str(out_file)],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                cwd=str(_REPO_ROOT),
                env=_subprocess_env(),
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, f"checks.py timed out after {timeout_s:g}s"

        if not out_file.is_file():
            stderr_tail = (proc.stderr or "").strip().splitlines()[-3:]
            detail = " | ".join(stderr_tail) if stderr_tail else f"exit {proc.returncode}"
            return None, f"checks.py subprocess produced no output ({detail})"

        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return None, f"Failed to parse checks.py result: {exc}"

        if not data.get("ok"):
            return None, str(data.get("error") or "checks.py failed")
        return data.get("result"), None


def _run_cadgenbench_grade_subprocess(
    model_path: Path,
    reference_step_path: Path,
    report: BuildReport,
    timeout_s: float = 180.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run CADGenBench STEP grading in an isolated timed subprocess."""
    payload = {
        "model_path": str(model_path.resolve()),
        "reference_step_path": str(reference_step_path.resolve()),
        "report": report.model_dump(mode="json"),
    }
    with TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "grade_result.json"
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _CADGENBENCH_GRADE_SUBPROCESS_CODE,
                    str(out_file),
                ],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                cwd=str(_REPO_ROOT),
                env=_subprocess_env(),
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, f"CADGenBench grading timed out after {timeout_s:g}s"

        if not out_file.is_file():
            stderr_tail = (proc.stderr or "").strip().splitlines()[-3:]
            detail = " | ".join(stderr_tail) if stderr_tail else f"exit {proc.returncode}"
            return None, f"CADGenBench grading subprocess produced no output ({detail})"

        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return None, f"Failed to parse CADGenBench grading result: {exc}"

        if not data.get("ok"):
            return None, str(data.get("error") or "CADGenBench grading failed")
        return data.get("result"), None


def _normalize_step_bytes(data: bytes) -> bytes:
    """Ignore OCCT STEP header timestamps when checking fixture immutability."""
    return re.sub(
        rb"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}",
        b"2000-01-01T00:00:00",
        data,
        count=1,
    )


def _summarize_report_for_visual(report: BuildReport) -> dict[str, Any]:
    return {
        "ok": report.ok,
        "stage_reached": report.stage_reached,
        "kernel": report.kernel,
        "bodies": [
            {
                "name": b.name,
                "valid": b.valid,
                "is_closed_manifold": b.is_closed_manifold,
                "solid_count": b.solid_count,
                "volume": b.volume,
                "surface_area": b.surface_area,
            }
            for b in report.bodies
        ],
        "errors": [e.model_dump() for e in report.errors],
    }


def _run_visual_rubric_subprocess(
    brief: str,
    contact_sheet_path: Path,
    report: BuildReport,
    rubric_checks: list[dict[str, Any]],
    use_heuristic: bool = False,
    timeout_s: float = 30.0,
) -> tuple[bool, float, str | None]:
    """Run independent visual rubric verification on contact_sheet.png in a subprocess."""
    payload = {
        "brief": brief,
        "image_path": str(contact_sheet_path.resolve()),
        "report_summary": _summarize_report_for_visual(report),
        "rubric": rubric_checks,
        "use_heuristic": bool(use_heuristic),
        "timeout_s": float(timeout_s),
    }
    with TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "visual_result.json"
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _VISUAL_RUBRIC_SUBPROCESS_CODE, str(out_file)],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                cwd=str(_REPO_ROOT),
                env=_subprocess_env(),
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, 0.0, f"visual rubric check timed out after {timeout_s:g}s"

        if not out_file.is_file():
            stderr_tail = (proc.stderr or "").strip().splitlines()[-3:]
            detail = " | ".join(stderr_tail) if stderr_tail else f"exit {proc.returncode}"
            return False, 0.0, f"visual rubric subprocess failed ({detail})"

        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, 0.0, f"Failed to parse visual rubric result: {exc}"

        if not data.get("ok"):
            err = str(
                data.get("summary")
                or data.get("error")
                or "Visual rubric grading failed"
            )
            return False, 0.0, err

        passed = bool(data.get("passed", False))
        raw_score = _finite_float(data.get("score"))
        if raw_score is None:
            score = 1.0 if passed else 0.0
        else:
            score = max(0.0, min(1.0, raw_score))
        if not passed and score >= 1.0:
            score = 0.0
        if passed:
            return True, score, None

        summary = str(data.get("summary") or "Visual rubric failed")
        defects = [str(d) for d in (data.get("defects") or []) if str(d).strip()]
        if defects and not any(d in summary for d in defects):
            err = f"{summary} ({'; '.join(defects)})"
        else:
            err = summary
        return False, score, err


def discover_cases(
    cases_dir: Path | None = None,
    tiers: Sequence[int] | None = None,
    case_ids: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    suite: str = "default",
) -> list[EvalCaseSpec]:
    """Keep unfiltered default runs on tiers 1–4. Explicit filters can select tier 5."""
    if suite not in {"default", "realworld", "all"}:
        raise ValueError(f"Unknown agent or kernel suite: {suite}")
    root = Path(cases_dir).resolve() if cases_dir is not None else _DEFAULT_CASES_DIR
    tier_filter = set(tiers) if tiers is not None else None
    id_filter = set(case_ids) if case_ids is not None else None

    specs: list[EvalCaseSpec] = []
    if not root.is_dir():
        return specs

    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        case_yaml = entry / "case.yaml"
        if not case_yaml.is_file():
            continue
        raw = yaml.safe_load(case_yaml.read_text(encoding="utf-8")) or {}
        spec = EvalCaseSpec(
            id=str(raw["id"]),
            tier=int(raw["tier"]),
            title=str(raw["title"]),
            path=entry.resolve(),
            category=raw.get("category", "general"),
            reference_images=raw.get("reference_images", []),
            reference_svg=raw.get("reference_svg"),
            tags=[str(t) for t in (raw.get("tags") or [])],
            starter_model=raw.get("starter_model"),
            selection_file=raw.get("selection_file"),
            fixture_module=raw.get("fixture_module"),
            max_diff_lines=raw.get("max_diff_lines"),
        )
        if tier_filter is not None and spec.tier not in tier_filter:
            continue
        if id_filter is not None and spec.id not in id_filter:
            continue
        if categories is not None and spec.category not in categories:
            continue
        if suite == "realworld" and spec.category not in ("drawing_to_3d", "step_edit"):
            continue
        if (
            suite == "default"
            and tiers is None
            and case_ids is None
            and categories is None
            and spec.tier == 5
        ):
            continue
        specs.append(spec)

    specs.sort(key=lambda s: (s.tier, s.id))
    return specs


def _extract_sweep_passed(
    gates: list[dict[str, Any]], report: BuildReport | None
) -> bool | None:
    sweep_gates = [g for g in gates if g.get("name") == "held_out_sweep"]
    if sweep_gates:
        checks_ok = all(bool(g.get("passed")) for g in sweep_gates)
        if report is not None and report.sweep is not None and report.sweep.ran:
            return checks_ok and report.sweep.passed
        return checks_ok
    if report is not None and report.sweep is not None and report.sweep.ran:
        return report.sweep.passed
    return None


def _evaluate_kernel_case(
    case: EvalCaseSpec,
    kernel_name: str,
    fixture_step: Path | None,
) -> CaseEvalResult:
    """Run a single golden_model.py + checks.py on one kernel backend."""
    with TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        model_path = work_dir / "golden_model.py"
        shutil.copyfile(case.path / "golden_model.py", model_path)

        starter_copy: Path | None = None
        if case.starter_model:
            starter_copy = work_dir / case.starter_model
            shutil.copyfile(case.path / case.starter_model, starter_copy)
        if fixture_step is not None and fixture_step.is_file():
            shutil.copyfile(fixture_step, work_dir / "fixture.step")

        start = time.monotonic()
        try:
            report = build_model(
                model_path,
                BuildOptions(
                    kernel=kernel_name,
                    use_cache=False,
                    render_views=False,
                    cache_root=work_dir / ".cad-cache",
                ),
            )
            wall_ms = (time.monotonic() - start) * 1000.0
        except Exception as exc:  # noqa: BLE001
            wall_ms = (time.monotonic() - start) * 1000.0
            return CaseEvalResult(
                case_id=case.id,
                tier=case.tier,
                kernel=kernel_name,
                passed=False,
                build_ok=False,
                gates_passed=0,
                gates_total=0,
                gates=[],
                sweep_passed=False,
                visual_score=None,
                elapsed_ms=wall_ms,
                error=f"{type(exc).__name__}: {exc}",
            )

        elapsed_ms = report.build_time_ms if report.build_time_ms > 0 else wall_ms
        if not report.ok:
            err_msg = _format_report_errors(report) or "Build failed"
            fail_gate = GateResult(
                name="valid_manifold",
                passed=False,
                detail=err_msg,
                actual=False,
                expected=True,
            ).model_dump()
            return CaseEvalResult(
                case_id=case.id,
                tier=case.tier,
                kernel=kernel_name,
                passed=False,
                build_ok=False,
                gates_passed=0,
                gates_total=1,
                gates=[fail_gate],
                sweep_passed=False,
                visual_score=None,
                elapsed_ms=elapsed_ms,
                error=err_msg,
            )

        check_data, check_err = _run_checks_subprocess(
            checks_path=case.path / "checks.py",
            model_path=model_path,
            report=report,
            kernel_name=kernel_name,
            starter_model_path=starter_copy,
        )
        if check_err is not None or check_data is None:
            return CaseEvalResult(
                case_id=case.id,
                tier=case.tier,
                kernel=kernel_name,
                passed=False,
                build_ok=True,
                gates_passed=0,
                gates_total=0,
                gates=[],
                sweep_passed=False,
                visual_score=None,
                elapsed_ms=elapsed_ms,
                error=check_err or "checks.py returned no result",
            )

        gates = _normalize_gates(check_data.get("gates") or [])
        metrics = check_data.get("metrics") or {}
        gates_passed = sum(1 for g in gates if g["passed"])
        gates_total = len(gates)
        passed = bool(check_data.get("passed", False))
        drift = _finite_float(metrics.get("volume_drift_pct"))
        diff_lines = (
            int(metrics["diff_lines"])
            if isinstance(metrics.get("diff_lines"), int)
            else None
        )
        return CaseEvalResult(
            case_id=case.id,
            tier=case.tier,
            kernel=kernel_name,
            passed=passed,
            build_ok=True,
            gates_passed=gates_passed,
            gates_total=gates_total,
            gates=gates,
            sweep_passed=_extract_sweep_passed(gates, report),
            visual_score=None,
            elapsed_ms=elapsed_ms,
            volume_drift_pct=drift,
            error=None,
            diff_lines=diff_lines,
        )


def _summarize_kernel_backend(
    kernel_name: str,
    version: str,
    available: bool,
    results: Sequence[CaseEvalResult],
) -> KernelBackendSummary:
    total = len(results)
    if not available or total == 0:
        return KernelBackendSummary(
            kernel=kernel_name,
            version=version,
            available=available,
            total_cases=total,
            build_pass_count=0,
            checks_pass_count=0,
            valid_manifold_rate=0.0,
            step_roundtrip_pass_rate=0.0,
            mean_volume_drift_pct=None,
            p50_ms=0.0,
            p95_ms=0.0,
        )

    metrics = [KernelCaseMetric.from_case_result(r) for r in results]
    build_pass = sum(1 for m in metrics if m.build_ok)
    checks_pass = sum(1 for m in metrics if m.checks_passed)
    valid_count = sum(1 for m in metrics if m.valid_manifold)
    step_pass_count = sum(1 for m in metrics if m.step_roundtrip_passed is True)
    drifts = [
        m.volume_drift_pct for m in metrics if m.volume_drift_pct is not None
    ]
    latencies = [m.elapsed_ms for m in metrics]

    return KernelBackendSummary(
        kernel=kernel_name,
        version=version,
        available=True,
        total_cases=total,
        build_pass_count=build_pass,
        checks_pass_count=checks_pass,
        valid_manifold_rate=valid_count / total,
        step_roundtrip_pass_rate=step_pass_count / total,
        mean_volume_drift_pct=(
            float(sum(drifts) / len(drifts)) if drifts else None
        ),
        p50_ms=_percentile(latencies, 50.0),
        p95_ms=_percentile(latencies, 95.0),
    )


def run_kernel_eval(
    kernels: Sequence[str] = ("occt", "manifold"),
    tiers: Sequence[int] | None = None,
    case_ids: Sequence[str] | None = None,
    output_json: Path | None = None,
    cases_dir: Path | None = None,
) -> KernelComparisonScorecard:
    """Run identical golden_model.py scripts across multiple kernels side-by-side."""
    cases = discover_cases(cases_dir=cases_dir, tiers=tiers, case_ids=case_ids)
    kernel_list = list(kernels)
    per_case: dict[str, dict[str, CaseEvalResult]] = {c.id: {} for c in cases}
    summaries: list[KernelBackendSummary] = []

    with TemporaryDirectory() as fixture_tmp:
        fixtures = _prepare_fixtures(cases, Path(fixture_tmp))

        for kernel_name in kernel_list:
            version, available = _probe_kernel(kernel_name)
            kernel_results: list[CaseEvalResult] = []
            if not available:
                for case in cases:
                    res = CaseEvalResult(
                        case_id=case.id,
                        tier=case.tier,
                        kernel=kernel_name,
                        passed=False,
                        build_ok=False,
                        gates_passed=0,
                        gates_total=0,
                        gates=[],
                        sweep_passed=None,
                        visual_score=None,
                        elapsed_ms=0.0,
                        error=f"Kernel '{kernel_name}' is unavailable",
                    )
                    res.category = case.category
                    per_case[case.id][kernel_name] = res
                    kernel_results.append(res)
            else:
                for case in cases:
                    res = _evaluate_kernel_case(
                        case=case,
                        kernel_name=kernel_name,
                        fixture_step=fixtures.get(case.id),
                    )
                    res.category = case.category
                    per_case[case.id][kernel_name] = res
                    kernel_results.append(res)

            summaries.append(
                _summarize_kernel_backend(
                    kernel_name=kernel_name,
                    version=version,
                    available=available,
                    results=kernel_results,
                )
            )

    scorecard = KernelComparisonScorecard(
        mode="kernel",
        timestamp=_utc_timestamp(),
        kernels=kernel_list,
        summaries=summaries,
        per_case=per_case,
    )
    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
    return scorecard


def _evaluate_agent_case(
    case: EvalCaseSpec,
    kernel_name: str,
    backend: AgentBackend,
    max_iterations: int,
    timeout_s: float,
) -> CaseEvalResult:
    """Produce a model in isolation, then grade it independently."""
    reference = getattr(case, "reference_step", None)
    brief = case.brief if reference else (case.path / "prompt.md").read_text()
    rubric_raw = (
        {} if reference else yaml.safe_load((case.path / "rubric.yaml").read_text())
    )
    rubric_checks = list((rubric_raw or {}).get("checks") or [])
    with TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        work_dir = tmp_root / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        canonical_dir = tmp_root / "canonical"
        canonical_dir.mkdir(parents=True, exist_ok=True)
        canonical_fixture = restore_canonical_fixture(case, canonical_dir)
        if canonical_fixture is not None:
            shutil.copyfile(canonical_fixture, work_dir / "fixture.step")
        selection = None
        if case.selection_file:
            selection = SelectionContext.model_validate_json(
                (case.path / case.selection_file).read_text()
            )
        start = time.monotonic()
        try:
            agent_result = backend.run_case(
                case=case,
                work_dir=work_dir,
                brief=brief,
                kernel_name=kernel_name,
                max_iterations=max_iterations,
                timeout_s=timeout_s,
                selection=selection,
                rubric=rubric_checks,
            )
            model_path = agent_result.model_path
        except Exception as exc:  # noqa: BLE001
            return CaseEvalResult(
                case_id=case.id,
                tier=case.tier,
                kernel=kernel_name,
                passed=False,
                build_ok=False,
                gates_passed=0,
                gates_total=0,
                gates=[],
                sweep_passed=False,
                visual_score=0.0,
                iterations=1,
                tokens=0,
                elapsed_ms=(time.monotonic() - start) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )

        elapsed_ms = (
            agent_result.elapsed_ms
            if agent_result.elapsed_ms > 0
            else (time.monotonic() - start) * 1000.0
        )
        iters = agent_result.iterations
        tokens = agent_result.tokens
        report = agent_result.report

        if (
            canonical_fixture is not None
            and agent_result.ok
            and model_path.is_file()
        ):
            work_fixture = model_path.with_name("fixture.step")
            canonical_bytes = _normalize_step_bytes(canonical_fixture.read_bytes())
            tampered = (
                not work_fixture.is_file()
                or work_fixture.is_symlink()
                or _normalize_step_bytes(work_fixture.read_bytes()) != canonical_bytes
            )
            if tampered:
                if work_fixture.is_symlink() or work_fixture.is_file():
                    work_fixture.unlink()
                elif work_fixture.is_dir():
                    shutil.rmtree(work_fixture)
                shutil.copyfile(canonical_fixture, work_fixture)
                report = build_model(
                    model_path,
                    BuildOptions(
                        kernel=kernel_name,
                        use_cache=False,
                        run_sweep=True,
                        timeout_s=min(180, timeout_s),
                        cache_root=work_dir / ".cad-cache",
                    ),
                )

        if (
            not agent_result.ok
            or report is None
            or not report.ok
            or not model_path.is_file()
        ):
            err_msg = agent_result.error
            if report is not None and report.errors:
                err_msg = _format_report_errors(report) or err_msg
            return CaseEvalResult(
                case_id=case.id,
                tier=case.tier,
                kernel=kernel_name,
                passed=False,
                build_ok=bool(report.ok) if report is not None else False,
                gates_passed=0,
                gates_total=0,
                gates=[],
                sweep_passed=(
                    report.sweep.passed
                    if report is not None
                    and report.sweep is not None
                    and report.sweep.ran
                    else False
                ),
                visual_score=0.0,
                iterations=iters,
                tokens=tokens,
                elapsed_ms=elapsed_ms,
                error=err_msg,
            )

        if reference:
            check_data, check_err = _run_cadgenbench_grade_subprocess(
                model_path=model_path,
                reference_step_path=reference,
                report=report,
                timeout_s=min(180, timeout_s),
            )
        else:
            check_data, check_err = _run_checks_subprocess(
                checks_path=case.path / "checks.py",
                model_path=model_path,
                report=report,
                kernel_name=kernel_name,
                starter_model_path=case.path / case.starter_model
                if case.starter_model
                else None,
                timeout_s=min(180, timeout_s),
            )

        visual_ok = True
        visual_score = None
        visual_err = None
        if rubric_checks:
            sheet = Path(report.artifacts.get("contact_sheet", ""))
            if sheet.is_file():
                visual_ok, visual_score, visual_err = _run_visual_rubric_subprocess(
                    brief=brief,
                    contact_sheet_path=sheet,
                    report=report,
                    rubric_checks=rubric_checks,
                    # Use the same offline render checks across Tier 5 backends
                    # and oracle runs; Tiers 1-4 retain the independent VLM judge.
                    use_heuristic=case.tier == 5 or backend.name == "oracle",
                    timeout_s=min(30, timeout_s),
                )
            else:
                visual_ok, visual_score, visual_err = (
                    False,
                    0.0,
                    "Missing contact_sheet.png artifact",
                )

        if check_err is not None or check_data is None:
            return CaseEvalResult(
                case_id=case.id,
                tier=case.tier,
                kernel=kernel_name,
                passed=False,
                build_ok=True,
                gates_passed=0,
                gates_total=0,
                gates=[],
                sweep_passed=False,
                visual_score=visual_score,
                iterations=iters,
                tokens=tokens,
                elapsed_ms=elapsed_ms,
                error=check_err or "checks.py returned no result",
            )

        gates = _normalize_gates(check_data.get("gates") or [])
        metrics = check_data.get("metrics") or {}
        gates_passed = sum(1 for g in gates if g["passed"])
        gates_total = len(gates)
        checks_passed = bool(check_data.get("passed", False))
        drift = _finite_float(metrics.get("volume_drift_pct"))
        diff_lines = (
            int(metrics["diff_lines"])
            if isinstance(metrics.get("diff_lines"), int)
            else None
        )
        overall_passed = agent_result.ok and checks_passed and visual_ok
        error_msg = visual_err
        if not checks_passed and not error_msg:
            failed = [g["name"] for g in gates if not g["passed"]]
            error_msg = "Failed gates: " + ", ".join(failed) if failed else "Checks failed"

        return CaseEvalResult(
            case_id=case.id,
            tier=case.tier,
            kernel=kernel_name,
            passed=overall_passed,
            build_ok=True,
            gates_passed=gates_passed,
            gates_total=gates_total,
            gates=gates,
            sweep_passed=_extract_sweep_passed(gates, report),
            visual_score=visual_score,
            iterations=iters,
            tokens=tokens,
            elapsed_ms=elapsed_ms,
            volume_drift_pct=drift,
            error=error_msg,
            diff_lines=diff_lines,
        )


def _compute_tier_breakdown(
    results: Sequence[CaseEvalResult],
) -> dict[str, dict[str, Any]]:
    by_tier: dict[int, list[CaseEvalResult]] = {}
    for res in results:
        by_tier.setdefault(res.tier, []).append(res)

    breakdown: dict[str, dict[str, Any]] = {}
    for tier in sorted(by_tier):
        group = by_tier[tier]
        total = len(group)
        passed = sum(1 for r in group if r.passed)
        pass_1 = sum(1 for r in group if r.passed and r.iterations == 1)
        sweeps = [r.sweep_passed for r in group if r.sweep_passed is not None]
        visuals = [r.visual_score for r in group if r.visual_score is not None]
        breakdown[f"tier_{tier}"] = {
            "total": total,
            "passed": passed,
            "pass_rate": passed / total if total else 0.0,
            "pass_at_1": pass_1 / total if total else 0.0,
            "sweep_pass_rate": (
                sum(1 for s in sweeps if s) / len(sweeps) if sweeps else 0.0
            ),
            "mean_visual_score": (
                sum(visuals) / len(visuals) if visuals else 0.0
            ),
            "median_iterations": float(
                statistics.median([r.iterations for r in group])
            )
            if group
            else 0.0,
            "p50_ms": _percentile([r.elapsed_ms for r in group], 50.0),
        }
    return breakdown


def run_agent_eval(
    kernel: str = "occt",
    tiers: Sequence[int] | None = None,
    case_ids: Sequence[str] | None = None,
    llm_client: LLMClient | None = None,
    use_golden_oracle: bool = False,
    max_iterations: int = 5,
    output_json: Path | None = None,
    cases_dir: Path | None = None,
    backend: AgentBackendName = "lathe",
    categories: Sequence[str] | None = None,
    suite: str = "default",
    timeout_per_case: float = 600.0,
    cadgenbench_dir: Path | None = None,
    cadgenbench_fetch: bool = False,
) -> AgentScorecard:
    """Run the selected producer and grade each output in a fresh workspace."""
    if not 0 < timeout_per_case < math.inf:
        raise ValueError("timeout_per_case must be positive and finite")
    if cadgenbench_dir is not None or cadgenbench_fetch:
        from evals.cadgenbench import load_cadgenbench_cases

        root = cadgenbench_dir or Path.home() / ".cache" / "lathe" / "cadgenbench"
        cases = [
            c
            for c in load_cadgenbench_cases(
                root, task_types=categories, download=cadgenbench_fetch
            )
            if (case_ids is None or c.id in case_ids)
            and (tiers is None or c.tier in tiers)
        ]
        if not cases:
            raise ValueError("No matching CADGenBench cases")
    else:
        cases = discover_cases(cases_dir, tiers, case_ids, categories, suite)
    if use_golden_oracle:
        backend = "oracle"
    if backend == "lathe" and llm_client is None:
        llm_client = OpenAICompatibleClient(timeout_s=min(120, timeout_per_case))
    producer = get_backend(backend, llm_client=llm_client)
    model_name = "golden_oracle" if backend == "oracle" else backend
    if backend == "lathe":
        model_name = str(
            getattr(llm_client, "model", None) or type(llm_client).__name__
        )
    results = []
    for case in cases:
        res = _evaluate_agent_case(
            case, kernel, producer, max_iterations, timeout_per_case
        )
        res.category = case.category
        results.append(res)

    breakdown = {}
    for category in sorted({r.category for r in results}):
        group = [r for r in results if r.category == category]
        count = sum(r.passed for r in group)
        times = [r.elapsed_ms for r in group]
        breakdown[category] = {
            "total": len(group),
            "passed": count,
            "pass_rate": count / len(group),
            "p50_ms": _percentile(times, 50),
            "p95_ms": _percentile(times, 95),
        }
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    pass_rate = passed / total if total else 0.0
    pass_at_1 = (
        sum(1 for r in results if r.passed and r.iterations == 1) / total
        if total
        else 0.0
    )
    sweeps = [r.sweep_passed for r in results if r.sweep_passed is not None]
    sweep_pass_rate = (
        sum(1 for s in sweeps if s) / len(sweeps) if sweeps else 0.0
    )
    visuals = [r.visual_score for r in results if r.visual_score is not None]
    mean_visual_score = sum(visuals) / len(visuals) if visuals else 0.0
    median_iterations = (
        float(statistics.median([r.iterations for r in results])) if results else 0.0
    )
    total_tokens = sum(r.tokens for r in results)
    latencies = [r.elapsed_ms for r in results]

    locality_gates = [
        g
        for r in results
        for g in r.gates
        if g.get("name") == "revision_locality"
    ]
    revision_locality_rate = (
        sum(1 for g in locality_gates if g.get("passed")) / len(locality_gates)
        if locality_gates
        else None
    )

    scorecard = AgentScorecard(
        mode="agent",
        backend=backend,
        category_breakdown=breakdown,
        kernel=kernel,
        model_name=model_name,
        timestamp=_utc_timestamp(),
        total_cases=total,
        passed_cases=passed,
        pass_rate=pass_rate,
        pass_at_1=pass_at_1,
        pass_at_k=pass_rate,
        sweep_pass_rate=sweep_pass_rate,
        mean_visual_score=mean_visual_score,
        revision_locality_rate=revision_locality_rate,
        median_iterations=median_iterations,
        total_tokens=total_tokens,
        p50_ms=_percentile(latencies, 50.0),
        p95_ms=_percentile(latencies, 95.0),
        tier_breakdown=_compute_tier_breakdown(results),
        results=results,
    )
    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
    return scorecard


def diff_scorecards(
    baseline: AgentScorecard, current: AgentScorecard
) -> ScorecardDiff:
    """Compare two AgentScorecards to surface newly passed cases and regressions."""
    baseline_map = {r.case_id: r.passed for r in baseline.results}
    current_map = {r.case_id: r.passed for r in current.results}

    newly_passed = sorted(
        case_id
        for case_id, passed in current_map.items()
        if passed and case_id in baseline_map and not baseline_map[case_id]
    )
    regressions = sorted(
        case_id
        for case_id, passed in baseline_map.items()
        if passed and case_id in current_map and not current_map[case_id]
    )
    return ScorecardDiff(
        baseline_pass_rate=baseline.pass_rate,
        current_pass_rate=current.pass_rate,
        delta_pass_rate=current.pass_rate - baseline.pass_rate,
        newly_passed=newly_passed,
        regressions=regressions,
    )


def _fmt_pct(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def _fmt_kernel_cell(res: CaseEvalResult | None) -> str:
    if res is None:
        return "—"
    if res.error and "unavailable" in res.error.lower():
        return "UNAVAILABLE"
    if res.passed:
        return f"PASS ({res.gates_passed}/{res.gates_total}, {res.elapsed_ms:.0f}ms)"
    if res.build_ok:
        return f"BUILD ({res.gates_passed}/{res.gates_total}, {res.elapsed_ms:.0f}ms)"
    return f"FAIL ({res.elapsed_ms:.0f}ms)"


def format_scorecard_markdown(
    scorecard: AgentScorecard | KernelComparisonScorecard,
) -> str:
    """Render an AgentScorecard or KernelComparisonScorecard as crisp Markdown tables."""
    if isinstance(scorecard, KernelComparisonScorecard):
        lines = [
            "# Kernel Comparison Scorecard",
            "",
            f"- **Timestamp:** {scorecard.timestamp}",
            f"- **Kernels:** {', '.join(scorecard.kernels)}",
            f"- **Cases:** {len(scorecard.per_case)}",
            "",
            "## Backend Summary",
            "",
            "| Kernel | Version | Available | Build Pass | Checks Pass | Valid Manifold | STEP Roundtrip | Mean Drift (%) | p50 (ms) | p95 (ms) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |",
        ]
        for s in scorecard.summaries:
            drift_str = (
                f"{s.mean_volume_drift_pct:.4f}"
                if s.mean_volume_drift_pct is not None
                else "n/a"
            )
            avail = "yes" if s.available else "no"
            lines.append(
                f"| `{s.kernel}` | {s.version} | {avail} | "
                f"{s.build_pass_count}/{s.total_cases} | "
                f"{s.checks_pass_count}/{s.total_cases} | "
                f"{_fmt_pct(s.valid_manifold_rate)} | "
                f"{_fmt_pct(s.step_roundtrip_pass_rate)} | "
                f"{drift_str} | {s.p50_ms:.1f} | {s.p95_ms:.1f} |"
            )

        if scorecard.per_case:
            lines.extend(["", "## Per-Case Comparison", ""])
            header = "| Case | Tier | " + " | ".join(
                f"`{k}`" for k in scorecard.kernels
            ) + " |"
            sep = "| :--- | :---: | " + " | ".join(
                ":---" for _ in scorecard.kernels
            ) + " |"
            lines.extend([header, sep])
            for case_id, kernel_results in scorecard.per_case.items():
                tier = next(
                    (r.tier for r in kernel_results.values()),
                    0,
                )
                cells = [
                    _fmt_kernel_cell(kernel_results.get(k))
                    for k in scorecard.kernels
                ]
                lines.append(f"| `{case_id}` | T{tier} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    # AgentScorecard
    lines = [
        "# Agent Eval Scorecard",
        "",
        f"- **Kernel:** `{scorecard.kernel}`",
        f"- **Model:** `{scorecard.model_name}`",
        f"- **Timestamp:** {scorecard.timestamp}",
        f"- **Pass Rate (pass@k):** {scorecard.passed_cases}/{scorecard.total_cases} ({_fmt_pct(scorecard.pass_rate)})",
        f"- **pass@1:** {_fmt_pct(scorecard.pass_at_1)}",
        f"- **Sweep Pass Rate:** {_fmt_pct(scorecard.sweep_pass_rate)}",
        f"- **Mean Visual Score:** {_fmt_pct(scorecard.mean_visual_score)}",
    ]
    if scorecard.revision_locality_rate is not None:
        lines.append(
            f"- **Revision Locality:** {_fmt_pct(scorecard.revision_locality_rate)}"
        )
    lines.extend(
        [
            f"- **Median Iterations:** {scorecard.median_iterations:.1f}",
            f"- **Total Tokens:** {scorecard.total_tokens}",
            f"- **Latency (p50 / p95):** {scorecard.p50_ms:.1f} ms / {scorecard.p95_ms:.1f} ms",
        ]
    )

    lines.append(f"- **Backend:** `{scorecard.backend}`")
    if scorecard.category_breakdown:
        lines.extend(
            [
                "",
                "## Category Breakdown",
                "",
                "| Category | Passed | Pass Rate | p50 (ms) | p95 (ms) |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for category, stats in scorecard.category_breakdown.items():
            lines.append(
                f"| `{category}` | {stats['passed']}/{stats['total']} | "
                f"{_fmt_pct(stats['pass_rate'])} | {stats['p50_ms']:.1f} | {stats['p95_ms']:.1f} |"
            )

    if scorecard.tier_breakdown:
        lines.extend(
            [
                "",
                "## Tier Breakdown",
                "",
                "| Tier | Passed | Pass Rate | pass@1 | Sweep | Visual | Median Iters | p50 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |",
            ]
        )
        for tier_key, stats in scorecard.tier_breakdown.items():
            lines.append(
                f"| `{tier_key}` | {stats['passed']}/{stats['total']} | "
                f"{_fmt_pct(stats['pass_rate'])} | "
                f"{_fmt_pct(stats['pass_at_1'])} | "
                f"{_fmt_pct(stats['sweep_pass_rate'])} | "
                f"{_fmt_pct(stats['mean_visual_score'])} | "
                f"{stats['median_iterations']:.1f} | {stats['p50_ms']:.1f} |"
            )

    if scorecard.results:
        lines.extend(
            [
                "",
                "## Per-Case Results",
                "",
                "| Case | Tier | Status | Build | Gates | Sweep | Visual | Iters | Tokens | Time (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |",
            ]
        )
        for r in scorecard.results:
            status = "PASS" if r.passed else "FAIL"
            build = "ok" if r.build_ok else "fail"
            sweep = (
                "n/a"
                if r.sweep_passed is None
                else ("pass" if r.sweep_passed else "fail")
            )
            visual = (
                "n/a" if r.visual_score is None else f"{r.visual_score:.2f}"
            )
            lines.append(
                f"| `{r.case_id}` | T{r.tier} | {status} | {build} | "
                f"{r.gates_passed}/{r.gates_total} | {sweep} | {visual} | "
                f"{r.iterations} | {r.tokens} | {r.elapsed_ms:.1f} |"
            )
    errors = [r for r in scorecard.results if r.error]
    if errors:
        lines.extend(["", "## Case Errors", ""])
        for r in errors:
            lines.append(f"- `{r.case_id}` — {r.error}")
    return "\n".join(lines)
