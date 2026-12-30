"""Pydantic schemas for eval cases, per-case results, scorecards, and diffs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class EvalCaseSpec(BaseModel):
    """Metadata describing a single eval benchmark case under evals/cases/."""

    id: str
    tier: int
    title: str
    category: str = "general"
    reference_images: list[str] = Field(default_factory=list)
    reference_svg: str | None = None
    path: Path
    tags: list[str] = Field(default_factory=list)
    starter_model: str | None = None
    selection_file: str | None = None
    fixture_module: str | None = None
    max_diff_lines: int | None = None


class GateResult(BaseModel):
    """Normalized hard-gate outcome returned by a case's checks.py."""

    name: str
    passed: bool
    detail: str = ""
    actual: Any = None
    expected: Any = None


class CaseEvalResult(BaseModel):
    """Per-case evaluation outcome for either agent or kernel mode."""

    case_id: str
    category: str = "general"
    tier: int
    kernel: str
    passed: bool
    build_ok: bool
    gates_passed: int
    gates_total: int
    gates: list[dict[str, Any]] = Field(default_factory=list)
    sweep_passed: bool | None = None
    visual_score: float | None = None
    iterations: int = 1
    tokens: int = 0
    elapsed_ms: float = 0.0
    volume_drift_pct: float | None = None
    error: str | None = None
    diff_lines: int | None = None


class AgentScorecard(BaseModel):
    """Aggregate scorecard for Agent Eval Mode."""

    mode: Literal["agent"] = "agent"
    backend: str = "lathe"
    category_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    kernel: str
    model_name: str
    timestamp: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    pass_at_1: float
    sweep_pass_rate: float
    mean_visual_score: float
    median_iterations: float
    total_tokens: int
    p50_ms: float
    p95_ms: float
    tier_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    results: list[CaseEvalResult] = Field(default_factory=list)
    pass_at_k: float | None = None
    revision_locality_rate: float | None = None


class KernelCaseMetric(BaseModel):
    """Single kernel-vs-case measurement record."""

    case_id: str
    tier: int
    kernel: str
    build_ok: bool
    checks_passed: bool
    valid_manifold: bool
    step_roundtrip_passed: bool | None = None
    volume_drift_pct: float | None = None
    elapsed_ms: float = 0.0
    gates_passed: int = 0
    gates_total: int = 0
    error: str | None = None

    @classmethod
    def from_case_result(cls, result: CaseEvalResult) -> KernelCaseMetric:
        """Build a KernelCaseMetric projection from a CaseEvalResult."""
        valid_gate = next(
            (g for g in result.gates if g.get("name") == "valid_manifold"), None
        )
        step_gate = next(
            (g for g in result.gates if g.get("name") == "step_roundtrip"), None
        )
        valid_manifold = (
            bool(valid_gate["passed"]) if valid_gate is not None else result.build_ok
        )
        step_roundtrip_passed = (
            bool(step_gate["passed"]) if step_gate is not None else None
        )
        return cls(
            case_id=result.case_id,
            tier=result.tier,
            kernel=result.kernel,
            build_ok=result.build_ok,
            checks_passed=result.passed,
            valid_manifold=valid_manifold,
            step_roundtrip_passed=step_roundtrip_passed,
            volume_drift_pct=result.volume_drift_pct,
            elapsed_ms=result.elapsed_ms,
            gates_passed=result.gates_passed,
            gates_total=result.gates_total,
            error=result.error,
        )


class KernelBackendSummary(BaseModel):
    """Aggregate kernel evaluation metrics across all tested cases."""

    kernel: str
    version: str
    available: bool
    total_cases: int
    build_pass_count: int
    checks_pass_count: int
    valid_manifold_rate: float
    step_roundtrip_pass_rate: float
    mean_volume_drift_pct: float | None = None
    p50_ms: float
    p95_ms: float


class KernelComparisonScorecard(BaseModel):
    """Side-by-side scorecard comparing kernel backends on identical golden models."""

    mode: Literal["kernel"] = "kernel"
    timestamp: str
    kernels: list[str]
    summaries: list[KernelBackendSummary]
    per_case: dict[str, dict[str, CaseEvalResult]]


class ScorecardDiff(BaseModel):
    """Regression diff between a baseline and current AgentScorecard."""

    baseline_pass_rate: float
    current_pass_rate: float
    delta_pass_rate: float
    newly_passed: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
