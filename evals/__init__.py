"""Versioned CAD eval harness: case discovery, agent & kernel scorecards, diffing."""

from evals.runner import (
    diff_scorecards,
    discover_cases,
    format_scorecard_markdown,
    run_agent_eval,
    run_kernel_eval,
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

__all__ = [
    "AgentScorecard",
    "CaseEvalResult",
    "EvalCaseSpec",
    "GateResult",
    "KernelBackendSummary",
    "KernelCaseMetric",
    "KernelComparisonScorecard",
    "ScorecardDiff",
    "diff_scorecards",
    "discover_cases",
    "format_scorecard_markdown",
    "run_agent_eval",
    "run_kernel_eval",
]
