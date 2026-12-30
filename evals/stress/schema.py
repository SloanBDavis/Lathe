"""Serializable stress cases, observations and per-backend aggregates."""

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from cad.dsl import Assembly, Part

StressCategory = Literal[
    "hard_booleans",
    "fillets_chamfers",
    "shells_offsets",
    "sweeps_lofts",
    "healing_repair",
    "large_assemblies",
]
StressStatus = Literal["pass", "fail", "unsupported", "timeout"]


StressKind = Literal["positive", "negative_control"]


class CaseDefinition(BaseModel):
    kind: StressKind = "positive"
    oracle_version: int = 1
    required_operation: str = ""
    tolerance_mm: float = 1e-5


class StressCaseResult(CaseDefinition):
    case_id: str
    category: StressCategory
    kernel: str
    status: StressStatus
    passed: bool
    valid_manifold: bool = False
    error_code: str | None = None
    error_message: str | None = None
    fallback_count: int = 0
    fallbacks: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class StressCategorySummary(BaseModel):
    category: StressCategory
    total: int
    passed: int
    failed: int
    unsupported: int
    pass_rate: float
    fallback_count: int
    p50_ms: float
    p95_ms: float


class StressKernelSummary(BaseModel):
    kernel: str
    version: str
    available: bool
    total: int
    passed: int
    failed: int
    unsupported: int
    pass_rate: float
    supported_pass_rate: float
    positive_pass_rate: float = 0
    altered_geometry_passed: int = 0
    negative_total: int = 0
    negative_passed: int = 0
    negative_pass_rate: float = 0
    fallback_count: int
    error_codes: dict[str, int] = Field(default_factory=dict)
    p50_ms: float
    p95_ms: float
    categories: dict[str, StressCategorySummary] = Field(default_factory=dict)


class StressScorecard(BaseModel):
    mode: Literal["stress"] = "stress"
    corpus_version: int = 1
    timeout_s: float = 30
    timestamp: str
    kernels: list[str]
    summaries: list[StressKernelSummary]
    results: list[StressCaseResult]


class StressCaseSpec(CaseDefinition):
    case_id: str
    category: StressCategory
    oracle_version: int = 2
    build: Callable[[], Part | Assembly] = Field(exclude=True)
    body_count: int = 1
    volume_range: tuple[float, float]
    mesh_volume_range: tuple[float, float] | None = None
