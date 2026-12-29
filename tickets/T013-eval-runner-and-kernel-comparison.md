# T013: Eval Runner, Scorecard & Head-to-Head Kernel Comparison

**Dependencies:** T003, T007, T009, T011, T012

## Scope

Implement the versioned eval harness runner under `evals/` supporting both orthogonal modes from `ARCHITECTURE.md` §5:
1. **Agent Eval Mode (`mode="agent"`):** Runs an agent (`AgentLoop` with configured LLM or golden/scripted baseline) across selected tiers/cases, runs each case's independent `checks.py` and `rubric.yaml` visual checks in fresh subprocesses, and emits structured JSON + Markdown scorecards (`pass@1`, `pass@k`, parametric-sweep pass rate, visual rubric score, revision locality, median iterations, token count, p50/p95 latency) plus regression diffing against a prior baseline scorecard.
2. **Kernel Eval Mode (`mode="kernel"`):** Runs the *exact same* canonical `golden_model.py` scripts across multiple kernel backends (e.g., `occt` vs `manifold`, and gracefully reporting `unavailable` kernels like `smlib`/`rust_brep` if requested), measuring rebuild pass rate, B-Rep validity, `checks.py` gate survival, STEP roundtrip volume drift, and p50/p95 build latency in a side-by-side comparison scorecard.

## Files to Create / Modify

- `evals/__init__.py` (create)
- `evals/schema.py` (create: Pydantic models `EvalCaseSpec`, `GateResult`, `CaseEvalResult`, `AgentScorecard`, `KernelCaseMetric`, `KernelBackendSummary`, `KernelComparisonScorecard`, `ScorecardDiff`)
- `evals/runner.py` (create: `discover_cases(...)`, `run_kernel_eval(...)`, `run_agent_eval(...)`, `diff_scorecards(...)`, `format_scorecard_markdown(...)`)
- `tests/test_eval_runner.py` (create)

## Concrete Interfaces & APIs

### `evals/schema.py`
- `EvalCaseSpec(id: str, tier: int, title: str, path: Path, tags: list[str], starter_model: str | None = None, selection_file: str | None = None, fixture_module: str | None = None, max_diff_lines: int | None = None)`
- `CaseEvalResult(case_id: str, tier: int, kernel: str, passed: bool, build_ok: bool, gates_passed: int, gates_total: int, gates: list[dict[str, Any]], sweep_passed: bool | None, visual_score: float | None, iterations: int = 1, tokens: int = 0, elapsed_ms: float = 0.0, volume_drift_pct: float | None = None, error: str | None = None)`
- `AgentScorecard(mode: Literal["agent"] = "agent", kernel: str, model_name: str, timestamp: str, total_cases: int, passed_cases: int, pass_rate: float, pass_at_1: float, sweep_pass_rate: float, mean_visual_score: float, median_iterations: float, total_tokens: int, p50_ms: float, p95_ms: float, tier_breakdown: dict[str, dict[str, Any]], results: list[CaseEvalResult])`
- `KernelBackendSummary(kernel: str, version: str, available: bool, total_cases: int, build_pass_count: int, checks_pass_count: int, valid_manifold_rate: float, step_roundtrip_pass_rate: float, mean_volume_drift_pct: float | None, p50_ms: float, p95_ms: float)`
- `KernelComparisonScorecard(mode: Literal["kernel"] = "kernel", timestamp: str, kernels: list[str], summaries: list[KernelBackendSummary], per_case: dict[str, dict[str, CaseEvalResult]])`
- `ScorecardDiff(baseline_pass_rate: float, current_pass_rate: float, delta_pass_rate: float, newly_passed: list[str], regressions: list[str])`

### `evals/runner.py`
- `discover_cases(cases_dir: Path | None = None, tiers: Sequence[int] | None = None, case_ids: Sequence[str] | None = None) -> list[EvalCaseSpec]`
- `run_kernel_eval(kernels: Sequence[str] = ("occt", "manifold"), tiers: Sequence[int] | None = None, case_ids: Sequence[str] | None = None, output_json: Path | None = None, cases_dir: Path | None = None) -> KernelComparisonScorecard`:
  - Prepares any Tier 4 fixtures (`fixture.py`'s `ensure_fixture_step`).
  - For each kernel in `kernels` and each discovered case, runs `build_model(golden_model.py, BuildOptions(kernel=k, use_cache=False, render_views=False))` (or with `render_views=True` for primary kernel) and executes `checks.py`'s `run_checks(...)`, capturing timing, validity, STEP drift, and failures cleanly without crashing the whole run if a kernel fails an unsupported op.
- `run_agent_eval(kernel: str = "occt", tiers: Sequence[int] | None = None, case_ids: Sequence[str] | None = None, llm_client: LLMClient | None = None, use_golden_oracle: bool = False, max_iterations: int = 5, output_json: Path | None = None, cases_dir: Path | None = None) -> AgentScorecard`:
  - Runs each case in a temporary isolated working directory (copying `starter_model.py` / `selection.json` / STEP fixtures when present).
  - When `use_golden_oracle=True` (used for deterministic harness verification without external API keys), uses a `ScriptedLLMClient` that emits the case's `golden_model.py` + `HeuristicVisualCritic` over `rubric.yaml`, exercising the ENTIRE `AgentLoop` -> `CadToolset` -> `build_model` -> `checks.py` -> scorecard pipeline!
  - Otherwise uses provided `llm_client` (or `OpenAICompatibleClient` from environment).
- `diff_scorecards(baseline: AgentScorecard, current: AgentScorecard) -> ScorecardDiff`
- `format_scorecard_markdown(scorecard: AgentScorecard | KernelComparisonScorecard) -> str` (renders crisp Markdown tables for terminal/CI inspection).

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_eval_runner.py -v
uv run python -c "
from evals.runner import discover_cases, run_kernel_eval, format_scorecard_markdown
cases = discover_cases()
assert len(cases) == 20, f'Expected 20 cases, got {len(cases)}'
sc = run_kernel_eval(kernels=['occt', 'manifold'], case_ids=['t1_l_bracket', 't1_pipe_flange', 't1_motor_mount'])
print(format_scorecard_markdown(sc))
occt_s = next(s for s in sc.summaries if s.kernel == 'occt')
mf_s = next(s for s in sc.summaries if s.kernel == 'manifold')
assert occt_s.checks_pass_count == 3
assert mf_s.build_pass_count >= 2
"
uv run ruff check evals/__init__.py evals/schema.py evals/runner.py tests/test_eval_runner.py
```

`tests/test_eval_runner.py` MUST verify:
1. `discover_cases()` finds all **20** cases across Tiers 1, 2, 3, and 4 (`6 + 5 + 4 + 5 == 20`).
2. `run_kernel_eval(kernels=["occt", "manifold"], ...)` produces a valid `KernelComparisonScorecard` comparing `OcctKernel` and `ManifoldKernel` side-by-side on identical unmodified `golden_model.py` scripts, writes valid JSON, and formats readable Markdown.
3. `run_agent_eval(..., use_golden_oracle=True, case_ids=["t1_l_bracket", "t3_spur_gearbox", "t4_gearbox_revision"])` runs the full `AgentLoop` + `checks.py` + `rubric.yaml` pipeline and reports `pass_rate == 1.0`.
4. `diff_scorecards(...)` accurately reports `newly_passed`, `regressions`, and `delta_pass_rate`.

## Out of Scope

- Do NOT modify `evals/cases/*` (`T011`, `T012`).
- Do NOT modify `cad/cli.py` (`T014`).
