# T027: Kernel Stress Corpus (50+ Cases) & Planetary Gearbox Grader Fix

**Dependencies:** none (Direction A Wave 1 — parallel with T029)

## Scope

Establish Lathe's empirical kernel reliability gate and remove the two known layout-heuristic false failures from the planetary gearbox grader:

### Part A — Deterministic Kernel Stress Corpus (`>= 50` Cases)
1. **Curated 54-case deterministic B-Rep stress corpus** under `evals/stress/` organized into 6 categories (every case authored strictly in `cad.dsl` with zero kernel imports, returning a `Part` or `Assembly` plus geometric invariants):
   - `hard_booleans` (**12 cases**): coplanar-face union, coplanar-face cut, tangent cylinder-on-cylinder union, tangent sphere-box intersection, grazing cylindrical cut, thin sliver removal (`0.05 mm` overlap), near-degenerate shallow pocket (`0.02 mm`), repeated stacked boolean cuts (10 overlapping pockets), multi-tool simultaneous union/cut (12 tools), glue-shift touching blocks, box-in-box exact boundary cut, intersecting angled cylindrical bores.
   - `fillets_chamfers` (**10 cases**): constant fillet near edge-collapse limit (`r = 0.48 * thickness`), 3-edge convex+concave vertex junction, 4-edge valence vertex fillet, fillet along boolean cylinder-box intersection seam, variable-radius fillet (`r1=0.5 -> r2=3.5`) on curved edge, fillet-after-fillet chained blends, symmetric chamfer near face limit, asymmetric chamfer with explicit `ref_face`, distance-angle chamfer (`30 deg`) on stepped shoulder, chamfer on thin-walled slot lip (`1.2 mm` wall).
   - `shells_offsets` (**8 cases**): inward shell on filleted box (`t=1.5 mm`), inward shell on drafted cast enclosure, multi-open-face shell (2 adjacent open faces), tight-corner shell (`r_inner < thickness`), outward shell on stepped cylinder, negative 3D solid offset near wall collapse, thicken curved NURBS patch to solid, symmetric thicken on ruled/curved shell.
   - `sweeps_lofts` (**8 cases**): circular profile swept along 3D spline with tight bend, rectangular profile along 3D helix (`fixed_binormal`), multi-section variable-profile sweep with `scale_law`, pipe sweep with `transition="round"` sharp 90-degree corners, loft round-to-square transition, multi-profile loft with 2 guide curves, loft with inner hole cut-through, apex loft to `end_vertex` with `continuity="g2"`.
   - `healing_repair` (**6 cases**): `heal(unify_same_domain=True)` merging coplanar split faces, `heal(fix_small_faces=True)` removing sliver faces, `sew_shapes` + `heal(sew=True)` closing 6-patch box with `1e-5 mm` edge gaps, `defeature()` removing filleted boss from base plate, `defeature()` removing blind hole from curved wall, STEP AP242 + IGES + BREP roundtrip fidelity on a filleted-shelled-swept hybrid part.
   - `large_assemblies` (**6 cases**): 36-body bolted flange stack with interference check, 60-body instanced fastener array (`pattern_grid` + `Assembly`), 2-gear meshing pair (`min_distance <= 0.1 mm`, zero overlap), 12-link articulated kinematic chain (`verify_poses` across 4 poses), 24-body multi-material XCAF STEP AP242 roundtrip (`import_step_metadata`), 82-body instanced subassembly build & clearance check.
   - *(Total: 50 cases minimum; add 4 extra cross-domain cases such as helical ISO thread cut, cylindrical emboss + fillet, split-and-reunion, and drafted-ribbed-shelled housing for 54 total.)*
2. **Stress Runner & Structured Scorecard (`evals/stress/runner.py`, `evals/stress/schema.py`)**:
   - Runs every stress case in isolation (fresh kernel per case or sandboxed subprocess with per-case timeout) across requested kernels (`occt`, and `manifold` where supported; `KernelError("UNSUPPORTED_OP", ...)` recorded distinctly as `unsupported` rather than crashing the suite).
   - Captures per-case: `case_id`, `category`, `kernel`, `passed`, `status` (`"pass" | "fail" | "unsupported" | "timeout"`), `valid_manifold`, `error_code`, `error_message`, `fallback_count`, `fallbacks` (reads `getattr(report, "fallbacks", [])` or `kernel.fallbacks()` when available in T030; defaults to `0`/`[]` prior to T030), and `elapsed_ms`.
   - Computes per-kernel summary: overall `pass_rate`, `supported_pass_rate` (excluding `unsupported`), per-category breakdown (`total`, `passed`, `failed`, `unsupported`, `pass_rate`, `fallback_count`, `p50_ms`, `p95_ms`), `error_codes: dict[str, int]` histogram, total `fallback_count`, and `p50_ms`/`p95_ms`.
3. **CLI Exposure (`cad/cli.py`)**:
   - Add `--stress` flag (boolean shorthand) and `--suite {default,stress}` option to `cad eval` (compatible with `--kernels occt,manifold`, `--category <csv>`, `--cases <csv>`, `--output <json>`, `--baseline <json>`).
   - Print a crisp Markdown summary table (overall + per-category + error code histogram + fallback counts + timing) and optionally write `StressScorecard` JSON to `--output`.

### Part B — Planetary Gearbox Grader Fix (`evals/cases/t3_planetary_gearbox/checks.py`)
Fix the two false failures documented in `evals/results/planetary-h2h-2026-12-29/SUMMARY.md` using **pure geometric classification** (no part-name heuristics):
1. **Straddle carriers**:
   - Current defect (`checks.py` line 298): rejects any candidate with `b.bbox.min_pt[2] < gear_z1 - 0.5`, which falsely rejects Neon's valid straddle carrier (plates both below and above the gear plane joined by bridges).
   - Fix: accept carriers that span the three planet centers in XY, are roughly coaxial (`on_axis(n, 3.0)`), and extend to at least `gear_z1 - 0.5` at the top (`b.bbox.max_pt[2] >= gear_z1 - 0.5`), covering both single-plate carriers above the gears AND straddle carriers spanning below and above the gears.
2. **Static ring-clamping spacers**:
   - Current defect (`checks.py` lines 294–306 & 428–445): Astra's `ring_spacer` sits above the ring gear and its outer annulus XY bbox happens to enclose the planet centers, so it gets misclassified as a carrier, added to `moving`, and fails `running_clearance` because it touches `ring`, `base`, and `cover` at `0.0 mm`.
   - Fix: load placed kernel shapes (`_load_shapes(model_path)`) before carrier classification and verify that a candidate carrier **actually engages the planet-carrier mechanism rather than being a hollow outer static clamping ring**:
     - A valid carrier must either:
       - have material/pin-engagement near all three planet centers (`closest_point` / `BRepExtrema` distance from candidate to each planet's center axis segment `(px, py, gear_z0..cand_z1)` `<= 6.0 mm`, or cylindrical holes/bosses centered within `2.0 mm` of all 3 planet XY centers), **and** engage/approach the output shaft (`dist(cand, output_shaft) <= 2.5 mm`), **OR**
       - explicitly exclude outer clamping rings/spacers whose radial interior is empty around the planet centers (`min` distance to all 3 planet center axes `> 6.0 mm` AND `dist(cand, output_shaft) > 2.5 mm` AND contacts static `ring` or `housing` with `dist < 0.05 mm`).
     - Critical negative invariant: a *real* carrier (one engaging the planet centers and output shaft) that mistakenly touches the housing or ring (`dist < 0.3 mm`) MUST STILL be classified as a carrier and MUST STILL FAIL `running_clearance`.

## Files to Create / Modify

- `evals/stress/__init__.py` (create — public exports for stress corpus and runner)
- `evals/stress/schema.py` (create — Pydantic models `StressCaseSpec`, `StressCaseResult`, `StressCategorySummary`, `StressKernelSummary`, `StressScorecard`)
- `evals/stress/cases.py` (create — 54 deterministic stress cases across 6 categories with invariant verifiers)
- `evals/stress/runner.py` (create — `run_stress_eval()`, `format_stress_markdown()`, `diff_stress_scorecards()`)
- `evals/cases/t3_planetary_gearbox/checks.py` (modify — fix straddle carrier acceptance and static ring-spacer exclusion)
- `cad/cli.py` (modify — add `--stress`, `--suite`, and `--category` options to `p_eval` and dispatch in `_cmd_eval`; do NOT touch `_format_build_summary` or non-eval subcommands)
- `tests/test_kernel_stress_corpus.py` (create — unit & smoke tests for corpus size >= 50, determinism, schema serialization, CLI `--stress` / `--suite stress`, and Manifold `UNSUPPORTED_OP` handling)
- `tests/test_gearbox_grader.py` (create — regression tests verifying golden 4:1 & 5:1, Neon 4:1 & 5:1, Astra 4:1 & 5:1 all score 17/17, plus negative tests for missing carrier and colliding real carrier)

## Concrete Interfaces & APIs

### 1. `evals/stress/schema.py`
```python
StressCategory = Literal[
    "hard_booleans",
    "fillets_chamfers",
    "shells_offsets",
    "sweeps_lofts",
    "healing_repair",
    "large_assemblies",
]
StressStatus = Literal["pass", "fail", "unsupported", "timeout"]

class StressCaseResult(BaseModel):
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
    fallback_count: int
    error_codes: dict[str, int] = Field(default_factory=dict)
    p50_ms: float
    p95_ms: float
    categories: dict[str, StressCategorySummary] = Field(default_factory=dict)

class StressScorecard(BaseModel):
    mode: Literal["stress"] = "stress"
    timestamp: str
    kernels: list[str]
    summaries: list[StressKernelSummary]
    results: list[StressCaseResult]
```

### 2. `evals/stress/runner.py`
```python
def run_stress_eval(
    kernels: Sequence[str] = ("occt",),
    categories: Sequence[StressCategory] | None = None,
    case_ids: Sequence[str] | None = None,
    timeout_s: float = 30.0,
    output_json: Path | None = None,
) -> StressScorecard: ...

def format_stress_markdown(scorecard: StressScorecard) -> str: ...
```

### 3. CLI (`cad/cli.py`)
```bash
cad eval --stress [--kernels occt,manifold] [--category hard_booleans,fillets_chamfers] [--cases id1,id2] [--output stress.json]
cad eval --suite stress [--kernels occt] [--output stress.json]
```

### 4. `evals/cases/t3_planetary_gearbox/checks.py`
- Helper `_is_carrier_candidate(name, body, *, planets, bodies, gear_z0, gear_z1, output_shafts, ring, housing, kernel, shapes) -> bool`:
  - Returns `True` for single-plate above-gear carriers AND straddle carriers spanning below and above gears that engage the planet centers and output shaft.
  - Returns `False` for static outer clamping rings/spacers (e.g. `ring_spacer`) that do not engage the planet centers or output shaft.

## Concrete Test Cases Required

1. **`tests/test_kernel_stress_corpus.py`**:
   - Assert `len(STRESS_CASES) >= 50` with unique IDs and all 6 categories represented (`hard_booleans >= 12`, `fillets_chamfers >= 10`, `shells_offsets >= 8`, `sweeps_lofts >= 8`, `healing_repair >= 6`, `large_assemblies >= 6`).
   - Run `run_stress_eval(kernels=("occt",), categories=("hard_booleans", "fillets_chamfers"))` and verify deterministic results, valid `StressScorecard` JSON roundtrip, populated `categories`, `error_codes`, `fallback_count`, and timing (`p50_ms`, `p95_ms`).
   - Run a small subset with `kernels=("occt", "manifold")` and verify `UNSUPPORTED_OP` on Manifold maps cleanly to `status == "unsupported"` without aborting the run.
   - CLI test invoking `cad eval --stress --cases <2_fast_cases> --kernels occt --output <tmp>/stress.json` and `cad eval --suite stress ...`, verifying exit code 0 and valid JSON scorecard output.
   - Full baseline smoke test (can be marked or run directly) recording OCCT baseline pass rate across all 50+ cases.
2. **`tests/test_gearbox_grader.py`**:
   - Grade `evals/cases/t3_planetary_gearbox/golden_model.py` (`LATHE_EXPECTED_RATIO=4`) → **17/17** passed (`passed == True`, `carrier` found, `running_clearance` passed).
   - Grade `evals/cases/t3_planetary_gearbox/golden_model_5to1.py` (`LATHE_EXPECTED_RATIO=5`) → **17/17** passed.
   - Grade `evals/results/planetary-h2h-2026-12-29/neon/model_4to1.py` (`LATHE_EXPECTED_RATIO=4`) → **17/17** passed (`carrier` identifies `"carrier"`).
   - Grade `evals/results/planetary-h2h-2026-12-29/neon/model_5to1.py` (`LATHE_EXPECTED_RATIO=5`, `starter_model_path=.../neon/model_4to1.py`) → **18/18** passed (17 core + `revision_locality`).
   - Grade `evals/results/planetary-h2h-2026-12-29/astra/model_4to1.py` (`LATHE_EXPECTED_RATIO=4`) → **17/17** passed (`"ring_spacer"` NOT in `carrier_candidates`; `"carrier"` IS in `carrier_candidates`; `running_clearance` >= 0.3 mm).
   - Grade `evals/results/planetary-h2h-2026-12-29/astra/model_5to1.py` (`LATHE_EXPECTED_RATIO=5`, `starter_model_path=.../astra/model_4to1.py`) → **18/18** passed (17 core + `revision_locality`).
   - **Negative regression 1 (missing carrier)**: build golden model without the carrier body → `carrier` gate MUST FAIL.
   - **Negative regression 2 (colliding real carrier)**: shift golden carrier so it touches `housing_cover` (`gap == 0.0`) → `carrier` gate passes AND `running_clearance` gate MUST FAIL (proving real carriers are never exempted as spacers).

## Acceptance Criteria & Verification Commands

```bash
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen pytest tests/test_kernel_stress_corpus.py tests/test_gearbox_grader.py tests/test_eval_runner.py tests/test_cli_e2e.py -v
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen ruff check evals/stress evals/cases/t3_planetary_gearbox/checks.py cad/cli.py tests/test_kernel_stress_corpus.py tests/test_gearbox_grader.py
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen cad eval --stress --kernels occt --output /tmp/occt_stress_baseline.json
```

## Out of Scope

- Do NOT modify `OcctKernel` recovery logic here (that belongs to `T030`); `T027` establishes the honest unhardened baseline first.
- Do NOT touch `reference/partbench`.
