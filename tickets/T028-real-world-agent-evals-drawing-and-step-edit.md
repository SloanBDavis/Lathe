# T028: Real-World Agent Evals (Drawing-to-3D, Multi-Feature STEP-Edit, CADGenBench Adapter & Multi-Backend Runner)

**Dependencies:** T027 (shares `cad/cli.py` `_cmd_eval` options; can be developed in parallel by scoping strictly to new eval cases, `evals/cadgenbench.py`, `evals/backends.py`, and `evals/runner.py`)

## Scope

Expand Lathe's agent benchmark suite from synthetic single-part/thin-STEP tasks to real-world industrial engineering workflows, with a multi-backend runner supporting `lathe`, `astra` (`codex exec`), and `neon` (`agy -p`):

1. **Drawing/Image-to-3D Eval Cases (4 self-contained Lathe-native fixtures in `evals/cases/`)**:
   - Each case includes `case.yaml` (`tier: 5`, `category: "drawing_to_3d"`, `reference_images: ["drawing.png"]`, `reference_svg: "drawing.svg"`), `prompt.md`, pre-rendered `drawing.svg` + `drawing.png` (orthographic 3-view + iso with crisp dimension annotations so offline evals never require external tools), `golden_model.py`, `checks.py`, and `rubric.yaml`.
   - 4 diverse mechanical parts:
     1. `t5_draw_stepped_bracket`: Stepped L-bracket with diagonal stiffening gusset, 2 counterbored base mounting holes, 1 elongated upright slot, and filleted transitions.
     2. `t5_draw_bearing_pillow`: Flange-mounted bearing pillow block with stepped coaxial bore (bearing seat + shaft clearance), 4-bolt mounting base, side reinforcement ribs, and exterior chamfers.
     3. `t5_draw_manifold_block`: Cross-drilled hydraulic manifold block with intersecting orthogonal internal galleries, counterbored port faces on 3 sides, 4 corner mounting thru-holes, and chamfered edges.
     4. `t5_draw_revolved_spindle`: Multi-stepped turned spindle with shaft shoulders, radial O-ring/relief groove, integral mounting flange with 6-bolt circular pattern, axial thru-bore, and chamfered ends.
   - Deterministic drawing generator helper `evals/cases/_drawing_fixtures.py` rendering annotated 3-view PNG/SVG drawings from `golden_model.py` using Lathe's HLR `export_svg` + Pillow/matplotlib PNG rasterization (no system Inkscape/Cairo required).
2. **Multi-Feature STEP-Edit Eval Cases (4 self-contained Lathe-native fixtures in `evals/cases/`)**:
   - Each case includes `case.yaml` (`tier: 5`, `category: "step_edit"`, `fixture_module: "fixture.py"`), `fixture.py` (`ensure_fixture_step(dest)`), `prompt.md`, `starter_model.py` (minimal `Part.import_step("fixture.step")` starter), `golden_model.py`, `checks.py` (verifies `fixture.step` was actually imported, original unmodified regions are preserved, all requested multi-feature additions/removals match tight geometric/topological tolerances, valid closed manifold, and STEP roundtrip), and `rubric.yaml`.
   - 4 multi-feature STEP-edit tasks:
     1. `t5_step_edit_housing_bosses`: Import cast housing STEP; add 2 raised mounting bosses with ISO M5 counterbored holes on the side wall, cut a top rectangular gasket pocket, and fillet the boss-to-wall intersections.
     2. `t5_step_edit_flange_upgrade`: Import 4-bolt pipe flange STEP; add a radial sensor boss with an M6 tapped hole, add 4 stiffening ribs between hub and flange face, and chamfer the main inner bore.
     3. `t5_step_edit_bracket_lightening`: Import heavy machined mounting block STEP; mill 2 symmetric through lightening pockets with filleted internal corners, drill 4 corner M4 clearance holes, and chamfer top outer perimeter edges.
     4. `t5_step_edit_manifold_ports`: Import valve body STEP; add a stepped side-entry port (counterbore + thru-bore intersecting the main central gallery), add a bottom alignment slot, and verify preserved outer envelope + added internal passage connectivity.
3. **Apache-2.0 CADGenBench Loader / Adapter (`evals/cadgenbench.py`)**:
   - Provides an on-demand adapter for `huggingface/cadgenbench` (Apache-2.0) that can load CADGenBench fixtures from a local checkout/cache directory or fetch via Hugging Face HTTP API when explicitly requested (`download=True`), normalizing both Drawing-to-3D and STEP-Edit items into `EvalCaseSpec` objects with geometric verification against the benchmark's ground-truth `.step` (volume tolerance, bounding box tolerance, face-type distribution, and surface Hausdorff/centroid checks).
   - Strictly **offline-safe**: default `cad eval` runs use self-contained Lathe-native fixtures in `evals/cases/` and make zero network requests unless `--cadgenbench-dir` or `--cadgenbench-fetch` is explicitly passed.
4. **Multi-Backend Eval Runner (`evals/backends.py`, `evals/runner.py`, `evals/schema.py`, `cad/cli.py`)**:
   - Support `--backend {lathe,astra,neon,oracle}` in `cad eval --mode agent`:
     - `lathe`: built-in `cad/agent/loop.py` `AgentLoop` (passes `reference_images` when available).
     - `astra`: invokes `codex exec` in the isolated temporary case workspace with a standardized prompt referencing `prompt.md`, any `drawing.png`/`drawing.svg`, `fixture.step`, and `starter_model.py`, instructing it to produce and verify `model.py` via `cad build`.
     - `neon`: invokes `agy -p` in the same isolated temporary case workspace with the identical standardized prompt contract.
     - `oracle`: golden oracle (`--oracle` remains an alias for `--backend oracle`).
   - Extend `EvalCaseSpec` with `category: str = "general"`, `reference_images: list[str] = []`, `reference_svg: str | None = None`.
   - Extend `AgentScorecard` with `backend: str = "lathe"` and `category_breakdown: dict[str, dict[str, Any]]` (per-category `total`, `passed`, `pass_rate`, `p50_ms`, `p95_ms`).
   - Add `--suite {default,realworld,stress,all}`, `--category <csv>`, and `--backend {lathe,astra,neon,oracle}` to `cad eval`.

## Files to Create / Modify

- `evals/cases/_drawing_fixtures.py` (create — deterministic annotated orthographic PNG/SVG drawing generator & verifier)
- `evals/cases/t5_draw_stepped_bracket/{case.yaml,prompt.md,golden_model.py,checks.py,rubric.yaml,drawing.svg,drawing.png}` (create)
- `evals/cases/t5_draw_bearing_pillow/{case.yaml,prompt.md,golden_model.py,checks.py,rubric.yaml,drawing.svg,drawing.png}` (create)
- `evals/cases/t5_draw_manifold_block/{case.yaml,prompt.md,golden_model.py,checks.py,rubric.yaml,drawing.svg,drawing.png}` (create)
- `evals/cases/t5_draw_revolved_spindle/{case.yaml,prompt.md,golden_model.py,checks.py,rubric.yaml,drawing.svg,drawing.png}` (create)
- `evals/cases/t5_step_edit_housing_bosses/{case.yaml,prompt.md,fixture.py,starter_model.py,golden_model.py,checks.py,rubric.yaml}` (create)
- `evals/cases/t5_step_edit_flange_upgrade/{case.yaml,prompt.md,fixture.py,starter_model.py,golden_model.py,checks.py,rubric.yaml}` (create)
- `evals/cases/t5_step_edit_bracket_lightening/{case.yaml,prompt.md,fixture.py,starter_model.py,golden_model.py,checks.py,rubric.yaml}` (create)
- `evals/cases/t5_step_edit_manifold_ports/{case.yaml,prompt.md,fixture.py,starter_model.py,golden_model.py,checks.py,rubric.yaml}` (create)
- `evals/cadgenbench.py` (create — Apache-2.0 `huggingface/cadgenbench` loader/adapter and STEP-reference geometric grader)
- `evals/backends.py` (create — `AgentBackend` protocol + `LatheAgentBackend`, `AstraCodexBackend`, `NeonAgyBackend`, `OracleBackend`)
- `evals/schema.py` (modify — add `category`, `reference_images`, `reference_svg` on `EvalCaseSpec`; add `category` on `CaseEvalResult`; add `backend` and `category_breakdown` on `AgentScorecard`)
- `evals/runner.py` (modify — support `categories` filter in `discover_cases()`, dispatch `backend` in `run_agent_eval()`, compute `category_breakdown`, render category table in `format_scorecard_markdown()`)
- `cad/cli.py` (modify — extend `p_eval` & `_cmd_eval` with `--backend`, `--suite realworld|all`, `--category`, `--cadgenbench-dir`, `--timeout-per-case`)
- `tests/test_real_world_evals.py` (create)
- `tests/test_cadgenbench_adapter.py` (create)

## Concrete Interfaces & APIs

### 1. `evals/schema.py` (backward-compatible additions)
```python
class EvalCaseSpec(BaseModel):
    id: str
    tier: int
    title: str
    path: Path
    category: str = "general"  # e.g. "general", "drawing_to_3d", "step_edit", "cadgenbench"
    tags: list[str] = Field(default_factory=list)
    starter_model: str | None = None
    selection_file: str | None = None
    fixture_module: str | None = None
    max_diff_lines: int | None = None
    reference_images: list[str] = Field(default_factory=list)
    reference_svg: str | None = None
```
- `CaseEvalResult` adds `category: str = "general"`.
- `AgentScorecard` adds `backend: str = "lathe"` and `category_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)`.

### 2. `evals/backends.py`
```python
AgentBackendName = Literal["lathe", "astra", "neon", "oracle"]

@dataclass(frozen=True)
class BackendRunOutput:
    ok: bool
    model_path: Path
    iterations: int = 1
    tokens: int = 0
    elapsed_ms: float = 0.0
    report: BuildReport | None = None
    error: str | None = None
    stdout_tail: str = ""

class AgentBackend(Protocol):
    name: str
    def run_case(
        self,
        *,
        case: EvalCaseSpec,
        work_dir: Path,
        brief: str,
        kernel_name: str,
        max_iterations: int,
        timeout_s: float = 600.0,
        selection: SelectionContext | None = None,
        rubric: list[dict[str, Any]] | None = None,
    ) -> BackendRunOutput: ...

def get_backend(name: AgentBackendName, *, llm_client: LLMClient | None = None) -> AgentBackend: ...
```
- `AstraCodexBackend`: checks `shutil.which("codex")`, builds command `["codex", "exec", "--full-auto", "-C", str(work_dir), prompt]` (supporting configurable `extra_args` / env `LATHE_ASTRA_CMD`), then runs `build_model(work_dir / "model.py", ...)` to produce the verified `BuildReport`.
- `NeonAgyBackend`: checks `shutil.which("agy")`, builds command `["agy", "-p", prompt]` with `cwd=work_dir` (supporting configurable `extra_args` / env `LATHE_NEON_CMD`), then runs `build_model(work_dir / "model.py", ...)`.
- Both external backends copy `reference_images`, `reference_svg`, `starter_model`, and `fixture.step` into `work_dir` and explicitly reference their local filenames in the prompt so CLI agents can read images and STEP files directly.

### 3. `evals/cadgenbench.py`
```python
CADGENBENCH_REPO = "huggingface/cadgenbench"
CADGENBENCH_LICENSE = "Apache-2.0"

def discover_cadgenbench_cases(
    root_dir: Path,
    *,
    task_types: Sequence[Literal["drawing_to_3d", "step_edit"]] | None = None,
    limit: int | None = None,
) -> list[EvalCaseSpec]: ...

def fetch_cadgenbench_fixtures(
    dest_dir: Path,
    *,
    repo_id: str = CADGENBENCH_REPO,
    limit: int | None = None,
) -> Path: ...

def grade_against_reference_step(
    produced_model_path: Path,
    reference_step_path: Path,
    report: BuildReport,
    *,
    volume_tol_pct: float = 2.0,
    bbox_tol_mm: float = 0.5,
) -> dict[str, Any]: ...
```

### 4. CLI (`cad/cli.py`)
```bash
cad eval --mode agent --suite realworld --backend oracle --output /tmp/realworld_oracle.json
cad eval --mode agent --category drawing_to_3d,step_edit --backend astra --output /tmp/astra_realworld.json
cad eval --mode agent --category drawing_to_3d --backend neon --output /tmp/neon_draw.json
```

## Concrete Test Cases Required

1. **`tests/test_real_world_evals.py`**:
   - Discover all 8 new Tier-5 cases (`4` with `category == "drawing_to_3d"`, `4` with `category == "step_edit"`) and verify every Drawing-to-3D case has non-empty `drawing.png` (valid PNG >= 600x400) and `drawing.svg` (valid SVG), and every STEP-edit case has `fixture.py` + `starter_model.py`.
   - Run `run_agent_eval(kernel="occt", case_ids=[...all 8 t5_*...], backend="oracle")` (equivalent to `use_golden_oracle=True`) → assert **8/8 pass**, `category_breakdown["drawing_to_3d"]["pass_rate"] == 1.0`, `category_breakdown["step_edit"]["pass_rate"] == 1.0`, and every gate passes.
   - Verify every `t5_step_edit_*` `checks.py` **rejects** a hardcoded model that does not actually import `fixture.step` (carrying forward F004's STEP-import provenance discipline!).
   - Verify `AstraCodexBackend` and `NeonAgyBackend` command construction, workspace staging of `drawing.png`/`fixture.step`, missing-binary clear error reporting, and end-to-end mocked subprocess execution producing a valid `AgentScorecard` JSON with `backend` and `category_breakdown`.
   - CLI test: `cad eval --mode agent --suite realworld --backend oracle --output <tmp>/scorecard.json` exits 0 and writes valid JSON containing `category_breakdown`.
2. **`tests/test_cadgenbench_adapter.py`**:
   - Create a synthetic local CADGenBench-formatted fixture directory (1 drawing-to-3D case with PNG + ground-truth STEP, 1 step-edit case with input STEP + ground-truth STEP + prompt JSON).
   - Verify `discover_cadgenbench_cases()` parses both tasks into valid `EvalCaseSpec`s with zero network calls.
   - Verify `grade_against_reference_step()` passes on an identical/within-tolerance produced model and fails with clear numeric gate deltas when volume or bbox diverges beyond tolerance.

## Acceptance Criteria & Verification Commands

```bash
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen pytest tests/test_real_world_evals.py tests/test_cadgenbench_adapter.py tests/test_eval_runner.py tests/test_cli_e2e.py -v
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen ruff check evals/ cad/cli.py tests/test_real_world_evals.py tests/test_cadgenbench_adapter.py
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen cad eval --mode agent --suite realworld --backend oracle --output /tmp/realworld_oracle.json
```

## Out of Scope

- Do NOT require live LLM API keys or Hugging Face network access in unit tests.
- Do NOT touch `reference/partbench`.
