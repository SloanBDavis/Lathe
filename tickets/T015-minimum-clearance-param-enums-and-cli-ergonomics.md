# T015: Minimum Clearance Verification, `Param` Enum Choices & CLI/Toolset Ergonomics

**Dependencies:** F015 (Audit Wave 2 — parallel with T018)

## Scope

Close the verification and CLI/parameter workflow gaps surfaced in `LATHE_GAPS.md` (#4, #5, #6, #7, #10):
1. **Assembly-wide Minimum Clearance Verification (`expect_min_clearance`)**: distinguish 0.0 mm touching contact from positive running clearance (e.g., `>= 0.1 mm`) and from collisions, with flexible pair exclusions (explicit pairs, prefix patterns, and joint-adjacent pairs) and structured reporting in `BuildReport`.
2. **`Param` Enum Choices (`choices=[...]`)**: declarative string/discrete choices validated on override, emitted as JSON Schema `"enum"`, rendered as a `<select>` dropdown in `viewer/src/components/ParamPanel.tsx`, and automatically included in `Params.sweep_samples()` so every named pose/configuration is verified in `--sweep`.
3. **CLI & Toolset Ergonomics (`--timeout`, `--param`, summary output)**:
   - Add `--timeout <seconds>` CLI flag across `build`, `inspect`, `measure`, `render`, `export-step`, wired through `CadToolset` and `BuildOptions`.
   - Add repeatable `--param KEY=VAL` support to `cad render`, `cad measure`, `cad inspect`, and `cad export-step` (matching `cad build`), wired through `CadToolset` and `sandbox.py`.
   - Surface custom assertion values and clearance violations cleanly in `_format_build_summary()`.

## Files to Create / Modify

- `cad/dsl/params.py` (modify)
- `cad/dsl/context.py` (modify)
- `cad/dsl/__init__.py` (modify)
- `cad/runtime/models.py` (modify)
- `cad/runtime/sandbox.py` (modify)
- `cad/agent/tools.py` (modify)
- `cad/cli.py` (modify)
- `viewer/src/types.ts` (modify)
- `viewer/src/components/ParamPanel.tsx` (modify)
- `tests/test_dsl_params_clearance.py` (create)
- `tests/test_cli_e2e.py` (modify)

## Concrete Interfaces & APIs

### 1. `cad/dsl/params.py`
- Extend `Param`:
  ```python
  @dataclass(frozen=True)
  class Param:
      default: float | int | bool | str
      min: float | None = None
      max: float | None = None
      step: float | None = None
      unit: str = "mm"
      description: str = ""
      choices: tuple[str, ...] | Sequence[str] | None = None
  ```
  - Normalize `choices` to `tuple(choices)` in `__post_init__` (using `object.__setattr__` on the frozen dataclass).
  - Validate that when `choices` is provided:
    - `choices` is non-empty, all elements share `type(self.default)` (typically `str`, also allow discrete `int`/`float` choices if desired, rejecting `bool` mismatch), and `self.default in self.choices`.
    - `min`/`max`/`step` are not combined with `str` choices.
  - In `Param.validate(name, value)`: if `self.choices is not None and value not in self.choices`, raise `ValueError(f"{name} must be one of {list(self.choices)}, got {value!r}")`.
  - In `Param.schema()`: if `self.choices is not None`, include `"enum": list(self.choices)`.
- Update `Params.sweep_samples(cls, max_samples: int = 16) -> list[tuple[str, dict[str, Any]]]`:
  - Include every non-default value of every `choices` param as `(f"{key}_{choice}", defaults | {key: choice})` BEFORE numeric single perturbations (or interleaved cleanly up to `max_samples`) so named poses are NEVER dropped by the sample cap!
  - Preserve deterministic ordering and deduplication against `defaults`.

### 2. `cad/dsl/context.py` & `cad/dsl/__init__.py`
- Add `expect_min_clearance`:
  ```python
  def expect_min_clearance(
      assembly: Assembly,
      min_clearance: float,
      *,
      exclude_pairs: Sequence[tuple[str, str]] = (),
      exclude_adjacent: bool = False,
      exclude_prefixes: Sequence[tuple[str, str]] = (),
      tol: float = 1e-6,
      name: str = "",
  ) -> list[Interference]:
  ```
  - Validate `min_clearance > 0` (raises `ValueError` if `<= 0`; for zero-overlap only, use `expect_no_interference`).
  - Normalize `excluded = {tuple(sorted((a, b))) for a, b in exclude_pairs}`.
  - If `exclude_adjacent` and `hasattr(assembly, "adjacent_pairs")`: union with `{tuple(sorted(p)) for p in assembly.adjacent_pairs()}`.
  - Call `assembly.check_interferences(clearance_tol=min_clearance)` (which uses the `BuildContext` cache from `F015`).
  - Filter out any pair `(i.part_a, i.part_b)` matching `excluded` or matching any `(pref_a, pref_b)` in `exclude_prefixes` (in either order: `(a.startswith(pa) and b.startswith(pb)) or (a.startswith(pb) and b.startswith(pa))`).
  - Violations are remaining pairs where `i.overlap_volume > tol or i.min_distance < min_clearance - tol`.
  - Distinguish in diagnostic message:
    - Collision (`overlap_volume > tol`): `f"{a}/{b}: COLLISION overlap={overlap:g} mm³"`
    - Touching (`min_distance <= tol`): `f"{a}/{b}: TOUCHING gap=0 mm (< {min_clearance:g} mm)"`
    - Tight clearance (`tol < min_distance < min_clearance - tol`): `f"{a}/{b}: gap={min_distance:.4f} mm (< {min_clearance:g} mm)"`
  - Record an `ExpectationRecord` via `expect_custom(name or f"min_clearance_{min_clearance:g}mm", not violations, message, actual=min_observed_or_count, expected=min_clearance)` and return `violations`.
- Export `expect_min_clearance` from `cad/dsl/__init__.py`.

### 3. `cad/runtime/models.py` & `cad/runtime/sandbox.py`
- Add optional `ClearanceViolationReport` (or reuse `InterferenceReport`) field `clearances: list[InterferenceReport] = Field(default_factory=list)` on `BuildReport` (default empty list, 100% backward compatible with existing `BuildReport` JSON).
- Ensure `sandbox.py` functions (`export_model_step`, `inspect_model_entities`, `measure_model`, `render_model_custom_view`) respect `options.params_override` and `options.timeout_s` cleanly (already pass `options` to `_invoke`, verify `params_override` is forwarded in `_query`).

### 4. `cad/agent/tools.py`
- Update `CadToolset` methods (`build_and_verify`, `inspect_entities`, `measure`, `render_custom_view`, `export_step`) to accept optional `params_override: dict[str, Any] | None = None` and `timeout_s: float | None = None` kwargs (default `None` preserves existing callers & MCP schemas cleanly, while allowing per-call overrides without clobbering `self._latest` unexpectedly when omitted).

### 5. `cad/cli.py`
- Add `--timeout` (`type=float`, `default=None`, help `"Build/query subprocess timeout in seconds (default: 30)."`) to:
  - `cad build`, `cad inspect`, `cad measure`, `cad render`, `cad export-step`
  - Validate `timeout > 0` when provided.
- Add repeatable `--param KEY=VAL` (`action="append", default=[]`) to:
  - `cad inspect`, `cad measure`, `cad render`, `cad export-step` (matching `cad build`).
- Update `_format_build_summary(report)`:
  - Always print failing assertions as before.
  - Also print passing assertions that carry a numeric/non-trivial `actual` value (e.g., `  - PASS index_gap: actual=0.45 (pad separation mm)`), capped cleanly so small summaries stay readable while custom measurements are visible without `--json`!

### 6. `viewer/src/types.ts` & `viewer/src/components/ParamPanel.tsx`
- Add optional `enum?: Array<string | number>` to `ParamProperty` in `viewer/src/types.ts`.
- In `ParamPanel.tsx` `Field`: when `property.enum && property.enum.length > 0`, render a `<select id={name} value={current} onChange={(e) => change(e.target.value)}>` listing all enum options instead of a free-text `<input type="text">`.

### 7. Tests
- `tests/test_dsl_params_clearance.py`:
  - `Param(default="neutral", choices=["neutral", "fist", "pinch"])` validates valid/invalid overrides, emits `"enum"` in `to_json_schema()`, and includes all choices in `sweep_samples()`.
  - `expect_min_clearance` distinguishes:
    - two boxes with `0.5 mm` gap pass `min_clearance=0.25`
    - two touching boxes (`0.0 mm` gap) FAIL `min_clearance=0.1` with `"TOUCHING"` in message
    - two overlapping boxes FAIL `min_clearance=0.1` with `"COLLISION"` in message
    - `exclude_pairs=[("a", "b")]` and `exclude_prefixes=[("drum_", "axle_")]` cleanly exclude expected contacts while still catching other violations.
- `tests/test_cli_e2e.py`:
  - Test `cad measure --param width=25` measures the parameterized geometry (not default!).
  - Test `cad render --param width=25 --output ...` renders the parameterized geometry.
  - Test `cad inspect --param ...` and `cad export-step --param ...`.
  - Test `cad build --timeout 0.1` fails cleanly with `TIMEOUT` on a slow script, and `--timeout 60` succeeds.
  - Test `_format_build_summary()` displays passing custom measurement values.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_dsl_params_clearance.py tests/test_cli_e2e.py tests/test_agent_tools_mcp.py -v
uv run ruff check cad/dsl/params.py cad/dsl/context.py cad/dsl/__init__.py cad/runtime/models.py cad/runtime/sandbox.py cad/agent/tools.py cad/cli.py tests/test_dsl_params_clearance.py tests/test_cli_e2e.py
```
(If `viewer/` has `pnpm`/`npm` test/typecheck configured, also verify `cd viewer && npm run build` or `tsc --noEmit` exits 0.)

## Out of Scope

- Do NOT modify `cad/dsl/sketch.py`, `cad/dsl/part.py`, `cad/dsl/assembly.py`, `cad/dsl/kinematics.py`, `cad/runtime/_worker.py`, `cad/runtime/renderer.py`, or `cad/kernel/*`.
