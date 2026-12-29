# T009: Autonomous Agent Edit-Verify-Fix Loop (`cad/agent/loop.py`)

**Dependencies:** T008

## Scope

Implement the closed autonomous engineering loop (`edit -> Stage 0 build -> Stage 1 validity -> Stage 2 engineering & sweep checks -> Stage 3 visual critic -> diagnose/fix`) in `cad/agent/loop.py` and LLM/VLM client abstractions in `cad/agent/llm.py`. Include bounded retries (`max_iterations`), structured diagnostic feedback formatting, optional git checkpoint/rollback guard so failed edits never leave a dirty broken `model.py`, an OpenAI-compatible HTTP LLM/VLM client (using `httpx`), and a deterministic scripted/mock client for offline automated tests and eval dry-runs.

## Files to Create / Modify

- `cad/agent/llm.py` (create: `LLMMessage`, `LLMResponse`, `LLMClient` Protocol, `VisualCritic`, `VisualCritique`, `OpenAICompatibleClient`, `ScriptedLLMClient`, `HeuristicVisualCritic`)
- `cad/agent/loop.py` (create: `AgentLoopConfig`, `IterationRecord`, `AgentRunResult`, `GitGuard`, `AgentLoop`)
- `tests/test_agent_loop.py` (create)

## Concrete Interfaces & APIs

### `cad/agent/llm.py`
- `@dataclass class LLMResponse`:
  - `content: str`, `code_update: str | None = None`, `prompt_tokens: int = 0`, `completion_tokens: int = 0`, `model: str = ""`
- `@dataclass class VisualCritique`:
  - `passed: bool`, `summary: str`, `defects: list[str]`, `suggested_custom_view: dict[str, Any] | None = None`
- `class LLMClient(Protocol)`:
  - `def generate_model_edit(self, *, system_prompt: str, messages: list[dict[str, Any]]) -> LLMResponse: ...`
  - `def critique_contact_sheet(self, *, brief: str, image_path: Path, report_summary: dict[str, Any], rubric: list[dict[str, Any]] | None = None) -> VisualCritique: ...`
- `class OpenAICompatibleClient`:
  - Reads `CAD_LLM_API_KEY` / `OPENAI_API_KEY`, `CAD_LLM_BASE_URL` (default `https://api.openai.com/v1`), `CAD_LLM_MODEL` (default `gpt-4.1`), `CAD_VLM_MODEL` (optional override).
  - Extracts Python code blocks (````python ... ````) or unified diff patches cleanly from responses.
  - Sends base64-encoded PNG contact sheets to multimodal chat completions for `critique_contact_sheet`.
- `class ScriptedLLMClient`:
  - Accepts a sequence of pre-scripted Python source revisions (and optional `VisualCritique` responses) for deterministic unit testing and offline eval verification.
- `class HeuristicVisualCritic`:
  - Deterministic offline Stage 3 verifier when no VLM API key is configured: verifies the contact sheet PNG exists, has expected dimensions, is non-blank with multi-view content across all 6 tiles, and checks basic report completeness.

### `cad/agent/loop.py`
- `@dataclass class AgentLoopConfig`:
  - `max_iterations: int = 5`
  - `run_sweep: bool = True`
  - `enable_visual_critic: bool = True`
  - `git_guard: bool = True`
  - `kernel: str = "occt"`
  - `rubric: list[dict[str, Any]] | None = None`
- `@dataclass class IterationRecord`:
  - `iteration: int`, `stage_reached: int`, `ok: bool`, `errors: list[str]`, `visual_critique: VisualCritique | None`, `prompt_tokens: int`, `completion_tokens: int`, `elapsed_ms: float`
- `@dataclass class AgentRunResult`:
  - `ok: bool`, `iterations: list[IterationRecord]`, `final_report: BuildReport | None`, `rolled_back: bool`, `total_tokens: int`, `elapsed_ms: float`, `summary: str`
- `class GitGuard(workspace: Path)`:
  - Detects whether `workspace` is inside a git repo.
  - `snapshot(file_path: Path) -> str | None`: stores original file contents in memory (and checks git status).
  - `rollback(file_path: Path, original_content: str | None) -> None`: restores `file_path` if the loop fails to converge within budget.
  - `diff_stats(original: str, updated: str) -> dict[str, int]`: computes added/removed line counts using `difflib.unified_diff` (used for revision locality reporting).
- `class AgentLoop(toolset: CadToolset, llm: LLMClient, config: AgentLoopConfig | None = None)`:
  - Implements `PromptRunner` protocol (`run_edit(model_path, prompt, selection=None, kernel="occt") -> dict[str, Any]`) AND `run(model_path: Path, brief: str, selection: SelectionContext | None = None) -> AgentRunResult`.
  - Loop behavior per iteration `1..max_iterations`:
    1. Builds structured prompt containing the user brief, current `model.py` (if present), optional `SelectionContext` (from argument or `toolset.get_human_selection()`), concise `cad.dsl` API cheat sheet, and exact failure diagnostics from the previous iteration (Stage 0 traceback/`KernelError`, Stage 1 validity issues, Stage 2 numeric/interference/sweep deltas, or Stage 3 visual defects).
    2. Requests edit from `llm.generate_model_edit(...)` and writes updated `model.py`.
    3. Calls `toolset.build_and_verify(path=..., run_sweep=config.run_sweep, kernel=config.kernel)`.
    4. Short-circuits expensive stages when Stage 0, 1, or 2 fails (never runs visual critic on broken geometry!).
    5. When Stages 0–2 pass and `enable_visual_critic=True`, invokes `llm.critique_contact_sheet(...)` on `report.artifacts["contact_sheet"]`; if visual critic requests `suggested_custom_view`, calls `toolset.render_custom_view(...)`.
    6. Returns `AgentRunResult(ok=True, ...)` on first full pass; if budget exhausted, rolls back via `GitGuard` when `config.git_guard=True` and returns `AgentRunResult(ok=False, rolled_back=True, ...)`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_agent_loop.py -v
uv run ruff check cad/agent/llm.py cad/agent/loop.py tests/test_agent_loop.py
```

`tests/test_agent_loop.py` MUST verify:
1. Self-healing multi-iteration convergence with `ScriptedLLMClient`:
   - Iteration 1 writes broken Python / bad selector (fails Stage 0) -> loop feeds exact error back and does NOT call visual critic.
   - Iteration 2 writes valid geometry that fails a Stage 2 `expect_volume` assertion -> loop feeds exact numeric delta back.
   - Iteration 3 writes valid geometry passing Stages 0–2 -> visual critic runs on real rendered `contact_sheet.png` and approves -> returns `AgentRunResult(ok=True)` with `len(iterations) == 3`.
2. Visual critic rejection on iteration 1 triggers a fix on iteration 2 (including optional `render_custom_view` call).
3. Exhausting `max_iterations` on persistently broken edits restores the original `model.py` via `GitGuard` (`rolled_back=True`).
4. `SelectionContext` provenance is injected into the prompt sent to `LLMClient`.

## Out of Scope

- Do NOT modify `cad/agent/tools.py` or `cad/agent/mcp_server.py`.
- Do NOT implement the FastAPI server (`T010`), eval harness (`T013`), or CLI (`T014`).
