# T014: Unified CLI Entrypoint & End-to-End Integration Suite

**Dependencies:** T006, T008, T009, T010, T013

## Scope

Wire the complete `cad` CLI entrypoint (`cad/cli.py`) uniting all subsystems—build/verify, entity inspection, measurement, custom rendering, STEP export, MCP stdio server, FastAPI+WS viewer server (serving the built `viewer/dist/` bundle), autonomous agent loop, and eval runner (`agent` & `kernel` modes)—and deliver a comprehensive end-to-end integration test suite (`tests/test_cli_e2e.py`) validating every user and agent workflow across the entire system.

## Files to Create / Modify

- `cad/cli.py` (modify: replace stub from `T001` with full `argparse`-based subcommand CLI)
- `tests/test_cli_e2e.py` (create)

## Concrete Interfaces & APIs

### `cad/cli.py` Subcommands (`uv run cad ...`)
1. `cad build <model.py> [--kernel occt|manifold|...] [--param key=val ...] [--sweep] [--no-render] [--no-cache] [--json]`
   - Runs `build_model(...)`, prints concise summary (status, stage, bodies, volume, bbox, interferences, sweep result, contact sheet path) or full `BuildReport` JSON (`--json`). Exits `0` if `report.ok`, else `1`.
2. `cad inspect <model.py> --body <name> [--kind face|edge] [--geom-type plane|cylinder|...] [--radius <float>] [--limit 50] [--kernel occt]`
   - Calls `CadToolset.inspect_entities(...)` and prints JSON result.
3. `cad measure <model.py> --body-a <name> [--body-b <name>] [--kernel occt]`
   - Calls `CadToolset.measure(...)` and prints JSON mass properties / min distance / interference.
4. `cad render <model.py> --output <out.png> [--preset iso|iso_back|front|top|right] [--section-z <float>] [--highlight body:id ...] [--kernel occt]`
   - Calls `CadToolset.render_custom_view(...)` and prints output image path.
5. `cad export-step <model.py> --output <out.step> [--kernel occt] [--no-verify]`
   - Calls `CadToolset.export_step(...)` with roundtrip verification and prints JSON summary.
6. `cad mcp [--workspace .] [--model model.py] [--kernel occt]`
   - Starts the MCP stdio server (`cad.agent.mcp_server.run_mcp_stdio`) exposing the 6 minimal tools.
7. `cad serve <model.py> [--host 127.0.0.1] [--port 8765] [--kernel occt] [--static-dir viewer/dist]`
   - Starts `cad.server.app.run_server(...)` wired with `AgentLoop` (when LLM credentials configured) and static `viewer/dist/` frontend assets.
8. `cad agent <model.py> --prompt "<text>" [--kernel occt] [--max-iterations 5] [--no-sweep] [--no-git-guard]`
   - Runs `AgentLoop` with `OpenAICompatibleClient` (using env vars) against `<model.py>`.
9. `cad eval [--mode agent|kernel] [--kernel occt] [--kernels occt,manifold] [--tier 1,2,3,4] [--cases id1,id2] [--oracle] [--output scorecard.json] [--baseline prev.json]`
   - Runs `evals.runner.run_kernel_eval(...)` or `evals.runner.run_agent_eval(...)`, prints Markdown scorecard table, writes JSON scorecard if `--output` is set, and prints regression diff if `--baseline` is provided.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_cli_e2e.py -v
uv run cad --help
uv run cad build evals/cases/t1_pipe_flange/golden_model.py --kernel occt --sweep --json > /tmp/flange_occt.json
uv run cad build evals/cases/t1_pipe_flange/golden_model.py --kernel manifold --json > /tmp/flange_manifold.json
uv run cad export-step evals/cases/t1_pipe_flange/golden_model.py --output /tmp/flange_e2e.step
uv run cad eval --mode kernel --kernels occt,manifold --cases t1_l_bracket,t1_pipe_flange --output /tmp/kernel_scorecard.json
uv run pytest tests/ -v
pnpm --dir viewer build
uv run ruff check cad/ evals/ tests/
```

`tests/test_cli_e2e.py` MUST verify end-to-end:
1. CLI `cad build` runs on both `--kernel occt` and `--kernel manifold` against the exact same unmodified `model.py` script and outputs valid JSON reports + existing PNG contact sheets.
2. CLI `cad inspect`, `cad measure`, `cad render`, and `cad export-step` succeed with exit code 0 and verifiable outputs.
3. CLI `cad mcp` starts cleanly and responds to an MCP JSON-RPC `initialize` + `tools/list` request over stdio returning the exact 6 tool names.
4. Full human-in-the-loop server integration: `create_app(..., static_dir=Path("viewer/dist"))` serves `index.html` at `/`, serves `.glb` & `pick_map.json`, accepts `POST /api/selection` simulating a browser face click, and `CadToolset.get_human_selection()` returns the exact `SelectionContext` with `model.py:line` provenance.
5. CLI `cad eval --mode kernel --kernels occt,manifold --cases t1_l_bracket,t1_pipe_flange` and `cad eval --mode agent --oracle --cases t1_l_bracket` exit 0 and emit valid JSON scorecards.

## Out of Scope

- Do NOT modify `ARCHITECTURE.md` or `reference/`.
- Do NOT introduce new CAD features outside the architecture specified in `ARCHITECTURE.md`.
