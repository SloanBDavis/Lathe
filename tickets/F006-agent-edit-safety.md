# F006 — Guard agent edits and validate critic responses and diff insertions

**Fixes** [T009](T009-autonomous-agent-loop.md), commit `fe13ae6e1ccf5321d29f43f3e97c31f4817293a7`.

## Findings and required changes

1. In `cad/agent/loop.py`, `AgentLoop.run` only rolls back on normal budget exhaustion. Raising `RuntimeError` from `build_and_verify` left `def broken(` on disk. With `git_guard=True`, restore the snapshot on every unsuccessful exit after a write starts, including exceptions from verification, critique or a later edit request. Propagate the exception after cleanup. Keep successful edits and respect guard opt-out. Preserve line endings in `GitGuard.snapshot` and `rollback` and remove newly created models on rollback.
2. In the same file, `_invoke_suggested_custom_view` forwards the VLM's `output_path` directly to `CadToolset.render_custom_view`, which joins it to the workspace without containment checks. Restrict suggested destinations to PNGs resolving inside the workspace's `.cad-cache/`. Reject absolute paths, traversal, symlink escapes and model collisions before rendering. Preserve safe names such as `.cad-cache/critic_closeup.png`. Leave `cad/agent/tools.py` and `cad/agent/mcp_server.py` unchanged.
3. In `cad/agent/llm.py`, `OpenAICompatibleClient.critique_contact_sheet` returned `passed=True` for `{"passed":"false","defects":["missing hole"]}`. Accept only JSON boolean true as approval. Return a failed `VisualCritique` with a diagnostic for a missing or non-boolean verdict.
4. In `cad/agent/llm.py`, `apply_unified_diff(original: str, patch: str) -> str` inserts `@@ -1,0 +2 @@\n+x\n` before line one. For zero-length old ranges use the old start as the insertion index. Patching `"a\nb\n"` must yield `"a\nx\nb\n"`. Retain existing context checks.

## Acceptance

Add offline regression tests in `tests/test_agent_loop.py` for all four cases. Cover existing CRLF and absent models, guard opt-out, unsafe view paths with a render spy, boolean and string verdicts via `httpx.MockTransport`, and insertions at start, middle and end. Run from the repository root. Both commands must exit 0.

```bash
uv run pytest tests/test_agent_loop.py -v
uv run ruff check cad/agent/llm.py cad/agent/loop.py tests/test_agent_loop.py
```
