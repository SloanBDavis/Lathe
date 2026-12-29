# F009 — Reject custom view outputs hard-linked to the model

**Fixes** [F006](F006-agent-edit-safety.md), commit `cbb98f7c1dd7816fd3ae9b49ec4897139af45d44`.

## Finding

With `.cad-cache/critic_closeup.png` hard-linked to `model.py`, the paths
resolve to different names but share one file. A render spy confirmed that
`_invoke_suggested_custom_view` forwards this destination. Saving the PNG
in place can overwrite the verified model, which a successful run keeps.

## Required changes

- In `cad/agent/loop.py`, update `_validate_custom_view_output_path(workspace: Path, tool_path: str, output_path: Any, iteration: int) -> str`. Keep existing checks and reject existing destinations that share file identity with the model using `Path.samefile()` or equivalent. Raise `ValueError` before calling `CadToolset.render_custom_view`. Allow safe new PNGs and independent existing PNGs. Leave `cad/agent/tools.py` and `cad/agent/mcp_server.py` unchanged.
- In `tests/test_agent_loop.py`, extend the render spy test. Create the cache PNG with `dest.hardlink_to(model_file)`, assert `dest.samefile(model_file)`, and verify that `_invoke_suggested_custom_view` raises `ValueError` with zero render calls and unchanged model bytes. Unlink the alias and verify the same name works for an independent PNG.

## Acceptance

Run from the repository root. Both commands must exit 0.

```bash
uv run pytest tests/test_agent_loop.py -v
uv run ruff check cad/agent/llm.py cad/agent/loop.py tests/test_agent_loop.py
```
