# F010 — Reject hard-linked STEP targets and shadowed parameter defaults

Fixes [F007](F007-server-edit-and-export-safety.md), commit `193f31fbe0b266a0f0ff515be71608fadcefbf7b`.

## Findings and required changes

1. With `model.step` hard-linked to `model.py`, `POST /api/export-step` returned 200 and replaced the Python source with STEP data. In `cad/server/app.py`, make `ServerState._resolve_export_path(self, output_path: str | None) -> Path` reject existing destinations with multiple hard links, including aliases of outside files. Reject non-regular files and convert file inspection errors to `ValueError` before calling `CadToolset.export_step`. Preserve new and independent regular STEP destinations.
2. In `BOX_MODEL`, insert `    (width := Param(12.0))` immediately after the width declaration. Previewing width 15 gives volume 1500. Commit returns 200, rewrites the shadowed default, clears dirty state and restores volume 1200. In `cad/server/app.py`, update `_collect_scope_bindings` to account for `ast.NamedExpr` bindings in the relevant scope, including rebinding of module-level `PARAMS` or its aliases. Keep nested function locals separate. Make `commit_params_to_source(source, overrides) -> str` raise `ValueError` on ambiguity before writing.

## Acceptance

Add offline TestClient regressions with OCCT in `tests/test_server.py`.

- Use `Path.hardlink_to` and verify identity with `samefile`. Test both default and explicit STEP output names linked to the model and an explicit target linked to an outside sentinel. Require HTTP 400 and unchanged bytes. Unlink the aliases and verify an independent export round-trips.
- Reproduce the width reassignment above. Require HTTP 400 from `POST /api/params/commit`, unchanged source, retained width override and `dirty_params == True`. Add a helper test for module-level `(PARAMS := Other)` after a direct declaration.

Run both commands from the repository root. Both must exit 0.

```bash
uv run pytest tests/test_server.py -v
uv run ruff check cad/server/ tests/test_server.py
```
