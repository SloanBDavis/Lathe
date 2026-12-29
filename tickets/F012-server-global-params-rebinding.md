# F012 — Reject global PARAMS rebinding in nested scopes

Fixes [F010](F010-server-export-and-parameter-collisions.md), commit `771eb330f0b43a6346cce8d00d037083eae8b26f`.

## Reproduction

Insert this before `def build(p)` in `tests/test_server.py`'s `BOX_MODEL`.

```python
class Other(Params):
    width = Param(12.0)
    depth = Param(20.0)
    height = Param(5)

def activate():
    global PARAMS
    (PARAMS := Other)

activate()
```

With OCCT, previewing width 15 gives volume 1500. `POST /api/params/commit` returns 200, rewrites the inactive class, clears dirty state and restores volume 1200. The assignment expression binds the module name because of the explicit global declaration.

## Required changes

In `cad/server/app.py`, extend the module binding check used by `_resolve_params_class(tree)` and `_collect_scope_bindings` to flag `ast.NamedExpr` assignments to explicitly global `PARAMS` or a followed alias in nested function, async function or class bodies. Match the global declaration and assignment in the same binding scope. Preserve ordinary nested locals, including lambda locals. Have `commit_params_to_source(source, overrides) -> str` raise `ValueError` for ambiguous bindings before writing.

## Acceptance

In `tests/test_server.py`, add an offline OCCT TestClient regression using the reproduction above. Preview width 15 via `POST /api/params`, then require HTTP 400 on commit, unchanged source bytes, retained width override, dirty state and volume 1500. Add helper coverage for an explicitly global alias rebound in a class body and a successful local-only case.

Run both commands from the repository root and require exit 0.

```bash
uv run pytest tests/test_server.py -v
uv run ruff check cad/server/ tests/test_server.py
```
