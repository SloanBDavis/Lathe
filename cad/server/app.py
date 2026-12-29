"""Local FastAPI + WebSocket server backing the Three.js CAD viewer."""

from __future__ import annotations

import ast
import asyncio
import logging
import math
import os
import stat
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cad.agent.tools import CadToolset, PromptRunner, SelectionStore
from cad.runtime.models import BuildReport, SelectionContext

from .watcher import ModelWatcher

logger = logging.getLogger(__name__)

_ARTIFACT_FILES: dict[str, str] = {
    "glb": "model.glb",
    "pick_map": "pick_map.json",
    "contact_sheet": "views/contact_sheet.png",
}


def _is_param_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Name):
        return node.func.id == "Param"
    if isinstance(node.func, ast.Attribute):
        return node.func.attr == "Param"
    return False


def _coerce_param_value(existing_node: ast.AST, value: Any) -> Any:
    try:
        existing = ast.literal_eval(existing_node)
    except (ValueError, SyntaxError):
        existing = None
    if type(existing) is float and type(value) is int:
        value = float(value)
    elif type(existing) is int and type(value) is float and value.is_integer():
        value = int(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Parameter override must be a finite number")
    return value


def _has_llm_configuration() -> bool:
    if (
        os.environ.get("CAD_LLM_API_KEY", "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    ):
        return True
    base_url = os.environ.get("CAD_LLM_BASE_URL", "").strip()
    return bool(base_url) and "api.openai.com" not in base_url


def _extract_target_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.update(_extract_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.update(_extract_target_names(target.value))
    return names


def _extract_pattern_names(pattern: ast.pattern) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(pattern):
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name is not None:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            names.add(node.rest)
    return names


def _expr_has_named_binding(node: ast.AST | None, target_name: str) -> bool:
    """Return True if an expression binds target_name via NamedExpr in the current scope."""
    if node is None:
        return False
    if isinstance(node, ast.NamedExpr):
        if node.target.id == target_name:
            return True
        return _expr_has_named_binding(node.value, target_name)
    if isinstance(node, ast.Lambda):
        # Lambda defaults evaluate in the enclosing scope; its body is a nested scope.
        return any(
            _expr_has_named_binding(default, target_name)
            for default in (*node.args.defaults, *node.args.kw_defaults)
        )
    return any(
        _expr_has_named_binding(child, target_name)
        for child in ast.iter_child_nodes(node)
    )


def _stmt_expr_nodes(stmt: ast.stmt) -> list[ast.AST]:
    """Return expression subtrees evaluated in the statement's own scope."""
    if isinstance(stmt, ast.ClassDef):
        return [
            *stmt.decorator_list,
            *stmt.bases,
            *(kw.value for kw in stmt.keywords),
        ]
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        nodes: list[ast.AST] = [*stmt.decorator_list, stmt.args]
        if stmt.returns is not None:
            nodes.append(stmt.returns)
        return nodes
    if isinstance(stmt, ast.Assign):
        return [*stmt.targets, stmt.value]
    if isinstance(stmt, ast.AnnAssign):
        nodes = [stmt.target, stmt.annotation]
        if stmt.value is not None:
            nodes.append(stmt.value)
        return nodes
    if isinstance(stmt, ast.AugAssign):
        return [stmt.target, stmt.value]
    if isinstance(stmt, ast.Delete):
        return list(stmt.targets)
    if isinstance(stmt, ast.Expr):
        return [stmt.value]
    if isinstance(stmt, ast.Return):
        return [stmt.value] if stmt.value is not None else []
    if isinstance(stmt, ast.Raise):
        return [n for n in (stmt.exc, stmt.cause) if n is not None]
    if isinstance(stmt, ast.Assert):
        return [n for n in (stmt.test, stmt.msg) if n is not None]
    if isinstance(stmt, (ast.If, ast.While)):
        return [stmt.test]
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return [stmt.target, stmt.iter]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        nodes = []
        for item in stmt.items:
            nodes.append(item.context_expr)
            if item.optional_vars is not None:
                nodes.append(item.optional_vars)
        return nodes
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        return [h.type for h in stmt.handlers if h.type is not None]
    if isinstance(stmt, ast.Match):
        nodes = [stmt.subject]
        for case in stmt.cases:
            if case.guard is not None:
                nodes.append(case.guard)
        return nodes
    return []


def _iter_same_scope_child_blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """Return nested statement blocks that share the enclosing lexical scope."""
    if isinstance(stmt, (ast.If, ast.While, ast.For, ast.AsyncFor)):
        return [stmt.body, stmt.orelse]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [stmt.body]
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        return [
            stmt.body,
            *(handler.body for handler in stmt.handlers),
            stmt.orelse,
            stmt.finalbody,
        ]
    if isinstance(stmt, ast.Match):
        return [case.body for case in stmt.cases]
    return []


def _scope_declares_global(stmts: list[ast.stmt], target_name: str) -> bool:
    """Return True if target_name is explicitly declared global in this lexical scope."""
    for stmt in stmts:
        if isinstance(stmt, ast.Global) and target_name in stmt.names:
            return True
        for block in _iter_same_scope_child_blocks(stmt):
            if _scope_declares_global(block, target_name):
                return True
    return False


def _collect_nested_global_bindings(
    stmts: list[ast.stmt],
    target_name: str,
) -> list[tuple[ast.stmt, bool]]:
    """Collect bindings to target_name in nested scopes that declare it global."""
    found: list[tuple[ast.stmt, bool]] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if _scope_declares_global(stmt.body, target_name):
                found.extend(
                    _collect_scope_bindings(
                        stmt.body,
                        target_name,
                        is_direct=False,
                    )
                )
            found.extend(_collect_nested_global_bindings(stmt.body, target_name))
        else:
            for block in _iter_same_scope_child_blocks(stmt):
                found.extend(_collect_nested_global_bindings(block, target_name))
    return found


def _collect_scope_bindings(
    stmts: list[ast.stmt],
    target_name: str,
    *,
    is_direct: bool = True,
    include_nested_globals: bool = False,
) -> list[tuple[ast.stmt, bool]]:
    """Collect statements binding or deleting target_name in one lexical scope.

    When ``include_nested_globals`` is True, also collect bindings to
    ``target_name`` inside nested function, async function, or class bodies
    where ``target_name`` is explicitly declared ``global`` in that same scope.
    """
    found: list[tuple[ast.stmt, bool]] = []
    for stmt in stmts:
        if any(
            _expr_has_named_binding(expr, target_name)
            for expr in _stmt_expr_nodes(stmt)
        ):
            found.append((stmt, False))
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name == target_name:
                found.append((stmt, is_direct))
        elif isinstance(stmt, ast.TypeAlias):
            if isinstance(stmt.name, ast.Name) and stmt.name.id == target_name:
                found.append((stmt, is_direct))
        elif isinstance(stmt, ast.Assign):
            if any(target_name in _extract_target_names(t) for t in stmt.targets):
                found.append((stmt, is_direct))
        elif isinstance(stmt, ast.AnnAssign):
            if (
                isinstance(stmt.target, ast.Name)
                and stmt.target.id == target_name
                and stmt.value is not None
            ):
                found.append((stmt, is_direct))
        elif isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == target_name:
                found.append((stmt, is_direct))
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if bound == target_name:
                    found.append((stmt, is_direct))
                    break
        elif isinstance(stmt, ast.Delete):
            if any(target_name in _extract_target_names(t) for t in stmt.targets):
                found.append((stmt, is_direct))
        elif isinstance(stmt, (ast.If, ast.While)):
            found.extend(
                _collect_scope_bindings(stmt.body, target_name, is_direct=False)
            )
            found.extend(
                _collect_scope_bindings(stmt.orelse, target_name, is_direct=False)
            )
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            if target_name in _extract_target_names(stmt.target):
                found.append((stmt, False))
            found.extend(
                _collect_scope_bindings(stmt.body, target_name, is_direct=False)
            )
            found.extend(
                _collect_scope_bindings(stmt.orelse, target_name, is_direct=False)
            )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if (
                    item.optional_vars is not None
                    and target_name in _extract_target_names(item.optional_vars)
                ):
                    found.append((stmt, False))
                    break
            found.extend(
                _collect_scope_bindings(stmt.body, target_name, is_direct=False)
            )
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            found.extend(
                _collect_scope_bindings(stmt.body, target_name, is_direct=False)
            )
            for handler in stmt.handlers:
                if handler.name == target_name:
                    found.append((stmt, False))
                found.extend(
                    _collect_scope_bindings(
                        handler.body, target_name, is_direct=False
                    )
                )
            found.extend(
                _collect_scope_bindings(stmt.orelse, target_name, is_direct=False)
            )
            found.extend(
                _collect_scope_bindings(stmt.finalbody, target_name, is_direct=False)
            )
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                if target_name in _extract_pattern_names(case.pattern):
                    found.append((stmt, False))
                found.extend(
                    _collect_scope_bindings(case.body, target_name, is_direct=False)
                )
    if include_nested_globals:
        found.extend(_collect_nested_global_bindings(stmts, target_name))
    return found


def _has_attr_mutation(
    stmts: list[ast.stmt], owner_names: set[str], attr_name: str
) -> bool:
    for stmt in stmts:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
                targets = (
                    node.targets
                    if isinstance(node, (ast.Assign, ast.Delete))
                    else [node.target]
                )
                for target in targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id in owner_names
                        and target.attr == attr_name
                    ):
                        return True
    return False


def _resolve_params_class(tree: ast.Module) -> tuple[ast.ClassDef, set[str]]:
    name = "PARAMS"
    seen: set[str] = set()
    while True:
        if name in seen:
            raise ValueError(f"Cyclic PARAMS alias involving {name!r}")
        seen.add(name)
        bindings = _collect_scope_bindings(
            tree.body, name, include_nested_globals=True
        )
        if not bindings:
            raise ValueError(
                f"Could not resolve active PARAMS declaration: {name!r} not found"
            )
        if len(bindings) > 1 or not bindings[0][1]:
            raise ValueError(f"Ambiguous PARAMS definition for {name!r}")
        stmt = bindings[0][0]
        if isinstance(stmt, ast.ClassDef):
            return stmt, seen
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Name)
        ):
            name = stmt.value.id
            continue
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Name)
        ):
            name = stmt.value.id
            continue
        raise ValueError(
            f"Active PARAMS binding {name!r} is not a statically resolvable class"
        )


def _resolve_param_default_node(params_class: ast.ClassDef, name: str) -> ast.AST:
    bindings = _collect_scope_bindings(params_class.body, name)
    if not bindings:
        raise ValueError(
            f"Unresolved parameter {name!r} in active {params_class.name} class"
        )
    if len(bindings) > 1 or not bindings[0][1]:
        raise ValueError(
            f"Ambiguous declaration for parameter {name!r} in {params_class.name}"
        )
    stmt = bindings[0][0]
    value_node: ast.AST | None = None
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == name
    ) or (
        isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id == name
        and stmt.value is not None
    ):
        value_node = stmt.value
    else:
        raise ValueError(
            f"Ambiguous or unsupported declaration for parameter {name!r} "
            f"in {params_class.name}"
        )

    if not _is_param_call(value_node):
        raise ValueError(
            f"Parameter {name!r} in {params_class.name} is not declared with Param(...)"
        )

    assert isinstance(value_node, ast.Call)
    default_kws = [kw.value for kw in value_node.keywords if kw.arg == "default"]
    has_pos = bool(value_node.args)
    if len(default_kws) > 1 or (default_kws and has_pos):
        raise ValueError(
            f"Ambiguous default argument for parameter {name!r} in {params_class.name}"
        )

    if default_kws:
        target_node = default_kws[0]
    elif has_pos:
        if isinstance(value_node.args[0], ast.Starred):
            raise ValueError(
                f"Cannot rewrite starred default argument for parameter {name!r}"
            )
        target_node = value_node.args[0]
    else:
        raise ValueError(
            f"Parameter {name!r} in {params_class.name} has no explicit default argument"
        )

    if target_node.end_lineno is None or target_node.end_col_offset is None:
        raise ValueError(f"Could not determine source span for parameter {name!r}")
    return target_node


def commit_params_to_source(source: str, overrides: Mapping[str, Any]) -> str:
    """Update Param(...) default values in active PARAMS declarations using AST spans."""
    if not overrides:
        return source

    tree = ast.parse(source)
    params_class, owner_names = _resolve_params_class(tree)

    lines = source.splitlines(keepends=True)
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line)

    def to_char_offset(lineno: int, byte_col: int) -> int:
        char_col = len(lines[lineno - 1].encode("utf-8")[:byte_col].decode("utf-8"))
        return line_starts[lineno - 1] + char_col

    edits: list[tuple[int, int, str]] = []
    for name, value in overrides.items():
        if _has_attr_mutation(tree.body, owner_names, name):
            raise ValueError(
                f"Ambiguous mutation for parameter {name!r} outside {params_class.name}"
            )
        target_node = _resolve_param_default_node(params_class, name)
        assert target_node.end_lineno is not None
        assert target_node.end_col_offset is not None
        start = to_char_offset(target_node.lineno, target_node.col_offset)
        end = to_char_offset(target_node.end_lineno, target_node.end_col_offset)
        coerced = _coerce_param_value(target_node, value)
        edits.append((start, end, repr(coerced)))

    updated = source
    for start, end, replacement in sorted(edits, key=lambda item: item[0], reverse=True):
        updated = updated[:start] + replacement + updated[end:]
    return updated


class ConnectionManager:
    """Tracks active WebSocket clients and broadcasts viewer events."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    async def broadcast(self, event: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(event)
            except (WebSocketDisconnect, RuntimeError, OSError):
                stale.append(ws)
        for ws in stale:
            self._connections.discard(ws)

    async def send_build_started(self, model_path: Path) -> None:
        await self.broadcast({"type": "build_started", "model_path": str(model_path)})

    async def send_build_complete(self, report: BuildReport) -> None:
        await self.broadcast(
            {"type": "build_complete", "report": report.model_dump(mode="json")}
        )

    async def send_selection_updated(self, selection: SelectionContext | None) -> None:
        await self.broadcast(
            {
                "type": "selection_updated",
                "selection": selection.model_dump(mode="json") if selection else None,
            }
        )

    async def send_agent_progress(self, step: str, message: str) -> None:
        await self.broadcast(
            {"type": "agent_progress", "step": step, "message": message}
        )


class ServerState:
    """Coordinates builds, overrides, selections, prompts, and file watching."""

    def __init__(
        self,
        model_path: Path,
        kernel: str = "occt",
        prompt_runner: PromptRunner | None = None,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        self.kernel = kernel
        self.toolset = CadToolset(
            workspace=self.model_path.parent,
            default_model=self.model_path.name,
            default_kernel=kernel,
        )
        self.selection_store = SelectionStore(self.model_path.parent)
        self.manager = ConnectionManager()
        self.prompt_runner = prompt_runner
        self.report: BuildReport | None = None
        self.params_override: dict[str, Any] | None = None
        self.dirty_params: bool = False
        self._build_lock = asyncio.Lock()
        self._last_source: str | None = None

    def _read_source(self) -> str | None:
        try:
            return self.model_path.read_text(encoding="utf-8")
        except OSError:
            return None

    def _write_source_atomic(self, content: str) -> None:
        parent = self.model_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent,
                prefix=f".{self.model_path.name}.",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(content)
            tmp_path.replace(self.model_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    async def _run_build(
        self,
        params_override: dict[str, Any] | None,
        *,
        broadcast: bool = True,
    ) -> BuildReport:
        if broadcast:
            await self.manager.send_build_started(self.model_path)
        self._last_source = self._read_source()
        raw = await asyncio.to_thread(
            self.toolset.build_and_verify,
            # None would retain the toolset's previous build overrides.
            params_override=params_override or {},
        )
        report = BuildReport.model_validate(raw)
        self.report = report
        if broadcast:
            await self.manager.send_build_complete(report)
        return report

    async def ensure_built(self) -> BuildReport:
        if self.report is not None:
            return self.report
        async with self._build_lock:
            if self.report is not None:
                return self.report
            return await self._run_build(self.params_override, broadcast=True)

    async def on_file_changed(self) -> None:
        async with self._build_lock:
            current = self._read_source()
            if current is None:
                return
            if self.report is not None and current == self._last_source:
                return
            self.params_override = None
            self.dirty_params = False
            await self._run_build(None, broadcast=True)

    async def apply_params(self, params: dict[str, Any]) -> BuildReport:
        async with self._build_lock:
            merged = dict(self.params_override or {})
            merged.update(params)
            self.params_override = merged
            self.dirty_params = True
            return await self._run_build(merged, broadcast=True)

    async def commit_params(self) -> BuildReport:
        async with self._build_lock:
            if self.params_override:
                source = self.model_path.read_text(encoding="utf-8")
                updated = commit_params_to_source(source, self.params_override)
                self._write_source_atomic(updated)
                self._last_source = updated
            self.params_override = None
            self.dirty_params = False
            return await self._run_build(None, broadcast=True)

    async def revert_params(self) -> BuildReport:
        async with self._build_lock:
            self.params_override = None
            self.dirty_params = False
            return await self._run_build(None, broadcast=True)

    def _resolve_prompt_runner(self) -> PromptRunner | None:
        if self.prompt_runner is not None:
            return self.prompt_runner
        if not _has_llm_configuration():
            return None
        try:
            from cad.agent.llm import OpenAICompatibleClient
            from cad.agent.loop import AgentLoop
        except ImportError:
            return None
        try:
            self.prompt_runner = AgentLoop(
                toolset=self.toolset,
                llm=OpenAICompatibleClient(),
            )
        except (TypeError, ValueError, RuntimeError, OSError):
            return None
        return self.prompt_runner

    async def run_prompt(
        self, prompt: str, selection: SelectionContext | None = None
    ) -> dict[str, Any]:
        async with self._build_lock:
            runner = self._resolve_prompt_runner()
            if runner is None:
                return {
                    "ok": False,
                    "summary": "No prompt runner is configured",
                    "report": self.report.model_dump(mode="json")
                    if self.report
                    else None,
                }
            await self.manager.send_agent_progress("running", "Applying edit...")
            try:
                result = await asyncio.to_thread(
                    runner.run_edit,
                    self.model_path,
                    prompt,
                    selection,
                    self.kernel,
                )
            except Exception as exc:
                logger.exception("Prompt runner failed")
                await self.manager.send_agent_progress("failed", str(exc))
                return {
                    "ok": False,
                    "summary": str(exc),
                    "report": self.report.model_dump(mode="json")
                    if self.report
                    else None,
                }

            self.params_override = None
            self.dirty_params = False
            await self.manager.send_agent_progress("building", "Rebuilding model...")
            report = await self._run_build(None, broadcast=True)
            runner_ok = bool(result.get("ok", True)) if isinstance(result, dict) else True
            ok = runner_ok and report.ok
            summary = (
                str(result.get("summary") or "")
                if isinstance(result, dict)
                else ""
            ) or ("Edit applied" if ok else "Edit failed")
            await self.manager.send_agent_progress("done" if ok else "failed", summary)
            return {
                "ok": ok,
                "summary": summary,
                "report": report.model_dump(mode="json"),
            }

    def _resolve_export_path(self, output_path: str | None) -> Path:
        if output_path is None:
            raw_path = Path(f"{self.model_path.stem}.step")
        else:
            if "\x00" in output_path or not output_path.strip():
                raise ValueError("Invalid STEP export destination")
            if output_path.endswith(("/", "\\")):
                raise ValueError("STEP export destination must be a file path")
            raw_path = Path(output_path)

        try:
            workspace = self.model_path.parent.resolve()
            if not raw_path.is_absolute():
                cur = workspace
                for part in raw_path.parts:
                    cur = cur / part
                    if not cur.resolve(strict=False).is_relative_to(workspace):
                        raise ValueError(
                            "STEP export destination must stay within the model workspace"
                        )
                candidate = workspace / raw_path
            else:
                candidate = raw_path
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Invalid STEP export destination: {exc}") from exc

        if not resolved.is_relative_to(workspace):
            raise ValueError(
                "STEP export destination must stay within the model workspace"
            )
        if resolved == self.model_path:
            raise ValueError(
                "STEP export destination cannot overwrite the model source"
            )
        if resolved.suffix.lower() not in {".step", ".stp"}:
            raise ValueError("STEP export destination must end with .step or .stp")

        try:
            dest_stat = resolved.lstat()
        except FileNotFoundError:
            return resolved
        except OSError as exc:
            raise ValueError(
                f"Cannot inspect STEP export destination: {exc}"
            ) from exc

        if not stat.S_ISREG(dest_stat.st_mode):
            raise ValueError("STEP export destination must be a regular file")
        if dest_stat.st_nlink > 1:
            raise ValueError(
                "STEP export destination cannot overwrite a hard-linked file"
            )

        try:
            model_stat = self.model_path.stat()
        except FileNotFoundError:
            model_stat = None
        except OSError as exc:
            raise ValueError(f"Cannot inspect model source: {exc}") from exc

        if model_stat is not None and os.path.samestat(dest_stat, model_stat):
            raise ValueError(
                "STEP export destination cannot overwrite the model source"
            )
        return resolved

    async def export_step(self, output_path: str | None = None) -> dict[str, Any]:
        target = self._resolve_export_path(output_path)
        await self.ensure_built()
        async with self._build_lock:
            target = self._resolve_export_path(output_path)
            result = await asyncio.to_thread(self.toolset.export_step, str(target))
            return {
                "ok": bool(result["ok"]),
                "path": str(result["output_path"]),
                "roundtrip_valid": bool(result["roundtrip_valid"]),
            }

    async def resolve_artifact(
        self,
        kind: Literal["glb", "pick_map", "contact_sheet"],
        content_hash: str | None = None,
    ) -> Path:
        if content_hash is not None:
            if (
                not content_hash
                or content_hash == ".."
                or Path(content_hash).name != content_hash
            ):
                raise HTTPException(status_code=404, detail="Invalid content hash")
            if self.report is not None and self.report.content_hash == content_hash:
                candidate_str = self.report.artifacts.get(kind)
                if candidate_str and Path(candidate_str).is_file():
                    return Path(candidate_str)
            candidate = (
                self.model_path.parent
                / ".cad-cache"
                / content_hash
                / _ARTIFACT_FILES[kind]
            )
            if candidate.is_file():
                return candidate
            raise HTTPException(
                status_code=404,
                detail=f"Artifact '{kind}' not found for hash '{content_hash}'",
            )

        report = await self.ensure_built()
        artifact_str = report.artifacts.get(kind)
        if not artifact_str or not Path(artifact_str).is_file():
            raise HTTPException(
                status_code=404, detail=f"Artifact '{kind}' is not available"
            )
        return Path(artifact_str)


class _ParamsRequest(BaseModel):
    params: dict[str, Any]


class _PromptRequest(BaseModel):
    prompt: str
    selection: SelectionContext | None = None


class _ExportStepRequest(BaseModel):
    output_path: str | None = None


def create_app(
    model_path: Path,
    kernel: str = "occt",
    static_dir: Path | None = None,
    prompt_runner: PromptRunner | None = None,
    enable_watcher: bool = True,
) -> FastAPI:
    state = ServerState(
        model_path=model_path,
        kernel=kernel,
        prompt_runner=prompt_runner,
    )
    watcher = (
        ModelWatcher(state.model_path, state.on_file_changed)
        if enable_watcher
        else None
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await state.ensure_built()
        if watcher is not None:
            watcher.start()
        try:
            yield
        finally:
            if watcher is not None:
                await watcher.stop()

    app = FastAPI(title="CAD Local Viewer Daemon", lifespan=lifespan)
    app.state.server = state

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        report = await state.ensure_built()
        selection = state.selection_store.get_selection()
        return {
            "report": report.model_dump(mode="json") if report else None,
            "selection": selection.model_dump(mode="json") if selection else None,
            "model_path": str(state.model_path),
            "dirty_params": state.dirty_params,
        }

    @app.get("/api/model.glb")
    async def get_model_glb(
        content_hash: str | None = Query(default=None, alias="hash"),
    ) -> FileResponse:
        path = await state.resolve_artifact("glb", content_hash)
        return FileResponse(path, media_type="model/gltf-binary")

    @app.get("/api/pick-map")
    async def get_pick_map(
        content_hash: str | None = Query(default=None, alias="hash"),
    ) -> FileResponse:
        path = await state.resolve_artifact("pick_map", content_hash)
        return FileResponse(path, media_type="application/json")

    @app.get("/api/contact-sheet")
    async def get_contact_sheet(
        content_hash: str | None = Query(default=None, alias="hash"),
    ) -> FileResponse:
        path = await state.resolve_artifact("contact_sheet", content_hash)
        return FileResponse(path, media_type="image/png")

    @app.post("/api/selection")
    async def post_selection(selection: SelectionContext) -> dict[str, Any]:
        state.selection_store.set_selection(selection)
        await state.manager.send_selection_updated(selection)
        return {"ok": True, "selection": selection.model_dump(mode="json")}

    @app.post("/api/params")
    async def post_params(body: _ParamsRequest) -> dict[str, Any]:
        report = await state.apply_params(body.params)
        return report.model_dump(mode="json")

    @app.post("/api/params/commit")
    async def post_params_commit() -> dict[str, Any]:
        try:
            report = await state.commit_params()
        except (SyntaxError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "report": report.model_dump(mode="json")}

    @app.post("/api/params/revert")
    async def post_params_revert() -> dict[str, Any]:
        report = await state.revert_params()
        return {"ok": True, "report": report.model_dump(mode="json")}

    @app.post("/api/prompt")
    async def post_prompt(body: _PromptRequest) -> dict[str, Any]:
        return await state.run_prompt(body.prompt, body.selection)

    @app.post("/api/export-step")
    async def post_export_step(
        body: _ExportStepRequest | None = None,
    ) -> dict[str, Any]:
        try:
            return await state.export_step(body.output_path if body else None)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await state.manager.connect(websocket)
        try:
            if state.report is not None:
                await websocket.send_json(
                    {
                        "type": "build_complete",
                        "report": state.report.model_dump(mode="json"),
                    }
                )
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            state.manager.disconnect(websocket)

    if static_dir is not None and Path(static_dir).is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(static_dir), html=True),
            name="static",
        )

    return app


def run_server(
    model_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    kernel: str = "occt",
    static_dir: Path | None = None,
) -> None:
    resolved_static = static_dir
    if resolved_static is None:
        default_dist = Path(__file__).resolve().parents[2] / "viewer" / "dist"
        if default_dist.is_dir():
            resolved_static = default_dist
    app = create_app(
        model_path=model_path,
        kernel=kernel,
        static_dir=resolved_static,
    )
    uvicorn.run(app, host=host, port=port)
