"""Local FastAPI + WebSocket server backing the Three.js CAD viewer."""

from __future__ import annotations

import ast
import asyncio
import logging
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
        return value
    if type(existing) is float and type(value) is int:
        return float(value)
    if type(existing) is int and type(value) is float and value.is_integer():
        return int(value)
    return value


def commit_params_to_source(source: str, overrides: Mapping[str, Any]) -> str:
    """Update Param(...) default values in model.py source using AST spans."""
    if not overrides:
        return source

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line)

    def to_char_offset(lineno: int, byte_col: int) -> int:
        char_col = len(lines[lineno - 1].encode("utf-8")[:byte_col].decode("utf-8"))
        return line_starts[lineno - 1] + char_col

    containers: list[list[ast.stmt]] = [tree.body]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            containers.append(node.body)

    edits: list[tuple[int, int, str]] = []
    for stmts in containers:
        for stmt in stmts:
            name: str | None = None
            value_node: ast.AST | None = None
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                name = stmt.targets[0].id
                value_node = stmt.value
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.value is not None
            ):
                name = stmt.target.id
                value_node = stmt.value

            if (
                name is None
                or name not in overrides
                or value_node is None
                or not _is_param_call(value_node)
            ):
                continue

            assert isinstance(value_node, ast.Call)
            target_node: ast.AST | None = None
            for kw in value_node.keywords:
                if kw.arg == "default":
                    target_node = kw.value
                    break
            if target_node is None and value_node.args:
                target_node = value_node.args[0]
            if (
                target_node is None
                or target_node.end_lineno is None
                or target_node.end_col_offset is None
            ):
                continue

            start = to_char_offset(target_node.lineno, target_node.col_offset)
            end = to_char_offset(target_node.end_lineno, target_node.end_col_offset)
            coerced = _coerce_param_value(target_node, overrides[name])
            edits.append((start, end, repr(coerced)))

    if not edits:
        return source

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
            params_override=params_override,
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
        try:
            from cad.agent.loop import AgentLoop
        except ImportError:
            return None
        try:
            self.prompt_runner = AgentLoop()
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

    async def export_step(self, output_path: str | None = None) -> dict[str, Any]:
        await self.ensure_built()
        async with self._build_lock:
            target = output_path or f"{self.model_path.stem}.step"
            result = await asyncio.to_thread(self.toolset.export_step, target)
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
        except RuntimeError as exc:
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
