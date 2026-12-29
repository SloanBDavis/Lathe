"""Async filesystem watcher for model.py using watchfiles."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from watchfiles import Change, awatch

logger = logging.getLogger(__name__)


def _matches_target(target: Path, _change: Change, path: str) -> bool:
    try:
        return Path(path).resolve() == target
    except OSError:
        return False


class ModelWatcher:
    """Watches model.py via its parent directory so atomic saves are detected."""

    def __init__(
        self,
        model_path: Path,
        on_change: Callable[[], Awaitable[None]],
        *,
        debounce_ms: int = 250,
    ) -> None:
        self.model_path = model_path.resolve()
        self._on_change = on_change
        self._debounce_ms = debounce_ms
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(
            self._run(), name=f"watch:{self.model_path.name}"
        )

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        finally:
            self._task = None

    async def _run(self) -> None:
        target = self.model_path
        watch_dir = target.parent
        if not watch_dir.exists():
            return
        async for changes in awatch(
            watch_dir,
            watch_filter=lambda change, path: _matches_target(target, change, path),
            debounce=self._debounce_ms,
            step=50,
            stop_event=self._stop_event,
        ):
            if changes and target.is_file():
                try:
                    await self._on_change()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Error handling change to %s", target)
