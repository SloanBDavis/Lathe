"""Bounded process parallelism for independent jobs in the isolated model worker."""

import gc
import os
import sys
from dataclasses import dataclass, field
from io import BytesIO
from itertools import batched

from .protocol import MeshOptions, Tessellation, ValidationResult


@dataclass
class Prototype:
    brep: bytes
    allow_multi: bool
    options: MeshOptions | None
    check: ValidationResult | None = None
    volume: tuple | None = None
    properties: dict[str, list] = field(default_factory=dict)
    mesh: Tessellation | None = None

    def read(self):
        from OCP.BinTools import BinTools
        from OCP.TopoDS import TopoDS_Shape

        raw = TopoDS_Shape()
        BinTools.Read_s(raw, BytesIO(self.brep))
        return raw


_job = None


def _initialize(job):
    from OCP.OSD import OSD_ThreadPool

    global _job
    _job = job
    # One OCCT thread per process. The worker's memory cap and process
    # group (including cancellation) are inherited across fork.
    OSD_ThreadPool.DefaultPool_s(1)


def _run(item):
    return _job(item)


def map_jobs(job, items, *, enabled, chunksize=1):
    """Inherit the read-only input arena. Send only indices and results by pipe."""
    if not enabled or sys.platform != "linux" or (os.cpu_count() or 1) < 2:
        yield from map(job, items)
        return
    try:
        single_threaded = len(os.listdir("/proc/self/task")) == 1
    except OSError:
        single_threaded = False
    if not single_threaded:
        yield from map(job, items)
        return

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    # Avoid copy-on-write of the imported interpreter during child collections.
    freeze = gc.get_freeze_count() == 0
    if freeze:
        gc.freeze()
    try:
        with ProcessPoolExecutor(
            min(8, os.cpu_count() or 1),
            mp_context=multiprocessing.get_context("fork"),
            initializer=_initialize,
            initargs=(job,),
        ) as pool:
            # Executor.map otherwise queues the entire quadratic candidate set.
            for batch in batched(items, 512):
                yield from pool.map(_run, batch, chunksize=chunksize)
    finally:
        if freeze:
            gc.unfreeze()
