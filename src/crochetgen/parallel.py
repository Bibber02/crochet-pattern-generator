"""Run independent jobs on several processor cores.

Each simulation is single-threaded, so separate candidates (start points, spacings, count
styles) are run in separate processes. ``jobs=1`` runs everything in this process.

Workers are always started fresh ("spawn", as on Windows and macOS) rather than forked: a
forked worker inherits the parent's maths libraries already set up for several threads, and
on Linux that made the pool slower than running everything in one process.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager


def default_jobs() -> int:
    return max(1, min(os.cpu_count() or 1, 8))


@contextmanager
def _single_threaded_children():
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    old = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ[k] = "1"
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def pmap(fn, items, jobs: int | None = None) -> list:
    """``[fn(x) for x in items]``, spread over ``jobs`` processes (``fn`` must be a top-level
    function and the items picklable)."""
    from . import live

    items = list(items)
    jobs = default_jobs() if jobs is None else jobs
    if jobs <= 1 or len(items) <= 1 or live.stopped():  # after Stop each job is one quick simulation:
        return [fn(x) for x in items]               # starting helper processes would take longer
    watch = live.active()  # the app is watching: the workers report their progress to it
    init = dict(zip(("initializer", "initargs"), watch.worker_args())) if watch is not None else {}
    with _single_threaded_children(), ProcessPoolExecutor(min(jobs, len(items)),
                                                              mp_context=multiprocessing.get_context("spawn"),
                                                              **init) as ex:
        return list(ex.map(fn, items))
