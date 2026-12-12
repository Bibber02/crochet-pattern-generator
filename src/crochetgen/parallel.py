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


class _Pool:
    """Helper processes that stay open between calls: starting one takes a second or more on
    Windows, as it has to load the maths libraries again."""

    def __init__(self, jobs: int | None):
        self.jobs = default_jobs() if jobs is None else jobs
        self.ex: ProcessPoolExecutor | None = None

    def map(self, fn, items) -> list:
        from . import live

        if self.ex is None:
            watch = live.active()  # the app is watching: the workers report their progress to it
            init = dict(zip(("initializer", "initargs"), watch.worker_args())) if watch is not None else {}
            self.ex = ProcessPoolExecutor(self.jobs, mp_context=multiprocessing.get_context("spawn"), **init)
        with _single_threaded_children():  # processes start as work comes in
            waiting = [self.ex.submit(fn, x) for x in items]
        return [w.result() for w in waiting]

    def close(self) -> None:
        if self.ex is not None:
            self.ex.shutdown(wait=True, cancel_futures=True)


_shared: _Pool | None = None


@contextmanager
def pool(jobs: int | None = None):
    """Keep the same helper processes for every ``pmap`` inside. Can be nested: the outermost
    one counts."""
    global _shared
    if _shared is not None:
        yield
        return
    _shared = _Pool(jobs)
    try:
        yield
    finally:
        p, _shared = _shared, None
        p.close()


def pmap(fn, items, jobs: int | None = None) -> list:
    """``[fn(x) for x in items]``, spread over ``jobs`` processes (``fn`` must be a top-level
    function and the items picklable)."""
    from . import live

    items = list(items)
    jobs = default_jobs() if jobs is None else jobs
    if jobs <= 1 or len(items) <= 1 or live.stopped():  # after Stop each job is one quick simulation:
        return [fn(x) for x in items]               # starting helper processes would take longer
    if _shared is not None:
        return _shared.map(fn, items)
    with pool(min(jobs, len(items))):
        return _shared.map(fn, items)
