"""Live progress of a 3D search, for the app: how many simulations are done, the closest
simulated shape so far, and a way to stop early and keep that shape.

The search calls ``simulated()`` after every simulation and ``stopped()`` between them. Both do
nothing (and cost nothing) unless a ``Watch`` is open, so the library and the command line are
unchanged.

Simulations often run in helper processes (``parallel.pmap``). There, ``simulated()`` keeps
only the best shape and sends it to the main process at most a few times a second through a
queue; the main process collects them on a small background thread. The watcher's callback
is called at most every ``interval`` seconds, so drawing never holds up the search.
"""

from __future__ import annotations

import queue as _queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

SEND_EVERY = 0.3  # seconds between messages from a helper process


class Stopped(Exception):
    """Raised inside an optimizer when the person asked to stop: the caller keeps the best so far."""


@dataclass
class Snapshot:
    """What the app shows while it works."""
    sims: int = 0
    expected: int = 0  # simulations the search will do at most (0: unknown)
    elapsed: float = 0.0
    stage: str = ""
    score: float | None = None  # closest so far: about how far off the model, as a fraction of its size
    points: np.ndarray | None = None  # its shape: points and triangles, in the model's frame
    triangles: np.ndarray | None = None
    stitches: object = None  # which patch each stitch covers (``stitchview.Stitches``), in the order made
    model: tuple | None = None  # (V, F) of the model being matched, or None
    axes: np.ndarray | None = None  # the model's main directions (longest first), for the view
    stopping: bool = False
    piece: str = ""
    parts: list | None = None  # the whole model, as the pieces it is cut into: [(V, F)]
    current: tuple = ()  # which of ``parts`` are being made now (two for a pair, e.g. legs)
    made: dict | None = None  # part -> (V, F, stitches): the finished pieces so far, stuffed and sewn on
    version: int = 0  # changes when the shape changes

    @property
    def fraction(self) -> float | None:
        if not self.expected:
            return None
        return min(0.99, self.sims / self.expected)

    @property
    def seconds_left(self) -> float | None:
        """An upper estimate: the search often finishes stages early."""
        if not self.expected or self.sims < 8 or self.elapsed < 3:
            return None
        return max(0.0, (self.expected - self.sims) * self.elapsed / self.sims)


# ------------------------------------------------------------------ this process's reporter

_sink = None  # callable(msg: dict), set by a Watch (main process) or _init_worker (helper)
_stop = None  # an Event (threading or multiprocessing)
_quiet = 0


def active() -> "Watch | None":
    return _watch


def stopped() -> bool:
    return _stop is not None and _stop.is_set()


def simulated(score: float, points: np.ndarray, triangles: np.ndarray, sim=None) -> None:
    """One simulation finished, with its score and shape. ``sim``: its ``SimResult``, to show the stitches."""
    if _sink is None:
        return
    if _quiet:
        _sink({"sims": 1})
        return
    _sink({"sims": 1, "score": float(score), "points": points, "triangles": triangles, "sim": sim})


def _stitches(sim):
    try:
        return None if sim is None else sim.stitches()
    except Exception:  # only a picture: it must never cost the pattern
        return None


def flush() -> None:
    f = getattr(_sink, "flush", None)
    if f is not None:
        f()


@contextmanager
def quiet():
    """Count simulations but do not show their shapes (e.g. a different way of making the piece
    whose shapes are not in the model's frame)."""
    global _quiet
    _quiet += 1
    try:
        yield
    finally:
        _quiet -= 1


def stage(text: str) -> None:
    if _watch is not None:
        _watch.set_stage(text)


def begin(*, model=None, axes=None, piece: str = "") -> None:
    """A new piece (or a new search): forget the previous best shape."""
    if _watch is not None:
        _watch.begin(model=model, axes=axes, piece=piece)


def show_parts(parts, labels=None) -> None:
    """The model is made in these pieces ([(V, F)], in the model's frame)."""
    if _watch is not None:
        _watch.show_parts(parts)


def showing() -> bool:
    """Whether someone looks at the shapes (not only a Stop button): worth preparing them for."""
    return _watch is not None and _watch.on_update is not None


def show_made(made) -> None:
    """The pieces finished so far, where they go on the toy: {part: (V, F, stitches)}. A new dict each time."""
    if _watch is not None:
        _watch.show_made(made)


def working_on(current, text: str) -> None:
    """Now making the pieces ``current`` (indices into the parts), described by ``text``."""
    if _watch is not None:
        _watch.working_on(current, text)


def expect(more: int) -> None:
    """The search will do at most ``more`` further simulations."""
    if _watch is not None:
        _watch.expect(more)


class _WorkerSink:
    """In a helper process: keep the best shape, send it now and then."""

    def __init__(self, q):
        self.q = q
        self.sims = 0
        self.best = None
        self.sent = time.monotonic()

    def __call__(self, msg: dict) -> None:
        self.sims += msg["sims"]
        if "score" in msg and (self.best is None or msg["score"] < self.best["score"]):
            self.best = msg
        if time.monotonic() - self.sent >= SEND_EVERY:
            self.flush()

    def flush(self) -> None:
        if not self.sims and self.best is None:
            return
        out = {"sims": self.sims}
        if self.best is not None:
            b = self.best
            out.update(score=b["score"], points=np.asarray(b["points"], np.float32),
                       triangles=np.asarray(b["triangles"], np.int32), stitches=_stitches(b.get("sim")))
        try:
            self.q.put_nowait(out)
        except Exception:  # a full or closed queue must never stop the search
            pass
        self.sims, self.best, self.sent = 0, None, time.monotonic()


def _init_worker(q, event) -> None:
    global _sink, _stop
    _sink, _stop = _WorkerSink(q), event


def _reset_worker() -> None:
    """At the start of each job in a helper process: forget the previous job's best shape,
    which may belong to another piece."""
    if isinstance(_sink, _WorkerSink):
        _sink.flush()
        _sink.best = None


# ------------------------------------------------------------------ the main process

_watch: "Watch | None" = None


class Watch:
    """Open around a 3D job to see its progress. ``on_update(Snapshot)`` is called from a
    background thread, at most every ``interval`` seconds; ``stop()`` ends the search early
    (it finishes the simulations already running, then keeps the closest result)."""

    def __init__(self, on_update=None, interval: float = 0.25):
        import multiprocessing

        self.on_update = on_update
        self.interval = interval
        self._ctx = multiprocessing.get_context("spawn")
        self.event = self._ctx.Event()
        self._q = None
        self._drain: threading.Thread | None = None
        self._lock = threading.Lock()
        self.snap = Snapshot()
        self._t0 = time.monotonic()
        self._last = 0.0
        self._timer_delivery = threading.RLock()
        self._timer: threading.Timer | None = None

    # -- control
    def stop(self) -> None:
        self.event.set()
        with self._lock:
            self.snap.stopping = True
        self._emit(force=True)

    @property
    def was_stopped(self) -> bool:
        return self.event.is_set()

    # -- context
    def __enter__(self):
        global _watch, _sink, _stop
        if _watch is not None:
            raise RuntimeError("only one live watch at a time")
        _watch, _sink, _stop = self, self._take, self.event
        self._t0 = time.monotonic()
        return self

    def __exit__(self, *exc):
        global _watch, _sink, _stop
        _watch, _sink, _stop = None, None, None
        if self._drain is not None:
            self._q.put(None)
            self._drain.join(timeout=5)
        # A timer may already be delivering its snapshot. Finish that callback
        # before the window is free to dispose of the worker's Qt signals.
        with self._timer_delivery, self._lock:
            self._cancel_pending()
        return False

    # -- helper processes
    def worker_args(self) -> tuple:
        """(initializer, initargs) for a process pool, so its workers report here."""
        if self._q is None:
            self._q = self._ctx.Queue()
            self._drain = threading.Thread(target=self._drain_loop, name="live-drain", daemon=True)
            self._drain.start()
        return _init_worker, (self._q, self.event)

    def _drain_loop(self) -> None:
        while True:
            try:
                msg = self._q.get(timeout=1.0)
            except _queue.Empty:
                continue
            except (EOFError, OSError):
                return
            if msg is None:
                return
            self._take(msg)

    # -- collecting
    def show_parts(self, parts) -> None:
        with self._lock:
            self.snap.parts = [(np.asarray(V, float), np.asarray(F, np.int64)) for V, F in parts]
            self.snap.current = ()
            self.snap.made = {}
        self._emit(force=True)

    def show_made(self, made) -> None:
        with self._lock:
            self.snap.made = {int(i): (np.asarray(V, np.float32), np.asarray(F, np.int32), stitches)
                              for i, (V, F, stitches) in made.items()}
            self.snap.version += 1
        self._emit(force=True)

    def working_on(self, current, text: str) -> None:
        with self._lock:
            self.snap.current = tuple(int(i) for i in current)
            self.snap.piece = text
            # the closest shape so far was of the piece before: never show it in this one's place
            self.snap.score = self.snap.points = self.snap.triangles = self.snap.stitches = None
            self.snap.sims = self.snap.expected = 0
            self.snap.version += 1
        self._emit(force=True)

    def begin(self, *, model=None, axes=None, piece="") -> None:
        with self._lock:
            s = self.snap
            s.score = s.points = s.triangles = s.stitches = None
            s.model = model
            s.axes = axes
            if not s.parts:  # with parts, the piece is named by working_on
                s.piece = piece
            s.sims = 0
            s.expected = 0
            s.version += 1
            self._t0 = time.monotonic()
        self._emit(force=True)

    def expect(self, more: int) -> None:
        with self._lock:
            self.snap.expected = self.snap.sims + int(more)
        self._emit()

    def set_stage(self, text: str) -> None:
        with self._lock:
            self.snap.stage = text
        self._emit(force=True)

    def _take(self, msg: dict) -> None:
        with self._lock:
            s = self.snap
            s.sims += int(msg.get("sims", 0))
            if "score" in msg and (s.score is None or msg["score"] < s.score):
                s.score = msg["score"]
                s.points = np.asarray(msg["points"], np.float32)
                s.triangles = np.asarray(msg["triangles"], np.int32)
                s.stitches = msg["stitches"] if "stitches" in msg else \
                    _stitches(msg.get("sim")) if self.on_update is not None else None
                s.version += 1
            if s.expected and s.sims > s.expected:
                s.expected = s.sims
        self._emit()

    def _cancel_pending(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _emit(self, force: bool = False, scheduled: bool = False) -> None:
        if self.on_update is None:
            return
        now = time.monotonic()
        with self._lock:
            if scheduled and self._timer is not threading.current_thread():
                return  # replaced by a newer update, or the watch has closed
            if not force and now - self._last < self.interval:
                if self._timer is None:  # show the last change even if no more arrive
                    self._timer = threading.Timer(self.interval, self._emit_pending)
                    self._timer.daemon = True
                    self._timer.start()
                return
            self._last = now
            self._cancel_pending()
            self.snap.elapsed = now - self._t0
            snap = Snapshot(**{k: getattr(self.snap, k) for k in Snapshot.__dataclass_fields__})
        self.on_update(snap)

    def _emit_pending(self) -> None:
        with self._timer_delivery:
            self._emit(force=True, scheduled=True)
