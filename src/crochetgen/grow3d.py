"""Row by row: write a pattern one round at a time, the way a crocheter works.

The search in ``geodesic3d`` changes a finished pattern here and there, simulates it, and keeps
what lands closest to the model. That finds patterns that measure well and look wrong: an increase
on one side and a decrease on the other in round after round, chasing fractions of a millimetre,
come out as lumps. Here a round is written from the one below it and from where that one lies on
the model, and stitches change only when there is a reason:

1. **How many stitches** (``whole_counts``). The model's circumference says how many stitches each
   round wants, seldom a whole number. All the rounds' whole numbers are chosen together: close to
   what is wanted, with as few changes as possible, changes that repeat evenly round the piece
   (``(sc 5, inc) x6``) before ones that do not, and no going up and down again on the way.
2. **Where they change** (``next_round``). Every stitch remembers where on the model it sits. The
   next round's stitches sit straight above, so where the model widens they drift apart and where it
   narrows they crowd. As long as no stitch is more than about three quarters of a stitch from where
   an even round would have it (more in a wide round), the shaping is spread evenly. Only when the drift adds up to more,
   over however many rounds that takes, does the round get its shaping on the side that needs it.
3. **Closing the loop** (``grow``). The piece is stuffed in the simulator, and where a round comes
   out too wide or too narrow, or the whole too long or too short, the wanted numbers move by that
   much and the rounds are written again. A handful of simulations does it, not hundreds.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from . import live, trial
from .chart2d import Gauge
from .geodesic3d import (FLAT, GeoPlan, GeoResult, GeoTarget, _fmt, _sim_path, _target, _use_fabric, evaluate, finalize,
                         make_geodesic, oval_candidates, plan_key, seam_on, seed_candidates, sole_candidates, start_label,
                         target_of)
from .inverse3d import height_runs
from .mesh3d import Surface, loop_length, project_on_loop, resample_loop
from .pattern import ShortRows
from .rounds import GOLDEN, plan_round
from .simulate import FABRIC
from .stitches import Terms

HOLE = 0.35  # the last round is pulled shut to a ring about this many stitch widths in radius
DRIFT = 0.75  # stitches: how far a stitch may sit from its even place before the shaping moves there
WIDER = 40  # in a round of more than 30 stitches that is one stitch in this many: nobody sees 2 in 90
SETTLE = 0.06  # how much of that drift the fabric takes up by itself each round (stitches slide a little)
TOL = 0.03  # a round this share off the wanted circumference costs as much as an uneven change


# ------------------------------------------------------------------ how many stitches

def _change_cost(n: np.ndarray) -> np.ndarray:
    """Cost of going from each count (rows) to each other (columns): nothing for a plain round, little
    for a change that repeats evenly, more for one that does not. Infinite where one round cannot."""
    a, b = n[:, None], n[None, :]
    d = np.abs(b - a)
    base = np.where(b > a, a, b)  # increases are spread over the round below, decreases over the new one
    even = base % np.maximum(d, 1) == 0
    half = np.gcd(d, base) >= 2
    cost = np.where(d == 0, 0.0, np.where(even, 0.35, np.where(half, 0.6, 1.0)))
    return np.where((b <= 2 * a) & (a <= 2 * b), cost, np.inf)


def whole_counts(want: np.ndarray, *, first: int | None = None, most: np.ndarray | None = None,
                 plain: float = 1.0, tol: float = TOL, turn: float = 2.0, multiple: int = 1) -> list[int]:
    """Whole stitch counts for the rounds' ``want``-ed numbers (dynamic programming over all rounds at
    once). ``plain``: how much a change costs next to being ``tol`` off; ``turn``: the cost of
    switching between growing and shrinking; ``most``: an upper limit per round; ``multiple``: only
    multiples of this number."""
    want = np.asarray(want, float)
    n = np.arange(3, int(max(want.max(), first or 0) * 1.15) + 4 + multiple)
    if multiple > 1:
        n = n[n % multiple == 0]
    m = len(n)
    step = plain * _change_cost(n)
    grow = np.where(np.triu(np.ones((m, m), bool)), step, np.inf)
    shrink = np.where(np.tril(np.ones((m, m), bool)), step, np.inf)
    off = ((n[None] - want[:, None]) / np.maximum(tol * want[:, None], 0.35)) ** 2
    if most is not None:
        over = n[None] - np.asarray(most)[:, None]
        off = off + np.where(over > 0, 1e5 * over, 0.0)
    if first is not None:
        off[0] = np.where(n == first, 0.0, np.inf)
    cost = np.stack([off[0], off[0] + turn])  # [growing, shrinking]
    back = []
    for r in range(1, len(want)):
        new, frm = [], []
        for way, moves in ((0, grow), (1, shrink)):
            stay = cost[way] <= cost[1 - way] + turn
            start = np.where(stay, cost[way], cost[1 - way] + turn)
            total = start[:, None] + moves
            j = total.argmin(axis=0)
            new.append(total[j, np.arange(m)] + off[r])
            frm.append((j, np.where(stay[j], way, 1 - way)))
        cost = np.stack(new)
        back.append(frm)
    way, j = np.unravel_index(np.argmin(cost), cost.shape)
    out = [int(n[j])]
    for frm in reversed(back):
        js, ways = frm[way]
        way, j = ways[j], js[j]
        out.append(int(n[j]))
    return out[::-1]


# ------------------------------------------------------------------ where they change

def _flow(below: np.ndarray, above: np.ndarray, waves: int = 4, m: int = 96):
    """Where the points of loop ``below`` go when the piece grows straight up to loop ``above``: a
    function from fractions of the way round ``below`` to fractions round ``above``, both unwrapped.
    Kept to its broad trend (``waves`` waves round the loop): the rest is the mesh, not the shape."""
    P = resample_loop(below, m, start=below[0])
    q = project_on_loop(above, P) / loop_length(above)
    s = np.arange(m) / m
    d = np.unwrap(2 * np.pi * (q - s)) / (2 * np.pi)
    f = np.fft.rfft(d)
    f[waves + 1:] = 0
    d = np.fft.irfft(f, m)
    return lambda x: x + np.interp(np.asarray(x) % 1.0, np.r_[s, 1.0], np.r_[d, d[0]])


def _bases(keys: list[str]) -> list[tuple[int, int]]:
    out, i = [], 0
    for k in keys:
        out.append((i, 2 if k == "dec" else 1))
        i += out[-1][1]
    return out


def _sit(keys: list[str], s: np.ndarray) -> np.ndarray:
    """Where the new stitches sit when worked into stitches at ``s`` (fractions, unwrapped)."""
    n = len(s)
    gap = 0.5 * (np.r_[s[1:], s[0] + 1] - np.r_[s[-1] - 1, s[:-1]])
    out = []
    for k, (i, w) in zip(keys, _bases(keys)):
        if k == "inc":
            out += [s[i] - 0.25 * gap[i], s[i] + 0.25 * gap[i]]
        elif k == "dec":
            out.append(0.5 * (s[i] + s[i + 1]) if i + 1 < n else s[i])
        else:
            out.append(s[i])
    return np.array(out)


def _drift(sit: np.ndarray) -> np.ndarray:
    """How far each stitch is from its even place, in stitches, turned so the two extremes balance."""
    d = sit * len(sit) - np.arange(len(sit))
    return d - 0.5 * (d.max() + d.min())


def _shaped_at(keys: list[str], s: np.ndarray) -> np.ndarray:
    return np.array([(s[i] + s[min(i + w - 1, len(s) - 1)]) / 2
                     for k, (i, w) in zip(keys, _bases(keys)) if k != "sc"]) % 1.0


def _stacked(at: np.ndarray, last: np.ndarray, n: int) -> float:
    """How much this round's shaping sits right above the last shaping (which makes a corner)."""
    if len(at) == 0 or len(last) == 0:
        return 0.0
    d = np.abs(at[:, None] - last[None])
    d = np.minimum(d, 1 - d).min(axis=1) * n
    return float(np.maximum(1 - d / 2.0, 0).mean())


def _uneven(s: np.ndarray, n: int, last: np.ndarray, pair: float = 1.5) -> list[str]:
    """Shape where the drift asks for it: the keys that keep every stitch closest to its even place, with
    as few increases and decreases as that takes (dynamic programming along the round)."""
    m, delta = len(s), n - len(s)
    gap = 0.5 * (np.r_[s[1:], s[0] + 1] - np.r_[s[-1] - 1, s[:-1]])
    phases = np.linspace(0, 1, 8, endpoint=False)
    mid = float(np.mean(s * n - np.arange(m) * n / m))
    lo, hi = min(0, delta) - 3, max(0, delta) + 3  # y - x stays in this band
    band = np.arange(lo, hi + 1)
    K = len(band)
    INF = 1e9
    near = np.zeros(m)
    if len(last):
        d = np.abs((s % 1.0)[:, None] - last[None])
        near = np.maximum(1 - np.minimum(d, 1 - d).min(axis=1) * m / 2.0, 0)
    up = 0.05 if delta > 0 else pair
    dn = 0.05 if delta < 0 else pair
    cost = np.full((m + 2, len(phases), K), INF)
    came = np.zeros((m + 2, len(phases), K), dtype=np.int8)
    cost[0, :, -lo] = 0.0
    off = lambda pos, y: 2.0 * (pos * n - mid - phases[:, None] - y[None] + 0.5) ** 2  # noqa: E731
    for x in range(m):
        c = cost[x]
        if not (c < INF).any():
            continue
        y = x + band
        # sc: x+1, y+1
        t = c + off(s[x], y)
        better = t < cost[x + 1]
        cost[x + 1][better], came[x + 1][better] = t[better], 1
        # inc: x+1, y+2 (one further along the band)
        t = np.full_like(c, INF)
        t[:, 1:] = (c + off(s[x] - 0.25 * gap[x], y) + off(s[x] + 0.25 * gap[x], y + 1) + up + near[x])[:, :-1]
        better = t < cost[x + 1]
        cost[x + 1][better], came[x + 1][better] = t[better], 2
        if x + 1 < m:  # dec: x+2, y+1 (one back)
            t = np.full_like(c, INF)
            t[:, :-1] = (c + off(0.5 * (s[x] + s[x + 1]), y) + dn + max(near[x], near[x + 1]))[:, 1:]
            better = t < cost[x + 2]
            cost[x + 2][better], came[x + 2][better] = t[better], 3
    p = int(np.argmin(cost[m, :, delta - lo]))
    if not cost[m, p, delta - lo] < INF:
        return plan_round(m, n, 0.0)
    keys, x, k = [], m, delta - lo
    while x > 0:
        op = came[x, p, k]
        keys.append(("", "sc", "inc", "dec")[op])
        x, k = (x - 1, k) if op == 1 else (x - 1, k - 1) if op == 2 else (x - 2, k + 1)
    return keys[::-1]


def next_round(s: np.ndarray, n: int, last: np.ndarray, i: int, drift: float = DRIFT) -> tuple[list[str], np.ndarray]:
    """The next round of ``n`` stitches over stitches that sit at ``s``: its keys, and where the new
    stitches sit. Spread evenly when that leaves nobody further than ``drift`` from their place."""
    m = len(s)
    drift = max(drift, m / WIDER)
    best = None
    if n == m:
        tries = [["sc"] * m]
    else:
        # (the first choice is the usual stagger; the others are there to follow the drift better)
        tries = [plan_round(m, n, (i * GOLDEN + k / 8) % 1.0) for k in range(8)]
    for keys in tries:
        sit = _sit(keys, s)
        far = float(np.abs(_drift(sit)).max())
        cost = max(far - drift, 0) * 100 + _stacked(_shaped_at(keys, s), last, m) + 0.2 * far
        if best is None or cost < best[0]:
            best = (cost, far, keys, sit)
    _, far, keys, sit = best
    if far > drift:
        other = _uneven(s, n, last)
        sit2 = _sit(other, s)
        if float(np.abs(_drift(sit2)).max()) < far - 0.1:
            keys, sit = other, sit2
    return keys, sit


@dataclass
class Oval:
    """The rounds round a foundation chain, as every crocheter works them: the two straight sides stay
    plain and the increases go evenly over the two ends. The round starts ``before`` stitches before the
    end of the first end."""

    side: int  # stitches along each straight side
    first: int  # stitches round the end where the round starts
    before: int
    second: int  # and round the other end

    @classmethod
    def of(cls, chain: int) -> "Oval":
        return cls(side=chain - 2, first=3, before=1, second=3)

    def next_round(self, n: int) -> list[str] | None:
        """The keys for a round of ``n`` stitches, or None when it is not a round of increases that fits."""
        more = n - (2 * self.side + self.first + self.second)
        a, b = (more + 1) // 2, more // 2
        if more < 0 or a > self.first or b > self.second:
            return None

        def end(k: int, q: int) -> list[str]:
            at = {int((j + 0.5) * k / q) for j in range(q)} if q else set()
            return ["inc" if i in at else "sc" for i in range(k)]

        one, two = end(self.first, a), end(self.second, b)
        cut = self.first - self.before
        self.first, self.second = self.first + a, self.second + b
        self.before += one[cut:].count("inc")
        return one[cut:] + ["sc"] * self.side + two + ["sc"] * self.side + one[:cut]


def _short_rows(lack: np.ndarray, row: list[str]) -> ShortRows | None:
    """A pair of short rows (there and back) over the stitches that are ``lack`` rows too low: the side that
    is lower than the middle between the lowest and the highest, when they are two rows apart. None when
    they are not. A pair cannot cross the round marker, or turn inside an increase of its round (``row``)."""
    if len(lack) < 6 or np.ptp(lack) < 2.0:
        return None
    low = np.r_[False, lack > 0.5 * (lack.max() + lack.min()), False]
    edges = np.flatnonzero(low[1:] != low[:-1])
    a, b = max(zip(edges[::2], edges[1::2]), key=lambda e: (lack[e[0]:e[1]] - lack.min()).sum())
    ends = np.r_[0, np.cumsum([2 if k == "inc" else 1 for k in row])]
    b = int(ends[ends <= min(b, a + int(0.65 * len(lack)))][-1])
    return ShortRows(int(b), int(b - a)) if b - a >= 3 else None


def _markers(target: GeoTarget, want: Wanted, **kw) -> list[float]:
    """Where to put the round marker of a part that bends (``write_rounds``), best first: where its short
    rows are cut short the least, so that it takes the fewest. Empty when the part has none."""
    plans = [(m / 8, write_piece(target, want, marker=m / 8, **kw).turns) for m in range(8)]
    # (a pair that is cut short leaves work for another one)
    return [m for m, turns in sorted(plans, key=lambda p: (len(p[1]), -sum(t.width for _, t in p[1]))) if turns]


def write_rounds(target: GeoTarget, levels: np.ndarray, counts: list[int], drift: float = DRIFT,
                 settle: float = SETTLE, chain: int = 0, bend: float = 0.0, marker: float = 0.0) -> GeoPlan:
    """All the rounds, one on top of the other. ``chain``: the foundation chain's stitches (0: a magic ring).
    ``bend``: where the piece bends, one side of a round has to be higher than the other; that adds up from
    round to round, and once it is two rows a pair of short rows goes there (times ``bend``: the stuffing
    straightens a part again, so more than the model says can be right; 0 for none). ``marker``: how far
    round the first round the piece starts (0 to 1), to keep the short rows clear of the round marker."""
    loops = [target.loop(lv) for lv in levels]
    if chain:  # round 1 starts at the chain's last stitch (sc in the 2nd ch from the hook)
        ref = target.start_pts[-1]
    else:
        ref = target.start + 1e3 * target.surf.principal_axes()[1][1]
    n0 = counts[0]
    k0 = int(np.argmin(np.linalg.norm(loops[0] - ref, axis=1)))
    loops[0] = np.roll(loops[0], -k0 - int(marker * len(loops[0])), axis=0)
    s = np.arange(n0) / n0
    lack, turns, row_cm = np.zeros(n0), [], float(np.mean(np.diff(levels)))
    points = [_at(loops[0], s)]
    keys: list[list[str]] = []
    last = np.zeros(0)
    lean = FABRIC.get("lean", 0.0)
    oval = Oval.of(chain) if chain >= 3 else None
    for i in range(1, len(counts)):
        go = _flow(loops[i - 1], loops[i])
        s = go(s) - lean / counts[i]  # the new stitches sit a little behind those below
        n = counts[i]
        row = oval.next_round(n) if oval is not None and levels[i] < max(target.chain_cm, 4 * levels[0]) else None
        if row is None:
            oval = None
            row, sit = next_round(s, n, last, i, drift)
        else:
            sit = _sit(row, s)
        at = _shaped_at(row, s)
        if len(at):
            last = at
        # the fabric evens itself out a little; what is left over adds up from round to round
        d = _drift(sit)
        s = sit - settle * d / n
        points.append(_at(loops[i], s))
        keys.append(row)
        if bend:
            rise = cKDTree(resample_loop(loops[i - 1], 200, start=loops[i - 1][0])).query(points[-1])[0]
            lack = np.array([lack[b:b + w].mean() for (b, w), k in zip(_bases(row), row)
                             for _ in range(2 if k == "inc" else 1)]) + bend * (rise / row_cm - 1)
            if 2 <= i < len(counts) - 2 and not (turns and i - turns[-1][0] < 2):
                pair = _short_rows(lack, row)
                if pair is not None:
                    turns.append((i, pair))
                    lack[pair.after - pair.width:pair.after] -= 2
        if len(last):  # (kept where it is on the loop it was made on: close enough for a round or two)
            last = last % 1.0
    seq = [target.start_pts] + points + ([] if target.open else [target.end[None]])
    path = sum(float(cKDTree(a).query(b)[0].mean()) for a, b in zip(seq, seq[1:]))
    return GeoPlan(list(counts), np.asarray(levels), points, keys, path, chain=chain, turns=tuple(turns))


def _at(loop: np.ndarray, s: np.ndarray) -> np.ndarray:
    q = np.vstack([loop, loop[:1]])
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    x = (np.asarray(s) % 1.0) * t[-1]
    return np.column_stack([np.interp(x, t, q[:, k]) for k in range(3)])


# ------------------------------------------------------------------ closing the loop

@dataclass
class Wanted:
    """What the simulations so far have taught: how much wider or narrower to work (``wide``, along
    the piece from 0 to 1) and how many rounds."""

    wide: np.ndarray
    rounds: float
    u = np.linspace(0, 1, 81)

    @classmethod
    def first(cls, target: GeoTarget, strain: float) -> "Wanted":
        """Before any simulation: the fabric gives by about ``strain`` when it is stuffed."""
        return cls(np.full(81, 1 / (1 + 0.8 * strain)), target.D / (target.gauge.stitch_h_cm * (1 + 0.4 * strain)))


def round_levels(target: GeoTarget, rounds: float) -> np.ndarray:
    n = max(3, int(round(rounds)))
    end = target.D if target.open else target.D - HOLE * target.gauge.stitch_w_cm
    return end * np.arange(1, n + 1) / n


def girth(target: GeoTarget, levels: np.ndarray) -> np.ndarray:
    """How long the lines at ``levels`` are, measured the way stitches lie along them: from stitch to
    stitch, so that a ragged line (the cut edge of a part) does not count as a longer one."""
    known = target.__dict__.get("_girth")
    if known is None:
        at = np.linspace(0.01, 1, 80) * target.D * (1 if target.open else 0.999)
        out = []
        for lv in at:
            p = target.loop(lv)
            out.append(loop_length(resample_loop(p, max(24, int(loop_length(p) / target.gauge.stitch_w_cm)))))
        known = target._girth = np.r_[0.0, at], np.r_[0.0, out]
    return np.interp(levels, *known)


def write_piece(target: GeoTarget, want: Wanted, *, plain: float = 1.0, drift: float = DRIFT,
                multiple: int = 1, bend: float = 0.0, marker: float = 0.0) -> GeoPlan:
    w, h = target.gauge.stitch_w_cm, target.gauge.stitch_h_cm
    levels = round_levels(target, want.rounds)
    length = girth(target, levels) / w
    target_n = length * np.interp(levels / target.D, want.u, want.wide)
    chain = target.chain_stitches(multiple) if target.chain is not None else 0
    # from the start, and back from where it is pulled shut, a flat circle has room for this many, and any
    # more fold into a star
    k, flat = np.arange(len(levels)), 1.15 * 2 * np.pi * h / w
    most = np.ceil(2 * chain + 2 + flat * k if chain else np.maximum(flat * (k + 1), 6))
    if not target.open:
        shut = np.ceil(1.15 * 2 * np.pi * (HOLE * w + k[::-1] * h) / w)
        most = np.minimum(most, np.maximum(shut, 6))
    target_n = np.minimum(target_n, most)
    first = 2 * chain + 2 if chain else 6 if 4.5 <= target_n[0] < 8.5 else int(np.clip(round(target_n[0]), 4, 10))
    counts = whole_counts(target_n, first=first, most=most, plain=plain, multiple=multiple)
    return write_rounds(target, levels, counts, drift, chain=chain, bend=bend, marker=marker)


def grow(target: GeoTarget, *, name: str = "x", terms: Terms = Terms.US, target_strain: float = 0.05,
         compression: float = 0.5, passes: int = 6, plain: float = 1.0, drift: float = DRIFT,
         multiple: int = 1, bend: float = 0.0, marker: int = 0) -> GeoResult | None:
    """Write the piece row by row, stuff it in the simulator, correct the wanted numbers and write it
    again, ``passes`` times at most. Returns the closest. ``bend`` puts in short rows where the piece bends
    (``write_rounds``; None when it does not bend enough), with the round marker at the best place for them,
    or the next best (``marker`` 1)."""
    want = Wanted.first(target, target_strain)
    if bend:
        marks = _markers(target, want, plain=plain, drift=drift, multiple=multiple, bend=bend)
        if marker >= len(marks):
            return None
        marker = marks[marker]
    kw = dict(name=name, terms=terms, spacing="uniform", step=multiple, target_strain=target_strain, compression=compression)
    best, least, damp, seen, history = None, np.inf, 0.8, set(), []
    for _ in range(passes):
        if best is not None and live.stopped():
            break
        p = write_piece(target, want, plain=plain, drift=drift, multiple=multiple, bend=bend, marker=marker)
        key = plan_key(p)
        if key in seen:
            break
        seen.add(key)
        res = evaluate(target, p, **kw)
        res.gauge = target.gauge
        history.append((len(p.counts), res.fit))
        c = cost(res, target.surf)
        if best is None or c < least:
            best, least = res, c
        x = res.sim.positions
        S = np.array([loop_length(x[row]) for row in res.sim.rounds])
        path = _sim_path(res.sim)
        if not path[-1] > 0:  # the simulation blew up: nothing to learn from it
            break
        at = path[: len(S)] / path[-1]
        ratio = np.clip(girth(target, at * target.D) / np.maximum(S, 1e-6), 0.8, 1.25)
        r = np.interp(want.u, at, ratio)
        r = np.convolve(np.pad(r, 4, "edge"), np.ones(9) / 9, "valid")
        long = float(np.clip(p.path_len / path[-1], 0.85, 1.18)) * float(np.clip(1 - res.fit.height_err, 0.85, 1.18)) ** 0.5
        want = Wanted(np.clip(want.wide * r ** damp, 0.6, 1.5), want.rounds * long ** damp)
        damp *= 0.85
    best.history = history
    return best


# ------------------------------------------------------------------ how it looks

LUMPY = 0.1  # 6 degrees of lumps count as much as being 1% of the piece's size off the model


def lumps(surf: Surface, X: np.ndarray, F: np.ndarray, gauge) -> float:
    """How lumpy the stuffed piece is: how far its surface turns away (radians, on average) from its own
    broad shape, over about four stitches, where the model's does not. Two patterns can be equally
    close to the model, with one of them smooth and the other a potato."""
    n = len(X)
    i, j = np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]]
    A = sp.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A = A + sp.identity(n) * 3
    W = sp.diags(1 / np.asarray(A.sum(axis=1)).ravel()) @ A

    def broad(N: np.ndarray, times: int) -> np.ndarray:
        for _ in range(times):
            N = W @ N
        return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    used = np.unique(F)
    toy = np.zeros((n, 3))
    fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    for k in range(3):
        for c in range(3):
            toy[:, c] += np.bincount(F[:, k], fn[:, c], n)
    toy = broad(toy, 1)
    tree = surf._cache.get("lumps_tree")
    if tree is None:
        tree = surf._cache["lumps_tree"] = cKDTree(surf.V), surf.vertex_normals()
    model = broad(tree[1][tree[0].query(X)[1]], 2)
    off = (toy - broad(toy, 16)) - (model - broad(model, 16))
    return float(np.linalg.norm(off[used], axis=1).mean())


def cost(res: GeoResult, surf: Surface) -> float:
    """What the choice between two ways of making a piece goes by: how close, how smooth, how easy to follow."""
    busy = np.mean([("inc" in k) and ("dec" in k) for k in res.plan.keys]) if res.plan.keys else 0.0
    return res.fit.score + LUMPY * lumps(surf, res.aligned, res.sim.triangles, res.gauge) + 0.003 * float(busy)


# ------------------------------------------------------------------ a whole piece

PASSES = {"quick": 5, "normal": 8, "thorough": 14}  # simulations at most, for each way to start
# and for a part that bends, the short rows to try: how strongly it is bent, and which place for the marker
BENDS = {"quick": [(2.0, 0)], "normal": [(1.5, 0), (1.5, 1), (2.0, 0), (2.0, 1)],
         "thorough": [(b, m) for b in (1.0, 1.5, 1.75, 2.0, 2.25) for m in (0, 1)]}
NECKS = [(0.8, 0), (1.0, 0)]  # the same for a closed body with a raised neck
TURNED = 0.4  # radians: a piece bends when its middle line turns more than this (``_turned``)
WORTH = 0.94  # short rows make a pattern harder to follow: they have to cost this much less than none


def starts(surf: Surface, gauge: Gauge, seed: int | None = None, extra=(), out_of=None) -> list[int]:
    """Where a crocheter could start this piece: a closed one at either end of its long axis (a magic ring,
    or a foundation chain when it is clearly wider than it is deep), an arm or a leg at its tip or
    under its foot (``out_of``: the direction out of its open end)."""
    if seed is not None:
        out = [int(seed)]
        if surf.opening is not None and out_of is not None:
            out += [s for s in sole_candidates(surf, gauge, out_of) if s not in out]
        return out
    ends = seed_candidates(surf, 4 * gauge.stitch_h_cm)
    return ends[:2] + [int(s) for s in extra if s not in ends[:2]] + oval_candidates(surf, gauge)


def slanted_end(res: GeoResult, target: GeoTarget, kw: dict) -> GeoResult:
    """A part that leaves the body at an angle: the same part with taller stitches or pairs of short rows on one
    side of its last rounds, so that its end lies along the body. The kind, how much of it, and how many rounds
    are left out for it, are what brings the part closest to the model when it is held at its seam only. A part
    that lies along the body can be sewn on flat instead."""
    p, h, w = res.plan, target.gauge.stitch_h_cm, target.gauge.stitch_w_cm

    def reach(points, flat=0.0):
        """How far each edge stitch is from the body along the part, in rounds; whether it is sewn on flat."""
        rim = points[-1]
        way = rim.mean(axis=0) - points[max(0, len(points) - 1 - max(2, len(points) // 3))].mean(axis=0)
        way /= max(np.linalg.norm(way), 1e-9)
        seam, line = seam_on(rim, way, target.surf.onto, w, flat)
        return (seam - rim) @ way / h, line

    far, _ = reach(p.points)
    if np.ptp(far) < 0.4:
        return res
    best, least, made = None, np.inf, None

    def consider(q, cut=None, rounds=0, flat=0.0) -> bool:
        """``cut``: how much longer (in rounds) the part gets at each edge stitch, over its last ``rounds``."""
        nonlocal best, least, made
        tall = q if cut is None else replace(q, keys=_taller(q, cut, rounds))
        r = evaluate(target, tall, sewn=True, flat=flat, spacing="uniform", step=res.step, **kw)
        c = cost(r, target.surf)
        if c < least:
            best, least, made = r, c, (q, np.zeros(q.counts[-1]) if cut is None else cut, rounds, flat)
            return True
        return False

    def shorter(q, less, own):
        """Without the last ``less`` rounds, and without short rows in the ``own`` rounds before those."""
        n = len(q.counts) - less
        return replace(q, counts=q.counts[:n], levels=q.levels[:n], points=q.points[:n], keys=q.keys[:n - 1],
                       turns=tuple(t for t in q.turns if t[0] < n - own))

    room = max(1, len(p.counts) // 3)
    slope = min(float(np.ptp(far)), 5.0)
    consider(p)
    if reach(p.points, FLAT)[1]:
        consider(p, flat=FLAT)  # its end pressed flat and sewn on in a line
    drop = round(slope / 2)
    for rounds in {int(np.ceil(slope)), int(np.ceil(slope)) + 1}:
        for less in {max(drop - 1, 0), drop, drop + 1}:
            if rounds <= room and len(p.counts) - less >= rounds + 3:
                q = shorter(p, less, rounds)
                consider(q, reach(q.points)[0], rounds)
    if slope >= 1.0:
        for bend in (1.5, 2.0) if p.turns else (0.0,):  # the round marker opposite the long side
            ways = [write_rounds(target, p.levels, p.counts, chain=p.chain, bend=bend, marker=m / 24) for m in range(24)]
            turned = min(ways, key=lambda q: abs(_long_side(reach(q.points)[0]) - 0.5))
            for pairs in range(1, int(slope / 2) + 2):
                for less in {pairs - 1, pairs, pairs + 1}:
                    if len(p.counts) - less >= 2 * pairs + 3:
                        q = shorter(turned, less, 1 + 2 * pairs)
                        consider(replace(q, turns=q.turns + _wedge(q, reach(q.points)[0], pairs)))
    if best is None:
        return res
    step = 1.0
    for _ in range(5):  # what is left to correct, now that it is known where the part points
        q, cut, rounds, flat = made
        cut = cut + step * _off(best) / h
        rounds = max(rounds, int(np.ceil(np.ptp(cut))), 1)
        if flat or not 0.2 < step < 4 or rounds > room:
            break
        if _taller(q, cut, rounds) == best.plan.keys:
            step *= 1.5
        else:
            step = 1.0 if consider(q, cut, rounds) else step / 2
    best.gauge, best.history, best.method = res.gauge, res.history, res.method
    return best


def _off(r: GeoResult) -> np.ndarray:
    """How much longer (cm) a sewn part should be at each edge stitch to point the way it does in the model."""
    rim = r.aligned[r.sim.rounds[-1]]
    c = rim.mean(axis=0)
    is_, want = (sum(x.mean(axis=0) - rows[-1].mean(axis=0) for x in rows)
                 for rows in ([r.aligned[k] for k in r.sim.rounds], r.plan.points))
    turn = want / np.linalg.norm(want) - is_ / np.linalg.norm(is_)
    return -(rim - c) @ turn


def _long_side(far: np.ndarray) -> float:
    """How far round the edge (0 to 1) the body is furthest."""
    a = 2 * np.pi * np.arange(len(far)) / len(far)
    return float(np.arctan2((far * np.sin(a)).sum(), (far * np.cos(a)).sum()) / (2 * np.pi) % 1.0)


def _taller(p: GeoPlan, far: np.ndarray, rounds: int) -> list[list[str]]:
    """The stitches of ``p`` with half double and double crochets in the last ``rounds`` rounds, on the side
    where the body is furthest (``far``: in rounds)."""
    keys = [list(k) for k in p.keys]
    for i in range(len(p.counts) - rounds, len(p.counts)):
        n = p.counts[i]
        f = np.interp(np.arange(n) / n, np.arange(len(far) + 1) / len(far), np.r_[far, far[0]])
        kinds = height_runs(1 + np.clip((f - f.min()) / rounds, 0, 1))
        m, new = 0, []
        for k in keys[i - 1]:
            new.append(kinds[m] if k == "sc" else k)
            m += 2 if k == "inc" else 1
        if sum(k in ("hdc", "dc") for k in new) > 1:
            keys[i - 1] = new
    return keys


def _wedge(p: GeoPlan, far: np.ndarray, pairs: int) -> tuple:
    """``pairs`` of short rows in every other of the last rounds, on the side where the body is furthest."""
    out = []
    for j in range(pairs):
        i = len(p.counts) - 2 - 2 * (pairs - 1 - j)
        n = p.counts[i]
        f = np.interp(np.arange(n) / n, np.arange(len(far) + 1) / len(far), np.r_[far, far[0]])
        wide = f > f.min() + np.ptp(f) * (2 * (pairs - 1 - j) + 1) / (2 * pairs)
        width = int(np.clip(wide.sum(), 3, 0.65 * n))
        ends = np.r_[0, np.cumsum([2 if k == "inc" else 1 for k in p.keys[i - 1]])]
        after = int(ends[ends <= min(n - 1, round(_long_side(far) * n + width / 2))][-1])
        out.append((i, ShortRows(after, min(width, after))))
    return tuple(out)


def _turned(target: GeoTarget) -> float:
    """How much the middle line of a piece turns between any two stretches of it (radians): about 0 for an
    egg, however oval, and half a radian and more for a body with a raised neck."""
    c = np.array([resample_loop(target.loop(lv), 32).mean(axis=0) for lv in np.linspace(0.15, 0.85, 16) * target.D])
    way = c[5:] - c[:-5]
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    return float(np.arccos(np.clip(way @ way.T, -1, 1)).max())


def _grow_job(args):
    """Worker: one start, one way to lay the rounds. Returns the result, its ``cost`` and whether the piece
    bends enough for short rows from this start; None when the rounds split or do not bend after all."""
    surf, seed, gauge, hand, rounds, bend, passes, multiple, kw, fabric = args
    live._reset_worker()
    t = _target(surf, seed, gauge, hand, rounds)
    if t.branches:
        return None
    with _use_fabric(fabric):
        r = grow(t, passes=passes, multiple=multiple, bend=bend[0], marker=bend[1], **kw)
    if r is None:
        return None
    r.gauge = gauge
    c = cost(r, surf)
    bends = not bend[0] and _turned(t) > TURNED and bool(
        _markers(t, Wanted.first(t, kw["target_strain"]), multiple=multiple, bend=2.0 if t.open else 1.0))
    r.target = None  # the caller has the surface; keep the result small
    live.flush()
    return r, c, bends


def make_piece(surf: Surface, gauge: Gauge, *, method: str = "auto", iterations: int = 10, spacing: str = "auto",
               stitches: str = "sc", out_of=None, **kw) -> GeoResult:
    """The pattern of one piece: written row by row (``row_by_row``), or found by the search that came before
    it (``geodesic3d.make_geodesic``) with ``method="geodesic"``, for what only that can do (taller stitches
    in places, rounds closer together where the model curves), and when no start works row by row."""
    if method != "geodesic" and stitches == "sc" and spacing != "curvature":
        made = row_by_row(surf, gauge, out_of=out_of, **kw)
        if made is not None:
            return made
    return make_geodesic(surf, gauge, iterations=iterations, spacing=spacing, stitches=stitches, **kw)


def row_by_row(surf: Surface, gauge: Gauge, *, name: str = "Amigurumi", terms: Terms = Terms.US,
               seed: int | None = None, step: str | int = "auto", effort: str = "normal", hand: str = "right",
               target_strain: float = 0.05, compression: float = 0.5, log=None, coords=None,
               jobs: int | None = None, extra_cost=None, extra_seeds=(), out_of=None) -> GeoResult | None:
    """The pattern of one piece, written row by row from each place it could be started, keeping the one
    that comes out closest, smoothest and easiest to follow (``cost``). None when the rounds would split
    from every start. ``step``: 6 for rounds that are all multiples of 6. The rest is as in
    ``geodesic3d.make_geodesic``."""
    from . import simulate as S
    from .fabric3d import current_material
    from .parallel import pmap

    say = log or (lambda *_: None)
    where = (lambda p: _fmt(coords(p))) if coords else _fmt
    kw = dict(name=name, terms=terms, target_strain=target_strain, compression=compression)
    fabric = dict(S.FABRIC), current_material()
    live.begin(model=(surf.V, surf.F), axes=surf.principal_axes()[1], piece=name)
    seeds = starts(surf, gauge, seed, extra_seeds, out_of)
    multiple = 1 if step == "auto" else int(step)
    tried, good, sims = [], [], 0

    def attempt(ways) -> list[int]:
        """Try every (start, lines, bend) and note how it went. Returns the starts it bends from."""
        nonlocal sims
        live.expect(len(ways) * PASSES[effort])
        work = [(surf, s, gauge, hand, lines, bend, PASSES[effort], multiple, kw, fabric) for s, lines, bend in ways]
        bent = []
        for (s, lines, bend), d in zip(ways, pmap(_grow_job, work, jobs)):
            label = f"{start_label(surf, s, where)}, {'even' if lines == 'even' else 'square'} rounds"
            if d is None:
                if not bend[0]:
                    tried.append(f"{label}: the rounds split in two (branches), skipped")
                continue
            r, c, bends = d
            r.target = surf
            r.method = "rows"
            sims += len(r.history)
            if bends and s not in bent:
                bent.append(s)
            extra = extra_cost(r.plan) if extra_cost else 0.0
            if r.plan.turns:
                label += f", {len(r.plan.turns)} pair(s) of short rows"
            tried.append(f"{label}: {len(r.history)} simulations, score {r.fit.score:.4f}, with its looks {c:.4f}"
                         + (f" + {extra:.3f} for colour changes" if extra_cost else ""))
            good.append(((c + extra) / (WORTH if r.plan.turns else 1), r))
        return bent

    straight = (0.0, 0)
    both = ("even", "distance")
    say(f"writing it row by row from {len(seeds)} start point(s)")
    bent = attempt([(s, lines, straight) for s in seeds for lines in (both if surf.opening is not None else both[:1])])
    if not good and seed is None:  # split from both ends: from the sides, then
        bent = attempt([(s, lines, straight) for s in seed_candidates(surf, 4 * gauge.stitch_h_cm) for lines in both])
    if bent and not extra_cost and not live.stopped():  # (colours are placed on whole rounds)
        say("it bends: trying short rows on the outside of the bend")
        ways = BENDS[effort]
        if surf.opening is None:  # a big piece: only from a magic ring at either end
            ways, bent = NECKS, [s for s in bent if s >= 0] or bent[:2]
        attempt([(s, "even", bend) for s in bent for bend in ways])
    if not good:
        return None
    best = min(good, key=lambda z: z[0])[1]
    if trial.WEDGE and surf.opening is not None and surf.onto is not None:
        best = slanted_end(best, target_of(best, hand), kw)
    best.tried, best.sims_total = tried, sims
    say(f"{len(best.counts)} rounds, score {best.fit.score:.4f} ({sims} simulations)")
    return finalize(best, target_of(best, hand), where)
