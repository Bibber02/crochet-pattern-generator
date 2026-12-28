"""Amigurumi from any closed 3D model: rounds along geodesic distance (the AmiGo approach).

1. Pick a start point (the magic ring) and compute the distance over the surface from it.
2. Each round runs along a line of equal distance. Rounds are one stitch height apart,
   measured either along the surface ("uniform") or as the straight distance a stitch
   spans ("curvature": rounds sit further apart along the surface where it bends sharply).
3. Each round's stitch count is its length / stitch width.
4. Project the next round onto the last one to estimate where to increase and decrease.
5. The pattern is simulated (stuffed), compared with the model in 3D, and corrected until it
   stops improving. After choosing counts, use the fabric's shear to refine where each
   round grows and shrinks (shaping3d).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .amigurumi import Fit, _feasible, _with_notes
from .chart2d import Gauge
from .checker import check, errors
from .compare3d import ModelIndex, measure, surface_fit
from .compress import compress
from . import live
from .fabric3d import current_material, use_material
from .mesh3d import Surface, loop_length, project_on_loop, resample_loop
from .pattern import Op, Pattern, Row, RowKind, ShortRows, oval_start
from .rounds import GOLDEN, plan_round
from .simulate import SimResult, simulate
from .stitches import Terms


# ------------------------------------------------------------------ the target seen from one start point

MIN_PART_STITCHES = 6  # the smallest round that can be crocheted: 6 sc in a magic ring


def oval_seed(surf: Surface, chain) -> int:
    """A start for ``GeoTarget`` that is a foundation chain lying along the surface through the
    vertices ``chain`` (an oval start) rather than one point (a magic ring): a negative number,
    kept with the surface so it works in other processes too."""
    ovals = surf.__dict__.setdefault("ovals", [])
    key = tuple(int(v) for v in chain)
    if key not in ovals:
        ovals.append(key)
    return -1 - ovals.index(key)


def start_vertex(surf: Surface, seed: int) -> int:
    """The vertex a start stands for: the magic ring's, or the middle of an oval start's chain."""
    if seed >= 0:
        return int(seed)
    chain = surf.ovals[-1 - seed]
    return int(chain[len(chain) // 2])


def square_rounds(surf: Surface, start, phi: np.ndarray, D: float, beyond: np.ndarray | None = None) -> np.ndarray:
    """For a part worked from its tip and left open at ``D`` (an arm, a leg): rounds square to the
    part rather than at equal distance from its tip. Distance lines from the tip of a bent leg
    (from the toe, round the ankle) cross the shin at a slant, and a pattern that follows them
    has to put an increase on one side and a decrease on the other in round after round, which
    makes the leg come out crooked. The lines of the smooth function that is 0 at the start and
    1 at the open edge run square to the shin, turn at the ankle, and end along the edge.

    ``phi``: the distance from the start; the result keeps its units (cm along the part): each
    line gets the mean distance of its points, and the edge stays at ``D``. ``beyond``: the
    vertices past the open edge (its cap); by default those ``D`` or further from the start."""
    if beyond is None:
        beyond = np.nonzero(phi >= D)[0]
    beyond = np.setdiff1d(np.asarray(beyond, dtype=np.int64), np.atleast_1d(start))
    if len(beyond) == 0:
        return phi
    u = surf.harmonic(start, beyond)
    if not np.isfinite(u).all():
        return phi  # (a part of the mesh that the start does not reach: keep the distance lines)
    inner = phi < D
    # the mean distance of each line, made to grow along the part
    edges = np.unique(np.quantile(u[inner], np.linspace(0, 1, 201)))
    which = np.clip(np.searchsorted(edges, u[inner], side="right") - 1, 0, len(edges) - 2)
    cnt = np.bincount(which, minlength=len(edges) - 1)
    ok = cnt > 0
    mid = (np.bincount(which, u[inner], minlength=len(edges) - 1)[ok] / cnt[ok])
    mean = (np.bincount(which, phi[inner], minlength=len(edges) - 1)[ok] / cnt[ok])
    mean = np.maximum.accumulate(mean)
    grid_u, grid_d = np.r_[0.0, mid, 1.0], np.r_[0.0, mean, mean[-1]]
    grid_d = grid_d * (D / max(grid_d[-1], 1e-12))
    out = np.interp(u, grid_u, grid_d)
    # round the tip itself the rounds are rings round the magic ring, as distance lines are: lines
    # of the smooth field bunch up close to a single start point, and the first rounds would be
    # too short and leave a point at the tip. Blend over about the part's own radius.
    edge = surf.level_loops(out, D * (1 - 1e-6))
    if edge:
        R = max(loop_length(e) for e in edge) / (2 * np.pi)
        w = np.clip((phi - 0.25 * R) / (0.75 * R), 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        out = np.where(phi < D, (1 - w) * np.minimum(phi, D) + w * out, out)
    # the cap stays beyond the edge, its rim on it
    out[beyond] = D + np.maximum(phi[beyond] - phi[beyond].min(), 0.0)
    out[np.atleast_1d(start)] = 0.0
    return out if np.isfinite(out).all() else phi


def even_rounds(surf: Surface, phi: np.ndarray, back: np.ndarray, D: float) -> np.ndarray:
    """Rounds that start as rings round the start and arrive all together at the end: the far point of
    a closed piece, or the edge of an open one (``back``: the distance from there; ``D``: how far it
    is from the start).

    Lines at equal distance from the start (``phi``) are what crocheted rounds follow, but they arrive
    together only on a round, straight piece. On an egg that is wider than it is deep the last ones are
    long slits, and nobody closes a toy along a slit; on a bent leg they reach the edge at a slant. So
    towards the end these lines are more and more those at equal distance from *it*, with the difference
    spread over the whole piece, where it is a few percent of a row. The result is in cm along the
    piece: each round one mean row further than the last."""
    t = phi / np.maximum(phi + back, 1e-9)
    w = t * t * (3 - 2 * t)
    return in_cm(surf, (1 - w) * phi + w * (D - back))


def in_cm(surf: Surface, f: np.ndarray, k: int = 160) -> np.ndarray:
    """``f`` with its lines relabelled by how far along the piece they are: the mean gap between two lines
    is the area between them over their length."""
    lo, hi = float(f.min()), float(f.max())
    area = np.bincount(surf.F.ravel(), np.repeat(surf.face_areas / 3, 3), len(f))
    order = np.argsort(f)
    below = np.cumsum(area[order])
    c = np.linspace(lo, hi, k + 1)
    A = np.interp(c, f[order], below)
    mid = 0.5 * (c[1:] + c[:-1])
    L = np.array([sum(map(loop_length, surf.level_loops(f, m))) for m in mid])
    even = np.diff(c)
    gap = np.clip(np.diff(A) / np.maximum(L, 1e-9), 0.5 * even, 2.0 * even)
    # at the two ends the lines are rings round a point, and the mesh too coarse to measure them
    ends = (mid < c[0] + 0.04 * (hi - lo)) | (mid > c[-1] - 0.04 * (hi - lo))
    return np.interp(f, c, np.r_[0.0, np.cumsum(np.where(ends, even, gap))])


class GeoTarget:
    """Distance field and distance lines of a surface from one start: a vertex (the magic ring),
    or a line of vertices (the foundation chain of an oval start, see ``oval_seed``). ``rounds``: which
    lines the rounds follow, "distance" (from the start; square to the part on one that is left open,
    see ``square_rounds``) or "even" (``even_rounds``)."""

    def __init__(self, surf: Surface, seed: int, gauge: Gauge, hand: str = "right", rounds: str = "distance"):
        self.surf, self.seed, self.gauge, self.hand, self.rounds = surf, int(seed), gauge, hand, rounds
        self.chain = np.asarray(surf.ovals[-1 - self.seed]) if self.seed < 0 else None
        self.vertex = start_vertex(surf, self.seed)
        self.phi = surf.geodesic(self.chain if self.chain is not None else self.seed)
        self.top = int(np.argmax(self.phi))
        self.open = surf.opening is not None  # left open at the end, to be sewn on
        self.D = float(self.phi[self.top]) if not self.open else min(float(surf.opening), 0.98 * float(self.phi[self.top]))
        if self.open:
            hidden = getattr(surf, "hidden", None)  # the cap over the open edge, if it is marked
            cap = np.unique(surf.F[hidden]) if hidden is not None and np.any(hidden) else None
        if rounds == "even":
            self._even(cap if self.open else None)
        elif self.open:
            self.phi = square_rounds(surf, self.chain if self.chain is not None else [self.seed],
                                     self.phi, self.D, cap)
        h = self.gauge.stitch_h_cm
        k = max(80, int(np.ceil(self.D / (h / 4))))
        self.fine = np.linspace(0, self.D, k + 1)[1:-1]
        self.lengths = np.zeros(len(self.fine))
        self.n_loops = np.zeros(len(self.fine), dtype=int)
        self.small_parts: list[np.ndarray] = []  # centres of side loops too small to be a piece
        self._pts: list[np.ndarray] = []
        for i, lv in enumerate(self.fine):
            loops = self._loops(lv)
            # a side loop counts as a branch only if it could be crocheted: at least 6 stitches round.
            # Smaller ones (a nose, a tail tip) are left out by the rounds, with a note.
            big = [p for p in loops if loop_length(p) >= MIN_PART_STITCHES * gauge.stitch_w_cm]
            self.n_loops[i] = len(big)
            if len(loops) > len(big) and big:
                main_len = max(loop_length(p) for p in big)
                self.small_parts += [p.mean(axis=0) for p in loops
                                     if 2.5 * gauge.stitch_w_cm <= loop_length(p) < MIN_PART_STITCHES * gauge.stitch_w_cm
                                     and loop_length(p) < main_len]
            main = max(loops, key=loop_length) if loops else None
            self.lengths[i] = loop_length(main) if main is not None else 0.0
            self._pts.append(resample_loop(main, 48) if main is not None else surf.V[[self.top]])
        # where the rounds end: the far point, or the edge that is sewn on
        self.end_pts = resample_loop(self.loop(self.D), 48) if self.open else surf.V[[self.top]]
        self.end_length = loop_length(self.end_pts) if self.open else 0.0

    def _even(self, cap) -> None:
        if not self.open:
            self.phi = even_rounds(self.surf, self.phi, self.surf.geodesic(self.top), self.D)
            self.top = int(np.argmax(self.phi))
            self.D = float(self.phi[self.top])
            return
        beyond = np.zeros(len(self.phi), dtype=bool)
        beyond[cap if cap is not None else np.flatnonzero(self.phi >= self.D)] = True
        edge = np.unique(self.surf.F[beyond[self.surf.F].any(axis=1) & ~beyond[self.surf.F].all(axis=1)])
        edge = edge[beyond[edge]]
        if len(edge) < 3:
            return
        back = self.surf.geodesic(edge)
        phi = np.where(beyond, 0.0, even_rounds(self.surf, self.phi, back, float(self.phi[edge].mean())))
        self.D = float(phi.max()) + 1e-6
        phi[beyond] = self.D + back[beyond]  # the cap stays beyond the edge, its rim on it
        phi[edge] = self.D
        self.phi = phi

    @property
    def end(self) -> np.ndarray:
        return self.end_pts.mean(axis=0)

    @property
    def start_pts(self) -> np.ndarray:
        """Where the rounds start: the magic ring's point, or the chain's points in the order made."""
        chain = getattr(self, "chain", None)  # (set up by hand in some tests: a magic ring at ``seed``)
        return self.surf.V[chain] if chain is not None else self.surf.V[[getattr(self, "vertex", self.seed)]]

    @property
    def start(self) -> np.ndarray:
        return self.start_pts.mean(axis=0)

    @property
    def chain_cm(self) -> float:
        """How long the foundation chain is (0 for a magic ring)."""
        if self.chain is None:
            return 0.0
        return float(np.linalg.norm(np.diff(self.start_pts, axis=0), axis=1).sum())

    def chain_stitches(self, step: int = 1) -> int:
        """Chain stitches to make, so the chain is as long as the model's: round 1 around it then
        has ``2 n + 2`` stitches, which for ``step`` 6 is kept a multiple of 6."""
        n = max(2, int(round(self.chain_cm / self.gauge.stitch_w_cm)) + 1)
        if step == 6:
            n = max(2, 3 * int(round((n - 2) / 3)) + 2)
        return n

    def chain_points(self, n: int) -> np.ndarray:
        """``n`` chain stitches spread evenly along the chain, in the order made."""
        P = self.start_pts
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        t = np.linspace(0, s[-1], n)
        return np.column_stack([np.interp(t, s, P[:, k]) for k in range(3)])

    @property
    def branches(self) -> bool:
        return bool((self.n_loops > 1).any())

    def branch_levels(self) -> np.ndarray:
        return self.fine[self.n_loops > 1]

    def _loops(self, level: float) -> list[np.ndarray]:
        loops = self.surf.level_loops(self.phi, level)
        return [p[::-1].copy() for p in loops] if self.hand == "left" else loops

    def loop(self, level: float) -> np.ndarray:
        """The distance line at ``level`` (the longest, if there are more). A search asks for
        almost the same lines again and again, so they are kept, to within 1% of a stitch."""
        grain = 0.01 * self.gauge.stitch_h_cm
        key = int(round(level / grain))
        cache = self.__dict__.setdefault("_loop_cache", {})
        if key not in cache:
            loops = self._loops(max(key * grain, 1e-6) if self.open else
                                min(max(key * grain, 1e-6), self.D * (1 - 1e-9)))
            if not loops:
                raise ValueError(f"no surface at distance {level:.2f} cm from the start")
            cache[key] = max(loops, key=loop_length)
        return cache[key]

    def length_at(self, level) -> np.ndarray:
        return np.interp(level, np.r_[0.0, self.fine, self.D], np.r_[0.0, self.lengths, self.end_length])

    def _chord(self, a_pts: np.ndarray, k: int) -> float:
        """Mean straight distance from the fine distance line ``k`` to the points ``a_pts``."""
        return float(cKDTree(a_pts).query(self._pts[k])[0].mean())

    def levels(self, step_cm: float, spacing: str) -> np.ndarray:
        """Distances (from the start) of the rounds. The last is one step from the far end, or on the
        edge itself for a piece that is left open."""
        key = (round(step_cm, 9), spacing)
        cache = self.__dict__.setdefault("_levels", {})
        if key not in cache:
            cache[key] = self._levels_uncached(step_cm, spacing)
        return cache[key].copy()

    def _levels_uncached(self, step_cm: float, spacing: str) -> np.ndarray:
        if spacing == "uniform":
            n = max(3, int(round(self.D / step_cm)))
            return self.D / n * np.arange(1, n + 1 if self.open else n)
        # "curvature": walk from the start; each round is one straight stitch-height from the last.
        fine_pts = [self.start_pts] + self._pts + [self.end_pts]
        grid = np.r_[0.0, self.fine, self.D]

        trees: dict[int, cKDTree] = self.__dict__.setdefault("_trees", {})
        memo: dict[tuple[int, int], float] = self.__dict__.setdefault("_chords", {})

        def chord(k: int, j: int) -> float:  # mean straight distance from line k to line j
            if (k, j) not in memo:
                if k not in trees:
                    trees[k] = cKDTree(fine_pts[k])
                memo[(k, j)] = float(trees[k].query(fine_pts[j])[0].mean())
            return memo[(k, j)]

        last = len(grid) - 1

        def walk(c: float) -> tuple[list[float], float]:
            out, k, steps = [], 0, 0.0
            while True:
                j, prev, d_prev = k + 1, k, 0.0
                while j < len(grid):
                    d = chord(k, j)
                    if d >= c:
                        break
                    prev, d_prev = j, d
                    j += 1
                if j >= len(grid):  # the far end is less than one step away
                    return out, steps + chord(k, last) / c
                d_j = chord(k, j)
                t = (c - d_prev) / max(d_j - d_prev, 1e-12)
                lv = grid[prev] + t * (grid[j] - grid[prev])
                out.append(lv)
                steps += 1
                # Move on to the nearer line, but always forward: where two neighbouring lines are
                # more than a step apart (the main loop jumps, e.g. from a leg to the body), staying
                # on the same line would add rounds there for ever.
                k = j if (t > 0.5 or prev == k) else prev

        _, total = walk(step_cm)
        gaps = max(3, int(round(total)))
        lo, hi = step_cm * 0.5, step_cm * 2.0
        for _ in range(30):  # find the step that fits exactly ``gaps`` steps
            mid = 0.5 * (lo + hi)
            if walk(mid)[1] > gaps:
                lo = mid
            else:
                hi = mid
        lv, _ = walk(0.5 * (lo + hi))
        lv = [x for x in lv if x < self.D][: gaps - 1]
        return np.array(lv + [self.D] if self.open else lv)


# ------------------------------------------------------------------ one pattern from one set of settings

@dataclass
class GeoPlan:
    counts: list[int]
    levels: np.ndarray
    points: list[np.ndarray]  # stitch positions per round, in working order
    keys: list[list[str]]  # stitches of each round after the first
    path_len: float  # sum of straight distances between rounds, start to end
    row_scale: float = 1.0
    turns: tuple[tuple[int, ShortRows], ...] = ()  # zero-based round and insert
    chain: int = 0  # an oval start: chain stitches (round 1 goes round them); 0 for a magic ring


def place_stitches(n_below: int, n_out: int, x: np.ndarray, phase: float = 0.0,
                   uneven: float = 0.15) -> list[str]:
    """Increases/decreases that turn ``n_below`` stitches into ``n_out``, placed where the new
    round's stitches crowd (``x``: each new stitch's position measured along the round
    below, in stitches). ``phase`` in [-0.5, 0.5) staggers rounds so shaping does not stack."""
    if not (n_below + 1) // 2 <= n_out <= 2 * n_below:
        raise ValueError(f"cannot go from {n_below} to {n_out} stitches in one round")
    # A projection can cross the round marker in either direction. A running
    # maximum here would gather the whole round at a single bad projection.
    # Deposit each stitch between its two neighbours on the circle instead.
    xs = np.asarray(x, float) % n_below
    left = np.floor(xs).astype(int)
    f = xs - left
    rho = (np.bincount(left % n_below, 1 - f, minlength=n_below)
           + np.bincount((left + 1) % n_below, f, minlength=n_below))
    # keep only the broad trend (one side of the piece growing faster than the other);
    # stitch-to-stitch wobble comes from the mesh, not the shape
    k = np.arange(n_below)
    width = max(1.0, n_below / 12)
    dist = np.minimum(k, n_below - k)
    kern = np.exp(-0.5 * (dist / width) ** 2)
    rho = np.real(np.fft.ifft(np.fft.fft(rho) * np.fft.fft(kern / kern.sum())))
    rho = np.maximum(rho, 0)
    rho *= n_out / max(rho.sum(), 1e-12)
    if np.abs(rho / rho.mean() - 1).max() < uneven:
        # the round grows evenly all the way round: use the regular, easy-to-read spacing
        return plan_round(n_below, n_out, phase + 0.5)
    F = np.r_[0.0, np.cumsum(rho)]
    out: list[str] = []
    xb, y = 0, 0
    while xb < n_below:
        best, best_cost = None, None
        for key, dx, dy in (("sc", 1, 1), ("inc", 1, 2), ("dec", 2, 1)):
            x2, y2 = xb + dx, y + dy
            if x2 > n_below:
                continue
            B, R = n_below - x2, n_out - y2
            if B == 0:
                if R != 0:
                    continue
            elif not ((B + 1) // 2 <= R <= 2 * B):
                continue
            cost = abs(y2 + phase - F[x2]) + (0.0 if key == "sc" else 0.01)
            if best_cost is None or cost < best_cost:
                best, best_cost = (key, dx, dy), cost
        key, dx, dy = best
        out.append(key)
        xb, y = xb + dx, y + dy
    return out


def plan(target: GeoTarget, *, row_scale: float = 1.0, correction=None, step: int = 1,
         spacing: str = "uniform", counts: list[int] | None = None) -> GeoPlan:
    """Rounds, counts, stitch positions and shaping. ``counts`` overrides the stitch counts
    (one per round at this spacing; used by searches that change counts directly)."""
    g = target.gauge
    levels = target.levels(g.stitch_h_cm * row_scale, spacing)
    loops = [target.loop(lv) for lv in levels]
    u = levels / target.D
    want = np.array([loop_length(p) for p in loops]) / g.stitch_w_cm
    base = want.copy()
    if correction is not None:
        want = want * correction(u)
    chain = target.chain_stitches(step) if target.chain is not None else 0
    first = 2 * chain + 2 if chain else None
    if counts is None:
        counts = _feasible(want, step)
    elif len(counts) != len(levels):
        raise ValueError("counts do not match the number of rounds")
    else:
        counts = list(counts)
    counts = plausible(counts, base, step, closed=not target.open, first=first)
    if chain:  # round 1 starts at the chain's last stitch (sc in the 2nd ch from the hook)
        ref = target.start_pts[-1]
    else:  # where the seam (first stitch of each round) runs: start on the side of the second axis
        _, axes = target.surf.principal_axes()
        ref = target.start + 1e3 * axes[1]
    points = [resample_loop(loops[0], counts[0], start=loops[0][np.argmin(np.linalg.norm(loops[0] - ref, axis=1))])]
    keys: list[list[str]] = []
    for i in range(1, len(counts)):
        pts = resample_loop(loops[i], counts[i], start=points[-1][0])
        below = loops[i - 1]
        L = loop_length(below)
        s0 = project_on_loop(below, points[-1][:1])[0]
        s = project_on_loop(below, pts)
        x = ((s - s0) % L) / L * counts[i - 1]
        phase = ((i * GOLDEN) % 1.0) - 0.5
        keys.append(place_stitches(counts[i - 1], counts[i], x, phase))
        points.append(pts)
    seq = [target.start_pts] + points + ([] if target.open else [target.end[None]])
    path = sum(float(cKDTree(a).query(b)[0].mean()) for a, b in zip(seq, seq[1:]))
    return GeoPlan(counts, levels, points, keys, path, row_scale, chain=chain)


# A round's stitch count stays within these factors of the model's own circumference there (in
# stitches). The simulator lets extra fabric bunch up cheaply, so an optimizer can find patterns
# that ruffle (many more stitches than the circumference) or pull tight (far fewer) and still
# score well; real crochet looks wrong long before that. Stuffing stretches stitches about 5%.
COUNT_BAND = (0.7, 1.25)
START_BAND = 0.9  # the lowest factor for the two rounds after a magic ring


def plausible(counts: list[int], circumference: np.ndarray, step: int = 1, closed: bool = False,
              first: int | None = None) -> list[int]:
    """Clamp counts to ``COUNT_BAND`` times the circumference (the first rounds may always
    make 6 and 12), keeping multiples of ``step`` and at most doubling or halving per round.
    ``closed``: the last rounds are pulled shut, where fabric to spare shows as a star of folds. A
    flat circle has 2 pi k stitches k rounds from its middle, and there is no room for more."""
    lo_f, hi_f = COUNT_BAND
    n = list(counts)
    q = max(step, 1)
    n[0] = first if first else q if q > 1 else int(min(max(n[0], 4), 10))  # the magic ring, or round an oval's chain
    for i in range(1, len(n)):
        c = circumference[i]
        if q == 1:
            lo = max(3, int(np.floor(lo_f * c)))
            if i <= 2 and not first:
                # just after a magic ring the round has to be about as long as the model's: a short one
                # pulls the tip into a point (a nub) that the rest of the fit hardly notices
                lo = max(lo, int(np.floor(START_BAND * c)))
            hi = max(int(np.ceil(hi_f * c)), 12 if i == 1 else 0, lo)
            if closed and i >= len(n) - 2:
                hi = max(6 if i == len(n) - 1 else 12, int(round(c)), lo)
            if closed and i >= len(n) - 3:
                hi = min(hi, int(round(2 * np.pi * (len(n) - i))))
                lo = min(lo, hi)
        else:  # multiples of q: those within 20% of the circumference, else the nearest one
            n[i] = int(round(n[i] / q)) * q
            lo, hi = int(np.ceil(0.8 * c / q)) * q, int(np.floor(1.2 * c / q)) * q
            if lo > hi:
                lo = hi = max(q, int(round(c / q)) * q)
            lo, hi = max(lo, q), max(hi, q, 12 if i == 1 else 0)
            if closed and i >= len(n) - 3:
                hi = min(hi, max(q, 6 * (len(n) - i) // q * q))
                lo = min(lo, hi)
        n[i] = int(min(max(n[i], lo), hi))
    # a dip or bump in the counts that the model's own circumference does not have is an
    # artefact of the search (the simulator lets it pass): level it out
    for _ in range(2):
        for i in range(1, len(n) - 1):
            c = circumference
            if n[i] < min(n[i - 1], n[i + 1]) and c[i] >= 0.97 * min(c[i - 1], c[i + 1]):
                n[i] = min(n[i - 1], n[i + 1])
            elif n[i] > max(n[i - 1], n[i + 1]) and c[i] <= 1.03 * max(c[i - 1], c[i + 1]):
                n[i] = max(n[i - 1], n[i + 1])
    # Work in units of q. At the closing end the previous rounds must also
    # fit: a forward pass alone can force the last round back over its limit.
    # Taper by at most one flat circle's growth per round, so an elongated
    # distance line cannot collapse straight from e.g. 32 to 19 stitches.
    if closed:
        taper = max(q, 6 // q * q)
        for i in range(len(n) - 2, -1, -1):
            n[i] = min(n[i], 2 * n[i + 1], n[i + 1] + taper)
    if first:
        n[0] = first
    for i in range(1, len(n)):
        least = -(-n[i - 1] // (2 * q)) * q
        n[i] = int(min(max(n[i], least), 2 * n[i - 1]))
    return n


def to_pattern(p: GeoPlan, name: str, terms: Terms, tidy: bool = True) -> Pattern:
    """``tidy``: with the repeats found, as it is written down. A search does not need that for the
    patterns it only simulates."""
    rows = [oval_start(p.chain) if p.chain else Row(RowKind.MAGIC_RING, (Op("sc", p.counts[0]),), p.counts[0])]
    turns = dict(p.turns)
    for i, (keys, n) in enumerate(zip(p.keys, p.counts[1:]), 1):
        rows.append(Row(RowKind.ROUND, compress([(k, None) for k in keys]) if tidy
                        else tuple(Op(k, 1) for k in keys), n, short=turns.get(i)))
    return Pattern(rows, name=name, terms=terms)


# ------------------------------------------------------------------ search and refine

@dataclass
class GeoResult:
    pattern: Pattern
    counts: list[int]
    sim: SimResult
    fit: Fit
    target: Surface
    seed: int
    spacing: str
    step: int
    aligned: np.ndarray  # simulated positions aligned to the model
    vdist: np.ndarray  # distance of each simulated point to the model, cm
    levels: np.ndarray
    phi: np.ndarray
    history: list[tuple[int, Fit]] = field(default_factory=list)
    tried: list[str] = field(default_factory=list)  # one line per candidate tried
    warnings: list[str] = field(default_factory=list)
    plan: GeoPlan | None = None
    sims_total: int = 0  # simulations run in the whole search
    state: tuple | None = None  # (corr_u, corr_v, row_scale) that produced it
    compression: float = 0.5  # the fabric setting it was simulated with
    gauge: Gauge | None = None
    rounds: str = "distance"  # which lines of the model its rounds follow (``GeoTarget``)
    method: str = "search"  # how it was found: "search" (``make_geodesic``) or "rows" (``grow3d``)


def target_of(res: GeoResult, hand: str = "right") -> GeoTarget:
    """The model as ``res`` was planned on it."""
    return _target(res.target, res.seed, res.gauge, hand, res.rounds)


def _sim_path(sim: SimResult) -> np.ndarray:
    """Distance along the simulated surface from the start to each round, and to the end (for an
    open piece the last round is the end)."""
    g = sim.graph
    x = sim.positions
    if g.chain:  # from the chain to the first round worked round it
        d = [float(np.mean([np.linalg.norm(x[s] - x[g.stitches[s].base[0]]) for s in g.rows[0]]))]
    else:
        d = [float(np.linalg.norm(x[g.rows[0]] - x[sim.bottom], axis=1).mean())]
    for row in g.rows[1:]:
        steps = [np.linalg.norm(x[s] - x[g.stitches[s].base[0]]) for s in row]
        d.append(d[-1] + float(np.mean(steps)))
    if sim.top is not None:
        d.append(d[-1] + float(np.linalg.norm(x[g.rows[-1]] - x[sim.top], axis=1).mean()))
    return np.array(d)


FLAT = 0.5  # a part that leaves the surface at less than 30 degrees has its end pressed flat and sewn on in a line


def seam_on(rim: np.ndarray, way: np.ndarray, onto, width: float, flat: float = FLAT) -> tuple[np.ndarray, bool]:
    """Where the stitches ``rim`` of an open edge are sewn onto the surface ``onto``: straight on in the
    direction ``way`` of the part, and as long round as the edge is (``width`` for each stitch). Also whether it is sewn on flat,
    along a line, and so can swing."""
    from .compare3d import to_mesh

    c, n = rim.mean(axis=0), len(rim)
    V, F = onto
    _, at, f = to_mesh(c[None], V, F, k=24)
    up = np.cross(V[F[f[0], 1]] - V[F[f[0], 0]], V[F[f[0], 2]] - V[F[f[0], 0]])
    up /= max(np.linalg.norm(up), 1e-12)
    if abs(up @ way) < flat:  # it lies along the surface: its end pressed flat and sewn on along a line
        along = np.cross(up, way)
        along /= np.linalg.norm(along)
        ang = np.unwrap(np.arctan2((rim - c) @ np.cross(along, way), (rim - c) @ along))
        turn = np.abs((ang - np.pi) % (2 * np.pi) - np.pi) / np.pi  # 0 at one end of the line, 1 at the other
        q = at[0] + ((0.5 - turn) * n * width / 2)[:, None] * along
        return to_mesh(q, V, F, k=24)[1], True
    for _ in range(4):
        _, at, _ = to_mesh(c[None], *onto, k=24)
        c = c + ((at[0] - c) @ way) * way
    _, q, _ = to_mesh(rim + (c - rim.mean(axis=0)), *onto, k=24)
    for _ in range(4):
        m = q.mean(axis=0)
        q = m + (q - m) * (n * width / max(loop_length(q), 1e-9))
        q = 0.25 * np.roll(q, 1, axis=0) + 0.5 * q + 0.25 * np.roll(q, -1, axis=0)
        _, q, _ = to_mesh(q, *onto, k=24)
    return q, False


def evaluate(target: GeoTarget, p: GeoPlan, *, name: str, terms: Terms, spacing: str, step: int,
             target_strain: float, compression: float, sewn: bool = False, flat: float = FLAT) -> GeoResult:
    """Simulate one plan and score it against the model. ``sewn``: held at its seam on the piece it is sewn onto,
    and scored where that puts it."""
    lines = getattr(target, "rounds", "distance")  # (a target may be set up by hand in a test)
    pattern = to_pattern(p, name, terms, tidy=False)
    seam = pull = None
    if sewn and target.open and target.surf.onto is not None:
        k = max(0, len(p.points) - 1 - max(2, len(p.points) // 3))
        way = p.points[-1].mean(axis=0) - p.points[k].mean(axis=0)
        way /= max(np.linalg.norm(way), 1e-9)
        seam, hangs = seam_on(p.points[-1], way, target.surf.onto, target.gauge.stitch_w_cm, flat)
        pull = -0.002 * way if hangs else None  # posed as in the model
    sim = simulate(pattern, target.gauge, closed=not target.open, target_strain=target_strain,
                   compression=compression, init=(p.points, start_points(target, p), target.end),
                   rim=(p.points[-1] if seam is None else seam) if target.open else None, seam=seam,
                   onto=None if seam is None else target.surf.onto, pull=pull)
    spread = np.ptp(sim.positions, axis=0).max() if len(sim.positions) else 0.0
    if not np.isfinite(sim.positions).all() or not spread < 20 * ModelIndex.of(target.surf).size:
        # the simulation blew up (a search can propose rest lengths the fabric cannot take): a
        # result no search keeps, rather than an error that stops the whole toy
        sim.positions = np.nan_to_num(sim.positions, posinf=0.0, neginf=0.0)
        sim.positions[np.abs(sim.positions) > 1e6] = 0.0
        sim.converged = False
        fit = Fit(1.0, 1.0, 1.0, 1.0, size_err=1.0)
        X, vd = sim.positions, np.zeros(len(sim.positions))
        return GeoResult(pattern, p.counts, sim, fit, target.surf, target.seed, spacing, step, X, vd,
                         p.levels, target.phi, plan=p, compression=compression, rounds=lines)
    if seam is not None:  # it is where it is: no lining up
        X = sim.positions
        fit, D = measure(ModelIndex.of(target.surf), X, sim.triangles)
        live.simulated(fit.score, X, sim.triangles)
        return GeoResult(pattern, p.counts, sim, fit, target.surf, target.seed, spacing, step, X, D.d_vert,
                         p.levels, target.phi, plan=p, compression=compression, rounds=lines)
    fit, X, vd = surface_fit(target.surf, sim, np.vstack(p.points))
    if target.open and target.surf.onto is not None:
        from .finish3d import seam_shift

        surf = target.surf
        if "parent_tree" not in surf._cache:
            V, F = surf.onto
            surf._cache["parent_tree"] = cKDTree(V[F].mean(axis=1))
        moved = seam_shift(X[sim.rounds[-1]], surf.onto, surf._cache["parent_tree"])
        fit.seam_err = seam_error(np.linalg.norm(moved), p.counts[-1], target.end_length,
                                  target.gauge.stitch_w_cm) / ModelIndex.of(surf).size
    live.simulated(fit.score, X, sim.triangles)
    return GeoResult(pattern, p.counts, sim, fit, target.surf, target.seed, spacing, step, X, vd,
                     p.levels, target.phi, plan=p, compression=compression, rounds=lines)


def start_points(target: GeoTarget, p: GeoPlan) -> np.ndarray:
    """Where the start lies on the model, for the simulation to begin from: the magic ring's point,
    or the plan's chain stitches along the chain."""
    return target.chain_points(p.chain) if p.chain else target.start


def round_slants(target: GeoTarget, p: GeoPlan) -> np.ndarray:
    """For each round after the first, how much higher it has to be on one side than on the other
    (in rows, smoothed over a sixth of the round): about 0 on a straight stretch, half a row and
    more where the piece bends (an ankle, an elbow)."""
    out = np.zeros(len(p.counts))
    for r in range(1, len(p.counts)):
        d = cKDTree(target.loop(p.levels[r - 1])).query(p.points[r])[0]
        k = max(1, len(d) // 6)
        sm = np.convolve(np.r_[d[-k:], d, d[:k]], np.ones(2 * k + 1) / (2 * k + 1), "valid")
        out[r] = (sm.max() - sm.min()) / target.gauge.stitch_h_cm
    return out


def plan_key(p: GeoPlan) -> tuple:
    return tuple(tuple(k) for k in p.keys) + (tuple(p.counts), p.turns, p.chain)


def seam_error(shift: float, stitches: int, length: float, width: float) -> float:
    """Cost in cm of seating the rim on the stuffed parent. Allow half
    a stitch of placement slack, and 10% ease or half a stitch around
    the join. Express excess circumference as an equivalent radius."""
    gap = max(0., shift - 0.5 * width)
    excess = max(0., abs(stitches * width - length) - max(0.1 * length, 0.5 * width))
    return float(gap + excess / (2 * np.pi))


def refine(target: GeoTarget, *, name: str, terms: Terms, step: int, spacing: str, iterations: int,
           target_strain: float, compression: float, start=None) -> GeoResult:
    """The correction rule: simulate, compare round lengths and overall length with the model,
    adjust, repeat; go back to the best and take smaller steps when a step makes things worse.
    ``start``: (corr_u, corr_v, row_scale) to begin from."""
    corr_u = np.linspace(0, 1, 41)
    corr_v = np.ones_like(corr_u)
    row_scale, damp = 1.0, 0.7
    if start is not None:
        corr_v = np.interp(corr_u, start[0], start[1])
        row_scale = start[2]
    kw = dict(name=name, terms=terms, spacing=spacing, step=step, target_strain=target_strain,
              compression=compression)
    best: GeoResult | None = None
    best_state = (corr_v.copy(), row_scale)
    history: list[tuple[int, Fit]] = []
    seen: set = set()
    for _ in range(max(1, iterations)):
        if live.stopped():
            if best is not None:
                break
            if start is not None:  # a restart inside an optimizer: it keeps its best so far
                raise live.Stopped
        p = plan(target, row_scale=row_scale, step=step, spacing=spacing,
                 correction=lambda x, v=corr_v: np.interp(x, corr_u, v))
        key = plan_key(p)
        if key in seen:  # the corrections no longer change the pattern: done
            break
        seen.add(key)
        res = evaluate(target, p, **kw)
        history.append((len(p.counts), res.fit))
        if best is None or res.fit.score < best.fit.score:
            best = res
            best.state = (corr_u, corr_v.copy(), row_scale)
            best_state = (corr_v.copy(), row_scale)
        else:
            corr_v, row_scale = best_state[0].copy(), best_state[1]
            damp *= 0.5
        p, sim = best.plan, best.sim
        # --- corrections from the (best) simulation
        x = sim.positions
        S = np.array([loop_length(x[row]) for row in sim.rounds])
        path = _sim_path(sim)
        u_sim = path[: len(S)] / path[-1]
        T = target.length_at(u_sim * target.D)
        ratio = np.clip(np.where(S > 1e-6, T / np.maximum(S, 1e-6), 1.0), 0.7, 1.4) ** damp
        u_plan = p.levels / target.D
        upd = np.interp(corr_u, u_plan, ratio)
        upd = np.convolve(np.r_[upd[0], upd[0], upd, upd[-1], upd[-1]], np.ones(5) / 5, mode="valid")
        corr_v = np.clip(corr_v * upd, 0.5, 2.0)
        row_scale *= float(np.clip(path[-1] / p.path_len, 0.8, 1.25)) ** damp
        # a piece that comes out too short or long overall (flattened shapes round out) needs more
        # or fewer rounds than the distance lines alone suggest
        row_scale *= float(np.clip(1 + best.fit.height_err, 0.8, 1.25)) ** (0.5 * damp)
    best.history = history
    return best


OVAL = 1.12  # an oval start is tried when the piece is this much wider than it is deep, or more


def oval_candidates(surf: Surface, gauge: Gauge, ratio: float = OVAL) -> list[int]:
    """Oval starts for a piece that is clearly wider one way than the other across its length (an
    egg that is flatter front to back): a foundation chain across each end of the longest axis,
    lying along the widest direction. Crocheted round a magic ring, every round comes out round
    and stuffing makes it rounder still; round a chain, the rounds stay longer one way.

    The chain is as long as the piece's width minus its depth (a stadium as wide and deep as the
    piece has straight sides that long), and half that, both tried."""
    if surf.opening is not None:
        return []  # a part that is sewn on starts at its tip
    c, axes = surf.principal_axes()
    P = surf.V - c
    u = P @ axes[0]
    lo, hi = np.percentile(u, [25, 75])
    mid = (u >= lo) & (u <= hi)
    wide, deep = np.ptp(P[mid] @ axes[1]), np.ptp(P[mid] @ axes[2])
    if deep <= 0 or wide < ratio * deep or wide - deep < 2 * gauge.stitch_w_cm:
        return []
    edge = surf.mean_edge()
    out: list[int] = []
    for v in (int(np.argmin(u)), int(np.argmax(u))):
        phi = surf.geodesic(v)
        across = np.abs((surf.V - surf.V[v]) @ axes[2])
        along = (surf.V - surf.V[v]) @ axes[1]
        for length in (wide - deep, 0.5 * (wide - deep)):
            if length < 2 * gauge.stitch_w_cm:
                continue
            line = np.flatnonzero((phi <= 0.5 * length) & (across <= 0.75 * edge))
            if len(line) < 3:
                continue
            out.append(oval_seed(surf, line[np.argsort(along[line])]))
    return out


def sole_candidates(surf: Surface, gauge: Gauge, way: np.ndarray, ratio: float = OVAL) -> list[int]:
    """Starts for a leg with a foot: under the foot, straight below the open end (``way``: the direction
    out of it), as a crocheter would make it, rather than at the toe. A foundation chain along the sole
    when the foot is clearly longer than wide, a magic ring under the middle of it otherwise (always for a
    part of a few rounds, such as an ear, which a chain would give two corners)."""
    down = -(surf.V @ way)
    top = down.max()
    w = gauge.stitch_w_cm
    slab = down > top - 2.0 * w
    P = surf.V[slab] - surf.V[slab].mean(axis=0)
    P = P - (P @ way)[:, None] * way
    e1, e2, _ = np.linalg.svd(P, full_matrices=False)[2]
    c = surf.V[slab].mean(axis=0)
    X = surf.V - c
    long, broad = np.ptp(P @ e1), np.ptp(P @ e2)
    under = surf.vertex_normals() @ way < -0.3

    def below(x: float) -> int:
        """The vertex under the foot ``x`` cm along it from the middle."""
        off = np.hypot(X @ e1 - x, X @ e2)
        return int(np.argmin(np.where(under & slab, off, np.inf)))

    mid = 0.5 * float((P @ e1).max() + (P @ e1).min())
    out = [below(mid)]
    if long > ratio * broad and long - broad > 2 * w and np.ptp(down) > 6 * gauge.stitch_h_cm:
        half = 0.5 * (long - broad)
        line = [below(x) for x in np.arange(mid - half, mid + half + 1e-9, 0.7 * surf.mean_edge())]
        line = [v for i, v in enumerate(line) if i == 0 or v != line[i - 1]]
        if len(line) >= 3:
            out.append(oval_seed(surf, line))
    return out


def start_label(surf: Surface, seed: int, where) -> str:
    """How a start is named in the report."""
    if seed >= 0:
        return f"start at ({where(surf.V[seed])})"
    chain = surf.V[list(surf.ovals[-1 - seed])]
    length = float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum())
    return f"oval start (a chain {length:.1f} cm long) at ({where(chain.mean(axis=0))})"


def seed_candidates(surf: Surface, min_gap: float) -> list[int]:
    c, axes = surf.principal_axes()
    out: list[int] = []
    for a in axes:
        proj = (surf.V - c) @ a
        for v in (int(np.argmin(proj)), int(np.argmax(proj))):
            if all(np.linalg.norm(surf.V[v] - surf.V[o]) > min_gap for o in out):
                out.append(v)
    return out


# How hard to search. Chosen from the optimizer study (bench/README.md): more start points
# help on some shapes, and no single optimizer wins everywhere, but running three different
# ones side by side (one per processor core) and keeping the best comes within 5% of the best
# result any method found on every benchmark model.
EFFORT = {
    "quick": dict(seeds=0, top=1, finals=1, methods=["hybrid-sc"], budget=40),
    "normal": dict(seeds=16, top=3, finals=2, methods=["portfolio", "rule+counts", "hybrid-sc"], budget=80),
    "thorough": dict(seeds=32, top=5, finals=3, methods=["portfolio", "rule+counts", "hybrid-sc", "relax+counts"], budget=240),
}


@contextmanager
def _use_fabric(fabric):
    from . import simulate as S

    saved = dict(S.FABRIC)
    with use_material(fabric[1]):
        try:
            S.FABRIC.clear()
            S.FABRIC.update(fabric[0])
            yield
        finally:
            S.FABRIC.clear()
            S.FABRIC.update(saved)


_targets: dict = {}  # this process's distance fields, by model, start point and gauge


def _target(surf: Surface, seed: int, gauge: Gauge, hand: str, rounds: str = "distance") -> GeoTarget:
    """The distance field for a job. Jobs for the same model come one after another, and each
    brings its own copy of it: keep the first, with everything already worked out on it."""
    key = (surf.token, int(seed), gauge, hand, rounds)
    if key not in _targets:
        same = next((t.surf for k, t in _targets.items() if k[0] == surf.token), None)
        if same is None:
            _targets.clear()  # another piece: forget the last one
        elif len(_targets) >= 12:
            _targets.pop(next(iter(_targets)))
        _targets[key] = GeoTarget(same or surf, seed, gauge, hand, rounds)
    return _targets[key]


def _screen_job(args):
    """Worker: one start point, checked for branches and refined with the correction rule."""
    surf, seed, gauge, hand, kw, iterations, step, spacing, fabric = args
    live._reset_worker()
    t = _target(surf, seed, gauge, hand)
    if t.branches:
        return seed, None, 0
    with _use_fabric(fabric):
        r = refine(t, step=step, spacing=spacing, iterations=iterations, **kw)
    r.target = None  # the caller has the surface; keep the result small
    live.flush()
    return seed, r, len(r.history)


def _optimize_job(args):
    """Worker: the full optimizer for one start point, spacing and count style."""
    from .optimize3d import run_method

    surf, seed, gauge, hand, kw, method, step, spacing, budget, fabric = args
    live._reset_worker()
    t = _target(surf, seed, gauge, hand)
    with _use_fabric(fabric):
        obj = run_method(t, method, step=step, spacing=spacing, budget=budget, **kw)
    r = obj.best
    r.target = None
    live.flush()
    return seed, r, obj.sims


def make_geodesic(surf: Surface, gauge: Gauge, *, name: str = "Amigurumi", terms: Terms = Terms.US,
                  seed: int | None = None, step: str | int = "auto", spacing: str = "auto",
                  iterations: int = 10, effort: str = "normal", hand: str = "right",
                  target_strain: float = 0.05, compression: float = 0.5, log=None, coords=None,
                  jobs: int | None = None, methods: list[str] | None = None,
                  stitches: str = "sc", extra_cost=None, extra_seeds: list[int] = ()) -> GeoResult:
    """Search start points, round spacings and count styles, optimize the most promising, and
    return the closest result.

    1. Start points: the ends of the model's axes plus points spread evenly over it (``effort``);
       each gets the correction rule, and the best few go on.
    2. For each of those, both spacings and both count styles get the correction rule; the best few
       with multiples of 6 and with exact counts then get each of ``effort``'s optimizers
       (``methods`` overrides which) with its budget, side by side.
       ``stitches="mixed"`` also lets the gradient search use taller stitches (hdc, dc) in places.
    3. Multiples of 6 are kept when they are nearly as close as exact counts.
    Independent runs go to ``jobs`` processor cores (default: all, up to 8).
    ``extra_cost(plan)`` is added to the shape score when ranking start points and results (used
    to prefer rounds that each stay one colour).
    """
    from . import simulate as S
    from .optimize3d import fps_seeds
    from .parallel import pmap

    fabric = dict(S.FABRIC), current_material()

    cfg = dict(EFFORT[effort])
    if methods is not None:
        cfg["methods"] = list(methods)
    if stitches == "mixed" and cfg["methods"]:
        cfg["methods"] = cfg["methods"] + ["hybrid"]
    say = log or (lambda *_: None)
    where = (lambda p: _fmt(coords(p))) if coords else _fmt
    kw = dict(name=name, terms=terms, target_strain=target_strain, compression=compression)
    tried: list[str] = []
    if seed is not None:
        seeds = [seed]
    else:
        seeds = seed_candidates(surf, 4 * gauge.stitch_h_cm)
        seeds += [int(s) for s in extra_seeds if s not in seeds]
        if cfg["seeds"] > len(seeds):
            seeds = fps_seeds(surf, cfg["seeds"], first=seeds)
        seeds += oval_candidates(surf, gauge)
    _, view_axes = surf.principal_axes()
    live.begin(model=(surf.V, surf.F), axes=view_axes, piece=name)
    n_spc = 2 if spacing == "auto" else 1
    n_stp = 2 if step == "auto" else 1
    later = cfg["top"] * n_spc * n_stp * iterations + (n_stp * cfg["finals"] * len(cfg["methods"]) * cfg["budget"])
    live.expect(len(seeds) * iterations + later)
    # 1. start points: the correction rule from each, keep the best few
    say(f"trying {len(seeds)} start point(s)")
    screened = pmap(_screen_job, [(surf, s, gauge, hand, kw, iterations, 1, "uniform", fabric) for s in seeds], jobs)
    good = []
    for s, r, n in screened:
        if r is None:
            tried.append(f"{start_label(surf, s, where)}: the rounds split in two (branches), skipped")
        else:
            extra = extra_cost(r.plan) if extra_cost else 0.0
            tried.append(f"{start_label(surf, s, where)}: score {r.fit.score:.3f}"
                         + (f" + {extra:.3f} for colour changes" if extra_cost else ""))
            good.append((r.fit.score + extra, s, n))
    if not good:
        lv = GeoTarget(surf, seeds[0], gauge, hand).branch_levels()
        raise ValueError(
            "this model branches (for example arms, legs or ears): from every start point tried, the "
            f"rounds split into separate loops (first at {lv.min():.1f} cm from the start). Crochet each "
            "part as its own piece: --pieces auto (the default) cuts it into pieces with sewing instructions."
        )
    good.sort()
    top = [s for _, s, _ in good[: cfg["top"]]]
    sims = sum(n for _, _, n in screened)
    if live.stopped():  # asked to stop: keep the closest start point's result
        by_seed = {s: r for s, r, _ in screened if r is not None}
        return _finish([(by_seed[s], 0, s) for s in top], sims, tried, surf, gauge, hand, where, extra_cost)
    live.expect(later)
    # 2. spacing and count style for each of those: the correction rule (cheap) ...
    spacings = ["uniform", "curvature"] if spacing == "auto" else [spacing]
    steps = [6, 1] if step == "auto" else [int(step)]
    widest = max(_target(surf, s, gauge, hand).lengths.max() for s in top) / gauge.stitch_w_cm
    if step == "auto" and widest < 30:
        steps = [1]  # a small piece: going from 18 to 24 stitches would make it a third wider
    combos = [(s, sp_, st) for s in top for sp_ in spacings for st in steps]
    say(f"trying {len(combos)} spacing / count combination(s)")
    live.expect(len(combos) * iterations + n_stp * cfg["finals"] * len(cfg["methods"]) * cfg["budget"])
    out = pmap(_screen_job, [(surf, s, gauge, hand, kw, iterations, st, sp_, fabric) for s, sp_, st in combos], jobs)
    results = []
    for (s, sp_, st), (_, r, n) in zip(combos, out):
        label = f"{start_label(surf, s, where)}, " if len(top) > 1 else ""
        tried.append(f"{label}{sp_} spacing, {'multiples of 6' if st == 6 else 'exact counts'}: "
                     f"score {r.fit.score:.3f}")
        results.append((r, n, s))
    # ... then the full optimizer on the most promising: the best with multiples of 6 and the best
    # with exact counts, so the choice between them stays fair. Where the rule does best is not
    # always where the optimizer does, so each gets a few (``finals``), from different start points
    # where there are any
    if cfg["methods"] and not live.stopped():
        finals = []
        for st in steps:
            cands = sorted((z for z in results if z[0].step == st), key=lambda z: z[0].fit.score)
            first = [z for i, z in enumerate(cands) if z[2] not in {y[2] for y in cands[:i]}]
            rest = [z for z in cands if not any(z is y for y in first)]
            finals += (first + rest)[: cfg["finals"]]
        work = [(r0, s, m) for r0, _, s in finals for m in cfg["methods"]]
        say(f"optimizing {len(finals)} candidate(s) with {len(cfg['methods'])} optimizer(s), "
            f"{cfg['budget']} simulations each")
        live.expect(len(work) * cfg["budget"])
        jobs_in = [(surf, s, gauge, hand, kw, m, r0.step, r0.spacing, cfg["budget"], fabric) for r0, s, m in work]
        for (r0, _, m), (s, r, n) in zip(work, pmap(_optimize_job, jobs_in, jobs)):
            r.history = [(len(r.counts), r.fit)]
            tried.append(f"{m} ({n} simulations): {r0.spacing} spacing, "
                         f"{'multiples of 6' if r0.step == 6 else 'exact counts'}: score {r0.fit.score:.3f} "
                         f"-> {r.fit.score:.3f}")
            say(tried[-1])
            results.append((r, n, s))
    budget = {"quick": 12, "normal": 56, "thorough": 120}[effort] if cfg["methods"] else 0
    return _finish(results, sims, tried, surf, gauge, hand, where, extra_cost,
                   shaping_budget=budget, target_strain=target_strain, say=say)


def _finish(results, sims, tried, surf, gauge, hand, where, extra_cost, *,
            shaping_budget=0, target_strain=0.05, say=None) -> GeoResult:
    """The closest of ``results`` ((result, simulations, seed)), with multiples of 6 kept when
    they are nearly as close as exact counts, its notes and its check."""
    total = sims + sum(n for _, n, _ in results)
    for r, _, _ in results:
        r.target = surf
    rs = [r for r, _, _ in results]
    cost = {id(r): r.fit.score + (extra_cost(r.plan) if extra_cost else 0.0) for r in rs}
    best_exact = min(rs, key=lambda r: cost[id(r)])
    even = [r for r in rs if r.step == 6]
    best = best_exact
    if even:
        best_even = min(even, key=lambda r: cost[id(r)])
        if cost[id(best_even)] <= 1.03 * cost[id(best_exact)]:
            best = best_even
    target = _target(surf, best.seed, gauge, hand, best.rounds)
    if shaping_budget and target.open and not best.plan.turns and not live.stopped():
        # an arm or a leg worked from its tip: where it bends (an ankle, an elbow) a crocheter adds
        # a pair of short rows on the outside of the bend. Without them, the fine-tuning below
        # bends the part with an increase on one side and a decrease on the other, round after
        # round, and the whole part comes out curved instead of turning at the bend.
        from .shortrows3d import refine_short_rows

        live.expect(shaping_budget)
        say("trying short rows where the part bends")
        turned, more = refine_short_rows(target, best, budget=shaping_budget, target_strain=target_strain)
        total += more
        tried.append(f"short rows: {more} extra simulations, score {best.fit.score:.4f} -> {turned.fit.score:.4f}")
        if turned is not best:
            turned.history = best.history + [(len(turned.counts), turned.fit)]
            best = turned
    if shaping_budget and not live.stopped():
        from .shaping3d import refine_shaping

        live.expect(shaping_budget)
        say("fine-tuning where to increase and decrease")
        # Counts, levels and sample points stay fixed, including colour sampling.
        refined, more = refine_shaping(target, best, budget=shaping_budget, target_strain=target_strain)
        total += more
        tried.append(f"shaping: {more} extra simulations, score {best.fit.score:.4f} -> {refined.fit.score:.4f}")
        if refined is not best:
            refined.history = best.history + [(len(refined.counts), refined.fit)]
            best = refined
    best.tried = tried
    best.history = [(len(best.counts), best.fit)] if not best.history else best.history
    best.sims_total = total
    best.gauge = gauge
    return finalize(best, target, where)


def finalize(best: GeoResult, target: GeoTarget, where) -> GeoResult:
    """Write and check the winning plan, including any turns and stuffing notes."""
    surf = target.surf
    best.pattern = _with_notes(to_pattern(best.plan, best.pattern.name, best.pattern.terms), best.counts,
                                surf.opening is None, sewn=surf.opening is not None,
                                firmness=best.sim.aux.get("firmness"))
    best.warnings = list(surf.warnings) + dent_warnings(best) + shape_warnings(best) + _small_part_notes(target, where)
    problems = errors(check(best.pattern))
    if problems:
        raise AssertionError(f"generated pattern failed its own check: {problems}")
    return best


def _small_part_notes(t: GeoTarget, where) -> list[str]:
    """Side parts too thin to crochet in rounds (under 6 stitches around): the rounds pass them by."""
    out: list[np.ndarray] = []
    for c in t.small_parts:
        if all(np.linalg.norm(c - o) > 1.0 for o in out):
            out.append(c)
    return [f"a small part near ({where(c)}) is too thin to crochet in rounds (under {MIN_PART_STITCHES} "
            "stitches around) and is left out: embroider it, or make it as a small separate piece "
            "(for example a cone) and sew it on." for c in out[:4]]


def _fmt(p) -> str:
    return ", ".join(f"{v:.1f}" for v in p)


def dent_warnings(res: GeoResult, threshold: float = 0.03) -> list[str]:
    """Hollows in the model that stuffing will push out: where the model curves inward and the
    simulated piece ends up outside it."""
    surf = res.target
    K, _ = surf._operators()
    n = surf.vertex_normals()
    concave = np.einsum("ij,ij->i", K @ surf.V, n) < 0
    S = Surface(res.aligned, res.sim.triangles).sample(15000, seed=4)
    tree = cKDTree(S)
    d, j = tree.query(surf.V)
    outward = np.einsum("ij,ij->i", S[j] - surf.V, n)
    size = float(surf.extents()[0])
    # less than about a stitch is nothing to worry about
    bad = concave & (outward > max(threshold * size, 0.7 * res.gauge.stitch_w_cm))
    if surf.hidden is not None:
        seen = np.zeros(len(surf.V), dtype=bool)
        seen[surf.shown] = True
        bad &= seen
    if bad.sum() < 0.002 * len(surf.V):
        return []
    rounds = np.searchsorted(res.levels, res.phi[bad]) + 1
    hi = int(min(rounds.max(), len(res.counts)))
    lo = min(int(rounds.min()), hi)
    depth = float(outward[bad].max())
    where = f"round {lo}" if lo == hi else f"rounds {lo}-{hi}"
    return [f"the model has a hollow around {where} that stuffing will push out (by up to "
            f"{depth:.1f} cm in the simulation). Stuff that part lightly, or sew through the piece there "
            "and pull the thread to pull it in."]


def shape_warnings(res: GeoResult) -> list[str]:
    """Plain-language notes on where the best pattern still differs from the model."""
    out = []
    f = res.fit
    surf = res.target
    _, axes = surf.principal_axes()
    et = surf.extents(axes)
    es = Surface(res.aligned, res.sim.triangles).extents(axes)
    if et[1] > 1.25 * et[2] and (es[1] / es[2]) < 0.85 * (et[1] / et[2]):
        # A bent tube can have very different overall spans even though
        # each section is round. Flattening it would not recover the bend.
        centres = np.array([p.mean(axis=0) for p in res.plan.points])
        axis = centres[-1] - centres[0]
        axis /= max(np.linalg.norm(axis), 1e-12)
        delta = centres - centres[0]
        bend = np.linalg.norm(delta - np.outer(delta @ axis, axis), axis=1).max()
        if bend > 0.5 * et[2]:
            out.append(f"the curve spans about {es[1]:.1f} cm across in the simulation and {et[1]:.1f} cm "
                       "on the model. Check the bend before sewing and keep the stuffing light there.")
        else:
            out.append(f"the model measures {et[1]:.1f} by {et[2]:.1f} cm across and the stuffed piece is "
                       f"rounder (about {es[1]:.1f} by {es[2]:.1f} cm in the simulation). "
                       "Stuff it lightly, or flatten it by sewing through.")
    far = f.shape_err_mean * float(et[0])
    if f.shape_err_mean > 0.025 and far > 0.35 * res.gauge.stitch_w_cm:  # closer than that is a stitch's own size
        rows = res.sim.rounds
        per = np.array([res.vdist[r].mean() for r in rows])
        worst = np.argsort(per)[::-1][:3] + 1
        out.append(f"the closest pattern found still differs from the model by {f.shape_err_mean * 100:.1f}% "
                   f"on average (most around round(s) {', '.join(map(str, sorted(worst)))}).")
    return out
