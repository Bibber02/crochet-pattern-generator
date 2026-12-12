"""Amigurumi from any closed 3D model: rounds along geodesic distance (the AmiGo approach).

1. Pick a start point (the magic ring) and compute the distance over the surface from it.
2. Each round runs along a line of equal distance. Rounds are one stitch height apart,
   measured either along the surface ("uniform") or as the straight distance a stitch
   spans ("curvature": rounds sit further apart along the surface where it bends sharply).
3. Each round's stitch count is its length / stitch width.
4. Increases and decreases go where the surface actually grows or shrinks: every stitch of
   the new round is matched to the nearest stitch below, so a lopsided shape gets its
   shaping on the side that needs it.
5. The pattern is simulated (stuffed), compared with the model in 3D, and corrected until it
   stops improving. Several start points, both spacings and both count styles are tried,
   and the closest result wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .amigurumi import Fit, _feasible, _with_notes
from .chart2d import Gauge
from .checker import check, errors
from .compress import compress
from .graph import build_graph
from . import live
from .mesh3d import Surface, loop_length, project_on_loop, resample_loop, surface_distance
from .pattern import Op, Pattern, Row, RowKind
from .rounds import GOLDEN, plan_round
from .simulate import SimResult, simulate
from .stitches import Terms


# ------------------------------------------------------------------ the target seen from one start point

MIN_PART_STITCHES = 6  # the smallest round that can be crocheted: 6 sc in a magic ring


class GeoTarget:
    """Distance field and distance lines of a surface from one start vertex."""

    def __init__(self, surf: Surface, seed: int, gauge: Gauge, hand: str = "right"):
        self.surf, self.seed, self.gauge, self.hand = surf, int(seed), gauge, hand
        self.phi = surf.geodesic(self.seed)
        self.top = int(np.argmax(self.phi))
        self.D = float(self.phi[self.top])
        h = gauge.stitch_h_cm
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

    @property
    def branches(self) -> bool:
        return bool((self.n_loops > 1).any())

    def branch_levels(self) -> np.ndarray:
        return self.fine[self.n_loops > 1]

    def _loops(self, level: float) -> list[np.ndarray]:
        loops = self.surf.level_loops(self.phi, level)
        return [p[::-1].copy() for p in loops] if self.hand == "left" else loops

    def loop(self, level: float) -> np.ndarray:
        loops = self._loops(level)
        if not loops:
            raise ValueError(f"no surface at distance {level:.2f} cm from the start")
        return max(loops, key=loop_length)

    def length_at(self, level) -> np.ndarray:
        return np.interp(level, np.r_[0.0, self.fine, self.D], np.r_[0.0, self.lengths, 0.0])

    def _chord(self, a_pts: np.ndarray, k: int) -> float:
        """Mean straight distance from the fine distance line ``k`` to the points ``a_pts``."""
        return float(cKDTree(a_pts).query(self._pts[k])[0].mean())

    def levels(self, step_cm: float, spacing: str) -> np.ndarray:
        """Distances (from the start) of the rounds, with the last round one step from the far end."""
        key = (round(step_cm, 9), spacing)
        cache = self.__dict__.setdefault("_levels", {})
        if key not in cache:
            cache[key] = self._levels_uncached(step_cm, spacing)
        return cache[key].copy()

    def _levels_uncached(self, step_cm: float, spacing: str) -> np.ndarray:
        if spacing == "uniform":
            n = max(2, int(round(self.D / step_cm)) - 1)
            return self.D / (n + 1) * np.arange(1, n + 1)
        # "curvature": walk from the start; each round is one straight stitch-height from the last.
        fine_pts = [self.surf.V[[self.seed]]] + self._pts + [self.surf.V[[self.top]]]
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
        return np.array(lv)


# ------------------------------------------------------------------ one pattern from one set of settings

@dataclass
class GeoPlan:
    counts: list[int]
    levels: np.ndarray
    points: list[np.ndarray]  # stitch positions per round, in working order
    keys: list[list[str]]  # stitches of each round after the first
    path_len: float  # sum of straight distances between rounds, start to end
    row_scale: float = 1.0


def place_stitches(n_below: int, n_out: int, x: np.ndarray, phase: float = 0.0,
                   uneven: float = 0.15) -> list[str]:
    """Increases/decreases that turn ``n_below`` stitches into ``n_out``, placed where the new
    round's stitches crowd (``x``: each new stitch's position measured along the round
    below, in stitches). ``phase`` in [-0.5, 0.5) staggers rounds so shaping does not stack."""
    if not (n_below + 1) // 2 <= n_out <= 2 * n_below:
        raise ValueError(f"cannot go from {n_below} to {n_out} stitches in one round")
    xs = (np.asarray(x, float) + 0.5) % n_below
    half = len(xs) // 2
    xs[half:] = np.where(xs[half:] < n_below / 4, xs[half:] + n_below, xs[half:])
    xs = np.maximum.accumulate(np.clip(xs, 0, n_below - 1e-9))
    rho = np.histogram(xs, bins=n_below, range=(0, n_below))[0].astype(float)
    # keep only the broad trend (one side of the piece growing faster than the other);
    # stitch-to-stitch wobble comes from the mesh, not the shape
    k = np.arange(n_below)
    width = max(1.0, n_below / 12)
    dist = np.minimum(k, n_below - k)
    kern = np.exp(-0.5 * (dist / width) ** 2)
    rho = np.real(np.fft.ifft(np.fft.fft(rho) * np.fft.fft(kern / kern.sum())))
    rho = np.maximum(rho, 0)
    rho *= n_out / max(rho.sum(), 1e-12)
    if n_out != n_below and np.abs(rho / rho.mean() - 1).max() < uneven:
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
    if counts is None:
        counts = _feasible(want, step)
    elif len(counts) != len(levels):
        raise ValueError("counts do not match the number of rounds")
    else:
        counts = list(counts)
    counts = plausible(counts, base, step)
    # where the seam (first stitch of each round) runs: start on the side of the second axis
    _, axes = target.surf.principal_axes()
    ref = target.surf.V[target.seed] + 1e3 * axes[1]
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
    seed_p, top_p = target.surf.V[target.seed], target.surf.V[target.top]
    chain = [seed_p[None]] + points + [top_p[None]]
    path = sum(float(cKDTree(a).query(b)[0].mean()) for a, b in zip(chain, chain[1:]))
    return GeoPlan(counts, levels, points, keys, path, row_scale)


# A round's stitch count stays within these factors of the model's own circumference there (in
# stitches). The simulator lets extra fabric bunch up cheaply, so an optimizer can find patterns
# that ruffle (many more stitches than the circumference) or pull tight (far fewer) and still
# score well; real crochet looks wrong long before that. Stuffing stretches stitches about 5%.
COUNT_BAND = (0.7, 1.25)


def plausible(counts: list[int], circumference: np.ndarray, step: int = 1) -> list[int]:
    """Clamp counts to ``COUNT_BAND`` times the circumference (the first rounds may always
    make 6 and 12), keeping multiples of ``step`` and at most doubling or halving per round."""
    lo_f, hi_f = COUNT_BAND
    n = list(counts)
    q = max(step, 1)
    n[0] = q if q > 1 else int(min(max(n[0], 4), 10))  # the magic ring
    for i in range(1, len(n)):
        c = circumference[i]
        if q == 1:
            lo = max(3, int(np.floor(lo_f * c)))
            hi = max(int(np.ceil(hi_f * c)), 12 if i == 1 else 0, lo)
        else:  # multiples of q: those within 20% of the circumference, else the nearest one
            lo, hi = int(np.ceil(0.8 * c / q)) * q, int(np.floor(1.2 * c / q)) * q
            if lo > hi:
                lo = hi = max(q, int(round(c / q)) * q)
            lo, hi = max(lo, q), max(hi, q, 12 if i == 1 else 0)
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
    for i in range(1, len(n)):  # keep it workable: at most double or halve
        n[i] = int(min(max(n[i], -(-n[i - 1] // 2)), 2 * n[i - 1]))
        if q > 1:
            n[i] = max(q, int(round(n[i] / q)) * q)
            n[i] = int(min(max(n[i], -(-n[i - 1] // 2)), 2 * n[i - 1]))
    return n


def to_pattern(p: GeoPlan, name: str, terms: Terms) -> Pattern:
    rows = [Row(RowKind.MAGIC_RING, (Op("sc", p.counts[0]),), p.counts[0])]
    for keys, n in zip(p.keys, p.counts[1:]):
        rows.append(Row(RowKind.ROUND, compress([(k, None) for k in keys]), n))
    return Pattern(rows, name=name, terms=terms)


# ------------------------------------------------------------------ comparing in 3D

def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and shift t with R p + t closest to q."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cq - R @ cp


def surface_fit(target: Surface, sim: SimResult, guide: np.ndarray | None = None,
                n: int = 12000) -> tuple[Fit, np.ndarray, np.ndarray]:
    """Fit of the simulated surface to the model: align it (rigidly, no scaling), then measure
    distances both ways. Returns the fit, the aligned simulated positions, and the distance
    from each simulated vertex to the model."""
    X0 = sim.positions.copy()
    key = ("fit_samples", n)
    if key not in target._cache:  # the model's samples and their search tree, made once
        T = target.sample(n, seed=1)
        target._cache[key] = (T, cKDTree(T))
    T, tree_t = target._cache[key]
    size0 = float(np.ptp(T, axis=0).max())
    starts = []
    if guide is not None:  # the stitches' planned positions on the model
        R, t = _kabsch(X0[: len(guide)], guide)
        starts.append(X0 @ R.T + t)
    else:  # line up the principal axes, trying each way round
        ct, at = target.principal_axes()
        cs, as_ = Surface(X0, sim.triangles).principal_axes()
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            B = np.array([sx * as_[0], sy * as_[1], np.cross(sx * as_[0], sy * as_[1])])
            A = np.array([at[0], at[1], np.cross(at[0], at[1])])
            R = A.T @ B
            starts.append((X0 - cs) @ R.T + ct)
    best = None
    for X in starts:
        S = Surface(X, sim.triangles).sample(n // 6, seed=2)
        last = np.inf
        for _ in range(30):  # ICP
            dist, j = tree_t.query(S)
            err = dist.mean()
            if last - err < 1e-6 * size0:  # settled
                break
            last = err
            R, t = _kabsch(S, T[j])
            S = S @ R.T + t
            X = X @ R.T + t
        err = tree_t.query(S)[0].mean()
        if best is None or err < best[0]:
            best = (err, X)
    X = best[1]
    simsurf = Surface(X, sim.triangles)
    S = simsurf.sample(n, seed=3)
    d1 = surface_distance(S, target)
    d2 = surface_distance(T, simsurf)
    _, axes = target.principal_axes()
    e_t = target.extents(axes)
    e_s = simsurf.extents(axes)
    size = float(e_t[0])
    fit = Fit(height_err=float(e_s[0] / e_t[0] - 1), width_err=float(e_s[1] / e_t[1] - 1),
              shape_err_mean=float(0.5 * (d1.mean() + d2.mean()) / size),
              shape_err_max=float(max(np.percentile(d1, 99), np.percentile(d2, 99)) / size))
    vdist = surface_distance(X, target)
    return fit, X, vdist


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


def _sim_path(pattern: Pattern, sim: SimResult) -> np.ndarray:
    """Distance along the simulated surface from the start to each round, and to the end."""
    g = build_graph(pattern)
    x = sim.positions
    d = [float(np.linalg.norm(x[g.rows[0]] - x[sim.bottom], axis=1).mean())]
    for row in g.rows[1:]:
        steps = [np.linalg.norm(x[s] - x[g.stitches[s].base[0]]) for s in row]
        d.append(d[-1] + float(np.mean(steps)))
    end = x[sim.top] if sim.top is not None else x[g.rows[-1]].mean(axis=0)
    d.append(d[-1] + float(np.linalg.norm(x[g.rows[-1]] - end, axis=1).mean()))
    return np.array(d)


def evaluate(target: GeoTarget, p: GeoPlan, *, name: str, terms: Terms, spacing: str, step: int,
             target_strain: float, compression: float) -> GeoResult:
    """Simulate one plan and score it against the model."""
    pattern = to_pattern(p, name, terms)
    sim = simulate(pattern, target.gauge, closed=True, target_strain=target_strain, compression=compression,
                   init=(p.points, target.surf.V[target.seed], target.surf.V[target.top]))
    fit, X, vd = surface_fit(target.surf, sim, np.vstack(p.points))
    live.simulated(fit.score, X, sim.triangles)
    return GeoResult(pattern, p.counts, sim, fit, target.surf, target.seed, spacing, step, X, vd,
                     p.levels, target.phi, plan=p)


def plan_key(p: GeoPlan) -> tuple:
    return tuple(tuple(k) for k in p.keys) + (tuple(p.counts),)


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
        p, pattern, sim = best.plan, best.pattern, best.sim
        # --- corrections from the (best) simulation
        g = build_graph(pattern)
        x = sim.positions
        S = np.array([loop_length(x[row]) for row in g.rows])
        path = _sim_path(pattern, sim)
        u_sim = path[:-1] / path[-1]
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
    "quick": dict(seeds=0, top=1, methods=[], budget=0),
    "normal": dict(seeds=16, top=2, methods=["portfolio", "rule+counts", "hybrid-sc"], budget=80),
    "thorough": dict(seeds=32, top=3, methods=["portfolio", "rule+counts", "hybrid-sc"], budget=160),
}


def _use_fabric(fabric: dict) -> None:
    from . import simulate as S

    S.FABRIC.clear()
    S.FABRIC.update(fabric)


def _screen_job(args):
    """Worker: one start point, checked for branches and refined with the correction rule."""
    surf, seed, gauge, hand, kw, iterations, step, spacing, fabric = args
    _use_fabric(fabric)
    live._reset_worker()
    t = GeoTarget(surf, seed, gauge, hand)
    if t.branches:
        return seed, None, 0
    r = refine(t, step=step, spacing=spacing, iterations=iterations, **kw)
    r.target = None  # the caller has the surface; keep the result small
    live.flush()
    return seed, r, len(r.history)


def _optimize_job(args):
    """Worker: the full optimizer for one start point, spacing and count style."""
    from .optimize3d import run_method

    surf, seed, gauge, hand, kw, method, step, spacing, budget, fabric = args
    _use_fabric(fabric)
    live._reset_worker()
    t = GeoTarget(surf, seed, gauge, hand)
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
    2. For each of those, both spacings and both count styles get the correction rule; the best
       with multiples of 6 and the best with exact counts then get each of ``effort``'s optimizers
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

    fabric = dict(S.FABRIC)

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
    _, view_axes = surf.principal_axes()
    live.begin(model=(surf.V, surf.F), axes=view_axes, piece=name)
    n_spc = 2 if spacing == "auto" else 1
    n_stp = 2 if step == "auto" else 1
    later = cfg["top"] * n_spc * n_stp * iterations + (n_stp * len(cfg["methods"]) * cfg["budget"])
    live.expect(len(seeds) * iterations + later)
    # 1. start points: the correction rule from each, keep the best few
    say(f"trying {len(seeds)} start point(s)")
    screened = pmap(_screen_job, [(surf, s, gauge, hand, kw, iterations, 1, "uniform", fabric) for s in seeds], jobs)
    good = []
    for s, r, n in screened:
        if r is None:
            tried.append(f"start at ({where(surf.V[s])}): the rounds split in two (branches), skipped")
        else:
            extra = extra_cost(r.plan) if extra_cost else 0.0
            tried.append(f"start at ({where(surf.V[s])}): score {r.fit.score:.3f}"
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
    widest = max(GeoTarget(surf, s, gauge, hand).lengths.max() for s in top) / gauge.stitch_w_cm
    if step == "auto" and widest < 18:
        steps = [1]  # a small piece: multiples of 6 would jump between 6 and 12 stitches
    combos = [(s, sp_, st) for s in top for sp_ in spacings for st in steps]
    say(f"trying {len(combos)} spacing / count combination(s)")
    live.expect(len(combos) * iterations + n_stp * len(cfg["methods"]) * cfg["budget"])
    out = pmap(_screen_job, [(surf, s, gauge, hand, kw, iterations, st, sp_, fabric) for s, sp_, st in combos], jobs)
    results = []
    for (s, sp_, st), (_, r, n) in zip(combos, out):
        label = f"start at ({where(surf.V[s])}), " if len(top) > 1 else ""
        tried.append(f"{label}{sp_} spacing, {'multiples of 6' if st == 6 else 'exact counts'}: "
                     f"score {r.fit.score:.3f}")
        results.append((r, n, s))
    # ... then the full optimizer on the most promising: the best with multiples of 6 and the best
    # with exact counts, so the choice between them stays fair
    if cfg["methods"] and not live.stopped():
        finals = []
        for st in steps:
            cands = [z for z in results if z[0].step == st]
            if cands:
                finals.append(min(cands, key=lambda z: z[0].fit.score))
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
    return _finish(results, sims, tried, surf, gauge, hand, where, extra_cost)


def _finish(results, sims, tried, surf, gauge, hand, where, extra_cost) -> GeoResult:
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
        if cost[id(best_even)] <= max(1.3 * cost[id(best_exact)], cost[id(best_exact)] + 0.008):
            best = best_even
    best.tried = tried
    best.history = [(len(best.counts), best.fit)] if not best.history else best.history
    best.sims_total = total
    best.pattern = _with_notes(best.pattern, best.counts, True)
    best.warnings = list(surf.warnings) + dent_warnings(best) + shape_warnings(best) + _small_part_notes(
        GeoTarget(surf, best.seed, gauge, hand), where)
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
    bad = concave & (outward > threshold * size)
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
        out.append(f"the model is flatter one way ({et[1]:.1f} by {et[2]:.1f} cm across); a stuffed piece "
                   f"worked in rounds rounds out (about {es[1]:.1f} by {es[2]:.1f} cm in the simulation). "
                   "Stuff it lightly, or flatten it by sewing through.")
    if f.shape_err_mean > 0.025 or f.shape_err_max > 0.08:
        rows = res.sim.rounds
        per = np.array([res.vdist[r].mean() for r in rows])
        worst = np.argsort(per)[::-1][:3] + 1
        out.append(f"the closest pattern found still differs from the model by {f.shape_err_mean * 100:.1f}% "
                   f"on average (most around round(s) {', '.join(map(str, sorted(worst)))}).")
    return out
