"""Inverse stuffing: gradient-based pattern optimization with the adjoint method.

Borrowed from the inverse design of inflatables (Skouras et al. 2014; Panetta et al. 2021):
the stuffed shape is the solution of an energy minimization, so one extra linear solve gives
the derivative of the shape error with respect to every spring's rest length at once.

Here the design variables are continuous stand-ins for what a crocheter can change:
- per round, a width scale (a fractional stitch count: more stitches = longer round), and
- per stitch, a height (1 = sc, 1.5 = hdc, 2 = dc).
After a few gradient steps they are turned back into a real pattern: whole counts by
dynamic programming (``dp_counts``, exact under the "at most double or halve" rule) and
heights into runs of sc / hdc / dc that are easy to follow (``height_runs``). The real
pattern is then simulated and scored like every other candidate.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geodesic3d import GeoPlan, GeoTarget, plan, to_pattern
from .mesh3d import closest_points
from .simulate import HEIGHT, rest_gradient, simulate

KINDS = (("sc", 1.0), ("hdc", 1.5), ("dc", 2.0))


# ------------------------------------------------------------------ whole counts

def dp_counts(target, step: int = 1, first_max: int = 10, fixed_first: int | None = None) -> list[int]:
    """Whole stitch counts closest to ``target`` (relative squared error) such that each round
    at most doubles or halves the one before, all multiples of ``step``. Exact (dynamic
    programming over a window of counts around each target)."""
    t = np.maximum(np.asarray(target, float), 1.0)
    low = step if step > 1 else 3
    cands = []
    for i, ti in enumerate(t):
        lo = max(low, int(np.floor(0.6 * ti / step)) * step)
        hi = max(lo, int(np.ceil(1.5 * ti / step)) * step)
        c = np.arange(lo, hi + 1, step)
        if i == 0:
            if fixed_first is not None:
                c = np.array([fixed_first])
            elif step > 1:
                c = np.array([step])
            else:
                c = np.arange(4, first_max + 1)
        cands.append(c)
    cost = [((c - ti) ** 2) / ti for c, ti in zip(cands, t)]
    acc = cost[0].astype(float)
    back = []
    for i in range(1, len(t)):
        prev, cur = cands[i - 1], cands[i]
        ok = (cur[:, None] <= 2 * prev[None, :]) & (2 * cur[:, None] >= prev[None, :])
        tot = np.where(ok, acc[None, :], np.inf)
        j = np.argmin(tot, axis=1)
        acc = tot[np.arange(len(cur)), j] + cost[i]
        back.append(j)
    if not np.isfinite(acc).any():
        raise ValueError("no workable counts near the targets")
    k = int(np.argmin(acc))
    out = [int(cands[-1][k])]
    for i in range(len(t) - 1, 0, -1):
        k = int(back[i - 1][k])
        out.append(int(cands[i - 1][k]))
    return out[::-1]


# ------------------------------------------------------------------ readable heights

def height_runs(eta: np.ndarray, *, cut=(1.25, 1.75), min_run: int = 3) -> list[str]:
    """Stitch kinds for one round from continuous heights: smoothed, cut into sc / hdc / dc,
    and with runs shorter than ``min_run`` merged into a neighbour (fewer switches to follow)."""
    n = len(eta)
    if n == 0:
        return []
    k = np.arange(n)
    width = max(1.0, n / 16)
    kern = np.exp(-0.5 * (np.minimum(k, n - k) / width) ** 2)
    sm = np.real(np.fft.ifft(np.fft.fft(eta) * np.fft.fft(kern / kern.sum())))
    level = np.where(sm < cut[0], 0, np.where(sm < cut[1], 1, 2))
    if (level == level[0]).all():
        return [KINDS[level[0]][0]] * n
    for _ in range(n):  # merge the shortest short run until none is left
        if (level == level[0]).all():
            break
        start = int(np.nonzero(level != np.roll(level, 1))[0][0])
        lv = np.roll(level, -start)
        runs, i = [], 0
        while i < n:
            j = i
            while j < n and lv[j] == lv[i]:
                j += 1
            runs.append([i, j, int(lv[i])])
            i = j
        short = [r for r in runs if r[1] - r[0] < min_run]
        if not short or len(runs) == 1:
            break
        r = min(short, key=lambda z: z[1] - z[0])
        idx = runs.index(r)
        left, right = runs[idx - 1], runs[(idx + 1) % len(runs)]
        lv[r[0]:r[1]] = min((left, right), key=lambda z: abs(z[2] - r[2]))[2]
        level = np.roll(lv, start)
    return [KINDS[v][0] for v in level]


def apply_heights(p: GeoPlan, kinds: list[list[str]]) -> GeoPlan:
    """Replace the plain sc of each round (after the first) by the given kinds per output stitch."""
    keys = []
    for r, ks in enumerate(p.keys, start=1):
        out, m = [], 0
        want = kinds[r]
        for k in ks:
            if k == "sc":
                out.append(want[m])
                m += 1
            else:
                out.append(k)
                m += 2 if k == "inc" else 1
        keys.append(out)
    return GeoPlan(p.counts, p.levels, p.points, keys, p.path_len, p.row_scale)


def _resample_circular(v: np.ndarray, n: int) -> np.ndarray:
    m = len(v)
    src = (np.arange(m) + 0.5) / m
    dst = (np.arange(n) + 0.5) / n
    return np.interp(dst, np.r_[src - 1, src, src + 1], np.r_[v, v, v])


# ------------------------------------------------------------------ the shape error and its gradient

def _sample_with_weights(V, F, n, seed):
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f = rng.choice(len(F), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    w = np.stack([1 - u - v, u, v], 1)
    return f, w


def shape_error(target_surf, sim, guide=None, samples: np.ndarray | None = None, delta: float = 0.005):
    """The score (as geodesic3d.surface_fit computes it) and a gradient of a smooth version of
    it with respect to the simulated positions: mean surface distance both ways as a fraction
    of the model's length, plus half the length and width errors. Distances are measured on
    points spread over the simulated surface, so the gradient goes to the stitches around them."""
    from .geodesic3d import _kabsch, surface_fit

    fit, X, _ = surface_fit(target_surf, sim, guide, n=4000)
    R, t = _kabsch(sim.positions, X)
    F = sim.triangles
    _, axes = target_surf.principal_axes()
    et = target_surf.extents(axes)
    size = float(et[0])
    eps = 1e-3 * size
    f, w = _sample_with_weights(X, F, 6000, seed=11)
    S = np.einsum("nk,nkd->nd", w, X[F[f]])
    gS = np.zeros_like(S)
    # simulated surface -> model
    d, q = closest_points(S, target_surf)
    ds = np.sqrt(d ** 2 + eps ** 2)
    gS += (S - q) / ds[:, None] / len(S) * 0.5 / size
    # model -> simulated surface
    if samples is None:
        samples = target_surf.sample(3000, seed=7)
    dd, j = cKDTree(S).query(samples)
    diff = S[j] - samples
    dds = np.sqrt(dd ** 2 + eps ** 2)
    np.add.at(gS, j, diff / dds[:, None] / len(samples) * 0.5 / size)
    gX = np.zeros_like(X)
    for k in range(3):
        np.add.at(gX, F[f, k], w[:, k:k + 1] * gS)
    # length and width: the real error, with the push spread over the outermost points
    n_st = len(X) - 2
    Y = X[:n_st]
    for k in (0, 1):
        a = axes[k]
        proj = X @ a
        err = float(proj.max() - proj.min()) / et[k] - 1
        tau = 0.01 * size
        wmax = np.exp((proj[:n_st] - proj.max()) / tau)
        wmax /= wmax.sum()
        wmin = np.exp((proj.min() - proj[:n_st]) / tau)
        wmin /= wmin.sum()
        coef = 0.5 * err / np.sqrt(err ** 2 + delta ** 2) / et[k]
        gX[:n_st] += coef * np.outer(wmax - wmin, a)
    g = gX @ R  # back to the simulation's own frame
    return fit.score, g, fit


# ------------------------------------------------------------------ the optimizer

def _integerize(obj, p0, g, u, eta, v, heights: bool, cut=(1.25, 1.75)):
    """A real plan (whole counts, readable heights) from continuous changes to ``p0``."""
    target = obj.target
    step = obj.kw["step"]
    rs = p0.row_scale * float(np.exp(v))
    levels = target.levels(target.gauge.stitch_h_cm * rs, obj.kw["spacing"])
    c_old = np.array(p0.counts) * np.exp(u)
    want = np.interp(levels / target.D, p0.levels / target.D, c_old)
    counts = dp_counts(want, step, fixed_first=p0.counts[0] if step > 1 else None)
    base = obj.plan(row_scale=rs, counts=counts)
    if not heights:
        return base
    nearest = np.abs(levels[:, None] - p0.levels[None, :]).argmin(axis=1)
    kinds = [["sc"] * counts[0]]
    for r in range(1, len(counts)):
        ids = g.rows[max(1, nearest[r])]
        kinds.append(height_runs(_resample_circular(eta[ids], counts[r]), cut=cut))
    return apply_heights(base, kinds)


def inverse_stuffing(obj, start, *, budget: int = 40, heights: bool = True, per_step: int = 8) -> None:
    """Gradient-guided search on the real pattern. At the current best pattern, the adjoint
    method gives how the score would change with each round's length, each stitch's height and
    the round spacing. From that, candidate patterns are made: whole-number patterns along the
    downhill direction (counts and spacing; separately heights), and the single round changes
    with the largest predicted gain. They are simulated; the best becomes current if it is
    better. Stops when no candidate improves or the budget is used."""
    from .geodesic3d import plan_key
    from .graph import build_graph

    target: GeoTarget = obj.target
    samples = target.surf.sample(3000, seed=7)
    step = obj.kw["step"]
    d_step = step if step > 1 else 1
    cur = start
    begin = obj.sims
    tried: set = set(obj.cache)
    while obj.sims - begin < budget:
        p0 = cur.plan
        sim = cur.sim
        if sim.aux is None:
            break
        g = build_graph(cur.pattern)
        n_r = len(g.rows)
        kinds0 = np.array([HEIGHT.get(st.kind, 1.0) for st in g.stitches])
        free = np.array([st.kind in ("sc", "hdc", "dc") and st.row > 0 and len(st.base) == 1 and
                         sum(1 for o in g.stitches[max(0, st.id - 1):st.id + 2] if o.base == st.base) == 1
                         for st in g.stitches])
        J, dJdx, _ = shape_error(target.surf, sim, np.vstack(p0.points), samples)
        ge = rest_gradient(sim, dJdx)
        a = sim.aux
        kind, owner, rest = a["kind"], a["owner"], a["rest"]
        gu = np.zeros(n_r)
        np.add.at(gu, owner[kind == 0], (ge * rest)[kind == 0])
        sel = (kind == 1) & (owner >= 0)
        geta = np.zeros(len(kinds0))
        np.add.at(geta, owner[sel], (ge * rest / np.maximum(kinds0[np.maximum(owner, 0)], 1e-9))[sel])
        gv = float((ge * rest)[sel].sum())
        geta[~free] = 0
        du = -gu / max(np.abs(gu).max(), 1e-12)
        dv = -float(np.sign(gv)) * min(1.0, abs(gv) / max(np.abs(gu).max(), 1e-12))
        cands = []

        def add(p):
            k = plan_key(p)
            if k not in tried:
                tried.add(k)
                cands.append(p)

        # 1. along the downhill direction for counts and spacing, at growing step sizes
        for alpha in (0.01, 0.02, 0.04, 0.07, 0.12, 0.2):
            if len(cands) >= 3:
                break
            add(_integerize(obj, p0, g, alpha * du, kinds0, 0.5 * alpha * dv, False))
        # 2. single rounds with the largest predicted gain
        moves = []
        for i in range(1, n_r):
            for dlt in (d_step, -d_step):
                n_new = p0.counts[i] + dlt
                if n_new < (step if step > 1 else 3):
                    continue
                moves.append((gu[i] * np.log(n_new / p0.counts[i]), i, dlt))
        moves.sort()
        for gain, i, dlt in moves[:6]:
            if gain >= 0 or len(cands) >= per_step - (2 if heights else 0):
                break
            c = list(p0.counts)
            c[i] += dlt
            if all(b <= 2 * x and 2 * b >= x for x, b in zip(c, c[1:])):
                add(obj.plan(row_scale=p0.row_scale, counts=c))
        # 3. heights along their downhill direction
        if heights and free.any() and np.abs(geta).max() > 0:
            de = -geta / np.abs(geta).max()
            for alpha in (0.3, 0.6, 1.0):
                eta = np.where(free, np.clip(kinds0 + alpha * de, 1.0, 2.0), kinds0)
                if (eta[free] > 1.25).any():
                    add(_integerize(obj, p0, g, np.zeros(n_r), eta, 0.0, True))
        if not cands:
            break
        before = obj.best.fit.score
        for p in cands:
            if obj.sims - begin >= budget:
                break
            obj(p)
        if obj.best.fit.score < before - 1e-9:
            cur = obj.best
        else:
            break
