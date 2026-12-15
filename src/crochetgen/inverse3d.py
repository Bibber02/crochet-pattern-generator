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

from .geodesic3d import GeoPlan, GeoTarget, plan, to_pattern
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
    return GeoPlan(p.counts, p.levels, p.points, keys, p.path_len, p.row_scale, chain=p.chain)


def _resample_circular(v: np.ndarray, n: int) -> np.ndarray:
    m = len(v)
    src = (np.arange(m) + 0.5) / m
    dst = (np.arange(n) + 0.5) / n
    return np.interp(dst, np.r_[src - 1, src, src + 1], np.r_[v, v, v])


# ------------------------------------------------------------------ the shape error and its gradient

def shape_error(target_surf, sim, guide=None, delta: float = 0.005):
    """The score (``compare3d.surface_fit``) and a gradient of a smooth version of it with respect
    to the simulated positions: the mean distance both ways as a fraction of the model's length,
    plus the size error averaged over all directions. Everything is measured at the same points
    as the score itself, so the gradient points where the score goes down."""
    from .compare3d import DIRECTIONS, ModelIndex, align, best_turn, guided_stitches, kabsch, measure

    index = ModelIndex.of(target_surf)
    X0, F = sim.positions, sim.triangles
    if guide is not None:
        R, t = kabsch(guided_stitches(sim, guide), guide)
        X, _ = align(index, X0 @ R.T + t, F)
    else:
        X = best_turn(index, X0, F)
    fit, D = measure(index, X, F)
    R, _ = kabsch(X0, X)
    eps = 1e-3 * index.size
    n = len(X)
    gX = np.zeros_like(X)

    def push(i, g):
        for k in range(3):
            gX[:, k] += np.bincount(i, g[:, k], minlength=n)

    # simulated surface -> model: the middles push their three corners
    g = (D.mid - D.q_mid) * (D.w_mid / np.sqrt(D.d_mid ** 2 + eps ** 2))[:, None] * (0.5 / index.size)
    for k in range(3):
        push(F[:, k], g / 3)
    gX += (X - D.q_vert) * (D.w_vert / np.sqrt(D.d_vert ** 2 + eps ** 2))[:, None] * (0.5 / index.size)
    # model -> simulated surface: each point pulls the triangle closest to it, shared over its corners
    g = (D.q_model - index.check) / np.sqrt(D.d_model ** 2 + eps ** 2)[:, None] * (0.5 / index.size * D.w_model)[:, None]
    f = F[D.face]
    A, B, C = X[f[:, 0]], X[f[:, 1]], X[f[:, 2]]
    N = np.cross(B - A, C - A)
    NN = np.maximum(np.einsum("ij,ij->i", N, N), 1e-300)
    wb = np.einsum("ij,ij->i", np.cross(D.q_model - A, C - A), N) / NN
    wc = np.einsum("ij,ij->i", np.cross(B - A, D.q_model - A), N) / NN
    for k, w in ((0, 1 - wb - wc), (1, wb), (2, wc)):
        push(f[:, k], g * w[:, None])
    # the size across in every direction: the push is spread over the outermost points
    P = X @ DIRECTIONS.T
    P[np.bincount(F.ravel(), minlength=n) == 0] = P[F[0, 0]]  # the helper point of an open end has no size
    hi, lo = P.max(axis=0), P.min(axis=0)
    err = (hi - lo) / index.across - 1
    tau = 0.01 * index.size
    wmax, wmin = np.exp((P - hi) / tau), np.exp((lo - P) / tau)
    coef = 0.1 * err / np.sqrt(err ** 2 + delta ** 2) / index.across / len(DIRECTIONS)
    gX += ((wmax / wmax.sum(axis=0) - wmin / wmin.sum(axis=0)) * coef) @ DIRECTIONS
    return fit.score, gX @ R, fit  # back to the simulation's own frame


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

    target: GeoTarget = obj.target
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
        g = sim.graph
        n_r = len(g.rows)
        kinds0 = np.array([HEIGHT.get(st.kind, 1.0) for st in g.stitches])
        free = np.array([st.kind in ("sc", "hdc", "dc") and st.row > 0 and len(st.base) == 1 and
                         sum(1 for o in g.stitches[max(0, st.id - 1):st.id + 2] if o.base == st.base) == 1
                         for st in g.stitches])
        J, dJdx, _ = shape_error(target.surf, sim, np.vstack(p0.points))
        ge = rest_gradient(sim, dJdx)
        a = sim.aux
        kind, owner, rest = a["kind"], a["owner"], a["rest"]
        gu, gv = size_gradient(sim, ge, n_r)
        sel = (kind == 1) & (owner >= 0)
        geta = np.zeros(len(kinds0))
        np.add.at(geta, owner[sel], (ge * rest / np.maximum(kinds0[np.maximum(owner, 0)], 1e-9))[sel])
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


def size_gradient(sim, ge: np.ndarray, n_rounds: int) -> tuple[np.ndarray, float]:
    """From dJ/d(rest length): how J changes with the log of each round's stitch width, and with
    the log of the stitch height. Every spring that gets longer counts: the stitches themselves, the
    diagonals across them and the bend of the round."""
    a = sim.aux
    wide = a["with_width"] > 0
    gu = np.bincount(a["owner"][wide], (ge * a["with_width"])[wide], minlength=n_rounds)
    return gu, float(ge @ a["with_height"])


# ------------------------------------------------------------------ continuous first, whole numbers after

def relax(target: GeoTarget, start, *, steps: int = 15, smooth: float = 2e-4):
    """The round lengths and round height that would fit the model best if stitches could be
    fractional, starting from a real pattern ``start`` (a GeoResult).

    The stitches stay as they are; each round's stitches get a width factor and all of them
    one height factor. Every step reuses the last shape and the same filling or fixed pressure (a few
    milliseconds, as it hardly changes) and gets the exact downhill direction from the
    adjoint method, so a dozen steps settle all rounds at once, where changing whole counts one
    round at a time needs hundreds of simulations. Returns (log width factor per round, log
    height factor, simulations used)."""
    from scipy.optimize import minimize

    p0, sim0 = start.plan, start.sim
    g = sim0.graph
    n_r = len(g.rows)
    kinds0 = np.array([HEIGHT.get(st.kind, 1.0) for st in g.stitches])
    guide = np.vstack(p0.points)
    filling = sim0.aux.get("filling")
    pressure = sim0.aux["p"] if filling is None else None
    # a round more or less off its neighbours' trend is noise, not shape
    D2 = np.diff(np.eye(n_r), 2, axis=0) if n_r > 2 else np.zeros((1, n_r))
    last = {"x": sim0.positions, "n": 0}

    def value(z):
        u, v = z[:n_r], float(z[n_r])
        sim = simulate(start.pattern, target.gauge, pressure=pressure, x0=last["x"], round_scale=np.exp(u),
                       height=kinds0 * np.exp(v), compression=start.compression, closed=not target.open,
                       rim=p0.points[-1] if target.open else None, filling=filling,
                       material=sim0.aux.get("material"))
        last["x"], last["n"] = sim.positions, last["n"] + 1
        J, dJdx, _ = shape_error(target.surf, sim, guide)
        gu, gv = size_gradient(sim, rest_gradient(sim, dJdx), n_r)
        bump = D2 @ u
        return (J + smooth * float(bump @ bump) * n_r,
                np.r_[gu + 2 * smooth * n_r * (D2.T @ bump), gv])

    # the score is a few hundredths; scaled so the optimizer's first step is a few percent of size
    res = minimize(lambda z: tuple(20 * q for q in value(z)), np.zeros(n_r + 1), jac=True, method="L-BFGS-B",
                   bounds=[(-0.25, 0.25)] * n_r + [(-0.2, 0.2)],
                   options=dict(maxiter=steps, maxfun=int(1.5 * steps) + 2, ftol=1e-4))
    return res.x[:n_r], float(res.x[n_r]), last["n"]


def relaxed_search(obj, start, *, budget: int = 40, rounds: int = 4) -> None:
    """Search by relaxing (``relax``), writing the result as a real pattern (``dp_counts``: the
    closest workable whole counts), simulating that, and starting again from the best until it
    no longer helps. Then the single-round changes the gradient predicts to help most."""
    begin = obj.sims
    cur = start
    target: GeoTarget = obj.target
    for _ in range(rounds):
        if obj.sims - begin >= budget or cur.sim.aux is None:
            break
        before = obj.best.fit.score
        u, v, n = relax(target, cur)
        obj.sims += (n + 1) // 2  # each costs about half a full simulation
        found = None
        for f in (1.0, 0.6):  # all the way, and a little short of it
            p = _integerize(obj, cur.plan, cur.sim.graph, f * u, None, f * v, False)
            s = obj(p)
            if found is None or s < found:
                found = s
        if not obj.best.fit.score < before - 1e-4:
            break
        cur = obj.best
    inverse_stuffing(obj, obj.best, budget=max(0, budget - (obj.sims - begin)), heights=False)
