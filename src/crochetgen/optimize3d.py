"""Optimizers for the 3D pattern search, compared in ``bench/optbench.py``.

Every candidate pattern costs one full stuffed simulation, so all methods share an
``Objective`` that caches results by pattern (two settings that round to the same pattern
are simulated once) and counts simulations, which is the budget the methods are compared on.

- ``rule``: the correction rule from milestone 5 (``geodesic3d.refine``).
- ``cma``: CMA-ES, a derivative-free evolution strategy, over a smooth count correction
  (8 control points along the piece) plus the overall round spacing.
- ``counts``: local search directly on the integer stitch counts (one round at a time).
- multistart: start points spread evenly over the model (farthest-point sampling), screened
  with a short run, the best few refined fully.
"""

from __future__ import annotations

import numpy as np

from . import live
from .geodesic3d import GeoResult, GeoTarget, evaluate, plan, plan_key, refine
from .mesh3d import Surface

K_CTRL = 8


class _Seen:
    """What the cache keeps of a pattern that is not the best: its score and the settings that
    made it. A full result holds the whole simulation (several MB on a large model), and a
    search keeps hundreds, once per processor core."""

    __slots__ = ("fit", "state", "counts")

    def __init__(self, res):
        self.fit, self.state, self.counts = res.fit, res.state, res.counts


class Objective:
    def __init__(self, target: GeoTarget, *, step: int, spacing: str, name: str = "x", terms=None,
                 target_strain: float = 0.05, compression: float = 0.5):
        from .stitches import Terms

        self.target = target
        self.kw = dict(name=name, terms=terms or Terms.US, spacing=spacing, step=step,
                       target_strain=target_strain, compression=compression)
        self.cache: dict = {}
        self.sims = 0
        self.best: GeoResult | None = None
        self.trace: list[float] = []  # best score after each simulation

    def plan(self, **kw):
        return plan(self.target, step=self.kw["step"], spacing=self.kw["spacing"], **kw)

    def __call__(self, p) -> float:
        key = plan_key(p)
        if key not in self.cache:
            if self.best is not None and live.stopped():
                raise live.Stopped

            res = evaluate(self.target, p, **self.kw)
            if getattr(p, "theta", None) is not None:
                th = p.theta
                res.state = (CTRL_U, np.exp(th[:K_CTRL]), float(np.exp(np.clip(th[K_CTRL], -0.4, 0.4))))
            self.sims += 1
            self._keep(key, res)
            self.trace.append(self.best.fit.score)
        return self.cache[key].fit.score

    def add(self, res: GeoResult, sims: int) -> None:
        """Count a result found by another method (e.g. the rule) against this objective."""
        for _ in range(sims):
            self.sims += 1
            self.trace.append(min(self.best.fit.score if self.best else np.inf, res.fit.score))
        self._keep(plan_key(res.plan), res)

    def _keep(self, key, res: GeoResult) -> None:
        """Only the best result is kept whole; the others shrink to their score and settings."""
        if self.best is None or res.fit.score < self.best.fit.score:
            if self.best is not None:
                self.cache[plan_key(self.best.plan)] = _Seen(self.best)
            self.best = res
            self.cache[key] = res
        else:
            self.cache[key] = _Seen(res)


# ------------------------------------------------------------------ parameters <-> plan

CTRL_U = np.linspace(0, 1, K_CTRL)


def theta_plan(obj: Objective, theta: np.ndarray):
    logc, log_rs = theta[:K_CTRL], theta[K_CTRL]
    corr = lambda u: np.exp(np.interp(u, CTRL_U, logc))
    p = obj.plan(row_scale=float(np.exp(np.clip(log_rs, -0.4, 0.4))), correction=corr)
    p.theta = np.array(theta, float)
    return p


def theta_from_state(state) -> np.ndarray:
    if state is None:
        return np.zeros(K_CTRL + 1)
    cu, cv, rs = state
    return np.r_[np.log(np.interp(CTRL_U, cu, cv)), np.log(rs)]


# ------------------------------------------------------------------ CMA-ES

class GPSurrogate:
    """A small Gaussian-process regression (RBF kernel) on the scores seen so far: a cheap
    stand-in for the simulator, used only to decide which candidates are worth simulating."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.mu, self.sd = X.mean(axis=0), X.std(axis=0) + 1e-9
        Z = (X - self.mu) / self.sd
        d = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
        self.ell = float(np.median(d[d > 0])) if (d > 0).any() else 1.0
        self.Z, self.ym = Z, float(y.mean())
        K = np.exp(-0.5 * (d / self.ell) ** 2) + 1e-4 * np.eye(len(Z))
        self.alpha = np.linalg.solve(K, y - self.ym)

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        d = np.sqrt(((Z[:, None] - self.Z[None]) ** 2).sum(-1))
        return self.ym + np.exp(-0.5 * (d / self.ell) ** 2) @ self.alpha


def cma(obj: Objective, theta0: np.ndarray, *, sigma: float = 0.08, budget: int = 60, seed: int = 0,
        lam: int | None = None, surrogate: bool = False) -> np.ndarray:
    """(mu/mu_w, lambda)-CMA-ES (Hansen's tutorial form). Stops after ``budget`` new simulations, or
    when it only proposes patterns that were simulated before (with counts in sixes there are few).
    ``surrogate``: draw three times as many candidates and simulate only the ones a Gaussian
    process fitted to all scores so far predicts to be best (surrogate-assisted pre-selection)."""
    rng = np.random.default_rng(seed)
    n = len(theta0)
    lam = lam or 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = theta0.astype(float).copy()
    pc, ps = np.zeros(n), np.zeros(n)
    B, D, C = np.eye(n), np.ones(n), np.eye(n)
    start = obj.sims
    gen = 0
    if budget <= 0:
        return m
    best_theta, best_f = m.copy(), obj(theta_plan(obj, m))
    archive_x, archive_f = [m.copy()], [best_f]
    stale = 0
    while obj.sims - start < budget and stale < 3:
        gen += 1
        had = obj.sims
        if surrogate and len(archive_x) >= 2 * n + 2:
            z = rng.standard_normal((3 * lam, n))
            y = z @ (B * D).T
            x = m + sigma * y
            pred = GPSurrogate(np.array(archive_x), np.array(archive_f)).predict(x)
            keep = np.argsort(pred)[:lam]
            y, x = y[keep], x[keep]
        else:
            z = rng.standard_normal((lam, n))
            y = z @ (B * D).T
            x = m + sigma * y
        f = []
        for xi in x:
            if obj.sims - start >= budget:  # out of simulations part-way through a generation
                break
            f.append(obj(theta_plan(obj, xi)))
            archive_x.append(xi.copy())
            archive_f.append(f[-1])
            if f[-1] < best_f:
                best_f, best_theta = f[-1], xi.copy()
        if len(f) < lam:
            break
        stale = stale + 1 if obj.sims == had else 0
        f = np.array(f)
        order = np.argsort(f, kind="stable")
        ys = y[order[:mu]]
        yw = w @ ys
        m = m + sigma * yw
        cinv = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (cinv @ yw)
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chi < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (ys.T * w) @ ys)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chi - 1))
        sigma = float(np.clip(sigma, 1e-4, 0.5))
        C = np.triu(C) + np.triu(C, 1).T
        d2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(d2, 1e-20))
    return best_theta


# ------------------------------------------------------------------ direct count search

def _ok(counts, step) -> bool:
    low = step if step > 1 else 3
    if min(counts) < low:
        return False
    return all(b <= 2 * a and 2 * b >= a for a, b in zip(counts, counts[1:]))


def count_search(obj: Objective, start: GeoResult, *, budget: int = 60) -> None:
    """First-improvement local search: change one round's count by one step (or the round
    spacing by 2%), keep the change if the simulated piece gets closer, until nothing helps."""
    step = obj.kw["step"]
    d = step if step > 1 else 1
    rs = start.plan.row_scale
    counts = list(start.counts)
    cur = obj(obj.plan(row_scale=rs, counts=counts))
    begin = obj.sims
    improved = True
    while improved and obj.sims - begin < budget:
        improved = False
        # rounds in order of how far they are from the model
        res = obj.best if obj.best is not None and obj.best.counts == counts else start
        per = np.array([res.vdist[r].mean() for r in res.sim.rounds]) if len(res.sim.rounds) == len(counts) \
            else np.zeros(len(counts))
        for i in np.argsort(per)[::-1]:
            for delta in (d, -d):
                if obj.sims - begin >= budget:
                    break
                trial = list(counts)
                trial[i] += delta
                if not _ok(trial, step):
                    continue
                f = obj(obj.plan(row_scale=rs, counts=trial))
                if f < cur - 1e-6:
                    counts, cur, improved = trial, f, True
                    break
            if improved or obj.sims - begin >= budget:
                break


# ------------------------------------------------------------------ start points

def fps_seeds(surf: Surface, n: int, first: list[int] | None = None, among: np.ndarray | None = None) -> list[int]:
    """``n`` vertices spread evenly over the surface (farthest-point sampling), or over the
    vertices ``among``."""
    V = surf.V
    out = np.ones(len(V), dtype=bool)
    out[slice(None) if among is None else among] = False
    chosen = list(first or [int(np.argmin(V[:, 2]))])
    d = np.min(np.linalg.norm(V[:, None, :] - V[chosen][None], axis=2), axis=1)
    while len(chosen) < n:
        i = int(np.argmax(np.where(out, -1.0, d)))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(V - V[i], axis=1))
    return chosen


# ------------------------------------------------------------------ pipelines

def run_method(target: GeoTarget, method: str, *, step: int, spacing: str, budget: int, seed: int = 0,
               **kw) -> Objective:
    """One optimizer on one start point and spacing, ``budget`` simulations at most. When the
    person asks to stop (``live.stopped()``), it returns at once with the best so far."""
    obj = Objective(target, step=step, spacing=spacing, **kw)
    try:
        _run_method(obj, target, method, step=step, spacing=spacing, budget=budget, seed=seed)
    except live.Stopped:
        pass
    return obj


def _run_method(obj: Objective, target: GeoTarget, method: str, *, step: int, spacing: str, budget: int,
                seed: int) -> None:
    rkw = dict(name=obj.kw["name"], terms=obj.kw["terms"], step=step, spacing=spacing,
               target_strain=obj.kw["target_strain"], compression=obj.kw["compression"])
    if method == "rule":
        r = refine(target, iterations=min(budget, 10), **rkw)
        obj.add(r, len(r.history))
    elif method == "rule-restarts":  # the rule from several perturbed starting corrections
        rng = np.random.default_rng(seed)
        r = refine(target, iterations=10, **rkw)
        obj.add(r, len(r.history))
        while obj.sims < budget:
            th = theta_from_state(obj.best.state) + rng.normal(0, 0.06, K_CTRL + 1)
            st = (CTRL_U, np.exp(th[:K_CTRL]), float(np.exp(th[K_CTRL])))
            r = refine(target, iterations=min(10, budget - obj.sims), start=st, **rkw)
            obj.add(r, len(r.history))
    elif method == "cma":
        cma(obj, np.zeros(K_CTRL + 1), budget=budget, seed=seed)
    elif method == "rule+cma":
        r = refine(target, iterations=10, **rkw)
        obj.add(r, len(r.history))
        cma(obj, theta_from_state(r.state), sigma=0.04, budget=budget - obj.sims, seed=seed)
    elif method == "rule+scma":
        r = refine(target, iterations=10, **rkw)
        obj.add(r, len(r.history))
        cma(obj, theta_from_state(r.state), sigma=0.04, budget=budget - obj.sims, seed=seed, surrogate=True)
    elif method == "rule+counts":
        r = refine(target, iterations=10, **rkw)
        obj.add(r, len(r.history))
        count_search(obj, r, budget=budget - obj.sims)
    elif method == "rule+cma+counts":
        r = refine(target, iterations=10, **rkw)
        obj.add(r, len(r.history))
        cma(obj, theta_from_state(r.state), sigma=0.04, budget=(budget - obj.sims) // 2, seed=seed)
        count_search(obj, obj.best, budget=budget - obj.sims)
    elif method == "portfolio":
        portfolio(obj, target, budget=budget, seed=seed, rkw=rkw)
    elif method in ("hybrid", "hybrid-sc"):
        hybrid(obj, target, budget=budget, seed=seed, rkw=rkw, heights=method == "hybrid")
    elif method in ("relax", "relax+counts"):
        from .inverse3d import relaxed_search

        r = refine(target, iterations=4, **rkw)
        obj.add(r, len(r.history))
        relaxed_search(obj, r, budget=budget - obj.sims)
        if method == "relax+counts":
            count_search(obj, obj.best, budget=budget - obj.sims)
    elif method in ("inverse", "inverse-sc"):
        from .inverse3d import inverse_stuffing

        r = refine(target, iterations=10, **rkw)
        obj.add(r, len(r.history))
        inverse_stuffing(obj, r, budget=budget - obj.sims, heights=method == "inverse")
    elif method in ("portfolio+inverse", "portfolio+inverse-sc"):
        from .inverse3d import inverse_stuffing

        portfolio(obj, target, budget=budget // 2, seed=seed, rkw=rkw)
        inverse_stuffing(obj, obj.best, budget=budget - obj.sims, heights=not method.endswith("-sc"))
    else:
        raise ValueError(method)


def _best_state(obj: Objective):
    with_state = [r for r in obj.cache.values() if r.state is not None]
    return min(with_state, key=lambda r: r.fit.score).state if with_state else None


def portfolio(obj: Objective, target: GeoTarget, *, budget: int, seed: int = 0, rkw: dict) -> None:
    """The rule, then restarts of the rule around the best (a quarter of the budget), CMA-ES
    from the best (a quarter), and the round-count search from the best (the rest)."""
    rng = np.random.default_rng(seed)
    r = refine(target, iterations=10, **rkw)
    obj.add(r, len(r.history))
    stop = obj.sims + (budget - obj.sims) // 4
    while obj.sims < stop:
        th = theta_from_state(_best_state(obj)) + rng.normal(0, 0.06, K_CTRL + 1)
        st = (CTRL_U, np.exp(th[:K_CTRL]), float(np.exp(th[K_CTRL])))
        r = refine(target, iterations=min(10, stop - obj.sims), start=st, **rkw)
        obj.add(r, len(r.history))
    cma(obj, theta_from_state(_best_state(obj)), sigma=0.04, budget=(budget - obj.sims) // 2, seed=seed)
    count_search(obj, obj.best, budget=budget - obj.sims)


def hybrid(obj: Objective, target: GeoTarget, *, budget: int, seed: int = 0, rkw: dict, heights: bool = True) -> None:
    """Gradient-guided search first (cheap, big steps), then the round-count search, then a
    restart of the rule or CMA-ES from the best, in turns, until the budget is used. Each stage
    stops by itself when it is stuck, so no simulations are wasted on a dead end."""
    from .inverse3d import inverse_stuffing

    rng = np.random.default_rng(seed)
    r = refine(target, iterations=10, **rkw)
    obj.add(r, len(r.history))
    turn = stuck = 0
    while obj.sims < budget:
        before, used = obj.best.fit.score, obj.sims
        inverse_stuffing(obj, obj.best, budget=budget - obj.sims, heights=heights)
        count_search(obj, obj.best, budget=min(budget - obj.sims, 30))
        if obj.sims < budget:
            chunk = min(budget - obj.sims, 16)
            if turn % 2 == 0:
                cma(obj, theta_from_state(_best_state(obj)), sigma=0.04, budget=chunk, seed=seed + turn)
            else:
                th = theta_from_state(_best_state(obj)) + rng.normal(0, 0.06, K_CTRL + 1)
                st = (CTRL_U, np.exp(th[:K_CTRL]), float(np.exp(th[K_CTRL])))
                r = refine(target, iterations=min(10, chunk), start=st, **rkw)
                obj.add(r, len(r.history))
        turn += 1
        stuck = stuck + 1 if obj.sims - used < 4 and obj.best.fit.score >= before else 0
        if stuck == 2 or obj.sims == used:  # hardly anything left to try
            break
