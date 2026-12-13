"""Select paired short rows by predicting where extra length helps.

The outside of a tube bent through theta needs 2*r*theta more fabric
than the inside. A turn and return add twice the row height over one arc.
An adjoint solve estimates the value of that length at every stitch.
We also try trading a full round for the pair to avoid elongating the tube.
Only the discrete, re-simulated pattern is scored.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import live
from .checker import Severity, check
from .geodesic3d import GeoPlan, GeoResult, GeoTarget, _fmt, _target, evaluate, finalize, plan_key, to_pattern
from .inverse3d import shape_error
from .pattern import ShortRows
from .simulate import STEM, rest_gradient


def height_prices(target: GeoTarget, result: GeoResult) -> list[np.ndarray]:
    """Approximate change in loss for one extra sc height per live stitch."""
    sim = result.sim
    _, g, _ = shape_error(target.surf, sim, np.vstack(result.plan.points))
    grad = rest_gradient(sim, g)
    stems = sim.aux["kind"] == STEM
    costs = np.bincount(sim.aux["owner"][stems], grad[stems], minlength=sim.bottom)
    return [costs[row] * target.gauge.stitch_h_cm for row in sim.rounds]


def _insert(p: GeoPlan, r: int, turn: ShortRows, drop: int | None) -> GeoPlan:
    """A round with equal input and output counts can also be taken out.
    Keep the final rim and move subsequent round numbers with their data."""
    turns = dict(p.turns)
    turns[r] = turn
    if drop is None:
        return replace(p, turns=tuple(sorted(turns.items())))
    moved = tuple(sorted((i - int(i > drop), t) for i, t in turns.items()))
    return replace(p, turns=moved, counts=p.counts[:drop] + p.counts[drop+1:],
                   levels=np.delete(p.levels, drop), points=p.points[:drop] + p.points[drop+1:],
                   keys=p.keys[:drop-1] + p.keys[drop:])


def candidates(p: GeoPlan, prices: list[np.ndarray]):
    """Rank arcs using prefix sums, alternating different widths and sites.
    Avoid stacking turns or putting one on either end of the piece."""
    choices = []
    occupied = dict(p.turns)
    for r in range(2, len(p.counts) - 2):
        m = p.counts[r]
        if m < 6 or any(abs(r - t) < 2 for t in occupied):
            continue
        keys = p.keys[r-1]
        ends = np.cumsum([2 if k == "inc" else 1 for k in keys])
        prefix = np.r_[0., np.cumsum(prices[r])]
        drops = [d for d in (r+1, r-1) if d >= 2 and p.counts[d] == p.counts[d-1]
                 and all(abs(d - t) > 1 for t in occupied)]
        widths = sorted({max(2, round(m * f)) for f in (0.18, 0.3, 0.42, 0.55, 0.65)})
        for width in widths:
            end = ends[ends >= width]
            cost = 2 * (prefix[end] - prefix[end - width])
            j = int(np.argmin(cost))
            turn = ShortRows(int(end[j]), width)
            for drop in [None, *drops]:
                price = float(cost[j]) - (prices[drop].sum() if drop is not None else 0.)
                # Longer intervals have larger predicted changes and
                # greater error in the first-order approximation.
                length = 2 * width if drop is None else m
                choices.append((price / np.sqrt(length), r, turn, drop))
    # Keep one option at each site before trying its other variants.
    ranked = []
    seen = {}
    for price, r, turn, drop in sorted(choices, key=lambda x: x[0]):
        index = (r, drop is None)
        rank = seen.get(index, 0)
        seen[index] = rank + 1
        ranked.append((rank, price, r, turn, drop))
    for _, _, r, turn, drop in sorted(ranked, key=lambda x: (x[0], x[1])):
        yield _insert(p, r, turn, drop)


def _improves(other, start):
    return (other.sim.converged and other.fit.score < 0.98 * start.fit.score
            and other.fit.shape_err_mean < start.fit.shape_err_mean
            and other.fit.shape_err_max < 1.2 * start.fit.shape_err_max
            and other.sim.max_strain < max(0.38, start.sim.max_strain))


def _stagger_plans(p: GeoPlan, last: int):
    """Move one shaping operation in the three rounds ending at a warning.
    'last' is the written round number. Preserve every turn and live count."""
    for r in range(last - 1, max(0, last - 4), -1):
        if r in dict(p.turns):
            continue
        row = p.keys[r - 1]
        for i, op in enumerate(row):
            if op not in ("inc", "dec"):
                continue
            for j, other in enumerate(row):
                if other == "sc":
                    keys = p.keys.copy()
                    keys[r - 1] = row.copy()
                    keys[r - 1][i], keys[r - 1][j] = other, op
                    yield replace(p, keys=keys)


def _sharp_edges(sim):
    import trimesh

    mesh = trimesh.Trimesh(sim.positions, sim.triangles, process=False)
    return int(np.count_nonzero(mesh.face_adjacency_angles > np.pi / 3))


def stagger(target, result, budget, target_strain):
    """A turn can change where ordinary shaping should go. Clear a stacking
    warning only if that also improves fit without adding sharp mesh edges."""
    issues = [i for i in check(result.pattern) if i.severity is Severity.WARNING]
    best, sims = result, 0
    if not issues:
        return best, sims
    limit = _sharp_edges(result.sim)
    name, terms = result.pattern.name, result.pattern.terms
    for p in _stagger_plans(result.plan, issues[0].row):
        if sims >= budget or live.stopped():
            break
        if len(check(to_pattern(p, name, terms, tidy=False))) >= len(issues):
            continue
        other = evaluate(target, p, name=name, terms=terms, spacing=result.spacing, step=result.step,
                         compression=result.compression, target_strain=target_strain)
        sims += 1
        if _improves(other, result) and other.fit.score < best.fit.score and _sharp_edges(other.sim) <= limit:
            best = other
    return best, sims


def refine_short_rows(target: GeoTarget, result: GeoResult, *, budget: int,
                      target_strain: float, shortlist=None) -> tuple[GeoResult, int]:
    """Try pairs of turns after ordinary shaping has converged."""
    best = result
    seen = {plan_key(result.plan)}
    sims = 0
    kw = dict(name=result.pattern.name, terms=result.pattern.terms, step=result.step,
              spacing=result.spacing, target_strain=target_strain, compression=result.compression)
    while sims < budget and not live.stopped() and len(best.plan.turns) < 3:
        start = best
        prices = height_prices(target, start)
        until = min(budget, sims + max(12, budget // 2))
        for plan in candidates(start.plan, prices):
            if sims >= until or live.stopped():
                break
            key = plan_key(plan)
            if key in seen:
                continue
            seen.add(key)
            other = evaluate(target, plan, **kw)
            sims += 1
            if shortlist is not None and _improves(other, result):
                shortlist.append(other)
                shortlist.sort(key=lambda c: c.fit.score)
                del shortlist[5:]
            if other.fit.score < best.fit.score and _improves(other, start):
                best = other
        if best is start:
            break
    return best, sims


def try_short_rows(result: GeoResult, *, effort, target_strain, hand, log=None,
                   choose=None, coords=None) -> GeoResult:
    """Refine a complete piece. A multi-piece model can compare alternatives
    on the sewn toy before accepting any turns."""
    from .shaping3d import refine_shaping

    if live.stopped() or len(result.counts) < 5 or max(result.counts[2:-2]) < 6:
        return result
    say = log or (lambda *_: None)
    budget = {"quick": 16, "normal": 96, "thorough": 192}[effort]
    target = _target(result.target, result.seed, result.gauge, hand)
    live.expect(budget + budget // 3 + budget // 4)
    say("testing pairs of short rows")
    options = []
    best, sims = refine_short_rows(target, result, budget=budget, target_strain=target_strain,
                                   shortlist=options)
    if best is not result and not live.stopped():
        # A turn can make a former increase/decrease pair unnecessary.
        refined, more = refine_shaping(target, best, budget=budget // 3, target_strain=target_strain)
        sims += more
        if refined is not best and _improves(refined, result):
            options.append(refined)
            best = refined
    if choose is not None and options:
        best = choose(result, options)
    if best is not result and not live.stopped():
        cleaner, more = stagger(target, best, budget // 4, target_strain)
        sims += more
        if cleaner is not best:
            best = choose(best, [cleaner]) if choose is not None else cleaner
    message = (f"short rows: {sims} extra simulations, {len(best.plan.turns)} pair(s) kept, "
               f"score {result.fit.score:.4f} -> {best.fit.score:.4f}")
    say(message)
    best.sims_total = result.sims_total + sims
    best.tried = [*result.tried, message]
    if best is result:
        return result
    best.gauge = result.gauge
    best.history = result.history + [(len(best.counts), best.fit)]
    return finalize(best, target, coords or _fmt)
