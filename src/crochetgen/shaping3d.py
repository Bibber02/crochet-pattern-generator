"""Use the simulated shear of the fabric to search *where* to shape a round.

Moving an increase earlier (or a decrease later) moves the bases of the
intervening stitches backward by one place. In a flat stitch cell
of width w and height h, that slide, by a fraction t of a stitch, changes
the two diagonal lengths to hypot(w * (1 +/- t), h). At t=0 their rates
are opposite, +/- w**2 / hypot(w, h). Combining these rates with the
adjoint derivatives of the fit gives a price for sliding each cell.

Prefix sums then price many discrete edits in one pass over the springs.
The linearization ignores the two end cells, curvature and pressure
retuning. It ranks proposals only. Every accepted edit must improve the
actual fit after re-simulating the written stitches.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import live
from .geodesic3d import GeoPlan, GeoResult, GeoTarget, evaluate, plan_key, round_slants
from .inverse3d import shape_error
from .simulate import SHEAR, rest_gradient


# A new increase and decrease pair in a round has to bring the fit at least this much closer (a
# share of the score). On an arm or a leg (a piece left open to be sewn on) pairs that only chase
# small differences, round after round, bend a straight stretch into a curve: there (rounds that
# need less than STRAIGHT rows more height on one side than the other) they have to earn more.
# Where it bends (an ankle) they shape the bend.
PAIR_GAIN = 0.005
PAIR_GAIN_STRAIGHT = 0.03
STRAIGHT = 0.2


def slide_prices(target: GeoTarget, result: GeoResult) -> list[np.ndarray]:
    """Cost of moving the bases backward one stitch at each gap in each round."""
    sim, p = result.sim, result.plan
    a = sim.aux
    shear = a["kind"] == SHEAR
    if not shear.any():
        return []
    _, g, _ = shape_error(target.surf, sim, np.vstack(p.points))
    grad = rest_gradient(sim, g)
    # _structure adds one crossing pair between consecutive operations
    # (none inside an increase). The first diagonal runs backwards from
    # the next base to this output. When the base moves back the current
    # length shrinks, equivalent to increasing its rest length at fixed
    # positions. The other diagonal has the opposite sign.
    # Crossings inside short rows come after the complete rounds. Only
    # price the latter here. Their count can change after a round is traded.
    d = (grad[shear] * a["with_width"][shear]).reshape(-1, 2)[:sum(map(len, p.keys))]
    prices = d[:, 0] - d[:, 1]
    return np.split(prices, np.cumsum([len(k) for k in p.keys[:-1]]))


def _best_edit(keys: list[str], price: np.ndarray) -> tuple[float, list[str]] | None:
    """Best predicted interval in a single pass. Moving a shaping stitch
    costs a difference of two prefix sums, so for each right endpoint
    only the smallest or largest eligible left prefix can win."""
    n = len(keys)
    if n < 4 or any(k not in ("inc", "dec", "sc") for k in keys):
        return None
    prefix = [0.] + price.cumsum().tolist()
    value = {"dec": -1, "sc": 0, "inc": 1}
    low, high = {}, {}
    best = (0., 0, 0)
    for j, b in enumerate(keys):
        for a in low:
            if a == b:
                continue
            sign = 1 if value[a] < value[b] else -1
            i = high[a] if sign > 0 else low[a]
            best = min(best, (sign * (prefix[j] - prefix[i]), i, j))
        if b not in low or prefix[j] < prefix[low[b]]:
            low[b] = j
        if b not in high or prefix[j] > prefix[high[b]]:
            high[b] = j

    # Three sc can become one inc and one dec. Limit this to one
    # compensating pair and leave plain stitches between the ends,
    # including across the round marker. The last two endpoints may
    # exclude i=0 or i=1, so track three different lower bounds.
    if "dec" not in keys or "inc" not in keys:
        for start in range(3):
            lo = hi = None
            for j in range(start + 3, n):
                i = j - 3
                if keys[i-1] == keys[i] == keys[i+1] == "sc":
                    if lo is None or prefix[i] < prefix[lo]:
                        lo = i
                    if hi is None or prefix[i] > prefix[hi]:
                        hi = i
                if lo is None or j > n - 3 + start:
                    continue
                if keys[j-2] == keys[j-1] == keys[j] == keys[(j+1) % n] == "sc":
                    best = min(best, (prefix[lo] - prefix[j], lo, j), (prefix[j] - prefix[hi], hi, j))
    cost, i, j = best
    if cost >= 0:
        return None
    a, b = keys[i], keys[j]
    if a == b:  # add a pair
        if prefix[j] < prefix[i]:
            row = keys[:i] + ["inc"] + keys[i+1:j-1] + ["dec"] + keys[j+1:]
        else:
            row = keys[:i] + ["dec"] + keys[i+2:j] + ["inc"] + keys[j+1:]
    elif "sc" in (a, b):  # move an increase or decrease
        row = keys.copy()
        row[i], row[j] = b, a
    else:  # remove a pair
        row = keys[:i] + ["sc"] + keys[i+1:j] + ["sc", "sc"] + keys[j+1:]
    return cost, row


def proposals(p: GeoPlan, prices: list[np.ndarray]):
    """Try one edit per round, starting with the largest predicted gain."""
    choices = []
    turned = dict(p.turns)
    for i, (keys, price) in enumerate(zip(p.keys, prices)):
        if i + 1 in turned:
            continue  # preserve both the turn boundary and what lies under it
        edit = _best_edit(keys, price)
        if edit is not None:
            choices.append((edit[0], i, edit[1]))
    for _, i, row in sorted(choices):
        keys = p.keys.copy()
        keys[i] = row
        yield replace(p, keys=keys)


def refine_shaping(target: GeoTarget, result: GeoResult, *, budget: int,
                   target_strain: float) -> tuple[GeoResult, int]:
    """Return best result and number of additional simulations."""
    best = result
    seen = {plan_key(best.plan)}
    sims = 0
    kw = dict(name=result.pattern.name, terms=result.pattern.terms, step=result.step,
              spacing=result.spacing, target_strain=target_strain, compression=result.compression)
    slants = round_slants(target, best.plan) if target.open else None  # counts and rounds stay put
    while sims < budget and not live.stopped():
        prices = slide_prices(target, best)
        if not prices:
            break
        start = best
        for p in proposals(start.plan, prices):
            if sims >= budget or live.stopped():
                break
            key = plan_key(p)
            if key in seen:
                continue
            seen.add(key)
            other = evaluate(target, p, **kw)
            sims += 1
            # Charge for extra instructions. A new pair should help
            # appreciably more than solver noise or a small rotation.
            added = [i for i, (a, b) in enumerate(zip(p.keys, start.plan.keys)) if len(a) < len(b)]
            straight = target.open and any(slants[i + 1] < STRAIGHT for i in added)
            margin = (PAIR_GAIN_STRAIGHT if straight else PAIR_GAIN) * best.fit.score if added else 1e-6
            if other.sim.converged and other.fit.score < best.fit.score - margin:
                best = other
                break
        if best is start:
            break
    return best, sims
