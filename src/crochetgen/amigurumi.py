"""Round 3D shapes (amigurumi) from a profile, checked and refined with the simulator.

1. **Plan.** Rounds are spaced one stitch height apart along the outline (for
   a shape round in cross-section this is exactly the geodesic distance from
   the start point that AmiGo uses). A round's stitch count is its
   circumference divided by the stitch width.
2. **Simulate** the stuffed result of that pattern.
3. **Compare** the simulated outline with the target, point by point along
   the outline, and measure height, width and shape error.
4. **Refine.** Where the simulated piece is too wide or narrow, scale that
   part's stitch counts; if the outline came out too long or short, change
   the number of rounds. Repeat and keep the best pattern found.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import live
from .chart2d import Gauge
from .checker import check, errors
from .pattern import Pattern
from .profile3d import Profile
from .rounds import pattern_from_counts
from .simulate import SimResult, simulate
from .stitches import Terms


@dataclass
class Fit:
    height_err: float  # simulated / target - 1
    width_err: float
    shape_err_mean: float  # mean outline distance, as a fraction of the target's largest size
    shape_err_max: float
    # how far off the size across is, averaged over all directions (3D comparisons only). Length
    # and width alone jump about when the piece turns a little, or when the model has no clear
    # longest side
    size_err: float | None = None
    seam_err: float = 0.0  # gap and edge-size mismatch, relative to the piece's length

    @property
    def score(self) -> float:
        size = 0.5 * abs(self.height_err) + 0.5 * abs(self.width_err) if self.size_err is None else self.size_err
        return self.shape_err_mean + (size if self.size_err is None else 0.1 * size) + 0.3 * self.seam_err


@dataclass
class AmiResult:
    pattern: Pattern
    counts: list[int]
    sim: SimResult
    fit: Fit
    target: Profile
    history: list[tuple[int, Fit]] = field(default_factory=list)  # (rounds, fit) per iteration
    warnings: list[str] = field(default_factory=list)


def _feasible(targets: np.ndarray, step: int = 1, first_max: int = 10) -> list[int]:
    """Round each target count, then repair: at most double / halve per round.

    ``step`` > 1 keeps every count a multiple of ``step`` (6 gives the familiar
    "(sc 3, inc) x6" rounds that are easy to follow); the simulator then shows how
    much shape that costs, and the refinement loop works within that rule.
    """
    def snap(x, up=False):
        if step <= 1:
            return int(np.ceil(x)) if up else int(round(x))
        q = x / step
        return step * max(1, int(np.ceil(q - 1e-9)) if up else int(round(q)))

    low = step if step > 1 else 3
    n = [max(low, snap(t)) for t in targets]
    n[0] = step if step > 1 else min(max(n[0], 4), first_max)
    for _ in range(3):
        for i in range(1, len(n)):
            n[i] = min(max(n[i], snap(n[i - 1] / 2, up=True), low), 2 * n[i - 1])
        for i in range(len(n) - 2, 0, -1):  # also repair going backwards (closing end)
            n[i] = min(max(n[i], snap(n[i + 1] / 2, up=True), low), 2 * n[i + 1])
    return n


def plan_counts(profile: Profile, gauge: Gauge, *, row_scale: float = 1.0,
                correction=None, step: int = 6) -> tuple[list[int], np.ndarray]:
    """Stitch counts per round and each round's position along the outline (0..1)."""
    h = gauge.stitch_h_cm * row_scale
    L = profile.length
    n_rounds = max(2, int(round(L / h)) - (1 if profile.closed else 0))
    # round i sits at arc length i*h (scaled to fit); closing happens at the far pole
    spacing = L / (n_rounds + (1 if profile.closed else 0))
    s = spacing * np.arange(1, n_rounds + 1)
    if not profile.closed:
        s = np.linspace(spacing, L, n_rounds)
    r, _ = profile.at(s)
    u = s / L
    target = 2 * np.pi * r / gauge.stitch_w_cm
    if correction is not None:
        target = target * correction(u)
    return _feasible(target, step), u


def compare(target: Profile, sim: SimResult, n: int = 300) -> Fit:
    r_s, z_s = sim.profile()
    simp = Profile(np.abs(r_s), z_s - z_s.min())
    a = target.resampled(n)
    b = simp.resampled(n)
    size = max(target.height, 2 * target.max_radius)
    d = np.hypot(a.r - b.r, a.z - b.z)
    # also the symmetric nearest-point distance, which does not depend on point spacing
    pa, pb = np.c_[a.r, a.z], np.c_[b.r, b.z]
    dd = np.sqrt(((pa[:, None, :] - pb[None]) ** 2).sum(-1))
    near = np.r_[dd.min(axis=1), dd.min(axis=0)]
    return Fit(
        height_err=simp.height / target.height - 1 if target.height > 0 else 0.0,
        width_err=simp.max_radius / target.max_radius - 1,
        shape_err_mean=float(0.5 * (d.mean() + near.mean()) / size),
        shape_err_max=float(near.max() / size),
    )


def make_amigurumi(profile: Profile, gauge: Gauge, *, name: str = "Amigurumi", terms: Terms = Terms.US,
                   iterations: int = 10, target_strain: float = 0.05, compression: float = 0.5,
                   step: int = 6, refine: bool = True) -> AmiResult:
    """Plan, simulate, and (with ``refine``) improve the pattern until the simulated shape
    stops getting closer to the target. Slow on purpose: each step is a full simulation.

    ``step=6`` keeps stitch counts in multiples of 6 (easy to follow); ``step=1`` lets every
    round take its exact count, which fits the shape more closely but reads less evenly.
    """
    closed = profile.closed
    corr_u = np.linspace(0, 1, 41)
    corr_v = np.ones_like(corr_u)
    row_scale = 1.0
    damp = 0.7
    best: AmiResult | None = None
    best_state = (corr_v.copy(), row_scale)
    history: list[tuple[int, Fit]] = []
    for _ in range(iterations if refine else 1):
        if best is not None and live.stopped():
            break
        counts, u = plan_counts(profile, gauge, row_scale=row_scale, step=step,
                                correction=lambda x, v=corr_v: np.interp(x, corr_u, v))
        pattern = pattern_from_counts(counts, name=name, terms=terms)
        sim = simulate(pattern, gauge, closed=closed, target_strain=target_strain, compression=compression)
        fit = compare(profile, sim)
        live.simulated(fit.score, sim.positions, sim.triangles, sim)
        history.append((len(counts), fit))
        if best is None or fit.score < best.fit.score:
            best = AmiResult(pattern, counts, sim, fit, profile)
            best_state = (corr_v.copy(), row_scale)
        else:  # got worse: go back to the best settings and take smaller steps
            corr_v, row_scale = best_state[0].copy(), best_state[1]
            damp *= 0.5
            sim, counts = best.sim, best.counts
            u = plan_counts(profile, gauge, row_scale=row_scale, step=step,
                            correction=lambda x, v=corr_v: np.interp(x, corr_u, v))[1]
        if not refine:
            break
        # --- update corrections from the (best) simulation
        r_s, z_s = sim.profile()
        rounds_r = r_s[1:1 + len(counts)]
        simp = Profile(np.abs(r_s), z_s - z_s.min())
        s_sim = simp.s / max(simp.length, 1e-9)
        u_sim = s_sim[1:1 + len(counts)]  # where each round actually ended up along the outline
        r_t, _ = profile.at(u_sim * profile.length)
        ratio = np.where(rounds_r > 1e-6, r_t / np.maximum(rounds_r, 1e-6), 1.0)
        ratio = np.clip(ratio, 0.7, 1.4) ** damp
        upd = np.interp(corr_u, u[:len(ratio)], ratio)
        upd = np.convolve(np.r_[upd[0], upd[0], upd, upd[-1], upd[-1]], np.ones(5) / 5, mode="valid")
        corr_v = np.clip(corr_v * upd, 0.5, 2.0)
        row_scale *= float(np.clip(simp.length / profile.length, 0.8, 1.25)) ** damp
    best.history = history
    best.pattern = _with_notes(best.pattern, best.counts, closed, firmness=best.sim.aux.get("firmness"))
    problems = errors(check(best.pattern))
    if problems:
        raise AssertionError(f"generated pattern failed its own check: {problems}")
    return best


def _with_notes(pattern: Pattern, counts: list[int], closed: bool, sewn: bool = False,
                firmness: float | None = None) -> Pattern:
    rows = list(pattern.rows)
    peak = int(np.argmax(counts))
    # Stuff before the opening gets small: at the first decreasing round below ~60% of the widest.
    stuff_at = next((i for i in range(peak, len(counts)) if counts[i] <= 0.6 * counts[peak]), None)
    how = "firmly" if firmness is None or firmness >= .06 else "lightly" if firmness < .04 else "evenly"
    if stuff_at is not None and closed and stuff_at > peak:
        r = rows[stuff_at]
        rows[stuff_at] = replace(r, note=f"start stuffing {how} now, keep adding as you go")
    last = rows[-1]
    rows[-1] = replace(last, note="fasten off, weave the tail through the front loops of the last round and pull closed"
                       if closed else "fasten off and leave a long tail for sewing; stuff it "
                       + (f"{how} " if firmness is not None else "") + "through the open end"
                       if sewn else "fasten off, the top stays open")
    return Pattern(rows, name=pattern.name, terms=pattern.terms, colors=pattern.colors)
