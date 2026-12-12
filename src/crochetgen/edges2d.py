"""Smoother outlines with stitch heights ("smooth edges" for graphgan).

A chart drawn in rows can only put a colour boundary *between* two rows, so a
gently sloping outline becomes a staircase. Crocheters already know a way round
that from the wave (ripple) stitch: mix shorter and taller stitches in one row,
then even the row out again with the opposite stitches in the row above.

Here the rows are worked in half double crochet (hdc). Along an outline a stitch
can be

* a **dc** (taller): its top, and so the colour boundary above it, sits a third of
  a row higher;
* an **sc** (shorter): the boundary sits a third of a row lower.

Heights in units of sc: sc = 1, hdc = 1.5, dc = 2, so one sc + one dc stacked
equal two hdc. Each column's boundaries stay within a third of a row of where an
all-hdc fabric would put them, so the fabric stays flat and every row stays a
normal row: same stitch count, one stitch into each stitch below. The first and
last stitch of every row stay hdc, so the side edges are straight and the turning
chain is always ch 2. The bottom and top edges are straight too.

For every column on its own, a small dynamic programme chooses where each boundary
sits (a third lower, level, a third higher) to best match the picture, sampled at
three times the row resolution. Each sc or dc costs a little, so heights only
change where they make a visible difference.
"""

from __future__ import annotations

import numpy as np

from .chart2d import MISMATCH, _box
from .color import linear_to_oklab, srgb_to_linear

SUB = 3  # boundary positions per row: a third of a row lower, level, a third higher
STITCH_BY_STEP = {-1: "sc", 0: "hdc", 1: "dc"}
# Cost of one sc or dc instead of hdc, in the same units as the colour error of one third of a
# row (OKLab distance, capped at MISMATCH): a height change must fix about a quarter of a
# clearly wrong third of a stitch to be worth it.
CHANGE_COST = 0.015


def sub_row_target(rgb8: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """The picture in OKLab at ``SUB`` samples per row and one per stitch, BOTTOM row first,
    shape (rows*SUB, cols, 3)."""
    lin = srgb_to_linear(rgb8.astype(np.float64) / 255.0)
    return linear_to_oklab(_box(lin, rows * SUB, cols))[::-1]


def edge_offsets(grid: np.ndarray, palette_lab: np.ndarray, sub_target: np.ndarray,
                 change_cost: float | None = None) -> np.ndarray:
    """Where each row boundary sits, in thirds of a row, shape (rows+1, cols), BOTTOM first.

    ``grid`` is the chart in picture orientation (top row first); ``sub_target`` comes from
    ``sub_row_target``. Boundary 0 is the foundation and boundary ``rows`` the top edge;
    both stay level, as do the first and last column. Row k (from 1) is worked between
    boundaries k-1 and k, so its stitch in column c is sc / hdc / dc for a step of
    -1 / 0 / +1 (see ``stitch_keys``).
    """
    change_cost = CHANGE_COST if change_cost is None else change_cost
    g = np.asarray(grid)[::-1]  # bottom row first
    R, C = g.shape
    off = np.zeros((R + 1, C), dtype=int)
    if R < 2 or C < 3:
        return off
    states = (-1, 0, 1)
    inf = np.inf
    edge = np.zeros(C, dtype=bool)
    edge[[0, -1]] = True
    dp = np.full((3, C), inf)
    dp[1] = 0.0  # foundation is level
    back = np.zeros((R + 1, 3, C), dtype=int)
    for k in range(1, R + 1):
        colour = palette_lab[g[k - 1]]  # (C, 3)
        lo, hi = SUB * (k - 1) - 1, SUB * k + 1  # every third this row can reach
        idx = np.clip(np.arange(lo, hi), 0, SUB * R - 1)
        d = np.linalg.norm(sub_target[idx] - colour[None], axis=-1)  # (window, C)
        rho = d / (1.0 + d / MISMATCH)
        csum = np.vstack([np.zeros((1, C)), np.cumsum(rho, axis=0)])
        new = np.full((3, C), inf)
        arg = np.ones((3, C), dtype=int)
        for ti, ot in enumerate(states):
            if k == R and ot != 0:
                continue
            for bi, ob in enumerate(states):
                if abs(ot - ob) > 1:
                    continue
                a = SUB * (k - 1) + ob - lo
                b = SUB * k + ot - lo
                cand = dp[bi] + (csum[b] - csum[a]) + (change_cost if ot != ob else 0.0)
                better = cand < new[ti] - 1e-12
                new[ti] = np.where(better, cand, new[ti])
                arg[ti] = np.where(better, bi, arg[ti])
        new[0, edge] = inf  # side edges stay straight
        new[2, edge] = inf
        dp = new
        back[k] = arg
    state = np.ones(C, dtype=int)
    for k in range(R, 0, -1):
        off[k] = np.array(states)[state]
        state = back[k][state, np.arange(C)]
    return off


def stitch_keys(offsets: np.ndarray) -> np.ndarray:
    """Stitch per chart cell in picture orientation (top row first): 'sc', 'hdc' or 'dc'."""
    step = np.diff(offsets, axis=0)[::-1]
    out = np.full(step.shape, "hdc", dtype=object)
    out[step < 0] = "sc"
    out[step > 0] = "dc"
    return out


def sub_row_error(grid: np.ndarray, palette_lab: np.ndarray, sub_target: np.ndarray,
                  offsets: np.ndarray | None = None) -> float:
    """Mean colour error (delta E) of the finished fabric against the picture, judged at
    ``SUB`` samples per row; with ``offsets`` the boundaries sit where the stitches put them."""
    g = np.asarray(grid)[::-1]
    R, C = g.shape
    off = np.zeros((R + 1, C), dtype=int) if offsets is None else offsets
    fabric = np.empty((R * SUB, C), dtype=int)
    s = np.arange(R * SUB)[:, None]
    for k in range(1, R + 1):
        inside = (s >= SUB * (k - 1) + off[k - 1][None]) & (s < SUB * k + off[k][None])
        fabric[inside] = np.broadcast_to(g[k - 1][None], inside.shape)[inside]
    d = np.linalg.norm(palette_lab[fabric] - sub_target, axis=-1) * 100.0
    return float(d.mean())
