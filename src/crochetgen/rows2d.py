"""Limits per row: at most so many colours, or so many colour changes.

Tapestry carries every colour of a row inside the stitches, so more than two or three makes stiff,
bulky fabric; and every change of colour is work. Such a limit costs something in every row, and
rows that each solve it in their own way give a chart full of stripes. So the rows are solved
together:

* What a row loses is measured against the chart without the limit: how different the new colour of
  each stitch looks from the one it had. So an area is recoloured as a whole, not in patches.
* A stitch that had the same colour as the one above it, but now gets another one, is a stripe:
  that counts too.

Both together are made as small as possible over all rows at once with dynamic programming (the
Viterbi algorithm).
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np

# How much a stripe counts against a stitch in the wrong colour.
STRIPE = 1.0
# At most this many sets of colours are weighed for a chart, chosen from at most so many.
MAX_SETS, ALL_SETS = 500, 5000


def _apart(eye: np.ndarray) -> np.ndarray:
    return np.sqrt(((eye[:, None] - eye[None]) ** 2).sum(-1))


def limit_row_colors(grid: np.ndarray, palette_eye: np.ndarray, max_colors: int) -> np.ndarray:
    """At most ``max_colors`` colours in any row. ``palette_eye``: ``color.rgb8_to_eye`` colours."""
    k = len(palette_eye)
    rows = len(grid)
    count = np.stack([(grid == c).sum(axis=1) for c in range(k)], axis=1)  # (rows, colours)
    if ((count > 0).sum(axis=1) <= max_colors).all():
        return grid.copy()
    apart = _apart(palette_eye)
    sets = _sets(count, apart, max_colors)
    d = apart[:, sets]  # (colours, sets, colours in the set)
    becomes = np.take_along_axis(sets[None], d.argmin(axis=-1)[..., None], axis=-1)[..., 0].T  # (sets, colours)
    loss = count @ d.min(axis=-1)  # (rows, sets)
    if len(sets) > MAX_SETS:  # the best few of every row, then the best overall
        order = np.argsort(loss, axis=1, kind="stable")
        keep = list(dict.fromkeys(order[:, :max(1, MAX_SETS // 4)].T.ravel().tolist()))[:MAX_SETS]
        becomes, loss = becomes[keep], loss[:, keep]
    # stitches that have the same colour as the one below them, per row and colour
    same = np.stack([((grid[:-1] == c) & (grid[1:] == c)).sum(axis=1) for c in range(k)], axis=1)
    stripe = STRIPE * apart[becomes[:, None], becomes[None]].astype(np.float32)  # (sets, sets, colours)
    total, came = loss[0], []
    for r in range(1, rows):
        step = total[:, None] + stripe @ same[r - 1].astype(np.float32)
        came.append(step.argmin(axis=0))
        total = step.min(axis=0) + loss[r]
    s = int(total.argmin())
    out = np.empty_like(grid)
    for r in range(rows - 1, -1, -1):
        out[r] = becomes[s][grid[r]]
        if r:
            s = int(came[r - 1][s])
    return out


def _sets(count: np.ndarray, apart: np.ndarray, size: int) -> np.ndarray:
    """The sets of colours to choose from: all of them, or when that is too many, those that are
    good for a few rows together (leaving out the least missed colour, one by one)."""
    rows, k = count.shape
    if comb(k, size) <= ALL_SETS:
        return np.array(list(combinations(range(k), size)))
    found = set()
    for near in (1, 3, 9, 27, 2 * rows):
        for r in range(0, rows, max(1, near // 3)):
            n = count[max(0, r - near // 2):r + near // 2 + 1].sum(axis=0)
            keep = list(range(k))
            while len(keep) > size:
                part = apart[:, keep]
                order = np.sort(part, axis=1)
                nearest = part.argmin(axis=1)  # who takes over, and what it costs to lose that one
                missed = [n[nearest == i] @ (order[nearest == i, 1] - order[nearest == i, 0]) for i in range(len(keep))]
                del keep[int(np.argmin(missed))]
            found.add(tuple(keep))
    return np.array(sorted(found))


def limit_row_changes(grid: np.ndarray, palette_eye: np.ndarray, max_changes: int, rounds: int = 3) -> np.ndarray:
    """At most ``max_changes`` colour changes within any row, and no colours a row did not have.
    Each row gets the best answer there is; then every other row again, looking at its neighbours."""
    if ((grid[:, 1:] != grid[:, :-1]).sum(axis=1) <= max_changes).all():
        return grid.copy()
    apart = _apart(palette_eye)
    k = len(palette_eye)
    loss = apart[grid]  # (rows, cols, colours)
    there = np.stack([(grid == c).any(axis=1) for c in range(k)], axis=1)
    loss = loss + np.where(there, 0.0, 1e6)[:, None]
    out = _few_changes(loss, max_changes)
    same = grid[1:] == grid[:-1]
    for i in range(2 * rounds):
        near = np.zeros_like(loss)
        near[1:] += same[..., None] * apart[out[:-1]]
        near[:-1] += same[..., None] * apart[out[1:]]
        turn = slice(i % 2, None, 2)
        out[turn] = _few_changes((loss + 0.5 * STRIPE * near)[turn], max_changes)
    return out


def _few_changes(loss: np.ndarray, max_changes: int) -> np.ndarray:
    """For every row the colours with the least ``loss`` (rows, cols, colours) that change at most
    ``max_changes`` times."""
    rows, cols, k = loss.shape
    if not rows:
        return np.empty((rows, cols), dtype=int)
    total = np.full((rows, max_changes + 1, k), np.inf)  # (rows, changes so far, colour now)
    total[:, 0] = loss[:, 0]
    changed = np.zeros((cols, rows, max_changes + 1, k), dtype=bool)
    came = np.zeros((cols, rows, max_changes + 1), dtype=np.int16)
    for c in range(1, cols):
        came[c, :, 1:] = total[:, :-1].argmin(axis=-1)
        switch = np.full_like(total, np.inf)
        switch[:, 1:] = total[:, :-1].min(axis=-1, keepdims=True)
        changed[c] = switch < total
        total = np.minimum(total, switch) + loss[:, c, None]
    out = np.empty((rows, cols), dtype=int)
    each = np.arange(rows)
    n, now = np.unravel_index(total.reshape(rows, -1).argmin(axis=1), (max_changes + 1, k))
    for c in range(cols - 1, -1, -1):
        out[:, c] = now
        if c:
            turn = changed[c, each, n, now]
            before = came[c, each, n]
            now, n = np.where(turn, before, now), n - turn
    return out
