"""Drawing a simulated piece as crochet: every stitch as the V of yarn it is, at its own place.

The simulation gives one point per stitch. ``Stitches`` says which patch of the surface each
stitch covers: across, from halfway to the stitch before to halfway to the stitch after; up,
from the stitches it is worked into to its own top. It holds point numbers and weights only, so it
stays valid when the piece is moved, sewn on or reshaped.

``Canvas`` draws patches into a picture with a depth buffer. Each pixel looks up the relief of a
crocheted V (two plump, twisted strands) and is lit accordingly, so the cost depends on the
size of the picture and hardly on the number of stitches. Because depth is kept, stitches can be
added to a finished picture: showing a piece grow costs only the new stitches.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

LIGHT = np.array([-0.45, -0.72, 0.53])  # x right, y away from the camera, z up
LIGHT = LIGHT / np.linalg.norm(LIGHT)
CHUNK = 40_000  # pixels coloured at once, by one thread


@dataclass
class Stitches:
    """The patch each stitch covers, in the order they are made. A patch has eight points: five along
    its lower edge (so that it meets both stitches a decrease is worked into) and three along its
    upper edge; each lies between two of the piece's points."""

    ends: np.ndarray  # (n, 8, 2) point numbers
    part: np.ndarray  # (n, 8) how far from the first to the second
    stitch: np.ndarray  # (n,) whose colour it has
    round: np.ndarray  # (n,) which round it is in, from 0
    rounds: int

    def __len__(self) -> int:
        return len(self.stitch)

    def points(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        a, b = X[self.ends[..., 0]], X[self.ends[..., 1]]
        return a + self.part[..., None] * (b - a)


def _on(line, at: float, around: bool) -> tuple[int, int, float]:
    """The point ``at`` stitches along a line of stitches, as (point, point, weight)."""
    n = len(line)
    if not around:
        at = min(max(at, 0.0), n - 1.0)
    k = int(np.floor(at))
    return line[k % n], line[(k + 1) % n] if around or k + 1 < n else line[k], at - k


def stitches_of(sim) -> Stitches:
    """The stitch patches of a simulated piece (``simulate.SimResult``)."""
    g = sim.graph
    ends, part, stitch, rnd = [], [], [], []

    def add(low, high, sid, r):
        ends.append([(a, b) for a, b, _ in low + high])
        part.append([t for _, _, t in low + high])
        stitch.append(sid)
        rnd.append(r)

    def strip(low, high, r, around=True):
        where: dict[int, list[int]] = {}
        for k, i in enumerate(low):
            where.setdefault(i, []).append(k)  # a chain stitch is worked into from both sides
        kids: dict[int, int] = {}
        for i in high:
            for b in g.stitches[i].base:
                kids[b] = kids.get(b, 0) + 1
        used = 0.0  # how far along the lower edge the stitches so far reach
        for k, i in enumerate(high):
            base = g.stitches[i].base
            if around and r == 0 and g.chain:  # round the chain: spread evenly along both sides of it
                share = len(low) / len(high)
            else:
                share = sum(1.0 / max(kids.get(b, 1), 1) for b in base)
            lo = [_on(low, used - 0.5 + f * share, around) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
            used += share
            add(lo, [_on(high, k + d, around) for d in (-0.5, 0.0, 0.5)], i, r)

    for r, live in enumerate(g.rows):
        row = g.before_turn(r)
        if r > 0:
            strip(g.rows[r - 1], row, r)
        elif g.chain:
            strip(g.chain[::-1] + g.chain, row, r)
        else:  # into the magic ring
            for k, i in enumerate(row):
                add([(sim.bottom, sim.bottom, 0.0)] * 5, [_on(row, k + d, True) for d in (-0.5, 0.0, 0.5)], i, r)
        if r in g.turns:
            t = g.turns[r]
            strip(t.base, t.middle, r, around=False)
            strip(t.middle, live[t.start:t.start + len(t.base)], r, around=False)
    if sim.top is not None:  # drawn together through the last round
        last, r = g.rows[-1], len(g.rows) - 1
        for k, i in enumerate(last):
            add([_on(last, k + d, True) for d in (-0.5, -0.25, 0.0, 0.25, 0.5)], [(sim.top, sim.top, 0.0)] * 3, i, r)
    return Stitches(np.asarray(ends, np.int32), np.asarray(part, np.float32), np.asarray(stitch, np.int32),
                    np.asarray(rnd, np.int32), len(g.rows))


# ------------------------------------------------------------------ the relief of one stitch

@lru_cache(maxsize=1)
def relief(n: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(slope across, slope up, shade) of a stitch seen from the front, on an n x n grid. The slopes are
    those of the yarn's surface; the shade is dark in the gaps between strands."""
    c = (np.arange(n) + 0.5) / n
    u, v = np.meshgrid(c, c)  # v up
    best = np.zeros((n, n))
    radius = 0.27
    for up in (-1.0, 0.0, 1.0):  # the V's of the rounds below and above reach into this one
        for side in (-1.0, 1.0):
            for over in (-1.0, 0.0, 1.0):  # and those of the neighbours
                a = np.array([0.5 + over + 0.03 * side, up + 0.02])
                b = np.array([0.5 + over + 0.40 * side, up + 1.02])
                d = b - a
                t = np.clip(((u - a[0]) * d[0] + (v - a[1]) * d[1]) / (d @ d), 0, 1)
                x, y = u - a[0] - t * d[0], v - a[1] - t * d[1]
                off = (x * d[1] - y * d[0]) / np.linalg.norm(d)
                r = radius * (0.80 + 0.20 * np.sin(np.pi * np.clip(t, 0, 1)))
                h = np.sqrt(np.clip(1 - (x * x + y * y) / r ** 2, 0, None))
                twist = 0.5 + 0.5 * np.cos(2 * np.pi * (3.0 * t + side * off / radius * 0.55))
                h = np.where(h > 0, h * (0.90 + 0.10 * twist) + 0.10 * (t - 0.5), 0)
                best = np.maximum(best, h)
    du = (np.roll(best, -1, 1) - np.roll(best, 1, 1)) * n / 2
    dv = (np.roll(best, -1, 0) - np.roll(best, 1, 0)) * n / 2
    shade = 0.42 + 0.62 * np.clip(best, 0, 1) ** 0.8
    k = radius  # heights are in strand radii
    return (np.clip(du * k, -1.6, 1.6).astype(np.float32), np.clip(dv * k, -1.6, 1.6).astype(np.float32),
            shade.astype(np.float32))


_CORNERS = np.array([[0, 1, 5], [1, 2, 6], [1, 6, 5], [2, 3, 6], [3, 4, 7], [3, 7, 6]])  # a patch as triangles
_U = np.array([0, 0.25, 0.5, 0.75, 1, 0, 0.5, 1], np.float32)
_V = np.array([0, 0, 0, 0, 0, 1, 1, 1], np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _smooth_normals(P: np.ndarray, F: np.ndarray, count: int) -> np.ndarray:
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    return _unit(np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), count) for k in range(3)], axis=1))


def _across(P: np.ndarray) -> np.ndarray:
    return 0.5 * (P[:, 4] + P[:, 7] - P[:, 0] - P[:, 5])


def patch_normals(stitches: Stitches, P: np.ndarray) -> np.ndarray:
    """A smooth normal at every patch point: each piece point takes the mean of the patches
    round it, and a patch point lies between two of those."""
    n = np.cross(_across(P), P[:, 5] + P[:, 6] + P[:, 7] - P[:, 0] - P[:, 2] - P[:, 4])
    m = int(stitches.ends.max()) + 1
    at = stitches.ends.ravel()
    w = np.stack([1 - stitches.part, stitches.part], axis=-1).ravel()
    N = _unit(np.stack([np.bincount(at, w * np.repeat(n[:, k], 16), m) for k in range(3)], axis=1))
    a, b = N[stitches.ends[..., 0]], N[stitches.ends[..., 1]]
    return _unit(a + stitches.part[..., None] * (b - a))


def mesh_corners(V, F, rgb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(corners, normals, colour) of a plain surface's triangles. ``rgb``: one colour, or one per triangle."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    flat = _unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))[:, None]
    N = _smooth_normals(V, F, len(V))[F]
    N = np.where((N * flat).sum(axis=2, keepdims=True) > 0.7, N, flat)  # keep sharp edges
    return V[F], N, np.broadcast_to(np.asarray(rgb, np.float32), (len(F), 3))


def patch_corners(stitches: Stitches, X: np.ndarray, rgb) -> tuple:
    """The triangles of a crocheted piece, the same number for each stitch and in their order: (corners,
    normals, colour, place in the relief, direction across, direction up, median stitch width).
    ``rgb``: one colour, or one per point of the piece."""
    P = stitches.points(X)
    N = patch_normals(stitches, P)
    rgb = np.asarray(rgb, np.float32)
    rgb = np.broadcast_to(rgb, (len(P), 3)) if rgb.ndim == 1 else rgb[stitches.stitch]
    across, n, k = _across(P), len(P), len(_CORNERS)
    uv = np.stack([np.tile(_U[_CORNERS], (n, 1)), np.tile(_V[_CORNERS], (n, 1))], axis=-1)
    return (P[:, _CORNERS].reshape(-1, 3, 3), N[:, _CORNERS].reshape(-1, 3, 3), np.repeat(rgb, k, axis=0), uv,
            np.repeat(_unit(across), k, axis=0), np.repeat(_unit(P[:, 6] - P[:, 2]), k, axis=0),
            float(np.median(np.linalg.norm(across, axis=1))))


class Canvas:
    """A picture (``rgba``: height x width x 4, uint8, premultiplied) with depth. The camera is given as
    ``turn`` (rows: right, away, up), ``centre`` (the point in the middle) and ``scale`` (pixels per cm)."""

    def __init__(self, width: int, height: int, turn: np.ndarray, centre: np.ndarray, scale: float):
        self.w, self.h = int(width), int(height)
        self.turn, self.centre, self.scale = np.asarray(turn, float), np.asarray(centre, float), float(scale)
        self.rgba = np.zeros((self.h, self.w, 4), np.uint8)
        self.depth = np.full(self.w * self.h, np.inf, np.float32)

    def _view(self, X):
        v = (X - self.centre) @ self.turn.T
        v[..., 0] = self.w / 2 + self.scale * v[..., 0]
        v[..., 2] = self.h / 2 - self.scale * v[..., 2]
        return v

    def mesh(self, V: np.ndarray, F: np.ndarray, rgb) -> None:
        """A plain smooth surface. ``rgb``: one colour, or one per triangle."""
        if not len(F):
            return
        T, N, rgb = mesh_corners(V, F, rgb)
        self._fill(self._view(T), (N @ self.turn.T).astype(np.float32), rgb)

    def crochet(self, stitches: Stitches, X: np.ndarray, rgb, first: int = 0, last: int | None = None,
                solid: bool = False) -> None:
        """Stitches ``first`` up to ``last`` of a piece whose points are at ``X``. ``rgb``: one
        colour, or one per point of the piece. ``solid``: a whole piece whose inside cannot be seen,
        so its far side is left out."""
        P = stitches.points(X)
        N = patch_normals(stitches, P)
        away = None
        if solid:
            out = np.einsum("ij,ij->", (P - P.mean(axis=(0, 1))).mean(axis=1), N.mean(axis=1))  # which way is out
            away = (N @ self.turn[1]).min(axis=1) if out > 0 else -(N @ self.turn[1]).max(axis=1)
        N = N[first:last] @ self.turn.T
        P = P[first:last]
        rgb = np.asarray(rgb, np.float32)
        rgb = np.broadcast_to(rgb, (len(P), 3)) if rgb.ndim == 1 else rgb[stitches.stitch[first:last]]
        if away is not None:
            seen = away[first:last] < 0.2
            P, N, rgb = P[seen], N[seen], rgb[seen]
        if not len(P):
            return
        across = _unit(_across(P) @ self.turn.T)
        up = _unit((P[:, 6] - P[:, 2]) @ self.turn.T)
        width = np.linalg.norm(_across(P), axis=1) * self.scale
        clear = float(np.clip((np.median(width) - 2.0) / 4.0, 0, 1))  # too small to see: leave the relief out
        Q = self._view(P)
        n = len(P)
        tri = _CORNERS
        self._fill(Q[:, tri].reshape(-1, 3, 3), N[:, tri].reshape(-1, 3, 3).astype(np.float32),
                   np.repeat(rgb, len(tri), axis=0),
                   np.stack([np.tile(_U[tri], (n, 1)), np.tile(_V[tri], (n, 1))], axis=-1),
                   np.repeat(across, len(tri), axis=0).astype(np.float32), np.repeat(up, len(tri), axis=0).astype(np.float32), clear)

    def _fill(self, T, N, rgb, uv=None, across=None, up=None, clear=0.0) -> None:
        """Triangles ``T`` (n, 3 corners, x/depth/y). Each row of pixels in a triangle is one run, whose ends
        follow from the triangle's edges, so no pixel outside a triangle is looked at."""
        x, z, y = (T[..., k] for k in range(3))
        area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        y0 = np.clip(np.ceil(y.min(axis=1) - 0.5), 0, self.h).astype(np.int64)
        y1 = np.clip(np.floor(y.max(axis=1) - 0.5) + 1, 0, self.h).astype(np.int64)
        keep = np.flatnonzero((y1 > y0) & (np.abs(area) > 1e-9) & (x.max(axis=1) > 0) & (x.min(axis=1) < self.w))
        if not len(keep):
            return
        x, y, z, area, y0, y1 = (a[keep] for a in (x, y, z, area, y0, y1))
        # the weights of the second and third corner: at + right * column + down * row
        right = np.stack([y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1) / area[:, None]
        down = np.stack([x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1) / area[:, None]
        at0 = right * (0.5 - x[:, :1]) + down * (0.5 - y[:, :1])
        n = y1 - y0
        t = np.repeat(np.arange(len(n)), n)
        row = np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n) + y0[t]
        b = at0[t] + down[t] * row[:, None]
        value = np.c_[1 - b.sum(axis=1), b] + 1e-7
        slope = np.c_[-right.sum(axis=1), right][t]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = -value / slope
        left = np.where(slope > 0, cross, -np.inf).max(axis=1)
        end = np.where(slope < 0, cross, np.inf).min(axis=1)
        end[((slope == 0) & (value < 0)).any(axis=1)] = -1
        c0 = np.ceil(np.clip(left, 0, self.w)).astype(np.int64)
        n = np.floor(np.clip(end, -1, self.w - 1)).astype(np.int64) + 1 - c0
        full = np.flatnonzero(n > 0)
        if not len(full):
            return
        t, row, b, c0, n = t[full], row[full], b[full], c0[full], n[full]
        b = b + right[t] * c0[:, None]  # at the start of the run
        # the depth along each run, then the nearest of everything at each pixel
        dz = z[:, 1:] - z[:, :1]
        z_right = (right * dz).sum(axis=1)[t].astype(np.float32)
        z_start = (z[t, 0] + (b * dz[t]).sum(axis=1)).astype(np.float32)
        run = np.repeat(np.arange(len(n), dtype=np.int32), n)
        col = (np.arange(len(run)) - np.repeat(np.cumsum(n) - n, n)).astype(np.float32)
        at = np.arange(len(run)) + np.repeat(row * self.w + c0 - np.cumsum(n) + n, n)
        d = z_start[run] + z_right[run] * col
        near = np.flatnonzero(d < self.depth[at])
        at, d = at[near], d[near]
        np.minimum.at(self.depth, at, d)
        won = np.flatnonzero(d == self.depth[at])
        near, at = near[won], at[won]
        run, col = run[near], col[near]
        t = t[run]
        b = (b.astype(np.float32)[run] + right.astype(np.float32)[t] * col[:, None])
        tri = keep[t]

        def paint(part: slice) -> None:
            self._light(at[part], tri[part], b[part, 0:1], b[part, 1:2], N, rgb, uv, across, up, clear)

        cuts = [slice(k, k + CHUNK) for k in range(0, len(at), CHUNK)]
        if len(cuts) == 1:
            paint(cuts[0])
        else:
            list(_pool().map(paint, cuts))

    def _light(self, at, t, b1, b2, N, rgb, uv, across, up, clear) -> None:
        """The colour of pixels ``at``, each in triangle ``t``."""
        first = N[:, 0].take(t, axis=0)
        n = first + b1 * (N[:, 1].take(t, axis=0) - first) + b2 * (N[:, 2].take(t, axis=0) - first)
        n = np.where(n[:, 1:2] > 0, -n, n)  # towards the camera
        colour = rgb.take(t, axis=0)
        if uv is not None and clear > 0:
            du, dv, shade = relief()
            first = uv[:, 0].take(t, axis=0)
            q = first + b1 * (uv[:, 1].take(t, axis=0) - first) + b2 * (uv[:, 2].take(t, axis=0) - first)
            size = len(du)
            cell = np.clip((q * size).astype(np.int32), 0, size - 1)
            cell = cell[:, 1] * size + cell[:, 0]
            n = n * (1 / np.sqrt((n * n).sum(axis=1)))[:, None]
            n -= (clear * du.ravel()[cell])[:, None] * across.take(t, axis=0)
            n -= (clear * dv.ravel()[cell])[:, None] * up.take(t, axis=0)
            colour = colour * (1 - clear + clear * shade.ravel()[cell])[:, None]
        light = np.clip((n @ LIGHT.astype(np.float32)) / np.sqrt(np.maximum((n * n).sum(axis=1), 1e-12)), 0, 1)
        out = np.empty((len(at), 4), np.uint8)
        out[:, :3] = np.minimum(colour * (0.40 + 0.70 * light)[:, None], 255)
        out[:, 3] = 255
        self.rgba.reshape(-1, 4).view(np.uint32)[at] = out.view(np.uint32)


@lru_cache(maxsize=1)
def _pool():
    import os
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(min(4, os.cpu_count() or 1), thread_name_prefix="stitches")
