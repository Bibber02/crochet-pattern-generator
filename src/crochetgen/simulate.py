"""Forward simulator: from a pattern worked in the round to the stuffed 3D shape.

Each stitch becomes a point. Springs join stitches next to each other in a
round (rest length = stitch width) and each stitch to the stitch(es) it is
worked into (rest length = stitch height). The surface between rounds is
triangulated, and stuffing is modelled as pressure that pushes the surface
outward, balanced by the springs. The shape is the minimum of

    spring energy - pressure x enclosed volume

found with L-BFGS. Pressure is tuned so stitches stretch by a few percent on
average, about what firm stuffing does. This is the same idea as Greer and
Mould (2025), who found such models match real crocheted pieces well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .chart2d import Gauge
from .graph import build_graph
from .pattern import Pattern, RowKind


@dataclass
class SimResult:
    positions: np.ndarray  # (n_nodes, 3), cm
    triangles: np.ndarray  # (n_tris, 3) node indices, outward-facing
    rounds: list[list[int]]  # node indices per round
    bottom: int  # node index of the magic-ring centre
    top: int | None  # node index of the closing centre (None if open)
    mean_strain: float
    max_strain: float
    converged: bool
    iterations: int

    def profile(self) -> tuple[np.ndarray, np.ndarray]:
        """(radius, height) per round, with the poles, measured about the shape's own axis."""
        x = self.positions
        c0 = x[self.bottom]
        cents = np.array([x[r].mean(axis=0) for r in self.rounds])
        end = x[self.top] if self.top is not None else cents[-1]
        axis = end - c0
        if np.linalg.norm(axis) < 1e-9:  # flat piece: use the normal of the first round
            p = x[self.rounds[-1]] - cents[-1]
            axis = np.linalg.svd(p)[2][-1]
        axis = axis / np.linalg.norm(axis)
        z, rr = [], []
        for r in self.rounds:
            p = x[r] - c0
            h = p @ axis
            radial = p - np.outer(h, axis)
            z.append(h.mean())
            rr.append(np.linalg.norm(radial, axis=1).mean())
        r_out = np.r_[0.0, rr, [0.0] if self.top is not None else []]
        z_out = np.r_[0.0, z, [float((x[self.top] - c0) @ axis)] if self.top is not None else []]
        return r_out, z_out

    def to_obj(self) -> str:
        lines = ["# crochetgen simulated shape (cm)"]
        lines += [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in self.positions]
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in self.triangles]
        return "\n".join(lines) + "\n"


def _structure(pattern: Pattern, gauge: Gauge, closed: bool):
    g = build_graph(pattern)
    if not pattern.rows or pattern.rows[0].kind is not RowKind.MAGIC_RING:
        raise ValueError("the simulator needs a pattern worked in the round from a magic ring")
    w, h = gauge.stitch_w_cm, gauge.stitch_h_cm
    n = len(g.stitches)
    bottom = n
    top = n + 1
    edges, rest, stiff = [], [], []

    def spring(i, j, length, k=1.0):
        edges.append((i, j))
        rest.append(length)
        stiff.append(k)

    rounds = g.rows
    for row in rounds:
        m = len(row)
        for k in range(m):
            spring(row[k], row[(k + 1) % m], w)
    for s in g.stitches:
        for b in s.base:
            spring(s.id, b, h)
    for i in rounds[0]:
        spring(bottom, i, h)  # stems of the first round meet in the tight magic ring
    last = rounds[-1]
    if closed:
        for i in last:
            spring(top, i, 0.3 * w)  # weave through the last round and pull tight
    else:
        rim_r = len(last) * w / (2 * np.pi)
        for i in last:
            spring(top, i, rim_r, 0.05)  # weak: only keeps the open edge from collapsing

    tris = []
    ring = rounds[0]
    for k in range(len(ring)):
        tris.append((bottom, ring[(k + 1) % len(ring)], ring[k]))
    for row in rounds[1:]:
        m = len(row)
        for k in range(m):
            s, t = g.stitches[row[k]], g.stitches[row[(k + 1) % m]]
            a, b = s.base[-1], t.base[0]
            if len(s.base) == 2:
                tris.append((s.base[0], s.base[1], s.id))
            if a == b:
                tris.append((a, t.id, s.id))
            else:
                tris.append((a, b, t.id))
                tris.append((a, t.id, s.id))
    for k in range(len(last)):
        tris.append((last[k], last[(k + 1) % len(last)], top))
    return g, rounds, bottom, top, np.array(edges), np.array(rest), np.array(stiff), np.array(tris)


def _initial(g, rounds, bottom, top, gauge):
    w, h = gauge.stitch_w_cm, gauge.stitch_h_cm
    n = len(g.stitches)
    x = np.zeros((n + 2, 3))
    angle = np.zeros(n)
    for ri, row in enumerate(rounds):
        m = len(row)
        if ri == 0:
            phase = 0.0
        else:
            phase = angle[g.stitches[row[0]].base[0]]
        rad = max(m * w / (2 * np.pi), 0.2 * w)
        for k, sid in enumerate(row):
            a = phase + 2 * np.pi * k / m
            angle[sid] = a
            x[sid] = (rad * np.cos(a), rad * np.sin(a), (ri + 1) * h)
    x[bottom] = (0, 0, 0)
    x[top] = (0, 0, (len(rounds) + 1) * h)
    return x


def _energy(xf, edges, rest, stiff, tris, p, compression=1.0):
    x = xf.reshape(-1, 3)
    d = x[edges[:, 0]] - x[edges[:, 1]]
    L = np.linalg.norm(d, axis=1)
    L = np.maximum(L, 1e-12)
    ext = L - rest
    k = np.where(ext < 0, stiff * compression, stiff)  # fabric bunches up more easily than it stretches
    e_spring = 0.5 * (k * ext ** 2).sum()
    f = (k * ext / L)[:, None] * d
    grad = np.zeros_like(x)
    np.add.at(grad, edges[:, 0], f)
    np.add.at(grad, edges[:, 1], -f)
    a, b, c = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    vol = np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0
    gv = np.zeros_like(x)
    np.add.at(gv, tris[:, 0], np.cross(b, c) / 6.0)
    np.add.at(gv, tris[:, 1], np.cross(c, a) / 6.0)
    np.add.at(gv, tris[:, 2], np.cross(a, b) / 6.0)
    return e_spring - p * vol, (grad - p * gv).ravel(), vol


def simulate(pattern: Pattern, gauge: Gauge, *, closed: bool = True, target_strain: float = 0.05,
             compression: float = 0.5, max_iter: int = 20000, init=None) -> SimResult:
    """``init``: optional starting positions as (points per round, bottom point, top point),
    e.g. the stitches laid out on the 3D model; the default stacks circles.

    ``target_strain``: average stretch from stuffing (0.05 = 5%). ``compression``: how much
    easier the fabric squashes than stretches (1 = same). Both are calibration settings to be
    set from measured test pieces."""
    g, rounds, bottom, top, edges, rest, stiff, tris = _structure(pattern, gauge, closed)
    if init is None:
        x0 = _initial(g, rounds, bottom, top, gauge)
    else:
        pts, b, t = init
        x0 = np.zeros((len(g.stitches) + 2, 3))
        for row, p in zip(rounds, pts):
            x0[row] = p
        x0[bottom], x0[top] = b, t
    _, _, v0 = _energy(x0.ravel(), edges, rest, stiff, tris, 0.0)
    if v0 < 0:
        tris = tris[:, ::-1].copy()
    r_eff = max(len(r) for r in rounds) * gauge.stitch_w_cm / (2 * np.pi)
    p = 2.0 * target_strain / max(r_eff, 1e-6)
    x = x0.ravel()
    res = None
    iters = 0
    n_st = len(g.stitches)
    main = (edges < n_st).all(axis=1)  # real stitch springs, not the helper ones at the poles
    for _ in range(4):  # solve, then rescale pressure to hit the target strain
        res = minimize(lambda v: _energy(v, edges, rest, stiff, tris, p, compression)[:2], x, jac=True, method="L-BFGS-B",
                       options={"maxiter": max_iter, "maxcor": 30, "ftol": 1e-13, "gtol": 1e-9})
        x = res.x
        iters += res.nit
        xx = x.reshape(-1, 3)
        L = np.linalg.norm(xx[edges[:, 0]] - xx[edges[:, 1]], axis=1)
        strain = (L - rest)[main] / rest[main]
        mean = float(np.mean(np.maximum(strain, 0)))
        if mean <= 0 or abs(mean - target_strain) < 0.15 * target_strain:
            break
        p *= target_strain / mean
    xx = x.reshape(-1, 3)
    L = np.linalg.norm(xx[edges[:, 0]] - xx[edges[:, 1]], axis=1)
    strain = (L - rest)[main] / rest[main]
    shown = tris if closed else tris[(tris != top).all(axis=1)]  # open: drop the helper cap
    return SimResult(xx, shown, rounds, bottom, top if closed else None,
                     float(np.mean(np.abs(strain))), float(np.max(np.abs(strain))),
                     bool(res.success), iters)
