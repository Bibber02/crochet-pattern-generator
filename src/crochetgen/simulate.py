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

# Stitch heights relative to sc: starting points, to be calibrated on real swatches.
HEIGHT = {"sc": 1.0, "inc": 1.0, "dec": 1.0, "hdc": 1.5, "dc": 2.0, "slst": 0.4}

# Fabric stiffness beyond the stitch springs, relative to them (mass-spring cloth, Provot 1995):
# ``shear`` resists stitches sliding past each other (diagonal springs across each stitch),
# ``bend`` resists folding (springs that skip one stitch, along the round and up the piece).
# 0 = the milestone 4 model. Set from measured test pieces with ``crochetgen calibrate``.
FABRIC = {"shear": 0.0, "bend": 0.0}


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
    aux: dict | None = None  # springs and pressure at the solution, for gradients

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


def _structure(pattern: Pattern, gauge: Gauge, closed: bool, round_scale=None, height=None):
    """Springs and surface triangles. ``round_scale``: per round, multiplies the stitch width
    (a stand-in for a fractional stitch count); ``height``: per stitch, multiplies the sc
    height (default: from the stitch kind)."""
    g = build_graph(pattern)
    if not pattern.rows or pattern.rows[0].kind is not RowKind.MAGIC_RING:
        raise ValueError("the simulator needs a pattern worked in the round from a magic ring")
    w, h = gauge.stitch_w_cm, gauge.stitch_h_cm
    n = len(g.stitches)
    bottom = n
    top = n + 1
    edges, rest, stiff, kind, owner = [], [], [], [], []

    def spring(i, j, length, k=1.0, kd=2, who=-1):
        edges.append((i, j))
        rest.append(length)
        stiff.append(k)
        kind.append(kd)
        owner.append(who)

    rounds = g.rows
    for ri, row in enumerate(rounds):
        m = len(row)
        ws = w * (round_scale[ri] if round_scale is not None else 1.0)
        for k in range(m):
            spring(row[k], row[(k + 1) % m], ws, kd=0, who=ri)
    for st in g.stitches:
        hf = height[st.id] if height is not None else HEIGHT.get(st.kind, 1.0)
        for b in st.base:
            spring(st.id, b, h * hf, kd=1, who=st.id)
    for i in rounds[0]:
        hf = height[i] if height is not None else HEIGHT.get(g.stitches[i].kind, 1.0)
        spring(bottom, i, h * hf, kd=1, who=i)  # stems of the first round meet in the tight magic ring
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
    ks, kb = FABRIC.get("shear", 0.0), FABRIC.get("bend", 0.0)
    if ks > 0 or kb > 0:
        hgt = lambda i: h * (height[i] if height is not None else HEIGHT.get(g.stitches[i].kind, 1.0))
        for ri, row in enumerate(rounds):
            m = len(row)
            ws = w * (round_scale[ri] if round_scale is not None else 1.0)
            for k in range(m):
                s_, t_ = g.stitches[row[k]], g.stitches[row[(k + 1) % m]]
                if ks > 0 and ri > 0 and s_.base[-1] != t_.base[0]:
                    spring(s_.id, t_.base[0], float(np.hypot(ws, hgt(t_.id))), ks, kd=3)
                    spring(t_.id, s_.base[-1], float(np.hypot(ws, hgt(s_.id))), ks, kd=3)
                if kb > 0 and m >= 6:
                    spring(row[k], row[(k + 2) % m], 2 * ws, kb, kd=4)
                if kb > 0 and ri > 1:
                    b1 = g.stitches[s_.base[0]]
                    spring(s_.id, b1.base[0], hgt(s_.id) + hgt(b1.id), kb, kd=4)
    meta = dict(kind=np.array(kind), owner=np.array(owner))
    return g, rounds, bottom, top, np.array(edges), np.array(rest), np.array(stiff), np.array(tris), meta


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


def _cross(a, b):
    """Row-wise cross product (faster than np.cross for many small rows)."""
    return np.column_stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]])


def _scatter(n, idx, vals):
    """Sum (m, 3) ``vals`` into n rows by ``idx`` (np.add.at, but much faster)."""
    return np.column_stack([np.bincount(idx, vals[:, k], minlength=n) for k in range(3)])


def _energy(xf, edges, rest, stiff, tris, p, compression=1.0):
    x = xf.reshape(-1, 3)
    n = len(x)
    d = x[edges[:, 0]] - x[edges[:, 1]]
    L = np.linalg.norm(d, axis=1)
    L = np.maximum(L, 1e-12)
    ext = L - rest
    k = np.where(ext < 0, stiff * compression, stiff)  # fabric bunches up more easily than it stretches
    e_spring = 0.5 * (k * ext ** 2).sum()
    f = (k * ext / L)[:, None] * d
    grad = _scatter(n, edges[:, 0], f) - _scatter(n, edges[:, 1], f)
    a, b, c = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    bc = _cross(b, c)
    vol = np.einsum("ij,ij->", a, bc) / 6.0
    gv = (_scatter(n, tris[:, 0], bc) + _scatter(n, tris[:, 1], _cross(c, a))
          + _scatter(n, tris[:, 2], _cross(a, b))) / 6.0
    return e_spring - p * vol, (grad - p * gv).ravel(), vol


def simulate(pattern: Pattern, gauge: Gauge, *, closed: bool = True, target_strain: float = 0.05,
             compression: float = 0.5, max_iter: int = 20000, init=None, round_scale=None, height=None,
             pressure: float | None = None, x0=None) -> SimResult:
    """``init``: optional starting positions as (points per round, bottom point, top point),
    e.g. the stitches laid out on the 3D model; the default stacks circles. ``x0``: a full
    position array to start from (e.g. the previous solution, for a small change).

    ``target_strain``: average stretch from stuffing (0.05 = 5%). ``compression``: how much
    easier the fabric squashes than stretches (1 = same). Both are calibration settings to be
    set from measured test pieces. ``pressure``: fixed stuffing pressure instead (no tuning).
    ``round_scale`` / ``height``: see ``_structure``."""
    g, rounds, bottom, top, edges, rest, stiff, tris, meta = _structure(pattern, gauge, closed, round_scale, height)
    if x0 is not None:
        x0 = np.asarray(x0, float).copy()
    elif init is None:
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
    p = pressure if pressure is not None else 2.0 * target_strain / max(r_eff, 1e-6)
    x = x0.ravel()
    res = None
    iters = 0
    n_st = len(g.stitches)
    main = (edges < n_st).all(axis=1) & (meta["kind"] <= 1)  # stitch springs, not helpers or stiffness
    for _ in range(1 if pressure is not None else 4):  # solve, then rescale pressure to hit the target strain
        res = minimize(lambda v: _energy(v, edges, rest, stiff, tris, p, compression)[:2], x, jac=True, method="L-BFGS-B",
                       options={"maxiter": max_iter, "maxcor": 30, "ftol": 1e-13, "gtol": 1e-9})
        x = res.x
        iters += res.nit
        if pressure is not None:
            break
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
    aux = dict(edges=edges, rest=rest, stiff=stiff, tris=tris, p=p, compression=compression, **meta)
    return SimResult(xx, shown, rounds, bottom, top if closed else None,
                     float(np.mean(np.abs(strain))), float(np.max(np.abs(strain))),
                     bool(res.success), iters, aux)


# ------------------------------------------------------------------ gradients (adjoint method)

def _skew(v: np.ndarray) -> np.ndarray:
    """(n, 3) vectors to (n, 3, 3) cross-product matrices: skew(v) @ u = v x u."""
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], -1),
                     np.stack([v[:, 2], z, -v[:, 0]], -1),
                     np.stack([-v[:, 1], v[:, 0], z], -1)], 1)


def hessian(sim: SimResult):
    """Sparse Hessian of the energy (springs - pressure x volume) at the solution."""
    import scipy.sparse as sp

    a = sim.aux
    x = sim.positions
    E, rest, stiff, tris, p = a["edges"], a["rest"], a["stiff"], a["tris"], a["p"]
    n = len(x)
    d = x[E[:, 0]] - x[E[:, 1]]
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    u = d / L[:, None]
    k = np.where(L - rest < 0, stiff * a["compression"], stiff)
    uu = u[:, :, None] * u[:, None, :]
    K = k[:, None, None] * (uu + (1 - rest / L)[:, None, None] * (np.eye(3) - uu))
    rows, cols, vals = [], [], []

    def block(i, j, B):
        r = (3 * i)[:, None, None] + np.arange(3)[None, :, None]
        c = (3 * j)[:, None, None] + np.arange(3)[None, None, :]
        rows.append(np.broadcast_to(r, B.shape).ravel())
        cols.append(np.broadcast_to(c, B.shape).ravel())
        vals.append(B.ravel())

    block(E[:, 0], E[:, 0], K)
    block(E[:, 1], E[:, 1], K)
    block(E[:, 0], E[:, 1], -K)
    block(E[:, 1], E[:, 0], -K)
    A, B, C = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    i, j, l = tris[:, 0], tris[:, 1], tris[:, 2]
    f = -p / 6.0
    block(i, j, f * -_skew(C))
    block(i, l, f * _skew(B))
    block(j, i, f * _skew(C))
    block(j, l, f * -_skew(A))
    block(l, i, f * -_skew(B))
    block(l, j, f * _skew(A))
    H = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * n))
    return H.tocsc()


def rest_gradient(sim: SimResult, dJdx: np.ndarray) -> np.ndarray:
    """dJ/d(rest length) of every spring, for a function J of the solved positions whose
    gradient is ``dJdx`` (n, 3). One sparse solve (the adjoint method)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    x = sim.positions
    n = len(x)
    g = np.asarray(dJdx, float).copy()
    # the shape can move and turn freely: remove those parts of the gradient
    c = x.mean(axis=0)
    modes = []
    for ax in range(3):
        t = np.zeros_like(x)
        t[:, ax] = 1
        modes.append(t.ravel())
        e = np.zeros(3)
        e[ax] = 1
        modes.append(np.cross(e, x - c).ravel())
    Q, _ = np.linalg.qr(np.array(modes).T)
    gv = g.ravel()
    gv = gv - Q @ (Q.T @ gv)
    H = hessian(sim)
    eps = 1e-6 * float(np.abs(H.diagonal()).mean())
    lam = spsolve((H + eps * sp.identity(3 * n, format="csc")).tocsc(), gv)
    lam = lam - Q @ (Q.T @ lam)
    lam = lam.reshape(n, 3)
    a = sim.aux
    E, rest, stiff = a["edges"], a["rest"], a["stiff"]
    d = x[E[:, 0]] - x[E[:, 1]]
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    k = np.where(L - rest < 0, stiff * a["compression"], stiff)
    u = d / L[:, None]
    return k * np.einsum("ij,ij->i", u, lam[E[:, 0]] - lam[E[:, 1]])
