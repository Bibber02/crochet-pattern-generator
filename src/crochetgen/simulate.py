"""Forward simulator: from a pattern worked in the round to the stuffed 3D shape.

Each stitch becomes a point. Springs join stitches next to each other in a
round (rest length = stitch width) and each stitch to the stitch(es) it is
worked into (rest length = stitch height). The surface between rounds is
triangulated, and stuffing is modelled as pressure that pushes the surface
outward, balanced by the fabric. The shape is the minimum of

    stretching + shearing + bending + filling energy

- *Stretching*: the stitch springs. Fabric bunches up more easily than it stretches.
- *Shearing*: diagonal springs across each stitch (Provot 1995).
- *Bending*: crochet is thick, so it resists folds. Three stitches in a line want to stay as
  curved as they were made: straight up the piece, and around a round of n stitches turning
  by 1/n of a full turn at each. Without this the same pattern can settle into several
  different shapes (wrinkled one way or another), and which one came out depended on the solver.

Classic mode uses -pressure x volume, tuning pressure for a chosen mean stretch.
YarnModel uses a fixed quantity of compressible filling and nonlinear fabric.
Edge lengths plus a curvature term is also what Greer and Mould (2025) use to
predict real crocheted pieces (they found them similar, not identical, and use no pressure:
that part is ours).

The minimum is found with L-BFGS, started from the inverse of the stitch network's own
stiffness (its Laplacian) instead of the identity, as Liu, Bouaziz and Kavan (2017) do for
elastic bodies: a push on one stitch is felt through the whole piece at once instead of
travelling one stitch per step. It needs about ten times fewer steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu

from . import trial
from .chart2d import Gauge
from .fabric3d import Filling, YarnModel, current_material
from .graph import build_graph
from .pattern import Pattern, RowKind

# Stitch heights relative to sc: starting points, to be calibrated on real swatches.
HEIGHT = {"sc": 1.0, "inc": 1.0, "dec": 1.0, "hdc": 1.5, "dc": 2.0, "slst": 0.4}

# Fabric stiffness beyond the stitch springs, relative to them.
# ``shear``: stitches sliding past each other. ``bend``: folding; for a solid sheet as thick as t
# and stitches as wide as w it is (t / w)^2 / 12, and single crochet is nearly as thick as it is
# wide. Fit to measured test pieces with ``crochetgen calibrate``.
# ``lean``: how far the top of a single crochet sits behind the stitch it is worked into, against the
# working direction, in stitch widths. Rounds that are never turned pile it up: the piece twists. About
# 0.2 to 0.5 for the usual single crochet (yarn over); guides disagree on the "X" one (yarn under).
FABRIC = {"shear": 0.1, "bend": 0.05, "lean": trial.LEAN}

# How exactly the balance of forces is solved: the largest force left on any stitch, as a
# fraction of the force that stretches one stitch by its own width.
TOLERANCE = 2e-4

SEWN = 5.0  # stiffness of a sewn seam next to that of one stitch
TOUCH = 0.5  # and of one stuffed piece pressing on another


class Wall:
    """The stuffed piece a part is sewn onto: the part cannot sink into it."""

    def __init__(self, V: np.ndarray, F: np.ndarray, free) -> None:
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.c = V[F].mean(axis=1)
        self.tree = cKDTree(self.c)
        self.free = np.asarray(free)  # the stitches at the seam lie on it anyway

    def push(self, x: np.ndarray, grad: np.ndarray) -> float:
        if not np.isfinite(x).all():  # a step that went too far: take it back
            return np.inf
        _, k = self.tree.query(x)
        d = np.minimum(np.einsum("ij,ij->i", x - self.c[k], self.n[k]), 0.0)
        d[self.free] = 0.0
        grad += TOUCH * d[:, None] * self.n[k]
        return 0.5 * TOUCH * float(d @ d)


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
    graph: object = None  # the pattern's stitch graph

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


STITCH, STEM, HELPER, SHEAR, BEND = range(5)  # kinds of spring (``aux["kind"]``)


def _structure(pattern: Pattern, gauge: Gauge, closed: bool, round_scale=None, height=None, rim=None):
    """The fabric and its surface triangles.

    Everything elastic is a "spring" on a weighted sum of points: ``|G x|`` wants to be ``rest``
    with stiffness ``stiff``. For a spring between two points the weights are +1 and -1; for
    bending they are those of a second difference along three stitches in a line. So the
    energy, its gradient and its Hessian need one formula only.

    ``round_scale``: per round, multiplies the stitch width (a stand-in for a fractional stitch
    count); ``height``: per stitch, multiplies the sc height (default: from the stitch kind).
    ``rim``: where the last round's stitches are sewn on, for a piece that is left open."""
    g = build_graph(pattern)
    if not pattern.rows or pattern.rows[0].kind not in (RowKind.MAGIC_RING, RowKind.OVAL):
        raise ValueError("the simulator needs a pattern worked in the round from a magic ring or an oval start")
    oval = pattern.rows[0].kind is RowKind.OVAL
    w, h = gauge.stitch_w_cm, gauge.stitch_h_cm
    n = len(g.stitches)
    bottom, top = n, n + 1
    rounds = g.rows
    hgt = h * np.array([height[st.id] if height is not None else HEIGHT.get(st.kind, 1.0) for st in g.stitches])
    widths = [w * (round_scale[ri] if round_scale is not None else 1.0) for ri in range(len(rounds))]
    ks, kb = FABRIC.get("shear", 0.0), FABRIC.get("bend", 0.0)
    lean = 1.45 * FABRIC.get("lean", 0.0)  # (stuffing pulls the stitches upright again: this gives what is asked)

    edges, rest, stiff, kind, owner = [], [], [], [], []

    def springs(i, j, length, k, kd, who):
        i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
        edges.append(np.column_stack([i, j]))
        for lst, v, t in ((rest, length, float), (stiff, k, float), (kind, kd, np.int64), (owner, who, np.int64)):
            lst.append(np.broadcast_to(np.asarray(v, dtype=t), len(i)))

    foundation = [g.before_turn(i) for i in range(len(rounds))]
    for ri, row in enumerate(foundation):
        springs(row, np.roll(row, -1), widths[ri], 1.0, STITCH, ri)
    # Two open strips on top of the original arc. Their ends share the
    # neighbouring stitches outside the turn, where the edge steps down.
    # Never close a partial row into a tiny ring.
    strips = []
    for ri, turn in g.turns.items():
        edge = rounds[ri]
        a, b = turn.start, turn.start + len(turn.base)
        left, right = edge[a - 1], edge[b % len(edge)]
        for low, high in ((turn.base, turn.middle), (turn.middle, edge[a:b])):
            chain = [left, *high, right]
            springs(chain[:-1], chain[1:], widths[ri], 1.0, STITCH, ri)
            strips.append((ri, left, low, high, right))
    up = [(st.id, b) for st in g.stitches for b in st.base] + ([] if oval else [(bottom, i) for i in rounds[0]])
    who = np.array([a if a != bottom else b for a, b in up])
    up = np.array(up)
    stems = hgt[who]
    if lean:  # the way back of a short row is worked the other way, but leans by as much
        stems = np.where((up[:, 0] == bottom) | (up[:, 1] == bottom), stems, np.hypot(stems, lean * w))
    springs(up[:, 0], up[:, 1], stems, 1.0, STEM, who)  # the first round's stems meet in the magic ring
    if oval:  # the foundation chain, one stitch wide each; the start point sits in its middle
        ch = np.asarray(g.chain)
        springs(ch[:-1], ch[1:], w, 1.0, STITCH, -1)
        mid = (len(ch) - 1) / 2
        near = sorted({int(np.floor(mid)), int(np.ceil(mid))})
        springs([bottom] * len(near), ch[near], (mid - np.floor(mid)) * w, 1.0, HELPER, -1)
    last = rounds[-1]
    if closed:
        springs([top] * len(last), last, 0.3 * w, 1.0, HELPER, -1)  # weave through the last round, pull tight
    elif rim is not None:  # sewn on: the edge keeps the size and shape of the seam
        springs([top] * len(last), last, np.linalg.norm(rim - np.mean(rim, axis=0), axis=1), 4.0, HELPER, -1)
    else:  # weak: only keeps the open edge from collapsing
        springs([top] * len(last), last, len(last) * w / (2 * np.pi), 0.05, HELPER, -1)

    tris = []
    ring = rounds[0]
    if not oval:
        for k in range(len(ring)):
            tris.append((bottom, ring[(k + 1) % len(ring)], ring[k]))
    diag, diag_at = [], []
    # an oval's first round is worked into the chain: its strip closes over the chain from both sides
    for ri, row in enumerate(foundation[1:] if not oval else foundation, start=1 if not oval else 0):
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
                if ri == 0:
                    continue  # round the chain: no shear (the shaping prices count rounds 2 on)
                diag += [(s.id, b), (t.id, a)]
                diag_at += [(ri, hgt[t.id], 1 + lean), (ri, hgt[s.id], 1 - lean)]
    for k, (ri, left, low, high, right) in enumerate(strips):
        way = -lean if k % 2 == 0 else lean  # there and back: the first of each two is worked the other way
        # A fan at each turn closes the side for the pressure integral.
        tris.extend([(left, low[0], high[0]), (low[-1], right, high[-1])])
        for a, b, s, t in zip(low, low[1:], high, high[1:]):
            tris.extend([(a, b, t), (a, t, s)])
            diag.extend([(s, b), (t, a)])
            diag_at.extend([(ri, hgt[t], 1 + way), (ri, hgt[s], 1 - way)])
    for k in range(len(last)):
        tris.append((last[k], last[(k + 1) % len(last)], top))
    if ks > 0 and diag:
        d, of = np.array(diag), np.array([ri for ri, _, _ in diag_at])
        across = np.array(widths)[of] * [c for _, _, c in diag_at]
        springs(d[:, 0], d[:, 1], np.hypot(across, [b for _, b, _ in diag_at]), ks, SHEAR, of)
    E = np.vstack(edges)
    m = len(E)
    rows = [np.arange(m), np.arange(m)]
    cols = [E[:, 0], E[:, 1]]
    vals = [np.ones(m), -np.ones(m)]
    if kb > 0:
        # around: the stitch before, this one, the one after; made to turn 2 pi / n at each stitch
        arcs = [(ri, row, True) for ri, row in enumerate(foundation)]
        arcs += [(ri, high, False) for ri, _, _, high, _ in strips]
        turning = _oval_turning(g, rounds, w) if oval else None
        for ri, row, circular in arcs:
            around = len(rounds[ri])
            n_r = len(row) if circular else len(row) - 2
            if around < 5 or n_r <= 0:
                continue
            at = m + np.arange(n_r)
            rows += [at, at, at]
            if circular:
                cols += [np.roll(row, 1), np.asarray(row), np.roll(row, -1)]
            else:
                cols += [np.asarray(row[:-2]), np.asarray(row[1:-1]), np.asarray(row[2:])]
            vals += [np.ones(n_r), np.full(n_r, -2.0), np.ones(n_r)]
            if turning is not None and circular and ri not in g.turns:
                # an oval's rounds are made straight along the chain and turn at its two ends
                rest.append(2 * widths[ri] * np.sin(turning[ri] / 2))
            else:
                rest.append(np.full(n_r, 2 * widths[ri] * np.sin(np.pi / around)))
            stiff.append(np.full(n_r, kb))
            kind.append(np.full(n_r, BEND))
            owner.append(np.full(n_r, ri))
            m += n_r
        if oval and len(g.chain) >= 3:  # the chain stays straight
            ch = np.asarray(g.chain)
            n_c = len(ch) - 2
            at = m + np.arange(n_c)
            rows += [at, at, at]
            cols += [ch[:-2], ch[1:-1], ch[2:]]
            vals += [np.ones(n_c), np.full(n_c, -2.0), np.ones(n_c)]
            rest.append(np.zeros(n_c))
            stiff.append(np.full(n_c, kb))
            kind.append(np.full(n_c, BEND))
            owner.append(np.full(n_c, -1))
            m += n_c
        # up the piece: the stitches worked into this one, this one, those it is worked into; made
        # straight. Steps of different heights count by their slope
        kids: list[list[int]] = [[] for _ in range(n)]
        for st in g.stitches:
            for b in st.base:
                kids[b].append(st.id)
        if closed:
            for i in last:
                kids[i] = [top]
        step = np.r_[hgt, 0.0, 0.5 * h]  # from each point down to what it is worked into
        r_, c_, v_, n_up = [], [], [], 0
        for st in g.stitches:
            above = kids[st.id]
            if not above or st.kind == "ch":  # (a chain has stitches above it on both sides)
                continue
            below = st.base or (bottom,)
            h1, h0 = float(np.mean(step[above])), float(step[st.id])
            mean = 0.5 * (h0 + h1)
            a, b = mean / h1, mean / h0
            for i in above:
                r_.append(m + n_up), c_.append(i), v_.append(a / len(above))
            for i in below:
                r_.append(m + n_up), c_.append(i), v_.append(b / len(below))
            r_.append(m + n_up), c_.append(st.id), v_.append(-a - b)
            n_up += 1
        rows.append(np.array(r_, dtype=np.int64)), cols.append(np.array(c_, dtype=np.int64)), vals.append(np.array(v_))
        rest.append(np.zeros(n_up))
        stiff.append(np.full(n_up, kb))
        kind.append(np.full(n_up, BEND))
        owner.append(np.full(n_up, -1))
        m += n_up
    G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, n + 2))
    kind, owner, rest = np.concatenate(kind), np.concatenate(owner), np.concatenate(rest)
    # how every rest length grows with the log of its round's stitch width, and with that of all heights
    of_round = (owner >= 0) & (kind != STEM)
    w2 = np.where(of_round, np.array(widths)[np.where(of_round, owner, 0)], 0.0) ** 2
    with_width = np.where(kind == SHEAR, w2 / np.maximum(rest, 1e-12), np.where(of_round, rest, 0.0))
    with_height = np.where(kind == SHEAR, rest - with_width, np.where(kind == STEM, rest, 0.0))
    meta = dict(kind=kind, owner=owner, with_width=with_width, with_height=with_height)
    return g, rounds, bottom, top, G, rest, np.concatenate(stiff), np.array(tris), meta


def _stadium(t: np.ndarray, straight: float, perimeter: float) -> np.ndarray:
    """Points at fractions ``t`` of the way round a stadium (two straight sides ``straight`` long
    joined by half circles) of the given perimeter, centred on 0 with the straight sides along x.
    ``t`` = 0 is the right-hand end of the side at -y, and the way round runs to the left first."""
    R = max(perimeter - 2 * straight, 1e-6) / (2 * np.pi)
    s = (np.asarray(t, float) % 1.0) * (2 * straight + 2 * np.pi * R)
    out = np.zeros((len(s), 2))
    a = s < straight
    out[a] = np.column_stack([straight / 2 - s[a], np.full(a.sum(), -R)])
    b = (s >= straight) & (s < straight + np.pi * R)
    ang = (s[b] - straight) / R
    out[b] = np.column_stack([-straight / 2 - R * np.sin(ang), -R * np.cos(ang)])
    c = (s >= straight + np.pi * R) & (s < 2 * straight + np.pi * R)
    out[c] = np.column_stack([-straight / 2 + (s[c] - straight - np.pi * R), np.full(c.sum(), R)])
    d = s >= 2 * straight + np.pi * R
    ang = (s[d] - 2 * straight - np.pi * R) / R
    out[d] = np.column_stack([straight / 2 + R * np.sin(ang), R * np.cos(ang)])
    return out


def _oval_rounds(g, rounds, w):
    """Where each stitch of an oval piece sits on a stadium round its chain, as made: (fraction of
    the way round per stitch id, straight length)."""
    straight = (len(g.chain) - 1) * w
    t = np.zeros(len(g.stitches))
    for ri, row in enumerate(rounds):
        m = len(row)
        phase = 0.0 if ri == 0 else t[g.stitches[g.before_turn(ri)[0]].base[0]]
        t[row] = phase + np.arange(m) / m
    return t, straight


def _oval_turning(g, rounds, w) -> list[np.ndarray]:
    """For each round of an oval piece, how far it turns at each of its stitches (radians): none
    along the straight sides, all of it round the ends."""
    t, straight = _oval_rounds(g, rounds, w)
    out = []
    for ri, row in enumerate(g.before_turn(i) for i in range(len(rounds))):
        p = _stadium(t[row], straight, max(len(row) * w, 2 * straight + 6 * w))
        a, b = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
        ang = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
        out.append(np.abs(ang) * (2 * np.pi / max(np.abs(ang).sum(), 1e-9)))
    return out


def _initial(g, rounds, bottom, top, gauge):
    w, h = gauge.stitch_w_cm, gauge.stitch_h_cm
    n = len(g.stitches)
    x = np.zeros((n + 2, 3))
    if g.chain:
        t, straight = _oval_rounds(g, rounds, w)
        x[g.chain] = np.column_stack([np.linspace(-straight / 2, straight / 2, len(g.chain)),
                                      np.zeros(len(g.chain)), np.zeros(len(g.chain))])
        for ri, row in enumerate(rounds):
            p = _stadium(t[row], straight, max(len(row) * w, 2 * straight + 6 * w))
            x[row] = np.column_stack([p, np.full(len(row), (ri + 1) * h)])
        x[top] = (0, 0, (len(rounds) + 1) * h)
        return x
    angle = np.zeros(n)
    for ri, row in enumerate(rounds):
        m = len(row)
        if ri == 0:
            phase = 0.0
        else:
            phase = angle[g.stitches[g.before_turn(ri)[0]].base[0]]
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


class _Balance:
    """The energy of one piece, its gradient, and a solver for where the forces balance."""

    def __init__(self, G, rest, stiff, kind, tris, n, compression, *,
                 material=None, filling=None, width=None, seam=None, wall=None, pull=None):
        self.seam = seam  # (points, places): held there, as sewing does
        self.wall = wall
        self.pull = pull  # a small force on every stitch: a part sewn on along a line is free to swing
        self.filling = filling
        self.nonlinear = material is not None
        if self.nonlinear:
            stiff = stiff.copy()
            stiff[kind == STITCH] *= material.course
        self.G, self.GT = G, G.T.tocsr()
        self.rest, self.stiff = rest, stiff
        # fabric bunches up more easily than it stretches; bending is the same both ways
        self.squash = np.where(kind == BEND, stiff, stiff * compression)
        if self.nonlinear:
            # U = k*extension^2/2 + q*extension^4/4. The artificial
            # closing and rim spokes have no yarn hardening term.
            links = (kind == STITCH) | (kind == STEM)
            self.q_tension = np.zeros_like(rest)
            self.q_compression = np.zeros_like(rest)
            for q, k, coefficient in ((self.q_tension, stiff, material.tension),
                                      (self.q_compression, self.squash, material.packing)):
                q[links] = k[links] * coefficient / rest[links]**2
                shear = kind == SHEAR
                q[shear] = k[shear] * material.shear / rest[shear]**2
                # Curvature is a second difference. Use stitch width as its
                # scale, including when a straight column has zero rest bend.
                bend = kind == BEND
                q[bend] = k[bend] * material.fold / width**2
        self.tris, self.n = tris, n
        m = len(tris)
        self.corner = sp.csr_matrix((np.ones(3 * m), (tris.T.ravel(), np.tile(np.arange(m), 3))), shape=(n, m))
        L = (self.GT @ sp.diags(stiff) @ G).tocsc()
        hold = np.full(n, 1e-4 * float(L.diagonal().mean()))
        if seam is not None:
            hold[seam[0]] += SEWN
        L = (L + sp.diags(hold)).tocsc()
        self.lu = splu(L, permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0)

    def volume(self, x):
        a, b, c = (x[self.tris[:, k]] for k in range(3))
        return float(np.einsum("ij,ij->", a, _cross(b - a, c - a))) / 6.0

    def energy(self, x, p):
        d = self.G @ x
        L = np.sqrt(np.einsum("ij,ij->i", d, d))
        ext = L - self.rest
        k = np.where(ext < 0, self.squash, self.stiff)
        f = k * ext
        elastic = 0.5 * float(f @ ext)
        if self.nonlinear:
            q = np.where(ext < 0, self.q_compression, self.q_tension)
            hard = q * ext * ext * ext
            elastic += 0.25 * float(hard @ ext)
            f += hard
        grad = self.GT @ ((f / np.maximum(L, 1e-12))[:, None] * d)
        a = x[self.tris[:, 0]]
        N = _cross(x[self.tris[:, 1]] - a, x[self.tris[:, 2]] - a)
        vol = float(np.einsum("ij,ij->", a, N)) / 6.0
        if self.filling is not None:
            bulk, p, _ = self.filling.response(vol)
        else:
            bulk = -p * vol
        grad -= (p / 6.0) * (self.corner @ N)  # the surface is closed, so the volume's gradient is this simple
        if self.seam is not None:
            i, at = self.seam
            off = x[i] - at
            elastic += 0.5 * SEWN * float(np.einsum("ij,ij->", off, off))
            grad[i] += SEWN * off
        if self.pull is not None:
            elastic -= float((x @ self.pull).sum())
            grad -= self.pull
        if self.wall is not None:
            elastic += self.wall.push(x, grad)
        return elastic + bulk, grad

    def derivatives(self, x, kind):
        """Radial tangent, force/length and negative rest derivative of force."""
        lengths = np.linalg.norm(self.G @ x, axis=1)
        ext = lengths - self.rest
        k = np.where(ext < 0, self.squash, self.stiff)
        q = np.where(ext < 0, self.q_compression, self.q_tension)
        extra = q * ext**2
        tangent = k + 3 * extra
        transverse = (k + extra) * ext / np.maximum(lengths, 1e-12)
        transverse[lengths == 0] = tangent[lengths == 0]
        # On yarn links and diagonals q itself scales as rest^(-2).
        response = tangent.copy()
        moving = (kind != BEND) & (kind != HELPER)
        response[moving] += 2 * extra[moving] * ext[moving] / self.rest[moving]
        return dict(tangent=tangent, transverse=transverse, response=response)

    def solve(self, x, p, tol, max_iter=2000, memory=8):
        """L-BFGS from ``x``, with the inverse of the fabric's stiffness matrix as the first guess of
        the inverse Hessian. Stops when no point has more than ``tol`` of force left."""
        E, g = self.energy(x, p)
        hist: list = []
        for it in range(max_iter):
            if np.abs(g).max() < tol:
                return x, it, True
            q = g.copy()
            al = []
            for s, y, rho in reversed(hist):
                a = rho * float(np.vdot(s, q))
                al.append(a)
                q -= a * y
            z = self.lu.solve(q)
            for (s, y, rho), a in zip(hist, reversed(al)):
                z += (a - rho * float(np.vdot(y, z))) * s
            slope = -float(np.vdot(g, z))
            if slope >= 0:  # should not happen; start the memory again
                hist, z = [], self.lu.solve(g)
                slope = -float(np.vdot(g, z))
            t = 1.0
            while True:
                xn = x - t * z
                En, gn = self.energy(xn, p)
                if En <= E + 1e-4 * t * slope:
                    break
                t *= 0.5
                if t < 1e-8:  # the energy cannot be lowered any more at this precision
                    return x, it, bool(np.abs(g).max() < 100 * tol)
            s, y = xn - x, gn - g
            sy = float(np.vdot(s, y))
            if sy > 1e-10 * np.sqrt(float(np.vdot(s, s)) * float(np.vdot(y, y))):
                hist.append((s, y, 1.0 / sy))
                del hist[:-memory]
            x, E, g = xn, En, gn
        return x, max_iter, False


def simulate(pattern: Pattern, gauge: Gauge, *, closed: bool = True, target_strain: float = 0.05,
             compression: float = 0.5, max_iter: int = 2000, init=None, round_scale=None, height=None,
             pressure: float | None = None, x0=None, tol: float = TOLERANCE, rim=None,
             material: YarnModel | None = None, filling: Filling | None = None, seam=None, onto=None, pull=None) -> SimResult:
    """``init``: optional starting positions as (points per round, bottom point, top point),
    e.g. the stitches laid out on the 3D model; the default stacks circles. ``x0``: a full
    position array to start from (e.g. the previous solution, for a small change).

    ``target_strain``: average stretch from stuffing (0.05 = 5%). ``compression``: how much
    easier the fabric squashes than stretches (1 = same). Both are calibration settings to be
    set from measured test pieces. ``pressure``: fixed stuffing pressure instead (no tuning).
    ``material=YarnModel()`` enables nonlinear fabric and a fixed amount of
    filling estimated from the pattern. Then target_strain sets nominal
    firmness and actual strain is an output. Supply ``filling`` for a known
    quantity or ``pressure`` for a constant load instead.
    ``seam``: where on the piece it is sewn onto each stitch of the last round of an open piece is held;
    ``onto``: that piece's surface (vertices, faces), which the part cannot sink into; ``pull``: a force on every stitch, such as its weight.
    ``round_scale`` / ``height`` / ``rim``: see ``_structure``. ``tol``: see ``TOLERANCE``."""
    if filling is not None and pressure is not None:
        raise ValueError("use either fixed pressure or compressible filling")
    material = material or current_material()
    g, rounds, bottom, top, G, rest, stiff, tris, meta = _structure(pattern, gauge, closed, round_scale, height, rim)
    n_st = len(g.stitches)
    if x0 is not None:
        x = np.asarray(x0, float).copy()
    elif init is None:
        x = _initial(g, rounds, bottom, top, gauge)
    else:
        pts, b, t = init
        x = np.zeros((n_st + 2, 3))
        for row, q in zip(rounds, pts):
            x[row] = q
        b = np.asarray(b, float)
        if g.chain:  # the start is the chain: its points along it, or the middle of where it lies
            if b.ndim == 2 and len(b) == len(g.chain):
                x[g.chain] = b
            else:
                c = b.reshape(-1, 3).mean(axis=0)
                for k, j in enumerate(g.chain):  # between the first round's stitches worked into it
                    kids = [s.id for s in g.stitches if j in s.base]
                    x[j] = 0.5 * (c + x[kids].mean(axis=0)) if kids else c
            b = x[g.chain].mean(axis=0)
        x[bottom], x[top] = b.reshape(-1, 3).mean(axis=0) if b.ndim == 2 else b, t
    if x0 is None:
        # Separate the three layers at the turn, for either initialisation.
        # The solver is free to move every point, including both ends.
        for ri, turn in g.turns.items():
            upper = rounds[ri][turn.start:turn.start + len(turn.base)]
            mid = x[upper].copy()
            below = np.array([x[list(g.stitches[j].base)].mean(axis=0) for j in turn.base])
            x[turn.base] = (mid + below) / 2
            x[turn.middle] = mid
            x[upper] += (mid - below) / 2
    kind = meta["kind"]
    if material is not None and filling is None and pressure is None:
        filling = material.filling(pattern, gauge, target_strain, closed=closed)
        meta["firmness"] = target_strain
    sys_ = _Balance(G, rest, stiff, kind, tris, n_st + 2, compression, material=material,
                    filling=filling, width=gauge.stitch_w_cm,
                    seam=None if seam is None else (np.asarray(rounds[-1]), np.asarray(seam, float)),
                    wall=None if onto is None else Wall(*onto, np.r_[np.concatenate(rounds[-2:]), top]), pull=pull)
    if sys_.volume(x) < 0:
        tris = tris[:, ::-1].copy()
        sys_.tris = tris
    main = np.nonzero(kind <= STEM)[0]
    main = main[(G[main][:, [bottom, top]].getnnz(axis=1) == 0)]  # stitch springs, not those to the two ends
    Gm, rm = G[main], rest[main]

    def stretch(x):
        return np.linalg.norm(Gm @ x, axis=1) / rm - 1

    force = tol * gauge.stitch_w_cm
    r_eff = max(len(r) for r in rounds) * gauge.stitch_w_cm / (2 * np.pi)
    iters, ok = 0, False
    if pressure is not None or filling is not None or target_strain == 0:
        p = pressure if pressure is not None else 0.
        x, iters, ok = sys_.solve(x, p, force, max_iter)
    else:
        # find the pressure that gives the wanted stretch: roughly solved shapes first (each starts
        # from the last, so they are cheap), stretch growing about as pressure^slope
        p = 2.0 * target_strain / max(r_eff, 1e-6)
        last, slope = None, 1.0
        for _ in range(8):
            x, it, _ = sys_.solve(x, p, 10 * force, max_iter)
            iters += it
            mean = float(np.mean(np.maximum(stretch(x), 0)))
            if mean <= 0 or abs(mean / target_strain - 1) < 0.02:
                break
            if last is not None and abs(np.log(p / last[0])) > 1e-3:
                slope = float(np.clip(np.log(mean / last[1]) / np.log(p / last[0]), 0.4, 1.5))
            last = (p, mean)
            p *= float(np.clip((target_strain / mean) ** (1 / slope), 0.3, 3.0))
        x, it, ok = sys_.solve(x, p, force, max_iter)
        iters += it
    signed = stretch(x)
    strain = np.abs(signed)
    meta.update(mean_extension=float(signed.clip(min=0).mean()), peak_extension=max(0., float(signed.max())))
    shown = tris if closed else tris[(tris != top).all(axis=1)]  # open: drop the helper cap
    if material is not None:
        meta.update(material=material, **sys_.derivatives(x, kind))
    if filling is not None:
        volume = sys_.volume(x)
        _, p, slope = filling.response(volume)
        ok = ok and volume > 0
        a, b, c = (x[tris[:, k]] for k in range(3))
        dv = (sys_.corner @ _cross(b - a, c - a)) / 6.
        meta.update(filling=filling, volume=volume, volume_mode=np.sqrt(slope) * dv.ravel())
    aux = dict(G=G, rest=rest, stiff=sys_.stiff, squash=sys_.squash, tris=tris, p=p, **meta)
    return SimResult(x, shown, rounds, bottom, top if closed else None,
                     float(strain.mean()), float(strain.max()), ok, iters, aux, g)


# ------------------------------------------------------------------ gradients (adjoint method)

def _skew(v: np.ndarray) -> np.ndarray:
    """(n, 3) vectors to (n, 3, 3) cross-product matrices: skew(v) @ u = v x u."""
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], -1),
                     np.stack([v[:, 2], z, -v[:, 0]], -1),
                     np.stack([-v[:, 1], v[:, 0], z], -1)], 1)


def _sparse_hessian(sim: SimResult):
    """Local Hessian, holding the current pressure fixed."""
    a = sim.aux
    x = sim.positions
    G, rest, tris, p = a["G"], a["rest"], a["tris"], a["p"]
    n = len(x)
    d = G @ x
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    u = d / L[:, None]
    k = np.where(L < rest, a["squash"], a["stiff"])
    uu = u[:, :, None] * u[:, None, :]
    if "tangent" in a:
        K = (a["tangent"][:, None, None] * uu
             + a["transverse"][:, None, None] * (np.eye(3) - uu))
    else:
        K = k[:, None, None] * (uu + (1 - rest / L)[:, None, None] * (np.eye(3) - uu))
    m = len(rest)
    i3 = np.arange(3 * m).reshape(m, 3)
    blocks = sp.csr_matrix((K.ravel(), (np.repeat(i3, 3, axis=1).ravel(), np.tile(i3, (1, 3)).ravel())),
                           shape=(3 * m, 3 * m))
    G3 = sp.kron(G, sp.identity(3), format="csr")
    H = (G3.T @ blocks @ G3).tocsc()
    rows, cols, vals = [], [], []

    def block(i, j, B):
        r = (3 * i)[:, None, None] + np.arange(3)[None, :, None]
        c = (3 * j)[:, None, None] + np.arange(3)[None, None, :]
        rows.append(np.broadcast_to(r, B.shape).ravel())
        cols.append(np.broadcast_to(c, B.shape).ravel())
        vals.append(B.ravel())

    A, B, C = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    i, j, l = tris[:, 0], tris[:, 1], tris[:, 2]
    f = -p / 6.0
    block(i, j, f * -_skew(C))
    block(i, l, f * _skew(B))
    block(j, i, f * _skew(C))
    block(j, l, f * -_skew(A))
    block(l, i, f * -_skew(B))
    block(l, j, f * _skew(A))
    V = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * n))
    return (H + V).tocsc()


def hessian(sim: SimResult):
    """Energy Hessian. A compressible filling adds a rank-one term,
    applied implicitly so it never produces a dense stitch-by-stitch matrix."""
    H = _sparse_hessian(sim)
    v = sim.aux.get("volume_mode")
    if v is None:
        return H
    return sp.linalg.aslinearoperator(H) + sp.linalg.aslinearoperator(v[:, None]) @ sp.linalg.aslinearoperator(v[None])


def rest_gradient(sim: SimResult, dJdx: np.ndarray) -> np.ndarray:
    """dJ/d(rest length) of every spring, for a function J of the solved positions whose
    gradient is ``dJdx`` (n, 3). One sparse solve (the adjoint method)."""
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
    H = _sparse_hessian(sim)
    eps = 1e-6 * float(np.abs(H.diagonal()).mean())
    lu = splu((H + eps * sp.identity(3 * n, format="csc")).tocsc(), permc_spec="MMD_AT_PLUS_A")
    lam = lu.solve(gv)
    v = sim.aux.get("volume_mode")
    if v is not None:
        # Sherman-Morrison for H + vv^T, v = sqrt(-dp/dV) grad V.
        z = lu.solve(v)
        lam -= z * ((v @ lam) / (1 + v @ z))
    lam = lam - Q @ (Q.T @ lam)
    lam = lam.reshape(n, 3)
    a = sim.aux
    d = a["G"] @ x
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    k = a["response"] if "response" in a else np.where(L < a["rest"], a["squash"], a["stiff"])
    return k * np.einsum("ij,ij->i", d / L[:, None], a["G"] @ lam)
