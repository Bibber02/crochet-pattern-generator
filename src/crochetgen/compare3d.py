"""How close a simulated piece is to the model: line the two up, then measure the distance
between the surfaces, both ways.

This runs after every simulation, so it has to be quick and it must not jitter: with points drawn
at random on the simulated piece, the same shape scores a little differently after the smallest
change, and a search chases that noise. So:

- simulated piece to model: the mean over the piece is taken with a fixed rule on every triangle
  (its middle and corners, exact for anything that varies up to quadratically over it);
- model to simulated piece: the same points of the model every time;
- the model's distances come from a dense cloud of points on it with their normals, searched with
  a k-d tree, made once per model;
- lining up is point-to-plane ICP (Chen and Medioni 1992) in both directions, which settles in a
  few steps where moving points straight onto their nearest neighbours needs dozens.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .amigurumi import Fit
from .mesh3d import Surface, _point_triangle

SPACING = 0.07  # cm between the points that stand for the model's surface
CHECK_POINTS = 2500  # points of the model whose distance to the simulated piece is measured
COVERED = 0.1  # how much the surface under a part that is sewn on counts: nobody sees it


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and shift t with R p + t closest to q."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cq - R @ cp


def spread_points(surf: Surface, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` points spread evenly over the surface (the part that is crocheted) and the face each
    lies on: one at every equal step of area, at a varied place in its triangle. Always the same
    for the same surface."""
    area = surf.face_areas
    cum = np.cumsum(area if surf.hidden is None else np.where(surf.hidden, 0.0, area))
    f = np.searchsorted(cum, (np.arange(n) + 0.5) / n * cum[-1])
    f = np.minimum(f, len(cum) - 1)
    k = np.arange(n)
    u, v = (0.5 + k * 0.7548776662466927) % 1, (0.5 + k * 0.5698402909980532) % 1  # R2 sequence
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    A, B, C = (surf.V[surf.F[f, i]] for i in range(3))
    return A + u[:, None] * (B - A) + v[:, None] * (C - A), f


def _directions(n: int = 64) -> np.ndarray:
    """Directions spread evenly over half a sphere (a size across is the same both ways)."""
    z = (np.arange(n) + 0.5) / n
    a = np.arange(n) * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.column_stack([r * np.cos(a), r * np.sin(a), z])


DIRECTIONS = _directions()


def across(X: np.ndarray) -> np.ndarray:
    """The size across in each of ``DIRECTIONS``."""
    p = X @ DIRECTIONS.T
    return p.max(axis=0) - p.min(axis=0)


class ModelIndex:
    """What comparing needs to know of the model, made once and kept with it."""

    def __init__(self, surf: Surface):
        area = surf.area if surf.hidden is None else float(surf.face_areas[~surf.hidden].sum())
        n = int(np.clip(area / SPACING ** 2, 6000, 60000))
        self.P, f = spread_points(surf, n)
        self.N = surf.face_normals[f]
        self.spacing = float(np.sqrt(area / n))
        self.tree = cKDTree(self.P)
        self.check, fc = spread_points(surf, CHECK_POINTS)
        counts = np.ones(len(surf.F)) if surf.covered is None else np.where(surf.covered, COVERED, 1.0)
        self.counts, self.check_w = counts[f], counts[fc] / counts[fc].sum()
        self.centre, self.axes = surf.principal_axes()
        V = surf.V[np.unique(surf.shown)]
        self.extents = np.ptp(V @ self.axes.T, axis=0)
        self.size = float(self.extents[0])
        self.across = across(V)

    @staticmethod
    def of(surf: Surface) -> "ModelIndex":
        if "model_index" not in surf._cache:
            surf._cache["model_index"] = ModelIndex(surf)
        return surf._cache["model_index"]

    def nearest(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance, closest point) on the model for each point: measured to the plane of the
        surface around the nearest of its points."""
        return self.look(X)[:2]

    def look(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``nearest``, and how much that place on the model counts."""
        _, j = self.tree.query(X)
        v, n = X - self.P[j], self.N[j]
        r = np.einsum("ij,ij->i", v, n)
        side = v - r[:, None] * n  # along the surface: 0 up to the spacing, more only past an edge
        ls = np.linalg.norm(side, axis=1)
        over = np.maximum(ls - self.spacing, 0.0)
        off = r[:, None] * n + (over / np.maximum(ls, 1e-12))[:, None] * side
        return np.hypot(r, over), X - off, self.counts[j]


def rule(X: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points and weights to average over a triangle mesh: each triangle's middle (3/4 of its area)
    and corners (1/12 each). Returns (middles, their weights, the vertices' weights); all the
    weights add up to 1."""
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    area = area / max(area.sum(), 1e-12)
    wv = np.bincount(F.ravel(), np.repeat(area, 3), minlength=len(X)) / 12
    return (a + b + c) / 3, 0.75 * area, wv


def _small_turn(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def align(index: ModelIndex, X: np.ndarray, F: np.ndarray, steps: int = 25) -> tuple[np.ndarray, float]:
    """Move ``X`` (turn and shift only) so the two surfaces lie as close as they can. Returns
    the moved points and the remaining mean squared distance."""
    mid, wm, wv = rule(X, F)
    S, w = np.vstack([mid, X]), np.r_[wm, wv]
    keep = w > 0
    S, w = S[keep], w[keep]
    T, Tw = index.check[::3], index.check_w[::3] / index.check_w[::3].sum()
    Nf = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    Nf /= np.maximum(np.linalg.norm(Nf, axis=1, keepdims=True), 1e-12)
    tree = cKDTree(mid)  # in the piece's own frame: the model's points are moved to it instead
    R, t = np.eye(3), np.zeros(3)
    err = np.inf
    best = (np.inf, R, t)
    for _ in range(steps):
        Y = S @ R.T + t
        _, j = index.tree.query(Y)
        n1, w1 = index.N[j], w * index.counts[j]
        w1 = w1 / w1.sum()
        r1 = np.einsum("ij,ij->i", Y - index.P[j], n1)
        _, k = tree.query((T - t) @ R)
        n2 = Nf[k] @ R.T
        q2 = mid[k] @ R.T + t
        r2 = np.einsum("ij,ij->i", q2 - T, n2)
        last, err = err, float(w1 @ r1 ** 2 + Tw @ r2 ** 2)
        if err < best[0]:
            best = (err, R, t)
        if not err < last * (1 - 1e-4):
            break
        c = Y.mean(axis=0)
        J = np.vstack([np.c_[np.cross(Y - c, n1), n1] * np.sqrt(w1)[:, None],
                       np.c_[np.cross(q2 - c, n2), n2] * np.sqrt(Tw)[:, None]])
        res = np.r_[r1 * np.sqrt(w1), r2 * np.sqrt(Tw)]
        # a little damping keeps directions the surface does not hold (a ball turning) still
        A = J.T @ J
        scale = np.array([index.size ** 2] * 3 + [1.0] * 3)
        step = np.linalg.solve(A + 1e-4 * np.diag(scale), -J.T @ res)
        dR = _small_turn(step[:3])
        R = dR @ R
        t = dR @ (t - c) + c + step[3:]
    err, R, t = best
    return X @ R.T + t, err


@dataclass
class Distances:
    """Both surfaces' distances to each other, with where they were measured."""

    mid: np.ndarray  # middles of the simulated triangles
    w_mid: np.ndarray
    w_vert: np.ndarray  # weights of the simulated vertices
    d_mid: np.ndarray  # distances to the model
    q_mid: np.ndarray  # and the closest points on it
    d_vert: np.ndarray
    q_vert: np.ndarray
    d_model: np.ndarray  # from the model's check points to the simulated piece
    q_model: np.ndarray
    face: np.ndarray  # the simulated triangle each of those is closest to
    w_model: np.ndarray  # their weights

    @property
    def mean_out(self) -> float:  # simulated piece to model
        return float(self.w_mid @ self.d_mid + self.w_vert @ self.d_vert)

    @property
    def mean_in(self) -> float:  # model to simulated piece
        return float(self.w_model @ self.d_model)


def to_mesh(P: np.ndarray, X: np.ndarray, F: np.ndarray, mid: np.ndarray | None = None,
            k: int = 6, tree: cKDTree | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(distance, closest point, triangle) on a small triangle mesh for each point."""
    if tree is None:
        tree = cKDTree(X[F].mean(axis=1) if mid is None else mid)
    k = min(k, len(F))
    _, cand = tree.query(P, k=k)
    cand = cand.reshape(len(P), k)
    f = F[cand.ravel()]
    q = _point_triangle(np.repeat(P, k, axis=0), X[f[:, 0]], X[f[:, 1]], X[f[:, 2]]).reshape(len(P), k, 3)
    d = np.linalg.norm(P[:, None] - q, axis=2)
    j = d.argmin(axis=1)
    i = np.arange(len(P))
    return d[i, j], q[i, j], cand[i, j]


def distances(index: ModelIndex, X: np.ndarray, F: np.ndarray) -> Distances:
    mid, wm, wv = rule(X, F)
    d, q, counts = index.look(np.vstack([mid, X]))
    m = len(mid)
    wm, wv = wm * counts[:m], wv * counts[m:]
    both = wm.sum() + wv.sum()
    dm, qm, face = to_mesh(index.check, X, F, mid)
    return Distances(mid, wm / both, wv / both, d[:m], q[:m], d[m:], q[m:], dm, qm, face, index.check_w)


def _high(d: np.ndarray, w: np.ndarray, share: float = 0.99) -> float:
    """The distance that ``share`` of the surface stays under."""
    o = np.argsort(d)
    c = np.cumsum(w[o])
    return float(d[o][min(np.searchsorted(c, share * c[-1]), len(d) - 1)])


def measure(index: ModelIndex, X: np.ndarray, F: np.ndarray) -> tuple[Fit, Distances]:
    """The fit of a simulated piece that is already lined up."""
    D = distances(index, X, F)
    used = np.unique(F)  # not the helper point in the middle of an open end
    X = X[used]
    p = X @ index.axes.T
    e = p.max(axis=0) - p.min(axis=0)
    worst = max(_high(np.r_[D.d_mid, D.d_vert], np.r_[D.w_mid, D.w_vert]), _high(D.d_model, D.w_model))
    return Fit(height_err=float(e[0] / index.extents[0] - 1), width_err=float(e[1] / index.extents[1] - 1),
               shape_err_mean=0.5 * (D.mean_out + D.mean_in) / index.size, shape_err_max=worst / index.size,
               size_err=float(np.abs(across(X) / index.across - 1).mean())), D


def surface_fit(target: Surface, sim, guide: np.ndarray | None = None) -> tuple[Fit, np.ndarray, np.ndarray]:
    """Fit of the simulated surface to the model: line it up (turn and shift, no scaling), then
    measure distances both ways. ``guide``: where the first points (the stitches) were planned on
    the model; without it the main directions are lined up, trying each way round. Returns
    the fit, the moved simulated positions, and each one's distance to the model."""
    index = ModelIndex.of(target)
    X0, F = sim.positions, sim.triangles
    if guide is not None:
        R, t = kabsch(guided_stitches(sim, guide), guide)
        X, _ = align(index, X0 @ R.T + t, F)
    else:
        X = best_turn(index, X0, F)
    fit, D = measure(index, X, F)
    return fit, X, D.d_vert


def guided_stitches(sim, guide):
    """The target supplies one point per live stitch, excluding covered layers."""
    graph = getattr(sim, "graph", None)
    if graph is not None and graph.turns and len(guide) == sum(map(len, sim.rounds)):
        return sim.positions[np.concatenate(sim.rounds)]
    return sim.positions[:len(guide)]


def best_turn(index: ModelIndex, X0: np.ndarray, F: np.ndarray, starts=None) -> np.ndarray:
    """Line up without knowing which way round: from each of ``starts`` ((R, t) pairs; default:
    the main directions onto each other, each way round), keep the closest."""
    if starts is None:
        cs, as_ = Surface(X0, F).principal_axes()
        at = index.axes
        A = np.array([at[0], at[1], np.cross(at[0], at[1])])
        starts = []
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            B = np.array([sx * as_[0], sy * as_[1], np.cross(sx * as_[0], sy * as_[1])])
            R = A.T @ B
            starts.append((R, index.centre - R @ cs))
    tried = [align(index, X0 @ R.T + t, F) for R, t in starts]
    return min(tried, key=lambda z: z[1])[0]
