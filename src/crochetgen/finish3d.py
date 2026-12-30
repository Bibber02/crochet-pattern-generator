"""The finished toy: every simulated piece put where it is sewn on, to look at and to measure.

Each piece is made and compared with its own part of the model. That says nothing about the
whole: the body may come out a little rounder than the model, and then the legs sit further
apart. So this does what the crocheter does:

1. The main piece stays where it fits the model best.
2. A part is made as many times as it is needed, and the copies are the same: a left leg is not
   a mirrored right leg. Each copy is turned to lie as well as it can where it belongs.
3. Each part is moved along with the stitches of the piece it is sewn onto (the sewing
   instructions name those), until its open edge lies on that piece, and the edge is pulled
   onto it all round, as sewing does. The stitches next to the edge give a little.

The result is compared with the whole model, leaving out what ends up inside the toy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .compare3d import ModelIndex, best_turn, rule, spread_points, to_mesh
from .mesh3d import Surface

PLAIN = (232, 190, 150)  # when there are no yarn colours


@dataclass
class Placed:
    """One crocheted piece in its place on the toy."""

    index: int  # which of the model's pieces
    letter: str
    label: str
    V: np.ndarray
    F: np.ndarray
    yarn: np.ndarray  # each vertex's yarn colour (0..255)
    apart: np.ndarray = field(default_factory=lambda: np.zeros(3))  # where it moves when pulled apart, cm
    moved: np.ndarray = field(default_factory=lambda: np.zeros(3))  # from its place on the model to where it touches
    seat: np.ndarray | None = None  # where its open edge is sewn on
    sim: object = field(default=None, repr=False)  # its simulation, which knows the stitches

    @property
    def stitches(self):
        return None if self.sim is None else self.sim.stitches()


@dataclass
class Finished:
    model: tuple[np.ndarray, np.ndarray]
    pieces: list[Placed]
    size: float  # the model's longest side, cm
    mean_cm: float  # distance between the finished toy and the model
    most_cm: float  # nine tenths of the surface is closer than this
    painted: bool = False

    def describe(self) -> str:
        what = "The finished toy" if len(self.pieces) == 1 else "All the pieces sewn together"
        return (f"{what} (simulated, stuffed): on average {10 * self.mean_cm:.1f} mm from the model "
                f"({100 * self.mean_cm / self.size:.1f}% of its length); nine tenths of it is within "
                f"{10 * self.most_cm:.1f} mm.")

    def colours(self, by_piece: bool = False) -> list[np.ndarray]:
        """Each piece's colour at every point: the yarn's, or one per piece."""
        from .render3d import PIECE_COLORS

        letters = sorted({p.letter for p in self.pieces})
        return [np.tile(np.array(PIECE_COLORS[letters.index(p.letter) % len(PIECE_COLORS)], float), (len(p.V), 1))
                if by_piece else p.yarn for p in self.pieces]

    def meshes(self, apart: float = 0.0, by_piece: bool = False, smooth: int = 1) -> list[tuple]:
        """[(vertices, faces, colour of each face)] to draw. ``apart``: 0 sewn together, 1 pulled
        apart; ``by_piece``: each piece in its own colour instead of the yarn's."""
        out = []
        for p, rgb in zip(self.pieces, self.colours(by_piece)):
            V, F, C = rounder(p.V, p.F, rgb, smooth)
            out.append((V + apart * p.apart, F, C))
        return out


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        np.add.at(out, F[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def rounder(V: np.ndarray, F: np.ndarray, rgb: np.ndarray, times: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same shape drawn rounder: each triangle in four, the new points lifted off the flat
    sides the way the surface curves (the middle of a curved PN triangle's edge, Vlachos et al.
    2001). The stitches themselves stay where they are. Returns a colour per face."""
    V, F, rgb = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(rgb, float)
    face_rgb = None
    for _ in range(times):
        n = vertex_normals(V, F)
        e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        ends, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.ravel().reshape(3, -1)
        a, b = ends[:, 0], ends[:, 1]
        d = V[b] - V[a]
        lift = (np.einsum("ij,ij->i", d, n[b])[:, None] * n[b] - np.einsum("ij,ij->i", d, n[a])[:, None] * n[a]) / 8
        mid = 0.5 * (V[a] + V[b]) + lift
        ab, bc, ca = inv + len(V)
        i, j, k = F.T
        corner = rgb[F] if face_rgb is None else np.repeat(face_rgb[:, None], 3, axis=1)
        face_rgb = np.vstack([corner[:, 0], corner[:, 1], corner[:, 2], corner.mean(axis=1)])
        F = np.vstack([np.c_[i, ab, ca], np.c_[ab, j, bc], np.c_[ca, bc, k], np.c_[ab, bc, ca]])
        V = np.vstack([V, mid])
    return V, F, rgb[F].mean(axis=1) if face_rgb is None else face_rgb


def inside(P: np.ndarray, V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Which points are inside a mesh, by how much of the view around them it fills (the
    generalized winding number, Jacobson et al. 2013): works for a piece with an open end too."""
    out = np.zeros(len(P), dtype=bool)
    lo, hi = V[F].min(axis=(0, 1)), V[F].max(axis=(0, 1))
    near = np.flatnonzero(((P > lo) & (P < hi)).all(axis=1))
    for part in np.array_split(near, max(1, len(near) * len(F) // 2_000_000 + 1)):
        a, b, c = (V[F[:, k]][None] - P[part][:, None] for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        num = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ijk,ijk->ij", a, b) * lc + np.einsum("ijk,ijk->ij", b, c) * la \
            + np.einsum("ijk,ijk->ij", c, a) * lb
        out[part] = np.abs(np.arctan2(num, den).sum(axis=1)) > np.pi  # more than half of the full 2 pi
    return out


def _turn_onto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest turn that brings direction ``a`` onto ``b``."""
    a, b = a / max(np.linalg.norm(a), 1e-12), b / max(np.linalg.norm(b), 1e-12)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        side = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        side /= np.linalg.norm(side)
        return 2 * np.outer(side, side) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _about(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / max(np.linalg.norm(axis), 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def place_copy(X: np.ndarray, F: np.ndarray, start: int, edge: np.ndarray, surf: Surface, tip: np.ndarray,
               seam: np.ndarray, turns: int = 12) -> np.ndarray:
    """A second copy of a piece (``X``, from point ``start`` to its last round ``edge``), turned to
    fit another part of the model: start at ``tip``, edge at ``seam``."""
    end = X[edge].mean(axis=0)
    axis = seam - tip
    R0 = _turn_onto(end - X[start], axis)
    starts = []
    for k in range(turns):
        R = _about(axis, 2 * np.pi * k / turns) @ R0
        starts.append((R, 0.5 * (tip + seam) - R @ (0.5 * (X[start] + end))))
    return best_turn(ModelIndex.of(surf), X, F, starts)


def seam_shift(rim: np.ndarray, onto: tuple[np.ndarray, np.ndarray], tree: cKDTree) -> np.ndarray:
    """Translation along the parent's normals that seats this open edge.
    Used both during pattern selection and when assembling the winner."""
    V, F = onto
    moved = np.zeros(3)
    for _ in range(6):
        X = rim + moved
        _, q, f = to_mesh(X, V, F, tree=tree)
        n = np.cross(V[F[f, 1]] - V[F[f, 0]], V[F[f, 2]] - V[F[f, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        way = n.mean(axis=0)
        way /= max(np.linalg.norm(way), 1e-12)  # straight onto the surface
        step = float(np.einsum("ij,ij->i", q - X, n).mean() / max(float((n @ way).mean()), 0.3)) * way
        moved += step
        if np.linalg.norm(step) < 1e-4:
            break
    return moved


def sew_on(X: np.ndarray, rounds: list[np.ndarray], onto: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Seat the rim, then pull each edge stitch onto the parent. The two
    rounds before it follow partly. Return positions and translation."""
    edge = rounds[-1]
    V, F = onto
    tree = cKDTree(V[F].mean(axis=1))
    moved = seam_shift(X[edge], onto, tree)
    X = X + moved
    _, q, _ = to_mesh(X[edge], V, F, tree=tree)
    pull = q - X[edge]
    before = X.copy()
    X[edge] = q
    for give, idx in zip((0.5, 0.2), rounds[-2::-1]):
        near = np.linalg.norm(before[idx][:, None] - before[edge][None], axis=2).argmin(axis=1)
        X[idx] += give * pull[near]
    return X, moved


def reseat(X: np.ndarray, edge: np.ndarray, up: "Placed", up_model: np.ndarray,
           point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move a part so the middle of its open edge (``edge``: its last round) comes to ``point``, a
    place on the piece it is sewn onto given in that piece's own frame (``up_model``: its simulated
    points lined up with the model), and turn it with the surface there, so it keeps its angle to
    it. Returns the moved points and the shift of the edge's middle."""
    k = int(np.argmin(np.linalg.norm(up_model - np.asarray(point, float), axis=1)))
    target = up.V[k]
    c = X[edge].mean(axis=0)
    n_up = vertex_normals(up.V, up.F)
    tree = cKDTree(up.V)
    n_old = n_up[tree.query(c)[1]]
    n_new = n_up[k]
    R = _turn_onto(n_old, n_new)
    return (X - c) @ R.T + target, target - c


def yarn_colours(sim, rgb_rounds) -> np.ndarray:
    """Each vertex's yarn colour, from the colours of the stitches in each round."""
    out = np.tile(np.array(PLAIN, float), (len(sim.positions), 1))
    if rgb_rounds is None:
        return out
    done = np.zeros(len(out), dtype=bool)
    for idx, rgb in zip(sim.rounds, rgb_rounds):
        n = min(len(idx), len(rgb))
        out[np.asarray(idx[:n])] = np.asarray(rgb[:n], float)
        done[np.asarray(idx[:n])] = True
    out[sim.bottom] = out[np.asarray(sim.rounds[0])].mean(axis=0)
    if sim.top is not None:
        out[sim.top] = out[np.asarray(sim.rounds[-1])].mean(axis=0)
    return out


def _accuracy(model: Surface, pieces: list[Placed]) -> tuple[float, float]:
    """(mean, ninetieth percentile) of the distance between the toy and the model, both ways,
    over the surface that can be seen."""
    out_d, out_w = [], []
    for k, p in enumerate(pieces):
        mid, wm, wv = rule(p.V, p.F)
        S, w = np.vstack([mid, p.V]), np.r_[wm, wv]
        area = 0.5 * np.linalg.norm(np.cross(p.V[p.F[:, 1]] - p.V[p.F[:, 0]], p.V[p.F[:, 2]] - p.V[p.F[:, 0]]), axis=1)
        seen = w > 0
        for j, q in enumerate(pieces):
            if j != k:
                seen[seen] &= ~inside(S[seen], q.V, q.F)
        d, _ = ModelIndex.of(model).nearest(S[seen])
        out_d.append(d)
        out_w.append(w[seen] * area.sum())
    d, w = np.concatenate(out_d), np.concatenate(out_w)
    P, _ = spread_points(model, 4000)
    back = np.min([to_mesh(P, p.V, p.F)[0] for p in pieces], axis=0)
    mean = 0.5 * (float(d @ w / w.sum()) + float(back.mean()))
    both, weight = np.r_[d, back], np.r_[w / w.sum(), np.full(len(back), 1 / len(back))]
    o = np.argsort(both)
    c = np.cumsum(weight[o])
    return mean, float(both[o][min(np.searchsorted(c, 0.9 * c[-1]), len(o) - 1)])


def finish_one(model: Surface, geo, rgb_rounds=None, label: str = "") -> Finished:
    """A toy made in one piece."""
    piece = Placed(0, "A", label, geo.aligned, geo.sim.triangles, yarn_colours(geo.sim, rgb_rounds), sim=geo.sim)
    mean, most = _accuracy(model, [piece])
    return Finished((model.V, model.F), [piece], float(model.extents()[0]), mean, most, rgb_rounds is not None)


def sew_together(split, results, painted=None, at: dict | None = None,
                 placed: dict[int, Placed] | None = None) -> list[Placed]:
    """Every piece of ``results`` (``assembly3d.PieceResult``), as many times as it is made, in its
    place: lined up with its own part of the model, then moved until it touches what it is sewn onto.
    ``at``: piece (index into the split) -> a point on its parent piece, in the parent's own place
    on the model, where the middle of its open edge should be sewn instead (see ``reseat``).
    ``placed``: the pieces already in their place, kept as they are and added to. With it, ``results``
    may still miss pieces; those are left out (the toy so far, while it is being made)."""
    unfinished = placed is not None
    of = {i: r for r in results for i in r.members}
    join_of = {j.child: j for j in split.joins}
    size = max(float(np.ptp(np.vstack([p.surf.V for p in split.pieces]), axis=0).max()), 1e-9)
    placed = {} if placed is None else placed
    rounds = {r.letter: [np.asarray(x) for x in r.geo.sim.rounds] for r in results}

    def place(i: int, waiting: tuple = ()) -> Placed:
        if i in placed:
            return placed[i]
        r = of[i]
        geo, p = r.geo, split.pieces[i]
        rs, F = rounds[r.letter], geo.sim.triangles
        X = geo.aligned
        j = join_of.get(i)
        if i != r.members[0] and j is not None:
            X = place_copy(X, F, geo.sim.bottom, rs[-1], p.surf, p.surf.V[p.tip], j.loop.mean(axis=0))
        apart, moved, seat = np.zeros(3), np.zeros(3), None
        if j is not None and j.parent in of and j.parent not in waiting:
            up = place(j.parent, waiting + (i,))
            X, moved = X + up.moved, up.moved  # what it is sewn onto may have moved itself
            if at is not None and i in at:
                X, shift = reseat(X, rs[-1], up, of[j.parent].geo.aligned, at[i])
                moved = moved + shift
            if p.surf.opening is not None:
                X, more = sew_on(X, rs, (up.V, up.F))
                moved = moved + more
            seat = X[rs[-1]]
            out = X[np.unique(F)].mean(axis=0) - seat.mean(axis=0)
            apart = up.apart + 0.3 * size * out / max(np.linalg.norm(out), 1e-9)
        rgb = None
        if painted is not None:
            rgb = [painted.palette.rgb[lab] for lab in painted.labels[results.index(r)]]
        placed[i] = Placed(i, r.letter, p.label, X, F, yarn_colours(geo.sim, rgb), apart, moved, seat, geo.sim)
        return placed[i]

    return [place(i) for i in range(len(split.pieces)) if i in of or not unfinished]


def put_together(model: Surface, split, results, painted=None, at: dict | None = None) -> Finished:
    """The finished toy. ``model``: the whole model, ``split``: the pieces it was cut into.
    ``at``: where some parts are sewn on instead, see ``sew_together``."""
    pieces = sew_together(split, results, painted, at)
    mean, most = _accuracy(model, pieces)
    return Finished((model.V, model.F), pieces, float(model.extents()[0]), mean, most, painted is not None)
