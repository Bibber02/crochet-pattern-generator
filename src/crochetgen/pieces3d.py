"""Split a branching model (arms, legs, ears, a head on a body) into pieces that are each
crocheted in rounds, and say where each piece is sewn on.

How a crocheter would do it: every part that sticks out is made separately, starting with
the magic ring at its tip, and sewn on where it meets the rest. So:

1. Find the tips: points that stick out (local maxima of the average distance over the
   surface to everywhere else, kept only when they stand out by more than a couple of rounds).
2. From each tip, follow the distance lines down the part. A part ends where the surface turns
   outward sharply (an armpit or the base of an ear) or at its narrowest point (a neck), always
   before the lines split in two.
3. Cut the smallest such part off along that distance line, close both openings with a cap,
   and repeat on what is left until it can be crocheted as one piece.
4. A cut leaves a stump. A crocheter makes a smooth body and a leg that reaches it, so the stump
   is smoothed into the body (``smooth_stump``) and the part made that much longer (``reach``).
   This matters for the fit: rounds go all the way around, so a body can't have a stump on one side.

Each cut is remembered as a join: where on the remaining surface the part is sewn on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .geodesic3d import GeoTarget, seed_candidates, square_rounds
from .chart2d import Gauge
from .mesh3d import Surface, loop_length


@dataclass
class Join:
    """Part ``child`` is sewn on where it was cut off: along ``loop`` (points in model cm)."""

    child: int
    loop: np.ndarray
    parent: int = -1  # the piece it is sewn onto (set once all cuts are made)
    child_level: float = 0.0  # distance from the child's tip to the cut, cm
    neck: bool = False  # a head cut off at its neck: the neck and shoulders are the body's own shape


@dataclass
class Piece:
    surf: Surface
    tip: int | None  # vertex to start at (the tip of a part), None for the main piece
    cap: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # vertices of its sewing end
    label: str = ""
    uncapped: tuple | None = field(default=None, repr=False)  # (vertices, faces, end loop) before the cap
    way: np.ndarray | None = None  # the direction it goes on in, when its end is cut on a slant


@dataclass
class Split:
    pieces: list[Piece]
    joins: list[Join]
    notes: list[str] = field(default_factory=list)


# a part found by its shape is shaped into the piece it is on, not made separately, when it reaches
# fewer than this many rounds from its tip to where it meets the rest (measured along the surface)
# and is not thin either: no more than BUMP times its own radius (half its thickness). A half-ball
# reaches 1.6 to 2.7 times its radius by this measure (more the deeper it sits), a horn 4 or more
BUMP_ROUNDS = 4
BUMP = 3.0
SQUARE = 1.3  # a cut is made square to the part between its tip and this many times as far
NECK_STARTS = 28  # start points tried on a head for the straightest neck: most cross an ear or
# the face and say nothing, so a few would miss the top of the head
STUMP = 1.0  # how far around a cut the body is smoothed, as a multiple of the part's radius
NECK = 0.35  # the same for a head: less, as the shoulders are part of the body's shape


# ------------------------------------------------------------------ helpers

def _adjacency(surf: Surface) -> sp.csr_matrix:
    F = surf.F
    i = np.r_[F[:, 0], F[:, 1], F[:, 2]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    n = len(surf.V)
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    return ((A + A.T) > 0).tocsr()


def genus(surf: Surface) -> int:
    """Number of handles (0 for a ball-like surface, 1 for a ring)."""
    F = surf.F
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    n_e = len(np.unique(e, axis=0))
    chi = len(surf.V) - n_e + len(F)
    return int(round((2 - chi) / 2))


def average_distance(surf: Surface, n: int = 10) -> np.ndarray:
    """Average geodesic distance from each vertex to ``n`` points spread over the surface.
    Large on tips of parts that stick out, small in the middle of the main body."""
    from .optimize3d import fps_seeds

    srcs = fps_seeds(surf, n)
    return np.mean([surf.geodesic(s) for s in srcs], axis=0)


def tips(surf: Surface, prominence: float) -> list[int]:
    """Vertices where ``average_distance`` peaks by at least ``prominence`` (cm) above where
    its region meets a higher one (topological persistence of the peaks)."""
    f = average_distance(surf)
    A = _adjacency(surf)
    order = np.argsort(-f)
    parent = np.full(len(f), -1)
    peak = np.zeros(len(f), dtype=int)  # for each root: its highest vertex

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keep: dict[int, float] = {}
    for v in order:
        parent[v] = v
        peak[v] = v
        roots = {find(u) for u in A.indices[A.indptr[v]:A.indptr[v + 1]] if parent[u] >= 0}
        if not roots:
            continue
        roots = sorted(roots, key=lambda r: -f[peak[r]])
        top = roots[0]
        for r in roots[1:]:  # the lower peak dies here
            pers = f[peak[r]] - f[v]
            if pers >= prominence:
                keep[int(peak[r])] = pers
            parent[r] = top
        parent[v] = top
    keep[int(order[0])] = np.inf  # the highest peak never dies
    return sorted(keep, key=lambda v: -keep[v])


# ------------------------------------------------------------------ where a part ends

def part_end(t: GeoTarget, gauge: Gauge, need_split: bool = True) -> float | None:
    """Distance from the tip (``t.seed``) at which the part should be cut off, or None when
    there is no clear end. With ``need_split`` the rounds from the tip must split in two
    somewhere (the model branches), and the cut is always before that."""
    lv, L = t.fine, t.lengths
    if t.branches:
        i_end = int(np.argmax(t.n_loops > 1))
    elif need_split:
        return None
    else:
        i_end = len(lv)
    if i_end < 4:
        return None
    # how fast the round grows along the surface: 0 for a tube, 1 where the surface is flat
    # across the direction of travel (the rim of a cap, or the body around the base of an arm)
    w = max(1, int(round(gauge.stitch_h_cm / (lv[1] - lv[0]) / 2)))
    idx = np.arange(i_end)
    lo, hi = np.maximum(idx - w, 0), np.minimum(idx + w, i_end - 1)
    grow = (L[hi] - L[lo]) / np.maximum(lv[hi] - lv[lo], 1e-12) / (2 * np.pi)
    below = np.nonzero(grow < 0.5)[0]
    if len(below) == 0:
        return None
    i0 = int(below[0])  # past the rounded tip
    # the junction: where the growth rises again clearly above the lowest it reached on the part
    rise, m = None, np.inf
    for j in range(i0, i_end):
        m = min(m, grow[j])
        if grow[j] > max(0.35, m + 0.15):
            rise = j
            break
    margin = max(1, int(round(gauge.stitch_h_cm / (lv[1] - lv[0]))))
    if rise is not None:
        i1 = rise
    elif t.branches:
        i1 = i_end - margin
    else:
        return None  # no junction: the shape just ends
    i1 = min(i1, i_end - margin)
    if i1 <= i0:
        return None
    seg = slice(i0, i1 + 1)
    if (grow[seg] < -0.15).any():  # it narrows on the way: cut at the narrowest point (a neck)
        m = L[seg].min()
        i_cut = i0 + int(np.nonzero(L[seg] <= 1.05 * m)[0][-1])
    else:
        i_cut = i1
    return float(lv[i_cut])


def find_neck(surf: Surface, gauge: Gauge, *, narrow: float = 0.85, head: float = 0.6):
    """A head on a body. From one of the tips, the rounds grow to the widest part of the head,
    narrow (to less than ``narrow`` of that) at the neck, then grow again into a body that is
    clearly wider than the neck; the head is at least ``head`` times as wide as the body, so the
    top of a bowling pin is not taken for a head. Returns (GeoTarget from the tip, distance
    from the tip to the narrowest point of the neck) or None."""
    def neck_from(v: int):
        t = GeoTarget(surf, v, gauge)
        if t.branches:
            return None
        w = max(1, int(round(gauge.stitch_h_cm / (t.fine[1] - t.fine[0]))))
        L = np.convolve(np.r_[[t.lengths[0]] * w, t.lengths, [t.lengths[-1]] * w], np.ones(2 * w + 1) / (2 * w + 1),
                        mode="valid")
        n = len(L)
        peaks = [i for i in range(2 * w, n // 2) if L[i] >= L[max(0, i - 2 * w):i + 2 * w + 1].max()]
        if not peaks:
            return None
        i_head = peaks[0]  # the first widest point: the head
        after = np.nonzero(L[i_head:] > L[i_head])[0]
        if len(after) == 0:
            return None
        i_up = i_head + int(after[0])
        if i_up - i_head < 2:
            return None
        i_neck = i_head + int(np.argmin(L[i_head:i_up]))
        neck, widest_head, widest_body = L[i_neck], L[i_head], L[i_neck:].max()
        if neck > narrow * widest_head or widest_body < 1.15 * neck or widest_head < head * widest_body:
            return None
        lv = float(t.fine[i_neck])
        area = float(surf.face_areas[(t.phi[surf.F] < lv).all(axis=1)].sum())
        if area > 0.45 * surf.area or neck < 6 * gauge.stitch_w_cm or lv < 2 * gauge.stitch_h_cm:
            return None
        return t, lv, neck / widest_head, neck

    found = [z for z in map(neck_from, tips(surf, 0.2 * gauge.stitch_h_cm)[:8]) if z is not None]
    if not found:
        return None
    t, lv, _, around = min(found, key=lambda z: z[2])
    # the rounds started from a tip, which may be off to one side and so cut the neck at a slant:
    # of other start points on the head, the one with the shortest way around the neck is straight
    from .optimize3d import fps_seeds

    head_v = np.flatnonzero(t.phi < 0.8 * lv)
    for v in fps_seeds(surf, NECK_STARTS, first=[int(head_v[np.argmin(t.phi[head_v])])], among=head_v)[1:]:
        z = neck_from(v)
        if z is not None and z[3] < 0.995 * around:
            t, lv, _, around = z
    return t, lv


# ------------------------------------------------------------------ cutting

def _snap(phi: np.ndarray, level: float, surf: Surface, frac: float = 0.2) -> np.ndarray:
    """Put values very close to ``level`` exactly on it, so the cut makes no slivers."""
    out = phi.copy()
    out[np.abs(phi - level) < frac * surf.mean_edge()] = level
    return out


def cut_surface(surf: Surface, phi: np.ndarray, level: float) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray],
                                                                        tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Cut the surface along ``phi == level``. Returns, for the side below and the side above,
    (vertices, faces, the cut's vertex indices in order around the opening)."""
    V, F = surf.V, surf.F
    s = _snap(phi, level, surf) - level
    sign = np.sign(s).astype(int)  # -1 below, 0 on the cut, +1 above
    newV = [V]
    n = len(V)
    edge_pt: dict[tuple[int, int], int] = {}

    def mid(a: int, b: int) -> int:
        nonlocal n
        key = (a, b) if a < b else (b, a)
        if key not in edge_pt:
            t = s[a] / (s[a] - s[b])
            newV.append((V[a] + t * (V[b] - V[a]))[None])
            edge_pt[key] = n
            n += 1
        return edge_pt[key]

    lo, hi = [], []
    for f in F:
        sg = sign[f]
        if (sg <= 0).all() and (sg < 0).any():
            lo.append(f)
            continue
        if (sg >= 0).all() and (sg > 0).any():
            hi.append(f)
            continue
        if (sg == 0).all():  # flat on the cut: by the face's own values
            (lo if phi[f].mean() < level else hi).append(f)
            continue
        # mixed: rotate so the face reads (a, b, c) with a on its own side
        f = list(f)
        sg = list(sg)
        if 0 in sg:  # one vertex on the cut, the other two on opposite sides
            k = sg.index(0)
            a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            m = mid(b, c)
            (lo if sign[b] < 0 else hi).append([a, b, m])
            (lo if sign[c] < 0 else hi).append([a, m, c])
            continue
        k = next(i for i in range(3) if sg[i] != sg[(i + 1) % 3] and sg[i] != sg[(i + 2) % 3])
        a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
        mab, mca = mid(a, b), mid(c, a)
        side_a, side_bc = (lo, hi) if sign[a] < 0 else (hi, lo)
        side_a.append([a, mab, mca])
        side_bc.append([mab, b, c])
        side_bc.append([mab, c, mca])
    Vall = np.vstack(newV)
    out = []
    for faces in (lo, hi):
        Fs = np.asarray(faces, dtype=np.int64)
        used = np.unique(Fs)
        remap = np.full(len(Vall), -1)
        remap[used] = np.arange(len(used))
        Vs, Fs = Vall[used], remap[Fs]
        Vs, Fs = _largest_part(Vs, Fs)
        out.append((Vs, Fs, _boundary_loop(Fs)))
    return out[0], out[1]


def _largest_part(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.sparse.csgraph import connected_components

    n = len(V)
    i = np.r_[F[:, 0], F[:, 1]]
    j = np.r_[F[:, 1], F[:, 2]]
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    face_lab = lab[F[:, 0]]
    keep = np.bincount(face_lab).argmax()
    F = F[face_lab == keep]
    used = np.unique(F)
    remap = np.full(n, -1)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def _boundary_loop(F: np.ndarray) -> np.ndarray:
    """The longest loop of edges used by only one face, in the direction the faces run it."""
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.ravel()] == 1]
    nxt = {int(a): int(c) for a, c in b}
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, cur = [start], nxt[start]
        seen.add(start)
        while cur != start and cur in nxt and cur not in seen:
            loop.append(cur)
            seen.add(cur)
            cur = nxt[cur]
        loops.append(loop)
    return np.array(max(loops, key=len)) if loops else np.zeros(0, dtype=int)


def cap(V: np.ndarray, F: np.ndarray, loop: np.ndarray, detail: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close the opening along ``loop`` with a gently smoothed disc of rings. Returns the new
    vertices, faces, and the indices of the cap's vertices (opening included)."""
    P = V[loop]
    c = P.mean(axis=0)
    r = float(np.linalg.norm(P - c, axis=1).mean())
    k = max(2, int(np.ceil(r / max(detail, 1e-6))))
    m = len(loop)
    rings = [loop]
    newV = [V]
    n = len(V)
    for j in range(1, k):
        t = j / k
        ring = np.arange(n, n + m)
        newV.append((1 - t) * P + t * c)
        n += m
        rings.append(ring)
    newV.append(c[None])
    centre = n
    faces = [F]
    # the opening runs the way its faces run it, so the cap runs it backwards
    for j in range(k - 1):
        a, b = rings[j], rings[j + 1]
        a1, b1 = np.roll(a, -1), np.roll(b, -1)
        faces.append(np.column_stack([a1, a, b]))
        faces.append(np.column_stack([a1, b, b1]))
    last = rings[-1]
    faces.append(np.column_stack([np.roll(last, -1), last, np.full(m, centre)]))
    V2 = np.vstack(newV)
    F2 = np.vstack(faces).astype(np.int64)
    inner = np.arange(len(V), len(V2))
    # shape the inside of the cap as a thin plate (biharmonic) held by the opening and the ring of
    # surface just outside it, so it continues the surrounding surface smoothly instead of
    # lying flat across the hole
    return _thin_plate(V2, F2, inner), F2, np.r_[loop, inner]


def _thin_plate(V: np.ndarray, F: np.ndarray, free_v: np.ndarray) -> np.ndarray:
    """Move the points ``free_v`` so the surface there bends as little as it can, joining on
    smoothly to the rest, which stays where it is."""
    from scipy.sparse.linalg import spsolve

    n = len(V)
    A = sp.coo_matrix((np.ones(3 * len(F)), (F.T.ravel(), np.roll(F, -1, axis=1).T.ravel())), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    Lap = sp.diags(np.asarray(A.sum(axis=1)).ravel()) - A
    L2 = (Lap @ Lap).tocsr()
    free = np.zeros(n, dtype=bool)
    free[free_v] = True
    rhs = -(L2[free][:, ~free] @ V[~free])
    out = V.copy()
    try:
        x = np.column_stack([spsolve(L2[free][:, free].tocsc(), rhs[:, k]) for k in range(3)])
    except Exception:
        return out
    if np.isfinite(x).all():
        out[free] = x
    return out


def smooth_stump(V: np.ndarray, F: np.ndarray, cap_v: np.ndarray, loop: np.ndarray, reach_cm: float) -> np.ndarray:
    """Flatten what a cut-off part leaves behind: the cap and everything within ``reach_cm`` along
    the surface from the cut's edge continue the surface around them."""
    from scipy.sparse.csgraph import dijkstra

    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = len(V)
    w = np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-9)
    # every edge is in two faces: keep one length for it, not their sum
    i, j = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
    _, k = np.unique(i * n + j, return_index=True)
    A = sp.coo_matrix((w[k], (i[k], j[k])), shape=(n, n)).tocsr()
    d = dijkstra(A, directed=False, indices=loop, min_only=True, limit=reach_cm)
    free = np.isfinite(d)
    free[cap_v] = True
    if free.sum() > 0.4 * n:
        return V
    return _thin_plate(V, F, np.flatnonzero(free))


def reach(V: np.ndarray, F: np.ndarray, loop: np.ndarray, onto: tuple[np.ndarray, np.ndarray],
          detail: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Make a part longer at its cut end ``loop``, straight on up to the surface ``onto``. Returns
    the new vertices, faces and end, and how much longer it is."""
    from .compare3d import to_mesh

    P = V[loop]
    way = _outward(P, V)
    Q = P
    for _ in range(4):
        _, at, _ = to_mesh(Q, *onto, k=24)
        Q = Q + ((at - Q) @ way).mean() * way
    _, Q, _ = to_mesh(Q, *onto, k=24)
    for _ in range(3):  # the nearest points bunch up where the body is hollow: spread them evenly
        Q = 0.25 * np.roll(Q, 1, axis=0) + 0.5 * Q + 0.25 * np.roll(Q, -1, axis=0)
    gap = float(np.linalg.norm(Q - P, axis=1).mean())
    if gap < 0.25 * detail:
        return V, F, loop, 0.0
    k = max(1, int(round(gap / detail)))
    m, n = len(loop), len(V)
    rings = [loop] + [np.arange(n + j * m, n + (j + 1) * m) for j in range(k)]
    V = np.vstack([V] + [P + (j + 1) / k * (Q - P) for j in range(k)])
    faces = [F]
    for a, b in zip(rings[:-1], rings[1:]):
        a1, b1 = np.roll(a, -1), np.roll(b, -1)
        faces += [np.column_stack([a1, a, b]), np.column_stack([a1, b, b1])]
    return V, np.vstack(faces).astype(np.int64), rings[-1], gap


def end_gap(p: Piece, onto: tuple[np.ndarray, np.ndarray]) -> float:
    """How much longer (or shorter, below 0) a part has to be, straight on at its cut end, to touch
    the surface ``onto``, cm."""
    from .compare3d import to_mesh

    V, F, loop = p.uncapped
    P = V[loop]
    face = _outward(P, V)
    way = face if p.way is None else p.way
    by = 0.0
    for _ in range(4):
        _, at, _ = to_mesh(P + by * way, *onto, k=12)
        by = float(((at - P) @ face).mean()) / float(face @ way)
    return by


def _outward(P: np.ndarray, V: np.ndarray) -> np.ndarray:
    """The direction straight out of an opening with edge points ``P``."""
    c = P.mean(axis=0)
    way = np.cross(P - c, np.roll(P, -1, axis=0) - c).sum(axis=0)
    way /= max(np.linalg.norm(way), 1e-12)
    return -way if way @ (c - V.mean(axis=0)) < 0 else way


def way_out(p: Piece) -> np.ndarray | None:
    """The direction out of the open end of a part, or None when it has none."""
    if p.uncapped is None or p.surf.opening is None:
        return None
    if p.way is not None:
        return p.way
    V, _, loop = p.uncapped
    return _outward(V[loop], V)


def set_length(p: Piece, level: float, by: float) -> None:
    """Make a part that is left open ``by`` cm longer or shorter at its sewing end, which was
    ``level`` cm along the surface from its tip."""
    if p.uncapped is None or p.tip is None or (p.way is not None and by <= 0):
        return  # (a slanted end is not cut back: the lines of equal distance from the tip do not follow it)
    old = p.surf
    V, F = old.V, old.F
    if by > 0:
        V, F, loop = p.uncapped
        detail = old.mean_edge()
        k, m, n = max(1, int(round(by / detail))), len(loop), len(V)
        way = _outward(V[loop], V) if p.way is None else p.way
        rings = [loop] + [np.arange(n + j * m, n + (j + 1) * m) for j in range(k)]
        faces = [F]
        for a, b in zip(rings[:-1], rings[1:]):
            a1, b1 = np.roll(a, -1), np.roll(b, -1)
            faces += [np.column_stack([a1, a, b]), np.column_stack([a1, b, b1])]
        V = np.vstack([V] + [V[loop] + (j + 1) / k * by * way for j in range(k)])
        V, F, p.cap = cap(V, np.vstack(faces).astype(np.int64), rings[-1], detail)
    p.surf = Surface(V, F, warnings=old.warnings, paint=old.paint)
    phi = p.surf.geodesic(p.tip)
    p.surf.opening = level + by
    p.surf.hidden = np.zeros(len(p.surf.F), dtype=bool)
    if p.way is None:
        p.surf.hidden = (phi[p.surf.F] >= p.surf.opening - 1e-9).all(axis=1)
    closing = np.zeros(len(p.surf.V), dtype=bool)
    closing[p.cap] = True
    p.surf.hidden |= closing[p.surf.F].all(axis=1)
    if old.covered is not None:  # the faces from before come first
        p.surf.covered = np.zeros(len(p.surf.F), dtype=bool)
        n = min(len(old.F), len(p.surf.F)) if by <= 0 else len(p.uncapped[1])
        p.surf.covered[:n] = old.covered[:n]


# ------------------------------------------------------------------ the whole split

def needs_split(surf: Surface, gauge: Gauge, extra: list[int] = ()) -> bool:
    """True when the rounds split in two from every start point tried."""
    for s in list(seed_candidates(surf, 4 * gauge.stitch_h_cm)) + list(extra):
        if not GeoTarget(surf, s, gauge).branches:
            return False
    return True


def split_model(surf: Surface, gauge: Gauge, *, log=None, max_rounds: int = 3, limbs=()) -> Split:
    """Cut off every part that sticks out and makes the rounds split (arms, legs, ears, a head),
    smallest first, until the rest is one piece.

    ``limbs``: parts already found another way (``prepare3d.limb_parts``), as (tip point,
    distance from the tip to where it meets the rest, whether to mention it when it is too small
    to make, and optionally its radius: a part only a few rounds high and not thin is left on as
    a bump): these are cut off first, each where it meets the rest, even when the rounds would not split there (legs close together, a tail
    along the body)."""
    say = log or (lambda *_: None)
    if genus(surf) > 0:
        raise ValueError("the model has a hole through it (like a ring or a handle): amigurumi pieces are "
                         "ball-like. Fill the hole in a 3D tool, or make the ring part separately.")
    detail = surf.mean_edge()
    pieces: list[Piece] = []
    joins: list[Join] = []
    notes: list[str] = []
    rest = surf
    small: list[np.ndarray] = []
    h, w = gauge.stitch_h_cm, gauge.stitch_w_cm

    def big_enough(t: GeoTarget, lv: float, slack: float = 1.0) -> bool:
        return lv >= 2 * h * slack ** 2 and float(np.interp(lv, t.fine, t.lengths)) >= 6 * w * slack

    def cut(t: GeoTarget, lv: float, tip_pt: np.ndarray, smooth: float = STUMP, square: bool = False,
            neck: bool = False) -> None:
        """The part is sewn onto a smooth body, rather than onto the stump it leaves: ``smooth``, how
        far around the cut the body is smoothed, as a multiple of the part's radius."""
        nonlocal rest
        # ``square``: square to the part, not along a distance line from its tip, which crosses a
        # bent leg at a slant: the part's last rounds would have to tilt to follow it. Only for a
        # part found where it meets the rest (``limbs``): a neck, or where the rounds split, is
        # found as a distance line, and the other field's line at that level lies elsewhere.
        field = square_rounds(rest, [t.seed], t.phi, SQUARE * lv) if square else t.phi
        (Vp, Fp, lp), (Vr, Fr, lr) = cut_surface(rest, field, lv)
        Vr, Fr, cap_r = cap(Vr, Fr, lr, detail)
        loop_pts = Vr[lr].copy()
        Vr = smooth_stump(Vr, Fr, cap_r, lr, smooth * loop_length(loop_pts) / (2 * np.pi))
        Vp, Fp, lp, longer = reach(Vp, Fp, lp, (Vr, Fr), detail)
        lv += longer
        loop_pts = Vp[lp].copy()
        before = (Vp, Fp, lp)
        Vp, Fp, cap_p = cap(Vp, Fp, lp, detail)
        tip_new = int(np.argmin(np.linalg.norm(Vp - tip_pt, axis=1)))
        pieces.append(Piece(Surface(Vp, Fp, paint=surf.paint), tip_new, cap=cap_p, uncapped=before))
        joins.append(Join(child=len(pieces) - 1, loop=loop_pts, child_level=lv, neck=neck))
        say(f"cut off a part {lv:.1f} cm long, {loop_length(loop_pts):.1f} cm around where it joins")
        rest = Surface(Vr, Fr, paint=surf.paint)

    for tip_pt, lv, sure, *radius in limbs:  # smallest first
        radius = radius[0] if radius else 0.0
        v = int(np.argmin(np.linalg.norm(rest.V - tip_pt, axis=1)))
        t = GeoTarget(rest, v, gauge)
        if t.branches and t.fine[int(np.argmax(t.n_loops > 1))] < lv:
            continue  # it splits before it meets the body (two parts grown together): see below
        # (prepare3d made thin parts about 6 stitches around already: allow for measuring)
        if not big_enough(t, lv, slack=0.85):
            if sure:
                small.append(rest.V[v].copy())
            continue
        if lv < BUMP_ROUNDS * h and lv < BUMP * radius:
            # a few rounds high and not thin (a nose, a muzzle): crocheted into the piece it is on,
            # by its shaping, unless the rounds have to split round it (see below)
            say(f"kept a bump {lv:.1f} cm high on the piece it is on (radius {radius:.1f} cm)")
            continue
        cut(t, lv, rest.V[v].copy(), square=True)
    if len(pieces) >= 2:  # an animal or a doll: its head is made on its own too, cut at the neck
        neck = find_neck(rest, gauge, narrow=0.93)  # with legs or ears it is one: a shallow neck will do
        if neck is not None:
            t, lv = neck
            cut(t, lv, rest.V[t.seed].copy(), smooth=NECK, neck=True)  # the shoulders stay

    for _ in range(max_rounds):
        if not needs_split(rest, gauge):
            break  # it can be made in one piece: what is left are corners and bumps, not parts
        # the parts, judged on the model as it is now: every one whose rounds split further on
        parts = []
        for v in tips(rest, 0.2 * h)[:24]:
            t = GeoTarget(rest, v, gauge)
            lv = part_end(t, gauge)
            if lv is None:
                continue
            if not big_enough(t, lv):
                small.append(rest.V[v].copy())
                continue
            area = float(rest.face_areas[(t.phi[rest.F] < lv).all(axis=1)].sum())
            parts.append((area, rest.V[v].copy()))
        if not parts:
            break
        parts.sort(key=lambda z: z[0])
        cut_any = False
        for _, tip_pt in parts:  # smallest first, so an ear comes off before the head it sits on
            d = np.linalg.norm(rest.V - tip_pt, axis=1)
            v = int(np.argmin(d))
            if d[v] > 2 * detail:
                continue  # it went with an earlier part
            t = GeoTarget(rest, v, gauge)
            lv = part_end(t, gauge, need_split=False)
            if lv is None or not big_enough(t, lv):
                continue
            cut(t, lv, tip_pt)
            cut_any = True
        if not cut_any:
            break
    if needs_split(rest, gauge):
        raise ValueError(
            "this model branches (for example arms, legs or ears), but not every part could be cut off "
            "cleanly: some may be too small to crochet separately at this size and gauge (make the model "
            "bigger with --height-cm), or too short to tell apart from the body. Split the model into "
            "separate parts in a 3D tool and give each one on its own.")
    for p in small:
        if min((np.linalg.norm(q.surf.V - p, axis=1).min() for q in pieces), default=np.inf) > 2 * detail:
            notes.append("a small part (near " + ", ".join(f"{x:.1f}" for x in p) + " cm) is too small to "
                         "crochet as its own piece at this size: it stays a bump on the piece it is on. "
                         "Embroider it, or make it from felt.")
    pieces.append(Piece(rest, None))
    # which piece each part is sewn onto: the one whose surface passes closest to its cut
    from .mesh3d import surface_distance

    for j in joins:
        best_d, best_p = np.inf, -1
        for i, p in enumerate(pieces):
            if i == j.child:
                continue
            dd = float(surface_distance(j.loop, p.surf).mean())
            if dd < best_d:
                best_d, best_p = dd, i
        j.parent = best_p
    _label(pieces, joins)
    return Split(pieces, joins, notes)


def mirror_pairs(split: Split, axis: int, plane: float, gauge: Gauge, *, log=None) -> int:
    """On a symmetric model, make each part on one side the exact mirror image of its partner on the
    other (across ``axis`` = ``plane``, cm), so a left and a right arm come out the same. The
    parts are cut one after another and each cut changes what is left, so even on an exactly
    symmetric model two partners can end up cut a little differently. Of each pair, the one with
    the shorter seam (the cleaner cut) is kept and mirrored for the other. Returns how many parts
    were replaced."""
    say = log or (lambda *_: None)
    join_of = {j.child: j for j in split.joins}
    has_parts = {j.parent for j in split.joins}
    leaves = [i for i, p in enumerate(split.pieces) if p.tip is not None and i in join_of and i not in has_parts]

    def flip(P: np.ndarray) -> np.ndarray:
        Q = np.array(P, float, copy=True)
        Q[..., axis] = 2 * plane - Q[..., axis]
        return Q

    done: set[int] = set()
    n = 0
    for i in leaves:
        if i in done:
            continue
        ji = join_of[i]
        ci = ji.loop.mean(axis=0)
        if abs(ci[axis] - plane) < 2 * gauge.stitch_w_cm:
            continue  # on the middle: its own mirror image
        best, best_d = None, np.inf
        for k in leaves:
            if k == i or k in done or join_of[k].parent != ji.parent:
                continue
            d = float(np.linalg.norm(flip(join_of[k].loop.mean(axis=0)) - ci))
            if d < best_d:
                best, best_d = k, d
        radius = float(np.linalg.norm(ji.loop - ci, axis=1).mean())
        if best is None or best_d > max(2 * gauge.stitch_w_cm, 0.5 * radius):
            continue
        a, b = split.pieces[i], split.pieces[best]
        if not 0.6 <= a.surf.area / max(b.surf.area, 1e-9) <= 1.65:
            continue
        keep, other = (i, best) if loop_length(ji.loop) <= loop_length(join_of[best].loop) else (best, i)
        src, jk = split.pieces[keep], join_of[keep]
        surf = src.surf
        V = flip(surf.V)
        F = surf.F[:, ::-1].copy()
        new = Surface(V, F, list(surf.warnings), paint=surf.paint)
        new.opening, new.hidden, new.covered = surf.opening, surf.hidden, surf.covered
        uncapped = None
        if src.uncapped is not None:
            uV, uF, ul = src.uncapped
            uncapped = (flip(uV), uF[:, ::-1].copy(), ul[::-1].copy())
        way = None if src.way is None else np.where(np.arange(3) == axis, -src.way, src.way)
        split.pieces[other] = Piece(new, src.tip, cap=src.cap.copy(), label=split.pieces[other].label,
                                    uncapped=uncapped, way=way)
        jo = join_of[other]
        jo.loop, jo.child_level = flip(jk.loop)[::-1].copy(), jk.child_level
        done.update((keep, other))
        n += 1
    if n:
        say(f"made {n} part(s) the mirror image of {'its' if n == 1 else 'their'} partner on the other side")
    return n


def _label(pieces: list[Piece], joins: list[Join]) -> None:
    """Name pieces as a crocheter would: the largest is the body; a part reaching down to the
    floor is a leg (with two legs, one at the side is an arm), one at the back a tail, a small one on top an ear, a large one on top (or one
    that has ears of its own) the head; with where it sits (the model's axes: z up, x to the right, y to the back)."""
    areas = [p.surf.area for p in pieces]
    main = int(np.argmax(areas))
    V0 = pieces[main].surf.V
    c0 = 0.5 * (V0.min(axis=0) + V0.max(axis=0))
    half = np.maximum(0.5 * np.ptp(V0, axis=0), 1e-9)
    allV = np.vstack([p.surf.V for p in pieces])
    z_lo, height = float(allV[:, 2].min()), float(np.ptp(allV[:, 2])) or 1.0
    pieces[main].label = "body"
    info = {}
    for i, p in enumerate(pieces):
        if i == main:
            continue
        j = next((j for j in joins if j.child == i), None)
        where = j.loop.mean(axis=0) if j is not None else p.surf.V.mean(axis=0)
        tip = p.surf.V[p.tip] if p.tip is not None else p.surf.V.mean(axis=0)
        info[i] = (where, (where - c0) / half, tip)
    legs = [i for i, (w, d, tip) in info.items()
            if (tip[2] - z_lo) / height < 0.15 and tip[2] < w[2] and not _is_tail(w, d, tip)]
    leg_y = float(np.mean([info[i][0][1] for i in legs])) if legs else c0[1]
    leg_x = float(np.mean([info[i][0][0] for i in legs])) if legs else c0[0]
    for i, (where, d, tip) in info.items():
        p = pieces[i]
        sides = []
        if i in legs:
            kind = "leg"
            if len(legs) > 2:
                sides.append("back" if where[1] > leg_y else "front")
            if len(legs) > 1:
                sides.append("right" if where[0] > leg_x else "left")
        elif _is_tail(where, d, tip):
            kind = "tail"
        elif d[2] > 0.3 and (p.surf.area > 0.25 * areas[main] or any(j.parent == i for j in joins)):
            kind = "head"
        elif d[2] > 0.3 and p.surf.area < 0.1 * areas[main]:
            kind = "ear"
            if abs(d[0]) > 0.15:
                sides.append("right" if d[0] > 0 else "left")
        elif 1 <= len(legs) <= 2 and abs(d[0]) > 0.5 and d[2] > -0.3:
            kind = "arm"
            sides.append("right" if d[0] > 0 else "left")
        else:
            kind = "part"
            if abs(d[2]) > 0.5:
                sides.append("top" if d[2] > 0 else "bottom")
            if abs(d[0]) > 0.5:
                sides.append("right" if d[0] > 0 else "left")
            if abs(d[1]) > 0.6 and len(sides) < 2:
                sides.append("back" if d[1] > 0 else "front")
            sides = sides or ["side"]
        p.label = kind + (f" ({', '.join(sides)})" if sides else "")


def _is_tail(where, d, tip) -> bool:
    """Joined at the back end of the body, reaching further back."""
    return d[1] > 0.55 and tip[1] > where[1] and d[2] > -0.6
