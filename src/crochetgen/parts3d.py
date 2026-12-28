"""Cut a model into the shapes a crocheter would make: whole, smooth, and sewn on.

A body with arms and legs is not a body with holes in it. A crocheter makes a whole egg, makes four
tubes, and sews the tubes onto the egg. Cutting the model's surface apart gives something else: the
body keeps a crater with a ragged rim where each limb was, each limb takes a skirt of the body with
it, and a pattern made to match those comes out lumpy however well it matches. So nothing here is
used as it was cut:

1. **The body, whole** (``trunk``). In the model drawn as small cubes (``prepare3d.Grid``), each part
   that sticks out is taken away down to the body's own rounding, and the surface over the place is
   laid again so that it carries on from the surface around it (``fair``).
2. **The limbs, straight ended** (``limb_piece``). Each limb is followed from its tip to where it first
   touches the whole body, cut there straight across, and carried straight on until its middle meets
   the body: a tube with an open end, ready to be sewn on.
3. **The head** is cut off the trunk at the neck, and both sides are closed smoothly.

A part too small to crochet is left out, with a note. Only a lone, low bump, such as a nose, stays on
the piece; a pair, such as ears, is always made: rounds go all the way around a piece, so bumps on its
sides cannot be crocheted, only imitated by lumps.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import trial
from .chart2d import Gauge
from .mesh3d import Surface, loop_length, resample_loop
from .pieces3d import (BUMP, BUMP_ROUNDS, Join, Piece, Split, _boundary_loop, _label, cap, cut_surface, find_neck, genus,
                       needs_split)

LEAST_AROUND = 5.0  # stitches: a part thinner than this where it is sewn on is left out
LEAST_LONG = 1.2  # stitch heights: and one that sticks out less than this
DEEP = 1.3  # of a limb's radius: this deep in the body, its middle line no longer shows outside
BIG = 0.8  # of the body's thickness: the ball for finding a limb that has grown together with it
WIDE = 1.35  # of its radius: the part of the body it disturbs
TOUCH = 0.3  # of a limb's radius: this close to the body it has arrived there
SLANT = 0.87 if trial.SLANT else 0.0  # radians: a limb that meets the body at an angle ends that much on a slant at most (0: straight)


# ------------------------------------------------------------------ smooth surfaces

def _edges(F: np.ndarray, n: int) -> sp.csr_matrix:
    i = np.r_[F[:, 0], F[:, 1], F[:, 2]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    return ((A + A.T) > 0).astype(float).tocsr()


def _umbrella(F: np.ndarray, n: int) -> sp.csr_matrix:
    A = _edges(F, n)
    return sp.diags(1 / np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1)) @ A - sp.identity(n)


def fair(V: np.ndarray, F: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Lay the surface over the vertices ``free`` (a mask) again: as evenly curved as it can be, going on
    from the surface around it with the same slope and curvature (the third power of the Laplacian:
    a hole in an egg closes to an egg, where a thin plate would close it flatter)."""
    from scipy.sparse.linalg import splu

    if not free.any() or free.all():
        return V
    L = _umbrella(F, len(V)).tocsr()
    A = (L @ L @ L).tocsr()[free]
    rhs = -(A[:, ~free] @ V[~free])
    M = A[:, free].tocsc()
    out = V.copy()
    try:
        x = splu(M).solve(rhs)
    except RuntimeError:
        return V
    if np.isfinite(x).all():
        out[free] = x
    return out


def smooth(V: np.ndarray, F: np.ndarray, times: int, keep: np.ndarray | None = None) -> np.ndarray:
    """Take out ripples without shrinking (Taubin 1995)."""
    L = _umbrella(F, len(V))
    for _ in range(times):
        for k in (0.5, -0.52):
            step = k * (L @ V)
            if keep is not None:
                step[keep] = 0
            V = V + step
    return V


# ------------------------------------------------------------------ the parts that stick out

@dataclass
class Limb:
    tip: np.ndarray  # its far end, cm
    cubes: np.ndarray  # where it is in the grid
    level: float  # how far it sticks out, along its surface
    ball: float  # the radius of the ball that does not fit in it (cm)
    radius: float  # half its thickness
    core: np.ndarray  # what that ball leaves of the model
    middle: np.ndarray  # of it, cm
    phi: np.ndarray | None = None  # distance from the tip along the surface
    loops: dict = field(default_factory=dict)
    way: np.ndarray | None = None  # the way it goes on, grown together with the body
    ridge: float = 0.0  # and how far


@dataclass
class Axis:
    """Where a limb arrives at the body."""
    end: np.ndarray  # the middle of the last round that is clear of the body
    way: np.ndarray  # the way the limb goes there
    radius: float
    level: float  # distance from the tip, along the surface
    long: float  # and through its middle
    ridge: float = 0.0  # how far it goes on, grown together with the body


def find_limbs(surf: Surface, grid, gauge: Gauge) -> list[Limb]:
    """The parts that are thin next to the body (legs, a tail), and those that are small next to what
    they are on (ears on a big head), smallest first. See ``prepare3d.all_limbs``."""
    from .prepare3d import _edt, all_limbs

    out = []
    cores: dict[float, tuple] = {}
    d_in = _edt(grid.inside, grid.pitch)
    R = float(d_in.max())
    for limb in all_limbs(surf, grid, gauge):
        r = limb.ratio * R
        if limb.ratio not in cores:
            core = (_edt(~(d_in >= r), grid.pitch) <= r) & grid.inside
            away = _edt(~core, grid.pitch)
            cores[limb.ratio] = (core, ndi.label(grid.inside & ~core & (away > 0.3 * r))[0])
        core, lab = cores[limb.ratio]
        idx = grid.index(surf.V[limb.verts] - surf.vertex_normals()[limb.verts] * grid.pitch)
        k = np.bincount(lab[idx[:, 0], idx[:, 1], idx[:, 2]])
        k[0] = 0
        if k.max() == 0:
            continue
        cubes = lab == int(k.argmax())
        middle = grid.origin + (np.argwhere(cubes).mean(axis=0) + 0.5) * grid.pitch
        out.append(Limb(surf.V[limb.tip].copy(), cubes, limb.level, r, limb.radius, core, middle))
    return out


def _axis(surf: Surface, limb: Limb, body: Surface, gauge: Gauge) -> Axis | None:
    """Follow the rounds of a limb from its tip until one side of a round arrives at ``body``."""
    h = gauge.stitch_h_cm
    tip = int(np.argmin(np.linalg.norm(surf.V - limb.tip, axis=1)))
    if limb.phi is None:
        limb.phi = surf.geodesic(tip)
    centres, sizes, level = [surf.V[tip]], [0.0], None
    step = 0.4 * h
    for lv in np.arange(step, limb.phi.max(), step):
        key = round(lv / step)
        if key not in limb.loops:
            loops = surf.level_loops(limb.phi, lv)
            limb.loops[key] = [resample_loop(p, 48) for p in loops]
        if not limb.loops[key]:
            break
        loop = min(limb.loops[key], key=lambda p: np.linalg.norm(p.mean(axis=0) - centres[-1]))
        r = loop_length(loop) / (2 * np.pi)
        if _height_over(loop, body).min() < TOUCH * min(r, limb.radius) and len(centres) > 1:
            level = lv
            break
        centres.append(loop.mean(axis=0))
        sizes.append(r)
    if level is None or len(centres) < 2:
        return None
    C = np.array(centres)
    r = float(np.median(sizes[-3:]))
    # the way it goes there: over about its own thickness
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    back = int(np.searchsorted(s, max(s[-1] - 2.0 * r, 0.0)))
    P = C[max(0, min(back, len(C) - 3)):]
    way = np.linalg.svd(P - P.mean(axis=0))[2][0] if len(P) > 2 else P[-1] - P[0]
    way = way / np.linalg.norm(way)
    if way @ (P[-1] - P[0]) < 0:
        way = -way
    c = P.mean(axis=0)
    return Axis(c + ((C[-1] - c) @ way) * way, way, r, level, float(s[-1]))


def _ridges(grid, limbs: list[Limb]) -> np.ndarray:
    """What a big ball, nearly as thick as the body, does not get into: besides the limbs themselves, the
    upper end of an arm that lies along the body and has grown together with it."""
    from .prepare3d import _edt

    d_in = _edt(grid.inside, grid.pitch)
    r = BIG * float(d_in.max())
    left = grid.inside & ~(_edt(~(d_in >= r), grid.pitch) <= r + 0.5 * grid.pitch)
    lab = ndi.label(left)[0]
    mine = np.unique(np.concatenate([lab[l.cubes] for l in limbs]))
    return np.isin(lab, mine[mine > 0])


def _toward_ridge(a: Axis, P: np.ndarray, cube: float) -> Axis:
    """Turn the limb's axis to run through the middle of the part of the limb that has grown together with
    the body (``P``: points in it, one for every ``cube`` cm3), when there is one."""
    first = a.way
    for _ in range(3):
        t = (P - a.end) @ a.way
        off = np.linalg.norm(P - a.end - t[:, None] * a.way, axis=1)
        on = (t > 0.5 * a.radius) & (t < 8 * a.radius) & (off < 1.5 * a.radius)
        if on.sum() < 20:
            break
        # as far as it goes without a real gap
        bins = np.bincount((t[on] / (0.25 * a.radius)).astype(int), minlength=34)[2:]
        whole = np.pi * a.radius ** 2 * 0.25 * a.radius / cube  # a slice of a limb this thick
        if bins.max() > 1.2 * whole:  # not a limb: the ball does not fit into the whole of a head
            break
        some = np.flatnonzero(np.r_[True, bins > 0.04 * whole])
        n = int(some[np.argmax(np.r_[np.diff(some) > 6, True])])
        if n < 13:  # not much longer than the limb is thick: only the fillet where it meets the body
            break
        far = (n + 2) * 0.25 * a.radius
        on &= t < far
        c = P[on][t[on] > 0.5 * far].mean(axis=0)
        way = (c - a.end) / np.linalg.norm(c - a.end)
        if way @ first < 0.75:
            break
        a = replace(a, way=way, ridge=far)
    return a


def _bumps(surf: Surface, limbs: list[Limb], gauge: Gauge, mirror) -> list[bool]:
    """Which parts are left on the piece they are on, to be made by its shaping: only a few rounds high,
    not thin, and the only one of its kind (a nose, a muzzle). Ears and feet come in pairs: they are
    off to the side, where rounds that go all the way round the piece cannot follow them."""
    out = []
    for l in limbs:
        partner = False
        for o in limbs:
            if o is l or not 0.7 < o.radius / l.radius < 1.4 or not 0.6 < o.level / l.level < 1.7:
                continue
            q = o.middle.copy()
            if mirror is not None:
                q[mirror[0]] = 2 * mirror[1] - q[mirror[0]]
            partner |= mirror is None or np.linalg.norm(q - l.middle) < max(2 * gauge.stitch_w_cm, l.radius)
        out.append(not partner and l.level < BUMP_ROUNDS * gauge.stitch_h_cm and l.level < BUMP * l.radius)
    return out


def trunk(surf: Surface, grid, limbs: list[Limb], gauge: Gauge, mirror=None) -> tuple[Surface, np.ndarray] | None:
    """The model without its limbs, whole, and where its surface was laid again (a mask)."""
    from .prepare3d import Grid, _clean, _edt, _euler, keep_largest, rebuild

    gone = np.zeros_like(grid.inside)
    for l in limbs:
        gone |= (_edt(~l.cubes, grid.pitch) <= 0.3 * l.ball + grid.pitch) & grid.inside & ~l.core
    body, _ = keep_largest(Grid(grid.inside & ~gone, grid.origin, grid.pitch))
    w = gauge.stitch_w_cm
    detail = min(0.25, gauge.stitch_h_cm / 2)
    V, F = rebuild(body, blur_cm=max(0.4 * w, 1.5 * grid.pitch), mesh_pitch=max(grid.pitch, 0.8 * detail))
    V, F = _clean(V, F)
    if _euler(F) != 2:
        return None
    V = smooth(V, F, 10)
    rough = Surface(V, F)
    # what is left of a limb on the body is a bump: the fillet where it ran into the body, and, when it
    # lies along the body, its whole upper end. Follow the limb's middle on into the body until it is
    # well inside, and lay the surface again over everything a bit wider than the limb around that line.
    free = np.zeros(len(V), dtype=bool)
    grown = grid.origin + (np.argwhere(_ridges(grid, limbs) & ~gone) + 0.5) * grid.pitch
    for l in limbs:
        d = cKDTree(grid.origin + (np.argwhere(l.cubes) + 0.5) * grid.pitch).query(V)[0]
        free |= d < 0.35 * l.ball
        a = _axis(surf, l, rough, gauge)
        if a is None:
            continue
        a = _toward_ridge(a, grown, grid.pitch ** 3)
        l.way, l.ridge = (a.way, a.ridge) if a.ridge else (None, 0.0)
        s = np.arange(0, 8 * a.radius, 0.2 * a.radius)
        line = a.end + s[:, None] * a.way
        deep = np.flatnonzero(_height_over(line, rough) < -DEEP * a.radius)
        far = max(s[deep[0]] if len(deep) else s[-1], a.ridge)
        t = np.clip((V - a.end) @ a.way, -0.5 * a.radius, far)
        free |= np.linalg.norm(V - a.end - t[:, None] * a.way, axis=1) < WIDE * a.radius + 0.5 * w
    if mirror is not None:  # the same on both sides
        axis, plane = mirror
        Q = V.copy()
        Q[:, axis] = 2 * plane - Q[:, axis]
        free |= free[cKDTree(V).query(Q)[1]]
    if free.mean() > 0.8:
        return None
    return Surface(fair(V, F, free), F, list(surf.warnings), paint=surf.paint), free


# ------------------------------------------------------------------ one limb

def _height_over(P: np.ndarray, body: Surface) -> np.ndarray:
    """How far points are outside ``body`` (negative inside), cm. From the nearest corner of the mesh and
    the way the surface faces there: right to a small part of the mesh's detail, which is plenty here."""
    if "tree" not in body._cache:
        body._cache["tree"] = cKDTree(body.V), body.vertex_normals(), body.mean_edge()
    tree, N, detail = body._cache["tree"]
    d, i = tree.query(P)
    along = np.einsum("ij,ij->i", P - body.V[i], N[i])
    return np.where(d < 1.5 * detail, along, np.where(along < 0, -d, d))


def _slanted(way: np.ndarray, a: Axis, body: Surface, most: float) -> tuple[np.ndarray, float]:
    """The direction the end of a limb faces when it is cut along the surface it is sewn onto, turned away
    from its axis by ``most`` radians at most, and that angle. A straight tube that is sewn on by its open
    end sticks straight out; only an end that is cut on a slant lets it lie at the model's angle."""
    line = a.end + np.linspace(0, 6 * a.radius, 61)[:, None] * way
    over = _height_over(line, body)
    at = line[int(np.argmax(over <= 0))] if (over <= 0).any() else line[int(np.argmin(over))]
    tree, N, _ = body._cache["tree"]
    near = tree.query_ball_point(at, 1.5 * a.radius) or [int(tree.query(at)[1])]
    n = -N[near].mean(axis=0)
    n /= max(np.linalg.norm(n), 1e-9)
    c = float(np.clip(n @ way, -1, 1))
    side = n - c * way
    if np.linalg.norm(side) < 1e-6:
        return way, 0.0
    side /= np.linalg.norm(side)
    turn = min(float(np.arccos(c)), most, float(np.arctan(0.5 * a.long / a.radius)))
    return np.cos(turn) * way + np.sin(turn) * side, turn


def limb_piece(surf: Surface, limb: Limb, body: Surface, gauge: Gauge) -> tuple[Piece, Join] | None:
    """The limb as a tube from its tip to its end, where its middle meets ``body``: straight across, or
    (``SLANT``) along the body's surface there."""
    h, w = gauge.stitch_h_cm, gauge.stitch_w_cm
    a = _axis(surf, limb, body, gauge)
    if a is None:
        return None
    way, r = a.way if limb.way is None else limb.way, a.radius
    face, turn = _slanted(way, a, body, SLANT) if SLANT and not limb.ridge else (way, 0.0)
    slack = r * np.tan(turn)  # the slanted cut stays where all of the limb is clear of the body
    # straight across there; if that plane does not cut the limb off (it leans too far over), nearer the tip
    tip = int(np.argmin(limb.phi))
    G = _edges(surf.F, len(surf.V))
    for back in np.arange(0, 1.5, 0.25):
        f = (surf.V - a.end) @ face / float(face @ way) + slack + back * r
        side = np.flatnonzero((f < 0) & (limb.phi < a.level + 2.5 * r + h))
        if tip not in side:
            return None
        lab = connected_components(G[side][:, side], directed=False)[1]
        mine = side[lab == lab[np.searchsorted(side, tip)]]
        if limb.phi[mine].max() < a.level + 2.2 * r:
            break
    else:
        return None
    on = np.zeros(len(f), dtype=bool)
    on[mine] = True
    ring = np.asarray(G[on].sum(axis=0)).ravel() > 0
    f = np.where(on, f, np.where(ring, np.maximum(f, 1e-3 * r), 10 * r))
    try:
        (Vp, Fp, lp), _ = cut_surface(surf, f, 0.0)
    except ValueError:
        return None
    used = np.unique(Fp)
    remap = np.full(len(Vp), -1)
    remap[used] = np.arange(len(used))
    Vp, Fp = Vp[used], remap[Fp]
    loop = _boundary_loop(Fp)
    if len(loop) < 6:
        return None
    around = loop_length(Vp[loop])
    c = Vp[loop].mean(axis=0)
    # straight on until the middle is at the body
    detail = surf.mean_edge()
    go = 0.0
    for _ in range(60):
        if _height_over((c + go * way)[None], body)[0] <= 0.0:
            break
        go += 0.25 * detail
    if limb.ridge > 0:  # it lies along the body: as far as it goes on there, as long as it stays on top
        far = c + np.arange(go, max(limb.ridge - r, go) + detail, detail)[:, None] * way
        deep = _height_over(far, body) < -0.8 * r
        go += detail * (int(np.argmax(deep)) if deep.any() else len(far) - 1)
    long = a.long + go
    if around < LEAST_AROUND * w or long < LEAST_LONG * h:
        return None
    if go > 0.3 * detail:
        k, m, n = max(1, int(round(go / detail))), len(loop), len(Vp)
        rings = [loop] + [np.arange(n + j * m, n + (j + 1) * m) for j in range(k)]
        faces = [Fp]
        for a, b in zip(rings[:-1], rings[1:]):
            a1, b1 = np.roll(a, -1), np.roll(b, -1)
            faces += [np.column_stack([a1, a, b]), np.column_stack([a1, b, b1])]
        P0 = Vp[loop]
        Vp = np.vstack([Vp] + [P0 + (j + 1) / k * go * way for j in range(k)])
        Fp, loop = np.vstack(faces).astype(np.int64), rings[-1]
    keep = np.zeros(len(Vp), dtype=bool)
    keep[loop] = True
    Vp = smooth(Vp, Fp, 6, keep)
    edge = Vp[loop].copy()
    before = (Vp, Fp, loop)
    Vc, Fc, cap_v = cap(Vp, Fp, loop, detail)
    v = int(np.argmin(np.linalg.norm(Vc - limb.tip, axis=1)))
    piece = Piece(Surface(Vc, Fc, paint=surf.paint), v, cap=cap_v, uncapped=before, way=way if turn > 0.1 else None)
    phi = piece.surf.geodesic(v)
    return piece, Join(child=-1, loop=edge, child_level=float(np.median(phi[loop])))


# ------------------------------------------------------------------ the whole model

def _straight_neck(surf: Surface, loop: np.ndarray, gauge: Gauge) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The plane near ``loop`` that goes through the neck the shortest way round: (a point in it, its
    direction, the loop there)."""
    from scipy.optimize import minimize

    P = resample_loop(loop, 48)
    c0 = P.mean(axis=0)
    e1, e2, n0 = np.linalg.svd(P - c0)[2]
    r = loop_length(loop) / (2 * np.pi)

    def cut(x):
        n = n0 + x[0] * e1 + x[1] * e2
        n = n / np.linalg.norm(n)
        c = c0 + x[2] * r * n
        loops = surf.level_loops((surf.V - c) @ n, 0.0)
        near = [p for p in loops if np.linalg.norm(p.mean(axis=0) - c) < 0.8 * r]
        return c, n, max(near, key=loop_length) if near else None

    def cost(x):
        p = cut(x)[2]
        return 1e3 if p is None else loop_length(p) / r + 0.3 * max(abs(x[2]) - 0.6, 0) ** 2

    best = minimize(cost, np.zeros(3), method="Nelder-Mead",
                    options=dict(initial_simplex=np.array([[0, 0, 0], [0.25, 0, 0], [0, 0.25, 0], [0, 0, 0.2]]),
                                 maxfev=70, xatol=0.01, fatol=1e-3))
    return cut(best.x if best.fun < cost(np.zeros(3)) else np.zeros(3))


def _shoulders(V: np.ndarray, F: np.ndarray, t, edge: np.ndarray, level: float, gauge: Gauge) -> np.ndarray:
    """The part of the capped body that only leads up to the neck: from the cut out to where the shoulders
    stop flaring (where the rounds, from the neck down, grow fastest) and start to round off."""
    r = loop_length(edge) / (2 * np.pi)
    L, fine = t.lengths, t.fine
    k = max(1, int(round(gauge.stitch_h_cm / (fine[1] - fine[0]))))
    grow = np.convolve(np.gradient(L, fine), np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    near = (fine > level) & (fine < level + 2.0 * r)
    out = float(fine[near][np.argmax(grow[near])]) - level if near.any() else 0.0
    return cKDTree(edge).query(V)[0] < max(out, 0.35 * r) + 0.25 * r

def whole_parts(P, gauge: Gauge, *, log=None) -> Split | None:
    """Cut the prepared model ``P`` (``prepare3d.Prepared``) into whole parts. None when it has none, or
    when that does not work out for this model (``pieces3d.split_model`` is there for those)."""
    say = log or (lambda *_: None)
    surf, grid = P.surf, P.grid
    if genus(surf) > 0:
        return None
    limbs = find_limbs(surf, grid, gauge)
    stay = _bumps(surf, limbs, gauge, P.mirror)
    for l, low in zip(limbs, stay):
        if low:
            say(f"kept a bump {l.level:.1f} cm high on the piece it is on (radius {l.radius:.1f} cm)")
    limbs = [l for l, low in zip(limbs, stay) if not low]
    pieces: list[Piece] = []
    joins: list[Join] = []
    notes: list[str] = []
    rest, laid = surf, np.zeros(len(surf.V), dtype=bool)
    if limbs:
        made = trunk(surf, grid, limbs, gauge, P.mirror)
        if made is None:
            return None
        rest, laid = made
        for l in limbs:
            one = limb_piece(surf, l, rest, gauge)
            if one is None:
                at = ", ".join(f"{x:.1f}" for x in P.to_file(l.tip))
                notes.append(f"a small part near ({at}) is too small to crochet at this size and is left out: "
                             "embroider it, or make it from felt.")
                continue
            piece, join = one
            join.child = len(pieces)
            pieces.append(piece)
            joins.append(join)
            say(f"a part {join.child_level:.1f} cm long, {loop_length(join.loop):.1f} cm around where it is sewn on")
    neck = find_neck(rest, gauge, narrow=0.93 if len(pieces) >= 2 else 0.85)
    if neck is not None:
        t, lv = neck
        c, n, _ = _straight_neck(rest, t.loop(lv), gauge)
        f = (rest.V - c) @ n
        if f[t.vertex] > 0:
            f, n = -f, -n
        # only here: the plane may go through the body or the back of the head somewhere else
        f = np.where(np.abs(t.phi - lv) < 1.2 * loop_length(t.loop(lv)) / (2 * np.pi), f, np.sign(t.phi - lv) * 1e3)
        (Vh, Fh, lh), (Vb, Fb, lb) = cut_surface(rest, f, 0.0)
        detail = rest.mean_edge()
        edge = Vh[lh].copy()
        before = (Vh, Fh, lh)
        # start at the top, right above the middle of the neck, so that the rounds come out level there
        c = edge.mean(axis=0)
        up = -(Vh - c) @ n
        beside = np.linalg.norm(Vh - c + up[:, None] * n, axis=1)
        tip = Vh[int(np.argmin(np.where(up > 0.6 * up.max(), beside, np.inf)))].copy()
        Vh, Fh, cap_h = cap(Vh, Fh, lh, detail)
        Vb, Fb, _ = cap(Vb, Fb, lb, detail)
        # the shoulders and the places of the arms run into each other: laid again as one
        again = _shoulders(Vb, Fb, t, edge, lv, gauge)
        if laid.any():
            d, i = cKDTree(rest.V).query(Vb)
            again |= laid[i] & (cKDTree(Vb[again]).query(Vb)[0] < 2 * loop_length(edge) / (2 * np.pi))
        Vb = fair(Vb, Fb, again)
        pieces.append(Piece(Surface(Vh, Fh, paint=surf.paint), int(np.argmin(np.linalg.norm(Vh - tip, axis=1))),
                            cap=cap_h, uncapped=before))
        head = pieces[-1].surf
        lv_h = float(np.median(head.geodesic(pieces[-1].tip)[cKDTree(head.V).query(edge)[1]]))
        joins.append(Join(child=len(pieces) - 1, loop=edge, child_level=lv_h, neck=True))
        rest = Surface(Vb, Fb, list(surf.warnings), paint=surf.paint)
        say(f"the head: {lv_h:.1f} cm from the top to the neck, {loop_length(edge):.1f} cm around there")
    if needs_split(rest, gauge):
        return None
    pieces.append(Piece(rest, None))
    from .mesh3d import surface_distance

    for j in joins:
        c = j.loop.mean(axis=0)[None]
        others = [i for i in range(len(pieces)) if i != j.child]
        j.parent = min(others, key=lambda i: float(surface_distance(c, pieces[i].surf)[0]))
    _label(pieces, joins)
    return Split(pieces, joins, notes)
