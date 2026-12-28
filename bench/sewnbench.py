"""The toy you get when you do exactly what the pattern says, next to the toy in the preview.

The preview lines every part up with the model and then pulls its edge onto the body. Here the body is
simulated, every part is sewn on with its edge stitches where the written pins say, and then the part goes
where its stitches and stuffing push it. It starts in the pose of the preview, so a part that is sewn on
along a line, and can swing, is posed the way the picture shows.

    python bench/sewnbench.py teddy.ply 15 --leans 0,0.25
    CROCHETGEN_TRIAL="wedge apart lean=0.25" python bench/sewnbench.py teddy.ply 15 --leans 0.25

``--leans``: how far the crocheter's single crochets lean back, in stitch widths (see ``simulate.FABRIC``).
``--save`` keeps the toys for drawing. The results are in ``sewn.md``."""

from __future__ import annotations

import argparse
import copy
import pickle
from contextlib import contextmanager

import numpy as np
from scipy.spatial import cKDTree

from crochetgen import simulate as S
from crochetgen.compare3d import ModelIndex, align, kabsch, spread_points, surface_fit, to_mesh
from crochetgen.finish3d import Placed, _about, _accuracy, vertex_normals, yarn_colours
from crochetgen.geodesic3d import start_points, target_of
from crochetgen.make3d import make_3d
from crochetgen.mesh3d import Surface
from crochetgen.yarn import YarnSetup

FLAT = 0.45  # a seam less than this wide for its length is a line


@contextmanager
def leaning(lean: float):
    old = S.FABRIC["lean"]
    S.FABRIC["lean"] = lean
    try:
        yield
    finally:
        S.FABRIC["lean"] = old


def crocheted(geo, lean: float):
    """The written pattern of one piece with stitches that lean by ``lean``, and where it fits its part of the model."""
    t, p = target_of(geo), geo.plan
    with leaning(lean):
        sim = S.simulate(geo.pattern, geo.gauge, closed=not t.open, compression=geo.compression,
                         init=(p.points, start_points(t, p), t.end), rim=p.points[-1] if t.open else None, max_iter=6000)
    return sim, surface_fit(geo.target, sim, np.vstack(p.points))[1]


def is_line(P: np.ndarray) -> bool:
    size = np.linalg.svd(P - P.mean(axis=0), compute_uv=False)
    return len(P) < 4 or size[1] < FLAT * size[0]


def seam_points(pins, n: int, parent_rounds, V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Where each of the ``n`` edge stitches is sewn: at the pins, and evenly in between along the parent."""
    pins = sorted(pins)
    first = np.array([i - 1 for i, _, _ in pins])
    at = np.array([V[parent_rounds[r - 1][k - 1]] for _, r, k in pins])
    out = np.zeros((n, 3))
    for k, a in enumerate(first):
        b = first[(k + 1) % len(first)] + (n if k + 1 == len(first) else 0)
        for i in range(a, b):
            f = (i - a) / (b - a)
            out[i % n] = (1 - f) * at[k] + f * at[(k + 1) % len(at)]
    if not is_line(at) and first[0] == 0:  # the pins are the corners of a round seam
        c = out.mean(axis=0)
        q, far = out - c, np.linalg.norm(at - c, axis=1)
        want = np.interp(np.arange(n), np.r_[first, n], np.r_[far, far[0]])
        out = c + q * (want / np.maximum(np.linalg.norm(q, axis=1), 1e-9))[:, None]
    return to_mesh(out, V, F)[1]


def sew(res, lean: float) -> list[Placed]:
    """Every piece where the assembly instructions put it. (A part whose instruction is missing is left out.)"""
    of = {r.letter: r for r in res.pieces}
    made = {r.letter: crocheted(r.geo, lean) for r in res.pieces}
    shown, seen = {}, {}  # the same parts in the preview
    for j in res.split.joins:
        r = next(r for r in res.pieces if j.child in r.members)
        seen[r.letter] = seen.get(r.letter, 0) + 1
        shown[r.letter, seen[r.letter] if r.count > 1 else 0] = next(p for p in res.finished.pieces if p.index == j.child)
    main = next(r for r in res.pieces if r.letter not in {p.child for p in res.placements})
    sim, X = made[main.letter]
    toy = {main.letter: Placed(0, main.letter, main.label, X, sim.triangles, yarn_colours(sim, None))}
    out, todo = list(toy.values()), list(res.placements)
    while todo:
        ready = [pl for pl in todo if pl.parent in toy]
        for pl in ready:
            todo.remove(pl)
            up, (sim, X) = toy[pl.parent], made[pl.child]
            edge = np.asarray(sim.rounds[-1])
            at = seam_points(pl.pins, len(edge), made[pl.parent][0].rounds, up.V, up.F)
            pic, length = shown[pl.child, pl.nth], np.linalg.norm(X[sim.bottom] - X[edge].mean(axis=0))
            way = pic.V[sim.bottom] - pic.V[edge].mean(axis=0)
            way /= np.linalg.norm(way)
            R, t = kabsch(np.vstack([X[edge], X[sim.bottom]]), np.vstack([at, at.mean(axis=0) + length * way]))
            geo = of[pl.child].geo
            with leaning(lean):
                q = S.simulate(geo.pattern, geo.gauge, closed=False, compression=geo.compression, x0=X @ R.T + t,
                               rim=at, max_iter=6000, seam=at, onto=(up.V, up.F), pull=0.002 * way if is_line(at) else None)
            part = Placed(len(out), pl.child, of[pl.child].label, q.positions, q.triangles, yarn_colours(q, None))
            out.append(part)
            toy.setdefault(pl.child, part)
        if not ready:
            raise RuntimeError("a part is sewn onto nothing")
    return out


def hold_up(model: Surface, toy: list[Placed]) -> list[Placed]:
    """The whole toy moved to where it lies closest to the model, also turned a little about its main piece."""
    V, off = np.vstack([p.V for p in toy]), np.cumsum([0] + [len(p.V) for p in toy])
    F = np.vstack([p.F + o for p, o in zip(toy, off)])
    c = toy[0].V.mean(axis=0)
    long = np.linalg.svd(toy[0].V - c, full_matrices=False)[2][0]
    best = None
    for deg in (0, -60, -30, 30, 60):
        Y, _ = align(ModelIndex.of(model), (V - c) @ _about(long, np.radians(deg)).T + c, F, steps=40)
        moved = []
        for p, a, b in zip(toy, off[:-1], off[1:]):
            q = copy.copy(p)
            q.V = Y[a:b]
            moved.append(q)
        far = _accuracy(model, moved)[0]
        if best is None or far < best[0]:
            best = far, moved
    return best[1]


def worst_part(res, model: Surface, toy: list[Placed]) -> tuple[str, float]:
    """The part of the model that the toy misses most, and by how many mm on average. (A lost arm hardly shows
    in the average over the whole toy.)"""
    P, _ = spread_points(model, 6000)
    whose = np.argmin([to_mesh(P, p.surf.V, p.surf.F)[0] for p in res.split.pieces], axis=0)
    far = np.min([to_mesh(P, p.V, p.F)[0] for p in toy], axis=0)
    miss = {i: 10 * float(far[whose == i].mean()) for i in np.unique(whose)}
    i = max(miss, key=miss.get)
    return res.split.pieces[i].label, miss[i]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("mesh")
    a.add_argument("height_cm", type=float)
    a.add_argument("--leans", default="0,0.25")
    a.add_argument("--jobs", type=int, default=2)
    a.add_argument("--save")
    a = a.parse_args()
    res = make_3d(mesh=a.mesh, height_cm=a.height_cm, yarn_setup=YarnSetup(), prepare="some", colors=0, jobs=a.jobs)
    model, f = Surface(*res.finished.model), res.finished
    print(f"preview: {10 * f.mean_cm:.2f} mm, nine tenths within {10 * f.most_cm:.2f}")
    if not getattr(res, "placements", None):
        print("one piece: nothing to sew on")
        return
    toys = {"preview": f.pieces}
    for lean in map(float, a.leans.split(",")):
        toys[lean] = toy = hold_up(model, sew(res, lean))
        mean, most = _accuracy(model, toy)
        part, miss = worst_part(res, model, toy)
        print(f"sewn as written, lean {lean:g}: {10 * mean:.2f} mm, nine tenths within {10 * most:.2f}; worst: {part}, {miss:.1f}")
    if a.save:
        with open(a.save, "wb") as out:
            pickle.dump((f.model, toys, res), out)


if __name__ == "__main__":
    main()
