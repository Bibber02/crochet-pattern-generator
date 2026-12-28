"""Thirteen toys made of blended blobs, to try the generator on shapes it was not tuned on.

    python bench/toys.py out_folder [name ...]

writes one .ply each (needs scikit-image). Each is about 5 units long: give ``--height`` when making it."""

import sys
from pathlib import Path

import numpy as np
import trimesh
from skimage.measure import marching_cubes

TOYS = {}


def toy(f):
    TOYS[f.__name__] = f
    return f


def ell(P, c, r, axis=None, deg=0):
    """An ellipsoid with radii ``r`` round ``c``, turned by ``deg`` about ``axis``: about how far P is outside it."""
    q = P - np.array(c, float)
    if axis:
        q = q @ trimesh.transformations.rotation_matrix(np.radians(deg), axis)[:3, :3]
    r = np.array(r, float)
    k0, k1 = np.linalg.norm(q / r, axis=-1), np.linalg.norm(q / r**2, axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def cone(P, a, b, ra, rb):
    """A rounded cone from ``a`` (radius ``ra``) to ``b`` (radius ``rb``)."""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(P - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def tube(P, pts, r0, r1):
    n = len(pts) - 1
    r = np.linspace(r0, r1, n + 1)
    return blend(0.02, *[cone(P, pts[i], pts[i + 1], r[i], r[i + 1]) for i in range(n)])


def blend(k, *ds):
    d = ds[0]
    for e in ds[1:]:
        h = np.clip(0.5 + 0.5 * (e - d) / k, 0, 1)
        d = e * (1 - h) + d * h - k * h * (1 - h)
    return d


def two(f):
    return [f(1), f(-1)]


@toy
def bunny(P):
    return blend(
        0.12, ell(P, (0, 0, 0), (1, 0.9, 1.15)), ell(P, (0, -0.1, 1.7), (0.8, 0.75, 0.7)),
        *two(lambda s: cone(P, (s * 0.32, 0, 2.2), (s * 0.5, 0.1, 3.5), 0.2, 0.24)),  # ears
        *two(lambda s: cone(P, (s * 0.5, -0.4, -0.95), (s * 0.55, -1.1, -1), 0.33, 0.28)),  # legs
        *two(lambda s: cone(P, (s * 0.8, -0.2, 0.6), (s * 1.15, -0.6, -0.1), 0.24, 0.2)),  # arms
        ell(P, (0, 1, -0.6), (0.32, 0.32, 0.32)))


@toy
def duck(P):
    return blend(
        0.1, ell(P, (0, 0, 0), (0.95, 1.35, 0.85)), ell(P, (0, -1.1, 1.25), (0.7, 0.72, 0.68)),
        cone(P, (0, -0.8, 0.4), (0, -1.05, 1), 0.5, 0.45), ell(P, (0, -1.9, 1.15), (0.36, 0.45, 0.13)),
        *two(lambda s: ell(P, (s * 0.98, 0.2, 0.1), (0.14, 0.8, 0.48), (0, 1, 0), s * -10)),  # wings
        cone(P, (0, 1.2, 0.3), (0, 1.75, 0.75), 0.35, 0.12))


@toy
def elephant(P):
    return blend(
        0.1, ell(P, (0, 0, 0), (1.05, 1.4, 1.05)), ell(P, (0, -1.5, 0.7), (0.8, 0.75, 0.8)),
        tube(P, [(0, -2.1, 0.6), (0, -2.5, 0.1), (0, -2.6, -0.5), (0, -2.8, -0.95)], 0.33, 0.18),
        *two(lambda s: ell(P, (s * 1.05, -1.25, 0.85), (0.68, 0.12, 0.72), (0, 0, 1), s * 25)),  # ears
        *[cone(P, (s * 0.6, y, -0.5), (s * 0.62, y, -1.65), 0.4, 0.38) for s in (1, -1) for y in (-0.75, 0.8)],
        cone(P, (0, 1.3, 0.2), (0, 1.75, -0.5), 0.1, 0.12))


@toy
def octopus(P):
    legs = []
    for a in 2 * np.pi * (np.arange(8) + 0.5) / 8:
        c, s = np.cos(a), np.sin(a)
        legs.append(tube(P, [(c * r, s * r, z) for r, z in ((0.6, 0.1), (1.2, -0.25), (1.8, -0.3), (2.3, -0.05))],
                         0.3, 0.17))
    return blend(0.1, ell(P, (0, 0, 0.9), (1.05, 1.05, 1.15)), *legs)


@toy
def dino(P):
    return blend(
        0.12, ell(P, (0, 0, 0), (0.95, 1.2, 1.05)), tube(P, [(0, -0.7, 0.6), (0, -1.2, 1.5), (0, -1.4, 2.2)], 0.6, 0.42),
        ell(P, (0, -1.75, 2.4), (0.5, 0.75, 0.45)),
        tube(P, [(0, 0.9, -0.2), (0, 1.8, -0.6), (0, 2.7, -0.7), (0, 3.5, -0.4)], 0.65, 0.15),  # tail
        *two(lambda s: cone(P, (s * 0.55, 0.1, -0.6), (s * 0.6, -0.1, -1.6), 0.45, 0.36)),
        *two(lambda s: cone(P, (s * 0.65, -0.9, 0.45), (s * 0.75, -1.5, 0.2), 0.2, 0.16)),
        *[cone(P, (0, y, z), (0, y + 0.12, z + 0.38), 0.16, 0.05) for y, z in ((-0.6, 1.35), (0, 1), (0.7, 0.75))])


@toy
def penguin(P):
    return blend(
        0.1, ell(P, (0, 0, 0), (1, 0.95, 1.45)), ell(P, (0, -0.05, 1.65), (0.72, 0.7, 0.68)),
        cone(P, (0, -0.6, 1.6), (0, -1.05, 1.5), 0.2, 0.07),
        *two(lambda s: ell(P, (s * 1.08, 0, 0.15), (0.13, 0.36, 0.95), (0, 1, 0), s * 12)),  # flippers
        *two(lambda s: ell(P, (s * 0.45, -0.55, -1.4), (0.36, 0.6, 0.17))))


@toy
def whale(P):
    return blend(
        0.1, ell(P, (0, 0, 0), (1.15, 1.6, 1)), tube(P, [(0, 1.2, 0.05), (0, 2, 0.3), (0, 2.6, 0.7)], 0.6, 0.22),
        *two(lambda s: ell(P, (s * 0.5, 2.8, 0.95), (0.62, 0.32, 0.13), (0, 0, 1), s * 25)),  # tail fin
        *two(lambda s: ell(P, (s * 1.35, -0.3, -0.45), (0.6, 0.32, 0.12), (0, 1, 0), s * 25)))


@toy
def snowman(P):
    return blend(0.12, ell(P, (0, 0, 0), (1.2, 1.2, 1.05)), ell(P, (0, 0, 1.55), (0.88, 0.88, 0.82)),
                 ell(P, (0, 0, 2.75), (0.62, 0.62, 0.6)), cone(P, (0, -0.55, 2.75), (0, -1.1, 2.7), 0.13, 0.05))


@toy
def turtle(P):
    return blend(
        0.08, ell(P, (0, 0, 0.1), (1.35, 1.6, 0.8)), ell(P, (0, -2, 0.35), (0.55, 0.6, 0.52)),
        cone(P, (0, -1.3, 0.05), (0, -1.8, 0.25), 0.36, 0.36),
        *[cone(P, (s * 0.85, y, -0.2), (s * 1.45, y * 1.35, -0.45), 0.36, 0.3) for s in (1, -1) for y in (-0.85, 0.85)],
        cone(P, (0, 1.45, -0.1), (0, 1.95, -0.25), 0.2, 0.08))


@toy
def giraffe(P):
    return blend(
        0.08, ell(P, (0, 0, 0), (0.75, 1.15, 0.75)), tube(P, [(0, -0.8, 0.3), (0, -1.2, 1.4), (0, -1.4, 2.6)], 0.45, 0.28),
        ell(P, (0, -1.7, 2.85), (0.34, 0.62, 0.34)),
        *[cone(P, (s * 0.42, y, -0.3), (s * 0.45, y, -1.9), 0.27, 0.24) for s in (1, -1) for y in (-0.7, 0.7)],
        *two(lambda s: cone(P, (s * 0.15, -1.35, 3.1), (s * 0.2, -1.3, 3.5), 0.08, 0.1)),  # horns
        *two(lambda s: ell(P, (s * 0.42, -1.3, 2.95), (0.28, 0.1, 0.14))),
        cone(P, (0, 1.05, 0.2), (0, 1.4, -0.6), 0.1, 0.13))


@toy
def mushroom(P):
    cap = np.maximum(ell(P, (0, 0, 0.4), (1.5, 1.5, 1.15)), 0.35 - P[..., 2])  # flat underneath
    return blend(0.1, cone(P, (0, 0, -1), (0, 0, 0.4), 0.62, 0.5), cap)


@toy
def star(P):
    """A five-pointed cushion with flat sides."""
    x, y, z = np.moveaxis(P, -1, 0)
    fifth = 2 * np.pi / 5
    a = np.abs((np.arctan2(x, z) + fifth / 2) % fifth - fifth / 2)
    r = np.hypot(x, z)
    p, q = np.array([1.7, 0]), 0.85 * np.array([np.cos(fifth / 2), np.sin(fifth / 2)])  # a point, and next to it a corner
    n = np.array([p[1] - q[1], q[0] - p[0]]) / np.linalg.norm(q - p)
    n *= np.sign(n @ p)
    side = (r * np.cos(a) - p[0]) * n[0] + (r * np.sin(a) - p[1]) * n[1] + 0.35
    face = np.abs(y) - 0.15
    return np.hypot(np.maximum(side, 0), np.maximum(face, 0)) - 0.35 + np.minimum(np.maximum(side, face), 0)


@toy
def donut(P):
    return np.hypot(np.hypot(P[..., 0], P[..., 1]) - 1.2, P[..., 2]) - 0.55


def make(name, out, n=110):
    f = TOYS[name]
    g = np.linspace(-4.2, 4.2, 60)
    inside = np.argwhere(f(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)) < 0.15)
    a, b = g[inside.min(axis=0)] - 0.2, g[inside.max(axis=0)] + 0.2
    h = (b - a).max() / n
    grid = [np.arange(a[i], b[i] + h, h) for i in range(3)]
    V, F, _, _ = marching_cubes(f(np.stack(np.meshgrid(*grid, indexing="ij"), -1)), 0, spacing=(h,) * 3)
    m = trimesh.Trimesh(V + a, F)
    if m.volume < 0:
        m.invert()
    m = max(m.split(only_watertight=False), key=lambda q: len(q.faces))
    m.export(Path(out) / f"{name}.ply")


if __name__ == "__main__":
    Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or TOYS:
        make(name, sys.argv[1])
