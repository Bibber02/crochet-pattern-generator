"""Test models for milestone 5: python examples/make_models.py writes them to examples/models/.

bean (bent, with a hollow side), lopsided (a bump on one side), dented (a hollow), triaxial
(flatter one way: stuffing rounds it out), horns (two horns on a ball: made in 3 pieces),
teddy.ply (body and head with ears, arms and legs, in colours: made in 7 pieces; needs
`pip install scikit-image`).
"""
from pathlib import Path

import numpy as np, trimesh
def radial(fn, sub=4):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
    d = m.vertices / np.linalg.norm(m.vertices, axis=1, keepdims=True)
    return trimesh.Trimesh(d * fn(d)[:, None], m.faces)
def ang(d, a):
    a = np.asarray(a, float); a /= np.linalg.norm(a); return np.arccos(np.clip(d @ a, -1, 1))
shapes = {
 "triaxial": lambda: trimesh.Trimesh(trimesh.creation.icosphere(4).vertices * [2, 3, 4.5], trimesh.creation.icosphere(4).faces),
 "lopsided": lambda: radial(lambda d: 3 + 1.2 * np.exp(-ang(d, [1, 0, 1]) ** 2 / 0.4)),
 "dented": lambda: radial(lambda d: 4 - 1.2 * np.exp(-ang(d, [1, 0, 0]) ** 2 / 0.15)),
 "horns": lambda: radial(lambda d: 2.5 + 2.5 * np.exp(-ang(d, [0.6, 0, 1]) ** 2 / 0.06) + 2.5 * np.exp(-ang(d, [-0.6, 0, 1]) ** 2 / 0.06), sub=5),
}
def bean():
    m = trimesh.creation.capsule(height=6, radius=1.6, count=[48, 48])
    v = m.vertices.copy(); R = 5.0
    x, z = v[:, 0], v[:, 2]
    v[:, 0] = (R + x) * np.cos(z / R) - R; v[:, 2] = (R + x) * np.sin(z / R)
    return trimesh.Trimesh(v, m.faces)
shapes["bean"] = bean


def teddy():
    """Smooth union of ellipsoids and capsules, meshed with marching cubes (scikit-image)."""
    from skimage.measure import marching_cubes

    def smooth_union(fields, k):
        d = fields[0]
        for f in fields[1:]:
            h = np.clip(0.5 + 0.5 * (f - d) / k, 0, 1)
            d = f * (1 - h) + d * h - k * h * (1 - h)
        return d

    def ell(P, c, r):
        return (np.linalg.norm((P - np.array(c)) / np.array(r), axis=-1) - 1) * min(r)

    def cap(P, a, b, r):
        a, b = np.array(a, float), np.array(b, float)
        h = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(P - a - h[..., None] * (b - a), axis=-1) - r

    step, lo, hi = 0.12, np.array([-4.6, -3, -5.4]), np.array([4.6, 3.2, 7.4])
    P = np.stack(np.meshgrid(*[np.arange(a, b, step) for a, b in zip(lo, hi)], indexing="ij"), axis=-1)
    d = smooth_union([ell(P, (0, 0, 0), (2.6, 2.2, 3.0)), ell(P, (0, 0, 4.4), (2.2, 2.0, 2.0)),
                      ell(P, (1.5, 0, 6.2), (0.7, 0.4, 0.7)), ell(P, (-1.5, 0, 6.2), (0.7, 0.4, 0.7)),
                      cap(P, (2.2, 0, 1.2), (3.6, 0.4, -1.0), 0.75), cap(P, (-2.2, 0, 1.2), (-3.6, 0.4, -1.0), 0.75),
                      cap(P, (1.2, 0.3, -2.4), (1.4, 1.0, -4.2), 0.9), cap(P, (-1.2, 0.3, -2.4), (-1.4, 1.0, -4.2), 0.9)],
                     k=0.35)
    v, f, _, _ = marching_cubes(d, 0.0, spacing=(step,) * 3)
    m = trimesh.Trimesh(v + lo, f[:, ::-1])
    m.update_faces(m.nondegenerate_faces())
    m.merge_vertices()
    m = max(m.split(only_watertight=False), key=lambda p: len(p.faces))
    if m.volume < 0:
        m.invert()
    # colours: light brown, a cream belly and muzzle, dark brown ears and feet
    v = m.vertices
    rgb = np.tile([176, 122, 70], (len(v), 1))
    belly = ((v[:, 0] / 1.7) ** 2 + ((v[:, 2] - 0.0) / 2.2) ** 2 < 1) & (v[:, 1] < -1.2)
    muzzle = ((v[:, 0] / 0.9) ** 2 + ((v[:, 2] - 3.9) / 0.7) ** 2 < 1) & (v[:, 1] < -1.5)
    dark = (v[:, 2] > 5.75) & (np.abs(v[:, 0]) > 0.9) | (v[:, 2] < -4.6)
    rgb[belly | muzzle] = [240, 226, 196]
    rgb[dark] = [92, 58, 34]
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.c_[rgb, np.full(len(v), 255)].astype(np.uint8))
    return m


shapes["teddy"] = teddy
if __name__ == "__main__":
    out = Path(__file__).parent / "models"
    out.mkdir(exist_ok=True)
    for k, f in shapes.items():
        try:
            m = f()
        except ImportError:
            print(k, "skipped: pip install scikit-image to make it")
            continue
        m.export(out / (f"{k}.ply" if k == "teddy" else f"{k}.stl"))  # PLY keeps the teddy's colours
        print(k, m.is_watertight, m.extents.round(2))
