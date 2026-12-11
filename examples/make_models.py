"""Test models for milestone 5: python examples/make_models.py writes them to examples/models/.

bean (bent, with a hollow side), lopsided (a bump on one side), dented (a hollow), triaxial
(flatter one way: stuffing rounds it out), horns (branches: refused until pieces are supported).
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
if __name__ == "__main__":
    out = Path(__file__).parent / "models"
    out.mkdir(exist_ok=True)
    for k, f in shapes.items():
        m = f()
        m.export(out / f"{k}.stl")
        print(k, m.is_watertight, m.extents.round(2))
