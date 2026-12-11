"""Pictures for 3D results: target vs simulated outline, and a shaded preview."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .profile3d import Profile

INK = (20, 20, 20)
TARGET = (150, 150, 150)
SIM = (30, 100, 200)


def profile_image(target: Profile, sim_r: np.ndarray, sim_z: np.ndarray, *, size: int = 700,
                  title: str = "") -> Image.Image:
    """Side view: the target outline (grey) and the simulated piece (blue), both sides mirrored.
    Dots mark where each round sits on the simulated piece."""
    sim_z = sim_z - sim_z.min()
    W = max(target.max_radius, float(np.max(sim_r))) * 2
    H = max(target.height, float(np.ptp(sim_z)))
    pad = 50
    scale = (size - 2 * pad) / max(W, H, 1e-9)
    im = Image.new("RGB", (size, size + 40), "white")
    d = ImageDraw.Draw(im)
    cx = size / 2
    base = size - pad

    def pts(r, z, side):
        return [(cx + side * ri * scale, base - zi * scale) for ri, zi in zip(r, z)]

    for side in (-1, 1):
        d.line(pts(target.r, target.z - target.z.min(), side), fill=TARGET, width=3)
        d.line(pts(sim_r, sim_z, side), fill=SIM, width=2)
        for x, y in pts(sim_r[1:-1], sim_z[1:-1], side):
            d.ellipse([x - 2.5, y - 2.5, x + 2.5, y + 2.5], fill=SIM)
    d.line([(cx, pad - 10), (cx, base + 10)], fill=(220, 220, 220))
    f = ImageFont.load_default(size=14)
    if title:
        d.text((pad, 12), title, fill=INK, font=f)
    # 1 cm scale bar
    d.line([(pad, size + 10), (pad + scale, size + 10)], fill=INK, width=3)
    d.text((pad + scale + 8, size + 10), "1 cm", fill=INK, font=f, anchor="lm")
    d.text((size - pad, size + 10), "grey: target   blue: simulated, dots = rounds", fill=INK, font=f, anchor="rm")
    return im


def preview_image(positions: np.ndarray, triangles: np.ndarray, *, size: int = 600,
                  azimuth: float = 35.0, elevation: float = 15.0,
                  color: tuple[int, int, int] = (235, 150, 120)) -> Image.Image:
    """Shaded view of the simulated shape (painter's algorithm, no extra dependencies)."""
    x = positions - positions[triangles.ravel()].mean(axis=0)
    # make the shape's own axis vertical: from first to last point of the build
    a, e = np.radians(azimuth), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    v = x @ rz.T @ rx.T  # view: x right, z up, y depth
    tri = v[triangles]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(np.abs(n @ light), 0, 1)
    order = np.argsort(tri[:, :, 1].mean(axis=1))[::-1]  # far to near
    ext = max(np.ptp(v[:, 0]), np.ptp(v[:, 2]), 1e-9)
    s = (size * 0.85) / ext
    im = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(im)
    cx, cy = size / 2, size / 2
    for i in order:
        p = [(cx + q[0] * s, cy - q[2] * s) for q in tri[i]]
        c = tuple(int(ch * shade[i]) for ch in color)
        d.polygon(p, fill=c, outline=c)
    return im
