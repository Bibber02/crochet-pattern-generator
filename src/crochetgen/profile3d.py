"""Shapes that are round in cross-section (surfaces of revolution).

A shape like this is fully described by its *profile*: the outline you see
when you cut it in half through its middle, from the bottom centre, up the
side, to the top centre. Amigurumi rounds follow that outline: the length of
the outline sets how many rounds there are, and the radius at each point sets
how many stitches that round needs.

Profiles are polylines of (radius, height) points in cm, starting on the axis
(radius 0, where the magic ring goes). Ending on the axis means a closed shape;
ending away from it means an open edge (a cup or hat).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Profile:
    r: np.ndarray  # radius, cm
    z: np.ndarray  # height, cm

    def __post_init__(self) -> None:
        self.r = np.asarray(self.r, dtype=float)
        self.z = np.asarray(self.z, dtype=float)
        if len(self.r) != len(self.z) or len(self.r) < 2:
            raise ValueError("a profile needs at least two (radius, height) points")
        if (self.r < -1e-9).any():
            raise ValueError("radius cannot be negative")
        keep = np.r_[True, np.hypot(np.diff(self.r), np.diff(self.z)) > 1e-12]
        self.r, self.z = self.r[keep], self.z[keep]

    @property
    def closed(self) -> bool:
        return self.r[-1] < 1e-6

    @property
    def s(self) -> np.ndarray:
        """Arc length along the outline at each point, cm."""
        return np.r_[0.0, np.cumsum(np.hypot(np.diff(self.r), np.diff(self.z)))]

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def height(self) -> float:
        return float(self.z.max() - self.z.min())

    @property
    def max_radius(self) -> float:
        return float(self.r.max())

    def at(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(radius, height) at arc lengths ``s``."""
        return np.interp(s, self.s, self.r), np.interp(s, self.s, self.z)

    def scaled(self, factor: float) -> "Profile":
        return Profile(self.r * factor, (self.z - self.z.min()) * factor)

    def resampled(self, n: int = 400) -> "Profile":
        s = np.linspace(0, self.length, n)
        r, z = self.at(s)
        return Profile(r, z)

    def reversed(self) -> "Profile":
        """Start from the other end (e.g. begin a cone at its tip)."""
        z = self.z.max() - self.z[::-1]
        return Profile(self.r[::-1].copy(), z)


# ------------------------------------------------------------------ built-in shapes

def sphere(diameter: float, n: int = 400) -> Profile:
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    R = diameter / 2
    return Profile(R * np.cos(t), R + R * np.sin(t))


def ellipsoid(width: float, height: float, n: int = 400) -> Profile:
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    return Profile(width / 2 * np.cos(t), height / 2 * (1 + np.sin(t)))


def egg(width: float, height: float, n: int = 400) -> Profile:
    """Egg: wider at the bottom, narrower at the top."""
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    r = width / 2 * np.cos(t) * (1 - 0.18 * np.sin(t))
    z = height / 2 * (1 + np.sin(t))
    return Profile(r * (width / 2) / r.max(), z)  # exact width and height


def cone(base_diameter: float, height: float, n: int = 200) -> Profile:
    """Closed cone, starting at the tip (where amigurumi cones usually start)."""
    R = base_diameter / 2
    side = np.linspace(0, 1, n)
    base = np.linspace(0, 1, max(2, n // 2))[1:]
    r = np.r_[R * side, R * (1 - base)]
    z = np.r_[height * side, np.full(len(base), height)]
    return Profile(r, z)  # tip at the bottom, flat base on top


def cylinder(diameter: float, height: float, n: int = 300) -> Profile:
    R = diameter / 2
    pts = np.array([[0, 0], [R, 0], [R, height], [0, height]], dtype=float)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    s = np.linspace(0, seg[-1], n)
    return Profile(np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1]))


SHAPES = {"sphere", "ellipsoid", "egg", "cone", "cylinder"}


def builtin(shape: str, *, width: float | None = None, height: float | None = None) -> Profile:
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}; choose from {sorted(SHAPES)}")
    if shape == "sphere":
        d = width or height
        if not d:
            raise ValueError("give a diameter (--width-cm or --height-cm)")
        return sphere(d)
    if not width or not height:
        raise ValueError(f"{shape} needs both a width and a height")
    return {"ellipsoid": ellipsoid, "egg": egg, "cone": cone, "cylinder": cylinder}[shape](width, height)


def read_profile(path: str | Path) -> Profile:
    """CSV/TXT with one 'radius_cm, height_cm' pair per line (# comments allowed)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        a, b = [float(x) for x in line.replace(";", ",").replace("\t", ",").split(",")[:2]]
        rows.append((a, b))
    arr = np.array(rows)
    r, z = arr[:, 0], arr[:, 1]
    if r[0] > 1e-6:  # flat base: start at the centre
        r, z = np.r_[0.0, r], np.r_[z[0], z]
    return Profile(r, z)


# ------------------------------------------------------------------ from a mesh

@dataclass
class MeshProfile:
    profile: Profile
    axis: np.ndarray
    roundness: float  # median spread of cross-sections: 0 = perfectly round
    warnings: list[str]


def _section_stats(verts, faces, axis, origin, c):
    d = (verts - origin) @ axis - c
    tri = d[faces]
    sgn = np.sign(tri)
    crossing = (sgn.min(axis=1) < 0) & (sgn.max(axis=1) > 0)
    perim, mids = 0.0, []
    for f, dd in zip(faces[crossing], tri[crossing]):
        seg = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (dd[i] < 0) != (dd[j] < 0):
                t = dd[i] / (dd[i] - dd[j])
                seg.append(verts[f[i]] + t * (verts[f[j]] - verts[f[i]]))
        if len(seg) == 2:
            perim += float(np.linalg.norm(seg[1] - seg[0]))
            mids.append((seg[0] + seg[1]) / 2)
    return perim, np.array(mids).reshape(-1, 3)


def profile_from_mesh(path: str | Path, *, axis: str = "auto", slices: int = 160) -> MeshProfile:
    """Profile of a mesh that is round around some axis.

    Each slice's radius is its perimeter / 2 pi: the circumference is what sets a
    round's stitch count. ``axis`` is 'x', 'y', 'z' or 'auto' (the principal axis
    whose slices are most nearly circles).
    """
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("could not read a triangle mesh from the file")
    warnings = []
    if not mesh.is_watertight:
        from .mesh3d import closed_mesh

        mesh, notes = closed_mesh(mesh)
        warnings += notes
    verts = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces)
    centre = np.asarray(mesh.centroid if mesh.is_watertight else verts.mean(axis=0))
    if axis in ("x", "y", "z"):
        candidates = [np.eye(3)["xyz".index(axis)]]
    else:
        tri_c = verts[faces].mean(axis=1)
        w = mesh.area_faces
        cov = np.cov((tri_c - centre).T, aweights=w)
        candidates = list(np.linalg.eigh(cov)[1].T)

    best = None
    for ax in candidates:
        ax = ax / np.linalg.norm(ax)
        proj = (verts - centre) @ ax
        lo, hi = proj.min(), proj.max()
        cs = np.linspace(lo, hi, slices + 2)[1:-1]
        radii, spreads = [], []
        for c in cs:
            perim, mids = _section_stats(verts, faces, ax, centre, c)
            if len(mids) < 3:
                radii.append(0.0)
                spreads.append(0.0)
                continue
            m = mids.mean(axis=0)
            rel = mids - m
            rel -= np.outer(rel @ ax, ax)
            dist = np.linalg.norm(rel, axis=1)
            radii.append(perim / (2 * np.pi))
            spreads.append(float(dist.std() / max(dist.mean(), 1e-9)))
        roundness = float(np.median(spreads))
        if best is None or roundness < best[0]:
            best = (roundness, ax, cs - lo, np.array(radii), lo, hi)

    roundness, ax, zs, radii, lo, hi = best
    if roundness > 0.12:
        warnings.append(f"cross-sections are not very round (spread {roundness:.2f}); "
                        "this milestone treats the shape as round, so the result will be an approximation")
    r = np.r_[0.0, radii, 0.0]
    z = np.r_[0.0, zs, hi - lo]
    return MeshProfile(Profile(r, z), ax, roundness, warnings)
