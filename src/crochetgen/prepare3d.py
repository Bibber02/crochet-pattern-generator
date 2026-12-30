"""Prepare a 3D model for crochet, before any pattern is made.

Models from the internet are made for screens and printers, not for yarn: they come in many
loose or overlapping parts (a head stuck into a body, paws floating just below the legs),
have holes, and carry details far smaller than a stitch (fur, whiskers, eyelids) that cost
time and memory and only confuse the search. This step rebuilds the model the way a
crocheter sees it:

1. Every part of the file is drawn into a grid of small cubes. Gaps narrower than about half
   a stitch are closed, so parts that nearly touch become one shape, and holes are filled.
2. Parts thinner than a crocheted tube are thickened a little, so ears and tails survive.
3. Details smaller than a stitch are smoothed away (how much: ``smooth``).
4. A new, even surface is made from the grid (surface nets), with about one point per
   half-stitch: small enough to follow the shape, few enough to be quick.
5. The parts that stick out are found (``limb_parts``): what disappears when the shape is
   "opened" with a ball about as thick as a leg. Legs, tail and ears become separate pieces.

Everything here uses numpy and scipy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .chart2d import Gauge
from .mesh3d import Surface

SMOOTH = {"none": 0.0, "some": 0.35, "strong": 0.7}  # blur, in stitch widths
Y_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # (x, y, z) -> (x, -z, y)
CORNER = 0.8  # of the ball's radius: in the corner of a box, a ball leaves 0.73 of it free
MIN_TUBE = 6 / np.pi  # across the smallest crocheted tube (6 stitches around), in stitch widths


@dataclass
class Grid:
    """A model as a grid of cubes: ``inside`` (bool), cube size ``pitch`` (cm), corner ``origin``."""

    inside: np.ndarray
    origin: np.ndarray
    pitch: float

    def index(self, P: np.ndarray) -> np.ndarray:
        ijk = np.floor((P - self.origin) / self.pitch).astype(int)
        return np.clip(ijk, 0, np.array(self.inside.shape) - 1)


@dataclass
class Prepared:
    surf: Surface  # the rebuilt model, in cm, centred as load_surface does
    transform: tuple[np.ndarray, float]  # (centre, scale): file coordinates -> cm
    before: tuple[np.ndarray, np.ndarray]  # the file's own mesh, in cm, for showing
    grid: Grid
    notes: list[str] = field(default_factory=list)
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))  # file axes -> z up (applied first)
    split: object = None  # pieces3d.Split, once ``find_pieces`` has run
    mirror: tuple[int, float] | None = None  # the model is symmetric across the plane axis = value (cm)
    advice: list[str] = field(default_factory=list)  # about the stitch size, for the person to read

    def to_file(self, p: np.ndarray) -> np.ndarray:
        """A point (cm) back in the file's own coordinates."""
        c, s = self.transform
        return (p / s + c) @ self.rot

    def from_file(self, p: np.ndarray) -> np.ndarray:
        c, s = self.transform
        return (np.asarray(p, float) @ self.rot.T - c) * s


# ------------------------------------------------------------------ surface nets

def surface_nets(sdf: np.ndarray, origin: np.ndarray, pitch: float,
                 with_cells: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A closed triangle surface where ``sdf`` (negative inside) crosses zero. One point per
    grid cell the surface passes through (the mean of where it crosses the cell's edges), and
    two triangles for every grid edge it crosses. The grid must be outside all around."""
    inside = sdf < 0
    shape = np.array(sdf.shape)
    cell_shape = tuple(shape - 1)
    acc = np.zeros(cell_shape + (3,))
    cnt = np.zeros(cell_shape)
    quads = []
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        fa, fb = sdf[tuple(a)], sdf[tuple(b)]
        cross = inside[tuple(a)] != inside[tuple(b)]
        idx = np.argwhere(cross)  # the lower end of each crossed edge
        if len(idx) == 0:
            continue
        va, vb = fa[cross], fb[cross]
        t = va / np.where(va - vb == 0, 1e-12, va - vb)
        pt = idx.astype(float)
        pt[:, ax] += t
        # the four cells around this edge: offsets of -1/0 in the two other axes
        o1, o2 = [d for d in range(3) if d != ax]
        cells = []
        for d1, d2 in ((0, 0), (-1, 0), (-1, -1), (0, -1)):
            c = idx.copy()
            c[:, o1] += d1
            c[:, o2] += d2
            cells.append(c)
        cells = np.stack(cells, axis=1)  # (n, 4, 3)
        ok = (cells >= 0).all(axis=(1, 2)) & (cells < np.array(cell_shape)).all(axis=(1, 2))
        for k in range(4):
            c = cells[ok, k]
            np.add.at(acc, (c[:, 0], c[:, 1], c[:, 2]), pt[ok])
            np.add.at(cnt, (c[:, 0], c[:, 1], c[:, 2]), 1)
        flip = inside[tuple(a)][cross][ok]  # inside below: the surface faces up the axis
        quads.append((cells[ok], flip, ax))
    has = cnt > 0
    vid = np.full(cell_shape, -1, dtype=np.int64)
    vid[has] = np.arange(int(has.sum()))
    V = acc[has] / cnt[has][:, None] * pitch + origin
    faces = []
    for cells, flip, ax in quads:
        ids = vid[cells[..., 0], cells[..., 1], cells[..., 2]]  # (n, 4)
        # winding: the cycle above goes one way round the axis; flip where inside is on the far side
        right_handed = ax == 1  # the (o1, o2) order is (x, z) for the y axis: opposite turn
        rev = ~(flip ^ right_handed)
        q = np.where(rev[:, None], ids[:, ::-1], ids)
        faces.append(np.c_[q[:, 0], q[:, 1], q[:, 2]])
        faces.append(np.c_[q[:, 0], q[:, 2], q[:, 3]])
    F = np.vstack(faces) if faces else np.zeros((0, 3), dtype=np.int64)
    if with_cells:
        return V, F, np.argwhere(has)
    return V, F


def _pinched(F: np.ndarray) -> np.ndarray:
    """Vertices where two sheets of the surface touch: on an edge shared by more than two
    triangles, or where the triangles around a vertex form more than one fan."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    bad = set(np.unique(u[c > 2]).tolist())
    # fans: nodes are (vertex, triangle) pairs; two are joined when the triangles share an edge
    # through that vertex
    nf, m = len(F), int(F.max()) + 1
    corner = F.ravel()
    key = corner.astype(np.int64) * nf + np.repeat(np.arange(nf), 3)
    order = {k: i for i, k in enumerate(key.tolist())}
    ek = np.concatenate([np.sort(F[:, [a, b]], axis=1) @ np.array([m, 1]) for a, b in ((0, 1), (1, 2), (2, 0))])
    ef = np.tile(np.arange(nf), 3)
    srt = np.argsort(ek, kind="stable")
    ek, ef = ek[srt], ef[srt]
    same = np.nonzero(ek[1:] == ek[:-1])[0]
    f1, f2 = ef[same], ef[same + 1]
    rows, cols = [], []
    for v in (ek[same] // m, ek[same] % m):  # both ends of each shared edge
        rows.append(np.fromiter((order[k] for k in (v * nf + f1).tolist()), dtype=np.int64, count=len(v)))
        cols.append(np.fromiter((order[k] for k in (v * nf + f2).tolist()), dtype=np.int64, count=len(v)))
    r, cc = np.concatenate(rows), np.concatenate(cols)
    g = sp.coo_matrix((np.ones(len(r)), (r, cc)), shape=(len(key), len(key)))
    _, lab = connected_components(g, directed=False)
    fans = np.zeros(m, dtype=int)
    pairs = np.unique(np.c_[corner, lab], axis=0)
    np.add.at(fans, pairs[:, 0], 1)
    bad |= set(np.nonzero(fans > 1)[0].tolist())
    return np.array(sorted(bad), dtype=np.int64)


# ------------------------------------------------------------------ the grid

def _edt(mask: np.ndarray, pitch: float) -> np.ndarray:
    """Distance (cm) from each cube in ``mask`` to the nearest cube outside it."""
    return ndi.distance_transform_edt(mask) * pitch


def voxelize(V: np.ndarray, F: np.ndarray, pitch: float, *, gap: float) -> Grid:
    """Every triangle of the file drawn into a grid, gaps up to ``gap`` cm closed, holes filled."""
    pad = gap + 3 * pitch
    lo = V.min(axis=0) - pad
    shape = np.ceil((V.max(axis=0) + pad - lo) / pitch).astype(int) + 1
    shell = np.zeros(shape, dtype=bool)
    # points on every triangle, closer together than a cube
    tri = V[F]
    longest = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
    n_sub = np.clip(np.ceil(longest / (0.5 * pitch)).astype(int), 1, 400)
    for n in np.unique(n_sub):
        sel = tri[n_sub == n]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = i[keep] / n, j[keep] / n
        P = (sel[:, None, 0] * (1 - u - v)[None, :, None] + sel[:, None, 1] * u[None, :, None]
             + sel[:, None, 2] * v[None, :, None]).reshape(-1, 3)
        ijk = np.floor((P - lo) / pitch).astype(int)
        shell[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    # close gaps: grow the shell by ``gap``, fill what it encloses, shrink back by ``gap``
    grown = _edt(~shell, pitch) <= gap
    filled = ndi.binary_fill_holes(grown)
    inside = _edt(filled, pitch) > gap
    inside |= ndi.binary_fill_holes(shell)  # thin closed parts the shrinking took away
    return Grid(inside, lo, pitch)


SYMMETRIC = 0.94  # share of the model that must match its mirror image for it to count as symmetric


def mirror_overlap(inside: np.ndarray, axis: int) -> tuple[float, float]:
    """How much of the shape matches its mirror image across the plane through its centre at
    right angles to ``axis`` (intersection over union), and where that plane is (in cubes, a
    whole or half number, so the mirror image lands on whole cubes)."""
    idx = np.nonzero(inside)[axis]
    if len(idx) == 0:
        return 0.0, 0.0
    centre = round(2 * idx.mean()) / 2
    flipped = _mirror(inside, axis, centre)
    union = np.logical_or(inside, flipped).sum()
    return float(np.logical_and(inside, flipped).sum() / max(union, 1)), centre


def _mirror(a: np.ndarray, axis: int, centre: float) -> np.ndarray:
    """``a`` mirrored across the plane at ``centre`` (cubes) along ``axis``; what falls outside is 0."""
    n = a.shape[axis]
    src = np.round(2 * centre - np.arange(n)).astype(int)
    ok = (src >= 0) & (src < n)
    out = np.zeros_like(a)
    take = [slice(None)] * a.ndim
    put = [slice(None)] * a.ndim
    take[axis], put[axis] = src[ok], np.flatnonzero(ok)
    out[tuple(put)] = a[tuple(take)]
    return out


def symmetrize(grid: Grid, threshold: float = SYMMETRIC) -> tuple[Grid, int | None, float]:
    """A model that is nearly the same on both sides (most toys are, left to right) made exactly so.
    The parts are found and cut on each side on their own, so a small difference in the model's
    mesh gives a left arm and a right arm that are cut differently and get different patterns;
    made exactly symmetric, they come out alike. Only the file's x and y axes are tried (z is up).
    Returns the grid, the axis mirrored across (None when the model is not symmetric) and where
    the mirror plane is along it (cm)."""
    best, axis, centre = 0.0, None, 0.0
    for a in (0, 1):
        iou, c = mirror_overlap(grid.inside, a)
        if iou > best:
            best, axis, centre = iou, a, c
    if axis is None or best < threshold:
        return grid, None, 0.0
    # the average of the shape and its mirror image, by signed distance to the surface
    d = _edt(grid.inside, grid.pitch) - _edt(~grid.inside, grid.pitch)
    inside = (d + _mirror(d, axis, centre)) > 0
    return Grid(inside, grid.origin, grid.pitch), axis, float(grid.origin[axis] + (centre + 0.5) * grid.pitch)


def keep_largest(grid: Grid) -> tuple[Grid, float]:
    """The largest connected part, and the share of the volume left out."""
    lab, n = ndi.label(grid.inside)
    if n <= 1:
        return grid, 0.0
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    return Grid(lab == k, grid.origin, grid.pitch), 1 - sizes.max() / sizes.sum()


def _fuller(part: np.ndarray, d_in: np.ndarray, box, r: float, extra: float, pitch: float) -> np.ndarray:
    """``part`` (a mask) grown to at least ``r`` from its middle to its edge, and by ``extra`` more. Each
    place by as much as it is too thin itself: a leg with a fat foot has a thin ankle all the same."""
    pad = int(np.ceil((r + extra) / pitch)) + 2
    box = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in box)
    mine, d = part[box], np.where(part, d_in, 0.0)[box]
    # how thick it is around each cube: the largest distance to its edge nearby, along its middle
    k = max(1, int(round(0.7 * r / pitch)))
    ball = np.linalg.norm(np.mgrid[-k:k + 1, -k:k + 1, -k:k + 1], axis=0) <= k + 0.5
    need = np.where(mine, np.maximum(r - ndi.maximum_filter(d, footprint=ball), 0.0) + extra, 0.0)
    steps = np.ceil(need / (0.5 * pitch) - 1e-6).astype(int)  # half a cube at a time
    grown = np.zeros_like(mine)
    for n in np.unique(steps[mine]):
        grown |= _edt(~(mine & (steps == n)), pitch) <= n * 0.5 * pitch
    out = np.zeros_like(part)
    out[box] = grown
    return out


def thicken(grid: Grid, min_thick: float, extra: float = 0.0) -> Grid:
    """Make parts thinner than ``min_thick`` (cm) about that thick. The smallest tube that can
    be crocheted in rounds has 6 stitches around, so legs, tails and ears thinner than that
    are made fuller, each place by as much as it is too thin (plus ``extra``: what smoothing will take
    off again)."""
    r = 0.5 * min_thick
    d_in = _edt(grid.inside, grid.pitch)
    core = _edt(~(d_in >= r), grid.pitch) <= r  # opening with a ball of radius r
    thin = grid.inside & ~core
    if not thin.any():
        return grid
    # only parts that stick out: a thin rind along a rounded edge of the body is not one
    lab, n = ndi.label(thin)
    reach = ndi.maximum(_edt(~core, grid.pitch), lab, index=np.arange(1, n + 1))
    # grow each part on its own, and never into the gap next to another thin part: two legs
    # close together stay two legs
    grows = {}
    for k, box in enumerate(ndi.find_objects(lab), 1):
        if reach[k - 1] > r:
            grows[k] = _fuller(lab == k, d_in, box, r, extra, grid.pitch)
    if not grows:
        return grid
    out = grid.inside.copy()
    for k, g in grows.items():
        others = thin & (lab != k)
        for j, h in grows.items():
            if j != k:
                others |= h
        if others.any():
            g &= _edt(~others, grid.pitch) > 2 * grid.pitch
        out |= g
    return Grid(out, grid.origin, grid.pitch)


def rebuild(grid: Grid, *, blur_cm: float, mesh_pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """A smooth, even surface from the grid."""
    d = _edt(~grid.inside, grid.pitch) - _edt(grid.inside, grid.pitch)
    # the two distance transforms are each 0 on their own side: shift so zero lies on the boundary
    d = np.where(grid.inside, d + 0.5 * grid.pitch, d - 0.5 * grid.pitch)
    if blur_cm > 0:
        d = ndi.gaussian_filter(d, blur_cm / grid.pitch, mode="nearest")
    origin = grid.origin + 0.5 * grid.pitch  # cube centres
    zoom = grid.pitch / mesh_pitch
    if abs(zoom - 1) > 1e-6:
        d = ndi.zoom(d, zoom, order=1, mode="nearest", grid_mode=False)
        pitch = (np.array(grid.inside.shape) - 1) * grid.pitch / (np.array(d.shape) - 1)
    else:
        pitch = np.full(3, grid.pitch)
    d = np.pad(d, 1, constant_values=d.max())  # outside all around
    for _ in range(6):
        V, F, cells = surface_nets(d, np.zeros(3), 1.0, with_cells=True)
        bad = _pinched(F)
        if len(bad) == 0:
            break
        # where two sheets touch, open the pinch a little (shrink the inside there) and redo
        for c in cells[bad]:
            d[c[0]:c[0] + 2, c[1]:c[1] + 2, c[2]:c[2] + 2] += 0.3 * float(np.min(pitch))
    V = (V - 1) * pitch + origin
    return V, F


def _euler(F: np.ndarray) -> int:
    """V - E + F: 2 for one ball-like closed surface."""
    e = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)
    return int(len(np.unique(F)) - len(e) + len(F))


def _clean(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One closed, consistently oriented surface (the largest), without degenerate triangles."""
    import trimesh

    m = trimesh.Trimesh(V, F, process=True)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        m = max(parts, key=lambda p: p.area)
    trimesh.repair.fix_normals(m)
    if m.volume < 0:
        m.invert()
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


# ------------------------------------------------------------------ the whole step

def prepare(path: str | Path, gauge: Gauge, *, height_cm: float | None = None, width_cm: float | None = None,
            smooth: str = "some", log=None) -> Prepared:
    """Load a model file and rebuild it for crochet (see the module notes)."""
    import trimesh

    from .paint3d import read_paint

    say = log or (lambda *_: None)
    say("reading the model")
    mesh = trimesh.load(path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("could not read a triangle mesh from the file")
    paint = read_paint(mesh)
    V0 = np.asarray(mesh.vertices, float)
    F0 = np.asarray(mesh.faces, np.int64)
    rot = Y_UP if Path(path).suffix.lower() in (".glb", ".gltf") else np.eye(3)  # glTF has y up
    V0 = V0 @ rot.T
    if paint is not None:
        paint.V = paint.V @ rot.T
    notes: list[str] = []
    c = V0.mean(axis=0)
    w, vec = np.linalg.eigh(np.cov((V0 - c).T))
    axes = vec[:, ::-1].T
    ext = np.ptp(V0 @ axes.T, axis=0)
    if height_cm:
        scale = height_cm / ext[0]
    elif width_cm:
        scale = width_cm / ext[1]
    else:
        scale = 1.0
        notes.append("no size given: mesh units were taken as cm")
    V = (V0 - c) * scale
    size = float(ext[0] * scale)
    sw = gauge.stitch_w_cm
    # cubes: small enough for thin parts, at most about 160 along the longest side
    pitch = max(size / 200, min(0.1, sw / 6))
    say("rebuilding the model for crochet")
    grid = voxelize(V, F0, pitch, gap=max(pitch, 0.15 * sw))  # parts a hair apart in the file
    grid, lost = keep_largest(grid)
    grid, mirror, plane = symmetrize(grid)
    if mirror is not None:
        notes.append(f"the model is the same on both sides ({'xyz'[mirror]} mirrored): it was made exactly so, "
                     "so the left and right parts come out alike")
    if lost > 0.02:
        notes.append(f"parts of the model that do not touch the rest were left out (about {100 * lost:.0f}% "
                     "of it): join them in a 3D tool, or make them separately")
    blur = SMOOTH[smooth] * sw
    detail = min(0.25, gauge.stitch_h_cm / 2)
    # thickening can make two parts that nearly touch grow into each other (paws side by side)
    # and leave a hole through the shape: then thicken less
    for extra, min_thick in ((0.5 * blur, MIN_TUBE * sw), (0.0, MIN_TUBE * sw), (0.0, 0.0)):
        g = thicken(grid, min_thick, extra=extra) if min_thick else grid
        Vn, Fn = rebuild(g, blur_cm=max(blur, 0.5 * pitch), mesh_pitch=max(pitch, 0.8 * detail))
        Vn, Fn = _clean(Vn, Fn)
        if _euler(Fn) == 2:
            break
    grid = g
    if smooth != "none":
        notes.append("details smaller than a stitch were smoothed away" if smooth == "some"
                     else "the model was smoothed strongly: only its main shapes are kept")
    if paint is not None:
        paint.V = (paint.V - c) * scale
    surf = Surface(Vn, Fn, list(notes), paint=paint)
    return Prepared(surf, (c, scale), (V, F0), grid, notes, rot, mirror=None if mirror is None else (mirror, plane))


def find_pieces(P: Prepared, gauge: Gauge, *, log=None):
    """Cut the prepared model into the pieces a crocheter would make (sets and returns
    ``P.split``): parts that stick out (legs, tail, ears) first, then the head if it sits on a
    clear neck, then anything else that still branches."""
    from .pieces3d import Piece, Split, genus, split_model

    say = log or (lambda *_: None)
    say("finding the parts to make separately")
    from .parts3d import whole_parts

    P.split = whole_parts(P, gauge, log=log)
    if P.split is not None:
        if P.mirror is not None:
            from .pieces3d import mirror_pairs

            mirror_pairs(P.split, *P.mirror, gauge, log=log)
        return P.split
    limbs = all_limbs(P.surf, P.grid, gauge)
    if not limbs and genus(P.surf) == 0:
        from .pieces3d import needs_split

        if not needs_split(P.surf, gauge):
            P.split = Split([Piece(P.surf, None, label="body")], [])
            return P.split
    P.split = split_model(P.surf, gauge, log=log, limbs=[(P.surf.V[l.tip], l.level, l.sure, l.radius)
                                                              for l in limbs])
    if P.mirror is not None:
        from .pieces3d import mirror_pairs

        mirror_pairs(P.split, *P.mirror, gauge, log=log)
    whole_body(P.split, P.grid, gauge, log=log)
    return P.split


# ------------------------------------------------------------------ the body without its parts

def whole_body(split, grid: Grid | None, gauge: Gauge, *, log=None, ratio: float = 0.55) -> bool:
    """Make the main piece the whole body the parts were stuck on, not what is left after cutting.

    A part is cut off where its rounds start to widen into the body, a few millimetres out from
    the body itself, so the cut leaves a stump; and where a part rests against the body, a scoop of
    the body goes with it. Smoothing over the hole softens a stump but cannot take it away, and a
    body with four of them comes out a potato. So the body is rebuilt in the model's volume: what
    is left when everything a ball as thick as ``ratio`` times the body takes away is put back,
    except around the parts that were cut off, where the body's own rounded shape is kept. Each
    part is then sewn on where it meets that body (``assembly3d`` makes it long enough to reach).

    ``grid``: the model drawn in small cubes (``prepare``); without one the model is drawn here.
    Returns whether the body was rebuilt (it is not when nothing was cut off it, or when the new
    body would differ from the old one away from the parts)."""
    from .mesh3d import closest_points, surface_distance
    from .pieces3d import Piece

    say = log or (lambda *_: None)
    main = next((i for i, p in enumerate(split.pieces) if p.tip is None), None)
    if main is None:
        return False
    sewn = [j for j in split.joins if j.parent == main]
    # a head's neck is the body's own shape (the shoulders run into it), not a stump to take away
    cut = [j for j in sewn if not getattr(j, "neck", False)]
    if not cut:
        return False
    body = split.pieces[main].surf
    w = gauge.stitch_w_cm
    if grid is None:
        allV = np.vstack([p.surf.V for p in split.pieces])
        size = float(np.ptp(allV, axis=0).max())
        pitch = max(size / 200, min(0.1, w / 6))
        whole = np.vstack([p.surf.V for p in split.pieces])
        faces, off = [], 0
        for p in split.pieces:
            faces.append(p.surf.F + off)
            off += len(p.surf.V)
        grid = keep_largest(voxelize(whole, np.vstack(faces), pitch, gap=pitch))[0]
    d_in = _edt(grid.inside, grid.pitch)
    r = ratio * float(d_in.max())
    core = (_edt(~(d_in >= r), grid.pitch) <= r) & grid.inside
    away = _edt(~core, grid.pitch)
    out = grid.inside & ~core & (away > 0.3 * r)
    lab, n = ndi.label(out)
    if n == 0:
        return False
    # the sticking-out parts that were cut off the body: those its parts' points lie in
    taken = np.zeros(n + 1, dtype=bool)
    for j in cut:
        child = split.pieces[j.child].surf
        keep = np.ones(len(child.V), dtype=bool)
        keep[split.pieces[j.child].cap] = False
        idx = grid.index(child.V[keep] - _vertex_normals(child)[keep] * grid.pitch)
        hits = np.bincount(lab[idx[:, 0], idx[:, 1], idx[:, 2]], minlength=n + 1)
        hits[0] = 0
        if hits.max() >= 10:
            taken[int(hits.argmax())] = True
    if not taken.any():
        return False
    near = _edt(~taken[lab], grid.pitch) <= 0.3 * r + grid.pitch
    inside = core | (grid.inside & ~near)
    for j in sewn:
        if getattr(j, "neck", False):  # the head itself is not part of the body, its neck is
            child = split.pieces[j.child].surf
            head = voxelize(child.V, child.F, grid.pitch, gap=grid.pitch)
            ijk = np.argwhere(head.inside)
            idx = grid.index(head.origin + (ijk + 0.5) * grid.pitch)
            inside[idx[:, 0], idx[:, 1], idx[:, 2]] = False
    lab2, n2 = ndi.label(inside)
    if n2 > 1:
        inside = lab2 == (np.bincount(lab2.ravel())[1:].argmax() + 1)
    detail = min(0.25, gauge.stitch_h_cm / 2)
    try:
        V, F = rebuild(Grid(inside, grid.origin, grid.pitch), blur_cm=0.5 * grid.pitch,
                       mesh_pitch=max(grid.pitch, 0.8 * detail))
        V, F = _clean(V, F)
    except Exception:
        return False
    if _euler(F) != 2:
        return False
    new = Surface(V, F, list(body.warnings), paint=body.paint)
    # away from the parts the body must stay as it was
    centres = np.array([j.loop.mean(axis=0) for j in sewn])
    reach = np.array([2.5 * np.linalg.norm(j.loop - j.loop.mean(axis=0), axis=1).mean() + r for j in sewn])
    far = (np.linalg.norm(body.V[:, None] - centres[None], axis=2) > reach[None]).all(axis=1)
    if far.sum() >= 0.05 * len(body.V):
        if float(surface_distance(body.V[far], new).mean()) > 0.5 * w:
            return False
    elif not 0.8 <= abs(new.volume) / max(abs(body.volume), 1e-9) <= 1.3:
        return False  # (parts all over it: at least keep its size)
    split.pieces[main] = Piece(new, None, label=split.pieces[main].label)
    for j in sewn:
        j.loop = closest_points(j.loop, new)[1]
    say(f"rebuilt the body as one whole shape under the {len(cut)} part(s) sewn onto it")
    return True


# ------------------------------------------------------------------ how fine the stitches must be

@dataclass(frozen=True)
class Detail:
    """What decides the stitch size: how big the model is and how thin its parts are."""

    longest_cm: float
    area_cm2: float
    thin_cm: float | None = None  # across the thinnest part that matters (a leg, a tail), if any


def part_thickness(grid: Grid, *, ratio: float = 0.55, min_share: float = 0.004) -> list[tuple[float, float]]:
    """(thickness in cm, share of the volume) of each part that sticks out and is clearly thinner
    than the body: what opening the shape with a ball of ``ratio`` times its thickness takes away.
    Thickness is twice the usual distance from the part's middle line to its surface."""
    d = _edt(grid.inside, grid.pitch)
    r = ratio * float(d.max())
    core = (_edt(~(d >= r), grid.pitch) <= r) & grid.inside
    away = _edt(~core, grid.pitch)
    lab, n = ndi.label(grid.inside & ~core & (away > 0.3 * r))  # without the rind along the core's edges
    if n == 0:
        return []
    ids = np.arange(1, n + 1)
    share = np.bincount(lab.ravel(), minlength=n + 1)[1:] / max(int(grid.inside.sum()), 1)
    reach = ndi.maximum(away, lab, index=ids)
    ridge = (d >= ndi.maximum_filter(d, size=3)) & (lab > 0)  # the middle line
    out = []
    for k in ids:
        if share[k - 1] < min_share or reach[k - 1] < 0.6 * r:
            continue
        mid = d[ridge & (lab == k)]
        if len(mid):
            # weighted towards the thicker cubes of the line: the tip's are thin for any part
            out.append((2 * float(np.average(mid, weights=mid)), float(share[k - 1])))
    return out


def detail_of(V: np.ndarray, F: np.ndarray) -> Detail:
    """Measure a model in cm (any mesh: parts may be loose or overlap)."""
    c = V.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((V - c).T))
    longest = float(np.ptp((V - c) @ vec, axis=0).max())
    pitch = longest / 110
    grid, _ = keep_largest(voxelize(V, F, pitch, gap=1.5 * pitch))
    parts = part_thickness(grid)
    # the surface: cubes on the edge, each worth a little more than one face when it is slanted
    edge = grid.inside & ~ndi.binary_erosion(grid.inside)
    area = float(edge.sum()) * pitch ** 2 * 1.2
    return Detail(longest, area, min((t for t, _ in parts), default=None))


@lru_cache(maxsize=8)
def _file_detail(path: str, stamp: float, height_cm: float | None, width_cm: float | None) -> Detail:
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("could not read a triangle mesh from the file")
    V = np.asarray(mesh.vertices, float)
    c = V.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((V - c).T))
    ext = np.sort(np.ptp((V - c) @ vec, axis=0))[::-1]
    scale = height_cm / ext[0] if height_cm else width_cm / ext[1] if width_cm else 1.0
    return detail_of((V - c) * scale, np.asarray(mesh.faces, np.int64))


def model_detail(path: str | Path, *, height_cm: float | None = None, width_cm: float | None = None) -> Detail:
    """Measure a model file at the size it will be made (remembered for the file)."""
    p = Path(path)
    return _file_detail(str(p), p.stat().st_mtime, height_cm, width_cm)


# ------------------------------------------------------------------ parts that stick out

@dataclass
class Limb:
    tip: int  # vertex of the surface at the far end
    level: float  # distance (cm, along the surface from the tip) at which it meets the rest
    volume: float  # cm^3
    verts: np.ndarray  # the surface's vertices on it
    sure: bool = True  # False: small next to the rest, so only a part if it is big enough to crochet
    short: bool = False  # it sticks out no further than the corner of a box might
    radius: float = 0.0  # cm: half its thickness, where it is thickest
    reach: float = 0.0  # cm: how far it sticks out of the rest
    ratio: float = 0.55  # the ball it was found with, as a share of the body's thickness


def limb_parts(surf: Surface, grid: Grid, gauge: Gauge, *, ratio: float = 0.55) -> list[Limb]:
    """Parts that stick out and are clearly thinner than the main body (legs, tail, ears):
    what an opening with a ball of ``ratio`` times the body's thickness takes away. Each is
    given by its tip and where, measured from the tip, it meets the rest."""
    from .geodesic3d import GeoTarget

    d_in = _edt(grid.inside, grid.pitch)
    R = float(d_in.max())
    r = ratio * R
    core = _edt(~(d_in >= r), grid.pitch) <= r
    core &= grid.inside
    d_core = _edt(~core, grid.pitch)  # how far each cube is from the core
    # what the opening took away, without the thin rind it leaves along the core's edges (that
    # rind would join a leg to the belly)
    rest = grid.inside & ~core & (d_core > 0.3 * r)
    lab, n = ndi.label(rest)
    if n == 0:
        return []
    vox = grid.pitch ** 3
    # a vertex sits on the surface, half in and half out of the grid: look one cube inwards
    vi = grid.index(surf.V - _vertex_normals(surf) * grid.pitch)
    vlab = lab[vi[:, 0], vi[:, 1], vi[:, 2]]
    vcore = d_core[vi[:, 0], vi[:, 1], vi[:, 2]]
    core_lab, _ = ndi.label(core)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    reach = ndi.maximum(d_core, lab, index=np.arange(1, n + 1))
    thick = ndi.maximum(d_in, lab, index=np.arange(1, n + 1))
    min_vol = (1.5 * gauge.stitch_w_cm) ** 3  # an ear: a magic ring and a round or two
    grow = int(np.ceil(0.3 * r / grid.pitch)) + 2
    out = []
    for k in range(1, n + 1):
        if sizes[k] * vox < min_vol or reach[k - 1] < 0.6 * r:
            continue  # too small, or does not stick out
        comp = lab == k
        # which core parts it touches: a limb touches exactly one (a neck touches two)
        touch = ndi.binary_dilation(comp, iterations=grow) & core
        if len(np.unique(core_lab[touch])) != 1:
            continue
        verts = np.nonzero(vlab == k)[0]
        if len(verts) < 10:
            continue
        # where it meets the rest: its points closest to the core
        base = verts[vcore[verts] <= np.percentile(vcore[verts], 15)]
        # its tip: of the points that stick out furthest, the one furthest from where it meets
        # the rest (the end of a paw, not the side of it that touches the other paw)
        outer = verts[vcore[verts] >= 0.8 * vcore[verts].max()]
        tip = int(outer[np.argmax(np.linalg.norm(surf.V[outer] - surf.V[base].mean(axis=0), axis=1))])
        t = GeoTarget(surf, tip, gauge)
        level = float(np.median(t.phi[base]))
        out.append(Limb(tip, level, float(sizes[k] * vox), verts, short=bool(reach[k - 1] < CORNER * r),
                        radius=float(thick[k - 1]), reach=float(reach[k - 1]), ratio=ratio))
    return out


def all_limbs(surf: Surface, grid: Grid, gauge: Gauge) -> list[Limb]:
    """The parts that are thin next to the body, then those that are small next to what they are on
    (ears on a big head), smallest first."""
    small = [limb for limb in limb_parts(surf, grid, gauge, ratio=0.3) if not limb.short]
    sticks_out = np.zeros(len(surf.V), dtype=bool)
    for limb in small:
        sticks_out[limb.verts] = True
    # a short one (an ear) has to stick out next to a smaller ball too, or it is only the corner of
    # a box or an animal's nose
    out = [limb for limb in limb_parts(surf, grid, gauge) if not limb.short or sticks_out[limb.verts].any()]
    taken = np.zeros(len(surf.V), dtype=bool)
    for limb in out:
        taken[limb.verts] = True
    for limb in small:
        if taken[limb.verts].mean() < 0.1:  # not just the thin end of a leg that was already found
            limb.sure = False
            out.append(limb)
    return sorted(out, key=lambda limb: limb.volume)


def _vertex_normals(surf: Surface) -> np.ndarray:
    V, F = surf.V, surf.F
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for i in range(3):
        np.add.at(n, F[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
