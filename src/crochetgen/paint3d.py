"""Colours of a 3D model on the stitches of its pattern.

A model file can carry colour per vertex, per face, or as a texture picture wrapped over it.
Each stitch takes the colour of the model where the stitch sits (its planned position on the
model surface; for a texture, the exact point of the picture there). The stitch colours are
then reduced to a few yarns (OKLab k-means, or the nearest of a given yarn list), cleaned up
(no lone stitches of a colour inside a round), and written as ``[A]`` / ``[B]`` colour changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .chart2d import Yarn
from .color import color_name, delta_e, kmeans, oklab_to_rgb8, rgb8_to_oklab, to_hex
from .compress import compress
from .mesh3d import Surface, closest_points
from .pattern import Op, Pattern, Row, RowKind


@dataclass
class Paint:
    """The model's colours, on its own triangles (same coordinates as the surface, cm)."""

    V: np.ndarray
    F: np.ndarray
    kind: str  # "vertex", "face" or "texture"
    vertex_rgb: np.ndarray | None = None
    face_rgb: np.ndarray | None = None
    uv: np.ndarray | None = None
    image: np.ndarray | None = None  # (h, w, 3) uint8
    _surf: Surface | None = field(default=None, repr=False)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_surf"] = None
        return state

    def colors_at(self, points: np.ndarray) -> np.ndarray:
        """(n, 3) uint8 colours of the model at (or nearest to) each point."""
        if self._surf is None:
            self._surf = Surface(self.V, self.F)
        _, q, f = closest_points(np.asarray(points, float), self._surf, return_face=True)
        if self.kind == "face":
            return self.face_rgb[f]
        tri = self.F[f]
        a, b, c = (self.V[tri[:, i]] for i in range(3))
        bary = _barycentric(q, a, b, c)
        if self.kind == "vertex":
            if len(np.unique(self.vertex_rgb, axis=0)) <= 16:  # colour regions: no blends at their edges
                return self.vertex_rgb[tri[np.arange(len(tri)), np.argmax(bary, axis=1)]]
            rgb = np.einsum("ni,nik->nk", bary, self.vertex_rgb[tri].astype(float))
            return np.clip(np.round(rgb), 0, 255).astype(np.uint8)
        uv = np.einsum("ni,nik->nk", bary, self.uv[tri])
        h, w = self.image.shape[:2]
        x = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1)
        y = np.clip((1 - uv[:, 1] % 1.0) * (h - 1), 0, h - 1)  # texture v runs up
        return self.image[np.round(y).astype(int), np.round(x).astype(int)]


def _barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-300)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    out = np.column_stack([1 - v - w, v, w])
    return np.clip(out, 0, 1) / np.maximum(np.clip(out, 0, 1).sum(axis=1, keepdims=True), 1e-12)


def read_paint(mesh) -> Paint | None:
    """The colours of a loaded trimesh mesh (file coordinates), or None if it has none (or
    only one colour)."""
    vis = getattr(mesh, "visual", None)
    if vis is None:
        return None
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces, np.int64)
    kind = getattr(vis, "kind", None)
    if kind == "texture":
        mat = getattr(vis, "material", None)
        img = getattr(mat, "image", None) if mat is not None else None
        if img is None:
            img = getattr(mat, "baseColorTexture", None) if mat is not None else None
        uv = getattr(vis, "uv", None)
        if img is not None and uv is not None and len(uv) == len(V):
            arr = np.asarray(img.convert("RGB"))
            if arr.reshape(-1, 3).std(axis=0).max() < 1.0:
                return None
            return Paint(V, F, "texture", uv=np.asarray(uv, float), image=arr)
        try:
            vis = vis.to_color()
            kind = vis.kind
        except Exception:
            return None
    if kind == "vertex":
        rgb = np.asarray(vis.vertex_colors)[:, :3].astype(np.uint8)
        if len(np.unique(rgb, axis=0)) < 2:
            return None
        return Paint(V, F, "vertex", vertex_rgb=rgb)
    if kind == "face":
        rgb = np.asarray(vis.face_colors)[:, :3].astype(np.uint8)
        if len(np.unique(rgb, axis=0)) < 2:
            return None
        return Paint(V, F, "face", face_rgb=rgb)
    return None


# ------------------------------------------------------------------ yarn colours for the stitches

@dataclass
class Palette:
    letters: list[str]
    rgb: np.ndarray  # (k, 3) uint8
    names: list[str]

    def header(self) -> dict[str, str]:
        return {L: (n if n else to_hex(c)) for L, n, c in zip(self.letters, self.names, self.rgb)}


def choose_palette(rgb: np.ndarray, n_colors: int | None = None, yarns: list[Yarn] | None = None,
                   max_auto: int = 6, tol: float = 0.05) -> tuple[Palette, np.ndarray]:
    """Yarn colours for these stitch colours, and each stitch's yarn (index). With ``yarns``,
    the closest of them (at most ``n_colors``); otherwise k-means in OKLab with ``n_colors``, or
    the fewest colours (up to ``max_auto``) that leave every stitch within ``tol`` of its yarn."""
    lab = rgb8_to_oklab(np.asarray(rgb, float))
    if yarns:
        ylab = rgb8_to_oklab(np.array([y.rgb for y in yarns], float))
        d = np.linalg.norm(lab[:, None] - ylab[None], axis=2)
        lab_idx = np.argmin(d, axis=1)
        used = np.unique(lab_idx)
        if n_colors and len(used) > n_colors:  # the n yarns that match all the stitches best
            from .chart2d import _best_subset

            keep = np.array(_best_subset(d ** 2, n_colors))
            lab_idx = keep[np.argmin(d[:, keep], axis=1)]
            used = np.unique(lab_idx)
        order = sorted(used, key=lambda i: -(lab_idx == i).sum())
        remap = {int(o): j for j, o in enumerate(order)}
        labels = np.array([remap[int(i)] for i in lab_idx])
        pal = Palette([chr(65 + j) for j in range(len(order))], np.array([yarns[o].rgb for o in order], np.uint8),
                      [yarns[o].name for o in order])
        return pal, labels
    if n_colors:
        centres, labels = kmeans(lab, n_colors)
    else:
        for k in range(1, max_auto + 1):
            centres, labels = kmeans(lab, k)
            if np.percentile(np.linalg.norm(lab - centres[labels], axis=1), 95) < tol:
                break
    # most used first: A is the main colour
    order = np.argsort(-np.bincount(labels, minlength=len(centres)))
    order = [o for o in order if (labels == o).any()]
    remap = {int(o): j for j, o in enumerate(order)}
    labels = np.array([remap[int(i)] for i in labels])
    rgb_c = oklab_to_rgb8(np.asarray(centres)[order])
    names = [f"{color_name(c)} ({to_hex(c)})" for c in rgb_c]
    return Palette([chr(65 + j) for j in range(len(order))], rgb_c, names), labels


def clean_rounds(labels: list[np.ndarray], min_run: int = 2) -> list[np.ndarray]:
    """Within each round (a loop), merge runs shorter than ``min_run`` into a neighbour."""
    out = []
    for lab in labels:
        lab = lab.copy()
        n = len(lab)
        if n < 3 or len(np.unique(lab)) == 1:
            out.append(lab)
            continue
        for _ in range(3):
            changed = False
            # runs around the loop
            starts = [i for i in range(n) if lab[i] != lab[i - 1]]
            if not starts:
                break
            for si, s in enumerate(starts):
                e = starts[(si + 1) % len(starts)]
                length = (e - s) % n or n
                if length < min_run:
                    prev = lab[(s - 1) % n]
                    nxt = lab[e % n]
                    fill = prev if prev == nxt or length == 1 else nxt
                    for k in range(length):
                        lab[(s + k) % n] = fill
                    changed = True
            if not changed:
                break
        out.append(lab)
    # rounds that only move from one band colour to the next (all X before them, all Y after,
    # only X and Y in them) are each worked in their main colour: stripes change at a round's start
    uniform = [len(np.unique(x)) == 1 for x in out]
    r = 1
    while r < len(out) - 1:
        if uniform[r] or not uniform[r - 1]:
            r += 1
            continue
        e = r
        while e < len(out) and not uniform[e]:
            e += 1
        if e < len(out):
            x, y = int(out[r - 1][0]), int(out[e][0])
            if x != y and all(set(np.unique(out[k]).tolist()) <= {x, y} for k in range(r, e)):
                for k in range(r, e):
                    out[k] = np.full(len(out[k]), np.bincount(out[k]).argmax())
        r = e + 1
    return out


# ------------------------------------------------------------------ writing the colours into the pattern

def made_per_key(key: str) -> int:
    from .stitches import spec

    return spec(key).produces


def colored_pattern(pattern: Pattern, keys: list[list[str]], labels: list[np.ndarray], palette: Palette) -> Pattern:
    """The same pattern with colour changes: round 1 (the ring) in its main colour, then each
    stitch in the colour of the first stitch it makes."""
    letters = palette.letters
    first = labels[0]
    ring_color = letters[int(np.bincount(first).argmax())]
    old = pattern.rows
    if old[0].kind is RowKind.OVAL:  # round 1 round the chain, in its main colour
        first_op = old[0].items[0]
        rows = [Row(RowKind.OVAL, (Op(first_op.stitch, first_op.count, ring_color),) + old[0].items[1:],
                    old[0].stated_count, old[0].chain, old[0].note)]
    else:
        rows = [Row(RowKind.MAGIC_RING, (Op("sc", old[0].stated_count, ring_color),), old[0].stated_count,
                    old[0].chain, old[0].note)]
    current = ring_color
    for r, (ks, lab) in enumerate(zip(keys, labels[1:]), start=1):
        tokens = []
        j = 0
        for k in ks:
            c = letters[int(lab[min(j, len(lab) - 1)])]
            tokens.append((k, c if c != current else None))
            current = c
            j += made_per_key(k)
        o = old[r]
        rows.append(Row(RowKind.ROUND, compress(tokens), o.stated_count, o.chain, o.note))
    return Pattern(rows, name=pattern.name, terms=pattern.terms, colors=palette.header())


def stitch_colors(points: list[np.ndarray], paint: Paint) -> list[np.ndarray]:
    allp = np.vstack(points)
    rgb = paint.colors_at(allp)
    out, i = [], 0
    for P in points:
        out.append(rgb[i:i + len(P)])
        i += len(P)
    return out


def color_summary(labels: list[list[np.ndarray]], palette: Palette, counts: list[int] | None = None) -> list[str]:
    """One line per yarn: stitches and share (``labels``: per piece, per round; ``counts``: how
    many of each piece are made)."""
    counts = counts or [1] * len(labels)
    flat = np.concatenate([np.tile(np.concatenate(p), c) for p, c in zip(labels, counts)])
    lines = []
    for j, L in enumerate(palette.letters):
        n = int((flat == j).sum())
        name = palette.names[j] or to_hex(palette.rgb[j])
        lines.append(f"  {L} = {name}: {n} stitches ({100 * n / max(len(flat), 1):.0f}%)")
    return lines


def color_error(rgb: list[np.ndarray], labels: list[np.ndarray], palette: Palette) -> float:
    """Mean colour difference (OKLab) between the model's colour at each stitch and its yarn."""
    a = rgb8_to_oklab(np.vstack(rgb).astype(float))
    b = rgb8_to_oklab(palette.rgb[np.concatenate(labels)].astype(float))
    return float(delta_e(a, b).mean())


@dataclass
class Painted:
    palette: Palette
    labels: list[list[np.ndarray]]  # per piece, per round: yarn index of each stitch
    rgb: list[list[np.ndarray]]  # per piece, per round: the model's colour at each stitch
    error: float  # mean colour difference between the model and the yarns (OKLab)


def paint_results(geos: list, paint: Paint, *, n_colors: int | None = None, yarns: list[Yarn] | None = None,
                  min_run: int = 2) -> Painted:
    """Colour the stitches of one or more pieces (GeoResults on surfaces in the model's
    coordinates) with one shared set of yarns, and rewrite their patterns with colour changes."""
    rgb = [stitch_colors(g.plan.points, paint) for g in geos]
    flat = np.vstack([np.vstack(r) for r in rgb])
    pal, lab_flat = choose_palette(flat, n_colors, yarns)
    labels, i = [], 0
    for r in rgb:
        per = []
        for x in r:
            per.append(lab_flat[i:i + len(x)])
            i += len(x)
        labels.append(clean_rounds(per, min_run))
    for g, lab in zip(geos, labels):
        g.pattern = colored_pattern(g.pattern, g.plan.keys, lab, pal)
    err = color_error([np.vstack(r) for r in rgb], [np.concatenate(l) for l in labels], pal)
    return Painted(pal, labels, rgb, err)


def color_report(p: Painted, counts: list[int] | None = None) -> list[str]:
    lines = ["Colours (from the model, all pieces):"] + color_summary(p.labels, p.palette, counts)
    lines.append(f"  colour match: mean difference {p.error:.1f} between the model and the yarns "
                 "(delta E in OKLab x100; under 5 is hard to see)")
    return lines


def color_changes(points: list[np.ndarray], paint: Paint, palette: Palette) -> float:
    """Colour changes per round if the stitches at ``points`` took the nearest of ``palette``:
    rounds that each stay one colour are easiest to crochet."""
    rgb = paint.colors_at(np.vstack(points))
    lab = rgb8_to_oklab(rgb.astype(float))
    plab = rgb8_to_oklab(palette.rgb.astype(float))
    idx = np.argmin(np.linalg.norm(lab[:, None] - plab[None], axis=2), axis=1)
    per, i = [], 0
    for P in points:
        per.append(idx[i:i + len(P)])
        i += len(P)
    per = clean_rounds(per)
    return float(np.mean([np.count_nonzero(r != np.roll(r, 1)) for r in per]))


def model_palette(paint: Paint, n_colors: int | None = None, yarns: list[Yarn] | None = None,
                  n: int = 4000) -> Palette:
    """The yarn colours for the whole model (from points spread over its surface)."""
    surf = Surface(paint.V, paint.F)
    pts = surf.sample(n, seed=5)
    pal, _ = choose_palette(paint.colors_at(pts), n_colors, yarns)
    return pal


def region_centres(surf: Surface, paint: Paint, palette: Palette, max_n: int = 4) -> list[int]:
    """For each colour region (largest first), the vertex deepest inside it: good start points,
    because rounds around them follow the region's edge."""
    lab = rgb8_to_oklab(paint.colors_at(surf.V).astype(float))
    plab = rgb8_to_oklab(palette.rgb.astype(float))
    idx = np.argmin(np.linalg.norm(lab[:, None] - plab[None], axis=2), axis=1)
    F = surf.F
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    diff = idx[e[:, 0]] != idx[e[:, 1]]
    edge_v = np.unique(e[diff].ravel())
    if len(edge_v) == 0:
        return []
    d = surf.geodesic(edge_v.tolist())
    out = []
    for j in np.argsort(-np.bincount(idx, minlength=len(palette.letters))):
        m = idx == j
        if m.sum() < 0.01 * len(idx):
            continue
        v = int(np.flatnonzero(m)[np.argmax(d[m])])
        out.append(v)
        if len(out) >= max_n:
            break
    return out
