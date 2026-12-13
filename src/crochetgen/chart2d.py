"""Image to colour chart: the shared first half of every 2D technique.

**Size from gauge** comes first. A stitch is rarely square (single crochet is usually a bit
wider than tall). The grid is sized so the *finished fabric* has the picture's proportions:
columns x stitch width and rows x stitch height.

Then the two kinds of picture go their own way:

* **Drawings** (``drawing2d``) are sorted into yarn colours at the picture's full sharpness, so
  areas and lines stay whole, and only then turned into stitches.
* **Photos** have shading instead of lines: each stitch takes the true average colour of its part
  of the picture (in linear light; averaging gamma-encoded RGB, as most tools do, makes edges
  too dark), the colours are reduced in OKLab (perceptually even), and lone stitches and short
  runs that are tedious to work are merged into the neighbouring colour closest to the picture.

In both, the colours are picked by ``salient_palette``, freely or from the crocheter's own yarns,
and the chart is scored on how far each stitch's yarn is from the picture (delta E).
"""

from __future__ import annotations

import string
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import drawing2d
from .color import (color_name, delta_e, kmeans, linear_to_oklab, oklab_to_linear, oklab_to_rgb8, parse_hex,
                    rgb8_to_oklab, srgb_to_linear, to_hex)


@dataclass(frozen=True)
class Gauge:
    """Stitches and rows in 10 cm, measured on a swatch. Starting defaults are typical, not exact."""

    stitches_per_10cm: float
    rows_per_10cm: float

    @property
    def stitch_w_cm(self) -> float:
        return 10.0 / self.stitches_per_10cm

    @property
    def stitch_h_cm(self) -> float:
        return 10.0 / self.rows_per_10cm

    @staticmethod
    def parse(s: str) -> "Gauge":
        """'16x18' -> 16 stitches and 18 rows per 10 cm."""
        a, _, b = s.lower().partition("x")
        return Gauge(float(a), float(b or a))


# Starting points only; the crocheter's swatch should replace them.
DEFAULT_GAUGE = {
    "graphgan": Gauge(16, 18),  # sc, worsted on ~5 mm hook: a bit wider than tall
    "c2c": Gauge(5, 5),  # one tile ~2 cm square, worsted on ~5 mm hook
}


@dataclass(frozen=True)
class Yarn:
    name: str
    rgb: tuple[int, int, int]

    @staticmethod
    def parse_list(text: str) -> list["Yarn"]:
        """Lines like ``Cream #f3ead8`` or ``#f3ead8`` (blank lines and # comments ignored)."""
        out = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            parts = line.split()
            hexes = [p for p in parts if p.startswith("#") and len(p) in (4, 7)]
            if not hexes:
                raise ValueError(f"no #rrggbb colour on yarn line: {line!r}")
            name = " ".join(p for p in parts if p not in hexes) or hexes[0]
            out.append(Yarn(name, parse_hex(hexes[0])))
        return out


@dataclass(frozen=True)
class PaletteColor:
    letter: str
    rgb: tuple[int, int, int]
    name: str

    @property
    def hex(self) -> str:
        return to_hex(self.rgb)


@dataclass
class Chart:
    """A colour grid. ``grid[0]`` is the TOP row of the picture; ``grid[-1]`` the bottom."""

    grid: np.ndarray  # (rows, cols) int indices into palette
    palette: list[PaletteColor]
    gauge: Gauge
    # (rows, cols, 3) the picture's colour for each stitch: in a photo the average of its part of
    # the picture, in a drawing the colour of the area or line the stitch belongs to
    target_lab: np.ndarray = field(repr=False)
    # Smooth edges (see edges2d): where each row boundary sits, in thirds of a row, BOTTOM first,
    # shape (rows+1, cols). None: plain rows of one stitch height.
    edge_offsets: np.ndarray | None = field(default=None, repr=False)
    # Smooth edges: colour error against the picture at a third of a row, without and with them.
    edge_error: tuple[float, float] | None = None
    areas: bool = False  # made as a drawing (drawing2d): every stitch stands for one area or line
    # Drawings with lines: how wide the lines are in stitches, in the picture and in the chart ...
    line_width: tuple[float, int] | None = None
    # (0: too thin for this chart, left out) ...
    # ... and the places where colour runs across a line (row, col, row, col; top row 0).
    leaks: list[tuple[int, int, int, int]] = field(default_factory=list, repr=False)
    # Kept so a chart recoloured by hand can be judged again (recolor2d): the picture at a third
    # of a row (smooth edges), and the picture's lines with the letter of the yarn they are in.
    edge_target: np.ndarray | None = field(default=None, repr=False)
    lines: object = field(default=None, repr=False)
    ink_letter: str | None = None

    @property
    def rows(self) -> int:
        return int(self.grid.shape[0])

    @property
    def cols(self) -> int:
        return int(self.grid.shape[1])

    @property
    def size_cm(self) -> tuple[float, float]:
        return self.cols * self.gauge.stitch_w_cm, self.rows * self.gauge.stitch_h_cm

    def letters(self) -> np.ndarray:
        return np.array([p.letter for p in self.palette])[self.grid]

    @property
    def smooth_edges(self) -> bool:
        return self.edge_offsets is not None

    def stitch_keys(self, base: str = "sc") -> np.ndarray:
        """Stitch per cell (top row first): ``base`` everywhere, or with smooth edges
        'hdc' rows with 'sc' (shorter) and 'dc' (taller) along outlines."""
        if self.edge_offsets is None:
            return np.full(self.grid.shape, base, dtype=object)
        from .edges2d import stitch_keys
        return stitch_keys(self.edge_offsets)

    def counts(self) -> dict[str, int]:
        c = np.bincount(self.grid.ravel(), minlength=len(self.palette))
        return {p.letter: int(n) for p, n in zip(self.palette, c)}

    def color_changes(self) -> int:
        """Colour changes within rows (each one is a yarn swap for the crocheter)."""
        return int((self.grid[:, 1:] != self.grid[:, :-1]).sum())

    def accuracy(self) -> dict[str, float]:
        """delta E between each stitch's yarn and the picture's colour for it (``target_lab``)."""
        lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in self.palette])
        de = delta_e(lab[self.grid], self.target_lab)
        return {"mean": float(de.mean()), "p95": float(np.percentile(de, 95)), "max": float(de.max())}


# ------------------------------------------------------------------ pipeline

def load_image(path: str | Path, background: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """RGB uint8 array; transparency is filled with ``background``; phone photo rotation applied."""
    im = ImageOps.exif_transpose(Image.open(path))
    im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, background + (255,))
    return np.asarray(Image.alpha_composite(bg, im).convert("RGB"))


def grid_size(image_shape: tuple[int, int], gauge: Gauge, *, cols: int | None = None,
              width_cm: float | None = None, rows: int | None = None,
              height_cm: float | None = None) -> tuple[int, int]:
    """(rows, cols) so the finished piece keeps the picture's proportions at this gauge."""
    h_px, w_px = image_shape[:2]
    aspect = h_px / w_px  # height / width of the finished piece
    if cols is None and width_cm is not None:
        cols = max(1, round(width_cm / gauge.stitch_w_cm))
    if rows is None and height_cm is not None:
        rows = max(1, round(height_cm / gauge.stitch_h_cm))
    if cols is None and rows is None:
        raise ValueError("give a width or height (in stitches or cm)")
    if cols is None:
        cols = max(1, round(rows * gauge.stitch_h_cm / aspect / gauge.stitch_w_cm))
    if rows is None:
        rows = max(1, round(cols * gauge.stitch_w_cm * aspect / gauge.stitch_h_cm))
    return rows, cols


def _box(arr: np.ndarray, rows: int, cols: int) -> np.ndarray:
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(arr[..., i], dtype=np.float32))
                        .resize((cols, rows), Image.Resampling.BOX)) for i in range(arr.shape[-1])]
    return np.stack(chans, axis=-1).astype(np.float64)


def cell_average_lab(rgb8: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Average colour of each cell in linear light, returned in OKLab, shape (rows, cols, 3)."""
    lin = srgb_to_linear(rgb8.astype(np.float64) / 255.0)
    return linear_to_oklab(_box(lin, rows, cols))


def fine_lab(rgb8: np.ndarray, rows: int, cols: int, sub: int = 4) -> np.ndarray:
    """The picture in OKLab on a grid ``sub`` times finer than the chart, (rows*sub, cols*sub, 3)."""
    lin = srgb_to_linear(rgb8.astype(np.float64) / 255.0)
    return linear_to_oklab(_box(lin, rows * sub, cols * sub))


def cell_spread(rgb8: np.ndarray, rows: int, cols: int, sub: int = 4, fine: np.ndarray | None = None) -> np.ndarray:
    """How mixed each cell is: RMS OKLab distance of its parts from the cell mean, (rows, cols).

    Cells on a boundary between two colours average to an in-between colour that
    is not really in the picture; a high spread flags them so colour choice does
    not waste a yarn on edge blends.
    """
    fine = fine_lab(rgb8, rows, cols, sub) if fine is None else fine
    mean = _box(fine, rows, cols)
    sq = _box(fine ** 2, rows, cols)
    return np.sqrt(np.clip((sq - mean ** 2).sum(-1), 0, None))


# Beyond about this OKLab distance a colour is simply "wrong" for a part of a stitch:
# being further wrong does not make it look worse (used by edges2d).
MISMATCH = 0.08


@dataclass(frozen=True)
class PictureStyle:
    """How colours are chosen and placed; pick the one that matches the picture.

    ``drawing`` (cartoons, illustrations, logos, tarot cards): flat areas and outlines.
    Every clearly different colour gets a yarn even if it covers little of the picture, and
    hue differences count 1.5 times. Areas and lines are found in the picture itself and then
    turned into stitches as a whole, so colours stay inside the lines (see ``drawing2d``).

    ``photo`` (photographs, paintings): smooth shading. Colours follow how much of the
    picture they cover a little more, hue and lightness count the same (shading levels
    matter), and each stitch takes the colour nearest its average, which keeps soft
    gradients soft. Small distinct colours are still kept, just less eagerly.

    ``separation`` keeps colours apart that would read as the same yarn: about 5 delta E in a
    drawing, where a second, nearly equal shade is only a nuisance, and less in a photo, where
    close shades next to each other make the shading.
    """

    name: str
    area_power: float  # importance of a colour cluster ~ area ** area_power
    chroma_weight: float  # how much more a hue/saturation difference counts than lightness
    separation: float  # two chosen colours are at least this far apart (salience distance)
    areas: bool  # flat areas and lines (drawing2d) instead of shading


STYLES = {
    "drawing": PictureStyle("drawing", 0.5, 1.5, 0.05, True),
    "photo": PictureStyle("photo", 0.75, 1.0, 0.035, False),
}
DEFAULT_STYLE = "drawing"


def picture_style(style: "str | PictureStyle | None") -> PictureStyle:
    if isinstance(style, PictureStyle):
        return style
    try:
        return STYLES[style or DEFAULT_STYLE]
    except KeyError as exc:
        raise ValueError(f"picture style must be one of {tuple(STYLES)}") from exc


def choose_colors(points: np.ndarray, weights: np.ndarray, n_colors: int | None, yarns: list[Yarn] | None = None,
                  seed: int = 0, style: "str | PictureStyle | None" = None) -> list[tuple[tuple[int, int, int], str]]:
    """The yarn colours for these picture colours (OKLab, with how much each counts): [(rgb, name)].

    Colours are chosen so that every *distinct* colour in the picture is covered, not
    only the ones that fill the most area (see ``salient_palette``); with ``yarns`` they
    are chosen from that list."""
    if yarns:
        ylab = np.array([rgb8_to_oklab(np.array(y.rgb)) for y in yarns])
        k = len(yarns) if not n_colors or n_colors >= len(yarns) else n_colors
        _, chosen = salient_palette(points, weights, k, candidates=ylab, seed=seed, style=style)
        return [(yarns[i].rgb, yarns[i].name) for i in chosen]
    if not n_colors:
        raise ValueError("give a number of colours or a yarn list")
    centres, _ = salient_palette(points, weights, n_colors, seed=seed, style=style)
    rgbs = [tuple(int(v) for v in oklab_to_rgb8(c)) for c in centres]
    return [(rgb, f"{color_name(rgb)} ({to_hex(rgb)})") for rgb in rgbs]


# A colour patch covering at least this share of the picture counts as a feature in its own
# right (an eye, a cape, a logo) and is weighed by how *distinct* it is, not only by its size.
# Smaller specks (noise, stray pixels) count only by their size.
SALIENT_SHARE = 0.004
# A free colour must cover at least this share of the picture's even (unmixed) stitches.
MIN_SHARE = 0.002
# A free colour used for a smaller share of the stitches than this goes when another chosen colour
# is close to it.
FEW_STITCHES = 0.001
# Clusters closer than this (in the salience distance) count as one area when weighing them.
NEIGHBOURHOOD = 0.06
# More different colours than this are first grouped a little coarser, to keep it fast.
MAX_CLUSTER_POINTS = 6000
# Saturated colours catch the eye: a colour 0.1 OKLab chroma (a clear red, orange or blue)
# away from grey counts this much extra, on top of its area.
VIVID = 0.5


# Yarn in normal light never looks darker than this share of white: the fibres scatter some
# light of their own, so a black and a nearly black yarn look the same.
YARN_VEIL = 0.02


def _as_yarn(lab: np.ndarray) -> np.ndarray:
    """OKLab colours as they look in yarn: near-blacks move together, others hardly change."""
    return linear_to_oklab(np.clip(oklab_to_linear(lab), 0, None) * (1 - YARN_VEIL) + YARN_VEIL)


def _salience_distance(a: np.ndarray, b: np.ndarray, chroma_weight: float) -> np.ndarray:
    """Distance between colours as yarn (OKLab), with hue/saturation differences scaled by
    ``chroma_weight``, shape (len(a), len(b))."""
    diff = _as_yarn(a)[:, None, :] - _as_yarn(b)[None]
    return np.sqrt(diff[..., 0] ** 2 + chroma_weight ** 2 * (diff[..., 1] ** 2 + diff[..., 2] ** 2))


def salient_palette(points: np.ndarray, weights: np.ndarray, k: int, *,
                    candidates: np.ndarray | None = None, seed: int = 0,
                    style: "str | PictureStyle | None" = None) -> tuple[np.ndarray, list[int]]:
    """Pick ``k`` colours that look right to the eye. Returns (colours in OKLab, indices).

    Plain k-means minimises *squared error per stitch*, so large areas with gentle
    shading (a sky, a white horse) win several near-identical shades while a small but
    clearly different colour (a red cape) is merged into a muddy in-between. People
    see it the other way round: a missing hue is far more noticeable than a missing
    shade. So:

    1. Group the picture's colours into many small clusters (over-segmentation).
    2. Give each cluster an importance: its area, times the area of all similar-looking
       clusters to the power ``area_power - 1`` (below 0), so a big area counts less per
       stitch than a small one. Areas under ``SALIENT_SHARE`` of the picture are not
       boosted, so specks of noise do not count as features. Saturated colours count a
       little extra (``VIVID``).
    3. Choose the ``k`` colours that minimise importance x distance (not squared), where
       hue differences are weighted by the style's ``chroma_weight``.

    With ``candidates`` (a fixed list such as the crocheter's yarns, in OKLab) the choice
    is among those colours and they are returned unchanged with their indices; otherwise
    the choice is among the clusters and each is then refined to the average of the
    nearby clusters it stands for.
    """
    st = picture_style(style)
    pts = np.asarray(points, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    # Snap to a 0.005 OKLab grid (half the smallest visible difference) before clustering:
    # no visible change, and a photo's tens of thousands of colours become a few thousand.
    # (A noisy picture has many more; twice as coarse is still under a visible difference.)
    for grid in (0.005, 0.01):
        uniq, inv = np.unique(np.round(pts / grid) * grid, axis=0, return_inverse=True)
        if len(uniq) <= MAX_CLUSTER_POINTS:
            break
    uw = np.bincount(inv.ravel(), weights=w, minlength=len(uniq))
    n_clusters = min(len(uniq), max(32, 4 * k))
    centres, lab_u = kmeans(uniq, n_clusters, weights=uw, restarts=4, seed=seed)
    mass = np.bincount(lab_u, weights=uw, minlength=len(centres))
    keep = mass > 0
    renum = np.cumsum(keep) - 1
    point_cluster = renum[lab_u[inv.ravel()]]  # cluster of every input point
    centres, mass = centres[keep], mass[keep]
    share = mass / mass.sum()
    # Compress by the area of the cluster's *neighbourhood* (clusters that look alike), not of
    # the cluster alone: a shaded sky split into twenty clusters is still one big area.
    near = _salience_distance(centres, centres, st.chroma_weight) < NEIGHBOURHOOD
    area = near.astype(float) @ share
    importance = share * np.maximum(area, SALIENT_SHARE) ** (st.area_power - 1.0)
    importance *= 1.0 + VIVID * np.hypot(centres[:, 1], centres[:, 2]) / 0.1
    pool = centres if candidates is None else np.asarray(candidates, dtype=np.float64)
    dist = _salience_distance(centres, pool, st.chroma_weight)  # clusters x pool
    # "at most k": never two colours that look the same (a yarn shop would sell them as one),
    # and in a free palette no colour made only of a sliver of the picture (anti-aliased edges)
    pool_gap = _salience_distance(pool, pool, st.chroma_weight)
    too_close = (pool_gap < st.separation) & ~np.eye(len(pool), dtype=bool)
    # (counting the clusters that are the same colour: noise splits one colour over several)
    alike = (_salience_distance(centres, centres, st.chroma_weight) < st.separation / 2).astype(float) @ share
    banned = alike < MIN_SHARE if candidates is None else np.zeros(len(pool), dtype=bool)
    if banned.all():
        banned[:] = False
    cost = dist * importance[:, None]
    k = min(k, len(pool))
    if candidates is not None:
        chosen = _best_subset(cost, k, too_close, banned)
        return pool[chosen], chosen
    while True:
        chosen = _best_subset(cost, k, too_close, banned)
        # Refine each chosen colour to the mean of the picture's colours in the clusters it
        # stands for, but only clusters close to it, so a vivid accent is not pulled towards
        # blended edge colours.
        owner = dist[:, chosen].argmin(axis=1)
        out = pool[chosen].copy()
        for i, j in enumerate(chosen):
            near = (owner == i) & (dist[:, j] < NEIGHBOURHOOD)
            sel = near[point_cluster] & (w > 0)
            if sel.any():
                out[i] = np.average(pts[sel], axis=0, weights=w[sel])
        # Two colours can end up looking the same after all: choose again without the one that
        # stands for less.
        gap = _salience_distance(out, out, st.chroma_weight) + np.eye(len(out))
        if gap.min() >= st.separation:
            return out, chosen
        a, b = np.unravel_index(gap.argmin(), gap.shape)
        banned[chosen[a if share[owner == a].sum() < share[owner == b].sum() else b]] = True


def _best_subset(dist: np.ndarray, k: int, too_close: np.ndarray | None = None,
                 banned: np.ndarray | None = None) -> list[int]:
    """Choose up to k columns (yarns) minimising the sum over rows of the smallest chosen cost:
    greedy build, then swap until no gain. ``dist`` is rows x yarns, any non-negative cost.

    ``too_close`` (yarns x yarns, bool): pairs that may not both be chosen (colours that look
    the same); ``banned`` (yarns, bool): never chosen. Fewer than k are returned when no
    allowed yarn is left."""
    n_yarns = dist.shape[1]
    if k >= n_yarns and too_close is None and banned is None:
        return list(range(n_yarns))

    def allowed(j, others):
        if banned is not None and banned[j]:
            return False
        return too_close is None or not too_close[j, others].any()

    chosen: list[int] = []
    for _ in range(min(k, n_yarns)):
        best_j, best_cost = -1, np.inf
        for j in range(n_yarns):
            if j in chosen or not allowed(j, chosen):
                continue
            cost = dist[:, chosen + [j]].min(axis=1).sum()
            if cost < best_cost:
                best_j, best_cost = j, cost
        if best_j < 0:
            break
        chosen.append(best_j)
    improved = True
    cur = dist[:, chosen].min(axis=1).sum()
    while improved:
        improved = False
        for a in range(len(chosen)):
            for j in range(n_yarns):
                if j in chosen or not allowed(j, chosen[:a] + chosen[a + 1:]):
                    continue
                trial = chosen[:a] + [j] + chosen[a + 1:]
                cost = dist[:, trial].min(axis=1).sum()
                if cost < cur - 1e-12:
                    chosen, cur, improved = trial, cost, True
    return sorted(chosen)


def _drop_unused(grid: np.ndarray, colours: list) -> tuple[np.ndarray, list]:
    used = np.unique(grid)
    remap = -np.ones(len(colours), dtype=int)
    remap[used] = np.arange(len(used))
    return remap[grid], [colours[i] for i in used]


def cleanup(grid: np.ndarray, palette_lab: np.ndarray, target_lab: np.ndarray, *,
            min_patch: int = 2, min_run: int = 1, max_passes: int = 20) -> np.ndarray:
    """Merge colour patches smaller than ``min_patch`` stitches (4-connected), and runs within a
    row shorter than ``min_run``, into the neighbouring colour closest to the original picture."""
    g = grid.copy()
    for _ in range(max_passes):
        changed = False
        if min_patch > 1:
            changed |= _merge_small_patches(g, palette_lab, target_lab, min_patch)
        if min_run > 1:
            changed |= _merge_short_runs(g, palette_lab, target_lab, min_run)
        if not changed:
            break
    return g


def _merge_small_patches(g, palette_lab, target_lab, min_patch) -> bool:
    rows, cols = g.shape
    seen = np.zeros_like(g, dtype=bool)
    changed = False
    for r0 in range(rows):
        for c0 in range(cols):
            if seen[r0, c0]:
                continue
            colour = g[r0, c0]
            comp, border = [], {}
            q = deque([(r0, c0)])
            seen[r0, c0] = True
            while q:
                r, c = q.popleft()
                comp.append((r, c))
                for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= rr < rows and 0 <= cc < cols:
                        if g[rr, cc] == colour:
                            if not seen[rr, cc]:
                                seen[rr, cc] = True
                                q.append((rr, cc))
                        else:
                            border[g[rr, cc]] = border.get(g[rr, cc], 0) + 1
            if len(comp) < min_patch and border:
                idx = tuple(np.array(comp).T)
                mean = target_lab[idx].mean(axis=0)
                cand = sorted(border)
                best = min(cand, key=lambda k: (float(((palette_lab[k] - mean) ** 2).sum()), -border[k]))
                g[idx] = best
                changed = True
    return changed


def _merge_short_runs(g, palette_lab, target_lab, min_run) -> bool:
    changed = False
    for r in range(g.shape[0]):
        row = g[r]
        starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        ends = np.r_[starts[1:], len(row)]
        if len(starts) == 1:
            continue
        for i, (s, e) in enumerate(zip(starts, ends)):
            if e - s >= min_run:
                continue
            cand = []
            if i > 0:
                cand.append(row[s - 1])
            if e < len(row):
                cand.append(row[e])
            mean = target_lab[r, s:e].mean(axis=0)
            row[s:e] = min(cand, key=lambda k: float(((palette_lab[k] - mean) ** 2).sum()))
            changed = True
            break  # run boundaries moved; next pass recomputes them
    return changed


# ------------------------------------------------------------------ the chart

def _photo_grid(image, rows, cols, n_colors, yarns, min_patch, min_run, style, seed):
    """Each stitch the yarn nearest its average: (grid, colours, the picture's colours)."""
    target = cell_average_lab(image, rows, cols)
    # 0.02 OKLab ~ a clearly visible difference: mixed cells (edge blends) count much less when
    # choosing colours.
    weights = 1.0 / (1.0 + (cell_spread(image, rows, cols) / 0.02) ** 2)
    colours = choose_colors(target.reshape(-1, 3), weights.ravel(), n_colors, yarns, seed, style)
    pal_lab = np.array([rgb8_to_oklab(np.array(rgb)) for rgb, _ in colours])
    grid = ((target[..., None, :] - pal_lab) ** 2).sum(-1).argmin(axis=-1)
    return cleanup(grid, pal_lab, target, min_patch=min_patch, min_run=min_run), colours, target


def _spare_colour(grid: np.ndarray, colours: list, style: PictureStyle) -> int | None:
    """A free colour that is not worth buying yarn for: only a few stitches of it, next to
    another colour that looks much the same. (A few stitches of a clearly different colour, such
    as an eye, do matter.)"""
    if len(colours) < 2:
        return None
    n = np.bincount(grid.ravel(), minlength=len(colours))
    lab = np.array([rgb8_to_oklab(np.array(rgb)) for rgb, _ in colours])
    near = (_salience_distance(lab, lab, style.chroma_weight) + np.eye(len(lab))).min(axis=1)
    few = (n < FEW_STITCHES * grid.size) & (near < 2 * style.separation)
    return int(np.flatnonzero(few)[n[few].argmin()]) if few.any() else None


def _drawing_grid(image, rows, cols, n_colors, yarns, min_patch, min_run, style, seed):
    """Areas and lines turned into stitches (``drawing2d``): (grid, colours, the picture's
    colours, the sorted picture)."""
    def distance(a, b):
        return _salience_distance(a, b, style.chroma_weight)

    rgb, px, soft = drawing2d.resample(image, rows, cols)
    blends = drawing2d.find_blends(rgb, soft, px)
    points, weights = drawing2d.flat_colours(rgb, blends[0])
    colours = choose_colors(points, weights, n_colors, yarns, seed, style)
    while True:
        drawing = drawing2d.sort_drawing(rgb, px, soft, blends, [c for c, _ in colours], distance)
        grid = drawing2d.to_stitches(drawing, len(colours), min_patch)
        spare = None if yarns else _spare_colour(grid, colours, style)
        if spare is None:
            break
        del colours[spare]
    if min_run > 1:
        pal_lab = np.array([rgb8_to_oklab(np.array(c)) for c, _ in colours])
        grid = cleanup(grid, pal_lab, cell_average_lab(image, rows, cols), min_patch=1, min_run=min_run)
    return grid, colours, drawing2d.stitch_colours(rgb, drawing, grid), drawing


def make_chart(image: np.ndarray, gauge: Gauge, *, cols: int | None = None, width_cm: float | None = None,
               rows: int | None = None, height_cm: float | None = None, n_colors: int | None = 6,
               yarns: list[Yarn] | None = None, min_patch: int = 2, min_run: int = 1,
               max_colors_per_row: int | None = None, max_changes_per_row: int | None = None,
               style: "str | PictureStyle | None" = None, smooth_edges: bool = False,
               seed: int = 0) -> Chart:
    nr, nc = grid_size(image.shape, gauge, cols=cols, width_cm=width_cm, rows=rows, height_cm=height_cm)
    st = picture_style(style)
    drawing = None
    if st.areas:
        grid, colours, target, drawing = _drawing_grid(image, nr, nc, n_colors, yarns, min_patch, min_run, st, seed)
    else:
        grid, colours, target = _photo_grid(image, nr, nc, n_colors, yarns, min_patch, min_run, st, seed)
    pal_lab = np.array([rgb8_to_oklab(np.array(rgb)) for rgb, _ in colours])
    # Row limits are hard rules (they decide whether the piece can be made comfortably),
    # so they run last and win over the softer patch cleanup.
    if max_colors_per_row:
        grid = limit_row_colors(grid, pal_lab, target, max_colors_per_row)
    if max_changes_per_row is not None:
        grid = limit_row_changes(grid, pal_lab, target, max_changes_per_row)
    line_width, leaks, lines, ink = None, [], None, None
    if drawing is not None and drawing.ink is not None:
        lines = drawing2d.Lines(drawing)
        line_width, leaks, ink = drawing.line_width, drawing2d.leaks(grid, lines), colours[drawing.ink]
    if smooth_edges:  # judged against what the chart draws: for a drawing, the sorted picture
        source = image if drawing is None else np.array([c for c, _ in colours], np.uint8)[drawing.labels]
    grid, colours = _drop_unused(grid, colours)
    # Letter colours by how much they are used: A is the main colour.
    order = np.argsort(-np.bincount(grid.ravel(), minlength=len(colours)), kind="stable")
    remap = np.empty(len(colours), dtype=int)
    remap[order] = np.arange(len(colours))
    letters = string.ascii_uppercase
    if len(colours) > len(letters):
        raise ValueError(f"at most {len(letters)} colours are supported")
    palette = [PaletteColor(letters[remap[i]], colours[i][0], colours[i][1]) for i in range(len(colours))]
    palette.sort(key=lambda p: p.letter)
    chart = Chart(remap[grid], palette, gauge, target, areas=st.areas, line_width=line_width, leaks=leaks,
                  lines=lines, ink_letter=next((p.letter for p in palette if (p.rgb, p.name) == tuple(ink)), None)
                  if ink is not None else None)
    if smooth_edges:
        from .edges2d import edge_offsets, sub_row_error, sub_row_target
        sub = sub_row_target(source, nr, nc)
        lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in palette])
        chart.edge_offsets = edge_offsets(chart.grid, lab, sub)
        chart.edge_target = sub
        chart.edge_error = (sub_row_error(chart.grid, lab, sub), sub_row_error(chart.grid, lab, sub, chart.edge_offsets))
    return chart


# ------------------------------------------------------------------ row limits (tapestry, graphgan)

def _cost(palette_lab, target, cells_idx, new) -> float:
    t = target[cells_idx]
    return float(((palette_lab[new] - t) ** 2).sum())


def limit_row_colors(grid: np.ndarray, palette_lab: np.ndarray, target_lab: np.ndarray,
                     max_colors: int) -> np.ndarray:
    """At most ``max_colors`` colours in any row (tapestry carries every colour of a row
    inside the stitches, so more than 2-3 makes stiff, bulky fabric). Drops, one at a time,
    the colour whose stitches can be recoloured with the least visible change."""
    g = grid.copy()
    for r in range(g.shape[0]):
        row, t = g[r], target_lab[r]
        while len(set(row.tolist())) > max_colors:
            present = sorted(set(row.tolist()))
            best = None
            for c in present:
                keep = [k for k in present if k != c]
                cells = np.flatnonzero(row == c)
                d = ((t[cells][:, None, :] - palette_lab[keep][None]) ** 2).sum(-1)
                cost = d.min(axis=1).sum() - ((t[cells] - palette_lab[c]) ** 2).sum()
                if best is None or cost < best[0]:
                    best = (cost, cells, np.array(keep)[d.argmin(axis=1)])
            row[best[1]] = best[2]
    return g


def limit_row_changes(grid: np.ndarray, palette_lab: np.ndarray, target_lab: np.ndarray,
                      max_changes: int) -> np.ndarray:
    """At most ``max_changes`` colour changes within any row. Repeatedly recolours the run
    whose merge into a neighbouring run costs the least visible change."""
    g = grid.copy()
    for r in range(g.shape[0]):
        row, t = g[r], target_lab[r]
        while True:
            starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
            if len(starts) - 1 <= max_changes:
                break
            ends = np.r_[starts[1:], len(row)]
            best = None
            for i, (s, e) in enumerate(zip(starts, ends)):
                cur = ((t[s:e] - palette_lab[row[s]]) ** 2).sum()
                for nb in ([row[s - 1]] if i > 0 else []) + ([row[e]] if e < len(row) else []):
                    cost = ((t[s:e] - palette_lab[nb]) ** 2).sum() - cur
                    if best is None or cost < best[0]:
                        best = (cost, s, e, nb)
            _, s, e, nb = best
            row[s:e] = nb
    return g


# ------------------------------------------------------------------ filet

def otsu_threshold(values: np.ndarray) -> float:
    """Threshold that best splits values into two groups (Otsu's method)."""
    v = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = len(v)
    if n < 2 or v[0] == v[-1]:
        return float(v[0]) + 1e-9
    csum = np.cumsum(v)
    i = np.arange(1, n)
    w0, w1 = i / n, (n - i) / n
    m0 = csum[:-1] / i
    m1 = (csum[-1] - csum[:-1]) / (n - i)
    score = np.where(v[1:] != v[:-1], w0 * w1 * (m0 - m1) ** 2, -1.0)
    k = int(np.argmax(score)) + 1
    return float((v[k] + v[k - 1]) / 2)


FILET_PALETTE = [PaletteColor("X", (45, 45, 45), "block (filled)"),
                 PaletteColor("O", (255, 255, 255), "space (open)")]


def make_filet_chart(image: np.ndarray, gauge: Gauge, *, cols: int | None = None,
                     width_cm: float | None = None, rows: int | None = None,
                     height_cm: float | None = None, invert: bool = False,
                     threshold: float | None = None, min_patch: int = 2) -> Chart:
    """Two-tone chart: dark parts of the picture become filled blocks (``invert`` swaps)."""
    nr, nc = grid_size(image.shape, gauge, cols=cols, width_cm=width_cm, rows=rows, height_cm=height_cm)
    target = cell_average_lab(image, nr, nc)
    lightness = target[..., 0]
    thr = otsu_threshold(lightness) if threshold is None else threshold
    filled = lightness < thr
    if invert:
        filled = ~filled
    grid = np.where(filled, 0, 1)
    pal_lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in FILET_PALETTE])
    # cleanup against an idealised target: what the threshold asked for
    ideal = pal_lab[grid]
    grid = cleanup(grid, pal_lab, ideal, min_patch=min_patch)
    return Chart(grid, list(FILET_PALETTE), gauge, ideal)
