"""Image to colour chart: the shared first half of every 2D technique.

Steps, each chosen for accuracy rather than speed:

1. **Size from gauge.** A stitch is rarely square (single crochet is usually a
   bit wider than tall). The grid is sized so the *finished fabric* has the
   picture's proportions: columns x stitch width and rows x stitch height.
2. **Average each cell in linear light.** Each chart cell takes the true average
   colour of the part of the picture it covers (averaging gamma-encoded RGB,
   as most tools do, makes edges too dark).
3. **Reduce colours in OKLab** (perceptually even), either freely with k-means
   or by choosing the best subset of the crocheter's own yarns.
4. **Clean up** lone stitches and short runs that are tedious to work, merging
   each into the neighbouring colour closest to the original picture.
5. **Score** how far each cell's yarn is from the picture (delta E).
"""

from __future__ import annotations

import string
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .color import (color_name, delta_e, kmeans, linear_to_oklab, linear_to_srgb, oklab_to_linear, oklab_to_rgb8,
                    parse_hex, rgb8_to_oklab, srgb_to_linear, to_hex)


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
    target_lab: np.ndarray = field(repr=False)  # (rows, cols, 3) cell-average colour of the picture
    # Smooth edges (see edges2d): where each row boundary sits, in thirds of a row, BOTTOM first,
    # shape (rows+1, cols). None: plain rows of one stitch height.
    edge_offsets: np.ndarray | None = field(default=None, repr=False)
    # Smooth edges: colour error against the picture at a third of a row, without and with them.
    edge_error: tuple[float, float] | None = None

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
        """delta E between each cell's yarn and the picture's average colour for that cell."""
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
# A colour must be nearest for at least this share of a cell's parts to be used there.
PRESENT = 0.25


def assign_cells(fine: np.ndarray, palette_lab: np.ndarray, rows: int, cols: int,
                 present: float = PRESENT, chroma_weight: float = 1.0) -> np.ndarray:
    """Chart cell -> palette index: the colour nearest the cell's average, chosen only among
    colours that are really in the cell.

    A cell half black outline and half grey armour averages to a dark grey whose
    nearest yarn may be a red that is nowhere in that part of the picture; on a whole
    drawing that spreads red over every outline. Here each part of the cell votes for
    its nearest colour, and only colours with at least ``present`` of the votes may be
    chosen (the most-voted one always may). Among those the cell's average decides, so a
    thin line stays thin and soft shading keeps its in-between tones.

    ``chroma_weight`` scales hue/saturation differences as in palette choice: with 1.5 a
    medium grey between a dark and a light grey yarn takes one of the greys, not a pale
    sky blue that is a hair closer in plain OKLab.
    """
    scale = np.array([1.0, chroma_weight, chroma_weight])
    fine, palette_lab = fine * scale, palette_lab * scale
    near = np.linalg.norm(fine[..., None, :] - palette_lab, axis=-1).argmin(-1)
    votes = np.stack([_box((near == i).astype(float)[..., None], rows, cols)[..., 0]
                      for i in range(len(palette_lab))])  # (colours, rows, cols)
    mean = _box(fine, rows, cols)
    d = np.linalg.norm(mean[None] - palette_lab[:, None, None, :], axis=-1)
    allowed = (votes >= present) | (votes == votes.max(axis=0, keepdims=True))
    return np.where(allowed, d, np.inf).argmin(axis=0)


@dataclass(frozen=True)
class PictureStyle:
    """How colours are chosen and placed; pick the one that matches the picture.

    ``drawing`` (cartoons, illustrations, logos, tarot cards): flat areas and outlines.
    Every clearly different colour gets a yarn even if it covers little of the picture,
    hue differences count 1.5 times, and a stitch only takes a colour that is really in
    its part of the picture. Dark outlines are found first and drawn as lines one stitch
    wide in their own yarn, and the areas between them are coloured as if the lines were
    not there, so lines neither vanish nor bleed into the colours next to them.

    ``photo`` (photographs, paintings): smooth shading. Colours follow how much of the
    picture they cover a little more, hue and lightness count the same (shading levels
    matter), and each stitch takes the colour nearest its average, which keeps soft
    gradients soft. Small distinct colours are still kept, just less eagerly.
    """

    name: str
    area_power: float  # importance of a colour cluster ~ area ** area_power
    chroma_weight: float  # how much more a hue/saturation difference counts than lightness
    by_parts: bool  # judge each stitch on its parts (crisp) instead of its average (smooth)
    outlines: bool = False  # find dark outlines and draw them one stitch wide (see find_outlines)


STYLES = {
    "drawing": PictureStyle("drawing", 0.5, 1.5, True, outlines=True),
    "photo": PictureStyle("photo", 0.75, 1.0, False),
}
DEFAULT_STYLE = "drawing"


def picture_style(style: "str | PictureStyle | None") -> PictureStyle:
    if isinstance(style, PictureStyle):
        return style
    try:
        return STYLES[style or DEFAULT_STYLE]
    except KeyError as exc:
        raise ValueError(f"picture style must be one of {tuple(STYLES)}") from exc


def reduce_colors(lab: np.ndarray, n_colors: int | None, yarns: list[Yarn] | None = None,
                  seed: int = 0, spread: np.ndarray | None = None, fine: np.ndarray | None = None,
                  style: "str | PictureStyle | None" = None
                  ) -> tuple[np.ndarray, list[tuple[tuple[int, int, int], str]]]:
    """Returns (grid of indices, [(rgb, name)]) for the chosen colours.

    Colours are chosen so that every *distinct* colour in the picture is covered, not
    only the ones that fill the most area (see ``salient_palette``); with ``yarns`` they
    are chosen from that list. ``spread`` (from ``cell_spread``) down-weights mixed edge
    cells when choosing colours. With ``fine`` (from ``fine_lab``) and a style that asks
    for it, cells are judged on their parts (``assign_cells``); otherwise each takes the
    colour nearest its average.
    """
    st = picture_style(style)
    flat = lab.reshape(-1, 3)
    # 0.02 OKLab ~ a clearly visible difference: cells mixed more than that count much less.
    w = np.ones(len(flat)) if spread is None else 1.0 / (1.0 + (spread.ravel() / 0.02) ** 2)
    if yarns:
        ylab = np.array([rgb8_to_oklab(np.array(y.rgb)) for y in yarns])
        k = len(yarns) if not n_colors or n_colors >= len(yarns) else n_colors
        centres, chosen = salient_palette(flat, w, k, candidates=ylab, seed=seed, style=st)
        colours = [(yarns[i].rgb, yarns[i].name) for i in chosen]
    else:
        if not n_colors:
            raise ValueError("give a number of colours or a yarn list")
        centres, _ = salient_palette(flat, w, n_colors, seed=seed, style=st)
        colours = [(tuple(int(v) for v in oklab_to_rgb8(c)), f"{color_name(oklab_to_rgb8(c))} ({to_hex(oklab_to_rgb8(c))})") for c in centres]
    rows, cols = lab.shape[:2]
    if fine is not None and st.by_parts:
        grid = assign_cells(fine, centres, rows, cols, chroma_weight=st.chroma_weight)
    else:
        grid = ((flat[:, None, :] - centres[None]) ** 2).sum(-1).argmin(axis=1).reshape(rows, cols)
    return _drop_unused(grid, colours)


# A colour patch covering at least this share of the picture counts as a feature in its own
# right (an eye, a cape, a logo) and is weighed by how *distinct* it is, not only by its size.
# Smaller specks (noise, stray pixels) count only by their size.
SALIENT_SHARE = 0.004
# Two chosen colours are at least this far apart (salience distance; about 5 delta E):
# closer than that they read as the same colour, in yarn as on screen.
MIN_SEPARATION = 0.05
# A free colour must cover at least this share of the picture's even (unmixed) stitches.
MIN_SHARE = 0.002
# Clusters closer than this (in the salience distance) count as one area when weighing them.
NEIGHBOURHOOD = 0.06
# Saturated colours catch the eye: a colour 0.1 OKLab chroma (a clear red, orange or blue)
# away from grey counts this much extra, on top of its area.
VIVID = 0.5


def _toe(L: np.ndarray) -> np.ndarray:
    """OKLab lightness with Ottosson's 'toe': near-blacks closer together, as the eye sees them
    (plain OKLab puts #0c0604 as far from #000000 as orange is from skin)."""
    k1, k2 = 0.206, 0.03
    k3 = (1 + k1) / (1 + k2)
    x = k3 * L - k1
    return 0.5 * (x + np.sqrt(x * x + 4 * k2 * k3 * L))


def _salience_distance(a: np.ndarray, b: np.ndarray, chroma_weight: float) -> np.ndarray:
    """OKLab distance with toe-corrected lightness and hue/saturation differences scaled by
    ``chroma_weight``, shape (len(a), len(b))."""
    a, b = a.copy(), b.copy()
    a[:, 0], b[:, 0] = _toe(np.clip(a[:, 0], 0, None)), _toe(np.clip(b[:, 0], 0, None))
    diff = a[:, None, :] - b[None]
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
    uniq, inv = np.unique(np.round(pts / 0.005) * 0.005, axis=0, return_inverse=True)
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
    too_close = (pool_gap < MIN_SEPARATION) & ~np.eye(len(pool), dtype=bool)
    banned = share < MIN_SHARE if candidates is None else None
    if banned is not None and banned.all():
        banned = None
    chosen = _best_subset(dist * importance[:, None], min(k, len(pool)), too_close, banned)
    if candidates is not None:
        return pool[chosen], chosen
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
    return out, chosen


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


# ------------------------------------------------------------------ outlines (drawing style)

# An outline pixel is this much darker (OKLab lightness) than the area around it ...
LINE_CONTRAST = 0.12
# ... and darker than this (ink, not a dark red or blue area).
LINE_MAX_L = 0.35
# A stitch shows the outline when the line covers at least this share of it ...
LINE_COVER = 0.12
# ... and at least this share of the most-covered stitch next to it (keeps thin lines one wide).
LINE_PEAK = 0.6
# Outlines at least this many stitches thick in the picture are bold: drawn as even lines
# two stitches wide.
LINE_BOLD = 1.5
# Only line art: the outlines must make up at least this share of the stitches.
LINE_MIN_SHARE = 0.01


@dataclass
class Outlines:
    cover: np.ndarray  # (rows, cols) share of each stitch covered by outline
    stitches: np.ndarray  # (rows, cols) bool: stitches that show the outline
    lab: np.ndarray  # outline colour in OKLab
    fill: np.ndarray  # the picture with outlines painted over by their surroundings (uint8 RGB)
    bold: bool = False  # lines thicker than LINE_BOLD stitches, drawn two stitches wide


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: shrink a band of stitches to a line one stitch wide that keeps
    its shape, its ends and its connections (no gaps)."""
    m = np.pad(mask.astype(bool), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(np.roll(m, -dy, 0), -dx, 1) for dy, dx in
                 ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            n = sum(q.astype(int) for q in p)
            a = sum(((~p[i]) & p[(i + 1) % 8]).astype(int) for i in range(8))
            if step == 0:
                c = ~(p[0] & p[2] & p[4]) & ~(p[2] & p[4] & p[6])
            else:
                c = ~(p[0] & p[2] & p[6]) & ~(p[0] & p[4] & p[6])
            drop = m & (n >= 2) & (n <= 6) & (a == 1) & c
            if drop.any():
                m = m & ~drop
                changed = True
        if not changed:
            return m[1:-1, 1:-1]


def pixel_perfect(line: np.ndarray) -> np.ndarray:
    """Remove the doubled corners from a one-stitch line, as pixel-art tools do.

    A thinned line can step around a corner (one stitch right, then one up) where a
    single diagonal step says the same; the extra stitch makes a staircase look lumpy.
    A stitch is dropped when its only two neighbours are such an L (they still touch
    diagonally, so the line stays connected)."""
    m = line.astype(bool).copy()
    h, w = m.shape
    p = np.pad(m, 1)
    for y, x in zip(*np.nonzero(m)):
        win = p[y:y + 3, x:x + 3]
        if win.sum() - 1 != 2:
            continue
        n, s_, w_, e = win[0, 1], win[2, 1], win[1, 0], win[1, 2]
        if (n and e) or (e and s_) or (s_ and w_) or (w_ and n):
            p[y + 1, x + 1] = False
    return p[1:-1, 1:-1]


def widen(line: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """A one-stitch line made two stitches wide, evenly: each line stitch adds the stitch
    beside it, across the line, on the side where the picture's line has its weight
    (the ink's centre of mass in the 5x5 stitches around it, so the side does not flip
    back and forth along a line)."""
    from scipy import ndimage as ndi
    ys, xs = np.mgrid[-2:3, -2:3].astype(float)
    mass = ndi.convolve(cover, np.ones((5, 5)), mode="constant") + 1e-9
    my = ndi.correlate(cover, ys, mode="constant") / mass
    mx = ndi.correlate(cover, xs, mode="constant") / mass
    m = line.astype(bool)
    p = np.pad(m, 1)
    out = m.copy()
    h, w = m.shape
    for y, x in zip(*np.nonzero(m)):
        across_rows = p[y + 1, x] or p[y + 1, x + 2]  # neighbours left/right: line runs sideways
        across_cols = p[y, x + 1] or p[y + 2, x + 1]  # neighbours above/below: line runs up
        if across_rows and not across_cols:
            dy, dx = (1 if my[y, x] > 0 else -1), 0
        elif across_cols and not across_rows:
            dy, dx = 0, (1 if mx[y, x] > 0 else -1)
        elif abs(my[y, x]) > abs(mx[y, x]):
            dy, dx = (1 if my[y, x] > 0 else -1), 0
        else:
            dy, dx = 0, (1 if mx[y, x] > 0 else -1)
        if 0 <= y + dy < h and 0 <= x + dx < w:
            out[y + dy, x + dx] = True
    return out


def line_width(mask: np.ndarray, px: float) -> float:
    """Typical thickness of the lines in ``mask``, in stitches ``px`` pixels wide."""
    from scipy import ndimage as ndi
    dt = ndi.distance_transform_edt(mask)
    ridge = mask & (dt >= ndi.maximum_filter(dt, size=3))
    return float(np.median(2 * dt[ridge] - 1)) / px if ridge.any() else 0.0


def find_outlines(image: np.ndarray, rows: int, cols: int) -> Outlines | None:
    """Thin dark lines (ink outlines, hatching), as in a cartoon or illustration.

    Done at the picture's own resolution, as pixel-art converters do: a pixel is part of
    a line when it is much darker than what a *closing* (a morphological filter that
    paints over dark features thinner than a stitch and a half) leaves there. Each stitch
    then knows how much line passes through it. Thin lines are drawn about one stitch wide
    along their middle, so small lettering stays legible; bold lines as even lines two
    stitches wide with clean diagonal steps, so they look drawn rather than traced.
    The line pixels are painted over with the colours around them, so the areas between
    lines get their own colour, not a blend with the ink. None when there are no lines.
    """
    from scipy import ndimage as ndi

    lab = linear_to_oklab(srgb_to_linear(image.astype(np.float64) / 255.0))
    L = lab[..., 0]
    px = image.shape[1] / cols
    size = max(3, int(round(px * 3)) | 1)  # lines up to three stitches wide
    darker = ndi.grey_closing(L, size=(size, size)) - L
    mask = (darker > LINE_CONTRAST) & (L < LINE_MAX_L)
    if mask.mean() < 0.002:
        return None
    # Paint over the line and its soft (anti-aliased) edge: the pixels next to it that are
    # still a little darker than their surroundings, grown from the line only so dark
    # areas stay. Each painted pixel takes the colour of the nearest pixel left, so the
    # areas on either side meet in the middle of the line with no blended seam.
    halo = darker > LINE_CONTRAST / 4
    grown = ndi.binary_dilation(mask, iterations=max(1, int(px // 2)), mask=halo) | mask
    grown = ndi.binary_dilation(grown) if px >= 4 else grown
    if grown.all():
        return None
    _, (iy, ix) = ndi.distance_transform_edt(grown, return_indices=True)
    filled = lab[iy, ix]
    fill = np.rint(linear_to_srgb(oklab_to_linear(filled)) * 255).astype(np.uint8)
    cover = _box(mask.astype(float)[..., None], rows, cols)[..., 0]
    band = cover >= LINE_COVER
    bold = line_width(mask, px) >= LINE_BOLD
    if bold:
        # Bold lines (thicker than a stitch and a half) cover two or three stitches by
        # turns, which looks ragged. Draw them as pixel artists do: one even line along
        # the middle with clean diagonal steps (no doubled corners), made two stitches
        # wide on the side where the ink lies.
        stitches = widen(pixel_perfect(thin(band)), cover) & band
    else:
        # Thin lines: the middle of each line (local peaks of cover across it), plus a
        # thinned copy that bridges the gaps peaks leave where a line runs exactly
        # between two stitches; keeps small lettering legible.
        stitches = (band & (cover >= LINE_PEAK * ndi.maximum_filter(cover, size=3))) | thin(band)
    if stitches.mean() < LINE_MIN_SHARE:
        return None  # a few dark specks are not line art: leave them to the colours
    return Outlines(cover, stitches, np.median(lab[mask], axis=0), fill, bold)


def make_chart(image: np.ndarray, gauge: Gauge, *, cols: int | None = None, width_cm: float | None = None,
               rows: int | None = None, height_cm: float | None = None, n_colors: int | None = 6,
               yarns: list[Yarn] | None = None, min_patch: int = 2, min_run: int = 1,
               max_colors_per_row: int | None = None, max_changes_per_row: int | None = None,
               style: "str | PictureStyle | None" = None, smooth_edges: bool = False,
               seed: int = 0) -> Chart:
    nr, nc = grid_size(image.shape, gauge, cols=cols, width_cm=width_cm, rows=rows, height_cm=height_cm)
    st = picture_style(style)
    target = cell_average_lab(image, nr, nc)
    k = (len(yarns) if not n_colors or n_colors >= len(yarns) else n_colors) if yarns else n_colors
    lines = find_outlines(image, nr, nc) if st.outlines and k and k >= 3 else None
    source = image if lines is None else lines.fill
    fill_target = target if lines is None else cell_average_lab(source, nr, nc)
    fine = fine_lab(source, nr, nc)
    spread = cell_spread(source, nr, nc, fine=fine)
    if lines is None:
        grid, colours = reduce_colors(fill_target, n_colors, yarns, seed=seed, spread=spread, fine=fine, style=st)
        pal_lab = np.array([rgb8_to_oklab(np.array(rgb)) for rgb, _ in colours])
    else:
        # one yarn for the outlines, the rest for the areas between them
        _, colours = reduce_colors(fill_target, k - 1, yarns, seed=seed, spread=spread, fine=fine, style=st)
        line_colour = _line_colour(lines.lab, yarns, colours)
        close = _close_to(line_colour, colours, st)
        if close is not None:
            # the areas already need a colour like the ink (solid black parts): use the whole
            # palette for them and draw the lines in that colour, instead of two near-blacks
            _, colours = reduce_colors(fill_target, k, yarns, seed=seed, spread=spread, fine=fine, style=st)
            line_idx = _close_to(line_colour, colours, st, any_distance=True)
        elif line_colour in colours:
            line_idx = colours.index(line_colour)
        else:
            colours = colours + [line_colour]
            line_idx = len(colours) - 1
        pal_lab = np.array([rgb8_to_oklab(np.array(rgb)) for rgb, _ in colours])
        grid = assign_cells(fine, pal_lab, nr, nc, chroma_weight=st.chroma_weight)  # solid dark areas may still use the outline yarn
    grid = cleanup(grid, pal_lab, fill_target, min_patch=min_patch, min_run=min_run)
    if lines is not None:
        grid[lines.stitches] = line_idx  # after cleanup: a diagonal line is a row of lone stitches
        if lines.bold:
            # the even lines are thinner than the ink in places, which can leave specks of
            # colour beside them: clean up again (a speck takes the colour around it, as its
            # target is the picture with the lines painted over) and redraw the lines
            grid = cleanup(grid, pal_lab, fill_target, min_patch=min_patch, min_run=min_run)
            grid[lines.stitches] = line_idx
    # Row limits are hard rules (they decide whether the piece can be made comfortably),
    # so they run last and win over the softer patch cleanup.
    if max_colors_per_row:
        grid = limit_row_colors(grid, pal_lab, target, max_colors_per_row)
    if max_changes_per_row is not None:
        grid = limit_row_changes(grid, pal_lab, target, max_changes_per_row)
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
    chart = Chart(remap[grid], palette, gauge, target)
    if smooth_edges:
        from .edges2d import edge_offsets, sub_row_error, sub_row_target
        sub = sub_row_target(image, nr, nc)
        lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in palette])
        chart.edge_offsets = edge_offsets(chart.grid, lab, sub)
        chart.edge_error = (sub_row_error(chart.grid, lab, sub), sub_row_error(chart.grid, lab, sub, chart.edge_offsets))
    return chart


def _close_to(colour: tuple, colours: list, st: PictureStyle, any_distance: bool = False) -> int | None:
    """Index of the colour in ``colours`` nearest to ``colour`` if it looks alike (or any)."""
    lab = rgb8_to_oklab(np.array(colour[0]))[None]
    pal = np.array([rgb8_to_oklab(np.array(rgb)) for rgb, _ in colours])
    d = _salience_distance(lab, pal, st.chroma_weight)[0]
    i = int(d.argmin())
    return i if any_distance or d[i] < NEIGHBOURHOOD else None


def _line_colour(lab: np.ndarray, yarns: list[Yarn] | None, chosen: list) -> tuple:
    if not yarns:
        rgb = tuple(int(v) for v in oklab_to_rgb8(lab))
        return rgb, f"{color_name(np.array(rgb))} ({to_hex(rgb)})"
    ylab = np.array([rgb8_to_oklab(np.array(y.rgb)) for y in yarns])
    y = yarns[int(np.linalg.norm(ylab - lab, axis=1).argmin())]
    return y.rgb, y.name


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
