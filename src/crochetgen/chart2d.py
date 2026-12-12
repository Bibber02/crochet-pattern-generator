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

from .color import color_name, delta_e, kmeans, oklab_to_rgb8, parse_hex, rgb8_to_oklab, linear_to_oklab, srgb_to_linear, to_hex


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


def cell_spread(rgb8: np.ndarray, rows: int, cols: int, sub: int = 4) -> np.ndarray:
    """How mixed each cell is: RMS OKLab distance of its parts from the cell mean, (rows, cols).

    Cells on a boundary between two colours average to an in-between colour that
    is not really in the picture; a high spread flags them so colour choice does
    not waste a yarn on edge blends.
    """
    lin = srgb_to_linear(rgb8.astype(np.float64) / 255.0)
    fine = linear_to_oklab(_box(lin, rows * sub, cols * sub))
    mean = _box(fine, rows, cols)
    sq = _box(fine ** 2, rows, cols)
    return np.sqrt(np.clip((sq - mean ** 2).sum(-1), 0, None))


def reduce_colors(lab: np.ndarray, n_colors: int | None, yarns: list[Yarn] | None = None,
                  seed: int = 0, spread: np.ndarray | None = None
                  ) -> tuple[np.ndarray, list[tuple[tuple[int, int, int], str]]]:
    """Returns (grid of indices, [(rgb, name)]) for the chosen colours.

    ``spread`` (from ``cell_spread``) down-weights mixed edge cells when choosing
    colours; every cell is still assigned to its nearest chosen colour.
    """
    flat = lab.reshape(-1, 3)
    # 0.02 OKLab ~ a clearly visible difference: cells mixed more than that count much less.
    w = np.ones(len(flat)) if spread is None else 1.0 / (1.0 + (spread.ravel() / 0.02) ** 2)
    if yarns:
        ylab = np.array([rgb8_to_oklab(np.array(y.rgb)) for y in yarns])
        dist = ((flat[:, None, :] - ylab[None]) ** 2).sum(-1)  # cells x yarns
        k = len(yarns) if not n_colors or n_colors >= len(yarns) else n_colors
        chosen = _best_subset(dist * w[:, None], k)
        labels = np.argmin(dist[:, chosen], axis=1)
        colours = [(yarns[i].rgb, yarns[i].name) for i in chosen]
    else:
        if not n_colors:
            raise ValueError("give a number of colours or a yarn list")
        # cluster unique colours with their counts as weights: same result, much faster
        uniq, inv = np.unique(np.round(flat, 4), axis=0, return_inverse=True)
        inv = inv.ravel()
        uw = np.bincount(inv, weights=w, minlength=len(uniq))
        centres, _ = kmeans(uniq, n_colors, weights=uw, seed=seed)
        labels = ((flat[:, None, :] - centres[None]) ** 2).sum(-1).argmin(axis=1)
        colours = [(tuple(int(v) for v in oklab_to_rgb8(c)),
                    f"{color_name(oklab_to_rgb8(c))} ({to_hex(oklab_to_rgb8(c))})") for c in centres]
    grid = labels.reshape(lab.shape[:2])
    return _drop_unused(grid, colours)


def _best_subset(dist: np.ndarray, k: int) -> list[int]:
    """Choose k yarns minimising total squared colour error: greedy build, then swap until no gain."""
    n_yarns = dist.shape[1]
    if k >= n_yarns:
        return list(range(n_yarns))
    chosen: list[int] = []
    for _ in range(k):
        best_j, best_cost = -1, np.inf
        for j in range(n_yarns):
            if j in chosen:
                continue
            cost = dist[:, chosen + [j]].min(axis=1).sum()
            if cost < best_cost:
                best_j, best_cost = j, cost
        chosen.append(best_j)
    improved = True
    cur = dist[:, chosen].min(axis=1).sum()
    while improved:
        improved = False
        for a in range(k):
            for j in range(n_yarns):
                if j in chosen:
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


def make_chart(image: np.ndarray, gauge: Gauge, *, cols: int | None = None, width_cm: float | None = None,
               rows: int | None = None, height_cm: float | None = None, n_colors: int | None = 6,
               yarns: list[Yarn] | None = None, min_patch: int = 2, min_run: int = 1,
               max_colors_per_row: int | None = None, max_changes_per_row: int | None = None,
               seed: int = 0) -> Chart:
    nr, nc = grid_size(image.shape, gauge, cols=cols, width_cm=width_cm, rows=rows, height_cm=height_cm)
    target = cell_average_lab(image, nr, nc)
    spread = cell_spread(image, nr, nc)
    grid, colours = reduce_colors(target, n_colors, yarns, seed=seed, spread=spread)
    pal_lab = np.array([rgb8_to_oklab(np.array(rgb)) for rgb, _ in colours])
    grid = cleanup(grid, pal_lab, target, min_patch=min_patch, min_run=min_run)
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
    return Chart(remap[grid], palette, gauge, target)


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
