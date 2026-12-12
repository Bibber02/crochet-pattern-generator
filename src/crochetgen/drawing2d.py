"""Drawings (cartoons, illustrations, logos, line art) to stitches.

A drawing is flat areas with lines between them, and that is what the chart has to keep: every
area its own colour, up to the line and not past it. Shrinking the picture first and choosing
colours afterwards cannot do that, because a shrunk picture has no lines and areas any more,
only blends. So the order here is the other way round, and the picture is only turned into
stitches at the very end:

1. **Sort the pixels** (``sort_pixels``). At the picture's own sharpness, every pixel gets one
   yarn. The soft in-between pixels along an edge are not a colour of their own: each goes to
   the side of the edge it is closest to (``find_blends``), so edges stay exactly where they
   are and no third colour appears along them.
2. **Even out the lines** (``even_lines``). Lines 2.3 stitches wide would come out two stitches
   wide here and three there, and lines thinner than half a stitch would vanish. Both sides of
   every line are moved by the same small distance (a fraction of a stitch), so the line is a
   whole number of stitches wide. Lines keep their place: nothing is redrawn.
3. **Fill the stitches** (``stitch_cover``): each stitch takes the colour that fills most of it.
4. **Settle close calls** (``settle``). Where two colours share a stitch almost equally, the one
   that gives the calmer edge wins. This may never break a line, split an area or open a gap.
5. **Close leaks** (``close_leaks``): two stitches that have a line between them in the picture
   never touch in the chart.

The building blocks are standard: giving whole areas, not averaged colours, to the output
pixels and keeping which areas touch (Chen & Peng, "Topology-Preserving Downsampling of Binary
Images", 2024), keeping thin features connected (Kopf et al., "Content-Adaptive Image
Downscaling", 2013), widening thin lines before shrinking (PixelOE's outline expansion), and
the area/edge-length trade-off of the Potts model for step 4.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .color import linear_to_oklab, linear_to_srgb, rgb8_to_oklab, srgb_to_linear

# The picture is worked on at this many pixels per stitch (fewer for very big charts, so the
# whole stays under MAX_PIXELS).
MAX_PX, MIN_PX = 12, 6
MAX_PIXELS = 3_000_000

# Two sides of an edge differ at least this much (distance in sRGB, 0 to 1.73).
EDGE_STEP = 0.12
# Areas smaller than this (in stitches) are noise, not part of the drawing.
SPECK = 0.12
# A colour is used for lines when at least this share of its length is at most LINE_MAX wide.
LINE_SHARE = 0.6
LINE_MAX = 3.5
# ... and all its lines together are at least this long, as a share of the chart's rows + columns.
LINE_LENGTH = 0.25
# How much a calmer edge counts against filling the stitch right: with 0.2, a single stitch
# sticking out of a straight edge goes when the colour covers less than about 70% of it.
CALM = 0.2
# Details up to this many stitches (an eye, a button) are kept as they are.
DETAIL = 12
# Thin lines are not widened where that would make more than this share of the area line.
CROWDED = 0.5
# Areas between lines of at least this many stitches always get a place in the chart.
KEEP = 1.0
# On a small chart a line of one stitch is far wider than in the picture. When that would take
# more than this share of the chart away from the colours, the lines are left out. Not in a line
# drawing though: at least SHAPES of their length must lie between two different colours, so the
# shapes show without them.
TAKES = 0.12
SHAPES = 0.6
# Bumps up to this many stitches long can be flattened.
BUMP = 5


@dataclass
class Drawing:
    """The picture sorted into yarn colours, ``px`` x ``px`` pixels per stitch."""

    labels: np.ndarray  # (rows*px, cols*px) index into the palette
    px: int
    ink: int | None  # the colour of the lines, if the picture has lines
    line_width: tuple[float, int] | None = None  # in stitches: in the picture, in the chart
    sorted: np.ndarray | None = None  # ``labels`` before the lines were evened out

    @property
    def shape(self) -> tuple[int, int]:
        return self.labels.shape[0] // self.px, self.labels.shape[1] // self.px


# ------------------------------------------------------------------ 1. sort the pixels

def resample(image: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, int, float]:
    """The picture with a whole number of pixels per stitch: (sRGB 0-1, pixels per stitch,
    how many of these pixels one pixel of the picture is wide, at least 1)."""
    h, w = image.shape[:2]
    # a small picture has no detail to fill more than a few pixels for each of its own
    enough = max(MIN_PX + 2, 3 * max(h / rows, w / cols))
    px = int(np.clip(np.sqrt(MAX_PIXELS / (rows * cols)), MIN_PX, min(enough, MAX_PX)))
    H, W = rows * px, cols * px
    # (Hamming: sharp, and unlike bicubic it can't overshoot and draw a false rim along edges.)
    how = Image.Resampling.HAMMING if H >= h else Image.Resampling.BOX
    lin = srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)[image]
    out = np.stack([np.asarray(Image.fromarray(lin[..., i]).resize((W, H), how)) for i in range(3)], axis=-1)
    return linear_to_srgb(out).astype(np.float32), px, max(1.0, W / w, H / h)


def find_blends(rgb: np.ndarray, soft: float = 1.0, px: int = MAX_PX) -> tuple[np.ndarray, np.ndarray]:
    """Pixels that are only the soft edge between two colours.

    Such a pixel lies between two different colours, a step away on either side, and its own
    colour is a mix of those two. (The middle of a thin line is not: both its sides are the
    same colour.) Returns (mask, for each pixel the flat index of the pixel on the side it
    is closest to; a pixel that is no blend points to itself).
    """
    H, W = rgb.shape[:2]
    # Edges in a picture are one or two of its pixels wide. Looking further would take real
    # in-between colours of small details for edges, unless "further" is still a fraction of a
    # stitch: that far is safe, and catches blurry edges.
    steps = sorted({1, 2, max(1, px // 4), int(round(soft)), int(round(1.5 * soft))})
    reach = 2 * steps[-1] + 1
    busy = np.zeros((H, W), dtype=bool)
    for i in range(3):
        c = rgb[..., i]
        busy |= ndi.maximum_filter(c, reach) - ndi.minimum_filter(c, reach) > EDGE_STEP / 2
    y, x = np.nonzero(busy)
    here = rgb[y, x]
    best = np.full(len(y), EDGE_STEP, dtype=np.float32)
    side = np.full(len(y), -1, dtype=np.int64)
    for d in steps:
        for dy, dx in ((0, d), (d, 0), (d, d), (d, -d)):
            ya, xa = np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)
            yb, xb = np.clip(y - dy, 0, H - 1), np.clip(x - dx, 0, W - 1)
            a = rgb[ya, xa]
            ab = rgb[yb, xb] - a
            step2 = (ab * ab).sum(-1) + 1e-9
            step = np.sqrt(step2)
            ap = here - a
            t = (ap * ab).sum(-1) / step2  # 0: the colour on side a, 1: side b
            off = ap - t[:, None] * ab
            near = np.minimum(t, 1 - t)
            # well inside the mix (and visibly so), and on the straight line between the colours
            mix = (step > 1.05 * best) & (near > 0.08) & (near * step > 0.03) & (
                (off * off).sum(-1) < 0.0225 * step2)
            best = np.where(mix, step, best)
            side = np.where(mix, np.where(t < 0.5, ya * W + xa, yb * W + xb), side)
    mask = np.zeros((H, W), dtype=bool)
    to = np.arange(H * W).reshape(H, W)
    found = side >= 0
    mask[y[found], x[found]] = True
    to[y[found], x[found]] = side[found]
    return mask, to


def _bins(rgb: np.ndarray) -> np.ndarray:
    """Colour box of every pixel: 64 steps per channel, steps too small to see."""
    q = np.clip(rgb * 64, 0, 63).astype(np.int32)
    return (q[..., 0] << 12) | (q[..., 1] << 6) | q[..., 2]


def flat_colours(rgb: np.ndarray, blends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The picture's real colours, without the soft edges: (OKLab colours, pixels of each)."""
    keep = ~blends if not blends.all() else np.ones_like(blends)
    px = rgb[keep]
    b = _bins(px)
    n = np.bincount(b, minlength=1 << 18)
    used = np.flatnonzero(n)
    mean = np.stack([np.bincount(b, weights=px[:, i], minlength=1 << 18)[used] / n[used] for i in range(3)], axis=-1)
    return linear_to_oklab(srgb_to_linear(mean)), n[used].astype(float)


def sort_pixels(rgb: np.ndarray, blends: tuple[np.ndarray, np.ndarray], palette_lab: np.ndarray,
                distance) -> np.ndarray:
    """Palette index of every pixel: the nearest colour, and for the soft pixels along an edge
    the colour of the side they are closest to. ``distance(a, b)``: colour distances between two
    lists of OKLab colours."""
    q = (np.arange(64) + 0.5) / 64
    box = np.stack(np.meshgrid(q, q, q, indexing="ij"), axis=-1).reshape(-1, 3)
    nearest = distance(linear_to_oklab(srgb_to_linear(box)), np.asarray(palette_lab)).argmin(axis=1)
    labels = nearest[_bins(rgb)].astype(np.int16)
    mask, to = blends
    soft = np.flatnonzero(mask)
    if not len(soft):
        return labels
    flat_mask, flat_to, flat = mask.ravel(), to.ravel(), labels.ravel()
    end = flat_to[soft]
    for _ in range(6):  # a side can itself still be soft: go on to its side
        more = flat_mask[end]
        if not more.any():
            break
        end = np.where(more, flat_to[end], end)
    done = ~flat_mask[end]
    flat[soft[done]] = flat[end[done]]
    lost = np.zeros(labels.size, dtype=bool)
    lost[soft[~done]] = True
    return _fill_from_around(flat.reshape(labels.shape), lost.reshape(labels.shape))


def _fill_from_around(labels: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """``labels`` with every pixel of ``hole`` given the label of the nearest pixel outside it."""
    if not hole.any() or hole.all():
        return labels
    iy, ix = ndi.distance_transform_edt(hole, return_distances=False, return_indices=True)
    return labels[iy, ix]


def _areas(labels: np.ndarray, ink: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Connected areas of one colour: (area number of every pixel, size, colour of each area)."""
    ids = np.zeros(labels.shape, dtype=np.int32)
    sizes, colours, total = [], [], 0
    for k in np.unique(labels):
        mask = labels == k
        comp, n = ndi.label(mask, structure=np.ones((3, 3)) if k == ink else None)
        ids[mask] = comp[mask] + total - 1
        sizes.append(np.bincount(comp.ravel(), minlength=n + 1)[1:])
        colours.append(np.full(n, k))
        total += n
    return ids, np.concatenate(sizes), np.concatenate(colours)


def vote(labels: np.ndarray, soft: float, px: int) -> np.ndarray:
    """Every pixel takes the most common colour within about half a pixel of the original
    picture (and at least a sixth of a stitch): the frayed edges of a small, noisy or
    compressed picture become clean again."""
    size = 2 * int(round(max(soft, px / 6) / 2)) + 1
    kinds = np.unique(labels)
    best, out = np.full(labels.shape, -1.0, np.float32), labels
    for k in kinds:
        share = ndi.uniform_filter((labels == k).astype(np.float32), size, mode="nearest")
        better = share > best + 1e-4
        best, out = np.where(better, share, best), np.where(better, np.int16(k), out)
    return out


def drop_specks(labels: np.ndarray, px: int) -> np.ndarray:
    """Areas far smaller than a stitch (noise, compression marks) go to the colour around them."""
    ids, size, _ = _areas(labels)
    small = size < SPECK * px * px
    return _fill_from_around(labels, small[ids]) if small.any() and not small.all() else labels


def join_shading(labels: np.ndarray, rgb: np.ndarray, palette_lab: np.ndarray, soft: float, distance) -> np.ndarray:
    """One evenly shaded part, one colour.

    A part whose shading runs just past the halfway point between two yarns would get a corner in
    the second yarn, with an edge the picture doesn't have. Where there is no real edge between
    two touching areas, and the smaller one's own colour is about as close to the other yarn as
    to its own, it joins the bigger one. (A soft blush on a cheek is clearly its own colour and
    stays.)
    """
    ids, size, colour = _areas(labels)
    if len(size) < 2:
        return labels
    H, W = labels.shape
    lab = lambda y, x: linear_to_oklab(srgb_to_linear(rgb[y, x]))
    s = max(2, int(np.ceil(2 * soft)))
    pairs, steps = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a, b = ids[:H - dy, :W - dx], ids[dy:, dx:]
        y, x = np.nonzero(a != b)
        ia, ib = a[y, x], b[y, x]
        pa = lab(np.clip(y - s * dy, 0, H - 1), np.clip(x - s * dx, 0, W - 1))
        pb = lab(np.clip(y + (s + 1) * dy, 0, H - 1), np.clip(x + (s + 1) * dx, 0, W - 1))
        pairs.append(np.stack([np.minimum(ia, ib), np.maximum(ia, ib)], axis=-1))
        steps.append(np.linalg.norm(pa - pb, axis=-1))
    pairs, steps = np.concatenate(pairs), np.concatenate(steps)
    key = pairs[:, 0].astype(np.int64) * len(size) + pairs[:, 1]
    uniq, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    pal = np.asarray(palette_lab)
    gap = np.linalg.norm(pal[colour[pairs[:, 0]]] - pal[colour[pairs[:, 1]]], axis=-1)
    no_edge = np.bincount(inv.ravel(), weights=steps < 0.35 * gap) / n  # share of their border
    mean = np.stack([np.bincount(ids.ravel(), weights=rgb[..., i].ravel(), minlength=len(size)) / size
                     for i in range(3)], axis=-1)
    to_yarn = distance(linear_to_oklab(srgb_to_linear(mean)), pal)
    joined = np.arange(len(size))  # the area each one now belongs to
    total = size.copy()

    def root(a: int) -> int:
        while joined[a] != a:
            a = joined[a]
        return a

    for k in np.argsort(-n, kind="stable"):
        a, b = int(uniq[k] // len(size)), int(uniq[k] % len(size))
        if no_edge[k] < 0.5:
            continue
        a, b = root(a), root(b)
        small, big = (a, b) if total[a] < total[b] else (b, a)
        if colour[a] != colour[b] and to_yarn[small, colour[small]] > 0.6 * to_yarn[small, colour[big]]:
            joined[small] = big
            total[big] += total[small]
    return colour[np.array([root(a) for a in range(len(size))])][ids].astype(labels.dtype)


# ------------------------------------------------------------------ 2. even lines

def _edt(mask: np.ndarray, pad: int, indices: bool = False):
    """Distance to the nearest False pixel, as if the picture went on past its border."""
    m = np.pad(mask, pad, mode="edge")
    cut = (slice(pad, -pad), slice(pad, -pad))
    if not indices:
        return ndi.distance_transform_edt(m)[cut]
    d, (iy, ix) = ndi.distance_transform_edt(m, return_indices=True)
    h, w = mask.shape
    return d[cut], np.clip(iy[cut] - pad, 0, h - 1), np.clip(ix[cut] - pad, 0, w - 1)


def _ridge(mask: np.ndarray, px: int, slack: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(distance to the edge inside ``mask``, its middle lines, their width in stitches). The
    middle of a sloping line falls between the pixels: without ``slack`` (in pixels) it is only
    marked here and there."""
    d = _edt(mask, 2 * px)
    ridge = mask & (d >= ndi.maximum_filter(d, size=3) - slack)
    return d, ridge, (2 * d - 1) / px


def find_ink(labels: np.ndarray, px: int) -> int | None:
    """The colour the picture's lines are drawn in, or None when it has no lines: the colour
    with the greatest length of narrow strokes, if strokes are most of what it is used for."""
    rows, cols = labels.shape[0] / px, labels.shape[1] / px
    if px % 2 == 0:
        labels, px = labels[::2, ::2], px // 2  # sharp enough for this, and four times as fast
    best, ink = LINE_LENGTH * (rows + cols), None
    for k in np.unique(labels):
        _, ridge, width = _ridge(labels == k, px, slack=0.4)
        w = width[ridge]
        narrow = float((w <= LINE_MAX).sum())
        if narrow >= LINE_SHARE * len(w) and narrow / px > best:
            best, ink = narrow / px, int(k)
    return ink


def _gaps(mask: np.ndarray, outside: np.ndarray, px: int) -> np.ndarray:
    """The middle of the narrow areas between lines, up to one stitch wide, where lines may not
    grow: between lines close together (fingers, hatching) the colour needs its stitch too."""
    ridge = ~mask & (outside >= ndi.maximum_filter(outside, size=3)) & (outside >= px / 4)
    if not ridge.any():
        return ridge
    d, y, x = _edt(~ridge, 2 * px, indices=True)
    return ~mask & (d < np.minimum(outside[y, x], px / 2))


def even_lines(labels: np.ndarray, ink: int, px: int) -> tuple[np.ndarray, tuple[float, int]]:
    """Lines a whole number of stitches wide, at least one, in the same place.

    The picture's usual line width is rounded to whole stitches. Both edges of the lines then
    move in or out by half the difference, and with edges a whole number of stitches apart, they
    step at the same stitches: the line looks even. Parts thinner than a stitch (hairlines, the
    tips of tapered strokes) are drawn one stitch wide along their middle so they survive. Only
    when the chart is so small that the lines would cover the picture (``TAKES``) are they left
    out, and the areas beside them meet.
    Returns (labels, (width in the picture, width in the chart)).
    """
    mask = labels == ink
    inside, ridge, width = _ridge(mask, px)
    outside = _edt(~mask, 2 * px)
    # the width at which half the area of the lines is in thinner ones: noise hardly counts
    thin_enough = ridge & (width <= LINE_MAX)
    w = np.sort(width[thin_enough if thin_enough.any() else ridge])
    usual = float(w[np.searchsorted(np.cumsum(w), w.sum() / 2)])
    target = max(1, int(round(usual)))
    _, by, bx = _edt(mask, 2 * px, indices=True)
    beside = labels[by, bx]  # the picture with its lines filled in from both sides
    move = (target - usual) / 2 * px if usual >= 1 else 0.0
    signed = np.where(mask, 0.5 - inside, outside - 0.5)  # distance to the edge, below 0 inside
    if move < 0:  # small solid details (an eye, a nostril) are not lines: they keep their size
        comp, _ = ndi.label(mask, structure=np.ones((3, 3)))
        move = np.where(np.bincount(comp.ravel())[comp] <= DETAIL * px * px, 0.0, move)
    line = signed < move
    # Thin parts: where a disk one stitch wide does not fit, apart from the sharp corners of
    # wider parts (those stick out only a little).
    core = inside > px / 2
    wide = _edt(~core, 2 * px) < px / 2 if core.any() else core
    out = _edt(~wide, 2 * px) if wide.any() else np.full(mask.shape, np.inf)
    comp, n = ndi.label(mask & ~wide, structure=np.ones((3, 3)))
    if n:
        reach = ndi.maximum(out, comp, np.arange(1, n + 1))
        thin = np.concatenate([[False], np.asarray(reach) > 0.4 * px])[comp]
        middle = thin & ridge
        if middle.any():
            grown = line | ((_edt(~middle, 2 * px) < px / 2) & ~_gaps(mask, outside, px))
            # where lines are so close together that they would fill more than half the area
            # (hatching, fine shading), they stay as thin as they are
            share = ndi.uniform_filter(grown[::2, ::2].astype(np.float32), int(1.5 * px) | 1, mode="nearest")
            room = (share <= CROWDED).repeat(2, 0).repeat(2, 1)[:mask.shape[0], :mask.shape[1]]
            if usual < 1 and (line | (grown & room)).mean() - mask.mean() > TAKES:
                meet = (beside[:-1, :-1] != beside[1:, :-1]) | (beside[:-1, :-1] != beside[:-1, 1:])
                if (meet & mask[:-1, :-1]).sum() >= SHAPES * ridge.sum():
                    return np.where(mask & wide, np.int16(ink), beside), (usual, 0)
            line |= grown & room
    # what the line gives up goes to the area beside it
    return np.where(line, np.int16(ink), beside), (usual, target)


# ------------------------------------------------------------------ 3-5. to stitches

def stitch_cover(drawing: Drawing, n_colours: int) -> np.ndarray:
    """Share of each stitch that each colour fills, (rows, cols, colours)."""
    rows, cols = drawing.shape
    px = drawing.px
    cell = (np.arange(rows * px) // px)[:, None] * cols + (np.arange(cols * px) // px)[None]
    key = cell * n_colours + drawing.labels
    return np.bincount(key.ravel(), minlength=rows * cols * n_colours).reshape(rows, cols, n_colours) / px ** 2


class Lines:
    """Where the picture has a line between two neighbouring stitches."""

    def __init__(self, drawing: Drawing):
        self.ink = drawing.ink
        rows, cols = drawing.shape
        px = drawing.px
        self._fill = fill = (drawing.labels != drawing.ink).reshape(rows, px, cols, px)
        self._known: dict[tuple[int, int, int, int], bool] = {}
        # Quick test first: the line can only pass between two stitches when it crosses every
        # pixel row (or column) that runs from one to the other.
        across, down = (~fill).any(axis=3), (~fill).any(axis=1)
        self.right = (across[:, :, :-1] | across[:, :, 1:]).all(axis=1)  # each stitch and the next
        self.below = (down[:-1] | down[1:]).all(axis=2)  # each stitch and the one below

    def between(self, r: int, c: int, r2: int, c2: int) -> bool:
        """Does a line separate these two touching stitches: is there no way from the main
        coloured part of one to that of the other without crossing it?"""
        if self.ink is None:
            return False
        if (r2, c2) < (r, c):
            r, c, r2, c2 = r2, c2, r, c
        if not (self.right[r, c] if r == r2 else self.below[r, c]):
            return False
        key = (r, c, r2, c2)
        if key not in self._known:
            one, two = self._fill[r, :, c], self._fill[r2, :, c2]
            comp, _ = ndi.label(np.concatenate([one, two], axis=1 if r == r2 else 0))
            first, second = np.split(comp, 2, axis=1 if r == r2 else 0)
            a, b = np.bincount(first.ravel(), minlength=2), np.bincount(second.ravel(), minlength=2)
            a[0] = b[0] = 0
            self._known[key] = bool(a.any() and b.any() and a.argmax() != b.argmax())
        return self._known[key]


def leaks(grid: np.ndarray, lines: Lines) -> list[tuple[int, int, int, int]]:
    """Pairs of touching stitches that have a line between them in the picture but no line
    stitch in the chart: places where colour runs across a line. (row, col, row, col) each."""
    if lines.ink is None:
        return []
    fill = grid != lines.ink
    r, c = np.nonzero(lines.right & fill[:, :-1] & fill[:, 1:])
    r2, c2 = np.nonzero(lines.below & fill[:-1] & fill[1:])
    pairs = [(a, b, a, b + 1) for a, b in zip(r.tolist(), c.tolist())]
    pairs += [(a, b, a + 1, b) for a, b in zip(r2.tolist(), c2.tolist())]
    return [p for p in pairs if lines.between(*p)]


def close_leaks(grid: np.ndarray, lines: Lines, cover: np.ndarray) -> np.ndarray:
    """Every place where colour would run across a line gets a line stitch, where most ink is."""
    g = grid.copy()
    for r, c, r2, c2 in leaks(g, lines):
        if g[r, c] != lines.ink and g[r2, c2] != lines.ink:
            here = cover[r, c, lines.ink] >= cover[r2, c2, lines.ink]
            g[(r, c) if here else (r2, c2)] = lines.ink
    return g


_RING = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))  # odd: shares an edge


def _pieces(mask: int, diagonal: bool) -> int:
    """In how many pieces the marked stitches of the ring around a stitch are (bit i of ``mask``:
    ``_RING[i]``), counting only pieces that touch the stitch. ``diagonal``: do corners touch."""
    on = [bool(mask >> i & 1) for i in range(8)]
    seen, n = [False] * 8, 0
    for s in (range(8) if diagonal else (1, 3, 5, 7)):
        if not on[s] or seen[s]:
            continue
        n += 1
        todo = [s]
        seen[s] = True
        while todo:
            a = todo.pop()
            for b in (a + 1, a - 1) + ((a + 2, a - 2) if diagonal and a % 2 else ()):
                b %= 8
                if on[b] and not seen[b]:
                    seen[b] = True
                    todo.append(b)
    return n


_PIECES = [[_pieces(m, d) for m in range(256)] for d in (False, True)]


def settle(grid: np.ndarray, cover: np.ndarray, lines: Lines, calm: float = CALM,
           max_rounds: int = 12) -> np.ndarray:
    """Give stitches that two colours share almost equally to the one with the calmer edge.

    Minimises (share of the stitch covered by another colour) + ``calm`` x (length of the edges
    between colours, corners counting half). A stitch only changes when that leaves every line
    and area in one piece around it, and never where it would let colour across a line.
    """
    g = grid.copy()
    rows, cols = g.shape
    ink = -1 if lines.ink is None else lines.ink
    ids, size, _ = _areas(g, lines.ink)
    detail = size[ids] <= DETAIL
    differs = np.zeros(g.shape, dtype=bool)
    differs[:, 1:] |= g[:, 1:] != g[:, :-1]
    differs[:, :-1] |= g[:, 1:] != g[:, :-1]
    differs[1:] |= g[1:] != g[:-1]
    differs[:-1] |= g[1:] != g[:-1]
    todo = list(zip(*np.nonzero(differs)))
    for _ in range(max_rounds):
        touched = set()
        for r, c in todo:
            if detail[r, c]:
                continue
            a = g[r, c]
            ring = [g[min(max(r + dy, 0), rows - 1), min(max(c + dx, 0), cols - 1)] for dy, dx in _RING]
            share = cover[r, c]

            def cost(k):
                return calm * sum(1.0 if i % 2 else 0.5 for i, v in enumerate(ring) if v != k) - share[k]

            best, new = cost(a) - 1e-9, a
            for b in sorted({int(v) for v in ring[1::2]} - {int(a)}):
                if share[b] < 0.2 or cost(b) >= best:
                    continue
                was = sum((v == a) << i for i, v in enumerate(ring))
                will = sum((v == b) << i for i, v in enumerate(ring))
                if _PIECES[int(a == ink)][was] != 1 or _PIECES[int(b == ink)][will] != 1:
                    continue
                if a == ink and any(
                        0 <= r + dy < rows and 0 <= c + dx < cols and g[r + dy, c + dx] != ink
                        and lines.between(r, c, r + dy, c + dx) for dy, dx in _RING[1::2]):
                    continue
                best, new = cost(b), b
            if new != a:
                g[r, c] = new
                touched.update((r + dy, c + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                               if 0 <= r + dy < rows and 0 <= c + dx < cols)
        if not touched:
            break
        todo = sorted(touched)
    return g


def flatten_bumps(grid: np.ndarray, cover: np.ndarray, calm: float = CALM) -> np.ndarray:
    """Take out short bumps in straight edges: a few stitches in a row that stick out one row (or
    column) from the edge, only because the edge runs close to halfway through the stitches
    there. Also moves a one-stitch line back where it steps aside for a few stitches. Works on
    whole bumps, which ``settle`` (one stitch at a time) cannot."""
    g = grid.copy()
    for _ in range(4):
        before = g.copy()
        for flip in (False, True):
            view, cov = (g.T, cover.transpose(1, 0, 2)) if flip else (g, cover)
            rows, cols = view.shape
            for side in (-1, 1):  # the bump sticks out down (1) or up (-1)
                for r in range(rows):
                    back, out = r - side, r + side
                    if not 0 <= back < rows:
                        continue
                    row = view[r]
                    cuts = np.flatnonzero(row[1:] != row[:-1]) + 1
                    for s, e in zip(cuts[:-1].tolist(), cuts[1:].tolist()):
                        a, b = row[s], row[s - 1]
                        if e - s > BUMP or row[e] != b or row[s] != a:
                            continue
                        if 0 <= out < rows and (view[out, s:e] != b).any():
                            continue
                        loss = (cov[r, s:e, a] - cov[r, s:e, b]).sum()
                        behind = view[back, s - 1:e + 1]
                        if (behind == a).all():  # a bump on an edge
                            if loss < 3 * calm:
                                row[s:e] = b
                        elif behind[0] == a and behind[-1] == a and (behind[1:-1] == behind[1]).all():
                            other = behind[1]  # a one-stitch line steps aside: move it back
                            loss += (cov[back, s:e, other] - cov[back, s:e, a]).sum()
                            if loss < 4 * calm:
                                row[s:e] = b
                                view[back, s:e] = a
        if (g == before).all():
            break
    return g


def merge_patches(grid: np.ndarray, cover: np.ndarray, ink: int | None, min_patch: int) -> np.ndarray:
    """Patches under ``min_patch`` stitches take the colour around them that fills most of them
    in the picture. Stitches of a line also count as joined at their corners."""
    g = grid.copy()
    if min_patch <= 1:
        return g
    for _ in range(20):
        ids, size, colour = _areas(g, ink)
        small = np.flatnonzero(size < min_patch)
        if not len(small) or len(size) == 1:
            break
        done = np.zeros(g.shape, dtype=bool)
        where = ndi.find_objects(ids + 1)
        changed = False
        for k in small[np.argsort(size[small], kind="stable")]:
            box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in where[k])
            mask = ids[box] == k
            edge = ndi.binary_dilation(mask) & ~mask
            if done[box].any() or not edge.any():
                continue  # its surroundings just changed: next round
            around, touching = np.unique(g[box][edge], return_counts=True)
            fills = cover[box][mask].sum(axis=0)[around]
            g[box][mask] = around[np.lexsort((-touching, -np.round(fills, 2)))[0]]
            done[box] = True
            changed = True
        if not changed:
            break
    return g


def keep_areas(grid: np.ndarray, drawing: Drawing, lines: Lines, cover: np.ndarray, min_patch: int) -> np.ndarray:
    """Areas of at least a stitch or so that ended up with too few stitches to keep (under
    ``min_patch``), because their edges fall badly between the stitches, get the stitches they
    fill best."""
    g = grid.copy()
    rows, cols = g.shape
    px = drawing.px
    ids, size, colour = _areas(drawing.labels, drawing.ink)
    fits = np.flatnonzero((size >= KEEP * px * px) & (size <= 4 * DETAIL * px * px) & (colour != drawing.ink))
    if not len(fits):
        return g
    where = ndi.find_objects(ids + 1)
    for k in fits[np.argsort(-size[fits], kind="stable")]:
        rs, cs = where[k]
        r0, r1, c0, c1 = rs.start // px, (rs.stop - 1) // px + 1, cs.start // px, (cs.stop - 1) // px + 1
        part = (ids[r0 * px:r1 * px, c0 * px:c1 * px] == k).reshape(r1 - r0, px, c1 - c0, px).mean(axis=(1, 3))
        has = (g[r0:r1, c0:c1] == colour[k]) & (part > 0.1)
        if has.sum() >= min_patch:
            continue
        want = max(min_patch, int(round(size[k] / px ** 2)))
        mine = [(int(r) + r0, int(c) + c0) for r, c in zip(*np.nonzero(has))]
        while len(mine) < want:
            best, at = 0.25, None
            for r, c in zip(*np.nonzero(part > best)):
                r, c = int(r) + r0, int(c) + c0
                if (r, c) in mine or g[r, c] != drawing.ink or part[r - r0, c - c0] <= best:
                    continue
                near = [(r + dy, c + dx) for dy, dx in _RING[1::2] if 0 <= r + dy < rows and 0 <= c + dx < cols]
                if mine and not any(n in mine for n in near):
                    continue
                if any(n not in mine and g[n] != drawing.ink and lines.between(r, c, *n) for n in near):
                    continue
                best, at = part[r - r0, c - c0], (r, c)
            if at is None:
                break
            mine.append(at)
        if len(mine) >= min_patch:
            for r, c in mine:
                g[r, c] = colour[k]
    return g


def to_stitches(drawing: Drawing, n_colours: int, min_patch: int = 2) -> np.ndarray:
    """Steps 3 to 5: the colour of every stitch, (rows, cols)."""
    cover, lines = stitch_cover(drawing, n_colours), Lines(drawing)
    grid = close_leaks(cover.argmax(axis=-1), lines, cover)
    grid = flatten_bumps(settle(grid, cover, lines), cover)
    if drawing.ink is not None:
        grid = keep_areas(grid, drawing, lines, cover, min_patch)
    grid = merge_patches(grid, cover, drawing.ink, min_patch)
    return close_leaks(grid, lines, cover)


def stitch_colours(rgb: np.ndarray, drawing: Drawing, grid: np.ndarray) -> np.ndarray:
    """The picture's colour that each stitch stands for, in OKLab (rows, cols, 3): the average of
    the part of the stitch that has the stitch's colour, so without the neighbours' share. Where
    that is hardly any (a line made a little wider), the average of everything in that colour."""
    rows, cols = drawing.shape
    px = drawing.px
    labels = drawing.labels if drawing.sorted is None else drawing.sorted
    same = labels == np.repeat(np.repeat(grid, px, axis=0), px, axis=1)
    cell = ((np.arange(rows * px) // px)[:, None] * cols + (np.arange(cols * px) // px)[None])[same]
    lin = srgb_to_linear(rgb[same])
    n = np.bincount(cell, minlength=rows * cols)
    total = np.stack([np.bincount(cell, weights=lin[:, i], minlength=rows * cols) for i in range(3)], axis=-1)
    g = grid.ravel()
    k = int(max(g.max(), labels.max())) + 1
    per = np.bincount(g, weights=n, minlength=k)
    mean = np.stack([np.bincount(g, weights=total[:, i], minlength=k) for i in range(3)], axis=-1)
    mean = mean / np.maximum(per, 1)[:, None]
    enough = n >= px * px / 5  # less than that is only the soft edge of it
    out = np.where(enough[:, None], total / np.maximum(n, 1)[:, None], mean[g])
    return linear_to_oklab(out).reshape(rows, cols, 3)


def outside_lines(grid: np.ndarray, drawing: Drawing, n_colours: int) -> float:
    """Share of the stitches whose colour is hardly there (under a fifth of the stitch) in the
    picture: colour outside the lines, or lines that are not where the picture has them."""
    cover = stitch_cover(drawing, n_colours)
    return float((np.take_along_axis(cover, grid[..., None], axis=-1) < 0.2).mean())


def sort_drawing(rgb: np.ndarray, px: int, soft: float, blends: tuple[np.ndarray, np.ndarray],
                 palette_rgb: list, distance) -> Drawing:
    """Steps 1 and 2: the picture in yarn colours with even lines."""
    pal = np.array([rgb8_to_oklab(np.array(c)) for c in palette_rgb])
    labels = drop_specks(vote(sort_pixels(rgb, blends, pal, distance), soft, px), px)
    labels = join_shading(labels, rgb, pal, soft, distance)
    ink = find_ink(labels, px)
    if ink is None:
        return Drawing(labels, px, None)
    even, width = even_lines(labels, ink, px)
    return Drawing(even, px, ink, width, labels)
