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
2. **Join areas without an edge** (``join_areas``). Paper grain, brush strokes and soft shading
   cross the halfway point between two yarns all the time. Neighbouring areas join when the
   picture has no real edge between them and the change of colour is small.
3. **Even out the lines** (``even_lines``). Lines a pixel or so wide are blends in the picture; they
   are first followed from end to end (``find_hairlines``). Then both sides of every line are moved
   a little (a fraction of a stitch) so it is a whole number of stitches wide, counted along the row
   or the column, whichever is shorter. (Measured straight across, a sloping line would take 1.4
   times as many stitches in each row as a straight one, and small charts would clog up.) Bold and
   thin lines in one picture each go by their own width.
4. **Fit small details** (``fit_details``): an eye or a letter that falls badly between the
   stitches moves by up to half a stitch, so two equal eyes come out equal. It never moves over
   its own outline.
5. **Fill the stitches** (``to_stitches``). Each stitch takes the colour in its middle. Lines are then
   thinned to exactly their width (``thin_lines``), and bends get a flat top instead of a
   single stitch sticking out (``flatten_bends``, ``trim``). Two stitches that have a line between
   them in the picture never touch in the chart (``close_leaks``).

The building blocks are standard: giving whole areas, not averaged colours, to the output
pixels and keeping which areas touch (Chen & Peng, "Topology-Preserving Downsampling of Binary
Images", 2024); region merging on a trade-off between fit and border length (Mumford & Shah 1989;
Koepfler, Lopez & Morel 1994); thinning that never breaks a line (Zhang & Suen 1984); following
faint lines from where they are clear (hysteresis, Canny 1986); moving
details onto the grid, as fonts do ("hinting"); and the rules pixel artists follow for lines and
bends (Inglis, Vogel & Kaplan, "Rasterizing and antialiasing vector line art in the pixel art
style", 2013).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .color import linear_to_eye, linear_to_oklab, linear_to_srgb, rgb8_to_eye, rgb8_to_oklab, srgb_to_linear

# The picture is worked on at this many pixels per stitch (fewer for very big charts, so the
# whole stays under MAX_PIXELS).
MAX_PX, MIN_PX = 8, 6
MAX_PIXELS = 3_000_000
# Thin lines are looked for in more detail than that, up to this size.
FINE_PIXELS = 4_000_000

# Two sides of an edge differ at least this much (distance in sRGB, 0 to 1.73).
EDGE_STEP = 0.12
# Areas smaller than this (in stitches) are noise, not part of the drawing.
SPECK = 0.12
# Joining areas: what a stitch side of border without an edge is worth, in colour distance x
# stitches. Colours much further apart than DIFFERENT never join.
JOIN = 0.07
DIFFERENT = 0.13
# ... unless the shading runs on from one into the other and the smaller area's own colour is about
# halfway: at least this share as far from its yarn as from the other one.
HALFWAY = 0.6

# A colour is used for lines when at least this share of its length is at most LINE_MAX wide ...
LINE_SHARE = 0.6
LINE_MAX = 3.5
# ... those narrow parts are at least this share of its area ...
LINE_AREA = 0.2
# ... and all its lines together are at least this long, as a share of the chart's rows + columns.
LINE_LENGTH = 0.25
# A line only a pixel or so wide is never fully its own colour in the picture. It is followed where at
# least FAINT of it shows, as long as somewhere it is CLEAR, for at least a stitch.
FAINT, CLEAR = 0.22, 0.45
# Its own colour is at least this far from what is beside it (distance in sRGB).
STANDS_OUT = 0.3
# Thin lines are really black (or whatever the darkest yarn is) when they are nearly that in some places.
NEARLY = 0.9
# ... and there are thin dark lines where a narrow place is this much darker than both its sides.
THIN_STEP = 0.2
# ... if they cover at least this share of the picture.
THIN_SHARE = 0.002
# ... and are drawn in one colour: this much of what shows of it is nearly the same. (Shadows, whiskers and
# brush strokes are in all sorts of colours.)
THIN_ALIKE = 0.66
# Lines are made this much (in stitches) narrower than their whole number, so they never touch one
# stitch too many.
TIGHT = 0.12
# Thin lines are not widened where that would make more than this share of the area line.
CROWDED = 0.5
# On a small chart a line of one stitch is far wider than in the picture. When that would take
# more than this share of the chart away from the colours, the lines are left out. Not in a line
# drawing though: at least SHAPES of their length must lie between two different colours, so the
# shapes show without them.
TAKES = 0.12
SHAPES = 0.6
DENSE = 0.66  # with the lines left out, a place that is this much line is a dark area
# Areas between lines of at least this many stitches always get a place in the chart.
KEEP = 1.0
# A separate dot in the colour of the lines (a pupil) gets one when it fills this much of the smallest
# patch the chart may have.
DOT = 0.3
# Details up to this many stitches (an eye, a button) are kept, and moved to where they fit best.
DETAIL = 30
DETAIL_SIDE = 9
# How much the middle of a stitch counts more than its edges when its colour is chosen: the width of
# a bell curve, in stitches.
MIDDLE = 0.35
# A single stitch that sticks out stays when the picture fills it with that colour for this share.
STICKS_OUT = 0.7


@dataclass
class Drawing:
    """The picture sorted into yarn colours, ``px`` x ``px`` pixels per stitch."""

    labels: np.ndarray  # (rows*px, cols*px) index into the palette
    px: int
    ink: int | None  # the colour of the lines, if the picture has lines
    line_width: tuple[float, int] | None = None  # in stitches: in the picture, in the chart
    sorted: np.ndarray | None = None  # ``labels`` before the lines were evened out
    # (rows, cols) how many stitches wide the line at each stitch should be; 0 where the colour of
    # the lines fills an area (a pupil, black hair). None: ``line_width`` everywhere.
    wide: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.labels.shape[0] // self.px, self.labels.shape[1] // self.px


# ------------------------------------------------------------------ 1. sort the pixels

def _resize(image: np.ndarray, H: int, W: int) -> np.ndarray:
    """The picture at another size, sRGB 0-1."""
    # (Hamming: sharp, and unlike bicubic it can't overshoot and draw a false rim along edges.)
    how = Image.Resampling.HAMMING if H >= image.shape[0] else Image.Resampling.BOX
    lin = srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)[image]
    out = np.stack([np.asarray(Image.fromarray(lin[..., i]).resize((W, H), how)) for i in range(3)], axis=-1)
    return linear_to_srgb(out).astype(np.float32)


def resample(image: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, int, float]:
    """The picture with a whole number of pixels per stitch: (sRGB 0-1, pixels per stitch,
    how many of these pixels one pixel of the picture is wide, at least 1)."""
    h, w = image.shape[:2]
    # a small picture has no detail to fill more than a few pixels for each of its own
    enough = max(MIN_PX + 2, 3 * max(h / rows, w / cols))
    px = int(np.clip(np.sqrt(MAX_PIXELS / (rows * cols)), MIN_PX, min(enough, MAX_PX)))
    H, W = rows * px, cols * px
    return _resize(image, H, W), px, max(1.0, W / w, H / h)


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
            step2 = np.einsum("ij,ij->i", ab, ab) + 1e-9
            step = np.sqrt(step2)
            ap = here - a
            t = np.einsum("ij,ij->i", ap, ab) / step2  # 0: the colour on side a, 1: side b
            off = ap - t[:, None] * ab
            near = np.minimum(t, 1 - t)
            # well inside the mix (and visibly so), and on the straight line between the colours
            mix = (step > 1.05 * best) & (near > 0.08) & (near * step > 0.03) & (
                np.einsum("ij,ij->i", off, off) < 0.0225 * step2)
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


def join_areas(labels: np.ndarray, rgb: np.ndarray, blends: np.ndarray, palette_rgb: list, soft: float,
               px: int) -> np.ndarray:
    """Neighbouring areas become one colour where the picture has no edge between them.

    Starting from the smallest, each area takes the colour of the neighbour that gains the most:
    ``JOIN`` for every stitch side of border that goes away (as far as the picture has no edge there)
    against its area x how much further its own colour is from the new yarn than from the old one.
    A soft blush on a cheek is clearly its own colour and stays; the grain of a scanned card, and
    the corner of an evenly shaded part that just passes the halfway point between two yarns, go.
    """
    ids, size, colour = _areas(labels)
    n = len(size)
    if n < 2:
        return labels
    H, W = labels.shape
    pal = rgb8_to_eye(np.array(palette_rgb))
    eye = linear_to_eye(srgb_to_linear(rgb)).astype(np.float32)
    # the colour of each area, without its soft edges
    weight = np.where(blends, 0.02, 1.0).ravel()
    flat = ids.ravel()
    mean = np.stack([np.bincount(flat, weights=eye[..., i].ravel() * weight, minlength=n) for i in range(3)], axis=-1)
    mean /= np.bincount(flat, weights=weight, minlength=n)[:, None]
    # how big the step in the picture is at every bit of border: looked at close by and further off
    pairs, steps = [], []
    reach = sorted({max(1, int(round(0.6 * soft))), max(1, int(np.ceil(1.2 * soft)))})
    for dy, dx in ((0, 1), (1, 0)):
        a, b = ids[:H - dy, :W - dx], ids[dy:, dx:]
        y, x = np.nonzero(a != b)
        a, b = a[y, x], b[y, x]
        step = np.zeros(len(y))
        for s in reach:
            one = eye[np.clip(y - s * dy, 0, H - 1), np.clip(x - s * dx, 0, W - 1)]
            two = eye[np.clip(y + (s + 1) * dy, 0, H - 1), np.clip(x + (s + 1) * dx, 0, W - 1)]
            step = np.maximum(step, np.linalg.norm(one - two, axis=-1))
        pairs.append(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=-1))
        steps.append(step)
    pairs, steps = np.concatenate(pairs), np.concatenate(steps)
    # (past a thin line the picture is the same on both sides, but the line itself is not)
    steps = np.maximum(steps, np.linalg.norm(mean[pairs[:, 0]] - mean[pairs[:, 1]], axis=-1) - 0.1)
    gap = np.linalg.norm(pal[colour[pairs[:, 0]]] - pal[colour[pairs[:, 1]]], axis=-1)
    no_edge = np.exp(-(steps / np.maximum(0.6 * gap, 0.03)) ** 2) / (1 + (gap / DIFFERENT) ** 4)
    uniq, inv = np.unique(pairs[:, 0].astype(np.int64) * n + pairs[:, 1], return_inverse=True)
    worth = JOIN * np.bincount(inv.ravel(), weights=0.04 + no_edge) / px
    shaded = np.bincount(inv.ravel(), weights=steps < 0.35 * gap) >= 0.5 * np.bincount(inv.ravel())
    shaded = set(uniq[shaded].tolist())
    beside: list[dict[int, float]] = [{} for _ in range(n)]
    for key, v in zip(uniq.tolist(), worth.tolist()):
        a, b = divmod(key, n)
        beside[a][b] = beside[b][a] = v
    cost = np.linalg.norm(mean[:, None] - pal[None], axis=-1) * (size / px ** 2)[:, None]

    now, big = colour.copy(), size.astype(float)
    joined, there, version = np.arange(n), np.ones(n, dtype=bool), np.zeros(n, dtype=int)

    def best(a: int) -> int:
        """The neighbour whose colour ``a`` had better take, or -1."""
        gains: dict[int, float] = {}
        for b, v in beside[a].items():
            gains[now[b]] = gains.get(now[b], 0.0) + v
        gain, to = 0.0, -1
        for b in beside[a]:
            less = HALFWAY if (min(a, b) * n + max(a, b)) in shaded else 1.0
            g = gains[now[b]] - (less * cost[a, now[b]] - cost[a, now[a]])
            if g > gain:
                gain, to = g, b
        return to

    todo = [(big[a], a, 0) for a in range(n) if best(a) >= 0]
    heapq.heapify(todo)
    while todo:
        _, a, v = heapq.heappop(todo)
        if not there[a] or v != version[a]:
            continue
        to = best(a)
        if to < 0:
            continue
        group = [a] + [b for b in beside[a] if now[b] == now[to]]
        main = max(group[1:], key=lambda b: big[b])
        for b in group:
            if b == main:
                continue
            joined[b], there[b] = main, False
            big[main] += big[b]
            cost[main] += cost[b]
            for q, v in beside[b].items():
                beside[q].pop(b, None)
                if q not in group:
                    beside[main][q] = beside[q][main] = beside[main].get(q, 0.0) + v
            beside[b] = {}
        beside[main] = {q: v for q, v in beside[main].items() if there[q]}
        for q in [main, *beside[main]]:
            version[q] += 1
            heapq.heappush(todo, (big[q], q, int(version[q])))

    def root(a: int) -> int:
        while joined[a] != a:
            joined[a] = a = joined[joined[a]]
        return a

    return now[np.array([root(a) for a in range(n)])][ids].astype(labels.dtype)


# ------------------------------------------------------------------ 3. even lines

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
    most = min(LINE_MAX, min(rows, cols) / 6)  # (on a tiny chart, everything is only a few stitches wide)
    for k in np.unique(labels):
        mask = labels == k
        inside, ridge, width = _ridge(mask, px, slack=0.4)
        narrow = ridge & (width <= most)
        length = narrow.sum() / px
        if length <= best or narrow.sum() < LINE_SHARE * ridge.sum():
            continue
        # (a big area has short narrow parts too, in its corners)
        middle = narrow & (inside >= ndi.maximum_filter(inside, size=3))
        if width[middle].sum() / px >= LINE_AREA * mask.sum() / px ** 2:
            best, ink = length, int(k)
    return ink


def _reach(soft: float) -> int:
    """How far from the middle of a thin line it is certain to be over, in pixels."""
    return int(np.ceil(2.4 * soft)) + 1


def _between(pixel: np.ndarray, one: np.ndarray, two: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """How much of ``colour`` is mixed into these pixels, if the rest of them is one or both of the
    colours on their two sides; 0 where they are no such mix. One pixel per row."""
    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    parts, fars = [], []
    for side in (one, two):  # the colour and one of the sides
        to_colour, to_here = colour - side, pixel - side
        far = dot(to_colour, to_colour)
        part = dot(to_colour, to_here) / np.maximum(far, 1e-6)
        off = dot(to_here, to_here) - part ** 2 * far  # how far it is from the straight line between those
        part[off > (0.4 * part) ** 2 * far] = 0
        parts.append(part)
        fars.append(far)
    both = np.minimum(*parts)
    # a line between two different colours has some of either: pixel = one + a (colour - one) + b (two - one)
    u, v, p = colour - one, two - one, pixel - one
    uu, vv, uv, up, vp = fars[0], dot(v, v), dot(u, v), dot(u, p), dot(v, p)
    det = uu * vv - uv ** 2
    plain = (vv > 0.15 ** 2) & (det > 0.1 * uu * vv)  # (otherwise the three are nearly in line)
    det = np.where(plain, det, 1)
    a, b = (up * vv - vp * uv) / det, (vp * uu - up * uv) / det
    off = dot(p, p) - a * up - b * vp
    plain &= (a > 0) & (b > 0) & (a + b < 1) & (off <= (0.4 * a) ** 2 * uu)
    out = np.maximum(both, np.where(plain, a, 0))
    out[np.minimum(*fars) < STANDS_OUT ** 2] = 0  # a side that is nearly the colour itself
    return out


def line_share(rgb: np.ndarray, colour, soft: float) -> tuple[np.ndarray, np.ndarray]:
    """How much of ``colour`` (sRGB 8 bit) a pixel has more than the pixels on both sides of it (0: none, 1: it
    is that colour and its sides have nothing of it), in the direction where that is the most; and
    whether the pixel is the middle of such a line."""
    colour = np.asarray(colour, dtype=np.float32) / 255.0
    H, W = rgb.shape[:2]
    share, middle = np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=bool)
    reaches = [int(np.ceil(1.2 * soft)) + 1, _reach(soft)]
    # only pixels nearer to the colour than something close by can be on a line
    apart = np.sqrt(((rgb - colour) ** 2).sum(axis=-1))
    y, x = np.nonzero(ndi.maximum_filter(apart, 2 * reaches[-1] + 1) - apart > 0.5 * FAINT * STANDS_OUT)
    pixel = rgb[y, x]
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        best = np.zeros(len(y), dtype=np.float32)
        for reach in reaches:
            step = reach if not (dy and dx) else max(1, int(round(reach * 0.71)))
            one, two = (rgb[np.clip(y + d * dy, 0, H - 1), np.clip(x + d * dx, 0, W - 1)] for d in (step, -step))
            best = np.maximum(best, _between(pixel, one, two, colour))
        across = np.zeros((H + 2, W + 2), dtype=np.float32)
        across[y + 1, x + 1] = best
        top = (best >= across[y + 1 + dy, x + 1 + dx]) & (best > across[y + 1 - dy, x + 1 - dx])
        better = best > share[y, x]
        middle[y, x] = np.where(better, top, middle[y, x])
        share[y, x] = np.where(better, best, share[y, x])
    return share, middle


class ThinLines:
    """The thin lines in a picture. The picture is worked on at a few pixels per stitch; a thin line
    can be far less than one of those. So it is looked for in the picture itself, or at least in more
    detail (``image``)."""

    def __init__(self, rgb: np.ndarray, px: int, soft: float, image: np.ndarray | None = None):
        self.rgb, self.px, self.soft, self.more = rgb, px, soft, 1
        self._known: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._colour: np.ndarray | None = None
        if image is not None:
            H, W = rgb.shape[:2]
            h, w = image.shape[:2]
            self.more = max(1, min(int(np.ceil(max(h / H, w / W) - 0.05)), int(np.sqrt(FINE_PIXELS / (H * W)))))
            if self.more > 1:
                self.rgb = _resize(image, H * self.more, W * self.more)
                self.soft = max(1.0, W * self.more / w, H * self.more / h)

    def _blocks(self, a: np.ndarray) -> np.ndarray:
        """The highest value in each of the picture's working pixels."""
        n = self.more
        return a if n == 1 else a.reshape(a.shape[0] // n, n, a.shape[1] // n, n).max(axis=(1, 3))

    def of(self, colour) -> tuple[np.ndarray, np.ndarray]:
        """``line_share`` of this colour for each of the picture's working pixels."""
        key = tuple(int(c) for c in colour)
        if key not in self._known:
            self._known[key] = tuple(self._blocks(a) for a in line_share(self.rgb, colour, self.soft))
        return self._known[key]

    def colour(self) -> np.ndarray | None:
        """The colour of the picture's thin dark lines (OKLab), or None when it has none, or in all sorts of
        colours."""
        if self._colour is None:
            light = self.rgb @ np.array([0.3, 0.59, 0.11], dtype=np.float32)
            on = ndi.grey_closing(light, 2 * _reach(self.soft) + 1) - light > THIN_STEP
            ids, n = ndi.label(on, np.ones((3, 3)))
            stitch = self.px * self.more
            long = [max(b[0].stop - b[0].start, b[1].stop - b[1].start) >= stitch for b in ndi.find_objects(ids)]
            on = np.array([False] + long)[ids]
            # a thin line shows its own colour only here and there: where it is darkest
            best = on & (light <= ndi.minimum_filter(np.where(on, light, 2), 2 * stitch + 1) + 0.03)
            self._colour = np.zeros(0)
            if on.mean() > THIN_SHARE:
                seen = linear_to_oklab(srgb_to_linear(self.rgb[best]))
                middle = np.median(seen, axis=0)
                if (np.sqrt(((seen - middle) ** 2).sum(axis=-1)) < 0.05).mean() > THIN_ALIKE:
                    self._colour = middle
        return self._colour if len(self._colour) else None


def blend_of_lines(labels: np.ndarray, dark: int, share: np.ndarray, middle: np.ndarray, soft: float) -> int | None:
    """A yarn that was only chosen for thin lines which are really drawn in the ``dark`` colour, but
    are too thin to show it everywhere (thin black lines on skin look dark brown), or None. Lines that are
    really brown are nowhere nearly black."""
    line = middle & (share >= FAINT)
    on = ndi.binary_dilation(line, np.ones((3, 3)), iterations=int(np.ceil(soft / 2)))
    all_of, on_line = np.bincount(labels.ravel()), np.bincount(labels[on], minlength=labels.max() + 1)
    for k in np.flatnonzero(on_line > 0.5 * all_of):
        if k != dark:
            clear = share[line & (labels == k)]
            if len(clear) and np.percentile(clear, 90) >= NEARLY:
                return int(k)
    return None


def find_hairlines(labels: np.ndarray, ink: int, share: np.ndarray, middle: np.ndarray, soft: float,
                   px: int) -> np.ndarray:
    """Lines a pixel or so wide, whole.

    Such a line is a blend of its own colour and what lies beside it, here more and there less, so
    sorting the pixels by colour leaves a row of dashes or nothing at all. But it is still darker (or
    whatever its colour is) than both its sides (``line_share``). Where it is that by a fair share, there
    is a line, if it goes on for a while and is clear somewhere (hysteresis, as in Canny's edge
    detector)."""
    line = middle & (share >= FAINT)  # one pixel wide, so lines that are there already get no wider
    drawn = labels == ink
    if not line.any():
        return labels
    # a dot (a pupil) stays as it is: what little seems to stick out of it is no line
    ids, n = ndi.label(line | drawn, np.ones((3, 3)))
    dots = _dots(drawn, px)
    if dots.any():
        added = np.bincount(ids[line & ~drawn], minlength=n + 1)
        dot = (np.bincount(ids[dots], minlength=n + 1) == np.bincount(ids[drawn], minlength=n + 1)) & (
            added < np.bincount(ids[dots], minlength=n + 1))
        dot[0] = False
        line &= ~dot[ids]
        ids[dot[ids]] = 0
    # where a line turns or splits it has no clear middle for a few pixels: two ends that near each other join
    size = 2 * max(2, int(round(soft))) + 1
    highest = ndi.maximum_filter(ids, size)
    lowest = n + 1 - ndi.maximum_filter(np.where(ids > 0, n + 1 - ids, 0), size)
    line |= (share >= FAINT) & ~drawn & (highest > 0) & (lowest < highest)
    ids, n = ndi.label(line | drawn, np.ones((3, 3)))
    clear = np.bincount(ids[line & (drawn | (share >= CLEAR))], minlength=n + 1) > 0
    long = np.array([False] + [max(b[0].stop - b[0].start, b[1].stop - b[1].start) >= px
                               for b in ndi.find_objects(ids)])
    return np.where((clear & long)[ids] & line, np.int16(ink), labels)


def _gaps(mask: np.ndarray, outside: np.ndarray, px: int) -> np.ndarray:
    """The middle of the narrow areas between lines, up to one stitch wide, where lines may not
    grow: between lines close together (fingers, hatching) the colour needs its stitch too."""
    ridge = ~mask & (outside >= ndi.maximum_filter(outside, size=3)) & (outside >= px / 4)
    if not ridge.any():
        return ridge
    d, y, x = _edt(~ridge, 2 * px, indices=True)
    return ~mask & (d < np.minimum(outside[y, x], px / 2))


def _dots(mask: np.ndarray, px: int) -> np.ndarray:
    """The separate round or square spots in ``mask``, up to two stitches across: pupils, buttons, full stops."""
    ids, n = ndi.label(mask, np.ones((3, 3)))
    size = np.bincount(ids.ravel(), minlength=n + 1)
    is_dot = np.zeros(n + 1, dtype=bool)
    for k, box in enumerate(ndi.find_objects(ids), 1):
        h, w = (b.stop - b.start for b in box)
        is_dot[k] = max(h, w) <= min(2 * px, 2 * min(h, w)) and size[k] >= max(0.6 * h * w, 0.25 * px * px)
    return is_dot[ids]


def _slant(signed: np.ndarray, px: int) -> np.ndarray:
    """For a line at each pixel: how wide it is straight across, as a share of its width along the
    row or the column, whichever is shorter (1: level or upright, 0.71: diagonal). ``signed``:
    distance to the edge of the lines, below 0 inside."""
    gy, gx = np.gradient(ndi.gaussian_filter(signed, 0.15 * px + 0.5, mode="nearest"))
    near = np.exp(-(signed / px) ** 2)
    xx, yy, xy = (ndi.gaussian_filter(a * near, 0.8 * px, mode="nearest") for a in (gx * gx, gy * gy, gx * gy))
    turn = 0.5 * np.arctan2(2 * xy, xx - yy)
    return np.maximum(np.abs(np.cos(turn)), np.abs(np.sin(turn)))


def even_lines(labels: np.ndarray, ink: int, px: int) -> tuple[np.ndarray, tuple[float, int], np.ndarray | None]:
    """Lines a whole number of stitches wide, at least one, in the same place.

    The picture's usual line width is rounded to whole stitches; parts that are clearly wider or
    thinner get their own whole number. Both edges of the line then move in or out by half the
    difference. Areas filled with the colour of the lines (a pupil, black hair) keep their shape.
    Separate dots (a pupil, a button) keep their shape too.
    Only when the chart is so small that the lines would cover the picture (``TAKES``) are they
    left out, and the areas beside them meet.
    Returns (labels, (width in the picture, width in the chart), how many stitches wide the
    line at each stitch should be: see ``Drawing.wide``).
    """
    rows, cols = labels.shape[0] // px, labels.shape[1] // px
    mask = labels == ink
    inside, ridge, width = _ridge(mask, px, slack=0.3)
    outside = _edt(~mask, 2 * px)
    # the width at which half the area of the lines is in thinner ones: noise hardly counts
    narrow = ridge & (width <= LINE_MAX)
    w = np.sort(width[narrow if narrow.any() else ridge])
    usual = float(w[np.searchsorted(np.cumsum(w), w.sum() / 2)])
    target = max(1, int(round(usual)))
    # solid parts: where a disk much wider than the lines fits
    core = inside > max(1.9 * usual, usual + 1.2, 1.9) * px / 2
    solid = mask & (_edt(~core, 2 * px) < max(1.9 * usual, usual + 1.2, 1.9) * px / 2 + 1) if core.any() else core

    dots = _dots(mask, px)  # these are no lines either
    solid = solid | dots

    # Lines much thinner than the usual ones (folds in a shirt, next to a bold outline) are lines of
    # their own: what no disk half as wide as the usual line fits in, and is at least a stitch long.
    limit = 0.5 * min(usual, 2)
    bold = inside > limit * px / 2 + 0.5
    thin = mask & ~dots & ((_edt(~bold, 2 * px) >= limit * px / 2 + 0.5) if bold.any() else True)
    ids, n = ndi.label(thin, np.ones((3, 3)))
    long = [max(b[0].stop - b[0].start, b[1].stop - b[1].start) >= px for b in ndi.find_objects(ids)]
    thin = np.array([False] + long)[ids]
    _, iy, ix = _edt(~mask, 2 * px, indices=True)
    by_thin = thin[iy, ix]  # (what is next to a thin line goes with that line)

    def along(good):
        """The width of the line here, averaged along it."""
        weight = ndi.gaussian_filter(good.astype(np.float32), 1.2 * px, mode="nearest")
        here = ndi.gaussian_filter((width * good).astype(np.float32), 1.2 * px, mode="nearest")
        return np.where(weight > 1e-4, here / np.maximum(weight, 1e-6), usual)

    here = along(ridge & ~solid & ~thin & (width > limit))
    want = np.where(np.abs(here - usual) <= 0.6, float(target), np.maximum(1, np.round(here)))
    if thin.any():
        here = np.where(by_thin, along(ridge & thin), here)
        want = np.where(by_thin, 1.0, want)
    signed = np.where(mask, 0.5 - inside, outside - 0.5).astype(np.float32)
    move = np.clip(((want - TIGHT) * _slant(signed, px) - here) / 2, -0.5, 0.6) * px
    _, by, bx = _edt(mask, 2 * px, indices=True)
    beside = labels[by, bx]  # the picture with its lines filled in from both sides
    if solid.any():
        free = ndi.gaussian_filter((~solid[iy, ix]).astype(np.float32), 0.25 * px)
        move *= np.clip(2 * free - 1, 0, 1)
    line = signed < move
    grown = line & ~mask
    if usual < 1 and grown.mean() > TAKES:
        meet = np.zeros_like(mask)
        meet[:-1, :-1] = (beside[:-1, :-1] != beside[1:, :-1]) | (beside[:-1, :-1] != beside[:-1, 1:])
        if ndi.binary_dilation(meet, iterations=2)[ridge].mean() >= SHAPES:
            # (what is mostly line, such as dense hatching, is a dark area at this size)
            dense = ndi.uniform_filter(mask.astype(np.float32), 2 * px, mode="nearest") > DENSE
            return np.where(solid | dense, np.int16(ink), beside), (usual, 0), None
    if grown.any():
        # where lines are so close together that they would fill more than half the area
        # (hatching, fine shading), they stay as thin as they are
        share = ndi.uniform_filter(line[::2, ::2].astype(np.float32), int(1.5 * px) | 1, mode="nearest")
        room = (share <= CROWDED).repeat(2, 0).repeat(2, 1)[:mask.shape[0], :mask.shape[1]]
        if dots.any():  # ... and round a dot
            room &= _edt(~dots, 2 * px) > px / 2
        line &= mask | (room & ~_gaps(mask, outside, px))
    # what the line gives up goes to the area beside it
    even = np.where(line, np.int16(ink), beside)
    filled = (solid & line).reshape(rows, px, cols, px).mean(axis=(1, 3)) > 0.3
    wide = np.round(np.minimum(want, 9).reshape(rows, px, cols, px).mean(axis=(1, 3)))
    return even, (usual, target), np.where(filled, 0, wide).astype(int)


# ------------------------------------------------------------------ 4. fit small details

def _bell(px: int) -> np.ndarray:
    """How much each pixel row of a stitch counts for its colour: the middle more than the edges."""
    g = np.exp(-(((np.arange(px) + 0.5) / px - 0.5) / MIDDLE) ** 2 / 2)
    return g / g.sum()


def _mirror_images(part: np.ndarray, share: float = 0.9) -> list[int]:
    """The directions (0: up-down, 1: left-right) in which a shape is its own mirror image."""
    return [axis for axis in (0, 1)
            if (part & np.flip(part, axis)).sum() >= share * (part | np.flip(part, axis)).sum()]


def fit_details(labels: np.ndarray, ink: int | None, px: int) -> np.ndarray:
    """Small separate details move by up to half a stitch to where they fit the stitches best: where
    each stitch is clearly one colour, the detail keeps its size, and a round eye is not lopsided."""
    H, W = labels.shape
    ids, size, colour = _areas(labels, ink)
    where = ndi.find_objects(ids + 1)
    out, done = labels.copy(), np.zeros(len(size), dtype=bool)
    half = px // 2
    shifts = np.array([(dy, dx) for dy in range(-half, half + 1) for dx in range(-half, half + 1)])
    far = np.hypot(shifts[:, 0], shifts[:, 1]) / px
    bell = _bell(px)
    fits = np.flatnonzero((size <= DETAIL * px * px) & (size >= 0.3 * px * px))
    for k in fits[np.argsort(-size[fits], kind="stable")]:
        ys, xs = where[k]
        if done[k] or max(ys.stop - ys.start, xs.stop - xs.start) > DETAIL_SIDE * px:
            continue
        y0, y1, x0, x1 = ys.start - px, ys.stop + px, xs.start - px, xs.stop + px
        if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
            continue
        near = ids[y0:y1, x0:x1]
        part = ndi.binary_fill_holes(near == k)  # with what lies inside it (the glint in an eye)
        around = np.unique(near[ndi.binary_dilation(part, iterations=2) & ~part])
        if len(around) != 1 or done[around[0]]:
            continue
        done[np.unique(near[part])] = True
        here = labels[y0:y1, x0:x1]
        # Share of every colour in each stitch, for all moves at once: filtered with the bell curve,
        # the value at a pixel is the share in a stitch that would start there.
        r0, c0 = (y0 - half) // px, (x0 - half) // px
        rows, cols = (y1 + half - 1) // px + 1 - r0, (x1 + half - 1) // px + 1 - c0
        top, left = y0 - r0 * px, x0 - c0 * px
        yy = np.arange(rows)[None] * px - shifts[:, :1] + half  # (moves, rows)
        xx = np.arange(cols)[None] * px - shifts[:, 1:] + half
        shares = []
        for c in np.unique(here[part]):
            room = np.zeros((rows * px + 2 * half, cols * px + 2 * half), dtype=np.float32)
            room[top + half:top + half + y1 - y0, left + half:left + half + x1 - x0] = part & (here == c)
            for axis in (0, 1):
                room = ndi.correlate1d(room, bell, axis=axis, mode="constant", origin=-(px // 2))
            shares.append(room[yy[:, :, None], xx[:, None, :]])
        shares = np.stack([1 - sum(shares), *shares], axis=-1)  # (moves, rows, cols, colours)
        filled = shares.argmax(axis=-1) > 0
        score = (1 - shares.max(axis=-1)).sum(axis=(1, 2)) + 0.2 * far
        want = part.sum() / px ** 2
        score += 0.5 * np.abs(filled.sum(axis=(1, 2)) - want) / max(1.0, want)
        mirrors = _mirror_images(part[px:-px, px:-px])
        if mirrors:
            for m in range(len(shifts)):
                r, c = np.flatnonzero(filled[m].any(axis=1)), np.flatnonzero(filled[m].any(axis=0))
                if len(r):
                    box = filled[m][r[0]:r[-1] + 1, c[0]:c[-1] + 1]
                    score[m] += sum(0.35 * (box != np.flip(box, axis)).sum() for axis in mirrors)
        blocked = ~part & (near != around[0])
        if colour[around[0]] == ink:  # it may push its outline aside, but not cover it
            blocked = _edt(~blocked, px) <= 0.45 * px
        for m in np.argsort(score, kind="stable"):
            dy, dx = shifts[m]
            if not (dy or dx):
                break
            moved = np.zeros_like(part)  # (there is a stitch of room all round)
            moved[px + dy:part.shape[0] - px + dy, px + dx:part.shape[1] - px + dx] = part[px:-px, px:-px]
            if not (moved & blocked).any():
                break
        else:
            continue
        if dy or dx:
            now = out[y0:y1, x0:x1]
            now[part] = colour[around[0]]
            now[moved] = here[px:-px, px:-px][part[px:-px, px:-px]]
    return out


# ------------------------------------------------------------------ 5. to stitches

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


def middle_cover(drawing: Drawing, n_colours: int) -> np.ndarray:
    """``stitch_cover`` with the middle of the stitch counting more: with it, an edge that slopes gently
    through the stitches steps once per stitch and not to and fro."""
    rows, cols = drawing.shape
    px, bell = drawing.px, _bell(drawing.px)
    out = np.empty((rows, cols, n_colours))
    for k in range(n_colours):
        here = (drawing.labels == k).reshape(rows, px, cols, px).astype(np.float32)
        out[..., k] = np.einsum("rycx,y,x->rc", here, bell, bell)
    return out


def _run(line: np.ndarray, r: int, c: int) -> tuple[int, int]:
    """How many line stitches in a row, and in a column, there are at this one."""
    out = []
    for cells, at in ((line[r], c), (line[:, c], r)):
        a = b = at
        while a > 0 and cells[a - 1]:
            a -= 1
        while b < len(cells) - 1 and cells[b + 1]:
            b += 1
        out.append(b - a + 1)
    return out[0], out[1]


def thin_lines(grid: np.ndarray, drawing: Drawing, cover: np.ndarray, lines: Lines) -> np.ndarray:
    """Lines exactly as many stitches wide as they should be (``Drawing.wide``).

    A line that runs along the border between two rows of stitches is half in one and half in the
    other: it would come out two wide, or jump to and fro. So every stitch with a fair share of
    line starts as line, and the ones with the least of it are taken away for as long as the line
    is too wide there, stays in one piece, and still keeps the colours beside it apart.
    """
    ink = lines.ink
    rows, cols = grid.shape
    wide = drawing.wide if drawing.wide is not None else np.full(grid.shape, drawing.line_width[1])
    share = cover[..., ink]
    others = cover.copy()
    others[..., ink] = -1
    fill = others.argmax(axis=-1)
    line = (grid == ink) | ((share >= 0.35) & (wide > 0))
    g = np.where(line, ink, np.where(grid == ink, fill, grid))
    order = share + 0.5 * ndi.gaussian_filter(share, 0.7, mode="nearest")
    todo = sorted(zip(*np.nonzero(line)), key=lambda p: order[p])
    for _ in range(3):
        left = []
        for r, c in todo:
            n = wide[r, c]
            if share[r, c] >= (0.85 if n else 0.5):
                continue
            left.append((r, c))
            if n > 1:  # too wide in both directions, or a bump on a line that is wide enough
                a, b = sorted(_run(line, r, c))
                if not (a > n or (a < n and b == n + 1)):
                    continue
            near = [(r + dy, c + dx) for dy, dx in _RING]
            on = [0 <= y < rows and 0 <= x < cols and bool(line[y, x]) for y, x in near]
            ring = sum(v << i for i, v in enumerate(on))
            if _PIECES[1][ring] != 1 or all(on):
                continue
            if sum(on) == 1 and (share[r, c] > 0.4 or r in (0, rows - 1) or c in (0, cols - 1)):
                continue  # the end of a line
            beside = [p for p in near[1::2] if 0 <= p[0] < rows and 0 <= p[1] < cols and not line[p]]
            new = fill[r, c]
            if others[r, c, new] <= 0.02:
                if not beside:
                    continue
                new = g[beside[0]]
            if any(lines.between(r, c, *p) for p in beside):
                continue
            line[r, c], g[r, c] = False, new
            left.pop()
        if len(left) == len(todo):
            break
        todo = left
    return g


def trim(grid: np.ndarray, cover: np.ndarray, lines: Lines) -> np.ndarray:
    """Single stitches that stick out of an edge go, unless the picture clearly has them."""
    g = grid.copy()
    rows, cols = g.shape
    for _ in range(3):
        p = np.pad(g, 1, mode="edge")
        beside = [p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]
        changed = False
        for r, c in zip(*np.nonzero(sum((b == g).astype(int) for b in beside) == 1)):
            a = g[r, c]
            near = [(r + dy, c + dx) for dy, dx in _RING]
            inside = [0 <= y < rows and 0 <= x < cols for y, x in near]
            others = [g[q] for q, ok in zip(near[1::2], inside[1::2]) if ok and g[q] != a]
            if len(others) != 3 or len(set(others)) != 1:
                continue
            b = others[0]
            if cover[r, c, a] >= STICKS_OUT or cover[r, c, b] <= 0.25:
                continue
            if a == lines.ink:  # it may be a part of a line
                ring = sum((ok and g[q] == a) << i for i, (q, ok) in enumerate(zip(near, inside)))
                if _PIECES[1][ring] != 1 or any(lines.between(r, c, *q) for q, ok in zip(near[1::2], inside[1::2])
                                                if ok and g[q] != a):
                    continue
            g[r, c] = b
            changed = True
        if not changed:
            break
    return g


def flatten_bends(grid: np.ndarray, cover: np.ndarray, ink: int | None, longest: int = 3) -> np.ndarray:
    """The top of a bend is its longest straight piece. When a bend just reaches into the next row, one
    to three stitches stick out there on their own, between longer pieces: they are put in line
    with those. A line moves as a whole, so it keeps its width."""
    g = grid.copy()
    for _ in range(3):
        before = g.copy()
        for flip in (False, True):
            view, cov = (g.T, cover.transpose(1, 0, 2)) if flip else (g, cover)
            for side in (1, -1):  # the bend sticks out up (1) or down (-1)
                for r in range(view.shape[0]):
                    if 0 <= r + side < view.shape[0]:
                        _flatten_row(view, cov, r, side, ink, longest)
        if (g == before).all():
            break
    return g


def _flatten_row(g: np.ndarray, cover: np.ndarray, r: int, side: int, ink: int | None, longest: int) -> None:
    rows, cols = g.shape
    back, out = r + side, r - side
    cuts = np.flatnonzero(g[r, 1:] != g[r, :-1]) + 1
    for s, e in zip(cuts[:-1].tolist(), cuts[1:].tolist()):
        n, a, b = e - s, g[r, s], g[r, s - 1]
        if n > longest or a == b or g[r, e] != b or g[back, s - 1] != a or g[back, e] != a:
            continue
        if 0 <= out < rows and (g[out, s - 1:e + 1] != b).any():
            continue
        left, right = s - 1, e  # the pieces beside it, in the row behind
        while left >= 0 and g[back, left] == a and s - 1 - left <= n:
            left -= 1
        while right < cols and g[back, right] == a and right - e <= n:
            right += 1
        left, right = s - 1 - left, right - e
        if max(left, right) <= n or min(left, right) < min(2, n + 1):
            continue
        under = back  # the first row behind it with another colour: the inside of the bend
        while 0 <= under < rows and abs(under - back) <= 3 and (g[under, s:e] == a).all():
            under += side
        if not 0 <= under < rows or abs(under - back) > 3:
            under = None
        inner = None if under is None else g[under, s]
        dent = (under is not None and (g[under, s:e] == inner).all() and g[under, s - 1] == a and g[under, e] == a)
        if dent and a == ink:
            if not 0 <= under + side < rows or (g[under + side, s:e] != inner).any():
                continue  # it would close up the area inside the bend
            if cover[under, s:e, a].mean() >= 0.12:
                g[r, s:e], g[under, s:e] = b, a
        elif (g[back, s:e] == a).all() and cover[r, s:e, a].mean() < (0.85, 0.7, 0.62)[min(n, 3) - 1]:
            g[r, s:e] = b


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
    fits = np.flatnonzero((size >= KEEP * px * px) & (size <= 48 * px * px) & (colour != drawing.ink))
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


def keep_dots(grid: np.ndarray, drawing: Drawing, lines: Lines, min_patch: int) -> np.ndarray:
    """A face with empty eyes is not the same face: separate dots in the colour of the lines stay,
    also when they are a little smaller than the smallest patch the chart may have."""
    g = grid.copy()
    rows, cols = g.shape
    px = drawing.px
    ids, n = ndi.label(_dots(drawing.labels == drawing.ink, px), np.ones((3, 3)))
    for k, (rs, cs) in enumerate(ndi.find_objects(ids), 1):
        r0, r1 = max(rs.start // px - 1, 0), min((rs.stop - 1) // px + 2, rows)
        c0, c1 = max(cs.start // px - 1, 0), min((cs.stop - 1) // px + 2, cols)
        part = (ids[r0 * px:r1 * px, c0 * px:c1 * px] == k).reshape(r1 - r0, px, c1 - c0, px).mean(axis=(1, 3))
        size = part.sum()
        if size < DOT * min_patch:
            continue
        has = (g[r0:r1, c0:c1] == drawing.ink) & (part > 0.3)
        has.flat[part.argmax()] = True
        mine = [(int(r) + r0, int(c) + c0) for r, c in np.argwhere(has)]
        beside = (ids == k)[r0 * px:r1 * px, c0 * px:c1 * px]
        beside = ndi.binary_dilation(beside, iterations=2) & ~beside
        around = np.bincount(drawing.labels[r0 * px:r1 * px, c0 * px:c1 * px][beside]).argmax()
        while len(mine) < max(min_patch, round(size)):
            near = {(r + dy, c + dx) for r, c in mine for dy, dx in _RING[1::2]} - set(mine)
            near = [(r, c) for r, c in near if r0 <= r < r1 and c0 <= c < c1]
            free = [p for p in near if g[p] in (around, drawing.ink) and not any(lines.between(*p, *m) for m in mine
                    if abs(p[0] - m[0]) + abs(p[1] - m[1]) == 1)]
            if not free:
                break
            # (stitches are wider than they are high: two above each other are the rounder dot)
            mine.append(max(free, key=lambda p: (round(part[p[0] - r0, p[1] - c0], 2), p[1] == mine[0][1], p)))
        if len(mine) >= min_patch:
            for p in mine:
                g[p] = drawing.ink
    return g


def to_stitches(drawing: Drawing, n_colours: int, min_patch: int = 2) -> np.ndarray:
    """Step 5: the colour of every stitch, (rows, cols)."""
    cover, lines = stitch_cover(drawing, n_colours), Lines(drawing)
    grid = middle_cover(drawing, n_colours).argmax(axis=-1)
    drawn = drawing.ink is not None and drawing.line_width is not None and drawing.line_width[1] > 0
    if drawn:
        grid = thin_lines(close_leaks(grid, lines, cover), drawing, cover, lines)
    grid = flatten_bends(trim(grid, cover, lines), cover, drawing.ink)
    if drawing.ink is not None:
        grid = keep_dots(keep_areas(grid, drawing, lines, cover, min_patch), drawing, lines, min_patch)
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
                 palette_rgb: list, distance, thin: ThinLines | None = None) -> Drawing:
    """Steps 1 to 4: the picture in yarn colours with even lines."""
    pal = np.array([rgb8_to_oklab(np.array(c)) for c in palette_rgb])
    labels = drop_specks(vote(sort_pixels(rgb, blends, pal, distance), soft, px), px)
    labels = join_areas(labels, rgb, blends[0], palette_rgb, soft, px)
    ink = find_ink(labels, px)
    # Thin lines, which may not show yet at all: in a colour of their own, or else in the darkest. (Of a
    # middling colour there are narrow places everywhere: shading, fur.)
    thin = thin or ThinLines(rgb, px, soft)
    own, dark = thin.colour(), int(pal[:, 0].argmin())
    tries = [] if own is None else [int(distance(own[None], pal).argmin())]
    if ink is None or ink == dark:
        tries.append(dark)
    for k in dict.fromkeys(tries):
        whole = find_hairlines(labels, k, *thin.of(palette_rgb[k]), soft, px)
        if k == ink or find_ink(whole, px) == k:
            labels, ink = whole, k
            break
    if ink is None:
        return Drawing(fit_details(labels, None, px), px, None, sorted=labels)
    even, width, wide = even_lines(labels, ink, px)
    return Drawing(fit_details(even, ink, px), px, ink, width, labels, wide)
