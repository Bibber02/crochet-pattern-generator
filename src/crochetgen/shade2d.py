"""Photos and paintings to stitches: shading in clean areas of colour.

A photo has no lines to keep, but hundreds of shades. Giving every stitch the yarn nearest to its
own average colour (what most tools do) turns every small change along the border between two
yarns into loose stitches: hard to work, and it reads as noise. And yarns chosen by how much
of the picture they cover are mostly shades of the background, while skin turns grey. So:

1. **Choose yarns the eye would miss** (``shade_palette``). Colours are compared the way the eye
   does (``color.linear_to_eye``), hue before lightness; big areas count less per stitch than
   small ones; and in a picture that is nearly all one hue, small differences in hue count more.
2. **Judge each stitch by all of its part of the picture** (``stitch_costs``): how far each yarn is
   from its colour (with the contrast to its surroundings a little stronger, as a few yarns
   can't show faint contrast), and from the colours inside it. So a stitch on an edge takes one of
   the two sides and not a third colour halfway between them.
3. **Give all stitches their yarn together** (``calm_areas``). Every border between two colours has a
   small price, less where the picture has an edge. The best trade between "right colour" and
   "few borders" over the whole chart is known as a Potts model; it is solved by belief
   propagation (Felzenszwalb & Huttenlocher, "Efficient Belief Propagation for Early Vision",
   2006): neighbouring stitches tell each other, round after round, which yarns suit them.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .color import eye_to_linear, kmeans, linear_to_eye, linear_to_srgb, rgb8_to_eye, srgb_to_linear

# The picture is looked at in this many pixels per stitch (fewer for very big charts).
MAX_PX, MIN_PX, MAX_PIXELS = 6, 3, 1_600_000
# Contrast of a stitch to the stitches around it: this much stronger.
CONTRAST = 1.0
# A part of a stitch can't be "more wrong" than this colour distance.
WRONG = 0.25
# The price of a border between two colours, per stitch side: worth it when the colours differ this
# much for one stitch. Along an edge in the picture (EDGE: colours this far apart) it is a third.
BORDER = 0.01
EDGE = 0.06

# Choosing yarns. Lightness counts less than hue and saturation ...
LIGHTNESS = 0.7
# ... a colour twice as common counts 2 ** AREA_POWER times as much (1: by area, 0: all the same) ...
AREA_POWER = 0.35
# ... where colours within about ALIKE of each other are together one area ...
ALIKE = 0.11
# ... two yarns are at least this far apart ...
SEPARATION = 0.06
# ... beyond FAR a colour is simply missing ...
FAR = 0.35
# ... colours far from everything else in the picture count more (0: they do not) ...
STAND_OUT = 0.5
# ... and hue differences are scaled up by up to MAX_STRETCH in a picture with little colour (one
# that spreads less than USUAL_SPREAD), as the eye adapts too.
USUAL_SPREAD, STRETCH, MAX_STRETCH = 0.09, 0.5, 2.2
# Colours that are (with those like them) a smaller share of the picture than this get no yarn.
MIN_SHARE = 0.0015
# A yarn for less than FEW of the stitches, most of them (ONLY) a soft edge between two sides at
# least BLEND apart, is no yarn to buy.
FEW, ONLY, BLEND = 0.0025, 0.6, 0.08


def _shrink(image: np.ndarray, rows: int, cols: int, px: int) -> np.ndarray:
    """The picture in linear light at ``px`` x ``px`` pixels per stitch."""
    lin = srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)[image]
    H, W = rows * px, cols * px
    how = Image.Resampling.HAMMING if H >= image.shape[0] else Image.Resampling.BOX
    return np.stack([np.asarray(Image.fromarray(lin[..., i]).resize((W, H), how)) for i in range(3)], axis=-1)


def _per_stitch(a: np.ndarray, px: int) -> np.ndarray:
    rows, cols = a.shape[0] // px, a.shape[1] // px
    return a.reshape(rows, px, cols, px, *a.shape[2:]).mean(axis=(1, 3))


def _spread_out(a: np.ndarray, px: int) -> np.ndarray:
    return a.repeat(px, axis=0).repeat(px, axis=1)


def smooth_texture(eye: np.ndarray, px: int, rounds: int = 2, edge: float = 0.12) -> np.ndarray:
    """Takes out fine texture (fur, grain, brush strokes) but keeps edges: a guided filter
    (He, Sun & Tang 2010) with the picture as its own guide."""
    size, eps = 2 * max(1, px // 2) + 1, edge ** 2 / 9

    def box(a):
        return ndi.uniform_filter(a, size, mode="nearest")

    for _ in range(rounds):
        mean = np.stack([box(eye[..., i]) for i in range(3)], axis=-1)
        var = sum(box(eye[..., i] ** 2) - mean[..., i] ** 2 for i in range(3))
        keep = var / (var + eps)  # 1 at an edge, 0 where only texture is
        rest = (1 - keep)[..., None] * mean
        eye = box(keep)[..., None] * eye + np.stack([box(rest[..., i]) for i in range(3)], axis=-1)
    return eye


def between(colour: np.ndarray) -> np.ndarray:
    """For each stitch how far apart the colours on two opposite sides of it are, if its own colour is
    a blend of those two; 0 where it is not."""
    rows, cols = colour.shape[:2]
    wide = np.pad(colour, ((1, 1), (1, 1), (0, 0)), mode="edge")
    out = np.zeros((rows, cols))
    for r, c in ((0, 1), (1, 0), (1, 1), (1, -1)):
        one = wide[1 - r:1 - r + rows, 1 - c:1 - c + cols]
        across = wide[1 + r:1 + r + rows, 1 + c:1 + c + cols] - one
        far = np.sqrt((across ** 2).sum(-1)) + 1e-9
        along = ((colour - one) * across).sum(-1) / far ** 2  # 0 at one side, 1 at the other
        beside = np.sqrt(((colour - one - along[..., None] * across) ** 2).sum(-1)) / far
        out = np.maximum(out, far * np.clip(4 * np.minimum(along, 1 - along), 0, 1) * np.exp(-(beside / 0.25) ** 2))
    return out


def shade_palette(points: np.ndarray, weights: np.ndarray, k: int, *, candidates: np.ndarray | None = None,
                  seed: int = 0) -> tuple[np.ndarray, list[int]]:
    """Up to ``k`` yarns for these colours ("eye" colours, with how much each counts): (colours,
    indices). With ``candidates`` (the crocheter's yarns) chosen from those, and the indices are
    into that list."""
    from .chart2d import _best_subset

    pts, w = np.asarray(points, dtype=np.float64).reshape(-1, 3), np.asarray(weights, dtype=np.float64).ravel()
    uniq, inv = np.unique(np.round(pts / 0.015), axis=0, return_inverse=True)
    uniq, uw = uniq * 0.015, np.bincount(inv.ravel(), weights=w)
    # The directions in which this picture's hues vary little are stretched.
    mid = np.average(uniq[:, 1:], axis=0, weights=uw)
    off = uniq[:, 1:] - mid
    var, axes = np.linalg.eigh((off * uw[:, None]).T @ off / uw.sum())
    spread = np.maximum(np.sqrt(np.maximum(var, 0)), 0.012)
    stretch = np.clip((spread / USUAL_SPREAD) ** -STRETCH, 1.0, MAX_STRETCH)
    warp = np.eye(3) * LIGHTNESS
    warp[1:, 1:] = axes @ np.diag(stretch) @ axes.T

    def apart(a, b):
        return np.sqrt((((a[:, None] - b[None]) @ warp.T) ** 2).sum(-1))

    centres, label = kmeans(uniq @ warp.T, min(max(64, 7 * k), len(uniq)), weights=uw, restarts=1, seed=seed)
    share = np.bincount(label, weights=uw, minlength=len(centres)) / uw.sum()
    centres, share = centres[share > 0] @ np.linalg.inv(warp).T, share[share > 0]
    gaps = apart(centres, centres)
    area = np.exp(-(gaps / ALIKE) ** 2) @ share
    importance = share * np.maximum(area, 0.004) ** (AREA_POWER - 1)
    lonely = (np.minimum(gaps, FAR) * share).sum(axis=1)
    if lonely.any():
        importance = importance * (lonely / (lonely * share).sum()) ** STAND_OUT

    pool = centres if candidates is None else np.asarray(candidates, dtype=np.float64)
    dist = apart(centres, pool)
    too_close = (apart(pool, pool) < SEPARATION) & ~np.eye(len(pool), dtype=bool)
    banned = area < MIN_SHARE if candidates is None else np.zeros(len(pool), dtype=bool)
    if banned.all():
        banned[:] = False
    cost = np.minimum(dist, FAR) ** 2 * importance[:, None]
    while True:
        chosen = _best_subset(cost, min(k, len(pool)), too_close, banned)
        if candidates is not None:
            return pool[chosen], chosen
        # each yarn becomes the average of the colours it stands for, but only those near it
        owner = dist[:, chosen].argmin(axis=1)
        out = np.array([np.average(centres[m], axis=0, weights=share[m]) for m in (
            (owner == i) & (dist[:, j] < 0.1) for i, j in enumerate(chosen))])
        gap = apart(out, out) + 9 * np.eye(len(out))
        if gap.min() >= SEPARATION:
            return out, chosen
        a, b = np.unravel_index(gap.argmin(), gap.shape)  # now they look the same: one has to go
        banned[chosen[a if share[owner == a].sum() < share[owner == b].sum() else b]] = True


def stitch_costs(mean: np.ndarray, fine: np.ndarray, palette: np.ndarray, px: int) -> np.ndarray:
    """How badly each yarn suits each stitch, (rows, cols, yarns)."""
    out = np.empty(mean.shape[:2] + (len(palette),), dtype=np.float32)
    for k, colour in enumerate(palette):
        inside = np.minimum(np.sqrt(((fine - colour) ** 2).sum(-1)), WRONG)
        out[..., k] = 0.5 * np.sqrt(((mean - colour) ** 2).sum(-1)) + 0.5 * _per_stitch(inside, px)
    return out


def calm_areas(cost: np.ndarray, right: np.ndarray, below: np.ndarray, rounds: int = 50) -> np.ndarray:
    """The yarn of every stitch that makes the total of ``cost`` (rows, cols, yarns) and the price of
    all borders lowest, as well as belief propagation finds it. ``right``, ``below``: the price of
    a border between a stitch and the next one (rows, cols - 1), the one below (rows - 1, cols)."""
    right, below = right[..., None].astype(np.float32), below[..., None].astype(np.float32)
    # what each stitch hears from the stitch on its left, right, above and below
    left_, right_, above_, below_ = (np.zeros_like(cost) for _ in range(4))

    def tell(belief, price):
        """For each yarn the least it costs the teller: keep to that yarn, or take its best
        one and pay for the border."""
        low = belief.min(axis=-1, keepdims=True)
        return np.minimum(belief, low + price) - low

    for _ in range(rounds):
        belief = cost + left_ + right_ + above_ + below_
        to_right, to_left = tell((belief - right_)[:, :-1], right), tell((belief - left_)[:, 1:], right)
        down, up = tell((belief - below_)[:-1], below), tell((belief - above_)[1:], below)
        for heard, new in ((left_[:, 1:], to_right), (right_[:, :-1], to_left), (above_[1:], down), (below_[:-1], up)):
            heard += 0.5 * (new - heard)  # half way: without this it can keep swinging
    return (cost + left_ + right_ + above_ + below_).argmin(axis=-1)


def photo_grid(image: np.ndarray, rows: int, cols: int, n_colours: int, yarns: list | None = None,
               seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """A picture as stitches: (grid, colours in 8-bit RGB, indices). ``yarns``: RGB colours to choose
    from; the indices are into that list."""
    px = int(np.clip(np.sqrt(MAX_PIXELS / (rows * cols)), MIN_PX, MAX_PX))
    lin = _shrink(image, rows, cols, px)
    fine = smooth_texture(linear_to_eye(lin), px)
    colour = _per_stitch(fine, px)
    mixed = np.sqrt(_per_stitch((fine - _spread_out(colour, px)) ** 2, px).sum(-1))
    # stitches on an edge between two colours say little about which colours there are
    weights = 1 / (1 + (mixed / 0.05) ** 2)
    mean = linear_to_eye(_per_stitch(lin, px))
    around = np.stack([ndi.gaussian_filter(mean[..., i], 1.2, mode="nearest") for i in range(3)], axis=-1)
    mean = mean + CONTRAST * (mean - around) * np.array([1, 0.5, 0.5])

    def price(a, b):
        return BORDER * (0.35 + 0.65 * np.exp(-((a - b) ** 2).sum(-1) / EDGE ** 2))

    right, below = price(mean[:, 1:], mean[:, :-1]), price(mean[1:], mean[:-1])
    blend = between(colour) > BLEND
    while True:
        palette, chosen = shade_palette(colour, weights, n_colours, seed=seed,
                                        candidates=None if yarns is None else rgb8_to_eye(np.array(yarns)))
        if yarns is None:
            rgb = np.rint(linear_to_srgb(eye_to_linear(palette)) * 255).astype(np.uint8)
        else:
            rgb = np.array(yarns, dtype=np.uint8)[chosen]
        cost = stitch_costs(mean, fine, rgb8_to_eye(rgb), px)
        grid = calm_areas(cost, right, below)
        n = np.bincount(grid.ravel(), minlength=len(rgb))
        soft = np.bincount(grid.ravel(), weights=blend.ravel(), minlength=len(rgb))
        wasted = (n > 0) & (n < FEW * grid.size) & (soft >= ONLY * n)
        if not wasted.any():
            return grid, rgb, chosen
        again = wasted[grid] & (weights > 0)
        if not again.any():  # still there: then do with fewer yarns
            keep = np.flatnonzero(~wasted)
            return calm_areas(cost[..., keep], right, below), rgb[keep], [chosen[i] for i in keep]
        weights[again] = 0  # choose again, without looking at those stitches
