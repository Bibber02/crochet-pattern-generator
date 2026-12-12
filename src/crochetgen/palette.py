"""Colour advice: the ideal yarn colours for a piece, and which yarn to add to your own.

When the crocheter gives the yarns they own, the pattern uses the best of them. These lines
tell them what the ideal colours would have been (to shop for), how close their own yarns
come, and which one new yarn would improve the match the most.
"""

from __future__ import annotations

import numpy as np

from .color import color_name, delta_e, kmeans, oklab_to_rgb8, rgb8_to_oklab, to_hex


def _mean_error(lab: np.ndarray, w: np.ndarray, pal_lab: np.ndarray) -> float:
    d = np.sqrt(((lab[:, None, :] - pal_lab[None]) ** 2).sum(-1)).min(axis=1) * 100
    return float((d * w).sum() / w.sum())


def ideal_colors(lab: np.ndarray, k: int, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` colours that match these colours (OKLab, one per stitch or cell) best, most used
    first: (OKLab centres, share of the stitches)."""
    lab = np.asarray(lab, float).reshape(-1, 3)
    w = np.ones(len(lab)) if weights is None else np.asarray(weights, float).ravel()
    uniq, inv = np.unique(np.round(lab, 3), axis=0, return_inverse=True)
    uw = np.bincount(inv.ravel(), weights=w, minlength=len(uniq))
    centres, _ = kmeans(uniq, k, weights=uw)
    labels = ((lab[:, None] - centres[None]) ** 2).sum(-1).argmin(axis=1)
    share = np.bincount(labels, weights=w, minlength=len(centres)) / w.sum()
    order = np.argsort(-share)
    keep = [i for i in order if share[i] > 0]
    return centres[keep], share[keep]


def advice_lines(lab: np.ndarray, used_rgb: list, used_names: list[str], *, weights: np.ndarray | None = None,
                 own_yarns: bool, unit: str = "stitches", other_yarns: list | None = None) -> list[str]:
    """Report lines. ``lab``: the target colour of every stitch or cell; ``used_rgb``: the yarns
    the pattern uses. With ``own_yarns`` (the crocheter's list), compare them with the ideal
    colours and suggest the one yarn to add; otherwise the chosen colours already are ideal, so
    there is nothing to add. ``other_yarns``: (name, rgb) of the crocheter's yarns the pattern
    does not use, checked before suggesting a new one."""
    lab = np.asarray(lab, float).reshape(-1, 3)
    w = np.ones(len(lab)) if weights is None else np.asarray(weights, float).ravel()
    used_lab = rgb8_to_oklab(np.asarray(used_rgb, float))
    if not own_yarns:
        return []  # the chosen colours are the ideal ones, already named in the colour list
    k = max(1, len(used_rgb))
    centres, share = ideal_colors(lab, k, w)
    lines = [f"Ideal colours for this piece (with {k} colours), and the closest of your yarns:"]
    for c, s in zip(centres, share):
        rgb = oklab_to_rgb8(c)
        d = delta_e(used_lab, c)
        j = int(np.argmin(d))
        lines.append(f"  {to_hex(rgb)}  {color_name(rgb):<22} {s * 100:>3.0f}% of the {unit}   "
                     f"yours: {used_names[j]} (difference {d[j]:.1f})")
    now = _mean_error(lab, w, used_lab)
    ideal = _mean_error(lab, w, centres)
    lines.append(f"  Average colour difference: {now:.1f} with your yarns, {ideal:.1f} with the ideal colours "
                 "(under 2 is hard to see, over 10 is clearly a different colour)")
    # the one new yarn that helps most: try the ideal colours for one more yarn than now
    more, _ = ideal_colors(lab, k + 1, w)
    gains = [(_mean_error(lab, w, np.vstack([used_lab, c[None]])), c) for c in np.vstack([centres, more])]
    best, c = min(gains, key=lambda g: g[0])
    if other_yarns:
        olab = rgb8_to_oklab(np.asarray([rgb for _, rgb in other_yarns], float))
        own = [(_mean_error(lab, w, np.vstack([used_lab, o[None]])), n) for o, (n, _) in zip(olab, other_yarns)]
        own_best, own_name = min(own, key=lambda g: g[0])
        if now - own_best >= 0.3 and now - own_best >= 0.7 * (now - best):
            lines.append(f"  Use one more of your yarns: adding {own_name} would bring the average difference "
                         f"from {now:.1f} to {own_best:.1f} (allow one more colour)")
            return lines
    if now - best >= 0.5:
        rgb = oklab_to_rgb8(c)
        lines.append(f"  Best yarn to add: one close to {to_hex(rgb)} ({color_name(rgb)}); the average "
                     f"difference would drop from {now:.1f} to {best:.1f}")
    return lines
