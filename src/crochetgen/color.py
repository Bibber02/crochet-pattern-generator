"""Colour maths for choosing yarn colours.

Colours are compared in OKLab, a colour space built so that equal distances
look like equal differences to the eye (plain RGB is not: two blues can be far
apart in RGB and look the same). ``delta_e`` is the OKLab distance x 100; about
2 is the smallest difference most people notice side by side.
"""

from __future__ import annotations

import numpy as np

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def linear_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lms = np.cbrt(rgb @ _M1.T)
    return lms @ _M2.T


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    lms = (np.asarray(lab) @ _M2_INV.T) ** 3
    return lms @ _M1_INV.T


def rgb8_to_oklab(rgb8: np.ndarray) -> np.ndarray:
    return linear_to_oklab(srgb_to_linear(np.asarray(rgb8, dtype=np.float64) / 255.0))


def oklab_to_rgb8(lab: np.ndarray) -> np.ndarray:
    return np.rint(linear_to_srgb(oklab_to_linear(lab)) * 255.0).astype(np.uint8)


# Yarn in normal light never looks darker than this share of white: the fibres scatter some
# light of their own, so a black and a nearly black yarn look the same.
YARN_VEIL = 0.02
# OKLab's own author found that for judging differences its two colour axes should count about
# twice (so did the CSS colour editors, who use the same factor in "deltaE OK2"). Without it, skin
# looks "close enough" to grey, and green eyes to brown fur.
EYE_CHROMA = 2.0


def linear_to_eye(rgb: np.ndarray) -> np.ndarray:
    """Linear RGB to colours as yarn, for judging differences: OKLab under ``YARN_VEIL``, with the
    colour axes counting ``EYE_CHROMA`` times."""
    lab = linear_to_oklab(np.clip(rgb, 0, None) * (1 - YARN_VEIL) + YARN_VEIL)
    lab[..., 1:] *= EYE_CHROMA
    return lab


def eye_to_linear(eye: np.ndarray) -> np.ndarray:
    lab = np.array(eye, dtype=np.float64)
    lab[..., 1:] /= EYE_CHROMA
    return np.clip((oklab_to_linear(lab) - YARN_VEIL) / (1 - YARN_VEIL), 0, 1)


def rgb8_to_eye(rgb8: np.ndarray) -> np.ndarray:
    return linear_to_eye(srgb_to_linear(np.asarray(rgb8, dtype=np.float64) / 255.0))


def delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1) * 100.0


def parse_hex(s: str) -> tuple[int, int, int]:
    s = s.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"not a hex colour: {s!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def to_hex(rgb8) -> str:
    r, g, b = (int(v) for v in rgb8)
    return f"#{r:02x}{g:02x}{b:02x}"


def kmeans(points: np.ndarray, k: int, weights: np.ndarray | None = None, restarts: int = 8,
           iters: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Weighted k-means with k-means++ starts; keeps the best of ``restarts`` runs.

    Deterministic for a given seed, so the same image always gives the same chart.
    Returns (centres, labels).
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    uniq = np.unique(pts, axis=0)
    if len(uniq) <= k:
        centres = uniq
        labels = _assign(pts, centres)
        return centres, labels
    rng = np.random.default_rng(seed)
    best = (np.inf, None, None)
    for _ in range(restarts):
        centres = _plusplus(pts, w, k, rng)
        for _ in range(iters):
            labels = _assign(pts, centres)
            new = centres.copy()
            for j in range(k):
                m = labels == j
                if m.any():
                    new[j] = np.average(pts[m], axis=0, weights=w[m])
                else:  # empty cluster: restart it at the worst-fitted point
                    d = np.min(((pts[:, None, :] - new[None]) ** 2).sum(-1), axis=1) * w
                    new[j] = pts[int(np.argmax(d))]
            if np.allclose(new, centres, atol=1e-7):
                centres = new
                break
            centres = new
        labels = _assign(pts, centres)
        cost = float((((pts - centres[labels]) ** 2).sum(-1) * w).sum())
        if cost < best[0]:
            best = (cost, centres, labels)
    return best[1], best[2]


def _assign(pts: np.ndarray, centres: np.ndarray) -> np.ndarray:
    d = ((pts[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
    return np.argmin(d, axis=1)


def _plusplus(pts, w, k, rng):
    centres = [pts[rng.choice(len(pts), p=w / w.sum())]]
    for _ in range(1, k):
        d = np.min(((pts[:, None, :] - np.array(centres)[None]) ** 2).sum(-1), axis=1) * w
        if d.sum() == 0:
            break
        centres.append(pts[rng.choice(len(pts), p=d / d.sum())])
    while len(centres) < k:
        centres.append(centres[-1])
    return np.array(centres)


# hue (degrees in OKLab) of the colours people name, for ``color_name``
_HUES = ((29, "red"), (58, "orange"), (100, "yellow"), (125, "yellow-green"), (145, "green"),
         (180, "teal"), (215, "turquoise"), (258, "blue"), (295, "purple"), (330, "magenta"), (360, "red"))


def color_name(rgb8) -> str:
    """A plain name for a colour, like 'dark red' or 'light grey-blue', to shop for yarn by."""
    L, a, b = rgb8_to_oklab(np.asarray(rgb8, dtype=np.float64))
    C = float(np.hypot(a, b))
    h = float(np.degrees(np.arctan2(b, a))) % 360
    hue = min(_HUES, key=lambda x: min(abs(h - x[0]), 360 - abs(h - x[0])))[1]
    if C < 0.035:
        if L > 0.93 and C > 0.012 and 50 < h < 120:
            return "cream"
        grey = ("white" if L > 0.95 else "light grey" if L > 0.78 else "grey" if L > 0.55
                else "dark grey" if L > 0.32 else "black")
        if C > 0.018 and grey not in ("white", "black"):
            grey += "-" + {"red": "brown", "orange": "brown", "yellow": "beige", "magenta": "purple"}.get(hue, hue)
        return grey
    if (hue == "orange" and (L < 0.6 and C < 0.16 or L < 0.7 and C < 0.12)) or (hue == "red" and L < 0.5 and C < 0.1):
        hue = "brown"
    elif hue == "yellow" and L < 0.7:
        hue = "olive"
    elif hue in ("orange", "yellow") and C < 0.07 and L > 0.75:
        hue = "beige"
    elif hue in ("red", "magenta") and L > 0.75:
        hue = "pink"
    elif hue == "magenta" and L < 0.55:
        hue = "purple"
    lift = 0.1 if hue in ("orange", "yellow", "yellow-green") else 0.0  # these are light by nature
    shade = ("very dark " if L < 0.3 else "dark " if L < 0.45 + lift else "pale " if L > 0.88 + lift
             else "light " if L > 0.76 + lift else "")
    muted = "dusty " if C < 0.07 and hue not in ("brown", "beige", "olive") else ""
    return f"{shade}{muted}{hue}"
