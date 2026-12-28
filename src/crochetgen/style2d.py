"""Is a picture a drawing or a photo? The two are turned into stitches in different ways.

A drawing is flat colour with sharp edges in between; a photo changes a little almost
everywhere. So: look at the places where the colour changes at all, and see how many of those
changes are slight. In drawings (also shaded ones, and scans of printed cards) most are sharp;
in photos and paintings most are slight.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .color import linear_to_eye, srgb_to_linear

STYLES = ("auto", "drawing", "photo")
DEFAULT_STYLE = "auto"

SIZE = 240  # the picture is looked at this many pixels wide or high: its texture, not its noise
CHANGE = 0.055  # colours further apart than this (in "eye" colours) differ; less is noise
SHARP = 0.16  # ... and further than this is a clear edge
SLIGHT = 0.42  # with at least this share of slight changes, it is a photo


def slight_changes(image: np.ndarray) -> float:
    """Which share of the places where the colour changes have only a slight change."""
    h, w = image.shape[:2]
    f = min(1.0, SIZE / max(h, w))
    size = (max(1, round(w * f)), max(1, round(h * f)))
    lin = srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)[image]
    small = np.stack([np.asarray(Image.fromarray(lin[..., i]).resize(size, Image.Resampling.BOX))
                      for i in range(3)], axis=-1)
    eye = linear_to_eye(small)
    step = np.zeros(eye.shape[:2])
    for i in range(3):  # (the median takes out noise and compression marks, but no edges)
        c = ndi.median_filter(eye[..., i], 3, mode="nearest")
        step += (ndi.maximum_filter(c, 3) - ndi.minimum_filter(c, 3)) ** 2
    step = np.sqrt(step)
    slight, sharp = ((step >= CHANGE) & (step < SHARP)).mean(), (step >= SHARP).mean()
    return float(slight / (slight + sharp + 0.02))


def picture_style(style: str | None, image: np.ndarray | None = None) -> str:
    """'drawing' or 'photo': what was asked for, or with 'auto' (or None) what the picture is."""
    style = style or DEFAULT_STYLE
    if style not in STYLES:
        raise ValueError(f"picture style must be one of {STYLES}")
    if style != "auto" or image is None:
        return style
    return "photo" if slight_changes(image) >= SLIGHT else "drawing"
