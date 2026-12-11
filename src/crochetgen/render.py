"""Draw a chart as PNG or SVG, with cells at the real stitch proportions.

Graphgan charts are drawn with each cell as wide and tall as a stitch, so the
picture on screen matches the finished fabric. Row numbers sit on the side
where that row starts. Bold lines every 10 stitches help counting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .chart2d import Chart

GRID = (150, 150, 150)
GRID_BOLD = (40, 40, 40)
INK = (20, 20, 20)


def _ink_on(rgb) -> tuple[int, int, int]:
    r, g, b = rgb
    return (0, 0, 0) if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else (255, 255, 255)


def _cell_size(chart: Chart, cell_w: int, square: bool) -> tuple[int, int]:
    if square:
        return cell_w, cell_w
    return cell_w, max(4, round(cell_w * chart.gauge.stitch_h_cm / chart.gauge.stitch_w_cm))


def render_png(chart: Chart, path: str | Path, *, cell_w: int = 18, square: bool = False,
               row_starts: list[str] | None = None, show_letters: bool = True, title: str = "") -> None:
    """``row_starts[i]`` is 'right' or 'left': where row i+1 (counted from the bottom) starts."""
    cw, ch = _cell_size(chart, cell_w, square)
    font = ImageFont.load_default(size=max(9, min(cw, ch) - 6))
    small = ImageFont.load_default(size=11)
    margin, top = 36, 28 if title else 10
    key_h = 22 * len(chart.palette) + 16
    W = margin * 2 + chart.cols * cw
    H = top + chart.rows * ch + 30 + key_h
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    if title:
        d.text((margin, 6), title, fill=INK, font=ImageFont.load_default(size=14))
    letters = chart.letters()
    for r in range(chart.rows):
        for c in range(chart.cols):
            p = chart.palette[chart.grid[r, c]]
            x0, y0 = margin + c * cw, top + r * ch
            d.rectangle([x0, y0, x0 + cw, y0 + ch], fill=p.rgb)
            if show_letters and min(cw, ch) >= 14:
                d.text((x0 + cw / 2, y0 + ch / 2), letters[r, c], fill=_ink_on(p.rgb), font=font, anchor="mm")
    for c in range(chart.cols + 1):
        x = margin + c * cw
        bold = (chart.cols - c) % 10 == 0
        d.line([x, top, x, top + chart.rows * ch], fill=GRID_BOLD if bold else GRID, width=2 if bold else 1)
    for r in range(chart.rows + 1):
        y = top + r * ch
        bold = (chart.rows - r) % 10 == 0
        d.line([margin, y, margin + chart.cols * cw, y], fill=GRID_BOLD if bold else GRID, width=2 if bold else 1)
    for i in range(chart.rows):  # i = 0 is the bottom row
        y = top + (chart.rows - 1 - i) * ch + ch / 2
        side = row_starts[i] if row_starts else "right"
        if row_starts or (i + 1) % 5 == 0 or i == 0:
            x = margin + chart.cols * cw + 4 if side == "right" else margin - 4
            d.text((x, y), str(i + 1), fill=INK, font=small, anchor="lm" if side == "right" else "rm")
    y = top + chart.rows * ch + 24
    counts = chart.counts()
    for p in chart.palette:
        d.rectangle([margin, y, margin + 16, y + 16], fill=p.rgb, outline=INK)
        d.text((margin + 24, y + 8), f"{p.letter}  {p.name if p.name == p.hex else p.name + '  ' + p.hex}  ({counts[p.letter]})",
               fill=INK, font=small, anchor="lm")
        y += 22
    im.save(path)


def render_svg(chart: Chart, path: str | Path, *, cell_w: float = 10.0, square: bool = False) -> None:
    cw = cell_w
    ch = cell_w if square else cell_w * chart.gauge.stitch_h_cm / chart.gauge.stitch_w_cm
    W, H = chart.cols * cw, chart.rows * ch
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.2f} {H:.2f}" '
             f'width="{W:.0f}" height="{H:.0f}" shape-rendering="crispEdges">']
    for r in range(chart.rows):
        # merge horizontal runs into one rect each to keep files small
        row = chart.grid[r]
        starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        ends = np.r_[starts[1:], len(row)]
        for s, e in zip(starts, ends):
            p = chart.palette[row[s]]
            parts.append(f'<rect x="{s * cw:.2f}" y="{r * ch:.2f}" width="{(e - s) * cw:.2f}" '
                         f'height="{ch:.2f}" fill="{p.hex}"><title>{p.letter}</title></rect>')
    for c in range(chart.cols + 1):
        sw = 0.6 if (chart.cols - c) % 10 == 0 else 0.2
        parts.append(f'<line x1="{c * cw:.2f}" y1="0" x2="{c * cw:.2f}" y2="{H:.2f}" stroke="#333" stroke-width="{sw}"/>')
    for r in range(chart.rows + 1):
        sw = 0.6 if (chart.rows - r) % 10 == 0 else 0.2
        parts.append(f'<line x1="0" y1="{r * ch:.2f}" x2="{W:.2f}" y2="{r * ch:.2f}" stroke="#333" stroke-width="{sw}"/>')
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")
