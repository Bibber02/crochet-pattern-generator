"""Draw a chart as PNG or SVG, with cells at the real stitch proportions.

Graphgan and tapestry charts are drawn with each cell as wide and tall as a
stitch, so the picture on screen matches the finished fabric. Row numbers sit
on the side where that row starts. Bold lines every 10 stitches help counting.
C2C charts number each diagonal row at both of its ends.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .chart2d import Chart

GRID = (150, 150, 150)
GRID_BOLD = (40, 40, 40)
INK = (20, 20, 20)
DIAG = (180, 40, 40)


def _ink_on(rgb) -> tuple[int, int, int]:
    r, g, b = rgb
    return (0, 0, 0) if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else (255, 255, 255)


def cell_size(chart: Chart, cell_w: int, square: bool) -> tuple[int, int]:
    if square:
        return cell_w, cell_w
    return cell_w, max(4, round(cell_w * chart.gauge.stitch_h_cm / chart.gauge.stitch_w_cm))


def chart_image(chart: Chart, *, cell_w: int = 18, square: bool = False,
                row_starts: list[str] | None = None, show_letters: bool = True, title: str = "",
                rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None,
                c2c_corner: str | None = None, key: bool = True) -> Image.Image:
    """Draw the chart, or the window ``rows`` x ``cols`` of it (picture coordinates, top row 0).

    Numbers are always those of the whole chart, so pages of a big chart line up.
    ``row_starts[i]`` is 'right' or 'left': where row i+1 (from the bottom) starts.
    ``c2c_corner`` ('bottom-right' / 'bottom-left') switches to diagonal row numbers.
    """
    r0, r1 = rows or (0, chart.rows)
    c0, c1 = cols or (0, chart.cols)
    nr, nc = r1 - r0, c1 - c0
    cw, ch = cell_size(chart, cell_w, square)
    font = ImageFont.load_default(size=max(9, min(cw, ch) - 6))
    small = ImageFont.load_default(size=11)
    margin, top = 40, (30 if title else 8) + 16
    key_h = (22 * (len(chart.palette) + chart.smooth_edges) + 16) if key else 0
    W = margin * 2 + nc * cw
    H = top + nr * ch + 28 + key_h
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    if title:
        d.text((margin, 6), title, fill=INK, font=ImageFont.load_default(size=14))
    letters = chart.letters()
    y_of = _boundary_y(chart, r0, ch, top, nr)
    stitches = chart.stitch_keys() if chart.smooth_edges else None
    for r in range(r0, r1):
        for c in range(c0, c1):
            p = chart.palette[chart.grid[r, c]]
            x = margin + (c - c0) * cw
            y, y2 = y_of(r, c), y_of(r + 1, c)
            d.rectangle([x, y, x + cw, y2], fill=p.rgb)
            if show_letters and min(cw, ch) >= 14:
                d.text((x + cw / 2, (y + y2) / 2), letters[r, c], fill=_ink_on(p.rgb), font=font, anchor="mm")
            if stitches is not None and stitches[r, c] != "hdc":
                _height_mark(d, x, y, y2, cw, stitches[r, c] == "dc", _ink_on(p.rgb))
    for c in range(c0, c1 + 1):
        x = margin + (c - c0) * cw
        bold = (chart.cols - c) % 10 == 0
        d.line([x, top, x, top + nr * ch], fill=GRID_BOLD if bold else GRID, width=2 if bold else 1)
    for r in range(r0, r1 + 1):
        bold = (chart.rows - r) % 10 == 0
        for c in range(c0, c1):  # one segment per stitch: with smooth edges boundaries step
            x, y = margin + (c - c0) * cw, y_of(r, c)
            d.line([x, y, x + cw, y], fill=GRID_BOLD if bold else GRID, width=2 if bold else 1)

    if c2c_corner:
        _c2c_labels(d, chart, c2c_corner, r0, r1, c0, c1, margin, top, cw, ch, small)
    else:
        for r in range(r0, r1):
            i = chart.rows - 1 - r  # 0 = bottom row
            y = top + (r - r0) * ch + ch / 2
            side = row_starts[i] if row_starts else "right"
            if row_starts or (i + 1) % 5 == 0 or i == 0:
                x = margin + nc * cw + 4 if side == "right" else margin - 4
                d.text((x, y), str(i + 1), fill=INK, font=small, anchor="lm" if side == "right" else "rm")
        for c in range(c0, c1):  # stitch numbers along the bottom, counted from the right
            n = chart.cols - c
            if n % 10 == 0 or n == 1:
                d.text((margin + (c - c0) * cw + cw / 2, top + nr * ch + 4), str(n), fill=INK, font=small, anchor="mt")
    if key:
        y = top + nr * ch + 24
        if stitches is not None:
            _height_mark(d, margin, y, y + 16, 16, True, INK)
            _height_mark(d, margin + 150, y, y + 16, 16, False, INK)
            d.text((margin + 22, y + 8), "dc (taller)", fill=INK, font=small, anchor="lm")
            d.text((margin + 172, y + 8), "sc (shorter)     unmarked: hdc", fill=INK, font=small, anchor="lm")
            y += 22
        counts = chart.counts()
        for p in chart.palette:
            d.rectangle([margin, y, margin + 16, y + 16], fill=p.rgb, outline=INK)
            label = p.name if p.name == p.hex else f"{p.name}  {p.hex}"
            d.text((margin + 24, y + 8), f"{p.letter}  {label}  ({counts[p.letter]})", fill=INK, font=small, anchor="lm")
            y += 22
    return im


def _boundary_y(chart: Chart, r0: int, ch: float, top: float, nr: int):
    """y of the top edge of picture row r in column c (r = rows is the bottom edge). With
    smooth edges boundaries move by thirds of a row; kept inside this window's band."""
    off = chart.edge_offsets

    def y_of(r: int, c: int) -> float:
        y = top + (r - r0) * ch
        if off is not None:
            y -= off[chart.rows - r, c] * ch / 3
        return min(max(y, top), top + nr * ch)
    return y_of


def _height_mark(d, x, y, y2, cw, taller: bool, ink) -> None:
    """Small triangle in the cell corner: up for a taller stitch (dc), down for a shorter (sc)."""
    s = max(3, min(cw, y2 - y) * 0.3)
    x0, yb = x + 2, y2 - 2
    pts = [(x0, yb), (x0 + s, yb), (x0 + s / 2, yb - s)] if taller else [(x0, yb - s), (x0 + s, yb - s), (x0 + s / 2, yb)]
    d.polygon(pts, fill=ink)


def _c2c_labels(d, chart, corner, r0, r1, c0, c1, margin, top, cw, ch, font):
    """Number each diagonal row where it meets the chart's edges (only edges in this window)."""
    H, W = chart.rows, chart.cols
    every = 1 if min(cw, ch) >= 14 else 5

    def x_of(c):  # distance from the start corner along the bottom edge
        return W - 1 - c if corner == "bottom-right" else c

    def show(n):
        return every == 1 or n % every == 0 or n == 1

    nr, nc = r1 - r0, c1 - c0
    start_right = corner == "bottom-right"
    if r1 == H:  # bottom edge: row number x + 1
        for c in range(c0, c1):
            n = x_of(c) + 1
            if show(n):
                d.text((margin + (c - c0) * cw + cw / 2, top + nr * ch + 3), str(n), fill=DIAG, font=font, anchor="mt")
    if r0 == 0:  # top edge: row number x + H
        for c in range(c0, c1):
            n = x_of(c) + H
            if show(n):
                d.text((margin + (c - c0) * cw + cw / 2, top - 3), str(n), fill=DIAG, font=font, anchor="mb")
    start_col = W - 1 if start_right else 0
    far_col = 0 if start_right else W - 1
    right_x, left_x = margin + nc * cw + 4, margin - 4
    for r in range(r0, r1):
        y = H - 1 - r
        yy = top + (r - r0) * ch + ch / 2
        if c0 <= start_col < c1 and show(y + 1):
            d.text((right_x if start_right else left_x, yy), str(y + 1), fill=DIAG, font=font,
                   anchor="lm" if start_right else "rm")
        if c0 <= far_col < c1 and show(W + y):
            d.text((left_x if start_right else right_x, yy), str(W + y), fill=DIAG, font=font,
                   anchor="rm" if start_right else "lm")


def render_png(chart: Chart, path: str | Path, **kw) -> None:
    chart_image(chart, **kw).save(path)


def render_svg(chart: Chart, path: str | Path, *, cell_w: float = 10.0, square: bool = False) -> None:
    cw = cell_w
    ch = cell_w if square else cell_w * chart.gauge.stitch_h_cm / chart.gauge.stitch_w_cm
    W, H = chart.cols * cw, chart.rows * ch
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.2f} {H:.2f}" '
             f'width="{W:.0f}" height="{H:.0f}" shape-rendering="crispEdges">']
    off = chart.edge_offsets
    for r in range(chart.rows):
        if off is not None:  # boundaries step by thirds of a row: one rect per stitch
            for c in range(chart.cols):
                p = chart.palette[chart.grid[r, c]]
                y = r * ch - off[chart.rows - r, c] * ch / 3
                y2 = (r + 1) * ch - off[chart.rows - r - 1, c] * ch / 3
                parts.append(f'<rect x="{c * cw:.2f}" y="{y:.2f}" width="{cw:.2f}" height="{y2 - y:.2f}" '
                             f'fill="{p.hex}"><title>{p.letter}</title></rect>')
            continue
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
        if off is None:
            parts.append(f'<line x1="0" y1="{r * ch:.2f}" x2="{W:.2f}" y2="{r * ch:.2f}" stroke="#333" stroke-width="{sw}"/>')
            continue
        ys = r * ch - off[chart.rows - r] * ch / 3
        pts = " ".join(f"{c * cw:.2f},{ys[c]:.2f} {(c + 1) * cw:.2f},{ys[c]:.2f}" for c in range(chart.cols))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#333" stroke-width="{sw}"/>')
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")
