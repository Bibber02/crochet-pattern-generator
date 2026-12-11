"""Printable PDF: summary page, chart pages, written instructions.

Built with Pillow only (no extra dependency): every page is an A4 image at
150 dpi. Big charts are split over several pages; every page keeps the whole
chart's row and stitch numbers so pages line up when laid side by side.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .chart2d import Chart
from .render import cell_size, chart_image

DPI = 150
PAGE = (1240, 1754)  # A4 at 150 dpi
MARGIN = 70
INK = (20, 20, 20)


def _page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", PAGE, "white")
    return im, ImageDraw.Draw(im)


def _fit(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
    s = min(max_w / im.width, max_h / im.height, 1.0)
    return im if s == 1.0 else im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.Resampling.LANCZOS)


def _text_pages(title: str, text: str, size: int = 17) -> list[Image.Image]:
    font = ImageFont.load_default(size=size)
    bold = ImageFont.load_default(size=size + 5)
    line_h = int(size * 1.45)
    width_chars = max(40, int((PAGE[0] - 2 * MARGIN) / (size * 0.52)))
    lines: list[str] = []
    for raw in text.splitlines():
        lines.extend(textwrap.wrap(raw, width_chars, subsequent_indent="    ") or [""])
    per_page = (PAGE[1] - 2 * MARGIN - 50) // line_h
    pages = []
    for i in range(0, max(1, len(lines)), per_page):
        im, d = _page()
        d.text((MARGIN, MARGIN), title, fill=INK, font=bold)
        y = MARGIN + 50
        for line in lines[i:i + per_page]:
            d.text((MARGIN, y), line, fill=INK, font=font)
            y += line_h
        pages.append(im)
    return pages


def write_pdf(path: str | Path, chart: Chart, *, name: str, report: str, instructions: str,
              row_starts: list[str] | None = None, square: bool = False, c2c_corner: str | None = None,
              cell_w: int = 20) -> int:
    """Write the PDF; returns the number of pages."""
    pages: list[Image.Image] = []

    # 1. summary: report + whole chart overview
    overview = chart_image(chart, cell_w=max(4, min(14, (PAGE[0] - 2 * MARGIN - 80) // max(1, chart.cols))),
                           square=square, row_starts=row_starts, show_letters=False, c2c_corner=c2c_corner)
    summary = _text_pages(name, report, size=16)[0]
    d = ImageDraw.Draw(summary)
    used = MARGIN + 50 + int(16 * 1.45) * (len(report.splitlines()) + 1)
    ov = _fit(overview, PAGE[0] - 2 * MARGIN, PAGE[1] - used - MARGIN)
    summary.paste(ov, (MARGIN, used))
    d.text((MARGIN, PAGE[1] - MARGIN + 20), "Overview. Detailed chart pages follow.", fill=INK,
           font=ImageFont.load_default(size=14))
    pages.append(summary)

    # 2. chart pages at a readable size, split into windows
    cw, ch = cell_size(chart, cell_w, square)
    avail_w, avail_h = PAGE[0] - 2 * MARGIN - 80, PAGE[1] - 2 * MARGIN - 140
    per_c = max(5, avail_w // cw)
    per_r = max(5, avail_h // ch)
    n_c, n_r = math.ceil(chart.cols / per_c), math.ceil(chart.rows / per_r)
    k = 0
    for i in range(n_r):  # top band first, as the chart reads
        for j in range(n_c):
            k += 1
            r0, r1 = i * per_r, min(chart.rows, (i + 1) * per_r)
            c0, c1 = j * per_c, min(chart.cols, (j + 1) * per_c)
            rows_label = f"rows {chart.rows - r1 + 1}-{chart.rows - r0}"
            cols_label = f"stitches {chart.cols - c1 + 1}-{chart.cols - c0} (counted from the right)"
            title = f"{name}: chart page {k} of {n_r * n_c}, {rows_label}, {cols_label}"
            img = chart_image(chart, cell_w=cell_w, square=square, row_starts=row_starts, title=title,
                              rows=(r0, r1), cols=(c0, c1), c2c_corner=c2c_corner, key=True)
            page, _ = _page()
            page.paste(_fit(img, PAGE[0] - 2 * MARGIN, PAGE[1] - 2 * MARGIN), (MARGIN, MARGIN))
            pages.append(page)

    # 3. written instructions
    pages.extend(_text_pages(f"{name}: instructions", instructions))
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=DPI)
    return len(pages)
