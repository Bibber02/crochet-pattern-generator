"""A 2D chart (graphgan, C2C, tapestry, filet) from a picture, kept open so an assistant (or a
person) can try sizes and colour counts, look closely and recolour stitches by hand.

``ChartStudio.make`` runs the generator (``make2d.make_2d``) and keeps every attempt, so a
smaller or bigger chart, fewer colours or another technique can be compared and the best one
taken back. The chart in use can then be recoloured stitch by stitch (``recolor2d.Painter``),
each change one step to undo. ``review`` measures what is most worth a look: colour running
across the picture's lines, places far from the picture's colours, lines too thin to keep,
single stitches of a colour (fiddly to work), and the work the size asks for.

Coordinates are the chart's own numbers, as printed on it: rows from the bottom (row 1 is the
first worked), stitches from the right (stitch 1 is the right edge).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .chart2d import Chart
from .color import color_name, delta_e, oklab_to_rgb8, rgb8_to_oklab, to_hex
from .make2d import TECHNIQUES, UNITS as UNIT, Result2D, make_2d, write_2d
from .patterns2d import Hand
from .recolor2d import Painter
from .render import chart_image
from .text import Terms

INK = (40, 40, 40)


class ChartError(ValueError):
    """A request the chart cannot take; nothing changed."""


@dataclass
class Attempt:
    settings: dict
    result: Result2D
    painter: Painter = field(init=False)

    def __post_init__(self):
        self.painter = Painter(self.result.chart)


class ChartStudio:
    def __init__(self):
        self.attempts: list[Attempt] = []
        self.at = -1

    # ---------------------------------------------------------------- making
    def make(self, image_path, *, technique: str = "graphgan", width_cm: float | None = None,
             cols: int | None = None, n_colors: int | None = 6, style: str = "auto", smooth_edges: bool = False,
             min_patch: int = 2, yarn: str | None = None, hook_mm: float | None = None, name: str | None = None,
             terms: str = "US", hand: str = "right") -> str:
        """A new attempt from the picture (the earlier ones are kept: ``use``)."""
        path = Path(image_path).expanduser()
        if not path.is_file():
            raise ChartError(f"no picture at {str(image_path)!r}: give the absolute path of a .png or .jpg file")
        if technique not in TECHNIQUES:
            raise ChartError(f"technique is one of {', '.join(TECHNIQUES)}")
        if width_cm is None and cols is None:
            raise ChartError("give the chart's width in cm or in stitches (cols)")
        from .yarn import YarnSetup

        setup = YarnSetup(weight=yarn, hook_mm=hook_mm)
        settings = dict(image=str(path), technique=technique, width_cm=width_cm, cols=cols, n_colors=n_colors,
                        style=style, smooth_edges=smooth_edges, min_patch=min_patch, yarn=yarn, hook_mm=hook_mm,
                        name=name, terms=terms, hand=hand)
        res = make_2d(path, technique, width_cm=None if cols else width_cm, cols=cols, n_colors=n_colors,
                      style=style, smooth_edges=smooth_edges, min_patch=min_patch, name=name or path.stem,
                      terms=Terms(terms), hand=Hand(hand), yarn_setup=setup, pdf=False)
        self.attempts.append(Attempt(settings, res))
        self.at = len(self.attempts) - 1
        return self.describe()

    def use(self, attempt: int) -> str:
        if not 1 <= attempt <= len(self.attempts):
            raise ChartError(f"there are attempts 1 to {len(self.attempts)}")
        self.at = attempt - 1
        return self.describe()

    @property
    def now(self) -> Attempt:
        if self.at < 0:
            raise ChartError("no chart yet: make one from a picture first")
        return self.attempts[self.at]

    def chart(self) -> Chart:
        a = self.now
        return a.painter.chart() if a.painter.changed() or len(a.painter.palette) != len(a.result.chart.palette) \
            else a.result.chart

    def result(self) -> Result2D:
        a = self.now
        painted = a.painter.changed()
        if not painted and len(a.painter.palette) == len(a.result.chart.palette):
            return a.result
        return write_2d(self.chart(), a.result.job, None, pdf=False, painted=painted)

    # ---------------------------------------------------------------- reading
    def attempts_text(self) -> str:
        lines = []
        for k, a in enumerate(self.attempts, 1):
            c, s = a.result.chart, a.settings
            w, h = c.size_cm
            mark = "  <- in use" if k - 1 == self.at else ""
            painted = a.painter.changed()
            lines.append(f"  {k}. {s['technique']}, {c.cols} x {c.rows} {UNIT[s['technique']]} ({w:.0f} x {h:.0f} cm), "
                         f"{len(c.palette)} colours, {s['style']} style" + (", smooth edges" if s["smooth_edges"] else "")
                         + (f", {painted} recoloured by hand" if painted else "") + mark)
        return "\n".join(lines)

    def describe(self) -> str:
        res = self.result()
        out = [f"Attempt {self.at + 1} of {len(self.attempts)}:", res.report.rstrip()]
        if len(self.attempts) > 1:
            out += ["", "All attempts:", self.attempts_text()]
        return "\n".join(out)

    def _cell(self, row: int, stitch: int) -> tuple[int, int]:
        p = self.now.painter
        if not (1 <= row <= p.rows and 1 <= stitch <= p.cols):
            raise ChartError(f"rows are 1 to {p.rows} (from the bottom), stitches 1 to {p.cols} (from the right)")
        return p.rows - row, p.cols - stitch

    def _span(self, rows, stitches) -> tuple[slice, slice]:
        p = self.now.painter
        r_lo, r_hi = rows or (1, p.rows)
        s_lo, s_hi = stitches or (1, p.cols)
        r_lo, r_hi = sorted((int(r_lo), int(r_hi)))
        s_lo, s_hi = sorted((int(s_lo), int(s_hi)))
        a, b = self._cell(r_hi, s_hi)
        c, d = self._cell(r_lo, s_lo)
        return slice(a, c + 1), slice(b, d + 1)

    def picture(self, *, rows=None, stitches=None, size: int = 900) -> Image.Image:
        """The whole chart: the picture beside the chart in yarn colours, both with the chart's
        row and stitch numbers every ten. With ``rows``/``stitches`` (inclusive ranges in the
        chart's numbers): that part of the chart up close, every stitch lettered, beside the
        same part of the picture."""
        a = self.now
        chart = self.chart()
        img = a.result.job.image
        R, C = chart.rows, chart.cols
        if rows or stitches:
            rs, cs = self._span(rows, stitches)
            nr, nc = rs.stop - rs.start, cs.stop - cs.start
            cell = int(np.clip(size / max(nr, nc), 14, 40))
            sq = a.settings["technique"] == "c2c"
            zoom = chart_image(chart, cell_w=cell, square=sq, rows=(rs.start, rs.stop), cols=(cs.start, cs.stop),
                               key=True)
        else:
            rs, cs = slice(0, R), slice(0, C)
            zoom = None
        h, w = img.shape[:2]
        y0, y1 = int(rs.start * h / R), max(int(rs.start * h / R) + 1, int(rs.stop * h / R))
        x0, x1 = int(cs.start * w / C), max(int(cs.start * w / C) + 1, int(cs.stop * w / C))
        part = Image.fromarray(np.asarray(img[y0:y1, x0:x1], np.uint8))
        if zoom is None:
            return _side_by_side(part, self._plain(chart), chart, size)
        part = part.resize((max(1, round(zoom.height * 0.8 * part.width / part.height)), round(zoom.height * 0.8)))
        out = Image.new("RGB", (part.width + zoom.width + 20, max(part.height, zoom.height) + 24), "white")
        d = ImageDraw.Draw(out)
        font = ImageFont.load_default(size=13)
        d.text((4, 4), "the picture", fill=INK, font=font)
        out.paste(part, (0, 24))
        out.paste(zoom, (part.width + 20, 0))
        return out

    @staticmethod
    def _plain(chart: Chart) -> Image.Image:
        rgb = np.array([p.rgb for p in chart.palette], np.uint8)[chart.grid]
        return Image.fromarray(rgb)

    # ---------------------------------------------------------------- reviewing
    def review(self) -> str:
        a = self.now
        chart, tech = self.chart(), a.settings["technique"]
        unit = UNIT[tech]
        issues: list[tuple[float, str]] = []
        n = chart.rows * chart.cols
        if chart.leaks:
            spots = _spots([(chart.rows - r, chart.cols - c) for r, c, _, _ in chart.leaks])
            issues.append((5 + len(chart.leaks) / 10, f"colour runs across a line of the picture in {len(chart.leaks)} "
                           f"places, around {spots}. Look closely there and paint the line colour into the gap."))
        if chart.line_width is not None and not chart.line_width[1]:
            issues.append((8, f"the picture's lines (about {chart.line_width[0]:.1f} {unit} wide) are too thin for this "
                           "chart and were left out: make it wider (more stitches) or with thinner yarn if the "
                           "outlines matter."))
        if tech != "filet":
            lab = np.array([rgb8_to_oklab(np.array(p.rgb)) for p in chart.palette])
            de = delta_e(lab[chart.grid], chart.target_lab)
            for size, (r0, r1, s0, s1), rgb in _missing(de, chart.target_lab):
                issues.append((6 + min(size, 30) / 5, f"{_where(r0, r1, s0, s1)}: {size} {unit} where the "
                               f"picture is {color_name(rgb)} ({to_hex(rgb)}) and the chart has another colour (a "
                               "detail lost or merged). If it matters (eyes, a nose, a highlight), paint it in with "
                               "that colour, or allow more colours."))
            bad = _worst_blocks(de, chart.rows, chart.cols)
            for score, (r0, r1, s0, s1), mean in bad:
                issues.append((score, f"{_where(r0, r1, s0, s1)} are furthest from the picture's colours "
                               f"(delta E {mean:.0f}; above 10 is clearly another colour). Look closely: a missing "
                               "colour (more colours, or add one by hand) or a detail too small for the size."))
            lone = _lone(chart.grid)
            if lone > max(5, n * 0.003):
                issues.append((min(6, lone / 40), f"{lone} single stitches of a colour with no neighbour of the same "
                               "colour: each is a yarn change for one stitch. Raise min_patch, or paint the stray "
                               "ones into their surroundings where they are noise, not detail."))
            letters = chart.letters()
            changes = int((letters[:, 1:] != letters[:, :-1]).sum(axis=1).max()) if chart.cols > 1 else 0
            if changes > 20 and tech.startswith("tapestry"):
                issues.append((4, f"up to {changes} colour changes in a row: heavy going in tapestry crochet. "
                               "Fewer colours, or graphgan with bobbins, make it easier."))
        if n > 12000:
            issues.append((3, f"{n} {unit}: a big project. A smaller width, or thicker yarn, is quicker to make."))
        issues.sort(key=lambda t: -t[0])
        lines = ["To look at next (measured; most important first):"]
        lines += [f"  {k}. {t}" for k, (_, t) in enumerate(issues[:8], 1)] or ["  nothing stands out"]
        lines += ["", "Always check by eye too: picture(rows=..., stitches=...) on the face, eyes, text and edges; "
                  "does each read clearly at this size? If a small detail (an eye, a letter) is lost or blobby, "
                  "a bigger chart or painting it by hand helps more than more colours."]
        if len(self.attempts) == 1:
            lines.append("Only one attempt so far: try another size or colour count and compare.")
        return "\n".join(lines)

    # ---------------------------------------------------------------- changing
    def colours(self) -> str:
        p = self.now.painter
        letters, counts = p.letters(), p.counts()
        return "\n".join(f"  yarn {i}: {pc.name} {pc.hex}" + (f", letter {letters[i]}, {counts[i]} {UNIT[self.now.settings['technique']]}"
                                                              if letters[i] else ", not used")
                         for i, pc in enumerate(p.palette))

    def recolor(self, changes: list[dict]) -> str:
        """Change stitches. Each change is a dict with ``yarn`` (a letter or a colour '#rrggbb' to
        add) and one of: ``cells`` (list of [row, stitch]), ``rows`` and ``stitches`` (inclusive
        ranges: a rectangle), ``fill`` ([row, stitch]: the patch that stitch belongs to),
        ``replace`` (a letter: that yarn everywhere). All changes are one step to undo."""
        a = self.now
        p = a.painter
        before = p.changed()
        p.begin()
        try:
            for ch in changes:
                yarn = self._yarn(ch.get("yarn"))
                if ch.get("cells"):
                    p.paint([self._cell(int(r), int(s)) for r, s in ch["cells"]], yarn)
                elif ch.get("fill"):
                    p.fill(*self._cell(int(ch["fill"][0]), int(ch["fill"][1])), yarn)
                elif ch.get("replace"):
                    p.replace(self._yarn(ch["replace"], add=False), yarn)
                elif ch.get("rows") or ch.get("stitches"):
                    rs, cs = self._span(ch.get("rows"), ch.get("stitches"))
                    rr, cc = np.mgrid[rs, cs]
                    p.paint(np.stack([rr.ravel(), cc.ravel()], 1), yarn)
                else:
                    raise ChartError("each change needs cells, rows/stitches, fill or replace")
        except (ChartError, ValueError, TypeError, IndexError) as exc:
            started = bool(p._stroke)
            p.end()
            if started:
                p.undo()
                p._redo.clear()
            raise ChartError(f"nothing changed: {exc}") from None
        p.end()
        res = self.result()
        return (f"{p.changed() - before:+d} stitches recoloured ({p.changed()} by hand in all). "
                + _short(res) + " Undo with undo_chart.")

    def _yarn(self, yarn, *, add: bool = True) -> int:
        p = self.now.painter
        if yarn is None:
            raise ChartError("say which yarn: its letter (see the key) or a colour like '#a0522d'")
        s = str(yarn).strip()
        letters = p.letters()
        for i, L in enumerate(letters):
            if L is not None and L == s.upper():
                return i
        if s.startswith("#") and len(s) == 7 and add:
            rgb = tuple(int(s[k:k + 2], 16) for k in (1, 3, 5))
            for i, pc in enumerate(p.palette):
                if tuple(pc.rgb) == rgb:
                    return i
            return p.add_color(rgb)
        raise ChartError(f"no yarn {s!r}: use a letter of the chart ({', '.join(L for L in letters if L)})"
                         + (" or a colour like '#a0522d'" if add else ""))

    def undo(self) -> str:
        p = self.now.painter
        if not p.undo():
            raise ChartError("nothing to undo in this attempt")
        return f"Undone. {p.changed()} stitches recoloured by hand now. " + _short(self.result())

    def save(self, folder, style: str = "book") -> str:
        a = self.now
        out = Path(folder).expanduser()
        res = write_2d(self.chart(), a.result.job, out, pdf=True, pages=style, painted=a.painter.changed())
        files = sorted(f.name for f in out.iterdir() if f.is_file())
        return f"Saved to {out}: {', '.join(files)}." + (f" Pattern check: {len(res.problems)} problem(s)."
                                                        if res.problems else " Every row adds up.")


def _short(res: Result2D) -> str:
    c = res.chart
    parts = [f"{len(c.palette)} colours"]
    if c.line_width is not None and c.line_width[1]:
        parts.append(f"colour runs across a line in {len(c.leaks)} places" if c.leaks else "no colour crosses a line")
    if res.problems:
        parts.append(f"{len(res.problems)} pattern problem(s)")
    return "Now: " + ", ".join(parts) + "."


def _side_by_side(picture: Image.Image, plain: Image.Image, chart: Chart, size: int) -> Image.Image:
    R, C = chart.rows, chart.cols
    h = int(size * 0.6)
    ratio = chart.size_cm[0] / chart.size_cm[1]  # stitches are not square: show the real shape
    w = max(1, round(h * ratio))
    if w > size * 0.48:
        w = int(size * 0.48)
        h = max(1, round(w / ratio))
    pic = picture.resize((w, h), Image.LANCZOS)
    ch = plain.resize((w, h), Image.NEAREST)
    m, top = 34, 24
    out = Image.new("RGB", (2 * w + 3 * m, h + top + 26), "white")
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=11)
    d.text((m, 4), "the picture", fill=INK, font=font)
    d.text((2 * m + w, 4), f"the chart, {C} x {R} (rows from the bottom, stitches from the right)", fill=INK, font=font)
    out.paste(pic, (m, top))
    x0 = 2 * m + w
    out.paste(ch, (x0, top))
    for k in range(10, R + 1, 10):
        y = top + h - k * h / R
        d.line([x0 - 4, y, x0 + w, y], fill=(255, 255, 255), width=1)
        d.text((x0 - 6, y), str(k), fill=INK, font=small, anchor="rm")
    for k in range(10, C + 1, 10):
        x = x0 + w - k * w / C
        d.line([x, top, x, top + h + 4], fill=(255, 255, 255), width=1)
        d.text((x, top + h + 6), str(k), fill=INK, font=small, anchor="mt")
    return out


def _worst_blocks(de: np.ndarray, R: int, C: int, k: int = 3) -> list:
    """Up to ``k`` separate blocks (about a tenth of the chart across) furthest from the
    picture's colours, in the chart's numbers."""
    b = max(3, min(R, C) // 10)
    out, used = [], np.zeros(de.shape, bool)
    from scipy.ndimage import uniform_filter

    mean = uniform_filter(de, size=b, mode="nearest")
    for _ in range(k):
        m = np.where(used, -1, mean)
        r, c = np.unravel_index(int(np.argmax(m)), m.shape)
        if m[r, c] < 8:
            break
        r0, r1 = max(0, r - b // 2), min(R, r + b // 2 + 1)
        c0, c1 = max(0, c - b // 2), min(C, c + b // 2 + 1)
        used[max(0, r0 - b):r1 + b, max(0, c0 - b):c1 + b] = True
        out.append((float(m[r, c]) / 4, (R - r1 + 1, R - r0, C - c1 + 1, C - c0), float(m[r, c])))
    return out


def _where(r0, r1, s0, s1) -> str:
    rows = f"row {r0}" if r0 == r1 else f"rows {r0}-{r1}"
    return rows + (f", stitch {s0}" if s0 == s1 else f", stitches {s0}-{s1}")


def _missing(de: np.ndarray, target_lab: np.ndarray, k: int = 4) -> list:
    """Patches of at least two touching stitches that are clearly another colour in the
    picture (delta E over 12): details the chart lost. Biggest first, in the chart's numbers."""
    from scipy.ndimage import find_objects, label

    R, C = de.shape
    lab, n = label(de > 12)
    out = []
    for i, sl in enumerate(find_objects(lab), 1):
        m = lab[sl] == i
        size = int(m.sum())
        if size < 2:
            continue
        rgb = tuple(int(v) for v in oklab_to_rgb8(target_lab[sl][m].mean(0)))
        rs, cs = sl
        out.append((size, (R - rs.stop + 1, R - rs.start, C - cs.stop + 1, C - cs.start), rgb))
    out.sort(key=lambda t: -t[0])
    return out[:k]


def _lone(grid: np.ndarray) -> int:
    g = np.pad(grid, 1, constant_values=-1)
    mid = g[1:-1, 1:-1]
    same = (g[:-2, 1:-1] == mid) | (g[2:, 1:-1] == mid) | (g[1:-1, :-2] == mid) | (g[1:-1, 2:] == mid)
    return int((~same).sum())


def _spots(cells: list[tuple[int, int]], k: int = 4) -> str:
    """A few places, as 'row r, stitch s', spread over the list."""
    cells = sorted(set(cells))
    pick = [cells[i] for i in np.linspace(0, len(cells) - 1, min(k, len(cells))).astype(int)]
    return "; ".join(f"row {r}, stitch {s}" for r, s in pick)
