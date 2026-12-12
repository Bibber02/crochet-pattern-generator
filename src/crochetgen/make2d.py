"""One call from picture to finished 2D pattern files, plus a plain-language report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chart2d import (DEFAULT_GAUGE, Chart, Gauge, Yarn, load_image, make_chart, make_filet_chart,
                      picture_style)
from .checker import check, errors
from .patterns2d import (Corner, Hand, c2c_rows, c2c_text, check_c2c, check_filet, filet_rows, filet_text,
                         graphgan_pattern, tapestry_pattern)
from .pdf import write_pdf
from .render import render_png, render_svg
from .stitches import Terms
from .text import write

TECHNIQUES = ("graphgan", "c2c", "tapestry", "tapestry-round", "filet")

DEFAULT_GAUGE.setdefault("tapestry", Gauge(16, 18))  # sc with carried yarn; often a little taller
DEFAULT_GAUGE.setdefault("tapestry-round", Gauge(16, 18))
DEFAULT_GAUGE.setdefault("filet", Gauge(4, 4))  # squares per 10 cm; very yarn dependent
# Smooth edges work the rows in hdc: a little narrower and much taller than sc rows.
SMOOTH_GAUGE = Gauge(15, 11)

STYLE_NOTE = {
    "drawing": "Picture style: drawing (every clearly different colour kept, crisp outlines). "
               "For photos try the photo style.",
    "photo": "Picture style: photo (colours follow the shading, soft edges). For cartoons, "
             "logos and drawings try the drawing style.",
}

SMOOTH_NOTE = (
    "Smooth edges: rows are worked in hdc (ch 2 to turn, not counted as a stitch). Along "
    "outlines some stitches are dc (taller, marked with an up triangle on the chart) or sc "
    "(shorter, down triangle), so the colour edge sits a third of a row higher or lower. "
    "The row above always evens it out again, so every row stays straight at the sides "
    "and has the same number of stitches. Work every stitch into the top of the stitch "
    "below, as usual."
)

SINGULAR = {"stitches": "stitch", "tiles": "tile", "squares": "square"}
UNITS = {"graphgan": "stitches", "tapestry": "stitches", "tapestry-round": "stitches",
         "c2c": "tiles", "filet": "squares"}

TAPESTRY_NOTE = (
    "Tapestry tip: carry the unused colours inside every stitch. In the round, single crochet "
    "leans, so motifs drift sideways; working in the back loop with a 'modified sc' (yarn over "
    "from the other side) reduces this. Any remaining drift can be cancelled with --lean."
)


@dataclass(frozen=True)
class YarnUse:
    """Yarn per stitch from a swatch: work a swatch, count its stitches, weigh or measure the yarn."""

    cm_per_stitch: float
    spare_pct: float = 10.0

    @staticmethod
    def from_swatch(stitches: int, yarn_cm: float, spare_pct: float = 10.0) -> "YarnUse":
        return YarnUse(yarn_cm / stitches, spare_pct)


@dataclass
class Result2D:
    chart: Chart
    pattern_text: str
    report: str
    problems: list[str]
    yarn_m: dict[str, float] | None


def make_2d(image_path: str | Path, technique: str = "graphgan", *, gauge: Gauge | None = None,
            cols: int | None = None, rows: int | None = None, width_cm: float | None = None,
            height_cm: float | None = None, n_colors: int | None = 6, yarns: list[Yarn] | None = None,
            min_patch: int = 2, min_run: int = 1, max_colors_per_row: int | None = None,
            max_changes_per_row: int | None = None, hand: Hand = Hand.RIGHT,
            corner: Corner | None = None, terms: Terms = Terms.US, name: str | None = None,
            yarn: YarnUse | None = None, lean: float = 0.0, invert: bool = False,
            style: str | None = None, smooth_edges: bool = False,
            out_dir: str | Path | None = None, pdf: bool = True) -> Result2D:
    """Picture to pattern files.

    ``style``: 'drawing' (default) or 'photo', see ``chart2d.PictureStyle``.
    ``smooth_edges`` (graphgan only): hdc rows with sc and dc along outlines, see ``edges2d``.
    """
    if technique not in TECHNIQUES:
        raise ValueError(f"technique must be one of {TECHNIQUES}")
    if smooth_edges and technique != "graphgan":
        raise ValueError("smooth edges work for graphgan only (rows of one colour per stitch, worked flat)")
    style = picture_style(style).name
    gauge = gauge or (SMOOTH_GAUGE if smooth_edges else DEFAULT_GAUGE[technique])
    name = name or Path(image_path).stem
    image = load_image(image_path)
    size = dict(cols=cols, rows=rows, width_cm=width_cm, height_cm=height_cm)
    in_round = technique == "tapestry-round"
    if technique.startswith("tapestry") and max_colors_per_row is None:
        max_colors_per_row = 3  # more carried strands make thick, stiff fabric

    starts, c2c_corner, square, notes = None, None, False, []
    if technique == "filet":
        chart = make_filet_chart(image, gauge, invert=invert, min_patch=min_patch, **size)
    else:
        chart = make_chart(image, gauge, n_colors=n_colors, yarns=yarns, min_patch=min_patch, min_run=min_run,
                           max_colors_per_row=max_colors_per_row, max_changes_per_row=max_changes_per_row,
                           style=style, smooth_edges=smooth_edges, **size)
        notes.append(STYLE_NOTE[style])

    if technique == "c2c":
        corner = corner or (Corner.BOTTOM_RIGHT if hand is Hand.RIGHT else Corner.BOTTOM_LEFT)
        text = c2c_text(chart, corner, terms, name)
        problems = check_c2c(c2c_rows(chart, corner), chart.cols, chart.rows)
        c2c_corner, square = corner.value, True
    elif technique == "filet":
        text = filet_text(chart, hand, terms, name)
        problems = check_filet(filet_rows(chart, hand), chart.cols)
        starts = _alternating(chart.rows, hand)
    else:
        if technique == "graphgan":
            pattern = graphgan_pattern(chart, hand, terms, name)
            if chart.smooth_edges:
                notes.append(SMOOTH_NOTE)
        else:
            pattern = tapestry_pattern(chart, hand, terms, name, in_round=in_round, lean=lean)
            notes.append(TAPESTRY_NOTE)
        text = write(pattern)
        if chart.smooth_edges:
            text = SMOOTH_NOTE + "\n\n" + text
        problems = [str(i) for i in errors(check(pattern))]
        if in_round:
            starts = ["right" if hand is Hand.RIGHT else "left"] * chart.rows
        else:
            starts = _alternating(chart.rows, hand)

    yarn_m = _yarn_metres(chart, technique, yarn) if yarn else None
    report = _report(chart, technique, yarn_m, yarn, problems, min_patch, min_run, max_colors_per_row,
                     max_changes_per_row, hand, corner if technique == "c2c" else None, lean, notes)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "pattern.txt").write_text(text, encoding="utf-8")
        (out / "report.txt").write_text(report, encoding="utf-8")
        render_png(chart, out / "chart.png", square=square, row_starts=starts, title=f"{name} ({technique})",
                   c2c_corner=c2c_corner)
        render_svg(chart, out / "chart.svg", square=square)
        if pdf:
            write_pdf(out / "pattern.pdf", chart, name=name, report=report, instructions=text,
                      row_starts=starts, square=square, c2c_corner=c2c_corner)
    return Result2D(chart, text, report, problems, yarn_m)


def _alternating(n_rows: int, hand: Hand) -> list[str]:
    first = "right" if hand is Hand.RIGHT else "left"
    other = "left" if first == "right" else "right"
    return [first if i % 2 == 0 else other for i in range(n_rows)]


def _yarn_metres(chart: Chart, technique: str, yarn: YarnUse) -> dict[str, float]:
    """Metres per colour, including spare. Tapestry also counts the strands carried inside
    stitches of other colours (one stitch width per stitch carried over)."""
    counts = chart.counts()
    cm = {k: n * yarn.cm_per_stitch for k, n in counts.items()}
    if technique.startswith("tapestry"):
        letters = chart.letters()
        for row in letters:
            present = set(row.tolist())
            for colour in present:
                carried = int((row != colour).sum())
                cm[colour] += carried * chart.gauge.stitch_w_cm
    f = 1 + yarn.spare_pct / 100
    return {k: v * f / 100 for k, v in cm.items()}


def _report(chart, technique, yarn_m, yarn, problems, min_patch, min_run, max_colors, max_changes,
            hand, corner, lean, notes) -> str:
    unit = UNITS[technique]
    w_cm, h_cm = chart.size_cm
    counts = chart.counts()
    letters = chart.letters()
    per_row_colours = max(len(set(r.tolist())) for r in letters)
    per_row_changes = int((letters[:, 1:] != letters[:, :-1]).sum(axis=1).max()) if chart.cols > 1 else 0
    lines = [
        f"Technique: {technique}",
        f"Size: {chart.cols} x {chart.rows} {unit} = {w_cm:.1f} x {h_cm:.1f} cm "
        f"at gauge {chart.gauge.stitches_per_10cm:g} x {chart.gauge.rows_per_10cm:g} {unit} and rows per 10 cm",
        "  (gauge defaults are starting points: measure a swatch and pass --gauge for true sizes)",
        f"Hand: {hand.value}" + (f", start corner: {corner.value}" if corner else "")
        + (f", lean correction: {lean:g} stitches per round" if lean else ""),
        f"Cleanup: patches under {min_patch} {unit} merged"
        + (f"; runs under {min_run} merged" if min_run > 1 else "")
        + (f"; at most {max_colors} colours per row" if max_colors else "")
        + (f"; at most {max_changes} colour changes per row" if max_changes is not None else ""),
        "",
        "Colours:",
    ]
    for p in chart.palette:
        line = f"  {p.letter}  {p.name:<20} {p.hex}  {counts[p.letter]:>6} {unit}"
        if yarn_m:
            line += f"   about {yarn_m[p.letter]:.0f} m"
        lines.append(line)
    if yarn_m:
        lines.append(f"  (yarn: {yarn.cm_per_stitch:.1f} cm per {SINGULAR[unit]} from your swatch, plus {yarn.spare_pct:g}% spare"
                     + (", including carried strands)" if technique.startswith("tapestry") else ")"))
    else:
        lines.append("  (give yarn per stitch from a swatch, e.g. --swatch 400:1500, to get metres per colour)")
    lines.append("")
    if technique != "filet":
        lines.append(f"Most colours in one row: {per_row_colours}; most colour changes in one row: {per_row_changes}")
        acc = chart.accuracy()
        lines.append(f"Colour accuracy (delta E vs picture, lower is better; ~2 is barely visible): "
                     f"mean {acc['mean']:.1f}, 95% of cells under {acc['p95']:.1f}, worst {acc['max']:.1f}")
        if chart.smooth_edges:
            kinds = chart.stitch_keys()
            n_dc, n_sc = int((kinds == "dc").sum()), int((kinds == "sc").sum())
            before, after = chart.edge_error
            lines.append(f"Smooth edges: {n_dc} dc (taller) and {n_sc} sc (shorter) among the hdc; "
                         f"outline error at a third of a row {before:.1f} -> {after:.1f} delta E")
    else:
        changed = float((np.asarray(chart.grid) != np.argmin(
            [[((chart.target_lab - np.array(_lab(p.rgb))) ** 2).sum(-1) for p in chart.palette]], axis=1)[0]).mean())
        lines.append(f"Squares changed by cleanup: {changed * 100:.1f}%")
    lines.append("Pattern check: " + ("OK, every row adds up" if not problems else f"{len(problems)} problem(s)"))
    lines += [f"  {p}" for p in problems]
    lines += [""] + notes if notes else []
    return "\n".join(lines) + "\n"


def _lab(rgb):
    from .color import rgb8_to_oklab
    return rgb8_to_oklab(np.array(rgb))
