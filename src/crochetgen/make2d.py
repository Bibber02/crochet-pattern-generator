"""One call from picture to finished 2D pattern files, plus a plain-language report."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from .chart2d import (DEFAULT_GAUGE, Chart, Gauge, Yarn, cell_average_lab, cell_spread, grid_size, load_image,
                      make_chart, make_filet_chart)
from .checker import check, errors
from .patterns2d import (Corner, Hand, c2c_rows, c2c_text, check_c2c, check_filet, filet_rows, filet_text,
                         graphgan_pattern, tapestry_pattern)
from .pdf import chart_pages
from .render import render_png, render_svg
from .stitches import Terms
from .style2d import picture_style
from .text import write
from .yarn import (PURPOSES, WEIGHTS, YarnPlan, YarnSetup, amounts_lines, nearest_hook, plan_yarn, sc_width_mm,
                   technique_gauge)

TECHNIQUES = ("graphgan", "c2c", "tapestry", "tapestry-round", "filet")


class Stage2D(Enum):
    """Milestones in a full chart export. No estimate of how long each takes."""

    READ = "Reading the picture"
    SIZE = "Planning the size and yarn"
    COLOURS = "Choosing colours and placing stitches"
    ROWS = "Writing and checking the instructions"
    CHART = "Drawing the printable chart"
    PDF = "Saving the PDF"


Progress2D = Callable[[Stage2D, Chart | None], None]


DEFAULT_GAUGE.setdefault("tapestry", Gauge(16, 18))  # sc with carried yarn; often a little taller
DEFAULT_GAUGE.setdefault("tapestry-round", Gauge(16, 18))
DEFAULT_GAUGE.setdefault("filet", Gauge(4, 4))  # squares per 10 cm; very yarn dependent
# Smooth edges work the rows in hdc: a little narrower and much taller than sc rows.
SMOOTH_GAUGE = Gauge(15, 11)

STYLE_NOTE = {
    "drawing": "Picture type: drawing (every clearly different colour kept, even lines, colours inside "
               "the lines).",
    "photo": "Picture type: photo (shading in clean areas of colour, the colours the eye would miss first).",
}
STYLE_SEEN = " The program saw this by itself; if it is wrong, choose the other type."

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
    yarn_plan: YarnPlan | None = None
    job: "Job2D | None" = None  # how it was made: to write it again after the chart is recoloured
    guide: object = None  # guide.Guide: the pattern to print or follow


@dataclass
class Job2D:
    """Everything besides the chart that the pattern, report and files are made from."""

    technique: str
    name: str
    hand: Hand
    terms: Terms
    corner: Corner | None
    lean: float
    yarn: YarnUse | None
    plan: YarnPlan | None
    image: np.ndarray
    yarns: list[Yarn] | None
    min_patch: int
    min_run: int
    max_colors_per_row: int | None
    max_changes_per_row: int | None
    style_note: str | None


def make_2d(image_path: str | Path, technique: str = "graphgan", *, gauge: Gauge | None = None,
            cols: int | None = None, rows: int | None = None, width_cm: float | None = None,
            height_cm: float | None = None, n_colors: int | None = 6, yarns: list[Yarn] | None = None,
            min_patch: int = 2, min_run: int = 1, max_colors_per_row: int | None = None,
            max_changes_per_row: int | None = None, hand: Hand = Hand.RIGHT,
            corner: Corner | None = None, terms: Terms = Terms.US, name: str | None = None,
            yarn: YarnUse | None = None, lean: float = 0.0, invert: bool = False,
            style: str | None = None, smooth_edges: bool = False,
            yarn_setup: YarnSetup | None = None,
            out_dir: str | Path | None = None, pdf: bool = True, pages: str = "book",
            on_progress: Progress2D | None = None) -> Result2D:
    """Picture to pattern files.

    A progress observer receives stage changes, with the read-only chart at the start
    of the instructions stage. There is no extra rendering or per-stitch work.
    ``style``: 'drawing' or 'photo' (see ``chart2d``), or 'auto' (the default): see ``style2d``.
    ``smooth_edges`` (graphgan only): hdc rows with sc and dc along outlines, see ``edges2d``.
    ``yarn_setup``: the crocheter's yarn, strands and hook (anything left as None is
    recommended). The stitch size then comes from it (unless ``gauge`` is given, which counts as
    a measured swatch), and the report says what yarn and hook to use and how much yarn to buy.
    ``pages``: how ``pattern.pdf`` is written, a key of ``guide.STYLES``."""
    if technique not in TECHNIQUES:
        raise ValueError(f"technique must be one of {TECHNIQUES}")
    if smooth_edges and technique != "graphgan":
        raise ValueError("smooth edges work for graphgan only (rows of one colour per stitch, worked flat)")
    name = name or Path(image_path).stem
    if on_progress:
        on_progress(Stage2D.READ, None)
    image = load_image(image_path)
    if on_progress:
        on_progress(Stage2D.SIZE, None)
    asked, style = style, picture_style(style, image)
    size = dict(cols=cols, rows=rows, width_cm=width_cm, height_cm=height_cm)
    plan = None
    if yarn_setup is not None:
        if gauge is not None and yarn_setup.swatch is None:
            from dataclasses import replace

            yarn_setup = replace(yarn_setup, swatch=gauge)
        ideal, why = (None, None)
        if yarn_setup.swatch is None and (yarn_setup.weight is None or yarn_setup.strands is None):
            ideal, why = detail_thickness(image, technique, yarn_setup, **size)
        plan = plan_yarn(yarn_setup, technique, ideal, why)
        gauge = plan.gauge
        if smooth_edges and yarn_setup.swatch is None:
            # the plan is for sc; hdc rows are about 1.5 times as tall (a measured swatch is
            # taken to be in the stitch the rows are worked in)
            gauge = Gauge(gauge.stitches_per_10cm, gauge.rows_per_10cm / 1.5)
    gauge = gauge or (SMOOTH_GAUGE if smooth_edges else DEFAULT_GAUGE[technique])
    if technique.startswith("tapestry") and max_colors_per_row is None:
        max_colors_per_row = 3  # more carried strands make thick, stiff fabric

    if on_progress:
        on_progress(Stage2D.COLOURS, None)
    if technique == "filet":
        chart = make_filet_chart(image, gauge, invert=invert, min_patch=min_patch, style=style, **size)
    else:
        chart = make_chart(image, gauge, n_colors=n_colors, yarns=yarns, min_patch=min_patch, min_run=min_run,
                           max_colors_per_row=max_colors_per_row, max_changes_per_row=max_changes_per_row,
                           style=style, smooth_edges=smooth_edges, **size)
    if technique == "c2c":
        corner = corner or (Corner.BOTTOM_RIGHT if hand is Hand.RIGHT else Corner.BOTTOM_LEFT)
    job = Job2D(technique, name, hand, terms, corner if technique == "c2c" else None, lean, yarn, plan, image, yarns,
                min_patch, min_run, max_colors_per_row, max_changes_per_row,
                None if technique == "filet" else STYLE_NOTE[style] + (STYLE_SEEN if asked != style else ""))
    return write_2d(chart, job, out_dir, pdf=pdf, pages=pages, on_progress=on_progress)


def write_2d(chart: Chart, job: Job2D, out_dir: str | Path | None = None, *, pdf: bool = True,
             pages: str = "book", painted: int = 0, on_progress: Progress2D | None = None) -> Result2D:
    """The pattern, report and files for a chart (made by ``make_2d``, or recoloured by hand since:
    ``painted`` stitches changed)."""
    if on_progress:
        on_progress(Stage2D.ROWS, chart)
    technique, name, hand, terms, corner, lean = job.technique, job.name, job.hand, job.terms, job.corner, job.lean
    yarn, plan, image, yarns = job.yarn, job.plan, job.image, job.yarns
    in_round = technique == "tapestry-round"
    starts, c2c_corner, square, pattern = None, None, False, None
    notes = [job.style_note] if job.style_note else []
    if technique == "c2c":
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
    report = _report(chart, technique, yarn_m, yarn, problems, job.min_patch, job.min_run, job.max_colors_per_row,
                     job.max_changes_per_row, hand, corner, lean, notes, painted)
    if plan is not None:
        report = _with_plan(report, chart, technique, plan, yarn, image, yarns)
    from .guide import amounts_of, guide_for_chart, write_guide

    guide = guide_for_chart(chart, job, pattern=pattern, report=report, plan=plan,
                            amounts=amounts_of(plan, _colour_cm(chart, technique, plan, yarn)) if plan else None,
                            charts=lambda: chart_pages(chart, name=name, row_starts=starts, square=square,
                                                       c2c_corner=c2c_corner))
    if out_dir is not None:
        if on_progress:
            on_progress(Stage2D.CHART, None)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "pattern.txt").write_text(text, encoding="utf-8")
        (out / "report.txt").write_text(report, encoding="utf-8")
        render_png(chart, out / "chart.png", square=square, row_starts=starts, title=f"{name} ({technique})",
                   c2c_corner=c2c_corner)
        render_svg(chart, out / "chart.svg", square=square)
        if pdf:
            if on_progress:
                on_progress(Stage2D.PDF, None)
            write_guide(out, guide, pages)
    return Result2D(chart, text, report, problems, yarn_m, plan, job, guide)


# ------------------------------------------------------------------ yarn thickness and amounts

MAX_UNITS = {"c2c": 8000, "filet": 20000}  # more than this is too much work for one piece
MAX_STITCHES = 45000


def detail_loss(image: np.ndarray, rows: int, cols: int, ref: int = 360) -> float:
    """How much of the picture's detail a chart this size loses: the mean colour difference
    (delta E) between the picture and its cell averages, both at a reference size."""
    h, w = image.shape[:2]
    s = min(1.0, ref / max(h, w))
    rh, rw = max(1, round(h * s)), max(1, round(w * s))
    reference = cell_average_lab(image, rh, rw)
    cells = cell_average_lab(image, min(rows, rh), min(cols, rw))
    ri = (np.arange(rh) * cells.shape[0] // rh)[:, None]
    ci = (np.arange(rw) * cells.shape[1] // rw)[None, :]
    return float(np.linalg.norm(reference - cells[ri, ci], axis=-1).mean() * 100)


def detail_thickness(image: np.ndarray, technique: str, setup: YarnSetup, *, cols=None, rows=None,
                     width_cm=None, height_cm=None) -> tuple[float | None, str | None]:
    """The yarn thickness (mm) this picture needs at this size: the thickest yarn that keeps
    nearly all the detail that thinner yarn would show, within a sensible number of stitches."""
    if cols is not None or rows is not None:
        return None, None  # the size is given in stitches: any yarn shows the same detail
    purpose = PURPOSES[technique]
    unit = UNITS[technique]
    n = setup.strands or 1
    cands = []
    for wt in WEIGHTS:
        thread_ok = technique == "filet"
        if wt.key == "jumbo" or (wt.key == "lace" and not thread_ok) or (
                thread_ok and wt.key in ("bulky", "super-bulky")):
            continue
        d = wt.thickness_mm * np.sqrt(n)
        hook = setup.hook_mm or nearest_hook(purpose.ratio * d)
        g = technique_gauge(technique, sc_width_mm(hook, d))
        r, c = grid_size(image.shape, g, width_cm=width_cm, height_cm=height_cm)
        cands.append((wt, d, r, c, detail_loss(image, r, c)))
    cap = MAX_UNITS.get(technique, MAX_STITCHES)
    ok = [x for x in cands if x[2] * x[3] <= cap] or [cands[-1]]
    best = min(x[4] for x in ok)
    pick = max((x for x in ok if x[4] <= min(1.6 * best, best + 1.0) + 1e-9), key=lambda x: x[1])
    wt, d, r, c, loss = pick
    finer = [x for x in ok if x[1] < d]
    why = f"at this size it gives {c} x {r} {unit}, which keeps the picture's detail"
    if finer:
        f = finer[0]
        why += (f"; thinner {f[0].name} would show a little more detail but takes {f[2] * f[3] / (r * c):.1f} "
                f"times as many {unit}")
    return float(d), why


def _unit_cm(technique: str, plan: YarnPlan, letter: str) -> float:
    if technique == "c2c":
        return plan.cm_per_unit("c2c")
    if technique == "filet":
        return plan.cm_per_unit("filet-block" if letter == "X" else "filet-space")
    return plan.cm_per_unit("sc")


def _colour_cm(chart: Chart, technique: str, plan: YarnPlan, swatch: YarnUse | None) -> dict[str, float]:
    """Yarn per colour in cm, the carried strands of tapestry included (filet: one thread, 'A')."""
    counts = chart.counts()
    cm = {}
    for p in chart.palette:
        per = swatch.cm_per_stitch if swatch else _unit_cm(technique, plan, p.letter)
        cm[p.letter] = counts[p.letter] * per
    if technique.startswith("tapestry"):
        letters = chart.letters()
        for row in letters:
            for colour in set(row.tolist()):
                cm[colour] += int((row != colour).sum()) * plan.sc_w_mm / 10 * plan.strands
    return {"A": sum(cm.values())} if technique == "filet" else cm


def _with_plan(report: str, chart: Chart, technique: str, plan: YarnPlan, swatch: YarnUse | None,
               image: np.ndarray, yarns: list[Yarn] | None) -> str:
    """The report with the yarn and hook first, then yarn to buy and colour advice."""
    from .palette import advice_lines

    cm = _colour_cm(chart, technique, plan, swatch)
    names = {"A": "thread"} if technique == "filet" else {p.letter: p.name for p in chart.palette}
    lines = plan.describe() + [""] + amounts_lines(plan, cm, names)
    if technique != "filet":
        w = None  # in a drawing every stitch stands for one colour of the picture
        if not chart.areas:
            w = 1.0 / (1.0 + (cell_spread(image, chart.rows, chart.cols) / 0.02) ** 2)
        advice = advice_lines(chart.target_lab, [p.rgb for p in chart.palette], [p.name for p in chart.palette],
                                     weights=w, own_yarns=bool(yarns), unit=UNITS[technique],
                                     other_yarns=[(y.name, y.rgb) for y in yarns or []
                                                  if y.name not in names.values()])
        lines += [""] + advice if advice else []
    report = report.replace("  (gauge defaults are starting points: measure a swatch and pass --gauge for true sizes)\n", "")
    report = report.replace("  (give yarn per stitch from a swatch, e.g. --swatch 400:1500, to get metres per colour)\n", "")
    return "\n".join(lines) + "\n\n" + report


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
            hand, corner, lean, notes, painted: int = 0) -> str:
    unit = UNITS[technique]
    w_cm, h_cm = chart.size_cm
    counts = chart.counts()
    letters = chart.letters()
    per_row_colours = max(len(set(r.tolist())) for r in letters)
    per_row_changes = int((letters[:, 1:] != letters[:, :-1]).sum(axis=1).max()) if chart.cols > 1 else 0
    lines = [
        f"Technique: {technique}",
        f"Size: {chart.cols} x {chart.rows} {unit} = {w_cm:.1f} x {h_cm:.1f} cm "
        f"at gauge {chart.gauge.stitches_per_10cm:.3g} x {chart.gauge.rows_per_10cm:.3g} {unit} and rows per 10 cm",
        "  (gauge defaults are starting points: measure a swatch and pass --gauge for true sizes)",
        f"Hand: {hand.value}" + (f", start corner: {corner.value}" if corner else "")
        + (f", lean correction: {lean:g} stitches per round" if lean else ""),
        f"Cleanup: patches under {min_patch} {unit} merged"
        + (f"; runs under {min_run} merged" if min_run > 1 else "")
        + (f"; at most {max_colors} colours per row" if max_colors else "")
        + (f"; at most {max_changes} colour changes per row" if max_changes is not None else ""),
    ]
    if painted:
        lines.append(f"Recoloured by hand: {painted} {unit if painted != 1 else SINGULAR[unit]} "
                     "(after the chart was made, so the cleanup above may no longer hold for them)")
    lines += [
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
        lines += _line_report(chart, unit, bool(max_colors or max_changes is not None or min_run > 1))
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


def _line_report(chart: Chart, unit: str, limits: bool) -> list[str]:
    """How the lines of a drawing came out, and whether the colours stay inside them."""
    if chart.line_width is None:
        return []
    picture, drawn = chart.line_width
    if not drawn:
        return [f"Lines: much thinner than one of these {unit} ({picture:.1f}); drawn one wide they would cover "
                f"the picture, so they are left out and the colours meet. More {unit} (a bigger piece or "
                "thinner yarn) brings them back"]
    out = [f"Lines: about {picture:.1f} {unit} wide in the picture, drawn {drawn} wide"]
    if chart.leaks:
        out.append(f"  colour runs across a line in {len(chart.leaks)} places"
                   + (" (because of the limits on colours, changes or runs per row)" if limits else ""))
    else:
        out.append("  no colour runs across a line")
    return out


def _lab(rgb):
    from .color import rgb8_to_oklab
    return rgb8_to_oklab(np.array(rgb))
