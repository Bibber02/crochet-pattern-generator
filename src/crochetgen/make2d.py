"""One call from picture to finished 2D pattern files, plus a plain-language report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chart2d import DEFAULT_GAUGE, Chart, Gauge, Yarn, load_image, make_chart
from .checker import check, errors
from .patterns2d import Corner, Hand, c2c_rows, c2c_text, check_c2c, graphgan_pattern, graphgan_rows
from .render import render_png, render_svg
from .stitches import Terms
from .text import write

TECHNIQUES = ("graphgan", "c2c")


@dataclass
class Result2D:
    chart: Chart
    pattern_text: str
    report: str
    problems: list[str]


def make_2d(image_path: str | Path, technique: str = "graphgan", *, gauge: Gauge | None = None,
            cols: int | None = None, rows: int | None = None, width_cm: float | None = None,
            height_cm: float | None = None, n_colors: int | None = 6, yarns: list[Yarn] | None = None,
            min_patch: int = 2, min_run: int = 1, hand: Hand = Hand.RIGHT,
            corner: Corner | None = None, terms: Terms = Terms.US, name: str | None = None,
            yarn_cm_per_stitch: float | None = None, out_dir: str | Path | None = None) -> Result2D:
    if technique not in TECHNIQUES:
        raise ValueError(f"technique must be one of {TECHNIQUES}")
    gauge = gauge or DEFAULT_GAUGE[technique]
    name = name or Path(image_path).stem
    image = load_image(image_path)
    chart = make_chart(image, gauge, cols=cols, rows=rows, width_cm=width_cm, height_cm=height_cm,
                       n_colors=n_colors, yarns=yarns, min_patch=min_patch, min_run=min_run)

    if technique == "graphgan":
        pattern = graphgan_pattern(chart, hand, terms, name)
        text = write(pattern)
        problems = [str(i) for i in errors(check(pattern))]
        right_first = hand is Hand.RIGHT
        starts = ["right" if (i % 2 == 0) == right_first else "left" for i in range(chart.rows)]
        unit = "stitches"
    else:
        corner = corner or (Corner.BOTTOM_RIGHT if hand is Hand.RIGHT else Corner.BOTTOM_LEFT)
        text = c2c_text(chart, corner, terms, name)
        problems = check_c2c(c2c_rows(chart, corner), chart.cols, chart.rows)
        starts = None
        unit = "tiles"

    report = _report(chart, technique, unit, yarn_cm_per_stitch, problems, min_patch, min_run, hand, corner)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "pattern.txt").write_text(text, encoding="utf-8")
        (out / "report.txt").write_text(report, encoding="utf-8")
        render_png(chart, out / "chart.png", square=False, row_starts=starts, title=f"{name} ({technique})")
        render_svg(chart, out / "chart.svg")
    return Result2D(chart, text, report, problems)


def _report(chart: Chart, technique: str, unit: str, yarn_cm: float | None, problems: list[str],
            min_patch: int, min_run: int, hand: Hand, corner) -> str:
    w_cm, h_cm = chart.size_cm
    acc = chart.accuracy()
    counts = chart.counts()
    lines = [
        f"Technique: {technique}",
        f"Size: {chart.cols} x {chart.rows} {unit} = {w_cm:.1f} x {h_cm:.1f} cm "
        f"at gauge {chart.gauge.stitches_per_10cm:g} x {chart.gauge.rows_per_10cm:g} per 10 cm",
        f"Hand: {hand.value}" + (f", start corner: {corner.value}" if corner else ""),
        f"Cleanup: patches under {min_patch} {unit} merged; runs under {min_run} merged",
        "",
        "Colours:",
    ]
    for p in chart.palette:
        line = f"  {p.letter}  {p.name:<20} {p.hex}  {counts[p.letter]:>6} {unit}"
        if yarn_cm:
            line += f"  ~{counts[p.letter] * yarn_cm / 100:.0f} m"
        lines.append(line)
    if not yarn_cm:
        lines.append("  (add yarn per stitch from a swatch to get metres per colour)")
    lines += [
        "",
        f"Colour changes within rows: {chart.color_changes()}" if technique == "graphgan" else "",
        f"Colour accuracy (delta E vs picture, lower is better; ~2 is barely visible): "
        f"mean {acc['mean']:.1f}, 95% of cells under {acc['p95']:.1f}, worst {acc['max']:.1f}",
        "Pattern check: " + ("OK, every row adds up" if not problems else f"{len(problems)} problem(s)"),
    ]
    lines += [f"  {p}" for p in problems]
    return "\n".join(l for l in lines if l is not None) + "\n"
