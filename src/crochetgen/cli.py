"""Command-line entry point.

    crochetgen check pattern.txt          # verify every row adds up
    crochetgen format pattern.txt --terms UK
    crochetgen rounds 6,12,18,24,24,18,12,6 --name Ball
    crochetgen chart photo.jpg --technique c2c --width-cm 100 --colors 6 --out out/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .checker import check, errors
from .rounds import pattern_from_counts
from .stitches import Terms
from .text import ParseError, parse, write


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="crochetgen")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="check that a written pattern adds up")
    c.add_argument("file", type=Path)

    f = sub.add_parser("format", help="re-write a pattern in standard form")
    f.add_argument("file", type=Path)
    f.add_argument("--terms", choices=["US", "UK"])

    r = sub.add_parser("rounds", help="make an in-the-round pattern from stitch counts per round")
    r.add_argument("counts", help="comma-separated, e.g. 6,12,18,18,12,6")
    r.add_argument("--name", default="Untitled")
    r.add_argument("--terms", choices=["US", "UK"], default="US")
    r.add_argument("--no-stagger", action="store_true", help="keep increases in the same place every round")

    g = sub.add_parser("chart", help="turn a picture into a graphgan or C2C pattern")
    g.add_argument("image", type=Path)
    g.add_argument("--technique", choices=["graphgan", "c2c"], default="graphgan")
    size = g.add_mutually_exclusive_group(required=True)
    size.add_argument("--width-cm", type=float)
    size.add_argument("--height-cm", type=float)
    size.add_argument("--stitches", type=int, help="width in stitches (C2C: tiles)")
    size.add_argument("--rows", type=int, help="height in rows (C2C: tiles)")
    g.add_argument("--gauge", help="stitches x rows per 10 cm from your swatch, e.g. 16x18 (C2C: tiles)")
    g.add_argument("--colors", type=int, default=6, help="number of colours (with --yarns: how many to pick)")
    g.add_argument("--yarns", type=Path, help="text file, one yarn per line: 'Name #rrggbb'")
    g.add_argument("--min-patch", type=int, default=2, help="merge colour patches smaller than this")
    g.add_argument("--min-run", type=int, default=1, help="merge runs within a row shorter than this")
    g.add_argument("--hand", choices=["right", "left"], default="right")
    g.add_argument("--corner", choices=["bottom-right", "bottom-left"], help="C2C start corner")
    g.add_argument("--terms", choices=["US", "UK"], default="US")
    g.add_argument("--yarn-cm-per-stitch", type=float, help="yarn used per stitch/tile, from a swatch")
    g.add_argument("--name")
    g.add_argument("--out", type=Path, default=Path("out"))

    a = ap.parse_args(argv)
    if a.cmd == "chart":
        return _chart(a)
    try:
        if a.cmd == "rounds":
            counts = [int(x) for x in a.counts.split(",") if x.strip()]
            pattern = pattern_from_counts(counts, a.name, Terms(a.terms), stagger=not a.no_stagger)
        else:
            pattern = parse(a.file.read_text(encoding="utf-8"))
            if a.cmd == "format" and a.terms:
                pattern.terms = Terms(a.terms)
    except (ParseError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    issues = check(pattern)
    if a.cmd == "check":
        for i in issues:
            print(i)
        if not issues:
            print(f"OK: {len(pattern.rows)} rows, every stitch count adds up")
    else:
        sys.stdout.write(write(pattern))
        for i in issues:
            print(i, file=sys.stderr)
    return 1 if errors(issues) else 0


def _chart(a) -> int:
    from .chart2d import Gauge, Yarn
    from .make2d import make_2d
    from .patterns2d import Corner, Hand

    try:
        res = make_2d(
            a.image, a.technique, gauge=Gauge.parse(a.gauge) if a.gauge else None,
            cols=a.stitches, rows=a.rows, width_cm=a.width_cm, height_cm=a.height_cm,
            n_colors=a.colors, yarns=Yarn.parse_list(a.yarns.read_text(encoding="utf-8")) if a.yarns else None,
            min_patch=a.min_patch, min_run=a.min_run, hand=Hand(a.hand),
            corner=Corner(a.corner) if a.corner else None, terms=Terms(a.terms), name=a.name,
            yarn_cm_per_stitch=a.yarn_cm_per_stitch, out_dir=a.out,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(res.report)
    print(f"Wrote pattern.txt, chart.png, chart.svg and report.txt to {a.out}")
    return 1 if res.problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
