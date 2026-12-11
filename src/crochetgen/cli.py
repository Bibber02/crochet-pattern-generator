"""Command-line entry point.

    crochetgen check pattern.txt          # verify every row adds up
    crochetgen format pattern.txt --terms UK
    crochetgen rounds 6,12,18,24,24,18,12,6 --name Ball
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

    a = ap.parse_args(argv)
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


if __name__ == "__main__":
    raise SystemExit(main())
