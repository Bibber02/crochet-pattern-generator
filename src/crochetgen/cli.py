"""Command-line entry point.

    crochetgen check pattern.txt          # verify every row adds up
    crochetgen format pattern.txt --terms UK
    crochetgen rounds 6,12,18,24,24,18,12,6 --name Ball
    crochetgen chart photo.jpg --technique c2c --width-cm 100 --colors 6 --out out/
    crochetgen ami --shape egg --width-cm 6 --height-cm 8 --out egg/
    crochetgen ami --mesh vase.stl --height-cm 12 --out vase/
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

    g = sub.add_parser("chart", help="turn a picture into a graphgan, C2C, tapestry or filet pattern")
    g.add_argument("image", type=Path)
    g.add_argument("--technique", choices=["graphgan", "c2c", "tapestry", "tapestry-round", "filet"],
                   default="graphgan")
    size = g.add_mutually_exclusive_group(required=True)
    size.add_argument("--width-cm", type=float)
    size.add_argument("--height-cm", type=float)
    size.add_argument("--stitches", type=int, help="width in stitches (C2C: tiles)")
    size.add_argument("--rows", type=int, help="height in rows (C2C: tiles)")
    g.add_argument("--gauge", help="stitches x rows per 10 cm from your swatch, e.g. 16x18 (C2C: tiles)")
    g.add_argument("--colors", type=int, default=6, help="number of colours (with --yarns: how many to pick)")
    g.add_argument("--yarns", type=Path, help="text file, one yarn per line: 'Name #rrggbb'")
    g.add_argument("--style", choices=["auto", "drawing", "photo"], default="auto",
                   help="drawing: keep every distinct colour, even lines with the colours inside; photo: shading "
                        "in clean areas of colour; auto (default): see which of the two the picture is")
    g.add_argument("--smooth-edges", action="store_true",
                   help="graphgan: rows of hdc with taller dc and shorter sc along outlines")
    g.add_argument("--min-patch", type=int, default=2, help="merge colour patches smaller than this")
    g.add_argument("--min-run", type=int, default=1, help="merge runs within a row shorter than this")
    g.add_argument("--max-colors-per-row", type=int, help="tapestry default 3 (carried strands)")
    g.add_argument("--max-changes-per-row", type=int, help="limit colour changes within a row")
    g.add_argument("--lean", type=float, default=0.0,
                   help="tapestry in the round: stitches per round the design drifts left (measured)")
    g.add_argument("--invert", action="store_true", help="filet: light parts become filled blocks")
    g.add_argument("--swatch", help="STITCHES:YARN_CM from a swatch, e.g. 400:1500, for metres per colour")
    g.add_argument("--spare", type=float, default=10.0, help="extra yarn in percent (default 10)")
    g.add_argument("--no-pdf", action="store_true", help="skip pattern.pdf and follow-along.html")
    g.add_argument("--instructions", choices=["book", "words", "map"], default="book",
                   help="how pattern.pdf looks: book (short crochet words, one line per colour), words (whole "
                        "sentences) or map (strips of coloured boxes)")
    g.add_argument("--hand", choices=["right", "left"], default="right")
    g.add_argument("--corner", choices=["bottom-right", "bottom-left"], help="C2C start corner")
    g.add_argument("--terms", choices=["US", "UK"], default="US")
    g.add_argument("--name")
    g.add_argument("--out", type=Path, default=Path("out"))
    _yarn_args(g)

    m = sub.add_parser("ami", help="amigurumi pattern from a shape, an outline or a closed 3D model")
    src = m.add_mutually_exclusive_group(required=True)
    src.add_argument("--shape", choices=["sphere", "ellipsoid", "egg", "cone", "cylinder"])
    src.add_argument("--profile", type=Path, help="file of 'radius_cm, height_cm' points, bottom centre first")
    src.add_argument("--mesh", type=Path, help="closed 3D model: STL / OBJ / PLY / GLB / OFF")
    m.add_argument("--width-cm", type=float, help="widest diameter (sphere: the diameter)")
    m.add_argument("--height-cm", type=float, help="height; for a 3D model its longest dimension")
    m.add_argument("--gauge", help="stitches x rounds per 10 cm from your swatch, e.g. 18x20")
    m.add_argument("--stitch-size", choices=["big", "medium", "small"], default="medium",
                   help="how fine the recommended stitches are when you give no gauge, yarn or hook: small "
                        "follows the model more closely but is more work")
    m.add_argument("--method", choices=["auto", "geodesic", "profile"], default="auto",
                   help="3D model: auto = write each piece row by row, geodesic = search for the closest stitch "
                        "counts instead (slower, and the result is lumpier), profile = round around one axis")
    m.add_argument("--axis", choices=["auto", "x", "y", "z"], default="auto",
                   help="profile method: axis the model is round around")
    m.add_argument("--start", default="auto",
                   help="where the magic ring goes: auto (search), bottom, top, or for a 3D model a point x,y,z "
                        "in the model's own coordinates")
    m.add_argument("--spacing", choices=["auto", "uniform", "curvature"], default="auto",
                   help="3D model: round spacing along the surface, or adapted to how sharply it bends")
    m.add_argument("--counts", choices=["auto", "even", "exact"], default="auto",
                   help="even = multiples of 6 (easy to follow), exact = closest fit, auto = even unless it costs accuracy")
    m.add_argument("--hand", choices=["right", "left"], default="right",
                   help="left-handed crochet mirrors the piece: matters for lopsided 3D models")
    m.add_argument("--iterations", type=int, default=10, help="simulate-and-refine passes (more = slower, better)")
    m.add_argument("--effort", choices=["quick", "normal", "thorough"], default="normal",
                   help="3D model: how many corrections and short rows to try. quick takes about "
                        "a minute, normal a minute or two (longer for a big toy), thorough a few minutes")
    m.add_argument("--stitches", choices=["sc", "mixed"], default="sc",
                   help="3D model: mixed lets the optimizer use taller stitches (hdc, dc) where they help")
    m.add_argument("--short-rows", action="store_true",
                   help="try pairs of short rows for bends on plain 3D meshes (experimental)")
    m.add_argument("--stuffing", choices=["light", "regular", "firm"],
                   help="enable experimental nonlinear yarn and compressible filling at this firmness")
    m.add_argument("--pieces", choices=["auto", "split", "one"], default="auto",
                   help="3D model: auto = make a model with arms, legs or ears in separate pieces with "
                        "sewing instructions when it needs it, split = always cut off parts that stick out, "
                        "one = a single piece only")
    m.add_argument("--prepare", choices=["off", "none", "some", "strong"], default="off",
                   help="3D model: rebuild it for crochet first (join loose parts, thicken parts too thin "
                        "to crochet, smooth details smaller than a stitch: none, some or strong), and find "
                        "legs, tail and ears as separate pieces from its shape")
    m.add_argument("--colors", type=int, help="3D model with colours or a texture: yarn colours to use "
                   "(default: as few as match the model, up to 6; 0 = ignore the model's colours)")
    m.add_argument("--yarns", type=Path, help="3D model with colours: file of yarns to choose from "
                   "(lines like 'Cream #f5ecd7')")
    m.add_argument("--calibration", type=Path, help="calibration.json from 'crochetgen calibrate'")
    m.add_argument("--jobs", type=int, help="processor cores to use (default: all, up to 8)")
    m.add_argument("--terms", choices=["US", "UK"], default="US")
    m.add_argument("--instructions", choices=["book", "words", "map"], default="book",
                   help="how pattern.pdf looks: book (short crochet words, one line per colour), words (whole "
                        "sentences) or map (strips of coloured boxes)")
    m.add_argument("--name")
    m.add_argument("--quiet", action="store_true", help="do not print progress")
    m.add_argument("--out", type=Path, default=Path("out"))
    _yarn_args(m)

    c = sub.add_parser("calibrate", help="fit the simulator to measured test pieces")
    c.add_argument("--make-tests", type=Path, metavar="DIR", help="write the test pieces and a measurements file")
    c.add_argument("--measurements", type=Path, help="the filled-in measurements.json")
    c.add_argument("--yarn-model", action="store_true", help="fit nonlinear model fill load and round height")
    c.add_argument("--gauge", default="18x20", help="your flat sc swatch, stitches x rows per 10 cm")
    c.add_argument("--out", type=Path, default=Path("calibration.json"))

    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        return _calibrate(a)
    if a.cmd == "chart":
        return _chart(a)
    if a.cmd == "ami":
        return _ami(a)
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


def _yarn_args(p) -> None:
    from .yarn import FIBRE, WEIGHT

    y = p.add_argument_group("yarn and hook (any of these turns on yarn advice and amounts in grams; "
                             "'auto' = recommend it)")
    y.add_argument("--yarn", choices=["auto", *WEIGHT], help="yarn thickness, e.g. dk, worsted")
    y.add_argument("--fibre", choices=["auto", *FIBRE])
    y.add_argument("--strands", default=None, help="strands held together: 1, 2, 3 or auto")
    y.add_argument("--hook", default=None, help="hook size in mm, or auto")
    y.add_argument("--ball", help="one ball from its label, GRAMS or GRAMS:METRES, e.g. 50:125")


def _yarn_setup(a):
    from .yarn import YarnSetup

    if not any((a.yarn, a.fibre, a.strands, a.hook, a.ball)):
        return None
    auto = lambda v, f: None if v in (None, "auto") else f(v)  # noqa: E731
    g, _, m = (a.ball or "100").partition(":")
    return YarnSetup(weight=auto(a.yarn, str), fibre=auto(a.fibre, str), strands=auto(a.strands, int),
                     hook_mm=auto(a.hook, float), ball_g=float(g), ball_m=float(m) if m else None)


def _chart(a) -> int:
    from .chart2d import Gauge, Yarn
    from .make2d import YarnUse, make_2d
    from .patterns2d import Corner, Hand

    try:
        yarn = None
        if a.swatch:
            n, _, cm = a.swatch.partition(":")
            yarn = YarnUse.from_swatch(int(n), float(cm), a.spare)
        res = make_2d(
            a.image, a.technique, gauge=Gauge.parse(a.gauge) if a.gauge else None,
            cols=a.stitches, rows=a.rows, width_cm=a.width_cm, height_cm=a.height_cm,
            n_colors=a.colors, yarns=Yarn.parse_list(a.yarns.read_text(encoding="utf-8")) if a.yarns else None,
            min_patch=a.min_patch, min_run=a.min_run, max_colors_per_row=a.max_colors_per_row,
            max_changes_per_row=a.max_changes_per_row, hand=Hand(a.hand),
            corner=Corner(a.corner) if a.corner else None, terms=Terms(a.terms), name=a.name,
            yarn=yarn, lean=a.lean, invert=a.invert, style=a.style, smooth_edges=a.smooth_edges,
            out_dir=a.out, pdf=not a.no_pdf, pages=a.instructions, yarn_setup=_yarn_setup(a),
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(res.report)
    print(f"Wrote pattern.txt, chart.png, chart.svg, report.txt{'' if a.no_pdf else ', pattern.pdf, follow-along.html'} to {a.out}")
    return 1 if res.problems else 0


def _calibrate(a) -> int:
    from .calibrate import fit, make_tests

    if a.make_tests:
        for p in make_tests(a.make_tests, a.gauge):
            print(f"wrote {p}")
        print("Make the pieces, fill in measurements.json, then run: crochetgen calibrate --measurements "
              f"{a.make_tests / 'measurements.json'}")
        return 0
    if not a.measurements:
        print("error: give --make-tests DIR or --measurements FILE", file=sys.stderr)
        return 2
    try:
        cal = fit(a.measurements, log=lambda m: print(m, file=sys.stderr), yarn_model=a.yarn_model)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cal.save(a.out)
    print(f"wrote {a.out}: simulated test pieces now within {cal.fitted_error * 100:.1f}% (rms) of the measured ones")
    return 0


def _ami(a) -> int:
    from .chart2d import Gauge
    from .fabric3d import FIRMNESS, YarnModel
    from .make3d import make_3d

    strain, compression, gauge = 0.05, 0.5, Gauge.parse(a.gauge) if a.gauge else None
    material = YarnModel() if a.stuffing else None
    if a.calibration:
        from .calibrate import Calibration

        cal = Calibration.load(a.calibration)
        material = cal.material()
        if a.stuffing and material is None:
            print("error: --stuffing needs a calibration made with --yarn-model or no calibration.", file=sys.stderr)
            return 2
        cal.apply()
        strain, compression = cal.target_strain, cal.compression
        gauge = gauge or cal.gauge_obj()

    if a.mesh is None and a.start not in ("auto", "top", "bottom"):
        print("error: --start x,y,z needs --mesh", file=sys.stderr)
        return 2
    log = None if a.quiet else (lambda msg: print(f"  {msg}", file=sys.stderr, flush=True))
    from .chart2d import Yarn

    try:
        setup = _yarn_setup(a)
        if setup is None and gauge is None:
            from .yarn import YarnSetup

            setup = YarnSetup()  # recommend the yarn and hook, rather than assume a stitch size
        yarns3d = Yarn.parse_list(a.yarns.read_text(encoding="utf-8")) if a.yarns else None
        res = make_3d(yarn_setup=setup, stitch_size=a.stitch_size, shape=a.shape, profile=a.profile, mesh=a.mesh, width_cm=a.width_cm, height_cm=a.height_cm,
                      gauge=gauge, terms=Terms(a.terms), name=a.name, compression=compression,
                      target_strain=FIRMNESS.get(a.stuffing, strain), material=material,
                      axis=a.axis, start=a.start, step={"auto": "auto", "even": 6, "exact": 1}[a.counts],
                      iterations=a.iterations, method=a.method, spacing=a.spacing, hand=a.hand, effort=a.effort, jobs=a.jobs, stitches=a.stitches, log=log,
                      pieces=a.pieces, colors=a.colors, yarns=yarns3d, out_dir=a.out, short_rows=a.short_rows,
                      prepare=None if a.prepare == "off" else a.prepare, style=a.instructions)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(res.pattern_text)
    print(res.report)
    files = sorted(p.name for p in Path(a.out).iterdir() if p.is_file())
    print(f"Wrote {', '.join(files)} to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
