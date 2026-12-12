"""Patterns for a model made of several pieces, and how to put them together.

``split_model`` (pieces3d) cuts a branching model into pieces; here each piece gets its own
pattern (parts that match get one pattern, made twice), and each join becomes a sewing
instruction that names the round and stitch on the piece it is sewn onto.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chart2d import Gauge
from .geodesic3d import GeoResult, make_geodesic
from .mesh3d import Surface, loop_length
from .pieces3d import Join, Piece, Split
from .stitches import Terms
from .text import write


@dataclass
class PieceResult:
    letter: str
    label: str
    count: int  # how many to make
    members: list[int]  # indices into the split's pieces
    geo: GeoResult
    open_after: int | None = None  # the round where the part meets what it is sewn onto


@dataclass
class Placement:
    child: str  # piece letter
    nth: int  # which copy of that piece (1, 2, ...), 0 when only one is made
    parent: str
    centre_round: int
    centre_stitch: int
    rounds: tuple[int, int]
    around_cm: float
    open_round: int | None


@dataclass
class AssemblyResult:
    pieces: list[PieceResult]
    placements: list[Placement]
    pattern_text: str
    report: str
    warnings: list[str] = field(default_factory=list)
    split: Split | None = None
    painted: object = None


def _signature(p: Piece, j: Join | None) -> np.ndarray:
    s = p.surf
    return np.array([s.area, abs(s.volume), j.child_level if j else 0.0,
                     loop_length(j.loop) if j else 0.0])


def twins(split: Split) -> list[list[int]]:
    """Groups of pieces that are the same shape (or mirror images, like a left and a right
    arm): one pattern each, made as many times as the group has members."""
    join_of = {j.child: j for j in split.joins}
    sig = [_signature(p, join_of.get(i)) for i, p in enumerate(split.pieces)]
    tol = np.array([0.12, 0.15, 0.0, 0.10])  # area, volume, (length: absolute, below), join size
    groups: list[list[int]] = []
    for i in range(len(split.pieces)):
        for g in groups:
            a, b = sig[g[0]], sig[i]
            same = (i in join_of) == (g[0] in join_of) and i in join_of
            rel = np.abs(a - b) <= tol * np.maximum(np.abs(a), 1e-9)
            if same and rel[[0, 1, 3]].all() and abs(a[2] - b[2]) <= 0.35 * max(a[2], 1e-9):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def placement(parent: GeoResult, loop: np.ndarray) -> tuple[int, int, tuple[int, int]]:
    """Where a part's cut sits on the piece it is sewn onto: the stitch nearest its centre
    (round, stitch, both from 1) and the rounds it covers."""
    pts = parent.plan.points
    c = loop.mean(axis=0)
    r = float(np.linalg.norm(loop - c, axis=1).mean())
    best = (np.inf, 0, 0)
    covered = []
    for i, P in enumerate(pts):
        d = np.linalg.norm(P - c, axis=1)
        k = int(np.argmin(d))
        if d[k] < best[0]:
            best = (float(d[k]), i, k)
        if (d < r).any():
            covered.append(i)
    _, i, k = best
    lo, hi = (min(covered), max(covered)) if covered else (i, i)
    return i + 1, k + 1, (lo + 1, hi + 1)


def make_assembly(split: Split, gauge: Gauge, *, name: str, terms: Terms = Terms.US, effort: str = "normal",
                  hand: str = "right", target_strain: float = 0.05, compression: float = 0.5,
                  jobs: int | None = None, stitches: str = "sc", log=None, step="auto", spacing="auto",
                  iterations: int = 10, paint=None, colors: int | None = None, yarns=None) -> AssemblyResult:
    say = log or (lambda *_: None)
    groups = twins(split)
    # the main piece first, then the parts from largest to smallest
    main = next(i for i, p in enumerate(split.pieces) if p.tip is None)
    groups.sort(key=lambda g: (main not in g, -split.pieces[g[0]].surf.area))
    join_of = {j.child: j for j in split.joins}
    results: list[PieceResult] = []
    letter_of: dict[int, str] = {}
    from . import live

    live.show_parts([(p.surf.V, p.surf.F) for p in split.pieces])
    for n, g in enumerate(groups):
        letter = chr(ord("A") + n)
        p = split.pieces[g[0]]
        label = p.label if len(g) == 1 else _pair_label(split, g)
        live.working_on(g, f"Piece {letter} of {len(groups)} ({label}{', made ' + str(len(g)) + ' times' if len(g) > 1 else ''})")
        say(f"piece {letter} ({label}){' x' + str(len(g)) if len(g) > 1 else ''}: {len(p.surf.V)} points")
        from .make3d import color_cost, color_seeds

        geo = make_geodesic(p.surf, gauge, name=f"{name}, piece {letter}", terms=terms, seed=p.tip,
                            step=step, spacing=spacing, iterations=iterations, effort=effort, hand=hand,
                            target_strain=target_strain, compression=compression, log=log, jobs=jobs,
                            stitches=stitches, extra_cost=color_cost(paint, colors, yarns),
                            extra_seeds=color_seeds(p.surf, paint, colors, yarns) if p.tip is None else ())
        open_after = None
        if g[0] in join_of:
            lv = join_of[g[0]].child_level
            open_after = int(np.sum(geo.levels <= lv + 0.25 * gauge.stitch_h_cm))
            if open_after >= len(geo.counts):
                open_after = None
        results.append(PieceResult(letter, label, len(g), list(g), geo, open_after))
        for i in g:
            letter_of[i] = letter
    painted = None
    if paint is not None:
        from .paint3d import paint_results

        painted = paint_results([r.geo for r in results], paint, n_colors=colors, yarns=yarns)
    by_letter = {r.letter: r for r in results}
    places = []
    seen: dict[str, int] = {}
    for j in split.joins:
        parent = by_letter[letter_of[j.parent]]
        # a twin's parent pattern is the first of its group: its stitch positions stand for all
        loop = j.loop
        if j.parent != parent.members[0]:
            continue  # sewn onto a copy of a piece: same place as on the first one
        cr, cs, rr = placement(parent.geo, loop)
        child = by_letter[letter_of[j.child]]
        seen[child.letter] = seen.get(child.letter, 0) + 1
        nth = seen[child.letter] if child.count > 1 else 0
        places.append(Placement(child.letter, nth, parent.letter, cr, cs, rr, loop_length(loop), child.open_after))
    text = _text(name, terms, results, places, painted)
    report = _report(name, gauge, results, places, split)
    if painted is not None:
        from .paint3d import color_report

        report = report.rstrip("\n") + "\n\n" + "\n".join(color_report(painted, [r.count for r in results])) + "\n"
    warnings = list(split.notes)
    for r in results:
        warnings += r.geo.warnings
    out = AssemblyResult(results, places, text, report, warnings, split)
    out.painted = painted
    return out


def _pair_label(split: Split, g: list[int]) -> str:
    labels = [split.pieces[i].label for i in g]
    kinds = {lab.split(" (")[0] for lab in labels}
    if len(kinds) == 1 and (kind := kinds.pop()) != "part":  # e.g. two legs: "front legs"
        common = [w for w in ("front", "back") if all(w in lab for lab in labels)]
        return " ".join(common + [f"{kind}s"])
    words = set()
    for lab in labels:
        words |= set(lab.removeprefix("part (").removesuffix(")").split(", "))
    common = [w for w in ("top", "bottom", "front", "back") if all(w in lab for lab in labels)]
    if not common and {"left", "right"} <= words:
        common = ["side"]
    return "part (" + ", ".join(common or ["side"]) + ")"


def _text(name: str, terms: Terms, results: list[PieceResult], places: list[Placement], painted=None) -> str:
    total = sum(r.count for r in results)
    lines = [f"Pattern: {name}", f"Terms: {terms.value}"]
    if painted is not None:
        lines.append("Colors: " + ", ".join(f"{k} = {v}" for k, v in painted.palette.header().items()))
    lines += [f"Pieces: {total} ({len(results)} different)", ""]
    for r in results:
        body = write(r.geo.pattern).split("\n")
        body = [ln for ln in body if not ln.startswith(("Pattern:", "Terms:", "Colors:"))]
        while body and not body[0].strip():
            body.pop(0)
        lines.append(f"Piece {r.letter}: {r.label}" + (f", make {r.count}" if r.count > 1 else ""))
        if r.open_after:
            lines.append(f"  (round {r.open_after} is where it meets the piece it is sewn onto; the rounds after "
                         "it close the end flat)")
        lines += body
        lines.append("")
    if places:
        lines.append("Assembly (stitch numbers count from the start of the round):")
        for pl in places:
            lines.append("  " + _sew_line(pl, results))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _sew_line(pl: Placement, results: list[PieceResult]) -> str:
    child = next(r for r in results if r.letter == pl.child)
    how = ("stuff it, then sew the closed end" if pl.open_round is None else
           f"either stop after round {pl.open_round}, stuff it and sew the open edge on, or finish the "
           "flat end and sew that")
    span = (f"round {pl.rounds[0]}" if pl.rounds[0] == pl.rounds[1] else f"rounds {pl.rounds[0]} to {pl.rounds[1]}")
    which = f" ({_ordinal(pl.nth)})" if pl.nth else ""
    return (f"Piece {pl.child}{which}: {how} onto piece {pl.parent}, centred on stitch {pl.centre_stitch} of "
            f"round {pl.centre_round}, covering {span}; the join is about {pl.around_cm:.1f} cm around.")


def _ordinal(n: int) -> str:
    return {1: "first", 2: "second", 3: "third", 4: "fourth"}.get(n, f"number {n}")


def _report(name: str, gauge: Gauge, results: list[PieceResult], places: list[Placement], split: Split) -> str:
    from .make3d import _confidence

    lines = [f"Model: {name}, made in {sum(r.count for r in results)} pieces "
             f"({len(results)} different patterns)",
             f"Gauge: {gauge.stitches_per_10cm:.3g} stitches x {gauge.rows_per_10cm:.3g} rounds per 10 cm", ""]
    for r in results:
        f = r.geo.fit
        lines += [f"Piece {r.letter} ({r.label}){', make ' + str(r.count) if r.count > 1 else ''}: "
                  f"{len(r.geo.counts)} rounds, {sum(r.geo.counts)} stitches",
                  f"  simulated vs the model piece: length {f.height_err * 100:+.1f}%, width {f.width_err * 100:+.1f}%, "
                  f"surface distance mean {f.shape_err_mean * 100:.1f}% (score {f.score:.3f})",
                  f"  confidence: {_confidence(f)}",
                  f"  search: {r.geo.sims_total} simulations"]
        lines += [f"  note: {w}" for w in r.geo.warnings]
    if places:
        lines += ["", "Assembly:"] + ["  " + _sew_line(p, results) for p in places]
    lines += ["", "assembly.png shows where each piece sits on the model (one colour per piece)."]
    if split.notes:
        lines += [""] + [f"Note: {w}" for w in split.notes]
    return "\n".join(lines) + "\n"


def write_assembly_files(out: Path, name: str, res: AssemblyResult) -> None:
    from .pdf import MARGIN, PAGE, _fit, _text_pages
    from .render3d import compare_image, pieces_image

    out.mkdir(parents=True, exist_ok=True)
    (out / "pattern.txt").write_text(res.pattern_text, encoding="utf-8")
    (out / "report.txt").write_text(res.report, encoding="utf-8")
    split = res.split
    letters = {}
    for r in res.pieces:
        for i in r.members:
            letters[i] = r
    surfaces = [(p.surf.V, p.surf.F) for p in split.pieces]
    labels = [f"{letters[i].letter}: {letters[i].label}" for i in range(len(split.pieces))]
    asm = pieces_image(surfaces, labels, title=f"{name}: pieces")
    asm.save(out / "assembly.png")
    pdir = out / "pieces"
    pdir.mkdir(exist_ok=True)
    for r in res.pieces:
        g = r.geo
        (pdir / f"{r.letter}.txt").write_text(write(g.pattern), encoding="utf-8")
        _, axes = g.target.principal_axes()
        compare_image(g.target.V, g.target.F, g.aligned, g.sim.triangles, g.vdist, axes=axes,
                      title=f"piece {r.letter}: model vs simulated").save(pdir / f"{r.letter}_compare.png")
        if res.painted is not None:
            from .make3d import _write_colors

            _write_colors(pdir / f"{r.letter}_colors.png", g, res.painted, res.pieces.index(r),
                          f"piece {r.letter}")
    page = _text_pages(name, res.report, size=15)[0]
    y = MARGIN + 50 + int(15 * 1.45) * (len(res.report.splitlines()) + 1)
    room = PAGE[1] - y - MARGIN
    if room > 200:
        page.paste(_fit(asm, PAGE[0] - 2 * MARGIN, room), (MARGIN, y))
        pages = [page]
    else:
        pages = [page, _image_page(asm)]
    pages += _text_pages(f"{name}: instructions", res.pattern_text)
    pages[0].save(out / "pattern.pdf", save_all=True, append_images=pages[1:], resolution=150)


def _image_page(im):
    from PIL import Image

    from .pdf import MARGIN, PAGE, _fit

    page = Image.new("RGB", PAGE, "white")
    page.paste(_fit(im, PAGE[0] - 2 * MARGIN, PAGE[1] - 2 * MARGIN), (MARGIN, MARGIN))
    return page
