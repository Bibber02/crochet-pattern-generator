"""Patterns for a model made of several pieces, and how to put them together.

``split_model`` (pieces3d) cuts a branching model into pieces; here each piece gets its own
pattern (parts that match get one pattern, made twice), and each join becomes a sewing
instruction that names the round and stitch on the piece it is sewn onto.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .chart2d import Gauge
from .geodesic3d import GeoResult
from .grow3d import make_piece
from .mesh3d import Surface, loop_length
from .pieces3d import Join, Piece, Split, end_gap, set_length, way_out
from .stitches import Terms
from .text import write


@dataclass
class PieceResult:
    letter: str
    label: str
    count: int  # how many to make
    members: list[int]  # indices into the split's pieces
    geo: GeoResult


@dataclass
class Placement:
    child: str  # piece letter
    nth: int  # which copy of that piece (1, 2, ...), 0 when only one is made
    parent: str
    centre_round: int
    centre_stitch: int
    rounds: tuple[int, int]
    around_cm: float
    edge: int  # stitches in the open edge that is sewn on
    pins: tuple[tuple[int, int, int], ...] = ()  # edge stitch, parent round, parent stitch
    parent_nth: int = 0  # which copy of the parent, as ``nth``


@dataclass
class AssemblyResult:
    pieces: list[PieceResult]
    placements: list[Placement]
    pattern_text: str
    report: str
    warnings: list[str] = field(default_factory=list)
    split: Split | None = None
    painted: object = None
    finished: object = None  # finish3d.Finished: all the pieces sewn together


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
    kind = [p.label.replace("left", "").replace("right", "") for p in split.pieces]
    groups: list[list[int]] = []
    for i in range(len(split.pieces)):
        for g in groups:
            a, b = sig[g[0]], sig[i]
            # A foreleg and a hind leg can have the same area, volume and
            # seam circumference, yet bend in quite different places.
            if kind[i].startswith("leg ") and kind[g[0]].startswith("leg ") and kind[i] != kind[g[0]]:
                continue
            # a left and a right one of the same thing: people make those alike even if the model's differ
            slack = 2.5 if kind[i] == kind[g[0]] and kind[i] != split.pieces[i].label else 1.0
            same = (i in join_of) == (g[0] in join_of) and i in join_of
            rel = np.abs(a - b) <= slack * tol * np.maximum(np.abs(a), 1e-9)
            if same and rel[[0, 1, 3]].all() and abs(a[2] - b[2]) <= 0.35 * max(a[2], 1e-9):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def open_end(p: Piece, level: float) -> None:
    """Mark a part to be left open where it was cut off, ``level`` cm from its tip."""
    if len(p.cap) == 0:
        return
    cap = np.zeros(len(p.surf.V), dtype=bool)
    cap[p.cap] = True
    p.surf.hidden = cap[p.surf.F].all(axis=1)
    p.surf.opening = level


def cover(p: Piece, loop: np.ndarray) -> None:
    """Mark where a part is sewn onto piece ``p``, inside ``loop``."""
    c = loop.mean(axis=0)
    mid = p.surf.V[p.surf.F].mean(axis=1)
    _, k = cKDTree(loop).query(mid)
    under = np.linalg.norm(mid - c, axis=1) < 0.9 * np.linalg.norm(loop[k] - c, axis=1)
    p.surf.covered = under if p.surf.covered is None else p.surf.covered | under


def _depth(i: int, join_of: dict) -> int:
    """How many pieces are between this one and the main piece (0: the main piece itself)."""
    seen = set()
    while i in join_of and i not in seen:
        seen.add(i)
        i = join_of[i].parent
    return len(seen)


def _meet(split: Split, g: list[int], join_of: dict, results: list[PieceResult], gauge: Gauge) -> None:
    """Make a part as long as it has to be to reach the stuffed shape of what it is sewn onto, which is
    a little off the model's: otherwise a head sits as much too low as the body is too short, and
    everything on the head with it. ``g``: the parts made with this pattern."""
    shape = {r.members[0]: (r.geo.aligned, r.geo.sim.triangles) for r in results}
    gap = {}
    for i in g:
        j, p = join_of.get(i), split.pieces[i]
        if j is not None and p.surf.opening is not None and p.uncapped is not None and j.parent in shape:
            gap[i] = float(np.clip(end_gap(p, shape[j.parent]), -0.3 * j.child_level, 0.3 * j.child_level))
    if not gap:
        return
    want = float(np.mean([join_of[i].child_level + d for i, d in gap.items()]))
    for i in g:
        level = join_of[i].child_level
        by = want - level if i == g[0] else gap.get(i, 0.0)
        if abs(by) > 0.1 * gauge.stitch_h_cm:
            set_length(split.pieces[i], level, by)
        if i in gap:
            split.pieces[i].surf.onto = shape[join_of[i].parent]


def placement(rounds, positions: np.ndarray, seat: np.ndarray) -> tuple[int, int, tuple[int, int]]:
    """Where a part is sewn onto a piece (``rounds`` of stitches at ``positions``), with its edge along
    ``seat``: the stitch nearest the middle (round, stitch, both from 1) and the rounds it covers. This goes
    by where the stitches are once the piece is stuffed, which can be a round or two from where they were
    planned."""
    pts = [positions[np.asarray(row)] for row in rounds]
    c = seat.mean(axis=0)
    r = float(np.linalg.norm(seat - c, axis=1).mean())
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


def seam_pins(rounds, positions: np.ndarray, seat: np.ndarray) -> tuple[tuple[int, int, int], ...]:
    """Mark the orientation of a shaped part. Pin the first stitch and
    roughly every quarter of its rim to nearby stitches of the parent.
    Work on the sewn geometry, where a parent may itself be deformed."""
    refs = [(r, s) for r, row in enumerate(rounds, 1) for s in range(1, len(row) + 1)]
    points = positions[np.concatenate(rounds)]
    pins = []
    seen = set()
    count = min(4, len(seat))
    for k in range(count):
        i = round(k * len(seat) / count)
        j = int(np.argmin(np.linalg.norm(points - seat[i], axis=1)))
        if j not in seen:
            pins.append((i + 1, *refs[j]))
            seen.add(j)
    return tuple(pins)


def make_assembly(split: Split, gauge: Gauge, *, name: str, terms: Terms = Terms.US, effort: str = "normal",
                  hand: str = "right", target_strain: float = 0.05, compression: float = 0.5,
                  jobs: int | None = None, stitches: str = "sc", log=None, step="auto", spacing="auto",
                  iterations: int = 10, paint=None, colors: int | None = None, yarns=None,
                  model: Surface | None = None, short_rows: bool = False, method: str = "auto") -> AssemblyResult:
    """``model``: the whole model the pieces were cut from, to compare the finished toy with."""
    say = log or (lambda *_: None)
    groups = twins(split)
    # the main piece first, then the parts sewn onto it, from largest to smallest, then theirs
    join_of = {j.child: j for j in split.joins}
    groups.sort(key=lambda g: (_depth(g[0], join_of), -split.pieces[g[0]].surf.area))
    results: list[PieceResult] = []
    from . import live

    live.show_parts([(p.surf.V, p.surf.F) for p in split.pieces])
    for i, p in enumerate(split.pieces):
        if p.tip is not None and i in join_of:  # worked from the tip, left open where it is sewn on
            open_end(p, join_of[i].child_level)
    for j in split.joins:
        cover(split.pieces[j.parent], j.loop)
    placed: dict = {}  # the toy so far, for someone watching
    for n, g in enumerate(groups):
        letter = chr(ord("A") + n)
        _meet(split, g, join_of, results, gauge)
        p = split.pieces[g[0]]
        label = p.label if len(g) == 1 else _pair_label(split, g)
        live.working_on(g, f"Piece {letter} of {len(groups)} ({label}{', made ' + str(len(g)) + ' times' if len(g) > 1 else ''})")
        say(f"piece {letter} ({label}){' x' + str(len(g)) if len(g) > 1 else ''}: {len(p.surf.V)} points")
        from .make3d import color_cost, color_seeds

        geo = make_piece(p.surf, gauge, method=method, name=f"{name}, piece {letter}", terms=terms, seed=p.tip,
                         step=step, spacing=spacing, iterations=iterations, effort=effort, hand=hand,
                         target_strain=target_strain, compression=compression, log=log, jobs=jobs,
                         stitches=stitches, out_of=way_out(p), extra_cost=color_cost(paint, colors, yarns),
                         extra_seeds=color_seeds(p.surf, paint, colors, yarns) if p.tip is None else ())
        results.append(PieceResult(letter, label, len(g), list(g), geo))
        _show_so_far(split, results, placed)
    live.working_on((), "")  # every piece is made
    painted = None
    if paint is not None:
        from .paint3d import paint_results

        painted = paint_results([r.geo for r in results], paint, n_colors=colors, yarns=yarns)
    from .finish3d import put_together, sew_together

    say("putting the finished pieces together")
    finished = put_together(model, split, results, painted) if model is not None else None
    if short_rows and painted is None:
        finished = refine_assembly(split, results, model, finished, effort=effort, hand=hand,
                                   target_strain=target_strain, log=say)
    if finished is not None:
        live.show_made({p.index: (p.V, p.F, p.stitches) for p in finished.pieces})
        live.working_on((), "")
    places = placements(split, results, finished.pieces if finished is not None else sew_together(split, results))
    text = _text(name, terms, results, places, painted)
    report = _report(name, gauge, results, places, split, finished)
    if painted is not None:
        from .paint3d import color_report

        report = report.rstrip("\n") + "\n\n" + "\n".join(color_report(painted, [r.count for r in results])) + "\n"
    warnings = list(split.notes)
    for r in results:
        warnings += r.geo.warnings
    return AssemblyResult(results, places, text, report, warnings, split, painted, finished)


def _show_so_far(split, results, placed: dict) -> None:
    """Show the pieces made so far, sewn together, to someone watching. Only the newest piece is put in
    its place (the others stay), and nothing is done when nobody watches. The finished toy does not
    depend on it: it is put together from the start at the end."""
    from . import live

    if not live.showing():
        return
    from .finish3d import sew_together

    try:
        sew_together(split, results, placed=placed)
    except Exception:  # only a picture: it must never cost the pattern
        return
    live.show_made({i: (p.V, p.F, p.stitches) for i, p in placed.items()})


def refine_assembly(split, results, model, finished, *, effort, hand, target_strain, log, polish=False):
    """Try turns on one pattern at a time, keeping the other patterns fixed.
    Re-seat every copy and its children before comparing alternatives."""
    from . import live
    from .checker import check
    from .fabric3d import current_material
    from .finish3d import put_together
    from .geodesic3d import GeoTarget, finalize, _fmt
    from .shaping3d import refine_shaping
    from .shortrows3d import try_short_rows

    def cost(toy):
        return toy.mean_cm + 0.2 * toy.most_cm

    for i, piece in enumerate(results):
        if live.stopped():
            break
        surf = piece.geo.target
        stage = "checking shaping after stuffing" if polish else "short rows"
        live.working_on(piece.members, f"Piece {piece.letter} ({piece.label}), {stage}")
        live.begin(model=(surf.V, surf.F), axes=surf.principal_axes()[1])

        def choose(winner, options):
            nonlocal finished
            baseline = finished.mean_cm
            for other in options[:2] if effort == "quick" and not polish else options:
                if live.stopped():
                    break
                if polish and (not other.sim.converged or check(other.pattern)):
                    continue
                trial = results.copy()
                trial[i] = replace(piece, geo=other)
                toy = put_together(model, split, trial)
                if polish:
                    better = toy.mean_cm < finished.mean_cm and toy.most_cm <= finished.most_cm
                else:
                    better = toy.mean_cm < baseline and cost(toy) < cost(finished)
                if better:
                    winner, finished = other, toy
            return winner

        if polish:
            g = piece.geo
            target = GeoTarget(surf, g.seed, g.gauge, hand, g.rounds)
            budget = 64 if effort == "normal" else 120
            live.expect(budget)
            best, used = refine_shaping(target, g, budget=budget, target_strain=target_strain)
            if best is not g:
                best = choose(g, [best])
            if best is not g:
                best.gauge, best.tried = g.gauge, g.tried.copy()
                best.history = g.history + [(len(best.counts), best.fit)]
                piece.geo = finalize(best, target, _fmt)
            piece.geo.sims_total = g.sims_total + used
        piece.geo = try_short_rows(piece.geo, effort="quick" if polish else effort,
                                   target_strain=target_strain, hand=hand,
                                   log=log, choose=choose if model is not None else None)
    if (not polish and current_material() is not None and model is not None
            and effort != "quick" and not live.stopped()):
        # A partial round changes both local stretch and the pressure on
        # the rest of the shell. Revisit placement after the first assembly.
        log("checking the assembled shape under stuffing pressure")
        return refine_assembly(split, results, model, finished, effort=effort, hand=hand,
                               target_strain=target_strain, log=log, polish=True)
    return finished


def placements(split: Split, results: list[PieceResult], pieces) -> list[Placement]:
    """Translate the simulated seats into round and stitch references, one for every part that is sewn on.
    Copies of a piece are numbered in the order they are sewn on."""
    sewn = {q.index: q for q in pieces}
    by_index = {i: r for r in results for i in r.members}
    places = []
    nth: dict[int, int] = {}
    for j in split.joins:
        group = by_index[j.child].members
        nth[j.child] = 1 + sum(i in nth for i in group) if len(group) > 1 else 0
    for j in split.joins:
        parent, up = by_index[j.parent], sewn[j.parent]
        # the pattern was made for the first of a group; a copy has the same stitches in its own place
        at = parent.geo.aligned if j.parent == parent.members[0] else up.V - up.moved
        seat = sewn[j.child].seat
        seat = j.loop if seat is None else seat - up.moved
        cr, cs, rr = placement(parent.geo.sim.rounds, at, seat)
        child = by_index[j.child]
        pins = ()
        if child.geo.sim.top is None and sewn[j.child].seat is not None:
            pins = seam_pins(parent.geo.sim.rounds, up.V, sewn[j.child].seat)
            # The centre-and-radius estimate can miss the ends of an
            # oblique seam. Include the actual pinned stitches in its span.
            span = [*rr, cr, *(r for _, r, _ in pins)]
            rr = min(span), max(span)
        places.append(Placement(child.letter, nth[j.child], parent.letter, cr, cs, rr, loop_length(seat),
                                child.geo.counts[-1], pins, nth.get(j.parent, 0)))
    return places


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
    explain = True
    for r in results:
        body = write(r.geo.pattern, explain_turns=explain).split("\n")
        if any(row.short for row in r.geo.pattern.rows):
            explain = False
        body = [ln for ln in body if not ln.startswith(("Pattern:", "Terms:", "Colors:"))]
        while body and not body[0].strip():
            body.pop(0)
        lines.append(f"Piece {r.letter}: {r.label}" + (f", make {r.count}" if r.count > 1 else ""))
        lines += body
        lines.append("")
    if places:
        lines.append("Assembly (stitch numbers count from the start of the round):")
        if any(pl.pins for pl in places):
            lines += ["Keep the first stitch of each round marked. Count in the direction you crocheted.",
                      "Pin the numbered edge stitches to the indicated round and stitch on the other piece.",
                      "Check the angle against the preview, then sew evenly between pins.", ""]
        for pl in places:
            lines.append("  " + _sew_line(pl))
            if pl.pins:
                pairs = [f"{s} to R{r} st {k}" for s, r, k in pl.pins]
                lines.append(f"    Pin {pl.child} to {pl.parent} at " + ", ".join(pairs) + ".")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _sew_line(pl: Placement) -> str:
    span = (f"round {pl.rounds[0]}" if pl.rounds[0] == pl.rounds[1] else f"rounds {pl.rounds[0]} to {pl.rounds[1]}")
    which, onto = (f" ({_ordinal(n)})" if n else "" for n in (pl.nth, pl.parent_nth))
    return (f"Piece {pl.child}{which}: stuff it, then sew its open edge ({pl.edge} stitches) onto piece "
            f"{pl.parent}{onto}, centred on stitch {pl.centre_stitch} of round {pl.centre_round}, covering {span}; "
            f"the join is about {pl.around_cm:.1f} cm around.")


def _ordinal(n: int) -> str:
    return {1: "first", 2: "second", 3: "third", 4: "fourth"}.get(n, f"number {n}")


def _report(name: str, gauge: Gauge, results: list[PieceResult], places: list[Placement], split: Split,
            finished=None) -> str:
    from .make3d import _confidence, _material_report, _stretch_report

    lines = [f"Model: {name}, made in {sum(r.count for r in results)} pieces "
             f"({len(results)} different patterns)",
             f"Gauge: {gauge.stitches_per_10cm:.3g} stitches x {gauge.rows_per_10cm:.3g} rounds per 10 cm", ""]
    lines += _material_report(results[0].geo.sim)
    if finished is not None:
        lines += [finished.describe(), ""]
    for r in results:
        f = r.geo.fit
        lines += [f"Piece {r.letter} ({r.label}){', make ' + str(r.count) if r.count > 1 else ''}: "
                  f"{len(r.geo.counts)} rounds, {len(r.geo.sim.graph.stitches)} stitches",
                  f"  simulated vs the model piece: length {f.height_err * 100:+.1f}%, width {f.width_err * 100:+.1f}%, "
                  f"surface distance mean {f.shape_err_mean * 100:.1f}% (score {f.score:.3f})",
                  f"  confidence: {_confidence(f)}",
                  _stretch_report(r.geo.sim),
                  f"  search: {r.geo.sims_total} simulations"]
        if r.geo.plan.turns:
            lines.append(f"  includes {len(r.geo.plan.turns)} short-row pair(s) in the stitch total")
        lines += [f"  note: {w}" for w in r.geo.warnings]
    if places:
        lines += ["", "Assembly:"] + ["  " + _sew_line(p) for p in places]
    if finished is not None:
        lines += ["", "finished.png shows the finished toy next to the model."]
    lines += ["", "assembly.png shows where each piece sits on the model (one colour per piece)."]
    if split.notes:
        lines += [""] + [f"Note: {w}" for w in split.notes]
    return "\n".join(lines) + "\n"


def write_assembly_files(out: Path, name: str, res: AssemblyResult) -> None:
    from .pdf import _text_pages
    from .render3d import compare_image, finished_image, pieces_image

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
    # A model with several patterns may have more than a page of notes.
    pages = _text_pages(name, res.report, size=15) + [_image_page(asm)]
    if res.finished is not None:
        toy = finished_image(res.finished, title=f"{name}: the model and the finished toy")
        toy.save(out / "finished.png")
        pages.insert(0, _image_page(toy))
    pages += _text_pages(f"{name}: instructions", res.pattern_text)
    pages[0].save(out / "pattern.pdf", save_all=True, append_images=pages[1:], resolution=150)


def _image_page(im):
    from PIL import Image

    from .pdf import MARGIN, PAGE, _fit

    page = Image.new("RGB", PAGE, "white")
    page.paste(_fit(im, PAGE[0] - 2 * MARGIN, PAGE[1] - 2 * MARGIN), (MARGIN, MARGIN))
    return page
