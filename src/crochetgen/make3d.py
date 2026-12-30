"""One call from a round 3D shape to finished amigurumi files and a report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .amigurumi import AmiResult, make_amigurumi
from .chart2d import Gauge
from .fabric3d import YarnModel, use_material
from .profile3d import Profile, builtin, profile_from_mesh, read_profile
from .geodesic3d import surface_fit
from .mesh3d import Surface, load_surface, nearest_vertex
from .parallel import pool
from .render3d import compare_image, preview_image, profile_image
from .stitches import Terms
from .text import write

DEFAULT_AMI_GAUGE = Gauge(18, 20)  # tight sc for amigurumi; a starting point, measure your own


@dataclass
class Result3D:
    ami: AmiResult
    pattern_text: str
    report: str
    warnings: list[str]
    painted: object = None  # paint3d.Painted when the model's colours were used
    finished: object = None  # finish3d.Finished, for a model file: the toy to look at from all sides
    guide: object = None  # guide.Guide: the pattern to print or follow (with files only)


def load_shape(*, shape: str | None = None, profile: str | Path | None = None, mesh: str | Path | None = None,
               width_cm: float | None = None, height_cm: float | None = None, axis: str = "auto",
               start: str = "bottom") -> tuple[Profile, list[str], str]:
    warnings: list[str] = []
    if sum(x is not None for x in (shape, profile, mesh)) != 1:
        raise ValueError("give exactly one of a shape, a profile file or a mesh file")
    if shape:
        prof, name = builtin(shape, width=width_cm, height=height_cm), shape
    else:
        if profile:
            prof, name = read_profile(profile), Path(profile).stem
        else:
            mp = profile_from_mesh(mesh, axis=axis)
            prof, name = mp.profile, Path(mesh).stem
            warnings += mp.warnings
        if height_cm:
            prof = prof.scaled(height_cm / prof.height)
        elif width_cm:
            prof = prof.scaled(width_cm / (2 * prof.max_radius))
        elif mesh:
            warnings.append("no size given: mesh units were taken as cm")
    if start == "top":
        prof = prof.reversed()
    if not prof.closed and prof.r[0] > 1e-6:
        raise ValueError("the outline must start on the axis, where the magic ring goes")
    return prof, warnings, name


def sharp_rounds(result: AmiResult, angle_deg: float = 50.0) -> list[int]:
    """Rounds where the outline turns sharply (e.g. the edge of a flat base)."""
    r, z = result.sim.profile()
    pr = result.target
    out = []
    n = len(result.counts)
    s_t = pr.s / pr.length
    tang = np.arctan2(np.gradient(pr.z), np.gradient(pr.r))
    for i in range(1, n - 1):
        u = (i + 1) / (n + 1)
        lo, hi = np.searchsorted(s_t, [u - 0.6 / n, u + 0.6 / n])
        lo, hi = max(lo, 0), min(hi, len(tang) - 1)
        if hi > lo:
            turn = np.degrees(np.abs(np.angle(np.exp(1j * (tang[hi] - tang[lo])))))
            if turn > angle_deg:
                out.append(i + 1)
    # keep one round per corner
    return [x for k, x in enumerate(out) if k == 0 or x - out[k - 1] > 1]


def gauge_for(yarn_setup, gauge: Gauge | None, *, stitch_size: str = "medium", **shape) -> tuple[Gauge, list[str]]:
    """The stitch size ``make_3d`` will use for these settings (``shape``: the same ``mesh`` or
    ``shape`` and sizes as for ``make_3d``), and what to tell the person about it."""
    if yarn_setup is None:
        return gauge or DEFAULT_AMI_GAUGE, []
    detail = shape_detail(**shape)
    plan = _plan(yarn_setup, gauge, detail, stitch_size)
    g = plan.gauge
    said = [f"Stitches about {10 * g.stitch_w_cm:.1f} mm wide" + (", from your swatch" if plan.measured else
            f": {plan.weight.name}{'' if 'thread' in plan.weight.name else ' yarn'}"
            + (f" ({plan.strands} strands)" if plan.strands > 1 else "")
            + f" with a {plan.hook_mm:g} mm hook")]
    if detail is not None:
        about = 2 - int(np.floor(np.log10(max(detail.area_cm2 / g.stitch_w_cm / g.stitch_h_cm, 1))))
        said[0] += f", roughly {round(detail.area_cm2 / g.stitch_w_cm / g.stitch_h_cm, about - 1):.0f} stitches in all"
    hint = size_hint(detail, g, stitch_size if "weight" in plan.recommended else None)
    return g, said + ([hint] if hint else [])


def make_3d(*, shape: str | None = None, profile: str | Path | None = None, mesh: str | Path | None = None,
            width_cm: float | None = None, height_cm: float | None = None, gauge: Gauge | None = None,
            terms: Terms = Terms.US, name: str | None = None, axis: str = "auto", start: str = "auto",
            step: str | int = "auto", iterations: int = 10, target_strain: float = 0.05,
            compression: float = 0.5, method: str = "auto", spacing: str = "auto", hand: str = "right", effort: str = "normal", log=None,
            jobs: int | None = None, stitches: str = "sc", pieces: str = "auto",
            colors: int | None = None, yarns=None, yarn_setup=None, out_dir: str | Path | None = None,
            prepare=None, stitch_size: str = "medium", short_rows: bool = False,
            material: YarnModel | None = None, style: str = "book") -> Result3D:
    """``method`` (meshes only): ``auto`` writes each piece row by row (``grow3d``), ``geodesic`` changes
    whole patterns here and there and keeps what lands closest to the model (``geodesic3d``: slower, and
    lumpier), ``profile`` treats the model as round around one axis.

    With ``material=YarnModel()``, use nonlinear stitch mechanics and compressible
    stuffing. Then ``target_strain`` controls nominal firmness, with 0.05 regular.

    With ``short_rows=True``, try paired turns in plain mesh patterns. Models
    with colour data need ``colors=0`` to use this option.

    ``pieces`` (meshes only): ``auto`` makes a model that branches (arms, legs, ears) in separate
    pieces with sewing instructions, ``split`` always cuts off parts that stick out and branch,
    ``one`` refuses a branching model. A model made in pieces returns an ``AssemblyResult``.

    ``colors`` (meshes with colours or a texture): how many yarn colours to use (None: as few as
    match the model, up to 6; 0: ignore the model's colours); ``yarns``: a list of ``Yarn`` to
    choose from.

    ``yarn_setup`` (a ``yarn.YarnSetup``): the crocheter's yarn, strands and hook, anything left as
    None recommended. The stitch size then comes from it (``gauge``, if given, counts as a measured
    swatch), and the report says what yarn and hook to use and how much yarn to buy.
    ``stitch_size``: how fine the recommended stitches are, a key of ``STITCH_SIZES``.

    ``prepare`` (meshes only): rebuild the model for crochet first (``prepare3d``): ``"none"``,
    ``"some"`` or ``"strong"`` smoothing, or a ``prepare3d.Prepared`` already made (and
    approved) with the same size and gauge. None reads the model as it is.

    ``style``: how ``pattern.pdf`` is written, a key of ``guide.STYLES``."""
    plan = None
    if yarn_setup is not None:
        detail = shape_detail(shape=shape, profile=profile, mesh=mesh, width_cm=width_cm, height_cm=height_cm)
        plan = _plan(yarn_setup, gauge, detail, stitch_size)
        gauge = plan.gauge
        hint = size_hint(detail, gauge, stitch_size if "weight" in plan.recommended else None)
        if hint:
            plan.notes.append("Tip: " + hint)
    gauge = gauge or DEFAULT_AMI_GAUGE
    if mesh is not None and method != "profile":
        with use_material(material), pool(jobs):  # the same helper processes for every piece
            return _make_mesh(Path(mesh), width_cm=width_cm, height_cm=height_cm, gauge=gauge, terms=terms, plan=plan,
                              name=name, axis=axis, start=start, step=step, iterations=iterations,
                              target_strain=target_strain, compression=compression, method=method,
                              spacing=spacing, hand=hand, log=log, effort=effort, jobs=jobs, stitches=stitches,
                              pieces=pieces, colors=colors, yarns=yarns, out_dir=out_dir, prepare=prepare,
                              short_rows=short_rows, style=style)
    from . import live

    live.begin(piece=name or shape or "")
    live.expect(2 * iterations if step == "auto" else iterations)
    with use_material(material):
        ami, warnings, name, chosen = _make_round(
            shape=shape, profile=profile, mesh=mesh, width_cm=width_cm, height_cm=height_cm,
            gauge=gauge, terms=terms, name=name, axis=axis, start="bottom" if start == "auto" else start,
            step=step, iterations=iterations, target_strain=target_strain, compression=compression)
    text = write(ami.pattern)
    sharp = sharp_rounds(ami)
    report = _report(ami, gauge, chosen, sharp, warnings)
    report = with_yarn(report, plan, {"A": sum(ami.counts)})
    res = Result3D(ami, text, report, warnings)
    if out_dir is not None:
        _write_files(Path(out_dir), ami, name, text, report)
        res.guide = _guide(Path(out_dir), name, ami.pattern, ami.sim, _upright(ami), None, plan, report, style)
    return res


def _make_round(*, shape, profile, mesh, width_cm, height_cm, gauge, terms, name, axis, start, step, iterations,
                target_strain, compression=0.5):
    prof, warnings, auto_name = load_shape(shape=shape, profile=profile, mesh=mesh, width_cm=width_cm,
                                           height_cm=height_cm, axis=axis, start=start)
    name = name or auto_name
    kw = dict(name=name, terms=terms, iterations=iterations, target_strain=target_strain, compression=compression)
    if step == "auto":
        # Easy-to-follow counts (multiples of 6) unless they cost visible accuracy.
        even = make_amigurumi(prof, gauge, step=6, **kw)
        exact = make_amigurumi(prof, gauge, step=1, **kw)
        ami = even if even.fit.score <= exact.fit.score + 0.02 else exact
        chosen = "multiples of 6" if ami is even else "exact counts (multiples of 6 cost too much accuracy here)"
    else:
        ami = make_amigurumi(prof, gauge, step=int(step), **kw)
        chosen = "multiples of 6" if int(step) == 6 else f"step {step}"
    return ami, warnings, name, chosen


def _seed_from(start: str, surf: Surface, transform) -> int | None:
    if start in ("auto", "", None):
        return None
    if start in ("top", "bottom"):
        z = surf.V[:, 2]
        return int(np.argmax(z) if start == "top" else np.argmin(z))
    try:
        p = np.array([float(v) for v in start.split(",")])
        assert p.shape == (3,)
    except (ValueError, AssertionError):
        raise ValueError("--start must be auto, top, bottom or a point on the model as x,y,z") from None
    if len(transform) > 2:  # prepared: its own axes
        return nearest_vertex(surf, transform[2].from_file(p))
    centre, scale = transform[:2]
    return nearest_vertex(surf, (p - centre) * scale)


def _to_file(transform):
    if len(transform) > 2:
        return transform[2].to_file
    return lambda p: p / transform[1] + transform[0]


def _make_mesh(path: Path, *, width_cm, height_cm, gauge, terms, name, axis, start, step, iterations,
               target_strain, compression, method, spacing, hand, log, effort, jobs, out_dir,
               stitches="sc", pieces="auto", colors=None, yarns=None, plan=None, prepare=None, short_rows=False,
               style="book"):
    from .pieces3d import needs_split
    from .prepare3d import Prepared, find_pieces
    from .prepare3d import prepare as prepare_model

    name = name or path.stem
    split = None
    if prepare is not None:
        # rebuilt for crochet first (prepare3d): loose parts joined, thin parts thickened, small
        # details smoothed, and the pieces found from its shape
        P = prepare if isinstance(prepare, Prepared) else prepare_model(
            path, gauge, height_cm=height_cm, width_cm=width_cm, smooth=prepare, log=log)
        if P.split is None and pieces != "one":
            find_pieces(P, gauge, log=log)
        surf = P.surf
        transform = (P.transform[0], P.transform[1], P)
        if pieces != "one" and start in ("auto", "", None):
            split = P.split
    else:
        surf, transform = load_surface(path, height_cm=height_cm, width_cm=width_cm,
                                       detail_cm=min(0.25, gauge.stitch_h_cm / 2))
    paint = surf.paint if colors != 0 else None
    if short_rows and paint is not None:
        raise ValueError("For short rows, choose one colour (ignore the model's colours) or set --colors 0.")
    seed = _seed_from(start, surf, transform)
    if pieces != "one" and seed is None:
        from .pieces3d import split_model
        from .prepare3d import whole_body

        if split is None and (pieces == "split" or needs_split(surf, gauge)):
            say = log or (lambda *_: None)
            say("the model branches: cutting it into pieces")
            try:  # the parts are found in the model drawn as small cubes, unsmoothed
                P = prepare_model(path, gauge, height_cm=height_cm, width_cm=width_cm, smooth="none", log=log)
                split = find_pieces(P, gauge, log=log)
                surf, transform, paint = P.surf, (*P.transform, P), P.surf.paint if colors != 0 else None
            except ValueError:  # it cannot be drawn that way (or has a hole through it): cut the surface itself
                split = split_model(surf, gauge, log=log)
                whole_body(split, None, gauge, log=log)
        if split is not None:
            if len(split.pieces) > 1:
                from .assembly3d import make_assembly, write_assembly_files

                res = make_assembly(split, gauge, name=name, terms=terms, effort=effort, hand=hand,
                                    target_strain=target_strain, compression=compression, jobs=jobs,
                                    stitches=stitches, log=log, step=step, spacing=spacing,
                                    iterations=iterations, paint=paint, colors=colors, yarns=yarns,
                                    model=surf, short_rows=short_rows, method=method)
                res.warnings = list(surf.warnings) + res.warnings
                res.yarn_plan = plan
                res.report = with_yarn(res.report, plan, _stitches_by_colour(
                    [r.geo.pattern for r in res.pieces], [r.count for r in res.pieces], res.painted), res.painted, yarns)
                if out_dir is not None:
                    write_assembly_files(Path(out_dir), name, res, terms, style)
                return res
    from .grow3d import make_piece

    if pieces == "one" and seed is None and needs_split(surf, gauge):
        method = "geodesic"  # which finds that the rounds split from every start, and says what to do about it
    geo = make_piece(surf, gauge, method=method, name=name, terms=terms, seed=seed, step=step, spacing=spacing,
                     iterations=iterations, effort=effort, hand=hand, target_strain=target_strain,
                     compression=compression, log=log, jobs=jobs, stitches=stitches,
                     coords=_to_file(transform),
                     extra_cost=color_cost(paint, colors, yarns), extra_seeds=color_seeds(surf, paint, colors, yarns))
    if short_rows:
        from .shortrows3d import try_short_rows

        geo = try_short_rows(geo, effort=effort, target_strain=target_strain, hand=hand, log=log,
                             coords=_to_file(transform))
    chosen_method = ("written row by row" if geo.method == "rows"
                     else "rounds along distance lines from the start point")
    round_note = None
    profile_sims = 0
    from . import live

    if method == "geodesic" and start in ("auto", "top", "bottom") and not live.stopped():
        # a model that is round around one axis can also be made the milestone 4 way: try it too
        try:
            mp = profile_from_mesh(path, axis=axis)
            if not any("not very round" in w for w in mp.warnings):
                # same scale as the surface: the file's units times the scale applied to them
                (log or (lambda *_: None))("checking a second way of planning the rounds")
                with live.quiet():
                    ami, _, _, chosen = _make_round(shape=None, profile=None, mesh=path, gauge=gauge, terms=terms,
                                                    name=name, axis=axis, start="bottom", step=step,
                                                    iterations=iterations, target_strain=target_strain,
                                                    compression=compression,
                                                    width_cm=None, height_cm=mp.profile.height * transform[1])
                fit, X, vd = surface_fit(surf, ami.sim)
                profile_sims = 2 * iterations if step == "auto" else iterations
                geo.tried.append(f"round-shape method (one axis): score {fit.score:.3f}")
                if fit.score < geo.fit.score:
                    round_note = (ami, fit, X, vd, chosen)
        except ValueError:
            pass
    if round_note is not None:
        ami, fit, X, vd, chosen = round_note
        text = write(ami.pattern)
        report = _report_mesh(name, surf, gauge, ami.counts, ami.sim, fit, geo.sims_total + profile_sims,
                              f"the model is round around one axis: rounds planned from its outline; {chosen}",
                              geo.tried, list(surf.warnings), hand)
        report = with_yarn(report, plan, {"A": sum(ami.counts)})
        res = Result3D(ami, text, report, list(surf.warnings))
        if out_dir is not None:
            _write_mesh_files(Path(out_dir), name, surf, ami.pattern, ami.sim, X, vd, text, report)
            res.guide = _guide(Path(out_dir), name, ami.pattern, ami.sim, surf.V, None, plan, report, style)
        return res
    painted = None
    if paint is not None:
        from .paint3d import paint_results

        painted = paint_results([geo], paint, n_colors=colors, yarns=yarns)
    text = write(geo.pattern)
    chosen = (f"{chosen_method}; {geo.spacing} row spacing; "
              + ("multiples of 6" if geo.step == 6 else "exact counts"))
    report = _report_mesh(name, surf, gauge, geo.counts, geo.sim, geo.fit, geo.sims_total + profile_sims,
                          chosen, geo.tried,
                          geo.warnings, hand)
    if painted is not None:
        from .paint3d import color_report

        report = report.rstrip("\n") + "\n\n" + "\n".join(color_report(painted)) + "\n"
    report = with_yarn(report, plan, _stitches_by_colour([geo.pattern], [1], painted), painted, yarns)
    res = Result3D(geo, text, report, geo.warnings)
    res.painted = painted
    from .finish3d import finish_one

    res.finished = finish_one(surf, geo, [painted.palette.rgb[lab] for lab in painted.labels[0]]
                              if painted is not None else None, name)
    if out_dir is not None:
        _write_mesh_files(Path(out_dir), name, surf, geo.pattern, geo.sim, geo.aligned, geo.vdist, text, report)
        res.guide = _guide(Path(out_dir), name, geo.pattern, geo.sim, surf.V, painted, plan, report, style)
        from .render3d import finished_image

        toy = finished_image(res.finished, title=f"{name}: the model and the finished toy")
        toy.save(Path(out_dir) / "finished.png")
        if painted is not None:
            _write_colors(Path(out_dir) / "colors.png", geo, painted, 0, name)
    return res


@dataclass(frozen=True)
class StitchSize:
    """One choice of how fine the stitches are. Finer follows the shape better but is more work."""

    scale: float  # stitch width: this many mm times the square root of the toy's longest side in cm
    around: int  # stitches to aim for around the thinnest part (a leg, a tail)
    most: int  # about the most stitches for the whole toy
    finest: str  # thinnest yarn to recommend


STITCH_SIZES = {
    "big": StitchSize(1.7, 7, 1200, "sport"),
    "medium": StitchSize(1.25, 10, 3000, "fingering"),
    "small": StitchSize(0.95, 14, 5000, "lace"),
}
FEWEST_AROUND = 8  # a part with fewer stitches around looks angular and can't taper smoothly


def shape_detail(*, mesh=None, shape=None, profile=None, width_cm=None, height_cm=None):
    """How big the shape is and how thin its parts are (``prepare3d.Detail``), or None."""
    from .prepare3d import Detail, model_detail

    if mesh is not None:
        return model_detail(mesh, height_cm=height_cm, width_cm=width_cm)
    if not (height_cm or width_cm):
        return None
    prof, _, _ = load_shape(shape=shape, profile=profile, width_cm=width_cm, height_cm=height_cm)
    ds = np.hypot(np.diff(prof.r), np.diff(prof.z))
    return Detail(max(prof.height, 2 * prof.max_radius), float(np.pi * np.sum((prof.r[1:] + prof.r[:-1]) * ds)))


def ami_thickness(detail, size: str = "medium") -> tuple[float | None, str | None]:
    """The yarn thickness (mm) that suits this toy, and why, in words.

    The stitches must be small enough for the whole shape (a stitch grows with the square root of
    the toy, so a bigger toy gets bigger stitches but also more of them) and for its thinnest part:
    a leg with five stitches around is a square tube, whatever the pattern. Against that stand
    the thinnest yarn people like to work with and the number of stitches in the whole toy."""
    from .yarn import PURPOSES, SC_ROW_RATIO, WEIGHT, sc_width_mm

    if detail is None:
        return None, None
    choice = STITCH_SIZES[size]
    per_mm = sc_width_mm(PURPOSES["amigurumi"].ratio, 1.0)  # stitch width for yarn 1 mm thick
    whole = choice.scale * detail.longest_cm ** 0.5
    part = np.pi * 10 * detail.thin_cm / choice.around if detail.thin_cm else np.inf
    least = max(10 * float(np.sqrt(detail.area_cm2 / (SC_ROW_RATIO * choice.most))),
                per_mm * WEIGHT[choice.finest].thickness_mm)
    w = max(min(whole, part), least)
    if part < whole and part >= least:
        why = (f"the thinnest part is about {detail.thin_cm:.1f} cm thick, and this gives it about "
               f"{choice.around} stitches around, enough to look round")
    elif min(whole, part) < least:
        why = "smaller stitches would follow the shape more closely, but make it much more work"
    else:
        rows = detail.longest_cm * 10 / (SC_ROW_RATIO * w)
        why = (f"for a piece {detail.longest_cm:.3g} cm long it gives about {rows:.0f} rows from end to end, "
               "enough to follow the shape")
    return w / per_mm, why


def size_hint(detail, gauge: Gauge, stitch_size: str | None = "medium") -> str | None:
    """Advice when the thinnest part gets too few stitches to look like the model.
    ``stitch_size``: the choice it was recommended for, None when the yarn was given."""
    if detail is None or not detail.thin_cm:
        return None
    around = np.pi * detail.thin_cm / gauge.stitch_w_cm
    if around >= FEWEST_AROUND - 0.5:
        return None
    better = int(np.ceil(detail.longest_cm * FEWEST_AROUND / around))
    other = (", or use thinner yarn and a smaller hook," if stitch_size is None
             else "" if stitch_size == "small" else ", or choose a smaller stitch size,")
    return (f"the thinnest part is only about {max(around, 1):.0f} stitches around at this size, so it will be "
            f"simpler and fuller than in the model. Make the toy about {better} cm long{other} for a closer match.")


def _plan(setup, gauge, detail, stitch_size="medium"):
    from dataclasses import replace

    from .yarn import plan_yarn

    if stitch_size not in STITCH_SIZES:
        raise ValueError(f"unknown stitch size {stitch_size!r}: use one of {', '.join(STITCH_SIZES)}")
    if gauge is not None and setup.swatch is None:
        setup = replace(setup, swatch=gauge)
    ideal, why = (None, None)
    if setup.swatch is None and (setup.weight is None or setup.strands is None):
        ideal, why = ami_thickness(detail, stitch_size)
    return plan_yarn(setup, "amigurumi", ideal, why)


def _stitches_by_colour(patterns, made: list[int], painted=None) -> dict[str, int]:
    """Stitches per yarn letter over all pieces (``made``: how many of each piece)."""
    if painted is None:
        return {"A": int(sum(m * sum(r.worked() for r in p.rows) for p, m in zip(patterns, made)))}
    out = {L: 0 for L in painted.palette.letters}
    for labels, m in zip(painted.labels, made):
        flat = np.concatenate(labels)
        for j, L in enumerate(painted.palette.letters):
            out[L] += m * int((flat == j).sum())
    return out


GAUGE_HINT = "(a starting point: measure a swatch in your yarn and pass --gauge)"


def with_yarn(report: str, plan, stitches: dict[str, int], painted=None, yarns=None) -> str:
    """The report with the yarn and hook first, then how much yarn to buy and colour advice."""
    if plan is None:
        return report
    from .color import to_hex
    from .yarn import amounts_lines

    if painted is None:
        names = {"A": "main colour"}
    else:
        names = {L: (n or to_hex(c)) for L, n, c in zip(painted.palette.letters, painted.palette.names,
                                                       painted.palette.rgb)}
    cm = {L: n * plan.cm_per_unit("sc") for L, n in stitches.items()}
    lines = plan.describe() + [""] + amounts_lines(plan, cm, names)
    lines.append("  (includes the stitches only: add a little for the magic ring, tails and sewing)")
    if painted is not None and yarns:
        from .color import rgb8_to_oklab
        from .palette import advice_lines

        lab = rgb8_to_oklab(np.vstack([np.vstack(r) for r in painted.rgb]).astype(float))
        lines += [""] + advice_lines(lab, list(painted.palette.rgb), list(names.values()), own_yarns=True,
                                     other_yarns=[(y.name, y.rgb) for y in yarns if y.name not in names.values()])
    report = report.replace(" " + GAUGE_HINT, " (from your yarn and hook)")
    return "\n".join(lines) + "\n\n" + report


COLOR_CHANGE_COST = 0.008  # score added per colour change per round (about 1% shape error per change)


def color_cost(paint, colors=None, yarns=None):
    """Ranking extra for a coloured model: prefer start points whose rounds each stay one colour."""
    if paint is None:
        return None
    from .paint3d import color_changes, model_palette

    pal = model_palette(paint, colors, yarns)
    if len(pal.letters) < 2:
        return None
    return lambda plan: COLOR_CHANGE_COST * color_changes(plan.points, paint, pal)


def color_seeds(surf, paint, colors=None, yarns=None) -> list[int]:
    """Start points in the middle of each colour region (for rounds that follow its edge)."""
    if paint is None:
        return []
    from .paint3d import model_palette, region_centres

    pal = model_palette(paint, colors, yarns)
    return region_centres(surf, paint, pal) if len(pal.letters) > 1 else []


def _write_colors(path: Path, geo, painted, k: int, title: str) -> None:
    from .render3d import colored_preview

    rgb = [painted.palette.rgb[lab] for lab in painted.labels[k]]
    _, axes = geo.target.principal_axes()
    colored_preview(geo.aligned, geo.sim.triangles, geo.sim.rounds, rgb, axes=axes,
                    title=f"{title}: simulated, in yarn colours").save(path)


def _stretch_report(sim):
    a = sim.aux
    if "mean_extension" not in a:
        return f"  mean absolute stitch strain {100*sim.mean_strain:.1f}%"
    return (f"  stitch stretch averages {100*a['mean_extension']:.1f}% and peaks at "
            f"{100*a['peak_extension']:.1f}% (compressed links count as zero)")


def _material_report(sim):
    from .fabric3d import FIRMNESS

    if "material" not in sim.aux:
        return []
    setting = next((name for name, value in FIRMNESS.items() if value == sim.aux.get("firmness")), "custom")
    return [f"Experimental yarn model with {setting} stuffing. Pressure varies with volume.",
            "The stretch estimates describe stitch spacing. Check them against a sample in your yarn.", ""]


def _report_mesh(name, surf: Surface, gauge: Gauge, counts, sim, fit, sims, chosen, tried, warnings,
                 hand) -> str:
    _, axes = surf.principal_axes()
    et = surf.extents(axes)
    lines = [
        f"Model: {et[0]:.1f} cm long, {et[1]:.1f} x {et[2]:.1f} cm across",
        f"Gauge: {gauge.stitches_per_10cm:.3g} stitches x {gauge.rows_per_10cm:.3g} rounds per 10 cm "
        "(a starting point: measure a swatch in your yarn and pass --gauge)",
        f"Pattern: {len(counts)} rounds, {len(sim.graph.stitches)} stitches",
        f"Method: {chosen}",
        "",
        *_material_report(sim),
        "Simulated stuffed piece vs the model:",
        f"  length {et[0] * (1 + fit.height_err):.1f} cm ({fit.height_err * 100:+.1f}%)",
        f"  width  {et[1] * (1 + fit.width_err):.1f} cm ({fit.width_err * 100:+.1f}%)",
        f"  surface distance: mean {fit.shape_err_mean * 100:.1f}%, worst {fit.shape_err_max * 100:.1f}% "
        "of the model's length",
        _stretch_report(sim),
        f"  search: {sims} simulations in all, best score {fit.score:.3f} (lower is better)",
        f"  confidence: {_confidence(fit)}",
    ]
    if tried:
        lines += ["", "Tried (score, lower is better):"] + [f"  {t}" for t in tried]
    if hand == "right":
        lines += ["", "Written for right-handed crochet. Left-handed crochet makes the mirror image, which "
                  "only matters for lopsided shapes: use --hand left."]
    if warnings:
        lines += [""] + [f"Note: {w}" for w in warnings]
    lines += ["", "The simulation is a model: real tension and stuffing vary. Test pieces measured against "
              "these numbers will calibrate it."]
    return "\n".join(lines) + "\n"


def _confidence(fit) -> str:
    m = fit.shape_err_mean
    if m < 0.015 and max(abs(fit.height_err), abs(fit.width_err)) < 0.05 and fit.shape_err_max < 0.06:
        return "high (the simulated piece matches the model closely)"
    if m < 0.03:
        return "medium (recognisably the same shape, some differences)"
    return "low (the stuffed piece will differ visibly from the model)"


def _write_mesh_files(out: Path, name: str, surf: Surface, pattern, sim, aligned, vdist, text, report) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "pattern.txt").write_text(text, encoding="utf-8")
    (out / "report.txt").write_text(report, encoding="utf-8")
    _, axes = surf.principal_axes()
    cmp_img = compare_image(surf.V, surf.F, aligned, sim.triangles, vdist, axes=axes,
                            title=f"{name}: model vs simulated stuffed piece")
    cmp_img.save(out / "compare.png")
    base = np.array([axes[1], axes[2], axes[0]])
    prev_img = preview_image((aligned - aligned.mean(axis=0)) @ base.T, sim.triangles)
    prev_img.save(out / "preview.png")
    lines = ["# crochetgen simulated shape (cm), aligned to the model"]
    lines += [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in aligned]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in sim.triangles]
    (out / "simulated.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _guide(out: Path, name: str, pattern, sim, V, painted, plan, report: str, style: str):
    """Write the pattern to print and to follow; returns it as a ``guide.Guide``."""
    from .guide import guide_for_piece, write_guide

    size = float(np.ptp(np.asarray(V), axis=0).max())
    g = guide_for_piece(name, pattern, sim, size_cm=size, painted=painted, plan=plan, report=report)
    write_guide(out, g, style)
    return g


def _report(ami: AmiResult, gauge: Gauge, chosen: str, sharp: list[int], warnings: list[str]) -> str:
    t, f = ami.target, ami.fit
    r, z = ami.sim.profile()
    stitches = sum(ami.counts)
    lines = [
        f"Target: {2 * t.max_radius:.1f} cm wide, {t.height:.1f} cm tall, {'closed' if t.closed else 'open top'}",
        f"Gauge: {gauge.stitches_per_10cm:.3g} stitches x {gauge.rows_per_10cm:.3g} rounds per 10 cm "
        "(a starting point: measure a swatch in your yarn and pass --gauge)",
        f"Pattern: {len(ami.counts)} rounds, {stitches} stitches, {chosen}",
        "",
        *_material_report(ami.sim),
        "Simulated stuffed piece vs target:",
        f"  width  {2 * r.max():.1f} cm ({f.width_err * 100:+.1f}%)",
        f"  height {np.ptp(z):.1f} cm ({f.height_err * 100:+.1f}%)",
        f"  outline distance: mean {f.shape_err_mean * 100:.1f}%, worst {f.shape_err_max * 100:.1f}% of the piece's size",
        _stretch_report(ami.sim),
        f"  refinement: {len(ami.history)} simulations, score {ami.history[0][1].score:.3f} -> {f.score:.3f} (lower is better)",
    ]
    if sharp:
        lines += ["", "Sharp edges at round(s) " + ", ".join(map(str, sharp)) + ": working those rounds in the back "
                  "loops only gives a crisper edge (the simulator does not model this yet)."]
    if warnings:
        lines += [""] + [f"Note: {w}" for w in warnings]
    lines += ["", "The simulation is a model: real tension and stuffing vary. Test pieces measured against "
              "these numbers will calibrate it."]
    return "\n".join(lines) + "\n"


def _upright(ami: AmiResult) -> np.ndarray:
    x = ami.sim.positions
    c0 = x[ami.sim.bottom]
    end = x[ami.sim.top] if ami.sim.top is not None else x[ami.sim.rounds[-1]].mean(axis=0)
    a = end - c0
    a /= max(np.linalg.norm(a), 1e-12)
    zhat = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, zhat)
    c = float(a @ zhat)
    if np.linalg.norm(v) < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx / (1 + c)
    return (x - c0) @ R.T


def _write_files(out: Path, ami: AmiResult, name: str, text: str, report: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "pattern.txt").write_text(text, encoding="utf-8")
    (out / "report.txt").write_text(report, encoding="utf-8")
    pos = _upright(ami)
    r, z = ami.sim.profile()
    prof_img = profile_image(ami.target, r, z, title=f"{name}: target vs simulated")
    prev_img = preview_image(pos, ami.sim.triangles)
    prof_img.save(out / "profile.png")
    prev_img.save(out / "preview.png")
    lines = ["# crochetgen simulated shape (cm)"]
    lines += [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in pos]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in ami.sim.triangles]
    (out / "simulated.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")
