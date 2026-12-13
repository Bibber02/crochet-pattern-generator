"""Reproduce the assembled-toy measurements and check the written patterns."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh

from crochetgen import build_graph, check, errors, parse
from crochetgen.compare3d import kabsch, surface_fit
from crochetgen.fabric3d import FIRMNESS, YarnModel, use_material
from crochetgen.finish3d import _accuracy, sew_together
from crochetgen.make3d import gauge_for, make_3d
from crochetgen.mesh3d import Surface
from crochetgen.prepare3d import prepare
from crochetgen.simulate import simulate
from crochetgen.yarn import YarnSetup


def rebuild(geo, path, strain, material=None):
    """Rebuild the exported instructions from a stack of circles. Keep
    the sewing rim constraint but omit the initial positions on the model."""
    pattern = parse(path.read_text(encoding="utf-8"))
    assert not errors(check(pattern)), path
    ref = geo.sim
    assert build_graph(pattern).stitches == ref.graph.stitches
    test = simulate(pattern, geo.gauge, closed=ref.top is not None, compression=geo.compression,
                    target_strain=strain, material=material,
                    rim=geo.plan.points[-1] if ref.top is None else None)
    assert ref.converged and test.converged
    # Stacked circles may have the opposite winding from the mesh.
    if not np.array_equal(ref.triangles, test.triangles):
        assert np.array_equal(ref.triangles, test.triangles[:, ::-1])
        test.positions[:, 0] *= -1
        test.triangles = test.triangles[:, ::-1].copy()
    return test


def replay(geo, path):
    ref = geo.sim
    X = rebuild(geo, path, ref.aux.get("firmness", 0.05), ref.aux.get("material")).positions
    R, t = kabsch(X, ref.positions)
    return 10 * np.linalg.norm(X @ R.T + t - ref.positions, axis=1)


def restuff(result, out, strain, material):
    """Keep written stitches fixed. Change the stuffing and re-seat each copy."""
    pieces = []
    for r in result.pieces:
        g = r.geo
        sim = rebuild(g, out / "pieces" / (r.letter + ".txt"), strain, material)
        fit, x, vd = surface_fit(g.target, sim, np.vstack(g.plan.points))
        pieces.append(replace(r, geo=replace(g, sim=sim, aligned=x, fit=fit, vdist=vd)))
    return pieces, sew_together(result.split, pieces)


def sensitivity(result, original, out, *, both=False):
    model = Surface(*original)
    print("physics,setting,mean_mm,p90_mm,peak_stretch_pct")
    models = [None, YarnModel()] if both else [result.pieces[0].geo.sim.aux.get("material")]
    for material in models:
        for level, strain in FIRMNESS.items():
            pieces, sewn = restuff(result, out, strain, material)
            mean, most = _accuracy(model, sewn)
            peak = max(r.geo.sim.aux["peak_extension"] for r in pieces)
            mode = "yarn" if material else "classic"
            print(f"{mode},{level},{10*mean:.4f},{10*most:.4f},{100*peak:.3f}", flush=True)


def report(result, original, out):
    if not hasattr(result, "pieces"):
        raise ValueError("this study needs a model that splits into several pieces")
    toy = result.finished
    raw = _accuracy(Surface(*original), toy.pieces)
    print("Distance in mm                 mean   p90")
    print(f"Prepared model               {10*toy.mean_cm:6.3f} {10*toy.most_cm:6.3f}")
    print(f"Original file                {10*raw[0]:6.3f} {10*raw[1]:6.3f}")
    print("Stitches including copies", sum(r.count * len(r.geo.sim.graph.stitches) for r in result.pieces))
    print("piece,rounds,stitches,short_pairs,opposing_pairs,mean_pct,width_pct,sharp_edges,move_mm,replay_mean_mm,replay_max_mm")
    for r in result.pieces:
        g = r.geo
        diff = replay(g, out / "pieces" / (r.letter + ".txt"))
        mesh = trimesh.Trimesh(g.sim.positions, g.sim.triangles, process=False)
        sharp = np.count_nonzero(mesh.face_adjacency_angles > np.pi / 3)
        pairs = sum(min(k.count("inc"), k.count("dec")) for k in g.plan.keys)
        move = 10 * np.linalg.norm(toy.pieces[r.members[0]].moved)
        print(f"{r.label},{len(g.counts)},{len(g.sim.graph.stitches)},{len(g.plan.turns)},{pairs},"
              f"{100*g.fit.shape_err_mean:.3f},"
              f"{100*g.fit.width_err:.2f},{sharp},{move:.2f},{diff.mean():.3f},{diff.max():.3f}")


def compare_searches(pieces, budget=96):
    """Isolate the effect of turns from more time for ordinary shaping.
    No follow-up placement search or whole-assembly selection in either branch."""
    from crochetgen.geodesic3d import GeoTarget
    from crochetgen.shaping3d import refine_shaping
    from crochetgen.shortrows3d import refine_short_rows

    print("piece,search,simulations,score,mean_pct,p99_pct,short_pairs")
    for r in pieces:
        g = r.geo
        t = GeoTarget(g.target, g.seed, g.gauge)
        for name, search in (("baseline", None), ("placement", refine_shaping), ("turns", refine_short_rows)):
            best, n = search(t, g, budget=budget, target_strain=0.05) if search else (g, 0)
            assert n <= budget and not errors(check(best.pattern))
            fit = best.fit
            print(f"{r.letter},{name},{n},{fit.score:.6f},{100*fit.shape_err_mean:.3f},"
                  f"{100*fit.shape_err_max:.3f},{len(best.plan.turns)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=float, default=30)
    parser.add_argument("--effort", choices=("quick", "normal", "thorough"), default="normal")
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--stuffing", choices=list(FIRMNESS), help="generate with experimental physics")
    parser.add_argument("--compare-physics", action="store_true", help="replay under both simulators")
    parser.add_argument("--sensitivity", action="store_true",
                        help="simulate the saved instructions again at three stuffing levels")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--short-rows", action="store_true")
    group.add_argument("--compare-searches", action="store_true",
                       help="give two searches the same extra simulation budget per ordinary pattern")
    args = parser.parse_args()
    setup = YarnSetup()
    gauge, _ = gauge_for(setup, None, mesh=args.mesh, height_cm=args.height)
    prepared = prepare(args.mesh, gauge, height_cm=args.height, smooth="some")
    result = make_3d(mesh=args.mesh, height_cm=args.height, prepare=prepared, effort=args.effort,
                     jobs=args.jobs, yarn_setup=setup, colors=0, out_dir=args.out, log=print,
                     short_rows=args.short_rows, material=YarnModel() if args.stuffing else None,
                     target_strain=FIRMNESS.get(args.stuffing, 0.05))
    report(result, prepared.before, args.out)
    if args.sensitivity or args.compare_physics:
        sensitivity(result, prepared.before, args.out, both=args.compare_physics)
    if args.compare_searches:
        with use_material(result.pieces[0].geo.sim.aux.get("material")):
            compare_searches(result.pieces)


if __name__ == "__main__":
    main()
