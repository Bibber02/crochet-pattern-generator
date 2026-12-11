"""Start point study: python bench/seedbench.py [--seeds 24] [--jobs 4]

For each benchmark model, runs the correction rule from the axis-end start points (what
milestone 5 tries) and from extra start points spread evenly over the surface, and records
every start point's best score.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from optbench import HERE, models


def job(args):
    name, n_seeds, step, spacing = args
    from crochetgen.geodesic3d import GeoTarget, refine, seed_candidates
    from crochetgen.make3d import DEFAULT_AMI_GAUGE as G
    from crochetgen.mesh3d import load_surface
    from crochetgen.optimize3d import fps_seeds
    from crochetgen.stitches import Terms

    mesh, size = models()[name]
    path = HERE / "results" / "models" / f"{name}.stl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        mesh.export(path)
    surf, _ = load_surface(path, height_cm=size)
    axis = seed_candidates(surf, 4 * G.stitch_h_cm)
    seeds = fps_seeds(surf, n_seeds, first=list(axis))
    out = []
    for i, s in enumerate(seeds):
        t0 = time.time()
        t = GeoTarget(surf, s, G)
        if t.branches:
            out.append(dict(seed=int(s), axis=i < len(axis), branches=True))
            continue
        r = refine(t, name=name, terms=Terms.US, step=step, spacing=spacing, iterations=10,
                   target_strain=0.05, compression=0.5)
        out.append(dict(seed=int(s), axis=i < len(axis), branches=False, score=r.fit.score,
                        sims=len(r.history), seconds=time.time() - t0, rounds=len(r.counts),
                        first_score=r.history[0][1].score))
    return dict(model=name, seeds=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--models", default=",".join(models()))
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--spacing", default="uniform")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "seedbench.jsonl")
    a = ap.parse_args()
    jobs = [(m, a.seeds, a.step, a.spacing) for m in a.models.split(",")]
    with ProcessPoolExecutor(a.jobs) as ex, a.out.open("a") as fh:
        for r in ex.map(job, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            ok = [s for s in r["seeds"] if not s["branches"]]
            ax = [s["score"] for s in ok if s["axis"]]
            al = [s["score"] for s in ok]
            first = [s["first_score"] for s in ok]
            rank = sorted(al).index(min(ax)) + 1 if ax else None
            print(f"{r['model']:9s} seeds {len(r['seeds'])} usable {len(ok)}  best axis-end {min(ax) if ax else float('nan'):.4f}"
                  f"  best overall {min(al):.4f}  axis-end rank {rank}  "
                  f"screen-pick(first sim) -> {ok[int(np.argmin(first))]['score']:.4f}", flush=True)


if __name__ == "__main__":
    main()
