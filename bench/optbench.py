"""Optimizer benchmark: python bench/optbench.py [--budget 80] [--jobs 4] [--out bench/results]

Runs each method on each benchmark model from the same start point, with the same number of
simulations, and records the best score (lower is better) after every simulation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "examples"))


def models() -> dict[str, tuple[trimesh.Trimesh, float]]:
    from make_models import ang, bean, radial

    ico = trimesh.creation.icosphere(4)
    return {
        "sphere": (ico.copy(), 8.0),
        "egg": (radial(lambda d: 3 + 0.6 * d[:, 2] + 0.4 * d[:, 2] ** 2), 8.0),
        "peanut": (radial(lambda d: 2.2 + 1.6 * d[:, 2] ** 4), 9.0),
        "lopsided": (radial(lambda d: 3 + 1.2 * np.exp(-ang(d, [1, 0, 1]) ** 2 / 0.4)), 7.0),
        "bean": (bean(), 7.0),
        "dented": (radial(lambda d: 4 - 1.2 * np.exp(-ang(d, [1, 0, 0]) ** 2 / 0.15)), 8.0),
        "triaxial": (trimesh.Trimesh(ico.vertices * [2, 3, 4.5], ico.faces), 9.0),
        "pear": (radial(lambda d: 2.6 + 1.0 * np.clip(-d[:, 2], 0, None) ** 2 - 0.5 * np.clip(d[:, 2], 0, None) ** 2
                        + 0.5 * np.exp(-ang(d, [0.5, 0, -1]) ** 2 / 0.3)), 8.0),
    }


def job(args):
    name, method, budget, step, spacing = args
    from crochetgen.geodesic3d import GeoTarget
    from crochetgen.make3d import DEFAULT_AMI_GAUGE
    from crochetgen.mesh3d import load_surface
    from crochetgen.optimize3d import run_method

    mesh, size = models()[name]
    path = HERE / "results" / "models" / f"{name}.stl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        mesh.export(path)
    surf, _ = load_surface(path, height_cm=size)
    c, axes = surf.principal_axes()
    seed = int(np.argmin((surf.V - c) @ axes[0]))
    t = GeoTarget(surf, seed, DEFAULT_AMI_GAUGE)
    t0 = time.time()
    obj = run_method(t, method, step=step, spacing=spacing, budget=budget)
    f = obj.best.fit
    return dict(model=name, method=method, step=step, spacing=spacing, sims=obj.sims, seconds=time.time() - t0,
                score=f.score, mean=f.shape_err_mean, height=f.height_err, width=f.width_err, trace=obj.trace)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=80)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--methods", default="rule,rule-restarts,cma,rule+cma,rule+counts,rule+cma+counts")
    ap.add_argument("--models", default=",".join(models()))
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--spacing", default="uniform")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "optbench.jsonl")
    a = ap.parse_args()
    jobs = [(m, meth, a.budget, a.step, a.spacing) for m in a.models.split(",") for meth in a.methods.split(",")]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex, a.out.open("a") as fh:
        for r in ex.map(job, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['model']:9s} {r['method']:16s} sims {r['sims']:3d} {r['seconds']:6.0f}s "
                  f"score {r['score']:.4f} mean {r['mean'] * 100:.2f}% h {r['height'] * 100:+.1f}% "
                  f"w {r['width'] * 100:+.1f}%", flush=True)


if __name__ == "__main__":
    main()
