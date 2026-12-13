"""Compare additional count search with relocating shaping at fixed counts.

Run from the project root with python bench/shapingbench.py. Each branch
starts with the same simulated pattern and has the same simulation cap.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from optbench import models
from crochetgen.checker import check, errors
from crochetgen.geodesic3d import GeoTarget
from crochetgen.make3d import DEFAULT_AMI_GAUGE
from crochetgen.mesh3d import load_surface
from crochetgen.optimize3d import count_search, run_method
from crochetgen.shaping3d import refine_shaping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=int, default=32)
    parser.add_argument("--extra", type=int, default=32)
    args = parser.parse_args()
    print("model,stage,simulations,seconds,score,mean_pct,p99_pct,opposing_pairs")
    with TemporaryDirectory() as tmp:
        for name, (mesh, size) in models().items():
            path = Path(tmp) / (name + ".stl")
            mesh.export(path)
            surf, _ = load_surface(path, height_cm=size)
            centre, axes = surf.principal_axes()
            seed = int(np.argmin((surf.V - centre) @ axes[0]))
            t = GeoTarget(surf, seed, DEFAULT_AMI_GAUGE)
            t0 = perf_counter()
            obj = run_method(t, "rule+counts", step=1, spacing="uniform", budget=args.initial)
            first, used = obj.best, obj.sims
            report(name, "initial", first, used, t0)
            t0 = perf_counter()
            count_search(obj, first, budget=args.extra)
            report(name, "counts", obj.best, obj.sims - used, t0)
            t0 = perf_counter()
            shaped, extra = refine_shaping(t, first, budget=args.extra, target_strain=0.05)
            assert shaped.counts == first.counts
            report(name, "placement", shaped, extra, t0)


def report(name, stage, result, sims, started):
    elapsed = perf_counter() - started
    assert not errors(check(result.pattern))
    pairs = sum(min(k.count("inc"), k.count("dec")) for k in result.plan.keys)
    f = result.fit
    print(f"{name},{stage},{sims},{elapsed:.2f},{f.score:.6f},{100*f.shape_err_mean:.3f},"
          f"{100*f.shape_err_max:.3f},{pairs}", flush=True)


if __name__ == "__main__":
    main()
